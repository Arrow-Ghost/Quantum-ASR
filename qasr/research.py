"""Research protocol requested by the external review (4 Dec 2026).

  python -m qasr research                      full study (defaults below)
  python -m qasr research --seeds 5 --models hybrid,classical,fourier,identity,frozen,linear
  python -m qasr research --curve 50,100,500,1000
  python -m qasr research --whisper-baseline   also score Whisper's own language-ID token

What it produces (results/research/):
  * every model x every seed on identical cached features (review item 2 + 3)
  * mean, std and a t-based 95% CI of accuracy across seeds
  * exact McNemar test of the hybrid against each baseline on paired test predictions, per seed
  * learning curves at N clips per language (review: low-resource regime)
  * hybrid accuracy vs measurement shots and per-gate depolarising noise (review item 8)
  * accuracy per language and per source, in-domain and out-of-domain (review item 4)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import Config, data_dir, results_dir
from .models import labels_of
from .train import subset_per_class, train_one, wilson_ci
from .utils import get_logger, read_jsonl, write_json

log = get_logger("qasr.research")

DEFAULT_MODELS = ["hybrid", "classical", "fourier", "identity", "frozen", "linear"]
DEFAULT_CURVE = [50, 100, 500, 1000]
CURVE_MODELS = ["hybrid", "classical", "fourier", "linear"]
SHOTS = [None, 10000, 1000, 100]
P_GATE = [0.0, 1e-3, 3e-3, 1e-2]


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact two-sided McNemar test on paired predictions."""
    from scipy.stats import binomtest

    a_ok, b_ok = pred_a == y, pred_b == y
    b = int((a_ok & ~b_ok).sum())  # A right, B wrong
    c = int((~a_ok & b_ok).sum())  # A wrong, B right
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "p_value": p}


def mean_ci(values: list[float]) -> dict:
    from scipy.stats import t as tdist

    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return {}
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    h = float(tdist.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    return {"n_seeds": n, "mean": float(v.mean()), "std": sd, "ci95": [float(v.mean() - h), float(v.mean() + h)],
            "min": float(v.min()), "max": float(v.max())}


def _noise_sweep(model, cfg: Config, split: str = "test") -> list[dict]:
    import torch

    from .features import load_split
    from .train import predict

    s = load_split(cfg, split)
    if s is None or not hasattr(model, "quantum"):
        return []
    dev = next(model.parameters()).device
    X = torch.from_numpy(s["X"][:, 0]).to(dev)
    out = []
    for p in P_GATE:
        for shots in SHOTS:
            model.quantum.set_noise(shots, p)
            torch.manual_seed(0)
            acc = float((predict(model, X).argmax(1) == s["y"]).mean())
            out.append({"p_gate": p, "shots": shots or "exact", "accuracy": acc})
    model.quantum.set_noise(None, 0.0)
    return out


def whisper_baseline(cfg: Config, splits=("test", "test_ood")) -> dict:
    """Whisper-base's own language token, restricted to our label set (no training)."""
    import torch

    from .audio_io import load_audio
    from .features import WhisperEmbedder
    from .utils import pick_device

    from transformers import WhisperForConditionalGeneration, WhisperTokenizer

    labels = labels_of(cfg)
    device = pick_device(cfg.project.device)
    name = cfg.features.whisper_model
    tok = WhisperTokenizer.from_pretrained(name)
    ids = [tok.convert_tokens_to_ids(f"<|{l}|>") for l in labels]
    if any(i is None or i == tok.unk_token_id for i in ids):
        return {"skipped": f"Whisper has no language token for one of {labels}"}
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    wm = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=dtype).to(device).eval()
    emb = WhisperEmbedder(name, device, "mean", encoder=wm.model.encoder)
    sot = torch.tensor([[tok.convert_tokens_to_ids("<|startoftranscript|>")]], device=device)
    rows = read_jsonl(data_dir(cfg) / "manifest.jsonl")
    root = data_dir(cfg)
    res = {}
    for split in splits:
        sr = [r for r in rows if r["split"] == split]
        if not sr:
            continue
        y, pred, src = [], [], []
        with torch.inference_mode():
            for r in sr:
                from .audio_io import center_crop

                wav = center_crop(load_audio(root / r["path"]), int(cfg.features.eval_crop_s * 16000))
                feats = emb._mel([wav]).to(device, dtype)
                logits = wm(input_features=feats, decoder_input_ids=sot).logits[0, -1, ids]
                y.append(labels.index(r["lang"]))
                pred.append(int(logits.argmax()))
                src.append(r["source"])
        y, pred, src = np.array(y), np.array(pred), np.array(src)
        k = int((y == pred).sum())
        res[split] = {"n": len(y), "accuracy": k / len(y), "accuracy_ci95": wilson_ci(k, len(y)),
                      "accuracy_by_source": {s: float((pred[src == s] == y[src == s]).mean()) for s in np.unique(src)},
                      "pred": pred.tolist()}
    return res


def run_research(cfg: Config, models: list[str] | None = None, seeds: int = 5, curve: list[int] | None = None,
                 whisper: bool = False, noise: bool = True) -> Path:
    models = models or DEFAULT_MODELS
    curve = DEFAULT_CURVE if curve is None else curve
    base_seed = int(cfg.project.seed)
    seed_list = [base_seed + i for i in range(seeds)]
    out = results_dir(cfg) / "research"
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"labels": labels_of(cfg), "seeds": seed_list, "models": {}, "mcnemar": {}, "curve": {},
                     "noise": [], "circuit": {"n_qubits": int(cfg.quantum.n_qubits),
                                              "n_layers": int(cfg.quantum.n_layers)}}
    preds: dict = {}
    hybrid_models = []
    for kind in models:
        per_seed = []
        for s in seed_list:
            r = train_one(cfg, kind, seed=s, save=False, measure=(s == seed_list[0]))
            preds[(kind, s)] = r["preds"]
            if kind == "hybrid" and noise:
                hybrid_models.append(r["model"])
            per_seed.append({k: v for k, v in r.items() if k not in ("preds", "model")})
        summary["models"][kind] = {
            "params_total": per_seed[0]["params_total"],
            "params_circuit_or_matched": per_seed[0]["params_quantum_or_matched"],
            "test_accuracy": mean_ci([p["test"]["accuracy"] for p in per_seed if "test" in p]),
            "ood_accuracy": mean_ci([p["test_ood"]["accuracy"] for p in per_seed if "test_ood" in p]),
            "ood_by_label": {l: mean_ci([p["test_ood"]["accuracy_by_label"].get(l, np.nan) for p in per_seed
                                         if "test_ood" in p]) for l in labels_of(cfg)},
            "ood_by_source": {src: mean_ci([p["test_ood"]["accuracy_by_source"][src] for p in per_seed
                                            if "test_ood" in p and src in p["test_ood"]["accuracy_by_source"]])
                              for src in (per_seed[0].get("test_ood", {}).get("accuracy_by_source") or {})},
            "per_seed": per_seed,
        }
    # paired tests: hybrid vs each other model, same seed, same clips
    if "hybrid" in models:
        for kind in models:
            if kind == "hybrid":
                continue
            for split in ("test", "test_ood"):
                tests = []
                for s in seed_list:
                    if split in preds[("hybrid", s)] and split in preds[(kind, s)]:
                        y, ph, _ = preds[("hybrid", s)][split]
                        _, pk, _ = preds[(kind, s)][split]
                        tests.append({"seed": s, **mcnemar(y, ph.argmax(1), pk.argmax(1))})
                summary["mcnemar"][f"hybrid_vs_{kind}/{split}"] = tests
    # noise / shots sweep on every hybrid seed
    for m in hybrid_models:
        summary["noise"].append(_noise_sweep(m, cfg))
    # learning curves
    if curve:
        from .features import load_split

        y_tr = load_split(cfg, "train")["y"]
        for kind in [k for k in CURVE_MODELS if k in models]:
            summary["curve"][kind] = {}
            for n in curve:
                accs, oods = [], []
                for s in seed_list:
                    idx = subset_per_class(y_tr, n, s)
                    r = train_one(cfg, kind, seed=s, train_idx=idx, save=False, measure=False)
                    accs.append(r["test"]["accuracy"])
                    if "test_ood" in r:
                        oods.append(r["test_ood"]["accuracy"])
                summary["curve"][kind][str(n)] = {"test": mean_ci(accs), "ood": mean_ci(oods)}
                log.info("[curve] %s @ %d/class: test %.4f", kind, n, np.mean(accs))
    if whisper:
        summary["whisper_builtin_lid"] = whisper_baseline(cfg)
    write_json(out / "summary.json", summary)
    _write_research_report(summary, out)
    _plots(summary, out)
    log.info("research results: %s", out)
    return out


def _fmt(m: dict) -> str:
    if not m:
        return "n/a"
    return f"{m['mean']:.4f} +/- {m['std']:.4f} [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}]"


def _write_research_report(s: dict, out: Path) -> None:
    L = ["# Research report: hybrid variational LID vs baselines", "",
         f"Languages: {', '.join(s['labels'])} | seeds: {s['seeds']} | circuit: {s['circuit']['n_qubits']} qubits x "
         f"{s['circuit']['n_layers']} layers", "",
         "## Accuracy across seeds (mean +/- std [t-based 95% CI])", "",
         "| model | params total / block | test | out-of-domain |", "|---|---|---|---|"]
    for k, m in s["models"].items():
        L.append(f"| {k} | {m['params_total']} / {m['params_circuit_or_matched']} | {_fmt(m['test_accuracy'])} | "
                 f"{_fmt(m['ood_accuracy'])} |")
    L += ["", "## Out-of-domain accuracy per language", "", "| model | " + " | ".join(s["labels"]) + " |",
          "|---|" + "---|" * len(s["labels"])]
    for k, m in s["models"].items():
        L.append(f"| {k} | " + " | ".join(f"{m['ood_by_label'].get(l, {}).get('mean', float('nan')):.4f}"
                                          for l in s["labels"]) + " |")
    if s["mcnemar"]:
        L += ["", "## Exact McNemar tests, hybrid vs baseline (paired predictions, per seed)", "",
              "| comparison | hybrid-only correct / baseline-only correct (per seed) | p-values | seeds with p < 0.05 |",
              "|---|---|---|---|"]
        for name, tests in s["mcnemar"].items():
            L.append(f"| {name} | " + ", ".join(f"{t['a_only_correct']}/{t['b_only_correct']}" for t in tests) + " | "
                     + ", ".join(f"{t['p_value']:.3g}" for t in tests) + f" | {sum(t['p_value'] < 0.05 for t in tests)}"
                     f"/{len(tests)} |")
    if s["curve"]:
        sizes = sorted({int(n) for v in s["curve"].values() for n in v})
        L += ["", "## Learning curve: test accuracy vs training clips per language", "",
              "| model | " + " | ".join(str(n) for n in sizes) + " |", "|---|" + "---|" * len(sizes)]
        for k, v in s["curve"].items():
            L.append(f"| {k} | " + " | ".join(f"{v[str(n)]['test'].get('mean', float('nan')):.4f}" for n in sizes) + " |")
    if s["noise"]:
        L += ["", "## Hybrid accuracy under measurement shots and gate noise (mean over seeds)", "",
              "| p per gate | exact | 10,000 shots | 1,000 shots | 100 shots |", "|---|---|---|---|---|"]
        for p in P_GATE:
            row = []
            for shots in SHOTS:
                vals = [e["accuracy"] for sweep in s["noise"] for e in sweep
                        if e["p_gate"] == p and e["shots"] == (shots or "exact")]
                row.append(f"{np.mean(vals):.4f}" if vals else "n/a")
            L.append(f"| {p:g} | " + " | ".join(row) + " |")
    if "whisper_builtin_lid" in s:
        w = s["whisper_builtin_lid"]
        L += ["", "## Whisper's built-in language token (no training)", ""]
        L += [f"- {k}: {v['accuracy']:.4f} (n={v['n']})" for k, v in w.items() if isinstance(v, dict)] or [str(w)]
    L += ["", "Reading guide: a difference matters only if the CIs separate AND McNemar p < 0.05 on most seeds."]
    (out / "REPORT_RESEARCH.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _plots(s: dict, out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if s["curve"]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for k, v in s["curve"].items():
            n = sorted(int(x) for x in v)
            m = [v[str(i)]["test"]["mean"] for i in n]
            lo = [v[str(i)]["test"]["ci95"][0] for i in n]
            hi = [v[str(i)]["test"]["ci95"][1] for i in n]
            ax.plot(n, m, marker="o", label=k)
            ax.fill_between(n, lo, hi, alpha=0.15)
        ax.set_xscale("log")
        ax.set_xlabel("training clips per language")
        ax.set_ylabel("test accuracy")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "learning_curve.png", dpi=130)
        plt.close(fig)
    if s["noise"]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for p in P_GATE:
            xs, ys = [], []
            for shots in [100, 1000, 10000]:
                vals = [e["accuracy"] for sw in s["noise"] for e in sw if e["p_gate"] == p and e["shots"] == shots]
                if vals:
                    xs.append(shots)
                    ys.append(np.mean(vals))
            ax.plot(xs, ys, marker="o", label=f"p={p:g}")
        ax.set_xscale("log")
        ax.set_xlabel("measurement shots per <Z>")
        ax.set_ylabel("test accuracy")
        ax.grid(alpha=0.3)
        ax.legend(title="gate error")
        fig.tight_layout()
        fig.savefig(out / "shots_noise.png", dpi=130)
        plt.close(fig)
