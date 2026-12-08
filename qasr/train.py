"""Train + evaluate one language-ID head (hybrid quantum, or any baseline in models.MODEL_KINDS)."""
from __future__ import annotations

import copy
import json
import math
import time

import numpy as np
import torch
from torch import nn

from .config import Config, checkpoints_dir, results_dir
from .features import load_split
from .models import MODEL_KINDS, build_model, count_params, labels_of
from .utils import get_logger, pick_device, seed_everything, write_json

log = get_logger("qasr.train")


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for an accuracy of k correct out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def metrics(y_true: np.ndarray, prob: np.ndarray, labels: list[str], sources: np.ndarray | None = None) -> dict:
    from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

    y_pred = prob.argmax(1)
    correct = int((y_pred == y_true).sum())
    m = {"n": int(len(y_true)), "accuracy": correct / max(1, len(y_true)),
         "accuracy_ci95": wilson_ci(correct, len(y_true)), "errors": int(len(y_true) - correct),
         "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
         "confusion[true][pred]": confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))).tolist(),
         "labels": labels,
         "accuracy_by_label": {labels[c]: float((y_pred[y_true == c] == c).mean())
                               for c in range(len(labels)) if (y_true == c).any()}}
    if len(labels) == 2 and len(np.unique(y_true)) == 2:
        m["roc_auc"] = float(roc_auc_score(y_true, prob[:, 1]))
    if sources is not None:
        m["accuracy_by_source"] = {str(s): float((y_pred[sources == s] == y_true[sources == s]).mean())
                                   for s in np.unique(sources)}
    return m


@torch.inference_mode()
def predict(model: nn.Module, X: torch.Tensor, batch: int = 1024) -> np.ndarray:
    """Class probabilities [N, C]."""
    model.eval()
    out = [torch.softmax(model(X[i:i + batch].float()), -1).float().cpu() for i in range(0, X.shape[0], batch)]
    return torch.cat(out).numpy()


@torch.inference_mode()
def measure_latency(model: nn.Module, in_dim: int, device: torch.device, runs: int = 200) -> dict:
    model.eval()
    x = torch.randn(1, in_dim, device=device)
    for _ in range(20):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) * 1000)
    return {"device": str(device), "batch": 1, "mean_ms": float(np.mean(t)), "p95_ms": float(np.percentile(t, 95))}


def _to_device(split: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.from_numpy(split["X"]).to(device), torch.from_numpy(split["y"]).to(device)


def subset_per_class(y: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Indices with at most `per_class` training clips of each class (learning curves)."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        cand = np.flatnonzero(y == c)
        idx.append(rng.choice(cand, size=min(per_class, len(cand)), replace=False))
    return np.sort(np.concatenate(idx))


def train_one(cfg: Config, kind: str, seed: int | None = None, train_idx: np.ndarray | None = None,
              save: bool = True, measure: bool = True) -> dict:
    """Train one head. Returns metrics plus `preds` = {split: (y, prob, source)} for paired statistics."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model {kind}; choose from {MODEL_KINDS}")
    seed = int(cfg.project.seed if seed is None else seed)
    seed_everything(seed)
    device = pick_device(cfg.project.device)
    labels = labels_of(cfg)
    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    if tr is None or va is None:
        raise FileNotFoundError("features missing - run `python -m qasr features` first")
    if train_idx is not None:
        tr = {k: v[train_idx] for k, v in tr.items()}
    Xtr, ytr = _to_device(tr, device)
    Xva, _ = _to_device(va, device)
    N, V, D = Xtr.shape
    t = cfg.train

    # class-balanced sampling + optional per-source up-weighting
    w = np.ones(N, dtype=np.float64)
    for c in np.unique(tr["y"]):
        mask = tr["y"] == c
        w[mask] = 1.0 / max(1, mask.sum())
    for s, f in (t.get("source_weight") or {}).items():
        w[tr["source"] == s] *= float(f)
    weights = torch.from_numpy(w / w.sum()).to(device)

    model = build_model(kind, D, cfg, device)
    qparams = {id(p) for p in model.quantum_parameters()} if kind in ("hybrid", "frozen") else set()
    trainable = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in trainable if id(p) not in qparams], "lr": float(t.lr)}]
    if qparams:
        groups.append({"params": [p for p in trainable if id(p) in qparams], "lr": float(t.lr_quantum),
                       "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, weight_decay=float(t.weight_decay))
    bs = int(min(int(t.batch_size), max(8, N)))
    steps_per_epoch = math.ceil(N / bs)
    total = steps_per_epoch * int(t.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / steps_per_epoch) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(t.label_smoothing))

    backend = getattr(getattr(model, "quantum", None), "backend_name", "n/a")
    log.info("[%s seed %d] params=%d (circuit/matched block=%d) | train %d clips x %d views | %d classes | backend=%s",
             kind, seed, count_params(model), sum(p.numel() for p in model.quantum_parameters()), N, V,
             len(labels), backend)

    best, best_f1, bad, history = copy.deepcopy(model.state_dict()), -1.0, 0, []
    t_start = time.time()
    for epoch in range(1, int(t.epochs) + 1):
        model.train()
        idx = torch.multinomial(weights, N, replacement=True)
        views = torch.randint(0, V, (N,), device=device)
        tot, correct, seen = 0.0, 0, 0
        t0 = time.time()
        for i in range(0, N, bs):
            bi, bv = idx[i:i + bs], views[i:i + bs]
            x, y = Xtr[bi, bv].float(), ytr[bi]
            logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, float(t.grad_clip))
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            seen += len(y)
        vm = metrics(va["y"], predict(model, Xva[:, 0]), labels)
        rec = {"epoch": epoch, "train_loss": tot / seen, "train_acc": correct / seen, "val_acc": vm["accuracy"],
               "val_f1": vm["macro_f1"], "sec": round(time.time() - t0, 1)}
        history.append(rec)
        log.info("[%s seed %d] epoch %3d | loss %.4f | train acc %.4f | val acc %.4f | val F1 %.4f | %.1fs", kind,
                 seed, epoch, rec["train_loss"], rec["train_acc"], rec["val_acc"], rec["val_f1"], rec["sec"])
        if vm["macro_f1"] > best_f1 + 1e-4:
            best_f1, bad, best = vm["macro_f1"], 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= int(t.patience):
                log.info("[%s seed %d] early stop (no val improvement for %d epochs)", kind, seed, bad)
                break
    model.load_state_dict(best)

    results = {"kind": kind, "seed": seed, "labels": labels, "train_clips": int(N),
               "params_total": count_params(model),
               "params_quantum_or_matched": sum(p.numel() for p in model.quantum_parameters()),
               "backend": backend, "best_val_f1": best_f1, "epochs_run": len(history),
               "train_minutes": round((time.time() - t_start) / 60, 2)}
    preds = {}
    for split in ("val", "test", "test_ood"):
        s = load_split(cfg, split)
        if s is None:
            continue
        Xs, _ = _to_device(s, device)
        prob = predict(model, Xs[:, 0])
        results[split] = metrics(s["y"], prob, labels, s["source"])
        preds[split] = (s["y"], prob, s["source"])
    if measure:
        results["latency_head"] = measure_latency(model, D, device)

    if save:
        ck = checkpoints_dir(cfg) / f"{kind}_best.pt"
        torch.save({"kind": kind, "in_dim": D, "state_dict": model.state_dict(),
                    "config": json.loads(json.dumps(cfg)), "metrics": results}, ck)
        rd = results_dir(cfg)
        write_json(rd / f"metrics_{kind}.json", results)
        write_json(rd / f"history_{kind}.json", history)
        _plot(history, rd / f"curves_{kind}.png", kind)
        log.info("[%s] saved %s | test acc %.4f | OOD acc %s", kind, ck,
                 results.get("test", {}).get("accuracy", float("nan")),
                 f"{results['test_ood']['accuracy']:.4f}" if "test_ood" in results else "n/a")
    results["preds"] = preds
    results["model"] = model
    return results


def _plot(history: list[dict], path, kind: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    e = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(e, [h["train_loss"] for h in history])
    ax[0].set_title(f"{kind}: train loss")
    ax[1].plot(e, [h["train_acc"] for h in history], label="train acc")
    ax[1].plot(e, [h["val_f1"] for h in history], label="val macro-F1")
    ax[1].legend()
    ax[1].set_title(f"{kind}: accuracy")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(cfg: Config) -> None:
    rd = results_dir(cfg)
    rows = [json.loads((rd / f"metrics_{k}.json").read_text(encoding="utf-8"))
            for k in MODEL_KINDS if (rd / f"metrics_{k}.json").exists()]
    if not rows:
        return
    nan = float("nan")
    lines = ["# LID training report (single seed; see results/research for multi-seed statistics)", "",
             f"Circuit: {cfg.quantum.n_qubits} qubits x {cfg.quantum.n_layers} layers ({cfg.quantum.entangler}), "
             f"features: {cfg.features.encoder}/{cfg.features.pooling}, languages: {', '.join(labels_of(cfg))}", "",
             "| model | params (total / circuit or matched) | backend | test acc [95% CI] | test errors | OOD acc "
             "| OOD F1 | head latency (ms) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        te, od = r.get("test", {}), r.get("test_ood", {})
        ci = te.get("accuracy_ci95", [nan, nan])
        lines.append(f"| {r['kind']} | {r['params_total']} / {r['params_quantum_or_matched']} | {r['backend']} | "
                     f"{te.get('accuracy', nan):.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | {te.get('errors', '')} | "
                     f"{od.get('accuracy', nan):.4f} | {od.get('macro_f1', nan):.4f} | "
                     f"{r.get('latency_head', {}).get('mean_ms', nan):.3f} |")
    lines += ["", "Per-language and per-source accuracy (a source the model fails on = dataset bias):", ""]
    for r in rows:
        parts = {**r.get("test", {}).get("accuracy_by_source", {}), **r.get("test_ood", {}).get("accuracy_by_source", {})}
        lines.append(f"- **{r['kind']}**: OOD by language "
                     + ", ".join(f"{k} {v:.3f}" for k, v in r.get("test_ood", {}).get("accuracy_by_label", {}).items())
                     + " | by source " + ", ".join(f"{k} {v:.3f}" for k, v in parts.items()))
    (rd / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("report: %s", rd / "REPORT.md")
