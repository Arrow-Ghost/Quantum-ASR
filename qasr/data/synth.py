"""Matched bilingual TTS corpus: the same sentence, the same voice, two languages.

Why: if Hindi and English come from different recordings (Kathbath phone audio vs LibriSpeech
audiobooks) a language-ID model can learn recording conditions instead of language (external
review, point 4). Here every English prompt is translated to Hindi and BOTH versions are spoken
by the SAME Indic Parler-TTS voice with the SAME style description and the SAME random seed, so
within a pair only the language differs.

  1. prompts      CMU ARCTIC (1,132 phonetically balanced English sentences) or any text file
                  with one sentence per line (e.g. TIMIT's PROMPTS.TXT if your college has LDC access)
  2. translate    IndicTrans2 en->hi, cached in data_dir/synth/translations.jsonl
  3. synthesise   every voice speaks both languages, so voice identity carries no language
                  information; voices_per_prompt voices per sentence
  4. split        BY VOICE: test and validation voices never appear in training
  5. filter       duration-vs-text-length and loudness checks drop failed generations
  6. manifest     data_dir/manifests/synth_matched.jsonl, read by `download` like any source

Run in the separate TTS environment (parler-tts pins transformers 4.46.1):
  .\\setup_tts.ps1
  .\\.venv-tts\\Scripts\\python -m qasr synth --config configs/synth_matched.yaml
"""
from __future__ import annotations

import json
import random
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

from ..audio_io import SR, resample, rms_normalize, save_flac
from ..config import Config, data_dir
from ..utils import get_logger, read_jsonl, write_json
from .download import label_index

log = get_logger("qasr.synth")

ARCTIC_URL = "http://festvox.org/cmu_arctic/cmuarctic.data"
STYLES = ["monotone", "slightly expressive", "expressive and animated"]
PACES = ["slow", "moderate", "slightly fast"]
CHARS_PER_S = {"en": 14.0, "hi": 12.0}  # loose speaking-rate prior for the duration check


# ------------------------------------------------------------------ prompts
def load_prompts(sc: Config, root: Path) -> list[tuple[str, str]]:
    src = str(sc.get("prompts", "cmu_arctic"))
    if src == "cmu_arctic":
        cache = root / "synth" / "cmuarctic.data"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            log.info("downloading CMU ARCTIC prompts from %s", ARCTIC_URL)
            urllib.request.urlretrieve(ARCTIC_URL, cache)
        pat = re.compile(r'\(\s*(\S+)\s+"(.*)"\s*\)')
        rows = [m.groups() for m in map(pat.match, cache.read_text(encoding="utf-8").splitlines()) if m]
    else:  # a text file, one sentence per line ("id<TAB>text" also accepted)
        rows = []
        for i, line in enumerate(Path(src).read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            pid, text = line.split("\t", 1) if "\t" in line else (f"p{i:05d}", line)
            rows.append((pid, text.strip()))
    n = int(sc.get("max_prompts") or len(rows))
    return rows[:n]


# --------------------------------------------------------------- translation
def translate_prompts(cfg: Config, prompts: list[tuple[str, str]], root: Path) -> dict[str, str]:
    path = root / "synth" / "translations.jsonl"
    done = {r["id"]: r["hi"] for r in read_jsonl(path)}
    todo = [(pid, t) for pid, t in prompts if pid not in done]
    if not todo:
        return done
    sc = cfg.synth
    if sc.get("translator", "indictrans2") == "none":  # test mode: keep the English text
        for pid, t in todo:
            done[pid] = t
        return done
    import torch

    from ..live.translate import Translator
    from ..utils import pick_device

    tr = Translator(cfg.live.mt_en_hi, "en", "hi", pick_device(cfg.project.device), int(sc.get("mt_beams", 4)),
                    int(cfg.live.mt_max_length))
    from tqdm import tqdm

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for pid, text in tqdm(todo, desc="translate en->hi"):
            hi = tr(text)
            done[pid] = hi
            f.write(json.dumps({"id": pid, "en": text, "hi": hi}, ensure_ascii=False) + "\n")
    del tr
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return done


# ---------------------------------------------------------------- TTS engines
class ParlerEngine:
    def __init__(self, model_name: str, device):
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        self.torch, self.device = torch, device
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(model_name).to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.desc_tok = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)
        self.sr = int(self.model.config.sampling_rate)

    def __call__(self, text: str, description: str, seed: int) -> np.ndarray:
        t = self.torch
        t.manual_seed(seed)
        d = self.desc_tok(description, return_tensors="pt").to(self.device)
        p = self.tok(text, return_tensors="pt").to(self.device)
        with t.inference_mode():
            g = self.model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                    prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        return resample(g.cpu().float().numpy().squeeze().astype(np.float32), self.sr, SR)


class ToneEngine:
    """Test engine: voice-dependent pitch, language-dependent rhythm (no model needed)."""

    def __call__(self, text: str, description: str, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        dur = max(0.8, len(text) / 13.0)
        t = np.arange(int(dur * SR)) / SR
        f0 = 100 + (sum(map(ord, description.split("'")[0])) % 120)
        rate = 3.0 + 3.0 * any("ऀ" <= ch <= "ॿ" for ch in text)
        x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 5)) * 0.5 * (1 + np.sin(2 * np.pi * rate * t))
        return (x * 0.1 + rng.standard_normal(len(t)) * 0.005).astype(np.float32)


def _ok(x: np.ndarray, text: str, lang: str) -> tuple[bool, str]:
    d = len(x) / SR
    expected = max(0.6, len(text) / CHARS_PER_S[lang])
    if not np.isfinite(x).all() or np.sqrt(np.mean(x ** 2)) < 1e-3:
        return False, "silent"
    if not 0.35 * expected <= d <= 3.0 * expected:
        return False, f"duration {d:.1f}s vs ~{expected:.1f}s expected"
    return True, ""


# ---------------------------------------------------------------------- main
def run_synth(cfg: Config) -> Path:
    sc = cfg.synth
    root = data_dir(cfg)
    prompts = load_prompts(sc, root)
    hi_text = translate_prompts(cfg, prompts, root)
    voices = list(sc.voices)
    test_v, val_v = set(sc.get("test_voices") or []), set(sc.get("val_voices") or [])
    split_of = {v: "test" if v in test_v else "val" if v in val_v else "train" for v in voices}
    per = int(sc.get("voices_per_prompt", 2))
    rng = random.Random(int(cfg.project.seed))

    out = root / "manifests" / "synth_matched.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {r["id"] for r in read_jsonl(out)}
    if sc.get("engine", "parler") == "tone":
        engine = ToneEngine()
    else:
        from ..utils import pick_device

        engine = ParlerEngine(sc.get("model", "ai4bharat/indic-parler-tts"), pick_device(cfg.project.device))
    stats = {"pairs": 0, "kept_pairs": 0, "rejected": {}}
    from tqdm import tqdm

    # balanced voice assignment: cycle through a shuffled voice list
    order = voices[:]
    rng.shuffle(order)
    cursor = 0
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for pid, en in tqdm(prompts, desc="synthesise pairs", unit="prompt"):
            hi = hi_text.get(pid, "")
            if not hi:
                continue
            chosen = []
            while len(chosen) < min(per, len(voices)):
                v = order[cursor % len(order)]
                cursor += 1
                if v not in chosen:
                    chosen.append(v)
            for v in chosen:
                pair = f"{pid}_{v}"
                ids = {lang: f"synth_{lang}_{pair}" for lang in ("en", "hi")}
                if all(i in have for i in ids.values()):
                    continue
                stats["pairs"] += 1
                style, pace = rng.choice(STYLES), rng.choice(PACES)
                desc = (f"{v}'s voice is {style} and delivered at a {pace} pace, with a very close recording "
                        "that almost has no background noise.")
                seed = rng.randrange(2 ** 31)
                audio, reason = {}, ""
                for lang, text in (("en", en), ("hi", hi)):
                    x = engine(text, desc, seed)  # same voice, same description, same seed
                    ok, reason = _ok(x, text, lang)
                    if not ok:
                        break
                    audio[lang] = rms_normalize(x)
                if len(audio) < 2:  # keep pairs whole, or the pairing guarantee breaks
                    stats["rejected"][reason.split(" ")[0]] = stats["rejected"].get(reason.split(" ")[0], 0) + 1
                    continue
                for lang, text in (("en", en), ("hi", hi)):
                    rel = Path("clips") / "synth" / lang / f"{ids[lang]}.flac"
                    save_flac(root / rel, audio[lang])
                    f.write(json.dumps({
                        "id": ids[lang], "path": rel.as_posix(), "source": f"synth_{lang}", "lang": lang,
                        "label": label_index(cfg, lang), "speaker": f"voice:{v}", "split": split_of[v],
                        "duration": round(len(audio[lang]) / SR, 3), "text": text, "pair": pair,
                        "voice": v, "style": style, "pace": pace, "seed": seed}, ensure_ascii=False) + "\n")
                f.flush()
                stats["kept_pairs"] += 1
    stats["minutes"] = round((time.time() - t0) / 60, 1)
    write_json(root / "synth" / "synth_stats.json", stats)
    log.info("synthesised %d new pairs (%d rejected) in %.1f min -> %s", stats["kept_pairs"],
             stats["pairs"] - stats["kept_pairs"], stats["minutes"], out)
    return out
