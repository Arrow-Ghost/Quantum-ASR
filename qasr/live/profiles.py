"""Hardware profiles for the central device.

  gpu : NVIDIA GPU (RTX 4050 laptop, Jetson Orin). fp16 models, IndicConformer on ONNX CUDA,
        distil-Whisper large-v3, custom CUDA quantum kernel.
  cpu : no GPU. Every large model runs in int8:
          English ASR  faster-whisper (CTranslate2) distil-small.en, int8
          Hindi ASR    IndicConformer CTC on ONNX Runtime CPU (or IndicWav2Vec, dynamic int8)
          Translation  IndicTrans2 200M with dynamic int8 Linear layers (torch.ao)
          Quantum LID  C++/OpenMP kernel (or PennyLane lightning.qubit)
        Threads are pinned to the physical cores.

Applied by run_live / benchmark before any model loads; explicit --set values still win
because they are applied after the profile.
"""
from __future__ import annotations

import os

from ..config import Config
from ..utils import get_logger

log = get_logger("qasr.profile")

CPU_PROFILE = {
    "project.device": "cpu",
    "live.english_asr_backend": "faster_whisper",
    "models.faster_whisper_en": "distil-small.en",
    "live.fw_compute_type": "int8",
    "live.hindi_asr_decoding": "ctc",
    "live.mt_int8": True,
    "live.mt_num_beams": 1,
    "quantum.backend": "auto",
}


def _set(cfg: Config, dotted: str, value) -> None:
    node = cfg
    *parents, leaf = dotted.split(".")
    for p in parents:
        node = node[p]
    node[leaf] = value


def physical_cores() -> int:
    try:
        import psutil

        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def apply_profile(cfg: Config, overrides: list[str] | None = None) -> Config:
    profile = cfg.live.get("profile", "gpu")
    if profile == "cpu":
        for k, v in CPU_PROFILE.items():
            _set(cfg, k, v)
        cores = int(cfg.live.get("cpu_threads") or physical_cores())
        cfg.live.cpu_threads = cores
        try:
            import torch

            torch.set_num_threads(cores)
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        os.environ.setdefault("OMP_NUM_THREADS", str(cores))
        log.info("profile cpu: int8 models, %d threads", cores)
    else:
        log.info("profile gpu")
    if overrides:  # user --set wins over the profile
        from ..config import apply_overrides

        apply_overrides(cfg, overrides)
    return cfg
