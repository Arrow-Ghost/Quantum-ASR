"""Fair simulator benchmark (review item 6): our kernels vs Qulacs vs PennyLane devices vs PyTorch.

Same circuit (data re-uploading, CNOT ring), same angles, same work: forward <Z_q> for
every qubit plus the gradient of a weighted sum w.r.t. every angle. Each backend first
passes the numerical self-test against the PyTorch reference, so only correct
simulators are timed.

  python -m qasr simbench                           default grid
  python -m qasr simbench --set quantum.n_layers=4  (circuit depth from the config)
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..config import Config, results_dir
from ..utils import get_logger, write_json
from .backends import make_backend
from .circuit import build_reuploading_circuit

log = get_logger("qasr.simbench")

CPU_BACKENDS = ["torch", "cpu_kernel", "qulacs", "pennylane:lightning.qubit", "pennylane:lightning.kokkos",
                "pennylane:default.qubit"]
# pennylane:lightning.gpu is built on NVIDIA cuStateVec (cuQuantum): it is the cuStateVec comparison
GPU_BACKENDS = ["torch", "cuda_kernel", "pennylane:lightning.gpu"]


def _time(be, angles: torch.Tensor, w: torch.Tensor, reps: int, budget_s: float) -> tuple[float, float]:
    cuda = angles.device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    with torch.inference_mode():
        be(angles)  # warm-up / JIT
    a = angles.clone().requires_grad_(True)
    (be(a) * w).sum().backward()
    fwd, both = [], []
    t_start = time.perf_counter()
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            be(angles)
        sync()
        fwd.append(time.perf_counter() - t0)
        a = angles.clone().requires_grad_(True)
        sync()
        t0 = time.perf_counter()
        (be(a) * w).sum().backward()
        sync()
        both.append(time.perf_counter() - t0)
        if time.perf_counter() - t_start > budget_s:
            break
    return float(np.median(fwd)) * 1e3, float(np.median(both)) * 1e3


def run_simbench(cfg: Config, qubits=(4, 6, 8, 10, 12), batches=(1, 256), reps: int = 5,
                 budget_s: float = 20.0) -> dict:
    n_layers = int(cfg.quantum.n_layers)
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    rows = []
    for dev in devices:
        names = GPU_BACKENDS if dev.type == "cuda" else CPU_BACKENDS
        for name in names:
            for n in qubits:
                spec = build_reuploading_circuit(n, n_layers, cfg.quantum.entangler)
                try:
                    be = make_backend(spec, dev, name, int(cfg.quantum.cuda_block_threads))
                except Exception as e:
                    rows.append({"device": dev.type, "backend": name, "qubits": n,
                                 "error": str(e).splitlines()[0][:160]})
                    log.warning("  %-28s %s n=%d unavailable: %s", name, dev.type, n, str(e).splitlines()[0][:100])
                    break  # an unavailable backend is unavailable for every n
                for B in batches:
                    g = torch.Generator().manual_seed(n * 1000 + B)
                    angles = (torch.rand(B, spec.n_angles, generator=g) * 6.283 - 3.1416).to(dev)
                    w = torch.randn(B, n, generator=g).to(dev)
                    fwd, both = _time(be, angles, w, reps, budget_s)
                    rows.append({"device": dev.type, "backend": be.name, "qubits": n, "layers": n_layers,
                                 "gates": spec.n_gates, "batch": B, "forward_ms": round(fwd, 3),
                                 "fwd_bwd_ms": round(both, 3), "samples_per_s_train": round(B / both * 1e3, 1)})
                    log.info("  %-28s %-4s n=%-2d B=%-4d fwd %9.2f ms | fwd+bwd %9.2f ms", be.name, dev.type, n, B,
                             fwd, both)
    out = {"circuit": f"re-uploading, {n_layers} layers, CNOT ring", "rows": rows}
    rd = results_dir(cfg)
    write_json(rd / "simbench.json", out)
    _report(out, rd / "SIMBENCH.md")
    return out


def _report(out: dict, path) -> None:
    ok = [r for r in out["rows"] if "error" not in r]
    lines = ["# Simulator benchmark", "", f"Circuit: {out['circuit']}. Median of repeated runs, milliseconds.", "",
             "| device | backend | qubits | batch | forward | forward + gradient | train samples/s |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(ok, key=lambda r: (r["device"], r["batch"], r["qubits"], r["fwd_bwd_ms"])):
        lines.append(f"| {r['device']} | {r['backend']} | {r['qubits']} | {r['batch']} | {r['forward_ms']:.2f} | "
                     f"{r['fwd_bwd_ms']:.2f} | {r['samples_per_s_train']:.0f} |")
    bad = [r for r in out["rows"] if "error" in r]
    if bad:
        lines += ["", "Unavailable on this machine: " + ", ".join(f"{r['backend']} ({r['device']})" for r in bad)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
