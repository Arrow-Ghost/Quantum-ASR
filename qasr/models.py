"""Spoken-language-ID heads on top of the frozen encoder embedding.

All heads share the same front end where it applies, so any difference in results
comes from the block that differs (review item 2: the full baseline set).

  hybrid    : LayerNorm -> Linear(D, n) -> pi*tanh -> QuantumLayer(n qubits) -> Linear(n, C)
  classical : as hybrid, circuit replaced by a parameter-matched tanh MLP (n -> h -> n)
  fourier   : as hybrid, circuit replaced by its natural classical twin: the truncated
              Fourier basis sin(k z), cos(k z), k = 1..L, that an L-layer RY re-uploading
              circuit can express, followed directly by the output layer
  identity  : as hybrid, circuit removed (z goes straight to the output layer)
  frozen    : as hybrid, circuit parameters drawn at random and never trained
  linear    : LayerNorm -> Linear(D, C); no bottleneck, no circuit

C = number of languages in cfg.data.labels (2 for Hindi/English).
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .config import Config
from .quantum.layer import QuantumLayer

DEFAULT_LABELS = ["hi", "en"]
MODEL_KINDS = ["hybrid", "classical", "fourier", "identity", "frozen", "linear"]


def labels_of(cfg: Config) -> list[str]:
    return list(cfg.data.get("labels") or DEFAULT_LABELS)


class _Front(nn.Module):
    def __init__(self, in_dim: int, n: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(in_dim, n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return math.pi * torch.tanh(self.proj(self.drop(self.norm(x))))


class HybridLID(nn.Module):
    kind = "hybrid"

    def __init__(self, in_dim: int, n_qubits: int, n_layers: int, n_classes: int = 2, entangler: str = "ring",
                 dropout: float = 0.1, backend: str = "auto", device: torch.device | None = None,
                 cuda_threads: int = 256, pl_device: str = "lightning.qubit", frozen: bool = False):
        super().__init__()
        self.front = _Front(in_dim, n_qubits, dropout)
        self.quantum = QuantumLayer(n_qubits, n_layers, entangler, backend, device, cuda_threads, pl_device,
                                    init="random" if frozen else "small")
        if frozen:
            self.kind = "frozen"
            for p in self.quantum.parameters():
                p.requires_grad_(False)
        self.head = nn.Linear(n_qubits, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.quantum(self.front(x)))

    def quantum_parameters(self):
        return [p for p in self.quantum.parameters() if p.requires_grad]


class ClassicalLID(nn.Module):
    kind = "classical"

    def __init__(self, in_dim: int, n_qubits: int, n_layers: int, n_classes: int = 2, dropout: float = 0.1, **_):
        super().__init__()
        n = n_qubits
        hidden = max(2, round((5 * n * n_layers - n) / (2 * n + 1)))  # n->h->n MLP ~ circuit's 5nL params
        self.front = _Front(in_dim, n, dropout)
        self.mlp = nn.Sequential(nn.Linear(n, hidden), nn.Tanh(), nn.Linear(hidden, n), nn.Tanh())
        self.head = nn.Linear(n, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.mlp(self.front(x)))

    def quantum_parameters(self):
        return list(self.mlp.parameters())


class FourierLID(nn.Module):
    kind = "fourier"

    def __init__(self, in_dim: int, n_qubits: int, n_layers: int, n_classes: int = 2, dropout: float = 0.1, **_):
        super().__init__()
        self.front = _Front(in_dim, n_qubits, dropout)
        self.register_buffer("k", torch.arange(1, n_layers + 1, dtype=torch.float32))
        self.head = nn.Linear(2 * n_qubits * n_layers, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.front(x)[:, :, None] * self.k  # [B, n, L]
        return self.head(torch.cat([torch.sin(z), torch.cos(z)], dim=-1).flatten(1))

    def quantum_parameters(self):
        return list(self.head.parameters())


class IdentityLID(nn.Module):
    kind = "identity"

    def __init__(self, in_dim: int, n_qubits: int, n_layers: int, n_classes: int = 2, dropout: float = 0.1, **_):
        super().__init__()
        self.front = _Front(in_dim, n_qubits, dropout)
        self.head = nn.Linear(n_qubits, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.front(x))

    def quantum_parameters(self):
        return []


class LinearLID(nn.Module):
    kind = "linear"

    def __init__(self, in_dim: int, n_qubits: int, n_layers: int, n_classes: int = 2, dropout: float = 0.1, **_):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.norm(x)))

    def quantum_parameters(self):
        return []


def build_model(kind: str, in_dim: int, cfg: Config, device: torch.device) -> nn.Module:
    q = cfg.quantum
    common = dict(in_dim=in_dim, n_qubits=int(q.n_qubits), n_layers=int(q.n_layers),
                  n_classes=len(labels_of(cfg)), dropout=float(cfg.train.dropout))
    if kind in ("hybrid", "frozen"):
        return HybridLID(entangler=q.entangler, backend=q.backend, device=device,
                         cuda_threads=int(q.cuda_block_threads), pl_device=q.get("pennylane_device", "lightning.qubit"),
                         frozen=kind == "frozen", **common).to(device)
    cls = {"classical": ClassicalLID, "fourier": FourierLID, "identity": IdentityLID, "linear": LinearLID}.get(kind)
    if cls is None:
        raise ValueError(f"unknown model kind {kind}; choose from {MODEL_KINDS}")
    return cls(**common).to(device)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _upgrade_state_dict(sd: dict) -> dict:
    """Checkpoints from v1.0 stored norm/drop/proj at the top level."""
    out = {}
    for k, v in sd.items():
        if k.split(".")[0] in ("norm", "proj") and not k.startswith("front."):
            out["front." + k] = v
        else:
            out[k] = v
    return out


def load_lid_checkpoint(path, device: torch.device, backend: str | None = None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    from .config import _wrap

    cfg = _wrap(ckpt["config"])
    if backend:
        cfg.quantum.backend = backend
    model = build_model(ckpt["kind"], ckpt["in_dim"], cfg, device)
    sd = ckpt["state_dict"]
    if ckpt["kind"] != "linear" and not any(k.startswith("front.") for k in sd):
        sd = _upgrade_state_dict(sd)
    model.load_state_dict(sd)
    model.eval()
    return model, ckpt
