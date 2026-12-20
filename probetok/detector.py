"""ProbeTok detector module: shared probe token embedding and linear readout head."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import torch
import torch.nn as nn


class ProbeTokDetector(nn.Module):
    """Single-token (or k-token) learned probe embedding plus standardized linear head.

    Buffer and parameter names match the released ProbeTok checkpoints:
    `sigma_emb`, `z`, `head.{weight,bias}`, `h_mu`, `h_std`, plus `sigma_ple` and `z_ple`
    for backbones with per-layer input embeddings (Gemma-4).
    """

    def __init__(
        self,
        hidden_size: int,
        sigma_emb: float,
        *,
        k: int = 1,
        read_layer: int | None = None,
        last_h_only: bool = False,
        ple_mode: str | None = None,
        sigma_ple: float | None = None,
        z_ple_init: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        sigma = float(sigma_emb)
        if sigma <= 0.0 or sigma != sigma:
            raise ValueError(f"sigma_emb must be finite and positive, got {sigma_emb!r}")
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.hidden_size = int(hidden_size)
        self.k = int(k)
        self.read_layer: int | None = int(read_layer) if read_layer is not None else None
        self.last_h_only = bool(last_h_only)
        self.ple_mode = ple_mode

        self.register_buffer("sigma_emb", torch.tensor(sigma, dtype=torch.float32))
        self.z = nn.Parameter(
            torch.randn(self.hidden_size) if self.k == 1 else torch.randn(self.k, self.hidden_size)
        )
        if self.last_h_only:
            self.z.requires_grad_(False)
        self.head = nn.Linear(self.hidden_size, 1)

        self.register_buffer("h_mu", torch.zeros(self.hidden_size, dtype=torch.float32))
        self.register_buffer("h_std", torch.ones(self.hidden_size, dtype=torch.float32))

        if ple_mode == "learned":
            if sigma_ple is None or z_ple_init is None:
                raise ValueError("ple_mode='learned' requires sigma_ple and z_ple_init")
            self.register_buffer("sigma_ple", torch.tensor(float(sigma_ple), dtype=torch.float32))
            init = z_ple_init.detach().float().clone()
            if self.k > 1 and init.dim() == 2:
                init = init.unsqueeze(0).repeat(self.k, 1, 1)
            self.z_ple = nn.Parameter(init)
            if self.last_h_only:
                self.z_ple.requires_grad_(False)
        elif ple_mode not in {None, "zero"}:
            raise ValueError(f"Unknown ple_mode={ple_mode!r}")

    @property
    def probe_embedding(self) -> torch.Tensor:
        """Unscaled-to-model probe token embedding (before any backbone embed_scale)."""
        return self.sigma_emb * self.z

    def probe_rows(self) -> torch.Tensor:
        """Return probe embeddings with shape [k, hidden_size] in fp32."""
        emb = self.probe_embedding
        return emb.view(1, -1) if emb.dim() == 1 else emb

    def ple_rows(self) -> torch.Tensor | None:
        """Return per-layer input embeddings with shape [k, L, P] if PLE is enabled."""
        if self.ple_mode != "learned":
            return None
        ident = self.sigma_ple * self.z_ple
        return ident.unsqueeze(0) if ident.dim() == 2 else ident

    def standardize(self, hidden: torch.Tensor) -> torch.Tensor:
        """Normalize hidden states using stored readout statistics."""
        mu = self.h_mu.to(device=hidden.device, dtype=hidden.dtype)
        std = self.h_std.to(device=hidden.device, dtype=hidden.dtype)
        return (hidden - mu) / std

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Score a batch of hidden vectors [N, hidden_size] -> logits [N]."""
        u = self.standardize(hidden.float())
        return self.head(u).reshape(-1)


def load_checkpoint(
    path: str | Path,
    *,
    hidden_size: int | None = None,
    map_location: str | torch.device = "cpu",
    weights_only: bool = True,
) -> tuple[ProbeTokDetector, dict[str, Any]]:
    """Load a stripped release checkpoint (or raw training checkpoint) cleanly."""
    blob = torch.load(Path(path), map_location=map_location, weights_only=weights_only)
    sd = blob.get("detector") or blob.get("det") or blob
    meta = dict(blob.get("metadata") or {})
    if not meta:
        for k in ("backbone", "condition", "family", "member", "seed", "epoch", "read_layer", "n_layers", "r6_config"):
            if k in blob:
                meta[k] = blob[k]
    if meta.get("seed") is None and isinstance(meta.get("member"), str):
        m = re.search(r"([si])(\d+)$", meta["member"])
        if m:
            meta["seed"] = int(m.group(2))
    dim = int(hidden_size or sd["h_mu"].numel())
    sigma_emb = float(sd["sigma_emb"].item())
    ple_mode = "learned" if "z_ple" in sd else None
    sigma_ple = float(sd["sigma_ple"].item()) if ple_mode == "learned" else None
    z_ple_init = torch.zeros_like(sd["z_ple"]) if ple_mode == "learned" else None
    k = 1 if sd["z"].dim() == 1 else int(sd["z"].size(0))

    read_layer = meta.get("read_layer")
    n_layers = meta.get("n_layers")
    if read_layer is not None and n_layers is not None and int(read_layer) == int(n_layers):
        read_layer = None

    det = ProbeTokDetector(
        dim,
        sigma_emb,
        k=k,
        read_layer=int(read_layer) if read_layer is not None else None,
        ple_mode=ple_mode,
        sigma_ple=sigma_ple,
        z_ple_init=z_ple_init,
    )
    det.load_state_dict(sd, strict=True)
    return det, meta
