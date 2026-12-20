"""Gemma-4 E4B backbone loader with explicit per-layer input (PLE) handling and sliding window."""
from __future__ import annotations

import math
from typing import Any

import torch

from .base import BackboneBundle, CheckpointRemapBackbone, resolve_local_snapshot


def compute_ple_stats(core: Any) -> dict[str, Any]:
    """Compute PLE per-dimension std (`sigma_ple`) and mean table vector (`z_ple_init`)."""
    table = getattr(core, "embed_tokens_per_layer", None)
    if table is None or not hasattr(table, "weight"):
        raise RuntimeError("Gemma-4 core model lacks embed_tokens_per_layer")
    w32 = table.weight.detach().float()
    n_layers = int(getattr(core.config, "num_hidden_layers", 42))
    per_layer_dim = int(getattr(core.config, "hidden_size_per_layer_input", 256))
    mat = w32.view(w32.size(0), n_layers, per_layer_dim)
    sigma_ple = float(mat.std(dim=0, unbiased=False).mean().item())
    mean_vec = mat.mean(dim=0)
    z_ple_init = mean_vec / max(sigma_ple, 1e-8)
    raw_scale = getattr(table, "embed_scale", None)
    if raw_scale is None:
        raw_scale = math.sqrt(float(per_layer_dim))
    elif torch.is_tensor(raw_scale):
        raw_scale = float(raw_scale.detach().float().item())
    return {
        "sigma_ple": sigma_ple,
        "z_ple_init": z_ple_init,
        "ple_n_layers": n_layers,
        "ple_dim": per_layer_dim,
        "ple_embed_scale": float(raw_scale),
        "ple_identity_mean_l2": float(torch.linalg.vector_norm(mean_vec.reshape(-1)).item()),
    }


class Gemma4Backbone(CheckpointRemapBackbone):
    """Loader for `google/gemma-4-E4B-it` extracting the text decoder without vision weights."""

    key_map = [("model.language_model.", "model.")]

    @property
    def text_class(self):
        from transformers import Gemma4ForCausalLM

        return Gemma4ForCausalLM

    def load(
        self,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        attn: str = "auto",
        local_files_only: bool = False,
    ) -> BackboneBundle:
        bundle = super().load(device=device, dtype=dtype, attn="sdpa", local_files_only=local_files_only)
        bundle.sliding_window = int(getattr(bundle.core.config, "sliding_window", 512) or 512)
        return bundle

    @staticmethod
    def dynamic_cache_no_sliding_truncation():
        """Construct an unconfigured `DynamicCache()` retaining full KV history across 4D probe masks."""
        from transformers import DynamicCache

        return DynamicCache()
