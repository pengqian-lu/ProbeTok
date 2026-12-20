"""Exact KV-cache and hybrid recurrent/conv cache snapshot & rollback primitives."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class CacheSnapshot:
    """In-memory snapshot of dynamic cache length and any recurrent/conv layer states."""

    seq_len: int
    recurrent: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]]


def make_cache(backbone_family: str, core: Any) -> Any:
    """Create the appropriate Transformers `DynamicCache` for `backbone_family`.

    - Hybrid recurrent models (`qwen`) require `DynamicCache(config=...)` so Gated-DeltaNet
      recurrent/conv layers are initialized upfront rather than failing `has_previous_state()`.
    - Sliding-window / full-attention models (`gemma`, `ministral`, `granite`) use an unconfigured
      `DynamicCache()` so Gemma sliding-window layers keep full prefix history across 4D probe masks.
    """
    from transformers import DynamicCache

    if backbone_family == "qwen":
        cfg = getattr(core.config, "text_config", None) or core.config
        return DynamicCache(config=cfg)
    return DynamicCache()


def cache_seq_len(cache: Any) -> int:
    """Return sequence length held in a Transformers cache object across API variants."""
    if hasattr(cache, "get_seq_length"):
        val = cache.get_seq_length()
        if isinstance(val, int) and val > 0:
            return val
    layers = getattr(cache, "layers", None)
    if layers:
        for layer in layers:
            keys = getattr(layer, "keys", None)
            if torch.is_tensor(keys) and keys.numel() > 0:
                return int(keys.shape[-2])
    key_cache = getattr(cache, "key_cache", None)
    if key_cache:
        for keys in key_cache:
            if torch.is_tensor(keys) and keys.numel() > 0:
                return int(keys.shape[-2])
    return 0


def _state_pair(layer: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    conv = getattr(layer, "conv_states", None)
    rec = getattr(layer, "recurrent_states", None)
    c_copy = conv.detach().clone() if torch.is_tensor(conv) else None
    r_copy = rec.detach().clone() if torch.is_tensor(rec) else None
    return c_copy, r_copy


def snapshot_cache(cache: Any, *, clone_kv: bool = False) -> CacheSnapshot:
    """Capture sequence length plus copies of any GDN conv/recurrent state tensors."""
    seq_len = cache_seq_len(cache)
    recurrent: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    for idx, layer in enumerate(getattr(cache, "layers", []) or []):
        c_copy, r_copy = _state_pair(layer)
        if c_copy is not None or r_copy is not None:
            recurrent[idx] = (c_copy, r_copy)
    if clone_kv:
        # Normally unnecessary because cache.crop(seq_len) truncates KV buffers in place,
        # but keeping clone_kv flag mirrors verification checks cleanly.
        for layer in getattr(cache, "layers", []) or []:
            keys = getattr(layer, "keys", None)
            vals = getattr(layer, "values", None)
            if torch.is_tensor(keys):
                layer.keys = keys.detach().clone()
            if torch.is_tensor(vals):
                layer.values = vals.detach().clone()
    return CacheSnapshot(seq_len=seq_len, recurrent=recurrent)


def restore_cache(cache: Any, snap: CacheSnapshot) -> None:
    """Roll back both attention KV caches and any recurrent/conv layer states."""
    seq_len = int(snap.seq_len)
    if hasattr(cache, "crop"):
        cache.crop(seq_len)
    else:
        for idx, layer in enumerate(getattr(cache, "layers", []) or []):
            keys = getattr(layer, "keys", None)
            vals = getattr(layer, "values", None)
            if torch.is_tensor(keys) and keys.shape[-2] > seq_len:
                layer.keys = keys[..., :seq_len, :].contiguous()
            if torch.is_tensor(vals) and vals.shape[-2] > seq_len:
                layer.values = vals[..., :seq_len, :].contiguous()
    for idx, layer in enumerate(getattr(cache, "layers", []) or []):
        if idx in snap.recurrent:
            conv, rec = snap.recurrent[idx]
            if conv is not None:
                layer.conv_states = conv.detach().clone()
            if rec is not None:
                layer.recurrent_states = rec.detach().clone()


def detach_cache_tensors(cache: Any) -> None:
    """Detach any graph-connected cache tensors after training backward."""
    for layer in getattr(cache, "layers", []) or []:
        for attr, val in list(vars(layer).items()):
            if torch.is_tensor(val) and (val.requires_grad or val.grad_fn is not None):
                setattr(layer, attr, val.detach())


def caches_equal(cache_a: Any, cache_b: Any, *, atol: float = 0.0) -> bool:
    """Verify tensor-by-tensor equality of two cache objects (used in restore tests)."""
    if cache_seq_len(cache_a) != cache_seq_len(cache_b):
        return False
    la = getattr(cache_a, "layers", None) or []
    lb = getattr(cache_b, "layers", None) or []
    if len(la) != len(lb):
        return False
    for x, y in zip(la, lb):
        for attr in ("keys", "values", "conv_states", "recurrent_states"):
            ta = getattr(x, attr, None)
            tb = getattr(y, attr, None)
            if (ta is None) != (tb is None):
                return False
            if ta is not None:
                if ta.shape != tb.shape:
                    return False
                if atol == 0.0:
                    if not torch.equal(ta, tb):
                        return False
                elif not torch.allclose(ta, tb, atol=atol, rtol=0.0):
                    return False
    return True
