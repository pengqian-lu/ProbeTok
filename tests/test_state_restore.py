"""Tests verifying exact cache snapshot/rollback without touching weights or external APIs."""
from __future__ import annotations

import torch
from transformers import DynamicCache

from probetok.cache import CacheSnapshot, cache_seq_len, caches_equal, restore_cache, snapshot_cache
from probetok.online import build_fused_two_token_mask


def test_dynamic_cache_snapshot_and_crop():
    cache = DynamicCache()
    k0 = torch.randn(1, 4, 12, 16)
    v0 = torch.randn(1, 4, 12, 16)
    cache.update(k0, v0, layer_idx=0)
    assert cache_seq_len(cache) == 12

    snap = snapshot_cache(cache)
    cache.update(torch.randn(1, 4, 1, 16), torch.randn(1, 4, 1, 16), layer_idx=0)
    assert cache_seq_len(cache) == 13

    restore_cache(cache, snap)
    assert cache_seq_len(cache) == 12
    assert torch.equal(cache.layers[0].keys, k0)
    assert torch.equal(cache.layers[0].values, v0)


def test_hybrid_recurrent_state_rollback():
    class _RecLayer:
        def __init__(self):
            self.keys = None
            self.values = None
            self.conv_states = torch.randn(1, 16, 4)
            self.recurrent_states = torch.randn(1, 4, 8, 8)

    class _HybridCache:
        def __init__(self):
            self.layers = [_RecLayer()]

        def get_seq_length(self):
            return 10

        def crop(self, n):
            pass

    c = _HybridCache()
    orig_conv = c.layers[0].conv_states.clone()
    orig_rec = c.layers[0].recurrent_states.clone()
    snap = snapshot_cache(c)

    c.layers[0].conv_states.add_(5.0)
    c.layers[0].recurrent_states.zero_()
    assert not torch.equal(c.layers[0].conv_states, orig_conv)

    restore_cache(c, snap)
    assert torch.equal(c.layers[0].conv_states, orig_conv)
    assert torch.equal(c.layers[0].recurrent_states, orig_rec)


def test_fused_two_token_mask_isolation():
    m = build_fused_two_token_mask(n_ctx=10)
    assert m.shape == (1, 1, 2, 12)
    # Row 0 (probe) attends to all 10 prefix tokens + itself (10), never y_next (11).
    assert bool(m[0, 0, 0, :10].all())
    assert bool(m[0, 0, 0, 10]) and not bool(m[0, 0, 0, 11])
    # Row 1 (y_next) attends to all 10 prefix tokens + itself (11), never probe (10).
    assert bool(m[0, 0, 1, :10].all())
    assert not bool(m[0, 0, 1, 10]) and bool(m[0, 0, 1, 11])

    mw = build_fused_two_token_mask(n_ctx=10, sliding_window=4)
    assert not bool(mw[0, 0, 0, :7].any())
    assert bool(mw[0, 0, 0, 7:10].all())


def test_caches_equal_helper():
    c1, c2 = DynamicCache(), DynamicCache()
    k = torch.randn(1, 2, 5, 8)
    v = torch.randn(1, 2, 5, 8)
    c1.update(k.clone(), v.clone(), layer_idx=0)
    c2.update(k.clone(), v.clone(), layer_idx=0)
    assert caches_equal(c1, c2)
    c2.layers[0].keys.add_(1.0)
    assert not caches_equal(c1, c2)


def test_qwen_fused_gdn_state_isolation_cpu():
    """Verify Q=2 batch expansion isolates probe slot 0 from y_next slot 1 in GDN states."""
    torch.manual_seed(7)

    class _Layer:
        def __init__(self, conv: torch.Tensor, rec: torch.Tensor) -> None:
            self.conv_states = conv
            self.recurrent_states = rec

    class _Cache:
        def __init__(self, conv: torch.Tensor, rec: torch.Tensor) -> None:
            self.layers = [_Layer(conv, rec)]

    conv0 = torch.randn(1, 8, 4)
    rec0 = torch.randn(1, 2, 4, 4)

    # Single-token baseline on y_next
    c_plain = _Cache(conv0.clone(), rec0.clone())
    y_next_h = torch.randn(1, 1, 8)
    c_plain.layers[0].conv_states = torch.roll(c_plain.layers[0].conv_states, shifts=-1, dims=-1)
    c_plain.layers[0].conv_states[..., -1] = y_next_h[:, 0, :]
    c_plain.layers[0].recurrent_states = 0.9 * c_plain.layers[0].recurrent_states + y_next_h.view(1, 2, 4, 1)

    # Fused Q=2 step: [probe, y_next] along batch dim, then keep only index 1.
    c_fused = _Cache(conv0.clone(), rec0.clone())
    probe_h = torch.randn(1, 1, 8) * 50.0  # Extreme probe perturbation on slot 0
    fused_in = torch.cat([probe_h, y_next_h], dim=1)  # [1, 2, 8]
    q = 2
    layer = c_fused.layers[0]
    layer.conv_states = layer.conv_states.repeat_interleave(q, dim=0)
    layer.recurrent_states = layer.recurrent_states.repeat_interleave(q, dim=0)
    flat_h = fused_in.reshape(1 * q, 1, 8)
    layer.conv_states = torch.roll(layer.conv_states, shifts=-1, dims=-1)
    layer.conv_states[..., -1] = flat_h[:, 0, :]
    layer.recurrent_states = 0.9 * layer.recurrent_states + flat_h.view(q, 2, 4, 1)
    keep = torch.arange(1) * q + (q - 1)
    layer.conv_states = layer.conv_states.index_select(0, keep)
    layer.recurrent_states = layer.recurrent_states.index_select(0, keep)

    assert torch.equal(c_fused.layers[0].conv_states, c_plain.layers[0].conv_states)
    assert torch.equal(c_fused.layers[0].recurrent_states, c_plain.layers[0].recurrent_states)
