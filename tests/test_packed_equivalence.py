"""CPU equivalence tests for 4D packed forward, truncated layers, and PLE masking."""
from __future__ import annotations

import torch
import torch.nn as nn

from probetok.backbones.base import truncated_layers
from probetok.detector import ProbeTokDetector
from probetok.packed import build_probe_mask, make_layout, probe_positions


class _DummyAttention(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        q = self.q(x)
        k = self.k(kv)
        v = self.v(kv)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (x.size(-1) ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask.squeeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1)
        return self.o(torch.matmul(attn, v))


class _DummyBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.attn = _DummyAttention(d)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        return x + self.attn(x, kv, mask)


def test_packed_probe_mask_matches_sequential():
    torch.manual_seed(42)
    d = 16
    ctx = torch.randn(1, 10, d)
    ends = [3, 7, 9]
    det0 = ProbeTokDetector(d, sigma_emb=0.1, k=1)
    det1 = ProbeTokDetector(d, sigma_emb=0.1, k=1)
    block = _DummyBlock(d)
    block.eval()

    # Sequential per-sentence scoring with prefix truncation.
    seq_vecs = []
    for det in (det0, det1):
        p_vec = det.probe_rows().view(1, 1, d)
        for end in ends:
            kv = torch.cat([ctx[:, : end + 1, :], p_vec], dim=1)
            out = block(p_vec, kv, mask=None)
            seq_vecs.append(out.squeeze(0).squeeze(0))

    # Packed 4D-masked scoring in one forward pass.
    layout = make_layout(n_groups=2, sent_ids=[0, 1, 2], k=1)
    ends_t = torch.tensor(ends, dtype=torch.long)
    mask = build_probe_mask(layout, ends_t, n_ctx=10)
    pos = probe_positions(layout, ends_t)
    assert pos.tolist() == [4, 8, 10, 4, 8, 10]

    probes = torch.cat(
        [det0.probe_rows().repeat(3, 1), det1.probe_rows().repeat(3, 1)], dim=0
    ).unsqueeze(0)
    kv_all = torch.cat([ctx, probes], dim=1)
    packed_out = block(probes, kv_all, mask=mask).squeeze(0)

    for idx, vec in enumerate(seq_vecs):
        assert torch.allclose(packed_out[idx], vec, atol=1e-5)


def test_truncated_layers_context_bypasses_norm():
    class _Cfg:
        num_hidden_layers = 6

    class _Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(6)])
            self.norm = nn.LayerNorm(8)

        def forward(self, x: torch.Tensor, read_only_check: bool = False):
            hs = [x]
            h = x
            for i in range(self.config.num_hidden_layers):
                h = self.layers[i](h)
                hs.append(h)
            last = self.norm(h)
            return last, hs

    core = _Core().eval()
    x = torch.randn(2, 8)
    full_last, full_hs = core(x)

    with truncated_layers(core, read_layer=3, num_layers=6):
        trunc_out, _ = core(x)
        assert core.config.num_hidden_layers == 3

    assert core.config.num_hidden_layers == 6
    assert not torch.allclose(trunc_out, full_last)
    assert torch.equal(trunc_out, full_hs[3])
