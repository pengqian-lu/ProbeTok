"""4D-masked packed forward engine for fast ProbeTok training and offline scoring.

Ports the vectorized multi-sentence / multi-detector forward pass across all four
backbone architectures:
- Full-attention models (`ministral3`, `granite42`) and sliding-window PLE (`gemma4`):
  chunked prompt+response prefill followed by a packed probe query pass with 4D boolean masks.
- Hybrid Gated-DeltaNet + full-attention (`qwen35`): sentence-end recurrent snapshots
  gathered into batched GDN probe steps with shared prefix KV in full-attention layers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch
from transformers import DynamicCache

from .backbones.base import BackboneBundle, attention_impl, autocast, truncated_layers
from .cache import cache_seq_len, detach_cache_tensors, make_cache, restore_cache, snapshot_cache
from .data import ResponseSample
from .detector import ProbeTokDetector
from .readout import select_readout_hidden

EMPTY_CACHE_TOKENS = 8192


@dataclass
class ProbeLayout:
    """Layout of `R = D * S * k` packed probe rows."""

    group: list[int]
    sent: list[int]
    tok: list[int]
    k: int

    @property
    def num_rows(self) -> int:
        return len(self.group)


@dataclass
class PackedForwardResult:
    """Hidden representations returned by `PackedRunner.forward`."""

    sent_ids: list[int]
    probe_h: list[torch.Tensor] = field(default_factory=list)
    last_h: torch.Tensor | None = None
    n_ctx: int = 0
    n_pass: int = 0


def make_layout(n_groups: int, sent_ids: Sequence[int], k: int) -> ProbeLayout:
    """Order probe rows by `(group, sentence, k_token)`."""
    group, sent, tok = [], [], []
    for g in range(n_groups):
        for s in sent_ids:
            for j in range(int(k)):
                group.append(g)
                sent.append(int(s))
                tok.append(j)
    return ProbeLayout(group=group, sent=sent, tok=tok, k=int(k))


def probe_positions(layout: ProbeLayout, ends_t: torch.Tensor) -> torch.Tensor:
    """Return `[R]` RoPE position IDs `end[s] + 1 + j`."""
    sent = torch.tensor(layout.sent, device=ends_t.device, dtype=torch.long)
    tok = torch.tensor(layout.tok, device=ends_t.device, dtype=torch.long)
    return ends_t.index_select(0, sent) + 1 + tok


def build_probe_mask(
    layout: ProbeLayout,
    ends_t: torch.Tensor,
    n_ctx: int,
    *,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Build `[1, 1, R, n_ctx + R]` bool mask (`True` = allowed to attend)."""
    dev = ends_t.device
    n_rows = layout.num_rows
    sent = torch.tensor(layout.sent, device=dev, dtype=torch.long)
    grp = torch.tensor(layout.group, device=dev, dtype=torch.long)
    tok = torch.tensor(layout.tok, device=dev, dtype=torch.long)
    n_s = ends_t.index_select(0, sent)

    kv_pos = torch.arange(n_ctx, device=dev)
    ctx_mask = kv_pos.view(1, -1) <= n_s.view(-1, 1)
    same = (grp.view(-1, 1) == grp.view(1, -1)) & (sent.view(-1, 1) == sent.view(1, -1))
    probe_mask = same & (tok.view(1, -1) <= tok.view(-1, 1))

    if sliding_window is not None:
        pos = n_s + 1 + tok
        win = int(sliding_window)
        ctx_mask = ctx_mask & (kv_pos.view(1, -1) > (pos.view(-1, 1) - win))
        probe_mask = probe_mask & (pos.view(1, -1) > (pos.view(-1, 1) - win))

    full_mask = torch.cat([ctx_mask, probe_mask], dim=1)
    if not bool(full_mask.any(dim=1).all()):
        raise RuntimeError("Probe mask left at least one query row completely masked out")
    return full_mask.view(1, 1, n_rows, n_ctx + n_rows)


class PackedRunner:
    """Packed 4D-masked forward runner over frozen decoder backbones."""

    def __init__(
        self,
        bundle: BackboneBundle,
        *,
        prefill_chunk: int = 512,
        row_window: int = 0,
        truncate_readout: bool = False,
    ) -> None:
        self.bundle = bundle
        self.backbone = bundle.backbone
        self.model = bundle.model
        self.core = bundle.core
        self.device = bundle.device
        self.dtype = bundle.dtype
        self.hidden_size = bundle.hidden_size
        self.num_layers = bundle.num_layers
        self.family = self.backbone.family
        self.sliding_window = bundle.sliding_window
        self.prefill_chunk = max(int(prefill_chunk), 1)
        self.row_window = max(int(row_window), 0)
        self.truncate_readout = bool(truncate_readout)
        self._win_cache: dict[int, int] = {}
        self._qstate: dict[str, object] | None = None
        if self.family == "qwen":
            self._install_qwen_attn()

    def _install_qwen_attn(self) -> None:
        """Wrap Qwen3.5 full-attention layers for shared-prefix batched probe scoring."""
        existing = getattr(self.model, "_probetok_qwen_state", None)
        if existing is not None:
            self._qstate = existing
            return

        import transformers.models.qwen3_5.modeling_qwen3_5 as qmod
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
        state: dict[str, object] = {"on": False, "mask": None, "cache": None}
        self._qstate = state
        setattr(self.model, "_probetok_qwen_state", state)
        wrapped = 0
        for mod in self.model.modules():
            if type(mod).__name__ != "Qwen3_5Attention" or getattr(mod, "_probetok_packed_wrapped", False):
                continue
            orig_fwd = mod.forward

            def fwd(hidden_states, position_embeddings, attention_mask, past_key_values=None, _orig=orig_fwd, _mod=mod, **kw):
                if not state["on"]:
                    return _orig(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kw)
                bsz, seq_len, dim = hidden_states.shape
                hd = _mod.head_dim
                hs = hidden_states.reshape(1, bsz * seq_len, dim)
                cos, sin = position_embeddings
                cos = cos.reshape(1, bsz * seq_len, cos.shape[-1])
                sin = sin.reshape(1, bsz * seq_len, sin.shape[-1])
                q, gate = torch.chunk(_mod.q_proj(hs).view(1, bsz * seq_len, -1, hd * 2), 2, dim=-1)
                gate = gate.reshape(1, bsz * seq_len, -1)
                q = _mod.q_norm(q.reshape(1, bsz * seq_len, -1, hd)).transpose(1, 2)
                k = _mod.k_norm(_mod.k_proj(hs).view(1, bsz * seq_len, -1, hd)).transpose(1, 2)
                v = _mod.v_proj(hs).view(1, bsz * seq_len, -1, hd).transpose(1, 2)
                q, k = qmod.apply_rotary_pos_emb(q, k, cos, sin)
                layer = state["cache"].layers[_mod.layer_idx]
                k_all = torch.cat([layer.keys.detach(), k], dim=-2)
                v_all = torch.cat([layer.values.detach(), v], dim=-2)
                out, _ = sdpa(_mod, q, k_all, v_all, state["mask"], dropout=0.0, scaling=_mod.scaling)
                out = out.reshape(1, bsz * seq_len, -1).contiguous()
                out = out * torch.sigmoid(gate)
                out = _mod.o_proj(out)
                return out.reshape(bsz, seq_len, dim), None

            mod.forward = fwd
            mod._probetok_packed_wrapped = True
            wrapped += 1
        if wrapped == 0:
            raise RuntimeError("No Qwen3_5Attention modules found for packed wrapper")

    def _shared_trunc_layer(self, dets: Sequence[ProbeTokDetector], need_last_h: bool) -> int | None:
        if not self.truncate_readout or need_last_h or not dets:
            return None
        layers = {d.read_layer if (d.read_layer is not None and d.read_layer < self.num_layers) else None for d in dets}
        if len(layers) == 1:
            return next(iter(layers))
        return None

    def prefill_standard(self, ids: torch.Tensor, ends: Sequence[int]) -> tuple[DynamicCache, torch.Tensor, int]:
        """Prefill `[1, N]` tokens in chunks and return `(cache, sentence_end_hidden, n_pass)`."""
        total = int(ids.size(1))
        cache = make_cache(self.family, self.core)
        want = torch.tensor(list(ends), device=ids.device, dtype=torch.long)
        last_rows = torch.empty(len(ends), self.hidden_size, device=ids.device, dtype=self.dtype)
        n_pass = 0
        with torch.no_grad(), autocast(self.device):
            for start in range(0, total, self.prefill_chunk):
                piece = ids[:, start : start + self.prefill_chunk]
                pos = torch.arange(start, start + piece.size(1), device=ids.device)
                kw = self.backbone.core_kwargs(
                    self.core, cache, input_ids=piece, position_ids=pos.unsqueeze(0), cache_position=pos
                )
                out = self.core(**kw)
                cache = out.past_key_values
                hit = (want >= start) & (want < start + piece.size(1))
                if bool(hit.any()):
                    idx = hit.nonzero().view(-1)
                    last_rows[idx] = out.last_hidden_state[0].index_select(0, want[idx] - start).to(self.dtype)
                del out
                n_pass += 1
        return cache, last_rows, n_pass

    def _embed_rows(self, dets: Sequence[ProbeTokDetector], layout: ProbeLayout) -> tuple[torch.Tensor, torch.Tensor | None]:
        per_group: list[torch.Tensor] = []
        per_group_ple: list[torch.Tensor] = []
        for det in dets:
            rows = self.backbone.scale_probe_embedding(self.bundle, det.probe_rows())
            per_group.append(rows)
            ple = det.ple_rows()
            if self.family == "gemma":
                if ple is None:
                    raise RuntimeError("Gemma-4 detector requires learned PLE probe parameters")
                per_group_ple.append(ple.to(device=self.device, dtype=self.dtype))
        grp = torch.tensor(layout.group, device=self.device, dtype=torch.long)
        tok = torch.tensor(layout.tok, device=self.device, dtype=torch.long)
        embeds = torch.stack(per_group, dim=0)[grp, tok]
        ple_all = torch.stack(per_group_ple, dim=0)[grp, tok] if per_group_ple else None
        return embeds, ple_all

    def _windows(self, layout: ProbeLayout) -> list[list[int]]:
        win_limit = self._win_cache.get(layout.num_rows) or self.row_window or layout.num_rows
        win_limit = max(int(win_limit), layout.k)
        units: list[list[int]] = []
        cur_key = None
        cur: list[int] = []
        for r, (g, s) in enumerate(zip(layout.group, layout.sent)):
            if (g, s) != cur_key:
                if cur:
                    units.append(cur)
                cur_key = (g, s)
                cur = []
            cur.append(r)
        if cur:
            units.append(cur)
        wins: list[list[int]] = []
        buf: list[int] = []
        for u in units:
            if buf and len(buf) + len(u) > win_limit:
                wins.append(buf)
                buf = []
            buf.extend(u)
        if buf:
            wins.append(buf)
        return wins

    def _run_windows(
        self,
        layout: ProbeLayout,
        dets: Sequence[ProbeTokDetector],
        sel: Sequence[int],
        train: bool,
        on_window: Callable | None,
        run_fn: Callable,
        trunc_layer: int | None,
    ) -> list[torch.Tensor]:
        collected: list[dict[int, torch.Tensor]] = [{} for _ in dets]
        done_rows: set[int] = set()
        in_backward = [False]
        eff_layers = self.num_layers if trunc_layer is None else int(trunc_layer)
        while True:
            try:
                for win in self._windows(layout):
                    win = [r for r in win if r not in done_rows]
                    if not win:
                        continue
                    sub = ProbeLayout(
                        group=[layout.group[r] for r in win],
                        sent=[layout.sent[r] for r in win],
                        tok=[layout.tok[r] for r in win],
                        k=layout.k,
                    )
                    embeds, ple = self._embed_rows(dets, sub)
                    row_layers = (
                        [None for _ in sub.group]
                        if trunc_layer is not None
                        else [dets[g].read_layer for g in sub.group]
                    )
                    hidden = run_fn(sub, embeds, ple, row_layers)
                    g2: dict[int, tuple[list[int], list[int]]] = {}
                    for i, _r in enumerate(win):
                        if sub.tok[i] != layout.k - 1:
                            continue
                        g2.setdefault(sub.group[i], ([], []))
                        g2[sub.group[i]][0].append(sub.sent[i])
                        g2[sub.group[i]][1].append(i)
                    packed = {
                        g: (ss, hidden.index_select(0, torch.tensor(ii, device=hidden.device, dtype=torch.long)))
                        for g, (ss, ii) in g2.items()
                    }
                    if on_window is not None:
                        in_backward[0] = True
                        on_window(packed)
                        in_backward[0] = False
                        packed = {g: (ss, h.detach()) for g, (ss, h) in packed.items()}
                    for g, (ss, h) in packed.items():
                        for s, vec in zip(ss, h):
                            collected[g][s] = vec
                    done_rows.update(win)
                    del hidden, embeds, ple
                break
            except torch.cuda.OutOfMemoryError:
                if in_backward[0]:
                    raise
                cur = self._win_cache.get(layout.num_rows) or self.row_window or layout.num_rows
                if cur <= layout.k:
                    raise
                self._win_cache[layout.num_rows] = max(layout.k, cur // 2)
                torch.cuda.empty_cache()
        return [torch.stack([collected[g][s] for s in sel], dim=0) for g in range(len(dets))]

    def _run_k_groups(
        self,
        dets: Sequence[ProbeTokDetector],
        sel: Sequence[int],
        train: bool,
        on_window: Callable | None,
        run_fn: Callable,
        trunc_layer: int | None,
    ) -> tuple[list[torch.Tensor], int]:
        order: list[int] = []
        by_k: dict[int, list[int]] = {}
        for idx, det in enumerate(dets):
            if det.k not in by_k:
                by_k[det.k] = []
                order.append(det.k)
            by_k[det.k].append(idx)
        out: list[torch.Tensor | None] = [None] * len(dets)
        n_pass = 0
        for k in order:
            idxs = by_k[k]
            sub_dets = [dets[i] for i in idxs]
            layout = make_layout(len(sub_dets), sel, k)
            cb = None if on_window is None else (lambda p, _idx=idxs: on_window({_idx[g]: v for g, v in p.items()}))
            hs = self._run_windows(layout, sub_dets, sel, train, cb, run_fn, trunc_layer)
            for j, orig_i in enumerate(idxs):
                out[orig_i] = hs[j]
            n_pass += len(self._windows(layout))
        return [x for x in out if x is not None], n_pass

    def _probe_standard(
        self,
        cache: DynamicCache,
        n_ctx: int,
        ends_t: torch.Tensor,
        layout: ProbeLayout,
        embeds: torch.Tensor,
        ple: torch.Tensor | None,
        train: bool,
        row_layers: Sequence[int | None],
    ) -> torch.Tensor:
        pos = probe_positions(layout, ends_t)
        full = build_probe_mask(layout, ends_t, n_ctx)
        mask: object = full
        if self.family == "gemma":
            slide = build_probe_mask(layout, ends_t, n_ctx, sliding_window=self.sliding_window)
            mask = {"full_attention": full, "sliding_attention": slide}
        mid = any(x is not None and int(x) != self.num_layers for x in row_layers)
        kw = self.backbone.core_kwargs(
            self.core,
            cache,
            inputs_embeds=embeds.unsqueeze(0),
            per_layer_inputs=None if ple is None else ple.unsqueeze(0),
            attention_mask=mask,
            position_ids=pos.unsqueeze(0),
            cache_position=torch.arange(n_ctx, n_ctx + embeds.size(0), device=self.device),
            output_hidden_states=mid,
        )
        grad_ctx = torch.enable_grad() if train else torch.no_grad()
        try:
            with grad_ctx, autocast(self.device), attention_impl(self.core.config, "sdpa"):
                out = self.core(**kw)
                hidden = out.last_hidden_state[0]
                if mid:
                    hidden = select_readout_hidden(
                        hidden, [h[0] for h in out.hidden_states], row_layers, self.num_layers
                    )
            del out
        finally:
            cache.crop(n_ctx)
            detach_cache_tensors(cache)
        return hidden

    def _forward_qwen(
        self,
        ids: torch.Tensor,
        n_prompt: int,
        sents,
        sel: Sequence[int],
        dets: Sequence[ProbeTokDetector],
        train: bool,
        need_last_h: bool,
        on_window: Callable | None,
        trunc_layer: int | None,
    ) -> PackedForwardResult:
        # Prefill prompt, then advance sentence by sentence saving GDN recurrent snapshots.
        cache = make_cache(self.family, self.core)
        n_pass = 0
        with torch.no_grad(), autocast(self.device):
            for start in range(0, n_prompt, self.prefill_chunk):
                piece = ids[:, start : min(start + self.prefill_chunk, n_prompt)]
                kw = self.backbone.core_kwargs(self.core, cache, input_ids=piece)
                out = self.core(**kw)
                cache = out.past_key_values
                del out
                n_pass += 1

            last_hs: list[torch.Tensor] = []
            snaps = []
            cur_pos = n_prompt
            for sent in sents:
                end_tok = int(sent.tok_end) + 1
                if end_tok > cur_pos:
                    piece = ids[:, cur_pos:end_tok]
                    kw = self.backbone.core_kwargs(self.core, cache, input_ids=piece)
                    out = self.core(**kw)
                    cache = out.past_key_values
                    last_hs.append(out.last_hidden_state[0, -1, :].detach().to(self.dtype))
                    del out
                    n_pass += 1
                    cur_pos = end_tok
                else:
                    last_hs.append(torch.zeros(self.hidden_size, device=self.device, dtype=self.dtype))
                snaps.append(snapshot_cache(cache))

        n_ctx = cache_seq_len(cache)
        res = PackedForwardResult(sent_ids=list(sel), n_ctx=n_ctx, n_pass=n_pass)
        if need_last_h:
            res.last_h = torch.stack([last_hs[s] for s in sel], dim=0)

        if dets:
            detach_cache_tensors(cache)
            gdn_layers = sorted(snaps[0].recurrent.keys())
            conv_stack = {
                li: torch.cat([sn.recurrent[li][0] for sn in snaps if sn.recurrent[li][0] is not None], dim=0)
                for li in gdn_layers
                if snaps[0].recurrent[li][0] is not None
            }
            rec_stack = {
                li: torch.cat([sn.recurrent[li][1] for sn in snaps if sn.recurrent[li][1] is not None], dim=0)
                for li in gdn_layers
                if snaps[0].recurrent[li][1] is not None
            }
            orig_states = {
                li: (cache.layers[li].conv_states, cache.layers[li].recurrent_states)
                for li in gdn_layers
            }
            ends_t = torch.tensor([int(s.tok_end) for s in sents], device=self.device, dtype=torch.long)

            def run_qwen_win(sub: ProbeLayout, embeds: torch.Tensor, _ple, row_layers):
                rows = sub.num_rows // sub.k
                seg_sent = torch.tensor(sub.sent[:: sub.k], device=self.device, dtype=torch.long)
                for li in gdn_layers:
                    if li in conv_stack:
                        cache.layers[li].conv_states = conv_stack[li].index_select(0, seg_sent)
                    if li in rec_stack:
                        cache.layers[li].recurrent_states = rec_stack[li].index_select(0, seg_sent)
                pos = probe_positions(sub, ends_t).view(rows, sub.k)
                mask = build_probe_mask(sub, ends_t, n_ctx)
                mid = any(x is not None and int(x) != self.num_layers for x in row_layers)
                assert self._qstate is not None
                self._qstate.update({"on": True, "mask": mask, "cache": cache})
                grad_ctx = torch.enable_grad() if train else torch.no_grad()
                try:
                    with grad_ctx, self.backbone.probe_kernel_context(), autocast(self.device):
                        out = self.core(
                            inputs_embeds=embeds.view(rows, sub.k, -1),
                            past_key_values=cache,
                            position_ids=pos,
                            use_cache=True,
                            return_dict=True,
                            output_hidden_states=mid,
                        )
                        hidden = out.last_hidden_state.reshape(rows * sub.k, -1)
                        if mid:
                            hs = [h.reshape(rows * sub.k, -1) for h in out.hidden_states]
                            hidden = select_readout_hidden(hidden, hs, row_layers, self.num_layers)
                    del out
                finally:
                    self._qstate.update({"on": False, "mask": None, "cache": None})
                    for li in gdn_layers:
                        cache.layers[li].conv_states, cache.layers[li].recurrent_states = orig_states[li]
                    detach_cache_tensors(cache)
                return hidden

            probe_h, extra_pass = self._run_k_groups(dets, sel, train, on_window, run_qwen_win, trunc_layer)
            res.probe_h = probe_h
            res.n_pass += extra_pass
            del conv_stack, rec_stack

        del cache
        return res

    def forward(
        self,
        sample: ResponseSample,
        detectors: Sequence[ProbeTokDetector],
        *,
        train: bool,
        sent_ids: Sequence[int] | None = None,
        need_last_h: bool = False,
        on_window: Callable | None = None,
    ) -> PackedForwardResult:
        """Run prefill plus packed probe scoring on one `ResponseSample`."""
        ids = sample.ids_cpu.unsqueeze(0).to(self.device, non_blocking=True)
        if torch.cuda.is_available() and int(ids.size(1)) >= EMPTY_CACHE_TOKENS:
            torch.cuda.empty_cache()

        sel = list(range(len(sample.sentences))) if sent_ids is None else [int(i) for i in sent_ids]
        if not sel:
            raise ValueError("sent_ids must not be empty")
        sents = sample.sentences[: max(sel) + 1]
        if sent_ids is not None:
            ids = ids[:, : int(sents[-1].tok_end) + 1]

        trunc_layer = self._shared_trunc_layer(detectors, need_last_h)
        with truncated_layers(self.core, trunc_layer, self.num_layers):
            if self.family == "qwen":
                return self._forward_qwen(
                    ids, sample.n_prompt, sents, sel, detectors, train, need_last_h, on_window, trunc_layer
                )
            ends_all = [int(s.tok_end) for s in sents]
            cache, last_rows, n_pass = self.prefill_standard(ids, ends_all)
            n_ctx = int(ids.size(1))
            res = PackedForwardResult(sent_ids=sel, n_ctx=n_ctx, n_pass=n_pass)
            if need_last_h:
                sel_t = torch.tensor(sel, device=self.device, dtype=torch.long)
                res.last_h = last_rows.index_select(0, sel_t)
            if detectors:
                ends_t = torch.tensor(ends_all, device=self.device, dtype=torch.long)
                probe_h, extra_pass = self._run_k_groups(
                    detectors,
                    sel,
                    train,
                    on_window,
                    lambda lay, emb, ple, rl: self._probe_standard(cache, n_ctx, ends_t, lay, emb, ple, train, rl),
                    trunc_layer,
                )
                res.probe_h = probe_h
                res.n_pass += extra_pass
            del cache
            return res
