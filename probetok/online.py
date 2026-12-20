"""Real-time online sentence-level hallucination detection with masked fused decoding
and exact cache restoration.

Two-token fused online step after sentence end `n_s`:
Instead of a separate 1-token forward pass for the probe, `[h_probe, y_next]` can be fed
together through the frozen decoder with a 4D causal mask that isolates `y_next` from `h_probe`
while letting `h_probe` attend to `[0..n_s]`. Both tokens share the same prompt+prefix KV reads,
and the probe entry is dropped immediately after reading its hidden state at layer `l*` (or `L`),
so subsequent generation is mathematically unaffected.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from transformers import DynamicCache

from .backbones.base import BackboneBundle, attention_impl, autocast
from .cache import cache_seq_len, caches_equal, make_cache, restore_cache, snapshot_cache
from .detector import ProbeTokDetector
from .metrics import sigmoid
from .readout import score_head, select_readout_hidden
from .splitter import OnlineSentenceTracker


def build_fused_two_token_mask(
    n_ctx: int,
    *,
    sliding_window: int | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build `[1, 1, 2, n_ctx + 2]` boolean attention mask for `[h_probe, y_next]`.

    - Query row 0 (`h_probe`): attends to context keys `[0..n_ctx-1]` and itself (`n_ctx`).
    - Query row 1 (`y_next`): attends to context keys `[0..n_ctx-1]` and itself (`n_ctx + 1`),
      completely masked from `h_probe` at index `n_ctx`.
    """
    kv = torch.arange(n_ctx, device=device)
    if sliding_window is None:
        ctx_probe = torch.ones((1, n_ctx), device=device, dtype=torch.bool)
        ctx_next = torch.ones((1, n_ctx), device=device, dtype=torch.bool)
    else:
        win = int(sliding_window)
        # Position of both h_probe and y_next is n_ctx.
        vis = kv > (n_ctx - win)
        ctx_probe = vis.unsqueeze(0)
        ctx_next = vis.unsqueeze(0)
    tail = torch.tensor([[True, False], [False, True]], device=device, dtype=torch.bool)
    ctx = torch.cat([ctx_probe, ctx_next], dim=0)
    return torch.cat([ctx, tail], dim=1).view(1, 1, 2, n_ctx + 2)


class OnlineDetectorSession:
    """Real-time single-model generation + sentence-end probe session."""

    def __init__(self, bundle: BackboneBundle) -> None:
        self.bundle = bundle
        self.backbone = bundle.backbone
        self.model = bundle.model
        self.core = bundle.core
        self.tokenizer = bundle.tokenizer
        self.device = bundle.device
        self.dtype = bundle.dtype
        self._gdn_layers: list[int] = []
        if self.backbone.family == "qwen":
            self._gdn_layers = getattr(self.backbone, "gdn_layer_indices")(bundle)

    def _new_cache(self) -> Any:
        return make_cache(self.backbone.family, self.core)

    def _tok_embed_and_ple(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        emb_layer = self.core.get_input_embeddings()
        tok_emb = emb_layer(token_ids).to(dtype=self.dtype)
        ple = None
        if self.backbone.has_ple and hasattr(self.core, "get_per_layer_inputs"):
            ple = self.core.get_per_layer_inputs(token_ids, None).to(dtype=self.dtype)
        return tok_emb, ple

    @torch.no_grad()
    def check_sentence_separate(
        self,
        cache: Any,
        detector: ProbeTokDetector,
        *,
        restore: bool = True,
    ) -> float:
        """Score the immediately preceding sentence via a 1-token forward pass and optional rollback."""
        snap = self.backbone.snapshot_cache(cache) if restore else None
        n_ctx = cache_seq_len(cache)
        emb = self.backbone.scale_probe_embedding(self.bundle, detector.probe_rows()).unsqueeze(0)
        ple = None
        if self.backbone.family == "gemma":
            raw_ple = detector.ple_rows()
            if raw_ple is None:
                raise RuntimeError("Gemma-4 detector requires learned PLE probe weights")
            ple = raw_ple.to(device=self.device, dtype=self.dtype).unsqueeze(0)
        mid = detector.read_layer is not None and int(detector.read_layer) < self.bundle.num_layers
        pos = torch.tensor([[n_ctx]], device=self.device, dtype=torch.long)
        kw = self.backbone.core_kwargs(
            self.core,
            cache,
            inputs_embeds=emb,
            per_layer_inputs=ple,
            position_ids=pos,
            cache_position=pos.view(-1),
            output_hidden_states=mid,
        )
        try:
            with autocast(self.device), self.backbone.probe_kernel_context():
                out = self.core(**kw)
                h = out.last_hidden_state[:, -1, :]
                if mid:
                    h = select_readout_hidden(
                        h, [t[:, -1, :] for t in out.hidden_states], [detector.read_layer], self.bundle.num_layers
                    )
                logit = float(score_head(detector, h, use_autocast=False)[0].item())
        finally:
            if snap is not None:
                self.backbone.restore_cache(cache, snap)
        return logit

    @torch.no_grad()
    def fused_probe_and_step(
        self,
        cache: Any,
        detector: ProbeTokDetector,
        next_token_id: int,
    ) -> tuple[float, torch.Tensor]:
        """Execute masked two-token fused forward `[h_probe, y_next]` across the decoder.

        Runs one masked 2-token step across all four backbones: reads `h_probe` at query
        position 0 (`read_layer`), reads `y_next` hidden state at query position 1, overwrites
        KV slot `n_ctx` with the `y_next` KV entry at `n_ctx + 1`, and crops back to
        `n_ctx + 1`. For `qwen35`, Gated-DeltaNet layers duplicate pre-step recurrent and conv
        states along the batch axis via `fused_probe_context(2)` and retain only index 1
        (`y_next`), keeping the cache equivalent to un-probed single-token decoding.
        """
        n_ctx = cache_seq_len(cache)
        p_emb = self.backbone.scale_probe_embedding(self.bundle, detector.probe_rows()).view(1, 1, -1)
        tok_t = torch.tensor([[next_token_id]], device=self.device, dtype=torch.long)
        y_emb, y_ple = self._tok_embed_and_ple(tok_t)
        embeds = torch.cat([p_emb, y_emb], dim=1)

        ple = None
        if self.backbone.family == "gemma":
            raw_ple = detector.ple_rows()
            if raw_ple is None:
                raise RuntimeError("Gemma-4 detector requires learned PLE probe weights")
            p_ple = raw_ple.to(device=self.device, dtype=self.dtype).view(1, 1, self.bundle.num_layers, -1)
            assert y_ple is not None
            ple = torch.cat([p_ple, y_ple], dim=1)

        full_mask = build_fused_two_token_mask(n_ctx, device=self.device)
        mask: object = full_mask
        if self.backbone.family == "gemma":
            slide_mask = build_fused_two_token_mask(
                n_ctx, sliding_window=self.bundle.sliding_window, device=self.device
            )
            mask = {"full_attention": full_mask, "sliding_attention": slide_mask}

        mid = detector.read_layer is not None and int(detector.read_layer) < self.bundle.num_layers
        pos = torch.tensor([[n_ctx, n_ctx]], device=self.device, dtype=torch.long)
        cache_pos = torch.arange(n_ctx, n_ctx + 2, device=self.device)
        kw = self.backbone.core_kwargs(
            self.core,
            cache,
            inputs_embeds=embeds,
            per_layer_inputs=ple,
            attention_mask=mask,
            position_ids=pos,
            cache_position=cache_pos,
            output_hidden_states=mid,
        )
        with autocast(self.device), attention_impl(self.core.config, "sdpa"), self.backbone.fused_probe_context(2):
            out = self.core(**kw)
            h_probe = out.last_hidden_state[:, 0, :]
            if mid:
                h_probe = select_readout_hidden(
                    h_probe, [t[:, 0, :] for t in out.hidden_states], [detector.read_layer], self.bundle.num_layers
                )
            h_next = out.last_hidden_state[:, 1, :].detach()
            logit = float(score_head(detector, h_probe, use_autocast=False)[0].item())

        # Overwrite probe slot `n_ctx` with `y_next` KV entry and crop back to `n_ctx + 1`.
        for layer in getattr(cache, "layers", []) or []:
            keys = getattr(layer, "keys", None)
            vals = getattr(layer, "values", None)
            if torch.is_tensor(keys) and keys.shape[-2] == n_ctx + 2:
                keys[..., n_ctx : n_ctx + 1, :].copy_(keys[..., n_ctx + 1 : n_ctx + 2, :])
            if torch.is_tensor(vals) and vals.shape[-2] == n_ctx + 2:
                vals[..., n_ctx : n_ctx + 1, :].copy_(vals[..., n_ctx + 1 : n_ctx + 2, :])
        if hasattr(cache, "crop"):
            cache.crop(n_ctx + 1)
        return logit, h_next

    @torch.no_grad()
    def _score_exact_prefix_causal(
        self,
        prompt_ids: torch.Tensor,
        prefix_generated: Sequence[int],
        detector: ProbeTokDetector,
    ) -> float:
        """Strictly causal fallback scoring `[prompt_ids, prefix_generated]` with zero future tokens."""
        tmp_cache = self._new_cache()
        if prefix_generated:
            gen_t = torch.tensor([list(prefix_generated)], device=self.device, dtype=torch.long)
            ids = torch.cat([prompt_ids, gen_t], dim=1)
        else:
            ids = prompt_ids
        pos = torch.arange(ids.size(1), device=self.device).unsqueeze(0)
        with autocast(self.device):
            self.core(
                **self.backbone.core_kwargs(
                    self.core, tmp_cache, input_ids=ids, position_ids=pos, cache_position=pos.view(-1)
                )
            )
        try:
            return self.check_sentence_separate(tmp_cache, detector, restore=False)
        finally:
            del tmp_cache

    @torch.no_grad()
    def generate_with_detection(
        self,
        prompt_ids: torch.Tensor,
        detector: ProbeTokDetector,
        *,
        max_new_tokens: int = 256,
        mode: str = "fused",
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Generate greedily while scoring each completed sentence strictly causally.

        In `fused` mode (recommended), `OnlineSentenceTracker` triggers single-forward-pass
        masked two-token probes `[h_probe, y_next]` at candidate sentence boundaries. In
        `separate` mode, a 1-token probe forward + cache rollback runs at candidate boundaries.
        If confirmation is delayed past a sentence end that was not speculatively probed, the
        detector re-scores the exact prefix `[prompt, generated[:tok_end + 1]]` rather than
        reading future tokens from the advanced cache.

        ProbeTok is trained with class-balanced `pos_weight`, so `logit` (and `prob = sigmoid(logit)`)
        is an uncalibrated ranking score rather than a calibrated probability. Leave `threshold=None`
        to return continuous scores with `flagged=None`, or pass a logit cutoff tuned on your
        validation set (e.g., via `probetok.metrics.tune_threshold_max_f1`).
        """
        if mode not in ("fused", "separate"):
            raise ValueError(f"Unknown online detection mode {mode!r}; expected 'fused' or 'separate'")
        detector = detector.to(self.device).eval()
        lm_head = self.model.get_output_embeddings()
        if lm_head is None:
            raise RuntimeError("Backbone lacks output lm_head")

        cache = self._new_cache()
        ids = prompt_ids.to(device=self.device, dtype=torch.long)
        pos = torch.arange(ids.size(1), device=self.device).unsqueeze(0)
        with autocast(self.device):
            out = self.core(**self.backbone.core_kwargs(self.core, cache, input_ids=ids, position_ids=pos))
            last_h = out.last_hidden_state[:, -1, :]
            next_tok = int(lm_head(last_h).argmax(dim=-1).item())

        eos_set = set(int(x) for x in self.bundle.eos_token_ids)
        tracker = OnlineSentenceTracker(self.tokenizer)
        probe_by_tok: dict[int, float] = {}
        sentence_scores: list[dict[str, Any]] = []
        generated: list[int] = []
        n_probes = 0
        n_speculative_probes = 0
        n_causal_rechecks = 0

        def _record_confirmed(items: list[dict[str, Any]], cache_last_tok: int | None) -> None:
            nonlocal n_probes, n_causal_rechecks
            for item in items:
                t_end = int(item["tok_end"])
                if t_end in probe_by_tok:
                    lg = probe_by_tok[t_end]
                elif cache_last_tok is not None and t_end == cache_last_tok:
                    lg = self.check_sentence_separate(cache, detector, restore=True)
                    probe_by_tok[t_end] = lg
                    n_probes += 1
                else:
                    lg = self._score_exact_prefix_causal(ids, generated[: t_end + 1], detector)
                    probe_by_tok[t_end] = lg
                    n_probes += 1
                    n_causal_rechecks += 1
                sentence_scores.append(
                    {
                        "sent_index": int(item["sent_index"]),
                        "text": str(item["text"]),
                        "tok_end": t_end,
                        "probed_at_tok": t_end,
                        "logit": float(lg),
                        "prob": float(sigmoid(float(lg))),
                        "flagged": None if threshold is None else bool(lg >= float(threshold)),
                    }
                )

        for _ in range(int(max_new_tokens)):
            if next_tok in eos_set:
                break
            should_probe, prev_idx, newly = tracker.step_peek(next_tok)
            newly_ends = {int(item["tok_end"]) for item in newly}
            if mode == "separate" and should_probe:
                assert prev_idx is not None
                if prev_idx not in probe_by_tok:
                    lg_now = self.check_sentence_separate(cache, detector, restore=True)
                    probe_by_tok[prev_idx] = lg_now
                    n_probes += 1
                    if prev_idx not in newly_ends:
                        n_speculative_probes += 1
            if mode == "separate" and newly:
                _record_confirmed(newly, cache_last_tok=prev_idx)

            if mode == "fused" and should_probe:
                assert prev_idx is not None
                lg_fused, next_h = self.fused_probe_and_step(cache, detector, next_tok)
                probe_by_tok[prev_idx] = lg_fused
                n_probes += 1
                if prev_idx not in newly_ends:
                    n_speculative_probes += 1
                if newly:
                    _record_confirmed(newly, cache_last_tok=None)
            else:
                n_ctx = cache_seq_len(cache)
                t_in = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
                p_in = torch.tensor([[n_ctx]], device=self.device, dtype=torch.long)
                with autocast(self.device):
                    step_out = self.core(
                        **self.backbone.core_kwargs(
                            self.core, cache, input_ids=t_in, position_ids=p_in, cache_position=p_in.view(-1)
                        )
                    )
                    next_h = step_out.last_hidden_state[:, -1, :].detach()
                if mode == "fused" and newly:
                    _record_confirmed(newly, cache_last_tok=None)

            tracker.commit_token(next_tok)
            generated.append(next_tok)
            with autocast(self.device):
                next_tok = int(lm_head(next_h).argmax(dim=-1).item())

        tail_sents = tracker.finish()
        if tail_sents:
            _record_confirmed(tail_sents, cache_last_tok=len(generated) - 1)

        del cache
        return {
            "generated_token_ids": generated,
            "response_text": tracker.text,
            "sentences": sentence_scores,
            "n_probe_calls": n_probes,
            "n_speculative_probes": n_speculative_probes,
            "n_causal_rechecks": n_causal_rechecks,
        }


@dataclass
class OnlineEquivalenceReport:
    """Verification report checking plain greedy decode vs real-time ProbeTok decode."""

    tokens_identical: bool
    n_tokens: int
    n_checks: int
    max_probe_logit_diff: float
    cache_equal_after_rollback: bool
    fused_max_next_h_rel_diff: float = 0.0
    fused_max_cache_rel_diff: float = 0.0
    fused_tokens_identical: bool = False
    fused_final_cache_rel_diff: float = 0.0
    fused_continuous_max_h_rel_diff: float = 0.0
    fused_continuous_cache_rel_diff: float = 0.0
    fused_first_diverge_step: int | None = None
    fused_first_diverge_margin: float | None = None


def _cache_max_rel_l2(cache_a: Any, cache_b: Any) -> float:
    """Return max relative L2 difference over all tensors in two caches."""
    if cache_seq_len(cache_a) != cache_seq_len(cache_b):
        return float("inf")
    la = getattr(cache_a, "layers", None) or []
    lb = getattr(cache_b, "layers", None) or []
    if len(la) != len(lb):
        return float("inf")
    worst = 0.0
    for xa, xb in zip(la, lb):
        for attr in ("keys", "values", "conv_states", "recurrent_states"):
            ta = getattr(xa, attr, None)
            tb = getattr(xb, attr, None)
            if (ta is None) != (tb is None):
                return float("inf")
            if ta is not None:
                if ta.shape != tb.shape:
                    return float("inf")
                diff = float((ta.float() - tb.float()).norm().item())
                denom = max(float(tb.float().norm().item()), 1e-8)
                worst = max(worst, diff / denom)
    return worst


@torch.no_grad()
def verify_online_equivalence(
    bundle: BackboneBundle,
    detector: ProbeTokDetector,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 32,
    check_every_tokens: int = 8,
) -> OnlineEquivalenceReport:
    """Compare un-probed greedy decoding against separate rollback and fused ProbeTok steps."""
    session = OnlineDetectorSession(bundle)
    lm_head = bundle.model.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError("Backbone lacks output lm_head")

    def _prefill_and_first() -> tuple[Any, int, float]:
        cache = session._new_cache()
        ids = prompt_ids.to(device=bundle.device, dtype=torch.long)
        pos = torch.arange(ids.size(1), device=bundle.device).unsqueeze(0)
        with autocast(bundle.device):
            out = bundle.core(**bundle.backbone.core_kwargs(bundle.core, cache, input_ids=ids, position_ids=pos))
            last_h = out.last_hidden_state[:, -1, :]
            logits = lm_head(last_h).float()[0]
            top2 = torch.topk(logits, 2).values
            margin = float((top2[0] - top2[1]).item())
            next_tok = int(logits.argmax().item())
        return cache, next_tok, margin

    def _step_one(cache: Any, token_id: int) -> torch.Tensor:
        n_ctx = cache_seq_len(cache)
        t_in = torch.tensor([[token_id]], device=bundle.device, dtype=torch.long)
        p_in = torch.tensor([[n_ctx]], device=bundle.device, dtype=torch.long)
        with autocast(bundle.device):
            out = bundle.core(
                **bundle.backbone.core_kwargs(
                    bundle.core, cache, input_ids=t_in, position_ids=p_in, cache_position=p_in.view(-1)
                )
            )
            return out.last_hidden_state[:, -1, :]

    def _run_separate(with_probe: bool) -> tuple[list[int], Any, list[torch.Tensor], list[float]]:
        cache, next_tok, first_margin = _prefill_and_first()
        generated = [next_tok]
        h_list: list[torch.Tensor] = []
        margins: list[float] = [first_margin]
        for step in range(1, max_new_tokens):
            if with_probe and (step % check_every_tokens == 0):
                session.check_sentence_separate(cache, detector, restore=True)
            last_h = _step_one(cache, next_tok)
            h_list.append(last_h.detach())
            with autocast(bundle.device):
                logits = lm_head(last_h).float()[0]
                top2 = torch.topk(logits, 2).values
                margins.append(float((top2[0] - top2[1]).item()))
                next_tok = int(logits.argmax().item())
            generated.append(next_tok)
        return generated, cache, h_list, margins

    def _run_fused() -> tuple[list[int], Any]:
        cache, next_tok, _ = _prefill_and_first()
        generated = [next_tok]
        for step in range(1, max_new_tokens):
            if step % check_every_tokens == 0:
                _, last_h = session.fused_probe_and_step(cache, detector, next_tok)
            else:
                last_h = _step_one(cache, next_tok)
            with autocast(bundle.device):
                next_tok = int(lm_head(last_h).argmax(dim=-1).item())
            generated.append(next_tok)
        return generated, cache

    def _run_fused_continuous_teacher_forced(
        ref_toks: list[int], ref_h: list[torch.Tensor], ref_cache: Any
    ) -> tuple[float, float]:
        cache, _, _ = _prefill_and_first()
        max_h_diff = 0.0
        for step in range(1, max_new_tokens):
            tok_id = ref_toks[step - 1]
            if step % check_every_tokens == 0:
                _, last_h = session.fused_probe_and_step(cache, detector, tok_id)
            else:
                last_h = _step_one(cache, tok_id)
            hp = ref_h[step - 1]
            h_rel = float((last_h.float() - hp.float()).norm().item() / max(float(hp.float().norm().item()), 1e-8))
            max_h_diff = max(max_h_diff, h_rel)
        return max_h_diff, _cache_max_rel_l2(cache, ref_cache)

    if max_new_tokens <= check_every_tokens:
        raise ValueError(
            f"max_new_tokens ({max_new_tokens}) must exceed check_every_tokens ({check_every_tokens}) so at least one probe runs"
        )

    plain_toks, plain_cache, plain_h_list, plain_margins = _run_separate(with_probe=False)
    sep_toks, sep_cache, _, _ = _run_separate(with_probe=True)
    fused_toks, fused_cache = _run_fused()
    cont_max_h_rel, cont_cache_rel = _run_fused_continuous_teacher_forced(plain_toks, plain_h_list, plain_cache)
    cache_ok = caches_equal(sep_cache, plain_cache, atol=0.0)
    fused_final_cache_rel = _cache_max_rel_l2(fused_cache, plain_cache)

    first_div_step: int | None = None
    first_div_margin: float | None = None
    for idx, (pt, ft) in enumerate(zip(plain_toks, fused_toks)):
        if pt != ft:
            first_div_step = idx
            first_div_margin = plain_margins[idx]
            break

    # Verify masked fused two-token isolation against plain 1-token decoding from identical pre-step state.
    c_ref, _, _ = _prefill_and_first()
    n_checks = 0
    max_logit_diff = 0.0
    max_h_rel = 0.0
    max_c_rel = 0.0
    for step in range(1, max_new_tokens):
        tok_id = plain_toks[step - 1]
        if step % check_every_tokens == 0:
            c_fork = copy.deepcopy(c_ref)
            h_plain = _step_one(c_ref, tok_id)
            lg_sep = session.check_sentence_separate(c_fork, detector, restore=True)
            lg_fused, h_fused = session.fused_probe_and_step(c_fork, detector, tok_id)
            n_checks += 1
            max_logit_diff = max(max_logit_diff, abs(lg_fused - lg_sep))
            h_rel = float((h_fused.float() - h_plain.float()).norm().item() / max(float(h_plain.float().norm().item()), 1e-8))
            max_h_rel = max(max_h_rel, h_rel)
            max_c_rel = max(max_c_rel, _cache_max_rel_l2(c_fork, c_ref))
        else:
            _step_one(c_ref, tok_id)

    return OnlineEquivalenceReport(
        tokens_identical=(plain_toks == sep_toks),
        n_tokens=len(plain_toks),
        n_checks=n_checks,
        max_probe_logit_diff=float(max_logit_diff),
        cache_equal_after_rollback=bool(cache_ok),
        fused_max_next_h_rel_diff=float(max_h_rel),
        fused_max_cache_rel_diff=float(max_c_rel),
        fused_tokens_identical=(plain_toks == fused_toks),
        fused_final_cache_rel_diff=float(fused_final_cache_rel),
        fused_continuous_max_h_rel_diff=float(cont_max_h_rel),
        fused_continuous_cache_rel_diff=float(cont_cache_rel),
        fused_first_diverge_step=first_div_step,
        fused_first_diverge_margin=first_div_margin,
    )
