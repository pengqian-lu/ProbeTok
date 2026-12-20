"""Regression tests for causal online scoring, precision, FP8 dequant, and strict loading."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache

from probetok.backbones.base import BackboneBundle, dequantize_fp8_state
from probetok.data import attach_tokens, encode_prompt_response, prepare_splits
from probetok.detector import ProbeTokDetector
from probetok.online import OnlineDetectorSession
from probetok.readout import score_head
from probetok.train import cosine_lr, score_response


class _ToyCharTokenizer:
    """Word/space tokenizer that exposes delayed abbreviation splitting boundaries."""

    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces
        self.id_to_piece = {i + 1: p for i, p in enumerate(pieces)}
        self.piece_to_id = {p: i + 1 for i, p in enumerate(pieces)}
        self.eos_token_id = 0

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(self.id_to_piece[int(i)] for i in ids if int(i) in self.id_to_piece)


class _ToyCausalBackbone:
    family = "std"
    has_ple = False

    def core_kwargs(self, core, cache, **kw):
        kw["past_key_values"] = cache
        return kw

    def probe_kernel_context(self):
        from contextlib import nullcontext

        return nullcontext()

    def fused_probe_context(self, q: int):
        from contextlib import nullcontext

        return nullcontext()

    def scale_probe_embedding(self, bundle, rows):
        return rows.to(device=bundle.device, dtype=bundle.dtype)

    def snapshot_cache(self, cache):
        from probetok.cache import snapshot_cache

        return snapshot_cache(cache)

    def restore_cache(self, cache, snap):
        from probetok.cache import restore_cache

        restore_cache(cache, snap)


class _ToyCore(torch.nn.Module):
    """Records exact sequence length seen on every probe call and exposes token ids via K cache."""

    def __init__(self, vocab: int, hidden: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=1, hidden_size=hidden)
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.next_seq: list[int] = []
        self.ptr = 0
        self.probe_seen_lens: list[int] = []
        self.probe_seen_last_toks: list[float] = []

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, **kw):
        prev_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        if input_ids is not None:
            b, t = input_ids.shape
            k = input_ids.float().unsqueeze(1).unsqueeze(-1).expand(b, 1, t, 4).clone()
            v = k.clone()
            if past_key_values is not None:
                past_key_values.update(k, v, layer_idx=0)
            new_len = prev_len + t
            # Prompt occupies position 0; generated[i] occupies position i+1, so next token is next_seq[new_len - 1].
            nxt_idx = new_len - 1
            h = torch.zeros((b, t, self.config.hidden_size), dtype=torch.float32)
            h[:, -1, 0] = float(self.next_seq[nxt_idx]) if 0 <= nxt_idx < len(self.next_seq) else 0.0
            return SimpleNamespace(last_hidden_state=h, hidden_states=(h, h))

        assert inputs_embeds is not None
        q = inputs_embeds.size(1)
        last_tok = float(past_key_values.layers[0].keys[0, 0, -1, 0].item()) if prev_len > 0 else -1.0
        self.probe_seen_lens.append(prev_len)
        self.probe_seen_last_toks.append(last_tok)
        k = torch.full((1, 1, q, 4), -99.0)
        v = k.clone()
        h = torch.full((1, q, self.config.hidden_size), last_tok, dtype=torch.float32)
        if q == 2:
            # Slot 1 corresponds to y_next placed at sequence index `prev_len`.
            cur_val = float(self.next_seq[prev_len - 1]) if 0 <= prev_len - 1 < len(self.next_seq) else 0.0
            nxt_val = float(self.next_seq[prev_len]) if 0 <= prev_len < len(self.next_seq) else 0.0
            k[:, :, 1, 0] = cur_val
            v[:, :, 1, 0] = cur_val
            h[:, 1, 0] = nxt_val
        past_key_values.update(k, v, layer_idx=0)
        return SimpleNamespace(last_hidden_state=h, hidden_states=(h, h))


class _ToyLM(torch.nn.Module):
    def __init__(self, core: _ToyCore) -> None:
        super().__init__()
        self.core = core

    def get_output_embeddings(self):
        def _lm_head(h):
            logits = torch.full((h.size(0), 64), -1e4)
            idx = int(round(float(h[0, 0].item())))
            logits[0, max(0, min(63, idx))] = 1e4
            return logits

        return _lm_head


def _run_toy_case(pieces: list[str], mode: str, threshold: float | None = None) -> dict:
    tok = _ToyCharTokenizer(pieces)
    gen_ids = [tok.piece_to_id[p] for p in pieces]
    core = _ToyCore(vocab=64, hidden=8)
    core.next_seq = gen_ids + [0]
    lm = _ToyLM(core)
    bundle = BackboneBundle(
        backbone=_ToyCausalBackbone(),
        model=lm,
        core=core,
        tokenizer=tok,
        device=torch.device("cpu"),
        dtype=torch.float32,
        hidden_size=8,
        num_layers=1,
        eos_token_ids=(0,),
    )
    det = ProbeTokDetector(hidden_size=8, sigma_emb=0.1, k=1)
    with torch.no_grad():
        det.h_mu.zero_()
        det.h_std.fill_(1.0)
        det.head.weight.zero_()
        det.head.weight[0, 0] = 1.0
        det.head.bias.zero_()
    # Note: score_head returns the last token ID encoded in cache!
    # Prompt has 1 token (id=50); generated tokens are gen_ids at positions 0..len-1.
    sess = OnlineDetectorSession(bundle)
    core.ptr = 0
    return sess.generate_with_detection(
        torch.tensor([[50]]),
        det,
        max_new_tokens=len(gen_ids) + 2,
        mode=mode,
        threshold=threshold,
    )


@pytest.mark.parametrize("mode", ["fused", "separate"])
def test_online_detection_is_strictly_causal_on_delayed_boundaries(mode: str):
    pieces = ["He", " lives", " in", " the", " U.S.", " ", "The", " weather", "."]
    res = _run_toy_case(pieces, mode)
    sents = res["sentences"]
    assert len(sents) == 2
    # Sentence 0 ends at index 4 ("U.S."); its logit encodes the exact last token ID at index 4 (5.0).
    assert sents[0]["tok_end"] == 4
    assert sents[0]["probed_at_tok"] == 4
    assert sents[0]["logit"] == pytest.approx(5.0)
    # Sentence 1 ends at index 8 ("."); its logit encodes token ID 9.0.
    assert sents[1]["tok_end"] == 8
    assert sents[1]["probed_at_tok"] == 8
    assert sents[1]["logit"] == pytest.approx(9.0)


@pytest.mark.parametrize("mode", ["fused", "separate"])
def test_online_detection_first_sentence_causal_with_space(mode: str):
    pieces = ["First.", " ", "Second."]
    res = _run_toy_case(pieces, mode)
    sents = res["sentences"]
    assert len(sents) == 2
    assert sents[0]["tok_end"] == 0 and sents[0]["probed_at_tok"] == 0
    assert sents[0]["logit"] == pytest.approx(1.0)
    assert sents[1]["tok_end"] == 2 and sents[1]["probed_at_tok"] == 2
    assert sents[1]["logit"] == pytest.approx(3.0)


def test_cosine_lr_clamps_past_total_steps():
    assert cosine_lr(total_steps := 100, total_steps, 10, 1e-3) == pytest.approx(0.0)
    assert cosine_lr(120, total_steps, 10, 1e-3) == pytest.approx(0.0)


def test_dequantize_fp8_supports_2d_block_scales():
    w = torch.ones((256, 256), dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    out = dequantize_fp8_state({"w": w, "w_scale_inv": scale})["w"]
    assert out.shape == (256, 256) and out.dtype == torch.float16
    assert float(out[0, 0]) == 1.0 and float(out[0, 200]) == 2.0
    assert float(out[200, 0]) == 3.0 and float(out[200, 200]) == 4.0


def test_prepare_splits_raises_on_missing_label_key(tmp_path):
    p = tmp_path / "sample.jsonl"
    p.write_text(
        '{"global_index": 1, "split": "test", "prompt": "Q?", "response": "A.", '
        '"sentences": [{"sent_index": 0, "start": 0, "end": 2, "text": "A.", "y": 1}]}\n',
        encoding="utf-8",
    )

    class _MinTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return msgs[0]["content"] + " "

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True, return_tensors=None):
            return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    with pytest.raises(KeyError):
        prepare_splits(p, _MinTok(), label_key="nonexistent_key", splits=("test",))


def test_score_head_disables_outer_autocast_on_cpu_and_checks_fp32():
    det = ProbeTokDetector(hidden_size=4, sigma_emb=0.1, k=1)
    with torch.no_grad():
        det.h_mu.zero_()
        det.h_std.fill_(1.0)
    x = torch.randn(2, 4, dtype=torch.float16)
    out = score_head(det, x, use_autocast=False)
    assert out.dtype == torch.float32 and out.shape == (2,)


def test_generate_with_detection_threshold_defaults_to_none():
    pieces = ["First.", " ", "Second."]
    res_none = _run_toy_case(pieces, "fused")
    assert len(res_none["sentences"]) == 2
    assert all(s["flagged"] is None for s in res_none["sentences"])

    thr = 2.0
    res_thr = _run_toy_case(pieces, "fused", threshold=thr)
    assert len(res_thr["sentences"]) == 2
    for s in res_thr["sentences"]:
        assert isinstance(s["flagged"], bool)
        assert s["flagged"] is (s["logit"] >= thr)


class _MinCharTokenizer:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        return msgs[0]["content"] + " "

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True, return_tensors=None):
        return {"input_ids": [1 + (ord(c) % 60) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_attach_tokens_unlabeled_auto_splits_and_sets_minus_one():
    tok = _MinCharTokenizer()
    sample = attach_tokens(
        {"prompt": "Question?", "response": "First sentence. Second sentence."},
        tok,
        require_labels=False,
        pin_memory=False,
    )
    assert sample is not None
    assert sample.global_index == 0
    assert len(sample.sentences) == 2
    assert [s.text for s in sample.sentences] == ["First sentence.", "Second sentence."]
    assert all(s.label == -1 for s in sample.sentences)


def test_prepare_splits_all_and_require_labels_true(tmp_path):
    tok = _MinCharTokenizer()
    p_unlabeled = tmp_path / "unlabeled.jsonl"
    p_unlabeled.write_text(
        '{"prompt": "Q1?", "response": "Alpha. Beta."}\n'
        '{"split": "val", "prompt": "Q2?", "response": "Gamma."}\n',
        encoding="utf-8",
    )
    with pytest.raises(KeyError):
        prepare_splits(p_unlabeled, tok, require_labels=True, splits=("test",))

    got = prepare_splits(p_unlabeled, tok, require_labels=False, splits=("all",))
    assert len(got["all"]) == 2
    assert [s.global_index for s in got["all"]] == [0, 1]
    assert len(got["all"][0].sentences) == 2
    assert all(sent.label == -1 for r in got["all"] for sent in r.sentences)


def test_score_response_unlabeled_returns_expected_keys(monkeypatch):
    import probetok.train as train_mod

    class _DummyRunner:
        def __init__(self, bundle, **kw):
            assert kw.get("truncate_readout") is True

        def forward(self, sample, dets, train=False):
            h = torch.zeros((len(sample.sentences), 4), dtype=torch.float32)
            for i in range(len(sample.sentences)):
                h[i, 0] = float(i + 1)
            return SimpleNamespace(probe_h=[h])

    monkeypatch.setattr(train_mod, "PackedRunner", _DummyRunner)
    bundle = BackboneBundle(
        backbone=_ToyCausalBackbone(),
        model=torch.nn.Identity(),
        core=torch.nn.Identity(),
        tokenizer=_MinCharTokenizer(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        hidden_size=4,
        num_layers=1,
        eos_token_ids=(0,),
    )
    det = ProbeTokDetector(hidden_size=4, sigma_emb=0.1, k=1)
    with torch.no_grad():
        det.h_mu.zero_()
        det.h_std.fill_(1.0)
        det.head.weight.zero_()
        det.head.weight[0, 0] = 1.0
        det.head.bias.zero_()

    out = score_response(bundle, det, "Q?", "One. Two.")
    assert out["prompt"] == "Q?"
    assert out["response"] == "One. Two."
    assert len(out["sentences"]) == 2
    for idx, sent in enumerate(out["sentences"]):
        assert set(sent.keys()) == {"sent_index", "text", "logit", "prob"}
        assert sent["sent_index"] == idx
        assert sent["logit"] == pytest.approx(float(idx + 1))
    assert [s["text"] for s in out["sentences"]] == ["One.", "Two."]


def test_score_response_empty_returns_empty_sentences():
    bundle = BackboneBundle(
        backbone=_ToyCausalBackbone(),
        model=torch.nn.Identity(),
        core=torch.nn.Identity(),
        tokenizer=_MinCharTokenizer(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        hidden_size=4,
        num_layers=1,
        eos_token_ids=(0,),
    )
    det = ProbeTokDetector(hidden_size=4, sigma_emb=0.1, k=1)
    out = score_response(bundle, det, "Q?", "   \n  ")
    assert out == {"prompt": "Q?", "response": "   \n  ", "sentences": []}


def test_unlabeled_leading_whitespace_prefix_recovery_and_skip_empty(tmp_path):
    class _StrictLeadTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return msgs[0]["content"] + "\n"

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True, return_tensors=None):
            # Simulate a tokenizer that merges trailing "\n" with a leading "\n" in response.
            if "\n\n" in text:
                ids = [99] + [1 + (ord(c) % 60) for c in text]
            else:
                ids = [1 + (ord(c) % 60) for c in text]
            return {"input_ids": ids, "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    p = tmp_path / "batch.jsonl"
    p.write_text(
        '{"prompt": "Q1?", "response": "   "}\n'
        '{"prompt": "Q2?", "response": "\\nFirst. Second."}\n',
        encoding="utf-8",
    )
    got = prepare_splits(p, _StrictLeadTok(), require_labels=False, strict=False, splits=("all",))
    assert len(got["all"]) == 1
    rec = got["all"][0]
    assert rec.response == "First. Second."
    assert [s.text for s in rec.sentences] == ["First.", "Second."]
    assert all(s.label == -1 for s in rec.sentences)


def test_train_probetok_saves_ckpt_best(monkeypatch, tmp_path):
    import json
    import probetok.train as train_mod
    from probetok.config import TrainConfig

    class _DummyRunner:
        def __init__(self, bundle, **kw):
            pass

        def forward(self, sample, dets, train=False, sent_ids=None, on_window=None):
            n = len(sample.sentences)
            h = torch.zeros((n, 4), dtype=torch.float32)
            if on_window is not None:
                on_window([(list(range(n)), h)])
            return SimpleNamespace(probe_h=[h])

    eval_calls = {"n": 0}

    def _fake_score_dataset(bundle, det, samples, **kw):
        eval_calls["n"] += 1
        # Epoch 1 val gets 0.50; epoch 2 val gets 1.00; test calls don't matter.
        ep = (eval_calls["n"] + 1) // 2
        is_val = (eval_calls["n"] % 2 == 1)
        out = []
        for samp in samples:
            sents = []
            for s in samp.sentences:
                sc = (0.9 if s.label == 1 else 0.1) if (is_val and ep == 2) else 0.5
                sents.append({"sent_index": s.sent_index, "text": s.text, "y": s.label, "logit": sc, "score": sc})
            out.append({"global_index": samp.global_index, "split": samp.split, "sents": sents})
        return out

    monkeypatch.setattr(train_mod, "PackedRunner", _DummyRunner)
    monkeypatch.setattr(train_mod, "compute_embedding_stats", lambda core: {"sigma_emb_measured": 0.1})
    monkeypatch.setattr(train_mod, "compute_readout_stats", lambda rows, fn, n, seed, floor_frac: (torch.zeros(4), torch.ones(4), {}))
    monkeypatch.setattr(train_mod, "score_dataset", _fake_score_dataset)

    tok = _MinCharTokenizer()
    train_s = [
        attach_tokens({"global_index": 0, "split": "train", "prompt": "Q?", "response": "A. B.", "sentences": [{"start": 0, "end": 2, "text": "A.", "y": 0}, {"start": 3, "end": 5, "text": "B.", "y": 1}]}, tok, pin_memory=False)
    ]
    val_s = [
        attach_tokens({"global_index": 1, "split": "val", "prompt": "Q?", "response": "C. D.", "sentences": [{"start": 0, "end": 2, "text": "C.", "y": 0}, {"start": 3, "end": 5, "text": "D.", "y": 1}]}, tok, pin_memory=False)
    ]
    test_s = [
        attach_tokens({"global_index": 2, "split": "test", "prompt": "Q?", "response": "E. F.", "sentences": [{"start": 0, "end": 2, "text": "E.", "y": 0}, {"start": 3, "end": 5, "text": "F.", "y": 1}]}, tok, pin_memory=False)
    ]
    bundle = BackboneBundle(
        backbone=_ToyCausalBackbone(),
        model=torch.nn.Identity(),
        core=torch.nn.Identity(),
        tokenizer=tok,
        device=torch.device("cpu"),
        dtype=torch.float32,
        hidden_size=4,
        num_layers=1,
        eos_token_ids=(0,),
    )
    cfg = TrainConfig(backbone="ministral3", r6_config="high-wd05", epochs=2, patience=0, warmup_steps=1, batch_sents=4, sigma_emb=0.1, device="cpu")
    summary = train_mod.train_probetok(bundle, train_s, val_s, test_s, cfg, tmp_path / "run")
    assert summary["best_val_epoch"] == 2
    assert summary["best_checkpoint"] == "ckpt_best.pt"
    best_p = tmp_path / "run" / "ckpt_best.pt"
    ep2_p = tmp_path / "run" / "ckpt_epoch02.pt"
    assert best_p.exists() and best_p.read_bytes() == ep2_p.read_bytes()
    disk_summary = json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary["best_checkpoint"] == "ckpt_best.pt"


def test_train_probetok_invalid_val_saves_ckpt_last(monkeypatch, tmp_path):
    import json
    import probetok.train as train_mod
    from probetok.config import TrainConfig

    class _DummyRunner:
        def __init__(self, bundle, **kw):
            pass

        def forward(self, sample, dets, train=False, sent_ids=None, on_window=None):
            n = len(sample.sentences)
            h = torch.zeros((n, 4), dtype=torch.float32)
            if on_window is not None:
                on_window([(list(range(n)), h)])
            return SimpleNamespace(probe_h=[h])

    monkeypatch.setattr(train_mod, "PackedRunner", _DummyRunner)
    monkeypatch.setattr(train_mod, "compute_embedding_stats", lambda core: {"sigma_emb_measured": 0.1})
    monkeypatch.setattr(train_mod, "compute_readout_stats", lambda rows, fn, n, seed, floor_frac: (torch.zeros(4), torch.ones(4), {}))
    monkeypatch.setattr(train_mod, "score_dataset", lambda bundle, det, samples, **kw: [])

    tok = _MinCharTokenizer()
    train_s = [
        attach_tokens({"global_index": 0, "split": "train", "prompt": "Q?", "response": "A. B.", "sentences": [{"start": 0, "end": 2, "text": "A.", "y": 0}, {"start": 3, "end": 5, "text": "B.", "y": 1}]}, tok, pin_memory=False)
    ]
    bundle = BackboneBundle(
        backbone=_ToyCausalBackbone(),
        model=torch.nn.Identity(),
        core=torch.nn.Identity(),
        tokenizer=tok,
        device=torch.device("cpu"),
        dtype=torch.float32,
        hidden_size=4,
        num_layers=1,
        eos_token_ids=(0,),
    )
    cfg = TrainConfig(backbone="ministral3", r6_config="high-wd05", epochs=2, patience=0, warmup_steps=1, batch_sents=4, sigma_emb=0.1, device="cpu")
    run_dir = tmp_path / "run_noval"
    summary = train_mod.train_probetok(bundle, train_s, [], [], cfg, run_dir)
    assert summary["best_val_epoch"] is None
    assert summary["best_checkpoint"] == "ckpt_last.pt"
    assert (run_dir / "ckpt_last.pt").exists()
    assert not (run_dir / "ckpt_best.pt").exists()
    assert (run_dir / "ckpt_last.pt").read_bytes() == (run_dir / "ckpt_epoch02.pt").read_bytes()
    disk_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary["best_checkpoint"] == "ckpt_last.pt"
