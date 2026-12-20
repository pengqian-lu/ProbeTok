#!/usr/bin/env python3
"""Benchmark ProbeTok teacher-forced replay latency: plain vs separate vs masked fused.

This lightweight script replays gold sentence boundaries with caching (without invoking
`lm_head` sampling) and serves as a local sanity benchmark rather than an exact replica of
the paper's full 10% L40 online-decoding measurement reported in Table A31. Pass `--tracker`
to include step-by-step `OnlineSentenceTracker` boundary checking overhead during replay.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from probetok.backbones import get_backbone
from probetok.backbones.base import autocast
from probetok.config import BACKBONES
from probetok.data import ResponseSample, encode_prompt_response, prepare_splits
from probetok.detector import load_checkpoint
from probetok.online import OnlineDetectorSession
from probetok.splitter import OnlineSentenceTracker, split_sentences

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(fn) -> tuple[Any, float]:
    _sync()
    t0 = time.perf_counter()
    out = fn()
    _sync()
    return out, time.perf_counter() - t0


def _synthetic_samples(tokenizer: Any, count: int) -> list[tuple[torch.Tensor, list[int]]]:
    prompt = "Question: Briefly summarize why retrieval-augmented generation reduces but does not eliminate hallucinations."
    response = (
        "Retrieval-augmented generation grounds outputs in external passages retrieved at inference time. "
        "This helps reduce parametric memory guesswork on rare facts. "
        "However, language models can still extrapolate unsupported claims between sentences. "
        "Real-time detection checks each completed sentence as soon as it is generated. "
        "Because only a single probe token is evaluated and rolled back, decoding proceeds seamlessly."
    )
    enc = encode_prompt_response(tokenizer, prompt, response)
    ids = torch.tensor(enc["input_ids"], dtype=torch.long)
    spans = split_sentences(response)
    from probetok.data import sentence_token_span

    ends = []
    for sp in spans:
        tok_span = sentence_token_span(enc["offset_mapping"], enc["prompt_char_len"], int(sp["start"]), int(sp["end"]))
        if tok_span is not None:
            ends.append(int(tok_span[1]))
    item = (ids, sorted(set(ends)), enc["n_prompt"])
    return [item for _ in range(max(count, 1))]


def _prepare_bench_rows(
    tokenizer: Any,
    data_dir: Path | None,
    condition: str,
    limit: int,
) -> list[tuple[torch.Tensor, list[int], int]]:
    if data_dir is None or not data_dir.exists():
        return _synthetic_samples(tokenizer, limit or 4)
    ds_prefix, bb = condition.split("-", 1)
    if ds_prefix == "rt":
        path = data_dir / "base/ragtruth" / f"{bb}.jsonl"
    elif ds_prefix == "tp":
        path = data_dir / "base/triviaplus" / f"{bb}.jsonl"
    else:
        path = data_dir / "closedbook_triviaqa" / f"{bb}.jsonl"
    samples: list[ResponseSample] = prepare_splits(
        path, tokenizer, label_key="y", splits=("test",), limit_per_split=limit or 10
    )["test"]
    rows = []
    for s in samples:
        ends = sorted({int(sent.tok_end) for sent in s.sentences})
        rows.append((s.ids_cpu, ends, int(s.n_prompt)))
    return rows


@torch.no_grad()
def _run_pass(
    session: OnlineDetectorSession,
    detector: Any,
    rows: list[tuple[torch.Tensor, list[int], int]],
    *,
    mode: str,
    prefill_chunk: int = 512,
    use_tracker: bool = False,
) -> tuple[float, dict[tuple[int, int], float]]:
    total_s = 0.0
    logits_out: dict[tuple[int, int], float] = {}
    bundle = session.bundle
    for r_idx, (ids_cpu, ends, n_prompt) in enumerate(rows):
        ids = ids_cpu.unsqueeze(0).to(bundle.device)
        max_end = ends[-1]
        end_set = set(ends)
        cache = session._new_cache()
        tracker = OnlineSentenceTracker(bundle.tokenizer) if (use_tracker and mode != "plain") else None

        def _run_one_response() -> None:
            for a in range(0, n_prompt, prefill_chunk):
                b = min(n_prompt, a + prefill_chunk)
                pos = torch.arange(a, b, device=bundle.device).unsqueeze(0)
                with autocast(bundle.device):
                    bundle.core(
                        **bundle.backbone.core_kwargs(
                            bundle.core, cache, input_ids=ids[:, a:b], position_ids=pos, cache_position=pos.view(-1)
                        )
                    )

            for pos_idx in range(n_prompt, max_end + 1):
                tok_id = int(ids[0, pos_idx].item())
                if tracker is not None:
                    tracker.step_peek(tok_id)
                if mode == "fused" and (pos_idx - 1) in end_set:
                    logits_out[(r_idx, pos_idx - 1)] = session.fused_probe_and_step(cache, detector, tok_id)[0]
                else:
                    t_in = torch.tensor([[tok_id]], device=bundle.device, dtype=torch.long)
                    p_in = torch.tensor([[pos_idx]], device=bundle.device, dtype=torch.long)
                    with autocast(bundle.device):
                        bundle.core(
                            **bundle.backbone.core_kwargs(
                                bundle.core, cache, input_ids=t_in, position_ids=p_in, cache_position=p_in.view(-1)
                            )
                        )
                if pos_idx in end_set and (mode == "separate" or (mode == "fused" and pos_idx == max_end)):
                    logits_out[(r_idx, pos_idx)] = session.check_sentence_separate(cache, detector, restore=True)
                if tracker is not None:
                    tracker.commit_token(tok_id)

        _, dt_resp = _timed(_run_one_response)
        total_s += dt_resp
        del cache
    return total_s, logits_out


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark ProbeTok online latency: plain vs separate vs fused.")
    ap.add_argument("--backbone", choices=tuple(BACKBONES), default="ministral3")
    ap.add_argument("--condition", default=None, help="Condition for default checkpoint & data (e.g. rt-ministral3)")
    ap.add_argument("--variant", choices=("sel", "last"), default="sel")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data", help="Dataset root directory (defaults to ./data; falls back to built-in prompt if missing)")
    ap.add_argument("--limit", type=int, default=8, help="Number of test responses to replay")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tracker", action="store_true", help="Include step-by-step OnlineSentenceTracker overhead")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    cond = args.condition or f"rt-{args.backbone}"
    if args.checkpoint is not None:
        ckpt_path = args.checkpoint
    elif args.variant == "sel":
        ckpt_path = REPO_ROOT / "checkpoints/base_sel" / f"{cond}_i101.pt"
    else:
        ckpt_path = REPO_ROOT / "checkpoints/base_last" / f"{cond}_s58.pt"

    det, _ = load_checkpoint(ckpt_path)
    bundle = get_backbone(args.backbone).load(device=args.device, local_files_only=args.local_files_only)
    det = det.to(bundle.device).eval()
    session = OnlineDetectorSession(bundle)
    rows = _prepare_bench_rows(bundle.tokenizer, args.data_dir, cond, args.limit)
    n_checks = sum(len(ends) for _, ends, _ in rows)

    for _ in range(max(args.warmup, 0)):
        _run_pass(session, det, rows[:1], mode="plain", use_tracker=args.tracker)
        _run_pass(session, det, rows[:1], mode="separate", use_tracker=args.tracker)
        _run_pass(session, det, rows[:1], mode="fused", use_tracker=args.tracker)

    plain_times, sep_times, fused_times = [], [], []
    sep_logits: dict[tuple[int, int], float] = {}
    fused_logits: dict[tuple[int, int], float] = {}
    for _ in range(max(args.reps, 1)):
        tp, _ = _run_pass(session, det, rows, mode="plain", use_tracker=args.tracker)
        ts, ls = _run_pass(session, det, rows, mode="separate", use_tracker=args.tracker)
        tf, lf = _run_pass(session, det, rows, mode="fused", use_tracker=args.tracker)
        plain_times.append(tp)
        sep_times.append(ts)
        fused_times.append(tf)
        sep_logits = ls
        fused_logits = lf

    t_plain = statistics.median(plain_times)
    t_sep = statistics.median(sep_times)
    t_fused = statistics.median(fused_times)
    assert set(sep_logits) == set(fused_logits) and len(sep_logits) == n_checks, (
        f"Probe key mismatch: sep={len(sep_logits)} fused={len(fused_logits)} expected={n_checks}"
    )
    max_diff = max((abs(sep_logits[k] - fused_logits[k]) for k in sorted(sep_logits)), default=0.0)

    report = {
        "backbone": args.backbone,
        "condition": cond,
        "variant": args.variant,
        "tracker_enabled": bool(args.tracker),
        "n_responses": len(rows),
        "n_checks": n_checks,
        "median_plain_s": round(t_plain, 4),
        "median_separate_s": round(t_sep, 4),
        "median_fused_s": round(t_fused, 4),
        "separate_extra_pct": round(100.0 * (t_sep - t_plain) / max(t_plain, 1e-9), 3),
        "fused_extra_pct": round(100.0 * (t_fused - t_plain) / max(t_plain, 1e-9), 3),
        "separate_ms_per_check": round(1000.0 * (t_sep - t_plain) / max(n_checks, 1), 3),
        "fused_ms_per_check": round(1000.0 * (t_fused - t_plain) / max(n_checks, 1), 3),
        "max_abs_logit_diff": round(max_diff, 6),
    }
    print(json.dumps(report, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    del bundle
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
