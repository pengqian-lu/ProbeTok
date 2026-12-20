#!/usr/bin/env python3
"""Verify exact greedy decoding and KV/GDN cache restoration across backbones."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from probetok.backbones import get_backbone
from probetok.config import BACKBONES
from probetok.detector import load_checkpoint
from probetok.online import verify_online_equivalence

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify real-time online decode + cache rollback equivalence.")
    ap.add_argument("--backbones", nargs="+", choices=tuple(BACKBONES), default=list(BACKBONES))
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--check-every", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    manifest = json.loads((REPO_ROOT / "checkpoints/MANIFEST.json").read_text(encoding="utf-8"))["checkpoints"]
    prompt = "Question: Briefly summarize the solar system planets. Answer concisely in two short sentences."

    reports = {}
    for bb in args.backbones:
        cond = f"rt-{bb}"
        for fam, mem in (("base_last", "s58"), ("base_sel", "i101")):
            entry = next(x for x in manifest if x["family"] == fam and x["condition"] == cond and x["member"] == mem)
            det, _ = load_checkpoint(REPO_ROOT / entry["path"])
            bundle = get_backbone(bb).load(device=args.device, local_files_only=args.local_files_only)
            enc = bundle.tokenizer(
                bundle.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
                ),
                add_special_tokens=False,
                return_tensors="pt",
            )["input_ids"]
            rep = verify_online_equivalence(
                bundle, det.to(bundle.device), enc, max_new_tokens=args.max_new_tokens, check_every_tokens=args.check_every
            )
            reports[f"{cond}/{fam}_{mem}"] = rep.__dict__
            print(f"{cond}/{fam}_{mem}: {rep}", flush=True)
            assert rep.n_checks > 0, f"{cond}/{fam} executed zero probe checks!"
            assert rep.tokens_identical, f"{cond}/{fam} separate tokens differed!"
            assert rep.cache_equal_after_rollback, f"{cond}/{fam} cache rollback mismatch!"
            assert rep.max_probe_logit_diff <= 0.05, f"{cond}/{fam} logit diff={rep.max_probe_logit_diff}"
            assert rep.fused_max_next_h_rel_diff <= 0.02, f"{cond}/{fam} h_rel={rep.fused_max_next_h_rel_diff}"
            assert rep.fused_max_cache_rel_diff <= 0.02, f"{cond}/{fam} cache_rel={rep.fused_max_cache_rel_diff}"
            assert rep.fused_continuous_max_h_rel_diff <= 0.02, (
                f"{cond}/{fam} fused_continuous_max_h_rel={rep.fused_continuous_max_h_rel_diff}"
            )
            assert rep.fused_continuous_cache_rel_diff <= 0.02, (
                f"{cond}/{fam} fused_continuous_cache_rel={rep.fused_continuous_cache_rel_diff}"
            )
            if rep.fused_tokens_identical:
                assert rep.fused_final_cache_rel_diff <= 0.02, (
                    f"{cond}/{fam} fused_final_cache_rel={rep.fused_final_cache_rel_diff}"
                )
            else:
                assert (
                    rep.fused_first_diverge_margin is not None and rep.fused_first_diverge_margin < 0.25
                ), (
                    f"{cond}/{fam} continuous fused diverged at step {rep.fused_first_diverge_step} "
                    f"with non-tie margin {rep.fused_first_diverge_margin}"
                )
            del bundle
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
