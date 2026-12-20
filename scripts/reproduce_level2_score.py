#!/usr/bin/env python3
"""Level-2 GPU re-scoring on 8 Base RAGTruth checkpoints (base_last and base_sel across
all four backbones), verifying numerical agreement (Pearson r >= 0.9999, |delta AUROC| <= 0.0005)
against archived predictions, sequential forward equivalence, and truncated-layer equivalence.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from probetok.backbones import get_backbone
from probetok.config import BACKBONES
from probetok.data import prepare_splits
from probetok.detector import load_checkpoint
from probetok.metrics import roc_auc
from probetok.train import score_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_archived_logits(path: Path) -> dict[int, list[float]]:
    opener = gzip.open if path.suffix == ".gz" else open
    out: dict[int, list[float]] = {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "logits" in r:
                out[int(r["global_index"])] = [float(x) for x in r["logits"]]
            else:
                out[int(r["global_index"])] = [float(s["logit"]) for s in r["sents"]]
    return out


def _pearson(a: list[float], b: list[float]) -> float:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.std() == 0.0 or xb.std() == 0.0:
        return 1.0 if np.allclose(xa, xb) else 0.0
    return float(np.corrcoef(xa, xb)[0, 1])


def verify_backbone(
    backbone_name: str,
    data_dir: Path,
    *,
    limit: int = 0,
    device: str = "cuda",
    local_files_only: bool = False,
    check_seq_limit: int = 8,
    check_trunc: bool = True,
) -> dict[str, dict[str, float]]:
    ckpt_manifest = json.loads((REPO_ROOT / "checkpoints/MANIFEST.json").read_text(encoding="utf-8"))["checkpoints"]
    # Evaluate Base ProbeTok-last (s58) and Base ProbeTok-sel (i101) on rt-<backbone>.
    cond = f"rt-{backbone_name}"
    bundle = get_backbone(backbone_name).load(device=device, local_files_only=local_files_only)
    data_path = data_dir / "base/ragtruth" / f"{backbone_name}.jsonl"
    samples = prepare_splits(data_path, bundle.tokenizer, label_key="y_paper_v0", splits=("test",), limit_per_split=limit)["test"]

    results: dict[str, dict[str, float]] = {}
    for fam, mem in (("base_last", "s58"), ("base_sel", "i101")):
        entry = next(x for x in ckpt_manifest if x["family"] == fam and x["condition"] == cond and x["member"] == mem)
        det, _ = load_checkpoint(REPO_ROOT / entry["path"])
        preds = score_dataset(bundle, det, samples, mode="packed", truncate_readout=False)
        arch = _load_archived_logits(REPO_ROOT / "predictions" / fam / f"{cond}_{mem}.jsonl.gz")

        ys, sc_new, sc_arch = [], [], []
        for r in preds:
            gi = int(r["global_index"])
            a_lgs = arch[gi]
            n_lgs = [float(s["logit"]) for s in r["sents"]]
            assert len(a_lgs) == len(n_lgs), f"Sentence count mismatch on gi={gi}"
            assert all(math.isfinite(x) for x in n_lgs), f"Non-finite recomputed logit on {cond} {fam} gi={gi}"
            assert all(math.isfinite(x) for x in a_lgs), f"Non-finite archived logit on {cond} {fam} gi={gi}"
            ys.extend(int(s["y"]) for s in r["sents"])
            sc_new.extend(n_lgs)
            sc_arch.extend(a_lgs)

        n_pos = sum(ys)
        n_neg = len(ys) - n_pos
        pair_step = 1.0 / max(n_pos * n_neg, 1)
        r_corr = _pearson(sc_new, sc_arch)
        max_abs = max(abs(a - b) for a, b in zip(sc_new, sc_arch))
        row: dict[str, Any] = {
            "n_responses": len(preds),
            "n_sentences": len(ys),
            "pearson_r": r_corr,
            "max_abs_logit_diff": max_abs,
        }
        if n_pos > 0 and n_neg > 0:
            auc_new = roc_auc(ys, sc_new)
            auc_arch = roc_auc(ys, sc_arch)
            row["auroc_rescore"] = auc_new
            row["auroc_archive"] = auc_arch
            row["delta_auroc"] = abs(auc_new - auc_arch)
        else:
            row["auroc_skipped"] = "single_class"

        if check_seq_limit > 0:
            sub = samples[:check_seq_limit]
            seq_preds = score_dataset(bundle, det, sub, mode="sequential", truncate_readout=False)
            seq_flat = [float(s["logit"]) for r in seq_preds for s in r["sents"]]
            pk_flat = [float(s["logit"]) for r in preds[: len(sub)] for s in r["sents"]]
            assert len(seq_flat) == len(pk_flat), f"Packed vs sequential length mismatch on {cond} {fam}"
            assert all(math.isfinite(x) for x in seq_flat), f"Non-finite sequential logit on {cond} {fam}"
            row["packed_vs_seq_max_abs"] = max(abs(a - b) for a, b in zip(pk_flat, seq_flat))
            assert row["packed_vs_seq_max_abs"] <= 0.05, (
                f"{cond} {fam} packed_vs_seq_max_abs={row['packed_vs_seq_max_abs']}"
            )

        if check_trunc and fam == "base_sel":
            sub = samples[: max(check_seq_limit, 8)]
            tr_preds = score_dataset(bundle, det, sub, mode="packed", truncate_readout=True)
            tr_flat = [float(s["logit"]) for r in tr_preds for s in r["sents"]]
            full_flat = [float(s["logit"]) for r in preds[: len(sub)] for s in r["sents"]]
            assert len(tr_flat) == len(full_flat), f"Truncated vs full length mismatch on {cond} {fam}"
            assert all(math.isfinite(x) for x in tr_flat), f"Non-finite truncated logit on {cond} {fam}"
            row["truncated_vs_full_max_abs"] = max(abs(a - b) for a, b in zip(tr_flat, full_flat))
            assert row["truncated_vs_full_max_abs"] <= 1e-3, (
                f"{cond} {fam} truncated_vs_full_max_abs={row['truncated_vs_full_max_abs']}"
            )

        assert row["pearson_r"] >= 0.9999, f"{cond} {fam} r={row['pearson_r']}"
        if "delta_auroc" in row:
            if limit == 0:
                assert row["delta_auroc"] <= 0.0005, f"{cond} {fam} d_auc={row['delta_auroc']}"
            else:
                row["discrete_pair_step"] = pair_step
                tol = max(0.003, 5.0 * pair_step)
                assert row["delta_auroc"] <= tol, f"{cond} {fam} d_auc={row['delta_auroc']} tol={tol}"
        results[f"{cond}/{fam}_{mem}"] = row
    del bundle
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Level-2 GPU checkpoint scoring verification.")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--backbones", nargs="+", choices=tuple(BACKBONES), default=list(BACKBONES))
    ap.add_argument("--limit", type=int, default=0, help="Limit test responses per backbone (0 = full split)")
    ap.add_argument("--seq-limit", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    all_res = {}
    for bb in args.backbones:
        res = verify_backbone(
            bb,
            args.data_dir,
            limit=args.limit,
            device=args.device,
            local_files_only=args.local_files_only,
            check_seq_limit=args.seq_limit,
        )
        all_res.update(res)
        print(json.dumps(res, indent=2), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
