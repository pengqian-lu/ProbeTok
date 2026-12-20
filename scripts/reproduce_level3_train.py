#!/usr/bin/env python3
"""Level-3 verification: train ProbeTok-sel (packed) and internal Last-H readouts from scratch."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

REPO_ROOT = Path(__file__).resolve().parents[1]

from probetok.backbones import get_backbone
from probetok.config import (
    BACKBONES,
    DEFAULT_R6_CONFIG,
    DEFAULT_SELECTED_LAYERS,
    EMB_STD,
    LASTH_SELECTED_LAYERS,
    TrainConfig,
)
from probetok.data import prepare_splits
from probetok.lasth import LASTH_MODES, extract_lasth_features, scan_lasth_layers, train_lasth_head
from probetok.train import train_probetok


def main() -> int:
    ap = argparse.ArgumentParser(description="Level-3 from-scratch training reproduction.")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--backbone", choices=tuple(BACKBONES), default="ministral3")
    ap.add_argument("--dataset", choices=("ragtruth", "triviaplus", "expanded_ragtruth", "closedbook"), default="ragtruth")
    ap.add_argument("--label-key", choices=("y", "y_paper_v0"), default="y")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--truncate-layers", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=58)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--with-lasth", action="store_true")
    ap.add_argument("--lasth-layer", type=int, default=None, help="Override Last-H selected_layer (defaults to LASTH_SELECTED_LAYERS)")
    ap.add_argument("--lasth-scan-layers", action="store_true", help="Run 1-SE DeLong layer scan for Last-H selected_layer")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--sigma-emb",
        default=None,
        help="Optional probe embedding scale override: 'paper' for Table A4 rounded value or a positive float (default: dynamic measured).",
    )
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    sigma_override: float | None = None
    if args.sigma_emb is not None:
        if str(args.sigma_emb).lower() == "paper":
            sigma_override = float(EMB_STD[args.backbone])
        else:
            sigma_override = float(args.sigma_emb)
            if sigma_override <= 0.0:
                raise SystemExit(f"--sigma-emb must be positive, got {args.sigma_emb!r}")

    prefix_map = {"ragtruth": "rt", "triviaplus": "tp", "expanded_ragtruth": "rt", "closedbook": "cb"}
    cond = f"{prefix_map[args.dataset]}-{args.backbone}"
    bundle = get_backbone(args.backbone).load(device=args.device, local_files_only=args.local_files_only)

    if args.dataset == "expanded_ragtruth":
        tv_path = args.data_dir / "expanded_ragtruth" / args.backbone / "trainval.jsonl.gz"
        test_path = args.data_dir / "base/ragtruth" / f"{args.backbone}.jsonl"
        tv_splits = prepare_splits(
            tv_path,
            bundle.tokenizer,
            label_key="y",
            splits=("train", "val"),
            limit_per_split=args.limit,
        )
        test_splits = prepare_splits(
            test_path,
            bundle.tokenizer,
            label_key=args.label_key,
            splits=("test",),
            limit_per_split=args.limit,
        )
        splits = {"train": tv_splits["train"], "val": tv_splits["val"], "test": test_splits["test"]}
        train_label_key, val_label_key, test_label_key = "y (V0 expanded)", "y (V0 expanded)", args.label_key
    elif args.dataset == "closedbook":
        data_path = args.data_dir / "closedbook_triviaqa" / f"{args.backbone}.jsonl"
        splits = prepare_splits(
            data_path,
            bundle.tokenizer,
            label_key="y",
            splits=("train", "val", "test"),
            limit_per_split=args.limit,
        )
        train_label_key = val_label_key = test_label_key = "y"
    else:
        data_path = args.data_dir / "base" / args.dataset / f"{args.backbone}.jsonl"
        splits = prepare_splits(
            data_path,
            bundle.tokenizer,
            label_key=args.label_key,
            splits=("train", "val", "test"),
            limit_per_split=args.limit,
        )
        train_label_key = val_label_key = test_label_key = args.label_key

    cfg = TrainConfig(
        backbone=args.backbone,
        r6_config=DEFAULT_R6_CONFIG[cond],
        read_layer=DEFAULT_SELECTED_LAYERS[cond],
        truncate_layers=args.truncate_layers,
        mode="packed",
        seed=args.seed,
        epochs=args.epochs,
        patience=4,
        label_key=args.label_key,
        sigma_emb=sigma_override,
        device=args.device,
    )
    pt_summary = train_probetok(
        bundle, splits["train"], splits["val"], splits["test"], cfg, args.out / f"probetok_sel_{cond}_s{args.seed}"
    )

    report = {
        "condition": cond,
        "label_key": args.label_key,
        "train_label_key": train_label_key,
        "val_label_key": val_label_key,
        "test_label_key": test_label_key,
        "sigma_emb_override": sigma_override,
        "probetok_sel": {
            k: pt_summary[k]
            for k in ("best_val_epoch", "best_val_auc", "test_auc", "sigma_emb_measured", "sigma_emb_used")
        },
    }
    if args.with_lasth:
        all_samples = splits["train"] + splits["val"] + splits["test"]
        wd_head = 0.1 if "wd01" in DEFAULT_R6_CONFIG[cond] else 0.5
        report["lasth"] = {}
        for mode in LASTH_MODES:
            if mode == "selected_layer" and args.lasth_scan_layers:
                scan_res = scan_lasth_layers(
                    bundle,
                    splits["train"],
                    splits["val"],
                    splits["test"],
                    seed=args.seed,
                    weight_decay=wd_head,
                    epochs=args.epochs,
                    device=bundle.device,
                    out_dir=args.out / f"lasth_{mode}_{cond}_s{args.seed}",
                )
                report["lasth"][mode] = {
                    "pick_layer": scan_res["pick_layer"],
                    "best_layer": scan_res["best_layer"],
                    "se": scan_res["se"],
                    "candidates": scan_res["candidates"],
                    "best_val_epoch": scan_res["best_val_epoch"],
                    "best_val_auc": scan_res["pick_val_auc"],
                    "test_auc": scan_res["test_auc"],
                }
                continue
            sel_layer = args.lasth_layer if args.lasth_layer is not None else LASTH_SELECTED_LAYERS[cond]
            feats = extract_lasth_features(bundle, all_samples, mode=mode, selected_layer=sel_layer)
            lh_sum = train_lasth_head(
                splits["train"],
                splits["val"],
                splits["test"],
                feats,
                seed=args.seed,
                weight_decay=wd_head,
                epochs=args.epochs,
                device=bundle.device,
                out_dir=args.out / f"lasth_{mode}_{cond}_s{args.seed}",
            )
            entry = {k: lh_sum[k] for k in ("best_val_epoch", "best_val_auc", "test_auc")}
            if mode == "selected_layer":
                entry["selected_layer"] = int(sel_layer)
            report["lasth"][mode] = entry

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "level3_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
