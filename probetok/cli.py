"""Command-line interface for ProbeTok scoring, training, Last-H controls, and online equivalence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backbones import get_backbone
from .config import BACKBONES, DEFAULT_R6_CONFIG, DEFAULT_SELECTED_LAYERS, LASTH_SELECTED_LAYERS, N_LAYERS, TrainConfig
from .data import load_jsonl, prepare_splits, save_jsonl
from .detector import load_checkpoint
from .lasth import LASTH_MODES, extract_lasth_features, scan_lasth_layers, train_lasth_head
from .metrics import roc_auc
from .online import verify_online_equivalence
from .train import score_dataset, train_probetok


def _cmd_score(args: argparse.Namespace) -> int:
    det, meta = load_checkpoint(args.checkpoint)
    backbone_name = args.backbone or meta.get("backbone")
    if not backbone_name:
        raise SystemExit("Pass --backbone explicitly when scoring a checkpoint without metadata")
    if args.read_layer is not None:
        det.read_layer = None if int(args.read_layer) == N_LAYERS[backbone_name] else int(args.read_layer)

    bundle = get_backbone(backbone_name).load(device=args.device, local_files_only=args.local_files_only)
    splits = prepare_splits(
        args.data,
        bundle.tokenizer,
        label_key=args.label_key,
        require_labels=False,
        strict=args.strict,
        splits=(args.split,),
        limit_per_split=args.limit,
    )
    samples = splits[args.split]
    preds = score_dataset(
        bundle,
        det,
        samples,
        mode=args.mode,
        prefill_chunk=args.prefill_chunk,
        truncate_readout=args.truncate_layers,
    )
    ys = [s["y"] for r in preds for s in r["sents"]]
    sc = [s["score"] for r in preds for s in r["sents"]]
    summary: dict[str, object] = {"n_responses": len(preds), "n_sentences": len(sc)}
    if not args.strict:
        n_matched = sum(
            1
            for rec in load_jsonl(args.data)
            if args.split == "all" or str(rec.get("split", "test")) == args.split
        )
        expected = min(n_matched, args.limit) if args.limit > 0 else n_matched
        if expected > len(samples):
            summary["n_skipped"] = expected - len(samples)
    if ys and all(y is not None for y in ys) and set(ys) == {0, 1}:
        summary["auroc"] = round(roc_auc(ys, sc), 6)
    print(json.dumps(summary))
    if args.out:
        save_jsonl(args.out, preds)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cond = f"{args.dataset_prefix}-{args.backbone}"
    read_layer = args.read_layer
    if read_layer is None and args.variant == "sel":
        read_layer = DEFAULT_SELECTED_LAYERS.get(cond)
    r6_config = args.r6_config or DEFAULT_R6_CONFIG.get(cond, "high-wd05")
    cfg = TrainConfig(
        backbone=args.backbone,
        r6_config=r6_config,
        read_layer=read_layer,
        truncate_layers=args.truncate_layers,
        mode=args.mode,
        seed=args.seed,
        epochs=args.epochs,
        patience=args.patience,
        warmup_steps=args.warmup,
        batch_sents=args.batch_sents,
        prefill_chunk=args.prefill_chunk,
        label_key=args.label_key,
        freeze_probe=args.freeze_probe,
        device=args.device,
    )
    bundle = get_backbone(args.backbone).load(device=args.device, local_files_only=args.local_files_only)
    splits = prepare_splits(
        args.data,
        bundle.tokenizer,
        label_key=args.label_key,
        splits=("train", "val", "test"),
        limit_per_split=args.limit,
    )
    summary = train_probetok(bundle, splits["train"], splits["val"], splits["test"], cfg, args.out)
    print(json.dumps({"best_val_epoch": summary["best_val_epoch"], "best_checkpoint": summary["best_checkpoint"], "val_auc": summary["best_val_auc"], "test_auc": summary["test_auc"]}, indent=2))
    return 0


def _cmd_lasth(args: argparse.Namespace) -> int:
    bundle = get_backbone(args.backbone).load(device=args.device, local_files_only=args.local_files_only)
    splits = prepare_splits(
        args.data,
        bundle.tokenizer,
        label_key=args.label_key,
        splits=("train", "val", "test"),
        limit_per_split=args.limit,
    )
    if args.readout == "selected_layer" and args.scan_layers:
        summary = scan_lasth_layers(
            bundle,
            splits["train"],
            splits["val"],
            splits["test"],
            seed=args.seed,
            weight_decay=args.wd,
            epochs=args.epochs,
            patience=args.patience,
            prefill_chunk=args.prefill_chunk,
            out_dir=args.out,
        )
        print(
            json.dumps(
                {
                    "readout": args.readout,
                    "pick_layer": summary["pick_layer"],
                    "best_val_epoch": summary["best_val_epoch"],
                    "test_auc": summary["test_auc"],
                },
                indent=2,
            )
        )
        return 0
    all_samples = splits["train"] + splits["val"] + splits["test"]
    sel_layer = args.selected_layer
    if args.readout == "selected_layer" and sel_layer is None:
        cond = f"{args.dataset_prefix}-{args.backbone}"
        sel_layer = LASTH_SELECTED_LAYERS.get(cond)
    feats = extract_lasth_features(
        bundle,
        all_samples,
        mode=args.readout,
        selected_layer=sel_layer,
        prefill_chunk=args.prefill_chunk,
    )
    summary = train_lasth_head(
        splits["train"],
        splits["val"],
        splits["test"],
        feats,
        seed=args.seed,
        weight_decay=args.wd,
        epochs=args.epochs,
        patience=args.patience,
        out_dir=args.out,
    )
    print(json.dumps({"readout": args.readout, "best_val_epoch": summary["best_val_epoch"], "test_auc": summary["test_auc"]}, indent=2))
    return 0


def _cmd_verify_online(args: argparse.Namespace) -> int:
    det, meta = load_checkpoint(args.checkpoint)
    backbone_name = args.backbone or meta.get("backbone")
    bundle = get_backbone(backbone_name).load(device=args.device, local_files_only=args.local_files_only)
    prompt_ids = bundle.tokenizer(args.prompt, return_tensors="pt")["input_ids"]
    report = verify_online_equivalence(bundle, det.to(bundle.device), prompt_ids, max_new_tokens=args.max_new_tokens)
    print(json.dumps(report.__dict__, indent=2))
    fused_ok = (
        report.fused_max_next_h_rel_diff <= 0.02
        and report.fused_max_cache_rel_diff <= 0.02
        and ((not args.strict_fused) or report.fused_tokens_identical)
    )
    if not report.tokens_identical or not report.cache_equal_after_rollback or not fused_ok:
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="probetok", description="ProbeTok hallucination detection toolkit.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score a dataset split using a saved ProbeTok checkpoint.")
    p_score.add_argument("--checkpoint", type=Path, required=True)
    p_score.add_argument("--data", type=Path, required=True)
    p_score.add_argument("--backbone", choices=tuple(BACKBONES), default=None)
    p_score.add_argument("--split", default="test", choices=("train", "val", "test", "all"))
    p_score.add_argument("--label-key", default="y")
    p_score.add_argument("--mode", default="packed", choices=("packed", "sequential"))
    p_score.add_argument("--read-layer", type=int, default=None)
    p_score.add_argument("--truncate-layers", action=argparse.BooleanOptionalAction, default=True)
    p_score.add_argument("--prefill-chunk", type=int, default=512)
    p_score.add_argument("--limit", type=int, default=0)
    p_score.add_argument("--device", default="cuda")
    p_score.add_argument("--local-files-only", action="store_true")
    p_score.add_argument("--strict", action="store_true")
    p_score.add_argument("--out", type=Path, default=None)

    p_train = sub.add_parser("train", help="Train a ProbeTok detector under Recipe 6.")
    p_train.add_argument("--backbone", choices=tuple(BACKBONES), required=True)
    p_train.add_argument("--data", type=Path, required=True)
    p_train.add_argument("--out", type=Path, required=True)
    p_train.add_argument("--variant", default="sel", choices=("last", "sel"))
    p_train.add_argument("--dataset-prefix", default="rt", choices=("rt", "tp", "cb"))
    p_train.add_argument("--r6-config", default=None)
    p_train.add_argument("--read-layer", type=int, default=None)
    p_train.add_argument("--truncate-layers", action="store_true")
    p_train.add_argument("--mode", default="packed", choices=("packed", "sequential"))
    p_train.add_argument("--seed", type=int, default=58)
    p_train.add_argument("--epochs", type=int, default=12)
    p_train.add_argument("--patience", type=int, default=4)
    p_train.add_argument("--warmup", type=int, default=50)
    p_train.add_argument("--batch-sents", type=int, default=64)
    p_train.add_argument("--prefill-chunk", type=int, default=512)
    p_train.add_argument("--label-key", default="y")
    p_train.add_argument("--freeze-probe", action="store_true")
    p_train.add_argument("--limit", type=int, default=0)
    p_train.add_argument("--device", default="cuda")
    p_train.add_argument("--local-files-only", action="store_true")

    p_lh = sub.add_parser("lasth", help="Train an internal Last-H baseline linear head.")
    p_lh.add_argument("--backbone", choices=tuple(BACKBONES), required=True)
    p_lh.add_argument("--data", type=Path, required=True)
    p_lh.add_argument("--out", type=Path, required=True)
    p_lh.add_argument("--readout", choices=LASTH_MODES, default="last_layer")
    p_lh.add_argument("--dataset-prefix", default="rt", choices=("rt", "tp", "cb"))
    p_lh.add_argument("--selected-layer", type=int, default=None)
    p_lh.add_argument("--scan-layers", action="store_true")
    p_lh.add_argument("--wd", type=float, default=0.5)
    p_lh.add_argument("--seed", type=int, default=58)
    p_lh.add_argument("--epochs", type=int, default=12)
    p_lh.add_argument("--patience", type=int, default=4)
    p_lh.add_argument("--prefill-chunk", type=int, default=512)
    p_lh.add_argument("--label-key", default="y")
    p_lh.add_argument("--limit", type=int, default=0)
    p_lh.add_argument("--device", default="cuda")
    p_lh.add_argument("--local-files-only", action="store_true")

    p_ver = sub.add_parser("verify-online", help="Verify bit-for-bit greedy decode & rollback equivalence.")
    p_ver.add_argument("--checkpoint", type=Path, required=True)
    p_ver.add_argument("--backbone", choices=tuple(BACKBONES), default=None)
    p_ver.add_argument("--prompt", default="Summarize the key facts cleanly and concisely.")
    p_ver.add_argument("--max-new-tokens", type=int, default=24)
    p_ver.add_argument("--device", default="cuda")
    p_ver.add_argument("--local-files-only", action="store_true")
    p_ver.add_argument("--strict-fused", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "score":
        return _cmd_score(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "lasth":
        return _cmd_lasth(args)
    if args.command == "verify-online":
        return _cmd_verify_online(args)
    return 1
