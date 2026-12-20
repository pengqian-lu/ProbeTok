#!/usr/bin/env python3
"""Level-1 CPU reproduction of core ProbeTok and internal Last-H AUROC tables from archived logits (checks 35 published quantities plus blind-label agreement counts and Table A3 SDs)."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from probetok.config import BACKBONES, CLOSEDBOOK_CONDITIONS, RAG_CONDITIONS
from probetok.metrics import response_level_max_auc, roc_auc

REPO_ROOT = Path(__file__).resolve().parents[1]
PRED_ROOT = REPO_ROOT / "predictions"
HOSTS = tuple(BACKBONES.keys())
RT_CASES = [f"rt-{h}" for h in HOSTS]
TP_CASES = [f"tp-{h}" for h in HOSTS]


def _load_gz_logits(path: Path) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            gi = int(r["global_index"])
            if gi in out:
                raise ValueError(f"Duplicate global_index={gi} in {path}")
            vals = [float(x) for x in r["logits"]]
            if not all(math.isfinite(x) for x in vals):
                raise ValueError(f"Non-finite logit found for global_index={gi} in {path}")
            out[gi] = vals
    return out


def _load_labels(path: Path, *, split: str = "test", label_key: str = "y_paper_v0") -> tuple[dict[int, list[int]], dict[int, str]]:
    labels: dict[int, list[int]] = {}
    tasks: dict[int, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r.get("split", "test")) != split:
                continue
            gi = int(r["global_index"])
            if gi in labels:
                raise ValueError(f"Duplicate global_index={gi} in {path} ({split})")
            ys = []
            for pos, s in enumerate(r["sentences"]):
                if label_key not in s:
                    raise KeyError(f"Missing label_key={label_key!r} on {path} gi={gi} sent={pos}")
                ys.append(int(s[label_key]))
            labels[gi] = ys
            tasks[gi] = str(r.get("task_type") or "qa")
    return labels, tasks


def _eval_file(pred_path: Path, labels_by_gi: dict[int, list[int]], *, gi_subset: set[int] | None = None) -> float:
    preds = _load_gz_logits(pred_path)
    ys: list[int] = []
    sc: list[float] = []
    for gi in sorted(labels_by_gi):
        if gi_subset is not None and gi not in gi_subset:
            continue
        if gi not in preds:
            raise KeyError(f"Missing prediction for global_index={gi} in {pred_path}")
        y_vec = labels_by_gi[gi]
        s_vec = preds[gi]
        if len(y_vec) != len(s_vec):
            raise RuntimeError(f"Sentence length mismatch on gi={gi} ({pred_path}): {len(s_vec)} != {len(y_vec)}")
        ys.extend(y_vec)
        sc.extend(s_vec)
    return roc_auc(ys, sc)


def _eval_sent_and_resp(pred_path: Path, labels_by_gi: dict[int, list[int]]) -> tuple[float, float]:
    preds = _load_gz_logits(pred_path)
    ys: list[int] = []
    sc: list[float] = []
    resps: list[tuple[list[int], list[float]]] = []
    for gi in sorted(labels_by_gi):
        y_vec = labels_by_gi[gi]
        s_vec = preds[gi]
        ys.extend(y_vec)
        sc.extend(s_vec)
        resps.append((y_vec, s_vec))
    return roc_auc(ys, sc), response_level_max_auc(resps)


def _seed_mean_sd(cond_seed_aucs: dict[str, list[float]]) -> tuple[float, float]:
    n_seeds = len(next(iter(cond_seed_aucs.values())))
    seed_means = [
        statistics.mean(vals[i] for vals in cond_seed_aucs.values())
        for i in range(n_seeds)
    ]
    sd = statistics.stdev(seed_means) if n_seeds > 1 else 0.0
    return statistics.mean(seed_means), sd


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU Level-1 table reproduction from released predictions.")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--label-key", choices=("y_paper_v0", "y"), default="y_paper_v0")
    ap.add_argument("--check-paper", action="store_true", help="Assert <= 0.001 match to published CR tables (requires y_paper_v0)")
    ap.add_argument("--per-condition", action="store_true", help="Also print 8-condition Table 2 sentence and response AUROCs")
    args = ap.parse_args()

    if args.check_paper and args.label_key != "y_paper_v0":
        raise SystemExit("--check-paper requires --label-key y_paper_v0")

    data_dir = args.data_dir.resolve()
    base_labels: dict[str, dict[int, list[int]]] = {}
    base_tasks: dict[str, dict[int, str]] = {}
    for cond in RAG_CONDITIONS:
        ds, bb = cond.split("-", 1)
        ds_dir = "ragtruth" if ds == "rt" else "triviaplus"
        base_labels[cond], base_tasks[cond] = _load_labels(
            data_dir / "base" / ds_dir / f"{bb}.jsonl", split="test", label_key=args.label_key
        )

    # 1. Base & Expanded: ProbeTok-last, ProbeTok-sel, and 4 Last-H + 2 ProbeTok readout variants (Tables R1 & R3)
    base_pt_last = {c: [_eval_file(PRED_ROOT / f"base_last/{c}_s{s}.jsonl.gz", base_labels[c]) for s in (7, 58, 123)] for c in RAG_CONDITIONS}
    base_pt_sel = {c: [_eval_file(PRED_ROOT / f"base_sel/{c}_i{s}.jsonl.gz", base_labels[c]) for s in (101, 102, 103)] for c in RAG_CONDITIONS}
    base_pt_multi = {c: [_eval_file(PRED_ROOT / f"probetok_ablation_base/{c}_multilayer_{m}.jsonl.gz", base_labels[c]) for m in ("i101", "i102", "i103")] for c in RAG_CONDITIONS}
    base_pt_mean = {c: [_eval_file(PRED_ROOT / f"probetok_ablation_base/{c}_meanpool_{m}.jsonl.gz", base_labels[c]) for m in ("i101", "i102", "i103")] for c in RAG_CONDITIONS}

    base_lh = {}
    for rmode in ("last", "multilayer", "meanpool"):
        base_lh[rmode] = {
            c: [_eval_file(PRED_ROOT / f"lasth_base/{c}_{rmode}_s{s}.jsonl.gz", base_labels[c]) for s in (7, 58, 123)]
            for c in RAG_CONDITIONS
        }
    base_lh["selected"] = {
        c: [_eval_file(PRED_ROOT / f"lasth_base/{c}_selected_{m}.jsonl.gz", base_labels[c]) for m in ("i101", "i102", "i103")]
        for c in RAG_CONDITIONS
    }

    exp_pt_last = {
        c: (
            [_eval_file(PRED_ROOT / f"expanded_last/{c}_P1-i{m}.jsonl.gz", base_labels[c]) for m in (101, 102, 103)]
            if c in RT_CASES
            # Paper Tables 3/4/A3/A50 pair TRIVIA+ ProbeTok-last (58, 7, 123) with RAGTruth (i101, i102, i103).
            else [_eval_file(PRED_ROOT / f"base_last/{c}_s{s}.jsonl.gz", base_labels[c]) for s in (58, 7, 123)]
        )
        for c in RAG_CONDITIONS
    }
    exp_pt_last_sorted = {
        c: (
            exp_pt_last[c]
            if c in RT_CASES
            else base_pt_last[c]
        )
        for c in RAG_CONDITIONS
    }
    exp_pt_sel = {
        c: (
            [_eval_file(PRED_ROOT / f"expanded_sel/{c}_i{m}.jsonl.gz", base_labels[c]) for m in (101, 102, 103)]
            if c in RT_CASES
            else base_pt_sel[c]
        )
        for c in RAG_CONDITIONS
    }
    exp_pt_multi = {
        c: (
            [_eval_file(PRED_ROOT / f"probetok_ablation_expanded/{c}_multilayer_{m}.jsonl.gz", base_labels[c]) for m in ("i101", "i102", "i103")]
            if c in RT_CASES
            else base_pt_multi[c]
        )
        for c in RAG_CONDITIONS
    }
    exp_pt_mean = {
        c: (
            [_eval_file(PRED_ROOT / f"probetok_ablation_expanded/{c}_meanpool_{m}.jsonl.gz", base_labels[c]) for m in ("i101", "i102", "i103")]
            if c in RT_CASES
            else base_pt_mean[c]
        )
        for c in RAG_CONDITIONS
    }
    exp_lh = {}
    for rmode in ("last", "multilayer", "meanpool"):
        exp_lh[rmode] = {
            c: (
                [_eval_file(PRED_ROOT / f"lasth_expanded/{c}_{rmode}_s{s}.jsonl.gz", base_labels[c]) for s in (7, 58, 123)]
                if c in RT_CASES
                else base_lh[rmode][c]
            )
            for c in RAG_CONDITIONS
        }
    exp_lh["selected"] = {
        c: (
            [_eval_file(PRED_ROOT / f"lasth_expanded/{c}_selected_i{m}.jsonl.gz", base_labels[c]) for m in (101, 102, 103)]
            if c in RT_CASES
            else base_lh["selected"][c]
        )
        for c in RAG_CONDITIONS
    }

    print("=== Tables 3 & 4 (8-Condition Mean ± SD AUROC) ===")
    summary_rows = [
        ("Last-H (last layer)", base_lh["last"], exp_lh["last"]),
        ("Last-H (selected layer)", base_lh["selected"], exp_lh["selected"]),
        ("Last-H (multi-layer)", base_lh["multilayer"], exp_lh["multilayer"]),
        ("Last-H (mean pooling)", base_lh["meanpool"], exp_lh["meanpool"]),
        ("ProbeTok-last", base_pt_last, exp_pt_last),
        ("ProbeTok-sel", base_pt_sel, exp_pt_sel),
        ("ProbeTok (multi-layer)", base_pt_multi, exp_pt_multi),
        ("ProbeTok (mean pooling)", base_pt_mean, exp_pt_mean),
    ]
    r_means = {}
    for label, d_base, d_exp in summary_rows:
        bm, bs = _seed_mean_sd(d_base)
        em, es = _seed_mean_sd(d_exp)
        r_means[label] = (bm, bs, em, es)
        print(f"  {label:28s} | Base: {bm:.3f} ± {bs:.3f} | Expanded: {em:.3f} ± {es:.3f}")
    _, exp_last_sd_sorted = _seed_mean_sd(exp_pt_last_sorted)
    print(
        f"  Note: Expanded ProbeTok-last SD is {r_means['ProbeTok-last'][3]:.3f} with TP seeds (58, 7, 123) paired to "
        f"RT (i101, i102, i103) as in paper Tables 3/4, or {exp_last_sd_sorted:.3f} with sorted TP seeds (7, 58, 123)."
    )

    if args.per_condition:
        print("\n=== Table 2 Per-Condition Breakdown (Base Split: Sentence / Response AUROC) ===")
        for cond in RAG_CONDITIONS:
            lh_l_sr = [_eval_sent_and_resp(PRED_ROOT / f"lasth_base/{cond}_last_s{s}.jsonl.gz", base_labels[cond]) for s in (7, 58, 123)]
            lh_s_sr = [_eval_sent_and_resp(PRED_ROOT / f"lasth_base/{cond}_selected_{m}.jsonl.gz", base_labels[cond]) for m in ("i101", "i102", "i103")]
            pt_l_sr = [_eval_sent_and_resp(PRED_ROOT / f"base_last/{cond}_s{s}.jsonl.gz", base_labels[cond]) for s in (7, 58, 123)]
            pt_s_sr = [_eval_sent_and_resp(PRED_ROOT / f"base_sel/{cond}_i{s}.jsonl.gz", base_labels[cond]) for s in (101, 102, 103)]
            def _fmt(pairs: list[tuple[float, float]]) -> str:
                return f"{statistics.mean(x[0] for x in pairs):.3f}/{statistics.mean(x[1] for x in pairs):.3f}"
            print(
                f"  {cond:14s} | Last-H(last): {_fmt(lh_l_sr)} | Last-H(sel): {_fmt(lh_s_sr)} | "
                f"PT-last: {_fmt(pt_l_sr)} | PT-sel: {_fmt(pt_s_sr)}"
            )

    # 2. Astra Blind Audit (Table A3)
    # Note: Original Test Labels column evaluates ALL 28,776 Base test sentences (matching paper Table A3),
    # while GPT-6 Astra Labels and Agreed Sentences evaluate the 28,535 non-abstained sentences (24 responses abstained).
    def _kappa(mat: list[int]) -> tuple[float, float, int]:
        n = sum(mat)
        po = (mat[0] + mat[3]) / n
        pe = ((mat[0] + mat[1]) * (mat[0] + mat[2]) + (mat[2] + mat[3]) * (mat[1] + mat[3])) / (n * n)
        return po, (po - pe) / (1.0 - pe), mat[0] + mat[3]

    astra_tot_sent = 0
    astra_abst_resp = 0
    astra_abst_sent = 0
    astra_cmp_sent = 0
    v0_conf = [0, 0, 0, 0]
    v1_conf = [0, 0, 0, 0]
    for cond in RAG_CONDITIONS:
        seen_gis: set[int] = set()
        with (data_dir / "astra_blind_test" / f"{cond}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                gi = int(r["global_index"])
                if gi in seen_gis:
                    raise ValueError(f"Duplicate global_index={gi} in astra_blind_test/{cond}.jsonl")
                seen_gis.add(gi)
                pv0 = [int(x) for x in r["paper_v0"]]
                pv1 = [int(x) for x in r["sol_v1_clean"]]
                if len(pv0) != len(pv1) or len(pv0) != len(base_labels[cond][gi]):
                    raise RuntimeError(f"Astra sentence count mismatch on {cond} gi={gi}")
                astra_tot_sent += len(pv0)
                if r.get("astra_blind_v0") is None or r.get("astra_blind") is None:
                    astra_abst_resp += 1
                    astra_abst_sent += len(pv0)
                    continue
                av0 = [int(x) for x in r["astra_blind_v0"]]
                av1 = [int(x) for x in r["astra_blind"]]
                if len(av0) != len(pv0) or len(av1) != len(pv1):
                    raise RuntimeError(f"Astra blind label length mismatch on {cond} gi={gi}")
                for a, b in zip(pv0, av0):
                    v0_conf[a * 2 + b] += 1
                    astra_cmp_sent += 1
                for a, b in zip(pv1, av1):
                    v1_conf[a * 2 + b] += 1

    v0_po, v0_k, v0_ag = _kappa(v0_conf)
    v1_po, v1_k, v1_ag = _kappa(v1_conf)

    def _eval_astra(pred_path_fn, seeds_or_mems) -> tuple[float, float, float]:
        orig_field = "paper_v0" if args.label_key == "y_paper_v0" else "sol_v1_clean"
        astra_field = "astra_blind_v0" if args.label_key == "y_paper_v0" else "astra_blind"

        def run_full_orig() -> tuple[float, float]:
            per_cond: dict[str, list[float]] = {}
            for cond in RAG_CONDITIONS:
                per_cond[cond] = [_eval_file(pred_path_fn(cond, sm), base_labels[cond]) for sm in seeds_or_mems]
            return _seed_mean_sd(per_cond)

        def run_subset(mode: str) -> tuple[float, float]:
            per_cond: dict[str, list[float]] = {}
            for cond in RAG_CONDITIONS:
                orig_rows = {}
                astra_rows = {}
                with (data_dir / "astra_blind_test" / f"{cond}.jsonl").open(encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        if r.get(astra_field) is None:
                            continue
                        gi = int(r["global_index"])
                        orig_rows[gi] = [int(x) for x in r[orig_field]]
                        astra_rows[gi] = [int(x) for x in r[astra_field]]
                vals = []
                for sm in seeds_or_mems:
                    preds = _load_gz_logits(pred_path_fn(cond, sm))
                    ys, sc = [], []
                    for gi in sorted(orig_rows):
                        yv, ya, pv = orig_rows[gi], astra_rows[gi], preds[gi]
                        if not (len(yv) == len(ya) == len(pv)):
                            raise RuntimeError(f"Astra prediction length mismatch on {cond} gi={gi}")
                        for y0, y1, s in zip(yv, ya, pv):
                            if mode == "astra":
                                ys.append(y1); sc.append(s)
                            elif mode == "agreed" and y0 == y1:
                                ys.append(y0); sc.append(s)
                    vals.append(roc_auc(ys, sc))
                per_cond[cond] = vals
            return _seed_mean_sd(per_cond)[0], _seed_mean_sd(per_cond)[1]

        orig_m, orig_s = run_full_orig()
        ast_m, ast_s = run_subset("astra")
        agr_m, agr_s = run_subset("agreed")
        return orig_m, orig_s, ast_m, ast_s, agr_m, agr_s

    print(
        f"\n=== Table A3 (Expanded Train Set on GPT-6 Astra Blind Labels: "
        f"{astra_cmp_sent:,} non-abstained / {astra_tot_sent:,} total test sents, {astra_abst_resp} abstained resp / {astra_abst_sent} sents) ==="
    )
    print(f"  Agreement V0 (paper labels):   {100.0 * v0_po:.2f}% ({v0_ag:,}/{astra_cmp_sent:,}), kappa={v0_k:.3f}")
    print(f"  Agreement V1 (cleaned labels): {100.0 * v1_po:.2f}% ({v1_ag:,}/{astra_cmp_sent:,}), kappa={v1_k:.3f}")
    def _exp_last_path(c: str, sm: int) -> Path:
        if c in RT_CASES:
            mem = {58: "i101", 7: "i102", 123: "i103"}[sm]
            return PRED_ROOT / f"expanded_last/{c}_P1-{mem}.jsonl.gz"
        return PRED_ROOT / f"base_last/{c}_s{sm}.jsonl.gz"

    def _exp_sel_path(c: str, m: str) -> Path:
        if c in RT_CASES:
            return PRED_ROOT / f"expanded_sel/{c}_{m}.jsonl.gz"
        return PRED_ROOT / f"base_sel/{c}_{m}.jsonl.gz"

    a_lh_last = _eval_astra(
        lambda c, s: PRED_ROOT / (f"lasth_expanded/{c}_last_s{s}.jsonl.gz" if c in RT_CASES else f"lasth_base/{c}_last_s{s}.jsonl.gz"),
        (7, 58, 123)
    )
    a_lh_sel = _eval_astra(
        lambda c, m: PRED_ROOT / (f"lasth_expanded/{c}_selected_{m}.jsonl.gz" if c in RT_CASES else f"lasth_base/{c}_selected_{m}.jsonl.gz"),
        ("i101", "i102", "i103")
    )
    a_pt_last = _eval_astra(_exp_last_path, (58, 7, 123))
    a_pt_sel = _eval_astra(_exp_sel_path, ("i101", "i102", "i103"))
    for name, tup in [
        ("Last-H (last layer)", a_lh_last),
        ("Last-H (selected layer)", a_lh_sel),
        ("ProbeTok-last", a_pt_last),
        ("ProbeTok-sel", a_pt_sel),
    ]:
        print(
            f"  {name:24s} | Orig: {tup[0]:.3f} ± {tup[1]:.3f} | "
            f"Astra: {tup[2]:.3f} ± {tup[3]:.3f} | Agreed: {tup[4]:.3f} ± {tup[5]:.3f}"
        )

    # 3. Cross-Generator Black-Box Transfer (off-diagonal average)
    print("\n=== Cross-Generator Black-Box Transfer (Off-Diagonal 12 Pairs x 2 Datasets) ===")
    for tag, grp, mems, diag_grp in [
        ("ProbeTok-last", "crossgen_last", ("s7", "s58", "s123"), base_pt_last),
        ("ProbeTok-sel", "crossgen_sel", ("i101", "i102", "i103"), base_pt_sel),
    ]:
        off_vals = []
        for ds in ("rt", "tp"):
            for host in HOSTS:
                for gen in HOSTS:
                    if host == gen:
                        continue
                    cond_gen = f"{ds}-{gen}"
                    ms = [_eval_file(PRED_ROOT / grp / f"{ds}_{host}_on_{gen}_{m}.jsonl.gz", base_labels[cond_gen]) for m in mems]
                    off_vals.append(statistics.mean(ms))
        diag_mean = statistics.mean(statistics.mean(v) for v in diag_grp.values())
        off_mean = statistics.mean(off_vals)
        print(f"  {tag:16s} | White-box diagonal mean: {diag_mean:.3f} | Black-box off-diag mean: {off_mean:.3f} | Gap: {diag_mean - off_mean:.3f}")

    # 4. OOD Transfer (Tables A40, A42, and A44)
    print("\n=== Out-of-Distribution Transfer (Tables A40, A42, A44) ===")
    ood_rt2tp_last = {h: [_eval_file(PRED_ROOT / f"ood_expanded_last/rt_to_tp_{h}_i{m}.jsonl.gz", base_labels[f"tp-{h}"]) for m in (101, 102, 103)] for h in HOSTS}
    ood_rt2tp_sel = {h: [_eval_file(PRED_ROOT / f"ood_expanded_sel/rt_to_tp_{h}_i{m}.jsonl.gz", base_labels[f"tp-{h}"]) for m in (101, 102, 103)] for h in HOSTS}
    ood_tp2rt_last = {h: [_eval_file(PRED_ROOT / f"ood_expanded_last/tp_to_rt_{h}_i{m}.jsonl.gz", base_labels[f"rt-{h}"]) for m in (101, 102, 103)] for h in HOSTS}
    ood_tp2rt_sel = {h: [_eval_file(PRED_ROOT / f"ood_expanded_sel/tp_to_rt_{h}_i{m}.jsonl.gz", base_labels[f"rt-{h}"]) for m in (101, 102, 103)] for h in HOSTS}

    rt2tp_l_m, rt2tp_l_s = _seed_mean_sd(ood_rt2tp_last)
    rt2tp_s_m, rt2tp_s_s = _seed_mean_sd(ood_rt2tp_sel)
    tp2rt_l_m, tp2rt_l_s = _seed_mean_sd(ood_tp2rt_last)
    tp2rt_s_m, tp2rt_s_s = _seed_mean_sd(ood_tp2rt_sel)
    bi_l = 0.5 * (rt2tp_l_m + tp2rt_l_m)
    bi_s = 0.5 * (rt2tp_s_m + tp2rt_s_m)
    print(f"  ProbeTok-last | RT->TP: {rt2tp_l_m:.3f} ± {rt2tp_l_s:.3f} | TP->RT: {tp2rt_l_m:.3f} ± {tp2rt_l_s:.3f} | Avg: {bi_l:.3f}")
    print(f"  ProbeTok-sel  | RT->TP: {rt2tp_s_m:.3f} ± {rt2tp_s_s:.3f} | TP->RT: {tp2rt_s_m:.3f} ± {tp2rt_s_s:.3f} | Avg: {bi_s:.3f}")

    # Table R2 evaluates `ood_expanded_last` (seeds i101-i103, trained on Base TRIVIA+ for TP->RT).
    # Table R13 evaluates `ood_base_last` (seeds s7/s58/s123 from Table A22) for ProbeTok-last and
    # `ood_expanded_sel` (i101-i103) for ProbeTok-sel. Both 3-seed runs are printed below for clarity.
    r13_tasks = ("QA", "Data2txt", "Summary")
    r13_res: dict[str, dict[str, float]] = {}
    r13_exp_last: dict[str, float] = {}
    for task_name in r13_tasks:
        vals_l, vals_l_exp, vals_s = [], [], []
        for h in HOSTS:
            rt_c = f"rt-{h}"
            sub_gis = {gi for gi, tt in base_tasks[rt_c].items() if tt == task_name}
            vals_l.append(statistics.mean(
                _eval_file(PRED_ROOT / f"ood_base_last/tp_to_rt_{h}_s{s}.jsonl.gz", base_labels[rt_c], gi_subset=sub_gis)
                for s in (7, 58, 123)
            ))
            vals_l_exp.append(statistics.mean(
                _eval_file(PRED_ROOT / f"ood_expanded_last/tp_to_rt_{h}_i{m}.jsonl.gz", base_labels[rt_c], gi_subset=sub_gis)
                for m in (101, 102, 103)
            ))
            vals_s.append(statistics.mean(
                _eval_file(PRED_ROOT / f"ood_expanded_sel/tp_to_rt_{h}_i{m}.jsonl.gz", base_labels[rt_c], gi_subset=sub_gis)
                for m in (101, 102, 103)
            ))
        r13_res[task_name] = {"last": statistics.mean(vals_l), "sel": statistics.mean(vals_s)}
        r13_exp_last[task_name] = statistics.mean(vals_l_exp)
        print(
            f"  Table A44 [{task_name:8s}] | ProbeTok-last (s7/58/123): {r13_res[task_name]['last']:.3f} | "
            f"ProbeTok-last (i101-103): {r13_exp_last[task_name]:.3f} | ProbeTok-sel: {r13_res[task_name]['sel']:.3f}"
        )
    print(
        f"  Note: Table A42 overall TP->RT ProbeTok-last ({tp2rt_l_m:.3f}) uses i101-103 seeds, "
        f"whereas Table A44 QA ({r13_res['QA']['last']:.3f}) reports the Table A40/A42-adjacent s7/58/123 seeds."
    )

    # 5. Closed-Book TriviaQA (Table A51)
    print("\n=== Closed-Book TriviaQA Table A51 (4-Generator Mean ± SD AUROC) ===")
    cb_labels = {
        c: _load_labels(data_dir / "closedbook_triviaqa" / f"{c.split('-', 1)[1]}.jsonl", split="test", label_key="y")[0]
        for c in CLOSEDBOOK_CONDITIONS
    }
    cb_pt_last = {c: [_eval_file(PRED_ROOT / f"closedbook_last/{c}_last-{m}.jsonl.gz", cb_labels[c]) for m in ("i101", "i102", "i103")] for c in CLOSEDBOOK_CONDITIONS}
    cb_pt_sel = {c: [_eval_file(PRED_ROOT / f"closedbook_sel/{c}_{m}.jsonl.gz", cb_labels[c]) for m in ("i101", "i102", "i103")] for c in CLOSEDBOOK_CONDITIONS}
    cb_lh_sel = {c: [_eval_file(PRED_ROOT / f"lasth_closedbook/{c}_selected_s{s}.jsonl.gz", cb_labels[c]) for s in (7, 58, 123)] for c in CLOSEDBOOK_CONDITIONS}
    cb_means = {}
    for label, d in [("Last-H (selected)", cb_lh_sel), ("ProbeTok-last", cb_pt_last), ("ProbeTok-sel", cb_pt_sel)]:
        m, s = _seed_mean_sd(d)
        cb_means[label] = (m, s)
        print(f"  {label:18s} | {m:.3f} ± {s:.3f}")

    if args.check_paper:
        assert astra_tot_sent == 28776, f"Expected 28776 Base test sentences, got {astra_tot_sent}"
        assert astra_abst_resp == 24 and astra_abst_sent == 241, (astra_abst_resp, astra_abst_sent)
        assert astra_cmp_sent == 28535, f"Expected 28535 non-abstained Astra sentences, got {astra_cmp_sent}"
        assert v0_ag == 26681 and v1_ag == 26768, (v0_ag, v1_ag)
        assert abs(v0_po - 0.935) <= 0.001 and abs(v0_k - 0.738) <= 0.001, (v0_po, v0_k)
        assert abs(v1_po - 0.938) <= 0.001 and abs(v1_k - 0.745) <= 0.001, (v1_po, v1_k)
        checks = [
            ("Base Last-H last", r_means["Last-H (last layer)"][0], 0.733),
            ("Base Last-H selected", r_means["Last-H (selected layer)"][0], 0.787),
            ("Base Last-H multi", r_means["Last-H (multi-layer)"][0], 0.769),
            ("Base Last-H mean", r_means["Last-H (mean pooling)"][0], 0.769),
            ("Base ProbeTok-last", r_means["ProbeTok-last"][0], 0.763),
            ("Base ProbeTok-sel", r_means["ProbeTok-sel"][0], 0.790),
            ("Base ProbeTok multi", r_means["ProbeTok (multi-layer)"][0], 0.769),
            ("Base ProbeTok mean", r_means["ProbeTok (mean pooling)"][0], 0.781),
            ("Exp Last-H last", r_means["Last-H (last layer)"][2], 0.737),
            ("Exp Last-H selected", r_means["Last-H (selected layer)"][2], 0.791),
            ("Exp Last-H multi", r_means["Last-H (multi-layer)"][2], 0.775),
            ("Exp Last-H mean", r_means["Last-H (mean pooling)"][2], 0.780),
            ("Exp ProbeTok-last", r_means["ProbeTok-last"][2], 0.812),
            ("Exp ProbeTok-last SD", r_means["ProbeTok-last"][3], 0.006),
            ("Exp ProbeTok-sel", r_means["ProbeTok-sel"][2], 0.828),
            ("Exp ProbeTok multi", r_means["ProbeTok (multi-layer)"][2], 0.813),
            ("Exp ProbeTok mean", r_means["ProbeTok (mean pooling)"][2], 0.813),
            ("Table A3 Orig LH-last", a_lh_last[0], 0.737),
            ("Table A3 Orig LH-sel", a_lh_sel[0], 0.791),
            ("Table A3 Orig PT-last", a_pt_last[0], 0.812),
            ("Table A3 Orig PT-last SD", a_pt_last[1], 0.006),
            ("Table A3 Orig PT-sel", a_pt_sel[0], 0.828),
            ("Table A3 PT-last Blind", a_pt_last[2], 0.801),
            ("Table A3 PT-last Blind SD", a_pt_last[3], 0.007),
            ("Table A3 PT-sel Blind", a_pt_sel[2], 0.818),
            ("Table A3 PT-last Agreed SD", a_pt_last[5], 0.008),
            ("Table A3 PT-sel Agreed", a_pt_sel[4], 0.853),
            ("OOD RT->TP PT-last", rt2tp_l_m, 0.805),
            ("OOD RT->TP PT-sel", rt2tp_s_m, 0.810),
            ("OOD TP->RT PT-last", tp2rt_l_m, 0.599),
            ("OOD TP->RT PT-sel", tp2rt_s_m, 0.616),
            ("Table A44 QA PT-last", r13_res["QA"]["last"], 0.684),
            ("Table A44 QA PT-sel", r13_res["QA"]["sel"], 0.715),
            ("Table A44 Data2txt PT-sel", r13_res["Data2txt"]["sel"], 0.596),
            ("Table A44 Summary PT-sel", r13_res["Summary"]["sel"], 0.559),
            ("ClosedBook LH-sel", cb_means["Last-H (selected)"][0], 0.864),
            ("ClosedBook PT-last", cb_means["ProbeTok-last"][0], 0.843),
            ("ClosedBook PT-sel", cb_means["ProbeTok-sel"][0], 0.867),
        ]
        for name, got, target in checks:
            diff = abs(got - target)
            if diff > 0.001:
                raise SystemExit(f"Paper match check FAILED for {name}: got={got:.4f} target={target:.3f} (diff={diff:.4f})")
        print(f"\n[OK] All {len(checks)} paper checks + Astra exact counts/agreement matched published CR values within <= 0.001!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
