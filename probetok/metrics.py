"""Sentence-level and response-level evaluation metrics."""
from __future__ import annotations

import math
import random
from typing import Iterable, Sequence


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute exact Mann-Whitney AUROC handling tied scores via average rank."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have equal length")
    n = len(labels)
    if n == 0:
        raise ValueError("Empty input")
    n_pos = sum(int(y) for y in labels)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = sorted(range(n), key=lambda i: float(scores[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        si = float(scores[order[i]])
        while j + 1 < n and float(scores[order[j + 1]]) == si:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = sum(ranks[i] for i in range(n) if int(labels[i]) == 1)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _midranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        vi = values[order[i]]
        while j + 1 < n and values[order[j + 1]] == vi:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def delong_auc_se(labels: Sequence[int], scores: Sequence[float]) -> tuple[float, float]:
    """Compute exact AUROC and analytical DeLong standard error in O(N log N) time."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have equal length")
    if not labels:
        raise ValueError("Empty input")
    pos = [float(s) for y, s in zip(labels, scores) if int(y) == 1]
    neg = [float(s) for y, s in zip(labels, scores) if int(y) == 0]
    m, k = len(pos), len(neg)
    if m == 0 or k == 0:
        return float("nan"), float("nan")
    tx = _midranks(pos)
    ty = _midranks(neg)
    tz = _midranks(pos + neg)
    v01 = [(tz[i] - tx[i]) / k for i in range(m)]
    v10 = [1.0 - (tz[m + j] - ty[j]) / m for j in range(k)]
    auc = sum(v01) / m
    s01 = sum((x - auc) ** 2 for x in v01) / (m - 1) if m >= 2 else 0.0
    s10 = sum((x - auc) ** 2 for x in v10) / (k - 1) if k >= 2 else 0.0
    var = max(0.0, s01 / m + s10 / k)
    return auc, math.sqrt(var)


def pr_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute average precision (area under precision-recall curve)."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have equal length")
    n_pos = sum(int(y) for y in labels)
    if n_pos == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
    tp = 0
    fp = 0
    ap = 0.0
    pos = 0
    n = len(order)
    while pos < n:
        cur_score = float(scores[order[pos]])
        grp_pos = 0
        grp_neg = 0
        while pos < n and float(scores[order[pos]]) == cur_score:
            if int(labels[order[pos]]) == 1:
                grp_pos += 1
            else:
                grp_neg += 1
            pos += 1
        tp += grp_pos
        fp += grp_neg
        if grp_pos > 0:
            ap += grp_pos * (tp / (tp + fp))
    return ap / n_pos


def f1_at_threshold(labels: Sequence[int], scores: Sequence[float], threshold: float) -> float:
    """Binary F1 score for `score >= threshold`."""
    tp = fp = fn = 0
    for y, s in zip(labels, scores):
        pred = float(s) >= float(threshold)
        if pred and int(y) == 1:
            tp += 1
        elif pred and int(y) == 0:
            fp += 1
        elif (not pred) and int(y) == 1:
            fn += 1
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def tune_threshold_max_f1(scores: Sequence[float], labels: Sequence[int]) -> tuple[float, float]:
    """Find threshold maximizing validation F1 (with deterministic tie-break)."""
    if len(scores) != len(labels) or not scores:
        raise ValueError("Invalid scores/labels")
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), int(labels[i])))
    n_pos = sum(int(y) for y in labels)
    if n_pos == 0:
        return 0.5, 0.0
    tp = 0
    fp = 0
    best_f1 = -1.0
    best_thr = float(scores[order[0]]) + 1e-6
    i = 0
    while i < len(order):
        val = float(scores[order[i]])
        while i < len(order) and float(scores[order[i]]) == val:
            if int(labels[order[i]]) == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        fn = n_pos - tp
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = val
    return best_thr, best_f1


def bootstrap_auc_ci(
    response_sentences: Sequence[tuple[Sequence[int], Sequence[float]]],
    *,
    n_boot: int = 1000,
    seed: int = 58,
) -> dict[str, float]:
    """Cluster-bootstrap AUROC by response (resampling responses with replacement)."""
    rng = random.Random(seed)
    n_resp = len(response_sentences)
    all_y: list[int] = []
    all_s: list[float] = []
    for ys, ss in response_sentences:
        all_y.extend(int(y) for y in ys)
        all_s.extend(float(s) for s in ss)
    point = roc_auc(all_y, all_s)
    aucs: list[float] = []
    for _ in range(int(n_boot)):
        by: list[int] = []
        bs: list[float] = []
        for _ in range(n_resp):
            ys, ss = response_sentences[rng.randrange(n_resp)]
            by.extend(int(y) for y in ys)
            bs.extend(float(s) for s in ss)
        if any(by) and not all(by):
            aucs.append(roc_auc(by, bs))
    aucs.sort()
    lo = aucs[int(0.025 * len(aucs))] if aucs else float("nan")
    hi = aucs[min(len(aucs) - 1, int(0.975 * len(aucs)))] if aucs else float("nan")
    return {"auc": point, "ci95_low": lo, "ci95_high": hi, "n_boot": len(aucs)}


def paired_bootstrap_diff(
    pairs: Sequence[tuple[Sequence[int], Sequence[float], Sequence[float]]],
    *,
    n_boot: int = 5000,
    seed: int = 58,
) -> dict[str, float | bool]:
    """Cluster-bootstrap paired AUROC difference (method A minus method B) by response."""
    rng = random.Random(seed)
    n_resp = len(pairs)
    all_y: list[int] = []
    all_a: list[float] = []
    all_b: list[float] = []
    for ys, sa, sb in pairs:
        all_y.extend(int(y) for y in ys)
        all_a.extend(float(x) for x in sa)
        all_b.extend(float(x) for x in sb)
    point_diff = roc_auc(all_y, all_a) - roc_auc(all_y, all_b)
    diffs: list[float] = []
    for _ in range(int(n_boot)):
        by: list[int] = []
        ba: list[float] = []
        bb: list[float] = []
        for _ in range(n_resp):
            ys, sa, sb = pairs[rng.randrange(n_resp)]
            by.extend(int(y) for y in ys)
            ba.extend(float(x) for x in sa)
            bb.extend(float(x) for x in sb)
        if any(by) and not all(by):
            diffs.append(roc_auc(by, ba) - roc_auc(by, bb))
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))] if diffs else float("nan")
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))] if diffs else float("nan")
    sig = bool(not math.isnan(lo) and (lo > 0.0 or hi < 0.0))
    return {"diff": point_diff, "ci95_low": lo, "ci95_high": hi, "significant": sig, "n_boot": len(diffs)}


def sigmoid(logit: float) -> float:
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def response_level_max_auc(responses: Iterable[tuple[Sequence[int], Sequence[float]]]) -> float:
    """Compute response-level AUROC where response score is max sentence score."""
    ry: list[int] = []
    rs: list[float] = []
    for ys, ss in responses:
        if not ys:
            continue
        ry.append(1 if any(int(y) == 1 for y in ys) else 0)
        rs.append(max(float(s) for s in ss))
    return roc_auc(ry, rs)
