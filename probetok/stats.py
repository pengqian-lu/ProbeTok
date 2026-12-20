"""Stratified readout normalization statistics matching Recipe 6 (`r6-readout-v1`)."""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Sequence

import torch


def largest_remainder_quota(counts: dict[str, int], total: int) -> dict[str, int]:
    """Allocate integer quotas summing to `total` proportionally across strata."""
    grand = sum(counts.values())
    if grand < total:
        raise ValueError(f"Only {grand} sentences available, fewer than total={total}")
    raw = {k: (v * total) / grand for k, v in counts.items()}
    floor_q = {k: int(math.floor(x)) for k, x in raw.items()}
    rem = total - sum(floor_q.values())
    order = sorted(counts.keys(), key=lambda k: (-(raw[k] - floor_q[k]), k))
    for k in order[:rem]:
        floor_q[k] += 1
    return floor_q


def sample_readout_keys(
    rows: Sequence[dict[str, Any]],
    *,
    n: int = 256,
    seed: int = 58,
    within_response: bool = False,
) -> dict[str, Any]:
    """Sample `n` training sentences stratified by task_type (one per response first)."""
    items: list[dict[str, Any]] = []
    for r in rows:
        tt = str(r.get("task_type") or "qa")
        gi = int(r["global_index"])
        for si, s in enumerate(r["sentences"]):
            items.append({"global_index": gi, "sent": si, "task_type": tt, "y": int(s["y"])})
    if not items:
        raise ValueError("Training set has no sentences")

    by_tt: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_tt.setdefault(item["task_type"], []).append(item)
    quota = largest_remainder_quota({k: len(v) for k, v in by_tt.items()}, int(n))
    rng = random.Random(int(seed))
    picked: list[dict[str, Any]] = []

    for task_type in sorted(by_tt):
        need = quota[task_type]
        layer = by_tt[task_type]
        by_resp: dict[int, list[dict[str, Any]]] = {}
        for item in layer:
            by_resp.setdefault(item["global_index"], []).append(item)
        resp_ids = list(by_resp.keys())
        rng.shuffle(resp_ids)
        chosen: list[dict[str, Any]] = []
        leftover: list[dict[str, Any]] = []
        used: set[tuple[int, int]] = set()
        for gi in resp_ids:
            pool = list(by_resp[gi])
            if len(chosen) >= need:
                leftover.extend(x for x in pool if (x["global_index"], x["sent"]) not in used)
                continue
            if within_response:
                rng.shuffle(pool)
            pick = pool[0]
            chosen.append(pick)
            used.add((pick["global_index"], pick["sent"]))
            leftover.extend(x for x in pool if (x["global_index"], x["sent"]) not in used)
        if len(chosen) < need:
            rest = [x for x in leftover if (x["global_index"], x["sent"]) not in used]
            rng.shuffle(rest)
            for item in rest[: need - len(chosen)]:
                chosen.append(item)
                used.add((item["global_index"], item["sent"]))
        n_pos_layer = sum(1 for x in layer if x["y"] == 1)
        n_pos_pick = sum(1 for x in chosen if x["y"] == 1)
        if n_pos_layer > 0 and n_pos_pick == 0:
            unused_pos = [x for x in layer if x["y"] == 1 and (x["global_index"], x["sent"]) not in used]
            unused_pos.sort(key=lambda x: (x["global_index"], x["sent"]))
            neg_idx = next((i for i, x in enumerate(chosen) if x["y"] == 0), None)
            if unused_pos and neg_idx is not None:
                chosen[neg_idx] = unused_pos[0]
        picked.extend(chosen)

    return {
        "sampler_version": "r6-readout-within-v1" if within_response else "r6-readout-v1",
        "seed": int(seed),
        "n": len(picked),
        "keys": picked,
    }


def apply_h_std_floor(h_std: torch.Tensor, *, floor_frac: float = 0.1) -> tuple[torch.Tensor, int]:
    """Clamp very small hidden feature dimensions at `floor_frac * median(std)`."""
    vals = h_std.detach().float().view(-1)
    median = float(vals.median().item())
    floor = float(floor_frac) * median
    if floor <= 0.0:
        raise RuntimeError(f"Non-positive std floor: median={median}")
    clamped = torch.clamp(vals, min=floor)
    n_floored = int((vals < floor).sum().item())
    return clamped, n_floored


def compute_readout_stats(
    rows: Sequence[dict[str, Any]],
    collect_fn: Callable[[dict[str, Any], list[int]], torch.Tensor],
    *,
    n: int = 256,
    seed: int = 58,
    floor_frac: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute per-dimension mean and floored std over `n` stratified training sentences."""
    manifest = sample_readout_keys(rows, n=n, seed=seed)
    wanted: dict[int, list[int]] = {}
    for item in manifest["keys"]:
        wanted.setdefault(int(item["global_index"]), []).append(int(item["sent"]))

    vecs: list[torch.Tensor] = []
    for row in rows:
        gi = int(row["global_index"])
        sel = sorted(wanted.get(gi, []))
        if not sel:
            continue
        hidden = collect_fn(row, sel).detach().float().cpu()
        vecs.extend(hidden.unbind(0))
    if not vecs:
        raise RuntimeError("No hidden vectors collected for readout stats")
    mat = torch.stack(vecs, dim=0)
    mu = mat.mean(dim=0)
    raw_std = mat.std(dim=0, unbiased=False)
    std, n_floored = apply_h_std_floor(raw_std, floor_frac=floor_frac)
    summary = {
        "n_sents": int(mat.size(0)),
        "h_mu_l2": float(mu.norm().item()),
        "h_std_median": float(std.median().item()),
        "h_std_max": float(std.max().item()),
        "h_std_min": float(std.min().item()),
        "n_floored_dims": n_floored,
    }
    return mu, std, summary
