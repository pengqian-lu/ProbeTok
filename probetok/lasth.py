"""Internal Last-H baseline feature extraction and linear-head training across all four
readout strategies evaluated in Table R3 (`last_layer`, `selected_layer`, `multi_layer`,
and `mean_pooling`).
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones.base import BackboneBundle, autocast
from .cache import make_cache
from .config import N_LAYERS
from .data import ResponseSample, save_jsonl
from .metrics import delong_auc_se, roc_auc, sigmoid
from .stats import apply_h_std_floor, sample_readout_keys

LASTH_MODES = ("last_layer", "selected_layer", "multi_layer", "mean_pooling")


class LastHHead(nn.Module):
    """Standardized linear head over extracted sentence hidden states."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.head = nn.Linear(self.in_dim, 1)
        self.register_buffer("h_mu", torch.zeros(self.in_dim, dtype=torch.float32))
        self.register_buffer("h_std", torch.ones(self.in_dim, dtype=torch.float32))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        u = (features.float() - self.h_mu.to(features.device)) / self.h_std.to(features.device)
        return self.head(u).reshape(-1)


@torch.no_grad()
def extract_lasth_features(
    bundle: BackboneBundle,
    samples: Sequence[ResponseSample],
    *,
    mode: str = "last_layer",
    selected_layer: int | None = None,
    prefill_chunk: int = 512,
) -> dict[int, torch.Tensor]:
    """Extract per-response sentence feature tensors `[S, D]` for a given readout mode.

    - `last_layer`: final decoder layer post-norm state at sentence end token (`tok_end`).
    - `selected_layer`: intermediate layer `selected_layer` (`hidden_states[selected_layer]`)
      at `tok_end`.
    - `multi_layer`: concatenation of layers `(L // 2, (3 * L) // 4, L)` at `tok_end`.
    - `mean_pooling`: mean across all tokens `tok_start..tok_end` in the last layer.
    """
    if mode not in LASTH_MODES:
        raise ValueError(f"Unknown Last-H mode {mode!r}; expected one of {LASTH_MODES}")
    n_layers = bundle.num_layers
    if mode == "selected_layer" and selected_layer is None:
        raise ValueError("selected_layer mode requires explicit `selected_layer`")
    need_hs = mode in ("selected_layer", "multi_layer")
    mid_layer = n_layers // 2
    q3_layer = (3 * n_layers) // 4

    features: dict[int, torch.Tensor] = {}
    for sample in samples:
        ids = sample.ids_cpu.unsqueeze(0).to(bundle.device)
        total = int(ids.size(1))
        cache = make_cache(bundle.backbone.family, bundle.core)
        hidden_chunks: list[dict[str, torch.Tensor]] = []
        with autocast(bundle.device):
            for start in range(0, total, max(prefill_chunk, 1)):
                piece = ids[:, start : start + prefill_chunk]
                pos = torch.arange(start, start + piece.size(1), device=bundle.device)
                kw = bundle.backbone.core_kwargs(
                    bundle.core,
                    cache,
                    input_ids=piece,
                    position_ids=pos.unsqueeze(0),
                    cache_position=pos,
                    output_hidden_states=need_hs,
                )
                out = bundle.core(**kw)
                cache = out.past_key_values
                rec: dict[str, torch.Tensor] = {"last": out.last_hidden_state[0].detach().float().cpu()}
                if mode == "selected_layer":
                    assert selected_layer is not None
                    if int(selected_layer) >= n_layers:
                        rec["sel"] = rec["last"]
                    else:
                        rec["sel"] = out.hidden_states[int(selected_layer)][0].detach().float().cpu()
                elif mode == "multi_layer":
                    rec["mid"] = out.hidden_states[mid_layer][0].detach().float().cpu()
                    rec["q3"] = out.hidden_states[q3_layer][0].detach().float().cpu()
                hidden_chunks.append(rec)
                del out
        del cache

        last_full = torch.cat([c["last"] for c in hidden_chunks], dim=0)
        if mode == "last_layer":
            ends = torch.tensor([s.tok_end for s in sample.sentences], dtype=torch.long)
            features[sample.global_index] = last_full.index_select(0, ends)
        elif mode == "selected_layer":
            sel_full = torch.cat([c["sel"] for c in hidden_chunks], dim=0)
            ends = torch.tensor([s.tok_end for s in sample.sentences], dtype=torch.long)
            features[sample.global_index] = sel_full.index_select(0, ends)
        elif mode == "multi_layer":
            mid_full = torch.cat([c["mid"] for c in hidden_chunks], dim=0)
            q3_full = torch.cat([c["q3"] for c in hidden_chunks], dim=0)
            ends = torch.tensor([s.tok_end for s in sample.sentences], dtype=torch.long)
            features[sample.global_index] = torch.cat(
                [mid_full.index_select(0, ends), q3_full.index_select(0, ends), last_full.index_select(0, ends)],
                dim=-1,
            )
        elif mode == "mean_pooling":
            vecs = [last_full[s.tok_start : s.tok_end + 1].mean(dim=0) for s in sample.sentences]
            features[sample.global_index] = torch.stack(vecs, dim=0)
    return features


@torch.no_grad()
def extract_all_layer_lasth_features(
    bundle: BackboneBundle,
    samples: Sequence[ResponseSample],
    *,
    prefill_chunk: int = 512,
) -> dict[int, dict[int, torch.Tensor]]:
    """Extract per-sentence `Last-H` features for every decoder layer `1..num_layers` in one pass."""
    n_layers = bundle.num_layers
    by_layer: dict[int, dict[int, torch.Tensor]] = {ell: {} for ell in range(1, n_layers + 1)}
    for sample in samples:
        ids = sample.ids_cpu.unsqueeze(0).to(bundle.device)
        total = int(ids.size(1))
        ends = torch.tensor([s.tok_end for s in sample.sentences], device=bundle.device, dtype=torch.long)
        n_sent = len(ends)
        per_layer_vecs: list[torch.Tensor] = [
            torch.empty((n_sent, bundle.hidden_size), dtype=torch.float32) for _ in range(n_layers + 1)
        ]
        cache = make_cache(bundle.backbone.family, bundle.core)
        with autocast(bundle.device):
            for start in range(0, total, max(prefill_chunk, 1)):
                piece = ids[:, start : start + prefill_chunk]
                pos = torch.arange(start, start + piece.size(1), device=bundle.device)
                kw = bundle.backbone.core_kwargs(
                    bundle.core,
                    cache,
                    input_ids=piece,
                    position_ids=pos.unsqueeze(0),
                    cache_position=pos,
                    output_hidden_states=True,
                )
                out = bundle.core(**kw)
                cache = out.past_key_values
                hit = (ends >= start) & (ends < start + piece.size(1))
                if bool(hit.any()):
                    idx = hit.nonzero().view(-1)
                    rel = ends[idx] - start
                    idx_cpu = idx.cpu()
                    for ell in range(1, n_layers):
                        vecs = out.hidden_states[ell][0].index_select(0, rel).detach().float().cpu()
                        per_layer_vecs[ell][idx_cpu] = vecs
                    per_layer_vecs[n_layers][idx_cpu] = (
                        out.last_hidden_state[0].index_select(0, rel).detach().float().cpu()
                    )
                del out
        del cache
        for ell in range(1, n_layers + 1):
            by_layer[ell][sample.global_index] = per_layer_vecs[ell]
    return by_layer


def select_layer_1se_delong(
    layer_val_evals: dict[int, tuple[Sequence[int], Sequence[float]]],
) -> dict[str, Any]:
    """Select the deepest layer within 1 DeLong standard error of the best validation AUROC."""
    if not layer_val_evals:
        raise ValueError("layer_val_evals must not be empty")
    per_layer: dict[int, dict[str, float]] = {}
    for ell in sorted(layer_val_evals):
        ys, sc = layer_val_evals[ell]
        auc, se = delong_auc_se(ys, sc)
        per_layer[int(ell)] = {"val_auc": float(auc), "se": float(se)}
    valid = [ell for ell, st in per_layer.items() if not math.isnan(st["val_auc"])]
    if not valid:
        raise RuntimeError("No valid validation AUROC across layers")
    best_layer = max(valid, key=lambda ell: (per_layer[ell]["val_auc"], ell))
    best_auc = per_layer[best_layer]["val_auc"]
    best_se = per_layer[best_layer]["se"]
    threshold = best_auc - (best_se if not math.isnan(best_se) else 0.0)
    candidates = [ell for ell in valid if per_layer[ell]["val_auc"] >= threshold - 1e-12]
    pick_layer = max(candidates)
    return {
        "pick_layer": int(pick_layer),
        "best_layer": int(best_layer),
        "best_val_auc": float(best_auc),
        "se": float(best_se),
        "candidates": [int(x) for x in candidates],
        "per_layer": per_layer,
    }


def scan_lasth_layers(
    bundle: BackboneBundle,
    train_samples: Sequence[ResponseSample],
    val_samples: Sequence[ResponseSample],
    test_samples: Sequence[ResponseSample],
    *,
    seed: int = 58,
    lr: float = 1e-3,
    weight_decay: float = 0.5,
    epochs: int = 12,
    patience: int = 4,
    warmup_steps: int = 50,
    batch_sents: int = 64,
    prefill_chunk: int = 512,
    device: str | torch.device | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Scan all decoder layers 1..L for Last-H and select the readout layer via 1-SE DeLong."""
    target_device = bundle.device if device is None else torch.device(device)
    all_samples = list(train_samples) + list(val_samples) + list(test_samples)
    by_layer = extract_all_layer_lasth_features(bundle, all_samples, prefill_chunk=prefill_chunk)
    summaries: dict[int, dict[str, Any]] = {}
    val_evals: dict[int, tuple[list[int], list[float]]] = {}
    for ell in sorted(by_layer):
        res = train_lasth_head(
            train_samples,
            val_samples,
            test_samples,
            by_layer[ell],
            seed=seed,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            patience=patience,
            warmup_steps=warmup_steps,
            batch_sents=batch_sents,
            device=target_device,
            out_dir=None,
        )
        summaries[ell] = res
        val_evals[ell] = (res["best_val_labels"], res["best_val_scores"])

    sel = select_layer_1se_delong(val_evals)
    pick = int(sel["pick_layer"])
    win_summary = dict(summaries[pick])
    result = {
        "pick_layer": pick,
        "best_layer": sel["best_layer"],
        "best_val_auc": sel["best_val_auc"],
        "se": sel["se"],
        "candidates": sel["candidates"],
        "best_val_epoch": win_summary["best_val_epoch"],
        "pick_val_auc": win_summary["best_val_auc"],
        "test_auc": win_summary["test_auc"],
        "per_layer": [
            {
                "layer": ell,
                "best_val_epoch": summaries[ell]["best_val_epoch"],
                "val_auc": summaries[ell]["best_val_auc"],
                "se": sel["per_layer"][ell]["se"],
                "test_auc": summaries[ell]["test_auc"],
            }
            for ell in sorted(summaries)
        ],
    }
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "layer_scan.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        train_lasth_head(
            train_samples,
            val_samples,
            test_samples,
            by_layer[pick],
            seed=seed,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            patience=patience,
            warmup_steps=warmup_steps,
            batch_sents=batch_sents,
            device=target_device,
            out_dir=od,
        )
    return result


def train_lasth_head(
    train_samples: Sequence[ResponseSample],
    val_samples: Sequence[ResponseSample],
    test_samples: Sequence[ResponseSample],
    features_by_gi: dict[int, torch.Tensor],
    *,
    seed: int = 58,
    lr: float = 1e-3,
    weight_decay: float = 0.5,
    epochs: int = 12,
    patience: int = 4,
    warmup_steps: int = 50,
    batch_sents: int = 64,
    device: str | torch.device | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train a Recipe 6 linear head over pre-extracted `Last-H` sentence features."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    first_feat = next(iter(features_by_gi.values()))
    head_mod = LastHHead(int(first_feat.size(-1))).to(dev)
    device = dev

    raw_rows = [
        {"global_index": r.global_index, "task_type": r.task_type, "sentences": [{"y": s.label} for s in r.sentences]}
        for r in train_samples
    ]
    stat_n = min(256, sum(len(r.sentences) for r in train_samples))
    manifest = sample_readout_keys(raw_rows, n=stat_n, seed=seed)
    vecs = [features_by_gi[int(item["global_index"])][int(item["sent"])] for item in manifest["keys"]]
    mat = torch.stack(vecs, dim=0)
    mu = mat.mean(dim=0)
    std, _ = apply_h_std_floor(mat.std(dim=0, unbiased=False), floor_frac=0.1)
    head_mod.h_mu.copy_(mu.to(device))
    head_mod.h_std.copy_(std.to(device))

    n_pos = sum(s.label for r in train_samples for s in r.sentences)
    n_neg = sum(len(r.sentences) for r in train_samples) - n_pos
    pos_weight = torch.tensor([float(n_neg) / max(n_pos, 1)], device=device)

    opt = torch.optim.AdamW([{"params": list(head_mod.head.parameters()), "lr": lr, "weight_decay": weight_decay}])
    rng = random.Random(seed)
    n_sents = [len(r.sentences) for r in train_samples]
    from .train import cosine_lr, pack_sentence_batches

    total_steps = len(pack_sentence_batches(list(range(len(train_samples))), n_sents, batch_sents)) * epochs
    step = 0
    best_val_auc = -1.0
    best_epoch = 1
    stale = 0
    history: list[dict[str, Any]] = []

    def _eval_split(samples: Sequence[ResponseSample]):
        ys_all: list[int] = []
        sc_all: list[float] = []
        recs: list[dict[str, Any]] = []
        head_mod.eval()
        with torch.no_grad():
            for r in samples:
                feat = features_by_gi[r.global_index].to(device)
                lg = head_mod(feat).cpu().tolist()
                ys = [int(s.label) for s in r.sentences]
                sc = [sigmoid(float(x)) for x in lg]
                ys_all.extend(ys)
                sc_all.extend(sc)
                recs.append(
                    {
                        "global_index": r.global_index,
                        "split": r.split,
                        "sents": [
                            {"sent_index": s.sent_index, "y": y, "logit": float(g), "score": v}
                            for s, y, g, v in zip(r.sentences, ys, lg, sc)
                        ],
                    }
                )
        auc = roc_auc(ys_all, sc_all) if ys_all and any(ys_all) and not all(ys_all) else float("nan")
        return auc, recs, ys_all, sc_all

    best_val_labels: list[int] = []
    best_val_scores: list[float] = []
    for epoch in range(1, epochs + 1):
        head_mod.train()
        order = list(range(len(train_samples)))
        rng.shuffle(order)
        batches = pack_sentence_batches(order, n_sents, batch_sents)
        for batch in batches:
            n_b = sum(n_sents[i] for i in batch)
            x_cat = torch.cat([features_by_gi[train_samples[i].global_index] for i in batch], dim=0).to(device)
            y_cat = torch.tensor(
                [float(s.label) for i in batch for s in train_samples[i].sentences], device=device
            )
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(head_mod(x_cat), y_cat, pos_weight=pos_weight, reduction="sum") / n_b
            loss.backward()
            nn.utils.clip_grad_norm_(head_mod.parameters(), 1.0)
            opt.param_groups[0]["lr"] = cosine_lr(step, total_steps, warmup_steps, lr)
            opt.step()
            step += 1

        val_auc, val_recs, val_ys, val_sc = _eval_split(val_samples) if val_samples else (float("nan"), [], [], [])
        test_auc, test_recs, _, _ = _eval_split(test_samples) if test_samples else (float("nan"), [], [], [])
        history.append({"epoch": epoch, "val_auc": val_auc, "test_auc": test_auc})
        if out_dir is not None:
            od = Path(out_dir)
            od.mkdir(parents=True, exist_ok=True)
            if val_recs:
                save_jsonl(od / f"preds_val_epoch{epoch:02d}.jsonl.gz", val_recs, compress=True)
            if test_recs:
                save_jsonl(od / f"preds_test_epoch{epoch:02d}.jsonl.gz", test_recs, compress=True)
        if not math.isnan(val_auc) and val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_val_labels = list(val_ys)
            best_val_scores = list(val_sc)
            stale = 0
        else:
            stale += 1
        if patience > 0 and stale >= patience:
            break

    summary = {
        "best_val_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "test_auc": next((h["test_auc"] for h in history if h["epoch"] == best_epoch), float("nan")),
        "history": history,
        "best_val_labels": best_val_labels,
        "best_val_scores": best_val_scores,
    }
    if out_dir is not None:
        disk_summary = {k: v for k, v in summary.items() if k not in ("best_val_labels", "best_val_scores")}
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "summary.json").write_text(json.dumps(disk_summary, indent=2) + "\n", encoding="utf-8")
    return summary
