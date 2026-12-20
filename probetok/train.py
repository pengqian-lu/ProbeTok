"""Recipe 6 ProbeTok training and evaluation loop (packed and sequential reference)."""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbones.base import BackboneBundle, autocast, compute_embedding_stats, truncated_layers
from .backbones.gemma4 import compute_ple_stats
from .cache import make_cache
from .config import EMB_STD, N_LAYERS, TrainConfig, resolve_recipe6_hparams
from .data import ResponseSample, attach_tokens, save_jsonl
from .detector import ProbeTokDetector
from .metrics import roc_auc, sigmoid
from .packed import PackedRunner
from .readout import score_head, select_readout_hidden
from .stats import compute_readout_stats


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    """Linear warmup followed by cosine decay down to zero."""
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    if total_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def pack_sentence_batches(order: Sequence[int], n_sents: Sequence[int], batch_sents: int) -> list[list[int]]:
    """Pack response indices into batches of approximately `batch_sents` sentences."""
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_n = 0
    for idx in order:
        n = int(n_sents[idx])
        cur.append(int(idx))
        cur_n += n
        if cur_n >= batch_sents:
            batches.append(cur)
            cur = []
            cur_n = 0
    if cur:
        if batches and cur_n < batch_sents / 2.0:
            batches[-1].extend(cur)
        else:
            batches.append(cur)
    return batches


def build_detector_from_bundle(bundle: BackboneBundle, cfg: TrainConfig) -> ProbeTokDetector:
    """Instantiate a Recipe 6 `ProbeTokDetector` aligned with measured token embedding std."""
    if cfg.sigma_emb is not None:
        sigma_emb = float(cfg.sigma_emb)
    else:
        sigma_emb = float(compute_embedding_stats(bundle.core)["sigma_emb_measured"])
    hp = resolve_recipe6_hparams(cfg.backbone, cfg.r6_config, sigma_emb=sigma_emb)
    ple_kw: dict[str, Any] = {}
    if bundle.backbone.has_ple and not cfg.last_h_only:
        ple_stats = compute_ple_stats(bundle.core)
        ple_kw = {
            "ple_mode": "learned",
            "sigma_ple": ple_stats["sigma_ple"],
            "z_ple_init": ple_stats["z_ple_init"],
        }
    read_layer = cfg.read_layer
    if read_layer is not None and int(read_layer) == bundle.num_layers:
        read_layer = None
    det = ProbeTokDetector(
        bundle.hidden_size,
        float(hp["sigma_emb"]),
        k=1,
        read_layer=read_layer,
        last_h_only=cfg.last_h_only,
        **ple_kw,
    ).to(bundle.device)
    if cfg.freeze_probe or cfg.arm == "frozen":
        det.z.requires_grad_(False)
        if hasattr(det, "z_ple"):
            det.z_ple.requires_grad_(False)
    return det


def _sequential_forward(
    bundle: BackboneBundle,
    sample: ResponseSample,
    detector: ProbeTokDetector,
    *,
    train: bool,
    sent_ids: Sequence[int] | None = None,
    truncate_readout: bool = False,
) -> torch.Tensor:
    """Reference sentence-by-sentence forward with exact cache rollback (used to validate packed)."""
    sel = list(range(len(sample.sentences))) if sent_ids is None else [int(i) for i in sent_ids]
    want_set = set(sel)
    max_si = max(sel)
    ids = sample.ids_cpu.unsqueeze(0).to(bundle.device)
    rl = detector.read_layer
    trunc_layer = rl if (truncate_readout and rl is not None and rl < bundle.num_layers) else None
    need_hs = (trunc_layer is None) and (rl is not None and rl < bundle.num_layers)

    p_emb = bundle.backbone.scale_probe_embedding(bundle, detector.probe_rows()).unsqueeze(0)
    ple = None
    if bundle.backbone.family == "gemma":
        raw_ple = detector.ple_rows()
        if raw_ple is None:
            raise RuntimeError("Gemma-4 detector requires learned PLE probe weights")
        ple = raw_ple.to(device=bundle.device, dtype=bundle.dtype).unsqueeze(0)

    out_vecs: dict[int, torch.Tensor] = {}
    with truncated_layers(bundle.core, trunc_layer, bundle.num_layers):
        cache = make_cache(bundle.backbone.family, bundle.core)
        with torch.no_grad(), autocast(bundle.device):
            p_ids = ids[:, : sample.n_prompt]
            p_out = bundle.core(**bundle.backbone.core_kwargs(bundle.core, cache, input_ids=p_ids))
            cache = p_out.past_key_values
            del p_out

        cur = sample.n_prompt
        for si in range(max_si + 1):
            sent = sample.sentences[si]
            end_tok = int(sent.tok_end) + 1
            if end_tok > cur:
                piece = ids[:, cur:end_tok]
                with torch.no_grad(), autocast(bundle.device):
                    s_out = bundle.core(**bundle.backbone.core_kwargs(bundle.core, cache, input_ids=piece))
                    cache = s_out.past_key_values
                    del s_out
                cur = end_tok
            if si in want_set:
                snap = bundle.backbone.snapshot_cache(cache)
                grad_ctx = torch.enable_grad() if train else torch.no_grad()
                try:
                    with grad_ctx, bundle.backbone.probe_kernel_context(), autocast(bundle.device):
                        kw = bundle.backbone.core_kwargs(
                            bundle.core,
                            cache,
                            inputs_embeds=p_emb,
                            per_layer_inputs=ple,
                            output_hidden_states=need_hs,
                        )
                        out = bundle.core(**kw)
                        h = out.last_hidden_state[0, -1, :]
                        if need_hs:
                            h = select_readout_hidden(
                                h.unsqueeze(0),
                                [t[0, -1:, :] for t in out.hidden_states],
                                [rl],
                                bundle.num_layers,
                            )[0]
                        out_vecs[si] = h if train else h.detach()
                finally:
                    bundle.backbone.restore_cache(cache, snap)
        del cache
    return torch.stack([out_vecs[si] for si in sel], dim=0)


@torch.no_grad()
def score_dataset(
    bundle: BackboneBundle,
    detector: ProbeTokDetector,
    samples: Sequence[ResponseSample],
    *,
    mode: str = "packed",
    prefill_chunk: int = 512,
    row_window: int = 0,
    truncate_readout: bool = False,
    runner: PackedRunner | None = None,
) -> list[dict[str, Any]]:
    """Score all responses in `samples` using a trained `ProbeTokDetector`."""
    detector = detector.to(bundle.device).eval()
    if mode == "packed" and runner is None:
        runner = PackedRunner(
            bundle, prefill_chunk=prefill_chunk, row_window=row_window, truncate_readout=truncate_readout
        )
    preds: list[dict[str, Any]] = []
    for sample in samples:
        if mode == "packed":
            assert runner is not None
            h = runner.forward(sample, [detector], train=False).probe_h[0]
        elif mode == "sequential":
            h = _sequential_forward(bundle, sample, detector, train=False, truncate_readout=truncate_readout)
        else:
            raise ValueError(f"Unknown scoring mode {mode!r}")
        logits = score_head(detector, h, use_autocast=False).cpu().tolist()
        preds.append(
            {
                "global_index": sample.global_index,
                "split": sample.split,
                "sents": [
                    {
                        "sent_index": s.sent_index,
                        "text": s.text,
                        "y": int(s.label) if s.label >= 0 else None,
                        "logit": float(lg),
                        "score": float(sigmoid(float(lg))),
                    }
                    for s, lg in zip(sample.sentences, logits)
                ],
            }
        )
    return preds


@torch.no_grad()
def score_response(
    bundle: BackboneBundle,
    detector: ProbeTokDetector,
    prompt: str,
    response: str,
    *,
    prefill_chunk: int = 512,
    truncate_readout: bool = True,
) -> dict[str, Any]:
    """Score an unlabeled prompt/response pair by auto-splitting sentences."""
    if not str(response).strip():
        return {"prompt": str(prompt), "response": str(response), "sentences": []}
    sample = attach_tokens(
        {"global_index": 0, "split": "test", "prompt": str(prompt), "response": str(response)},
        bundle.tokenizer,
        require_labels=False,
        strict=True,
        pin_memory=False,
    )
    assert sample is not None
    preds = score_dataset(
        bundle,
        detector,
        [sample],
        mode="packed",
        prefill_chunk=prefill_chunk,
        truncate_readout=truncate_readout,
    )
    return {
        "prompt": str(prompt),
        "response": str(response),
        "sentences": [
            {
                "sent_index": s["sent_index"],
                "text": s["text"],
                "logit": s["logit"],
                "prob": s["score"],
            }
            for s in preds[0]["sents"]
        ],
    }


def train_probetok(
    bundle: BackboneBundle,
    train_samples: Sequence[ResponseSample],
    val_samples: Sequence[ResponseSample],
    test_samples: Sequence[ResponseSample],
    cfg: TrainConfig,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Train a ProbeTok detector under Recipe 6 and save checkpoints + val/test predictions."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    emb_stats = compute_embedding_stats(bundle.core)
    det = build_detector_from_bundle(bundle, cfg)
    sigma_emb_used = float(det.sigma_emb.item())
    hp = resolve_recipe6_hparams(cfg.backbone, cfg.r6_config, sigma_emb=sigma_emb_used)

    runner = PackedRunner(
        bundle,
        prefill_chunk=cfg.prefill_chunk,
        row_window=cfg.row_window,
        truncate_readout=cfg.truncate_layers,
    ) if cfg.mode == "packed" else None

    raw_train_dicts = [
        {
            "global_index": r.global_index,
            "task_type": r.task_type,
            "sentences": [{"y": s.label} for s in r.sentences],
        }
        for r in train_samples
    ]
    sample_by_gi = {r.global_index: r for r in train_samples}

    def _collect(row_dict: dict[str, Any], sel: list[int]) -> torch.Tensor:
        samp = sample_by_gi[int(row_dict["global_index"])]
        if cfg.mode == "packed":
            assert runner is not None
            return runner.forward(samp, [det], train=False, sent_ids=sel).probe_h[0]
        return _sequential_forward(bundle, samp, det, train=False, sent_ids=sel, truncate_readout=cfg.truncate_layers)

    stat_n = min(int(cfg.stat_sents), sum(len(r.sentences) for r in train_samples))
    mu, std, stat_summary = compute_readout_stats(
        raw_train_dicts, _collect, n=stat_n, seed=cfg.seed, floor_frac=cfg.std_floor_frac
    )
    det.h_mu.copy_(mu.to(det.h_mu.device))
    det.h_std.copy_(std.to(det.h_std.device))

    trains_z = bool(det.z.requires_grad)
    if trains_z:
        z_params = [det.z]
        if getattr(det, "ple_mode", None) == "learned":
            z_params.append(det.z_ple)
        opt = torch.optim.AdamW(
            [
                {"params": z_params, "lr": float(hp["lr_z_effective"]), "weight_decay": 0.0},
                {"params": list(det.head.parameters()), "lr": float(hp["lr_head"]), "weight_decay": float(hp["wd_head"])},
            ]
        )
    else:
        opt = torch.optim.AdamW(
            [{"params": list(det.head.parameters()), "lr": float(hp["lr_head"]), "weight_decay": float(hp["wd_head"])}]
        )

    use_scaler = bundle.device.type == "cuda" and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg.grad_scaler_init) if use_scaler else None

    n_pos = sum(s.label for r in train_samples for s in r.sentences)
    n_tot = sum(len(r.sentences) for r in train_samples)
    n_neg = n_tot - n_pos
    pos_weight = torch.tensor([float(n_neg) / max(n_pos, 1)], device=bundle.device)

    rng = random.Random(cfg.seed)
    n_sents = [len(r.sentences) for r in train_samples]
    preview_batches = pack_sentence_batches(list(range(len(train_samples))), n_sents, cfg.batch_sents)
    total_steps = len(preview_batches) * cfg.epochs

    step = 0
    best_val_auc = -1.0
    best_epoch = 0
    stale = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        det.train()
        opt.zero_grad(set_to_none=True)
        order = list(range(len(train_samples)))
        rng.shuffle(order)
        batches = pack_sentence_batches(order, n_sents, cfg.batch_sents)

        ep_loss = 0.0
        ep_n = 0
        ep_y: list[int] = []
        ep_scores: list[float] = []

        for batch in batches:
            n_b = sum(n_sents[i] for i in batch)
            for idx in batch:
                samp = train_samples[idx]
                ys = torch.tensor([float(s.label) for s in samp.sentences], device=bundle.device)
                if cfg.mode == "packed":
                    assert runner is not None
                    losses_holder: list[float] = []
                    logits_holder: list[torch.Tensor] = [torch.empty(len(ys))]

                    def on_win(packed):
                        ss, h = packed[0]
                        idx_t = torch.tensor(ss, device=bundle.device, dtype=torch.long)
                        lg = score_head(det, h, use_autocast=use_scaler)
                        per = F.binary_cross_entropy_with_logits(
                            lg, ys.index_select(0, idx_t), pos_weight=pos_weight, reduction="none"
                        )
                        logits_holder[0][idx_t.cpu()] = lg.detach().cpu()
                        losses_holder.append(float(per.sum().item()))
                        loss = per.sum() / n_b
                        if scaler is not None:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()

                    runner.forward(samp, [det], train=True, on_window=on_win)
                    ep_loss += sum(losses_holder)
                    lg_vec = logits_holder[0]
                else:
                    h = _sequential_forward(
                        bundle, samp, det, train=True, truncate_readout=cfg.truncate_layers
                    )
                    lg = score_head(det, h, use_autocast=use_scaler)
                    per = F.binary_cross_entropy_with_logits(lg, ys, pos_weight=pos_weight, reduction="none")
                    loss = per.sum() / n_b
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    ep_loss += float(per.sum().item())
                    lg_vec = lg.detach().cpu()
                ep_n += len(ys)
                ep_y.extend(int(s.label) for s in samp.sentences)
                ep_scores.extend(sigmoid(float(x)) for x in lg_vec.tolist())

            if scaler is not None:
                scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(det.parameters(), cfg.grad_clip)
            if trains_z:
                opt.param_groups[0]["lr"] = cosine_lr(step, total_steps, cfg.warmup_steps, float(hp["lr_z_effective"]))
                opt.param_groups[1]["lr"] = cosine_lr(step, total_steps, cfg.warmup_steps, float(hp["lr_head"]))
            else:
                opt.param_groups[0]["lr"] = cosine_lr(step, total_steps, cfg.warmup_steps, float(hp["lr_head"]))
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

        det.eval()
        val_preds = score_dataset(
            bundle, det, val_samples, mode=cfg.mode, runner=runner, truncate_readout=cfg.truncate_layers
        ) if val_samples else []
        test_preds = score_dataset(
            bundle, det, test_samples, mode=cfg.mode, runner=runner, truncate_readout=cfg.truncate_layers
        ) if test_samples else []

        val_y = [s["y"] for r in val_preds for s in r["sents"]]
        val_s = [s["score"] for r in val_preds for s in r["sents"]]
        test_y = [s["y"] for r in test_preds for s in r["sents"]]
        test_s = [s["score"] for r in test_preds for s in r["sents"]]

        val_auc = roc_auc(val_y, val_s) if val_y and any(val_y) and not all(val_y) else float("nan")
        test_auc = roc_auc(test_y, test_s) if test_y and any(test_y) and not all(test_y) else float("nan")
        rec = {
            "epoch": epoch,
            "train_loss": ep_loss / max(ep_n, 1),
            "train_auc": roc_auc(ep_y, ep_scores) if any(ep_y) and not all(ep_y) else float("nan"),
            "val_auc": val_auc,
            "test_auc": test_auc,
        }
        history.append(rec)

        meta = {
            "backbone": cfg.backbone,
            "read_layer": det.read_layer or bundle.num_layers,
            "n_layers": bundle.num_layers,
            "epoch": epoch,
            "seed": cfg.seed,
            "r6_config": cfg.r6_config,
            "sigma_emb_measured": float(emb_stats["sigma_emb_measured"]),
            "sigma_emb_used": sigma_emb_used,
            "val_auc": val_auc,
            "test_auc": test_auc,
        }
        torch.save(
            {"detector": {k: v.detach().cpu() for k, v in det.state_dict().items()}, "metadata": meta},
            out / f"ckpt_epoch{epoch:02d}.pt",
        )
        if val_preds:
            save_jsonl(out / f"preds_val_epoch{epoch:02d}.jsonl.gz", val_preds, compress=True)
        if test_preds:
            save_jsonl(out / f"preds_test_epoch{epoch:02d}.jsonl.gz", test_preds, compress=True)

        if not math.isnan(val_auc) and val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if cfg.patience > 0 and stale >= cfg.patience:
            break

    if best_epoch > 0:
        best_val_ep: int | None = best_epoch
        best_val_out = best_val_auc
        best_ckpt_name = "ckpt_best.pt"
        shutil.copyfile(out / f"ckpt_epoch{best_epoch:02d}.pt", out / best_ckpt_name)
        test_auc_out = next((h["test_auc"] for h in history if h["epoch"] == best_epoch), float("nan"))
    else:
        last_ep = history[-1]["epoch"] if history else 1
        print(
            "[probetok] Warning: no valid binary validation AUROC; saving ckpt_last.pt instead of ckpt_best.pt",
            file=sys.stderr,
        )
        best_val_ep = None
        best_val_out = float("nan")
        best_ckpt_name = "ckpt_last.pt"
        shutil.copyfile(out / f"ckpt_epoch{last_ep:02d}.pt", out / best_ckpt_name)
        test_auc_out = history[-1]["test_auc"] if history else float("nan")

    summary = {
        "best_val_epoch": best_val_ep,
        "best_val_auc": best_val_out,
        "best_checkpoint": best_ckpt_name,
        "test_auc": test_auc_out,
        "sigma_emb_measured": float(emb_stats["sigma_emb_measured"]),
        "sigma_emb_used": sigma_emb_used,
        "sigma_emb_paper_ref": EMB_STD.get(cfg.backbone),
        "readout_stats": stat_summary,
        "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
