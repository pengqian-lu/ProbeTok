"""CPU verification of all 96 released checkpoints, predictions manifest, and metrics."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from probetok.config import DEFAULT_SELECTED_LAYERS, LASTH_SELECTED_LAYERS, N_LAYERS
from probetok.detector import load_checkpoint
from probetok.lasth import select_layer_1se_delong
from probetok.metrics import delong_auc_se, pr_auc, roc_auc, tune_threshold_max_f1

REPO_ROOT = Path(__file__).resolve().parents[1]


def _naive_delong(labels: list[int], scores: list[float]) -> tuple[float, float]:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    m, k = len(pos), len(neg)

    def psi(x: float, y: float) -> float:
        return 1.0 if x > y else (0.5 if x == y else 0.0)

    v01 = [sum(psi(x, y) for y in neg) / k for x in pos]
    v10 = [sum(psi(x, y) for x in pos) / m for y in neg]
    auc = sum(v01) / m
    s01 = sum((v - auc) ** 2 for v in v01) / (m - 1)
    s10 = sum((v - auc) ** 2 for v in v10) / (k - 1)
    return auc, math.sqrt(s01 / m + s10 / k)


def test_metrics_edge_and_exact_cases():
    ys = [0, 0, 1, 1]
    sc = [0.1, 0.4, 0.35, 0.9]
    auc = roc_auc(ys, sc)
    assert abs(auc - 0.75) < 1e-12
    ap = pr_auc(ys, sc)
    assert 0.7 <= ap <= 1.0
    assert pr_auc([0, 1], [1, 1]) == pytest.approx(0.5)
    assert pr_auc([0, 1, 1], [0.5, 0.5, 0.9]) == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    thr, f1 = tune_threshold_max_f1([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert f1 == 1.0 and 0.2 < thr <= 0.8


def test_delong_auc_se_matches_pairwise_with_ties():
    ys = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    sc = [0.9, 0.2, 0.5, 0.5, 0.8, 0.5, 0.7, 0.1, 0.4, 0.3]
    auc_fast, se_fast = delong_auc_se(ys, sc)
    auc_ref, se_ref = _naive_delong(ys, sc)
    assert abs(auc_fast - auc_ref) < 1e-12
    assert abs(se_fast - se_ref) < 1e-12
    assert abs(auc_fast - roc_auc(ys, sc)) < 1e-12


def test_select_layer_1se_delong_picks_deepest_candidate():
    ys = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    evals = {
        1: (ys, [0.55, 0.6, 0.4, 0.7, 0.5, 0.45, 0.3, 0.2, 0.65, 0.1]),
        2: (ys, [0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4, 0.48, 0.5]),   # AUROC = 0.96, non-zero SE
        3: (ys, [0.88, 0.81, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4, 0.38, 0.45]), # AUROC = 0.92, within 1 SE (~0.044) of layer 2
        4: (ys, [0.4, 0.3, 0.2, 0.1, 0.9, 0.8, 0.7, 0.6, 0.2, 0.9]),    # worse
    }
    sel = select_layer_1se_delong(evals)
    assert sel["best_layer"] == 2
    assert sel["pick_layer"] == 3
    assert set(LASTH_SELECTED_LAYERS) == set(DEFAULT_SELECTED_LAYERS)


def test_all_96_checkpoints_load_cleanly():
    manifest_path = REPO_ROOT / "checkpoints/MANIFEST.json"
    assert manifest_path.is_file(), f"Missing checkpoint manifest: {manifest_path}"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    ckpts = data["checkpoints"]
    assert len(ckpts) == 96
    for entry in ckpts:
        assert isinstance(entry["seed"], int)
        assert isinstance(entry["test_auc"], float)
        fp = REPO_ROOT / entry["path"]
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == entry["sha256"]
        det, meta = load_checkpoint(fp)
        assert isinstance(meta.get("seed"), int) and meta["seed"] == entry["seed"]
        bb = entry["backbone"]
        assert det.hidden_size == det.h_mu.numel()
        assert det.head.weight.shape == (1, det.hidden_size)
        if bb == "gemma4":
            assert det.ple_mode == "learned"
            assert hasattr(det, "z_ple")
        else:
            assert det.ple_mode is None
        if entry["family"].endswith("_sel"):
            assert meta["read_layer"] == DEFAULT_SELECTED_LAYERS[entry["condition"]]
            assert det.read_layer == DEFAULT_SELECTED_LAYERS[entry["condition"]]
        else:
            assert meta["read_layer"] == N_LAYERS[bb]
            assert det.read_layer is None


def test_all_588_predictions_match_manifest():
    manifest_path = REPO_ROOT / "predictions/MANIFEST.json"
    assert manifest_path.is_file(), f"Missing predictions manifest: {manifest_path}"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = data["predictions"]
    assert data["count"] == 588 and len(entries) == 588
    for entry in entries:
        fp = REPO_ROOT / entry["path"]
        assert fp.is_file(), f"Missing prediction archive: {fp}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == entry["sha256"], f"SHA-256 mismatch: {fp}"


def test_all_26_dataset_files_match_sha256sums():
    sums_path = REPO_ROOT / "data/SHA256SUMS"
    assert sums_path.is_file(), f"Missing dataset SHA256SUMS: {sums_path}"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 26
    for ln in lines:
        expected, rel = ln.split(None, 1)
        fp = REPO_ROOT / "data" / rel.strip()
        assert fp.is_file(), f"Missing bundled dataset file: {fp}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected, f"SHA-256 mismatch: {fp}"
