"""Core package exports for ProbeTok."""
from __future__ import annotations

from .config import (
    BACKBONES,
    CLOSEDBOOK_CONDITIONS,
    DEFAULT_SELECTED_LAYERS,
    EMB_STD,
    LASTH_SELECTED_LAYERS,
    N_LAYERS,
    RAG_CONDITIONS,
    R6_CONFIGS,
    R6_PROBE_INPUT_LR,
    TrainConfig,
)
from .detector import ProbeTokDetector, load_checkpoint
from .metrics import bootstrap_auc_ci, delong_auc_se, pr_auc, roc_auc, tune_threshold_max_f1
from .online import OnlineDetectorSession, verify_online_equivalence
from .splitter import OnlineSentenceTracker, first_sentence_end, is_speculative_boundary, split_sentences, split_sentences_online
from .train import score_response

__all__ = [
    "BACKBONES",
    "CLOSEDBOOK_CONDITIONS",
    "DEFAULT_SELECTED_LAYERS",
    "EMB_STD",
    "LASTH_SELECTED_LAYERS",
    "N_LAYERS",
    "OnlineDetectorSession",
    "OnlineSentenceTracker",
    "ProbeTokDetector",
    "R6_CONFIGS",
    "R6_PROBE_INPUT_LR",
    "RAG_CONDITIONS",
    "TrainConfig",
    "bootstrap_auc_ci",
    "delong_auc_se",
    "first_sentence_end",
    "is_speculative_boundary",
    "load_checkpoint",
    "pr_auc",
    "roc_auc",
    "score_response",
    "split_sentences",
    "split_sentences_online",
    "tune_threshold_max_f1",
    "verify_online_equivalence",
]
