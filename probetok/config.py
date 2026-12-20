"""Backbone registry, Recipe 6 hyperparameters, and default selected layers."""
from __future__ import annotations

from dataclasses import dataclass

BACKBONES: dict[str, dict[str, object]] = {
    "qwen35": {
        "hf_id": "Qwen/Qwen3.5-9B",
        "kind": "hybrid_gdn",
        "family": "qwen",
        "hidden_size": 4096,
        "num_layers": 32,
        "dtype": "float16",
        "ple": False,
        "supports_flash_attention_2": False,
    },
    "gemma4": {
        "hf_id": "google/gemma-4-E4B-it",
        "kind": "gemma4_ple",
        "family": "gemma",
        "hidden_size": 2560,
        "num_layers": 42,
        "dtype": "float16",
        "ple": True,
        "supports_flash_attention_2": False,
    },
    "ministral3": {
        "hf_id": "mistralai/Ministral-3-8B-Instruct-2512",
        "kind": "gqa",
        "family": "std",
        "hidden_size": 4096,
        "num_layers": 34,
        "dtype": "float16",
        "ple": False,
        "supports_flash_attention_2": True,
    },
    "granite42": {
        "hf_id": "ibm-granite/granite-4.2-8b",
        "kind": "gqa",
        "family": "std",
        "hidden_size": 4096,
        "num_layers": 40,
        "dtype": "float16",
        "ple": False,
        "supports_flash_attention_2": True,
    },
}

N_LAYERS: dict[str, int] = {k: int(v["num_layers"]) for k, v in BACKBONES.items()}
HIDDEN_SIZES: dict[str, int] = {k: int(v["hidden_size"]) for k, v in BACKBONES.items()}

RAG_CONDITIONS: tuple[str, ...] = (
    "rt-qwen35",
    "rt-gemma4",
    "rt-ministral3",
    "rt-granite42",
    "tp-qwen35",
    "tp-gemma4",
    "tp-ministral3",
    "tp-granite42",
)

CLOSEDBOOK_CONDITIONS: tuple[str, ...] = (
    "cb-qwen35",
    "cb-gemma4",
    "cb-ministral3",
    "cb-granite42",
)

# Validation-selected intermediate readout layers for ProbeTok-sel (1-indexed out of N_LAYERS).
DEFAULT_SELECTED_LAYERS: dict[str, int] = {
    "rt-qwen35": 16,
    "rt-gemma4": 22,
    "rt-ministral3": 18,
    "rt-granite42": 30,
    "tp-qwen35": 18,
    "tp-gemma4": 31,
    "tp-ministral3": 18,
    "tp-granite42": 34,
    "cb-qwen35": 18,
    "cb-gemma4": 30,
    "cb-ministral3": 22,
    "cb-granite42": 33,
}

# Validation-selected readout layers for internal Last-H (1-SE DeLong rule, distinct from ProbeTok-sel).
LASTH_SELECTED_LAYERS: dict[str, int] = {
    "rt-qwen35": 15,
    "rt-gemma4": 22,
    "rt-ministral3": 18,
    "rt-granite42": 30,
    "tp-qwen35": 18,
    "tp-gemma4": 41,
    "tp-ministral3": 18,
    "tp-granite42": 34,
    "cb-qwen35": 18,
    "cb-gemma4": 30,
    "cb-ministral3": 22,
    "cb-granite42": 33,
}

# Paper-reported reference per-dimension std of token embedding tables (Table A4, fp32, unbiased=False).
# Training measures sigma_emb dynamically via compute_embedding_stats() unless overridden.
EMB_STD: dict[str, float] = {
    "qwen35": 0.0135,
    "gemma4": 0.0224,
    "ministral3": 0.0055,
    "granite42": 0.513,
}
PAPER_EMB_STD: dict[str, float] = EMB_STD

R6_CONFIGS: dict[str, dict[str, object]] = {
    "high-wd05": {"lr_tier": "high", "wd_head": 0.5},
    "low-wd05": {"lr_tier": "low", "wd_head": 0.5},
    "high-wd01": {"lr_tier": "high", "wd_head": 0.1},
    "low-wd01": {"lr_tier": "low", "wd_head": 0.1},
}

R6_PROBE_INPUT_LR: dict[str, dict[str, float]] = {
    "qwen35": {"low": 2e-4, "high": 5e-4},
    "gemma4": {"low": 5e-4, "high": 1e-3},
    "ministral3": {"low": 1e-4, "high": 2e-4},
    "granite42": {"low": 1e-2, "high": 2e-2},
}

DEFAULT_R6_CONFIG: dict[str, str] = {
    "rt-qwen35": "high-wd05",
    "rt-gemma4": "low-wd05",
    "rt-ministral3": "high-wd05",
    "rt-granite42": "high-wd05",
    "tp-qwen35": "low-wd01",
    "tp-gemma4": "high-wd05",
    "tp-ministral3": "high-wd05",
    "tp-granite42": "high-wd05",
    "cb-qwen35": "low-wd01",
    "cb-gemma4": "high-wd05",
    "cb-ministral3": "high-wd05",
    "cb-granite42": "high-wd05",
}


def resolve_recipe6_hparams(
    backbone: str,
    config_id: str,
    *,
    sigma_emb: float | None = None,
) -> dict[str, float | str]:
    """Resolve Recipe 6 effective learning rates and head weight decay for a backbone."""
    if backbone not in EMB_STD:
        raise ValueError(f"Unknown backbone {backbone!r}")
    if config_id not in R6_CONFIGS:
        raise ValueError(f"Unknown Recipe 6 config {config_id!r}")
    cfg = R6_CONFIGS[config_id]
    lr_probe = R6_PROBE_INPUT_LR[backbone][str(cfg["lr_tier"])]
    sigma = float(sigma_emb) if sigma_emb is not None else EMB_STD[backbone]
    if sigma <= 0.0 or sigma != sigma:
        raise ValueError(f"sigma_emb must be finite and positive, got {sigma!r}")
    return {
        "r6_config": config_id,
        "lr_probe_input": lr_probe,
        "lr_z_effective": lr_probe / sigma,
        "lr_head": 1e-3,
        "wd_head": float(cfg["wd_head"]),
        "wd_probe": 0.0,
        "sigma_emb": sigma,
    }


@dataclass
class TrainConfig:
    """Configuration for ProbeTok training and offline evaluation."""

    backbone: str
    r6_config: str = "high-wd05"
    read_layer: int | None = None
    truncate_layers: bool = False
    mode: str = "packed"
    arm: str = "1token"
    seed: int = 58
    epochs: int = 12
    patience: int = 4
    warmup_steps: int = 50
    batch_sents: int = 64
    stat_sents: int = 256
    prefill_chunk: int = 512
    row_window: int = 0
    grad_clip: float = 1.0
    grad_scaler_init: float = 256.0
    std_floor_frac: float = 0.1
    label_key: str = "y"
    freeze_probe: bool = False
    last_h_only: bool = False
    ple_mode: str | None = None
    sigma_emb: float | None = None
    sigma_ple: float = 1.0
    probe_gdn: str = "torch_recurrent"
    dtype: str = "float16"
    device: str = "cuda"
