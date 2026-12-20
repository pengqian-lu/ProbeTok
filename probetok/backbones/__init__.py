"""Frozen decoder backbone factory and registry."""
from __future__ import annotations

from ..config import BACKBONES
from .base import Backbone, BackboneBundle, CheckpointRemapBackbone, InferenceMode, autocast, truncated_layers
from .gemma4 import Gemma4Backbone
from .granite42 import Granite42Backbone
from .ministral3 import Ministral3Backbone
from .qwen35 import Qwen35Backbone

_CLASSES: dict[str, type[Backbone]] = {
    "qwen35": Qwen35Backbone,
    "gemma4": Gemma4Backbone,
    "ministral3": Ministral3Backbone,
    "granite42": Granite42Backbone,
}


def get_backbone(name: str, *, hf_id_override: str | None = None) -> Backbone:
    """Instantiate a backbone loader by canonical name."""
    if name not in BACKBONES:
        raise KeyError(f"Unknown backbone {name!r}; expected one of {tuple(BACKBONES)}")
    spec = BACKBONES[name]
    cls = _CLASSES[name]
    return cls(
        name=name,
        hf_id=hf_id_override or str(spec["hf_id"]),
        kind=str(spec["kind"]),
        family=str(spec["family"]),
        hidden_size=int(spec["hidden_size"]),
        num_layers=int(spec["num_layers"]),
        has_ple=bool(spec["ple"]),
        supports_flash_attention_2=bool(spec["supports_flash_attention_2"]),
    )


__all__ = [
    "Backbone",
    "BackboneBundle",
    "CheckpointRemapBackbone",
    "Gemma4Backbone",
    "Granite42Backbone",
    "InferenceMode",
    "Ministral3Backbone",
    "Qwen35Backbone",
    "autocast",
    "get_backbone",
    "truncated_layers",
]
