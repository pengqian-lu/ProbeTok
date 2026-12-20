"""Ministral-3 8B backbone loader (extracted text-only causal LM with FP8 dequantization)."""
from __future__ import annotations

from .base import CheckpointRemapBackbone


class Ministral3Backbone(CheckpointRemapBackbone):
    """Loader for `mistralai/Ministral-3-8B-Instruct-2512`."""

    tokenizer_kwargs = {"use_fast": True, "fix_mistral_regex": True}
    key_map = [("language_model.model.", "model."), ("language_model.lm_head.", "lm_head.")]

    @property
    def text_class(self):
        from transformers import Ministral3ForCausalLM

        return Ministral3ForCausalLM
