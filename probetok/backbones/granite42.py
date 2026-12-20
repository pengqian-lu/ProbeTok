"""Granite-4.2 8B backbone loader."""
from __future__ import annotations

from .base import Backbone


class Granite42Backbone(Backbone):
    """Loader for `ibm-granite/granite-4.2-8b`."""

    tokenizer_kwargs = {"use_fast": True, "fix_mistral_regex": True}
