"""Layer readout selection and linear head scoring helpers."""
from __future__ import annotations

from typing import Sequence

import torch

from .detector import ProbeTokDetector


def select_readout_hidden(
    last_hidden: torch.Tensor,
    hidden_states: Sequence[torch.Tensor] | None,
    row_layers: Sequence[int | None],
    num_layers: int,
) -> torch.Tensor:
    """Select per-row readout hidden states across a batch of probe queries.

    Convention matches `transformers`:
    - `read_layer is None` or `read_layer == num_layers`: use `last_hidden` (post `core.norm`).
    - `1 <= read_layer < num_layers`: use `hidden_states[read_layer]` (output of decoder block
      `read_layer - 1`, pre `core.norm`).
    """
    if not row_layers or all(layer is None or int(layer) == int(num_layers) for layer in row_layers):
        return last_hidden
    if hidden_states is None or len(hidden_states) != int(num_layers) + 1:
        raise RuntimeError(
            f"Expected {int(num_layers) + 1} hidden_states tensors, got {0 if hidden_states is None else len(hidden_states)}"
        )
    out = last_hidden.float()
    distinct = sorted({int(x) for x in row_layers if x is not None and int(x) != int(num_layers)})
    for ell in distinct:
        if not 1 <= ell < int(num_layers):
            raise ValueError(f"read_layer={ell} out of range [1, {int(num_layers) - 1}]")
        mask = torch.tensor([x is not None and int(x) == ell for x in row_layers], device=out.device).view(-1, 1)
        out = torch.where(mask, hidden_states[ell].float(), out)
    return out


def score_head(
    detector: ProbeTokDetector,
    hidden: torch.Tensor,
    *,
    use_autocast: bool = False,
) -> torch.Tensor:
    """Standardize `hidden` and apply `detector.head`, returning fp32 logits `[N]`.

    When `use_autocast=False`, any enclosing CUDA autocast region is explicitly
    disabled so linear scoring runs consistently in fp32 both offline and online.
    """
    u = detector.standardize(hidden.float())
    if hidden.is_cuda:
        with torch.amp.autocast("cuda", enabled=bool(use_autocast), dtype=torch.float16):
            logits = detector.head(u)
    else:
        logits = detector.head(u)
    return logits.reshape(-1).float()
