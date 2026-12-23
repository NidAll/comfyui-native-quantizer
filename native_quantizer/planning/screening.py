"""Reject candidates that clearly miss the layer gate from a sample of rows.

Encoding a whole layer only to find that its error is far above the gate is the
main cost of mixed planning. The layer's squared relative error is an average of
per-row errors weighted by row energy. Drawing rows in proportion to their energy
therefore gives an unbiased estimate, even if a few rows carry most of the weight.
Clipping the draws makes Hoeffding's inequality apply, which bounds the chance
that a rejected candidate was really within the gate.

Only rejection is decided here. A candidate that is accepted has always been
encoded and measured in full, so sampling can never let a layer past the gate.
"""

from __future__ import annotations

import math
import torch
from dataclasses import dataclass
from typing import Callable, Optional

SCREEN_ROWS = 256
PILOT_ROWS = 32
# Chance, per screened candidate, of rejecting one that a full encode would accept.
FALSE_REJECTION = 1e-9
# Draws count for at most this multiple of the squared gate.
CLIP = 3.0
# Below this multiple the bound cannot succeed, so the pilot stops early.
PILOT_FACTOR = 1.0 + CLIP * math.sqrt(math.log(1 / FALSE_REJECTION) / (2 * SCREEN_ROWS)) - 0.15
# Chunk shapes move errors by rounding only; this keeps that from deciding.
ROUNDING_MARGIN = 1e-3


@dataclass(frozen=True)
class ScreenedOut:
    relative_l2: float  # estimate, for the report
    rows: int


def screen_candidate(row_energy: torch.Tensor, row_errors: Callable[[torch.Tensor], torch.Tensor],
                     gate: float, seed: int) -> Optional[ScreenedOut]:
    """Return an estimate if the candidate is certainly above ``gate``, else None.

    ``row_energy`` holds each row's squared norm. ``row_errors`` encodes the rows
    it is given and returns their squared errors."""
    total = float(row_energy.sum())
    limit = gate * gate
    if row_energy.numel() < 4 * SCREEN_ROWS or not math.isfinite(total) or total <= 0 or limit <= 0:
        return None
    generator = torch.Generator().manual_seed(seed)
    draws = torch.multinomial(row_energy / total, SCREEN_ROWS, replacement=True, generator=generator)

    def relative(part: torch.Tensor) -> torch.Tensor:
        rows, position = part.unique(return_inverse=True)
        return (row_errors(rows).double() / row_energy[rows])[position]
    pilot = relative(draws[:PILOT_ROWS])
    if not float(pilot.mean()) > PILOT_FACTOR * limit:
        return None
    values = torch.cat((pilot, relative(draws[PILOT_ROWS:])))
    ceiling = CLIP * limit
    bound = float(values.clamp(max=ceiling).mean()) - ceiling * math.sqrt(
        math.log(1 / FALSE_REJECTION) / (2 * SCREEN_ROWS))
    if not bound > limit * (1 + ROUNDING_MARGIN):
        return None
    return ScreenedOut(math.sqrt(float(values.mean())), SCREEN_ROWS)
