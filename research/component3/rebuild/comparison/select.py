"""The declared selection rule, on saved predictions and recorded labels only."""
from __future__ import annotations

from typing import Mapping, Sequence

from .candidates import MODELS


def tied_models(scores: Mapping[str, Mapping[str, float]], width: float) -> list[str]:
    """Models within ``width`` of the lowest mean Brier, simplest first."""
    lowest = min(s["brier"] for s in scores.values())
    return [m for m in MODELS if m in scores and scores[m]["brier"] <= lowest + width]


def rank_models(scores: Mapping[str, Mapping[str, float]], width: float) -> Sequence[str]:
    """Best first. Lowest mean Brier wins; models within ``width`` of it are decided by average
    precision, then by simplicity. The next place is found by the same rule among the rest."""
    left, order = dict(scores), []
    while left:
        tied = tied_models(left, width)
        best = max(tied, key=lambda m: (left[m]["average_precision"], -MODELS.index(m)))
        order.append(best)
        del left[best]
    return order
