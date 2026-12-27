"""Breakdown-free curves S(1) .. S(30), one row per machine-week."""
from __future__ import annotations

import numpy as np

from dataset.protocol import HORIZONS

from .plan import LAST_DAY

DAYS = np.arange(1, LAST_DAY + 1)
STAGES = tuple(zip((0, *HORIZONS[:-1]), HORIZONS))  # (0, 7), (7, 14), (14, 30)
TINY = 1e-12


def cumulative(s: np.ndarray) -> np.ndarray:
    """Cumulative hazard on days 0 .. 30, (rows, 31)."""
    return np.column_stack([np.zeros(len(s)), -np.log(np.clip(s, TINY, 1))])


def stage_risks(s: np.ndarray) -> np.ndarray:
    """Risk within each stage, given no breakdown before it."""
    h = cumulative(s)
    return np.column_stack([-np.expm1(h[:, a] - h[:, b]) for a, b in STAGES])


def through(s: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The curve that has risk ``p`` (p7, p14, p30) at the stage ends and keeps the shape of ``s`` in between.

    Where ``s`` has no risk at all in a stage, the stage's risk is spread evenly over its days.
    """
    raw, knots = cumulative(s), np.column_stack([np.zeros(len(p)), -np.log1p(-np.asarray(p, dtype=float))])
    out = np.empty_like(s, dtype=float)
    for k, (a, b) in enumerate(STAGES):
        total = raw[:, b] - raw[:, a]
        even = (np.arange(a + 1, b + 1) - a) / (b - a)
        share = np.divide(raw[:, a + 1:b + 1] - raw[:, [a]], total[:, None], out=np.tile(even, (len(s), 1)), where=total[:, None] > TINY)
        out[:, a:b] = np.exp(-(knots[:, [k]] + share * (knots[:, [k + 1]] - knots[:, [k]])))
    return out


def median_day(s: np.ndarray) -> np.ndarray:
    """First day with S <= 0.5; 0 means 'more than 30 days'."""
    below = s <= 0.5
    return np.where(below.any(axis=1), below.argmax(axis=1) + 1, 0)


def corrected(s: np.ndarray, c) -> np.ndarray:
    """S^(1/c), for breakdowns that were never written down (reliability_v1.yaml, part C)."""
    return s ** (1 / np.asarray(c, dtype=float))


def kaplan_meier(time: np.ndarray, event: np.ndarray, last: int, weights: np.ndarray | None = None, first: int = 1) -> np.ndarray:
    """S on days first .. last. Censored at t means: known to be later than t. ``weights``: (draws, rows) or none."""
    time, event = np.asarray(time, dtype=int), np.asarray(event, dtype=bool)
    w = np.ones((1, len(time))) if weights is None else np.asarray(weights, dtype=float)
    size, late = last - first + 1, np.minimum(time - first, last - first + 1)
    ended, left = np.zeros((len(w), size + 1)), np.zeros((len(w), size + 1))
    for i in range(size + 1):
        here = late == i
        left[:, i] = w[:, here].sum(axis=1)
        ended[:, i] = w[:, here & event].sum(axis=1)
    at_risk = left[:, ::-1].cumsum(axis=1)[:, ::-1][:, :size]
    ended = ended[:, :size]
    s = np.cumprod(1 - np.divide(ended, at_risk, out=np.zeros_like(ended), where=at_risk > 0), axis=1)
    return s[0] if weights is None else s
