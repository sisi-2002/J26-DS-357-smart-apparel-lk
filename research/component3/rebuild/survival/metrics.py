"""Integrated Brier score and C-index, with intervals from draws of whole machines."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from comparison.metrics import machine_draws, paired_bootstrap

from .curves import DAYS


def happened(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """(rows, 30): a breakdown by the end of each day. Needs 30 days of follow-up without a breakdown."""
    time, event = np.asarray(time, dtype=int), np.asarray(event, dtype=bool)
    if (time[~event] < DAYS[-1]).any():
        raise ValueError("a row is censored before day 30")
    return event[:, None] & (time[:, None] <= DAYS)


def ibs(s: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    return float((((1 - s) - happened(time, event)) ** 2).mean())


def risk_score(s: np.ndarray) -> np.ndarray:
    """Expected days lost to breakdown within 30 days."""
    return (1 - s).sum(axis=1)


def pair_counts(score: np.ndarray, time: np.ndarray, event: np.ndarray, code: np.ndarray, machines: int,
                week: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(right, comparable) pairs between every two machines. The first machine has the earlier breakdown."""
    time, event = np.asarray(time, dtype=int), np.asarray(event, dtype=bool)
    pairs = event[:, None] & ((time[None, :] > time[:, None]) | ((time[None, :] == time[:, None]) & ~event[None, :]))
    if week is not None:
        pairs &= week[:, None] == week[None, :]
    right = ((score[:, None] > score[None, :]) + 0.5 * (score[:, None] == score[None, :])).astype(np.float32) * pairs
    member = np.zeros((len(code), machines), dtype=np.float32)
    member[np.arange(len(code)), code] = 1
    return tuple((member.T @ m.astype(np.float32) @ member).astype(float) for m in (right, pairs))


def c_index_draws(blocks: Sequence[pd.DataFrame], scores: Sequence[str], *, draws: int, seed: int, same_week: bool) -> dict[str, np.ndarray]:
    """Per score column: the C-index (mean over blocks) as first value, then one value per draw of machines."""
    names = np.unique(np.concatenate([d["machine_id"].to_numpy(dtype=str) for d in blocks]))
    weights = np.vstack([np.ones(len(names)), machine_draws(names, draws, seed)]).astype(float)
    out = {c: np.zeros(len(weights)) for c in scores}
    for d in blocks:
        code, week = np.searchsorted(names, d["machine_id"].to_numpy(dtype=str)), d["landmark"].to_numpy() if same_week else None
        for c in scores:
            right, pairs = pair_counts(d[c].to_numpy(dtype=float), d["time"], d["event"], code, len(names), week)
            out[c] += ((weights @ right) * weights).sum(axis=1) / ((weights @ pairs) * weights).sum(axis=1) / len(blocks)
    return out


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.nanquantile(values, [0.025, 0.975])
    return float(low), float(high)


def ibs_difference(blocks: Sequence[pd.DataFrame], a: Sequence[np.ndarray], b: Sequence[np.ndarray], *, draws: int, seed: int) -> dict:
    """IBS of curves ``a`` minus curves ``b``, equal weight per block and day."""
    wide = [pd.DataFrame({"machine_id": d["machine_id"].to_numpy(dtype=str)}).join(
        pd.DataFrame(np.column_stack([1 - x, 1 - z, happened(d["time"], d["event"])]).astype(float),
                     columns=[f"{n}{h}" for n in "aby" for h in DAYS])) for d, x, z in zip(blocks, a, b)]
    return paired_bootstrap(wide, "a{}", "b{}", "y{}", draws=draws, seed=seed, horizons=DAYS)
