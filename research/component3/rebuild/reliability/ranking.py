"""Part D: do poor records hurt the ranking, or only the probabilities? Paired by machine."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from comparison.metrics import machine_draws, weighted_ap
from dataset.protocol import HORIZONS


def weighted_top10(y: np.ndarray, p: np.ndarray, date: np.ndarray, w: np.ndarray, k: int = 10) -> np.ndarray:
    """Mean positives among the k highest risks per date, for every row of ``w`` (draws, rows).

    A machine drawn twice takes two places. Equal scores share the remaining places.
    """
    dates = np.unique(date)
    total = np.zeros(len(w))
    for d in dates:
        i = np.flatnonzero(date == d)
        i = i[np.argsort(-p[i], kind="stable")]
        starts = np.r_[0, np.flatnonzero(np.diff(p[i])) + 1]
        wi = w[:, i].astype(float)
        size = np.add.reduceat(wi, starts, axis=1)
        hits = np.add.reduceat(wi * y[i], starts, axis=1)
        before = np.cumsum(size, axis=1) - size
        taken = np.clip(k - before, 0, size)
        total += np.divide(taken * hits, size, out=np.zeros_like(size), where=size > 0).sum(axis=1)
    return total / len(dates)


METRICS = ("average_precision", "top10_hits", "brier", "bias")


def _score(metric: str, y: np.ndarray, p: np.ndarray, date: np.ndarray, w: np.ndarray) -> np.ndarray:
    if metric == "average_precision":
        return weighted_ap(y, p, w)
    if metric == "top10_hits":
        return weighted_top10(y, p, date, w)
    return (w @ ((p - y) ** 2 if metric == "brier" else p - y)) / w.sum(axis=1)


def top10_interval(blocks: Sequence[pd.DataFrame], *, draws: int, seed: int) -> tuple[float, float]:
    """The Top-10 interval of ``preset_minus_complete`` under another bootstrap seed, to see how stable a verdict is."""
    names = np.unique(np.concatenate([d["machine_id"].to_numpy(dtype=str) for d in blocks]))
    weights, per_fold = machine_draws(names, draws, seed), []
    for d in blocks:
        w, date = weights[:, np.searchsorted(names, d["machine_id"].to_numpy(dtype=str))], d["landmark"].to_numpy()
        per_fold.append(np.mean([weighted_top10(d[f"y{h}"].to_numpy(dtype=float), d[f"a{h}"].to_numpy(), date, w)
                                 - weighted_top10(d[f"y{h}"].to_numpy(dtype=float), d[f"b{h}"].to_numpy(), date, w) for h in HORIZONS], axis=0))
    low, high = np.quantile(np.mean(per_fold, axis=0), [0.025, 0.975])
    return float(low), float(high)


def preset_minus_complete(blocks: Sequence[pd.DataFrame], *, draws: int, seed: int) -> pd.DataFrame:
    """Per metric and horizon (and their mean): preset minus complete, with 95% intervals.

    Each block (fold) has machine_id, landmark, y{h}, a{h} (preset) and b{h} (complete).
    """
    names = np.unique(np.concatenate([d["machine_id"].to_numpy(dtype=str) for d in blocks]))
    counts = machine_draws(names, draws, seed)
    out = []
    for metric in METRICS:
        parts = {}
        for h in HORIZONS:
            sums = np.zeros((3, draws + 1))  # difference, preset, complete; column 0 is the data itself
            for d in blocks:
                code = np.searchsorted(names, d["machine_id"].to_numpy(dtype=str))
                y, date = d[f"y{h}"].to_numpy(dtype=float), d["landmark"].to_numpy()
                for lo in range(0, draws + 1, 250):  # in parts, to keep memory low
                    c = np.vstack([np.ones((1, len(names)), dtype=int), counts])[lo: lo + 250]
                    a, b = (_score(metric, y, d[f"{x}{h}"].to_numpy(dtype=float), date, c[:, code]) for x in "ab")
                    sums[:, lo: lo + 250] += np.stack([a - b, a, b])
            parts[h] = sums / len(blocks)
        parts["mean"] = np.mean([parts[h] for h in HORIZONS], axis=0)
        for h, (diff, a, b) in parts.items():
            low, high = np.quantile(diff[1:], [0.025, 0.975])
            out.append({"metric": metric, "horizon": h, "preset": a[0], "complete": b[0], "difference": diff[0],
                        "low": low, "high": high})
    return pd.DataFrame(out)


def ranking_verdict(table: pd.DataFrame, rules: dict) -> dict:
    """The declared rule on the means over horizons and folds."""
    m = table[table["horizon"] == "mean"].set_index("metric")
    limits = {"average_precision": rules["ranking_kept"]["average_precision_interval_within"],
              "top10_hits": rules["ranking_kept"]["top10_hits_interval_within"]}
    inside = {k: bool(-v < m.at[k, "low"] and m.at[k, "high"] < v) for k, v in limits.items()}
    beyond = any(m.at[k, "high"] < -v for k, v in limits.items())
    kept = all(inside.values())
    damaged = bool(abs(m.at["bias", "difference"]) > rules["probabilities_damaged"]["bias_beyond"] or m.at["brier", "low"] > 0)
    ranking = "ranking survives" if kept else "ranking falls" if beyond else "ranking falls slightly"
    return {"within_limits": inside, "ranking_kept": kept, "probabilities_damaged": damaged,
            "wording": f"{ranking}, probabilities {'do not' if kept and damaged else 'are damaged' if damaged else 'are not shown to be damaged'}"}
