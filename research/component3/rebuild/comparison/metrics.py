"""Scores, and paired bootstrap intervals that resample whole machines."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset.protocol import HORIZONS


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-width bins of the predicted probability."""
    which = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(which, minlength=bins)
    gap = np.abs(np.bincount(which, p, bins) - np.bincount(which, y, bins))
    return float(gap[n > 0].sum() / len(y))


def top10(y: np.ndarray, p: np.ndarray, date: np.ndarray, k: int = 10) -> dict[str, float]:
    """Positives among the k highest risks on each date. Equal scores share the remaining places."""
    hits = possible = 0.0
    dates = np.unique(date)
    for d in dates:
        yd, pd_ = y[date == d], p[date == d]
        places = min(k, len(yd))
        cut = np.sort(pd_)[::-1][places - 1]
        above, tied = pd_ > cut, pd_ == cut
        hits += yd[above].sum() + (places - above.sum()) * yd[tied].mean()
        possible += min(places, yd.sum())
    total = y.sum()
    return {"top10_hits": hits / len(dates), "top10_capture": hits / total if total else np.nan,
            "top10_max_capture": possible / total if total else np.nan}


def ordering_violations(p: np.ndarray, tolerance: float = 1e-9) -> int:
    return int(((p[:, 0] > p[:, 1] + tolerance) | (p[:, 1] > p[:, 2] + tolerance)).sum())


def scores(y: Sequence, p: Sequence, date: Sequence, machine: Sequence) -> dict[str, float]:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    both = 0 < y.sum() < len(y)
    return {"rows": len(y), "machines": len(np.unique(np.asarray(machine))), "positives": int(y.sum()),
            "prevalence": float(y.mean()), "mean_p": float(p.mean()), "brier": float(np.mean((p - y) ** 2)),
            "average_precision": float(average_precision_score(y, p)) if y.sum() else np.nan,
            "roc_auc": float(roc_auc_score(y, p)) if both else np.nan, "ece": ece(y, p),
            **top10(y, p, np.asarray(date))}


# --------------------------------------------------------------------------- bootstrap


def machine_draws(machines: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """(draws, machines): how often each machine is drawn. The same draw is used for every fold and horizon."""
    n = len(machines)
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)


def weighted_ap(y: np.ndarray, p: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Average precision per row of ``weights`` (draws, rows); equal to scikit-learn's sample_weight result."""
    order = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]  # last row of each group of equal scores
    w = weights[:, order].astype(float)
    seen = np.cumsum(w, axis=1)[:, ends]
    hits = np.cumsum(w * y[order], axis=1)[:, ends]
    gained = np.diff(hits, axis=1, prepend=0)
    precision = np.divide(hits, seen, out=np.zeros_like(hits), where=seen > 0)
    with np.errstate(invalid="ignore"):
        return (precision * gained).sum(axis=1) / hits[:, -1]


def paired_bootstrap(blocks: Sequence[pd.DataFrame], a: str, b: str, y: str, *, draws: int, seed: int,
                     metric: str = "brier", horizons: Sequence[int] = HORIZONS) -> dict[str, float]:
    """Score of ``a`` minus score of ``b``, equal weight per block and horizon, with a 95% interval.

    Each block (fold) has machine_id and columns {a}{h}, {b}{h}, {y}{h} given as format strings such
    as "a_p{}" . Whole machines are resampled, together across folds. Models are not refitted.
    """
    machines = np.unique(np.concatenate([d["machine_id"].to_numpy(dtype=str) for d in blocks]))
    counts = machine_draws(machines, draws, seed)
    point, boot, terms = 0.0, np.zeros(draws), 0
    for d in blocks:
        code = np.searchsorted(machines, d["machine_id"].to_numpy(dtype=str))
        for h in horizons:
            t = d[y.format(h)].to_numpy(dtype=float)
            pa, pb = d[a.format(h)].to_numpy(dtype=float), d[b.format(h)].to_numpy(dtype=float)
            if metric == "brier":
                loss = (pa - t) ** 2 - (pb - t) ** 2
                total = np.bincount(code, loss, len(machines))
                n = np.bincount(code, minlength=len(machines))
                point += loss.mean()
                boot += (counts @ total) / (counts @ n)
            else:
                one = np.ones((1, len(t)))
                point += float(weighted_ap(t, pa, one)[0] - weighted_ap(t, pb, one)[0])
                for lo in range(0, draws, 250):  # in parts, to keep memory low
                    w = counts[lo: lo + 250][:, code]
                    boot[lo: lo + 250] += weighted_ap(t, pa, w) - weighted_ap(t, pb, w)
            terms += 1
    low, high = np.quantile(boot / terms, [0.025, 0.975])
    return {"difference": point / terms, "low": float(low), "high": float(high), "machines": len(machines), "draws": draws}
