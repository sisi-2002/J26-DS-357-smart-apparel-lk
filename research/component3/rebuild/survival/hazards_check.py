"""Do hazard ratios stay constant over the 30 days? A robust score test per feature, clustered by machine."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from reliability.evidence import holm


def proportional_hazards(x: np.ndarray, names: list[str], time: np.ndarray, event: np.ndarray, beta: np.ndarray,
                         machine: np.ndarray) -> pd.DataFrame:
    """Test of adding feature x log(day) to the Cox model, for each feature and for the risk score x @ beta.

    Built from Schoenfeld residuals (feature of the row that broke down minus the average of the rows still at
    risk). Each row's own part of the score, its share in all risk sets included, is summed per machine. The
    score is adjusted for having estimated the coefficients; the same step removes the effect of the penalty.
    Positive z: the effect grows with the days ahead.
    """
    time, event = np.asarray(time, dtype=int), np.asarray(event, dtype=bool)
    n, p = x.shape
    risk = np.exp(x @ beta - (x @ beta).max())
    days = np.unique(time[event])
    g = np.log(days)
    g = g - np.average(g, weights=[np.sum(event & (time == d)) for d in days])
    base, late = np.zeros((n, p)), np.zeros((n, p))
    info, cross = np.zeros((p, p)), np.zeros((p, p))
    for d, gd in zip(days, g):
        at = time >= d
        broke = event & (time == d)
        w, xa = risk[at], x[at]
        s0 = w.sum()
        mean = w @ xa / s0
        v = (xa * (w / s0)[:, None]).T @ xa - np.outer(mean, mean)
        part = -(broke.sum() / s0) * risk[at][:, None] * (xa - mean)
        base[at] += part
        late[at] += gd * part
        base[broke] += x[broke] - mean
        late[broke] += gd * (x[broke] - mean)
        info += broke.sum() * v
        cross += gd * broke.sum() * v
    adjust = cross @ np.linalg.pinv(info, rcond=1e-8, hermitian=True)
    own = late - base @ adjust.T
    own = np.column_stack([own, own @ beta])
    code = np.unique(machine, return_inverse=True)[1]
    per = np.zeros((code.max() + 1, p + 1))
    np.add.at(per, code, own)
    total, spread = per.sum(axis=0), np.sqrt(((per - per.mean(axis=0)) ** 2).sum(axis=0) * len(per) / (len(per) - 1))
    usable = spread > 1e-9 * max(spread.max(), 1e-30)
    z = np.divide(total, spread, out=np.zeros(p + 1), where=usable)
    out = pd.DataFrame({"feature": [*names, "overall risk score"], "z": z, "p_value": np.where(usable, 2 * norm.sf(np.abs(z)), 1.0)})
    return out.assign(p_adjusted=holm(out["p_value"]))
