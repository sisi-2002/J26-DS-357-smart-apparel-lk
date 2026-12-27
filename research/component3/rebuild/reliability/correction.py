"""Part C: correct forecasts for breakdowns that were never written down."""
from __future__ import annotations

import numpy as np
import pandas as pd


def correct(p: np.ndarray, c) -> np.ndarray:
    """1 - (1 - p)^(1/c). If breakdowns are missed at random, the recorded rate is c times the true rate."""
    c = np.asarray(c, dtype=float)
    if ((c <= 0) | (c > 1)).any():
        raise ValueError("c must be above 0 and at most 1")
    return -np.expm1(np.log1p(-np.asarray(p, dtype=float)) / c)


def logged_share(breakdowns: pd.DataFrame, first, last, machines=None) -> tuple[float, int]:
    """(share written down, all true breakdowns) on days first..last, both included. No breakdowns: c = 1."""
    day = breakdowns["day"]
    keep = (day >= pd.Timestamp(first)) & (day <= pd.Timestamp(last))
    if machines is not None:
        keep &= breakdowns["machine_id"].isin(machines)
    n = int(keep.sum())
    written = int(breakdowns.loc[keep, "logged"].sum())
    # An audit that finds nothing in the book cannot give a c either; it is treated like no audit.
    return (written / n if written else 1.0), n


def audit_window(evaluation_start, weeks: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The last ``weeks`` weeks before the evaluation block starts."""
    start = pd.Timestamp(evaluation_start)
    return start - pd.Timedelta(days=7 * weeks), start - pd.Timedelta(days=1)


def repeated_audits(breakdowns: pd.DataFrame, machines: pd.DataFrame, weeks: int, *, repeats: int, first, before,
                    size: int | None, seed: int) -> pd.DataFrame:
    """Audits on random dates; ``size`` machines under record for the whole audit, or the whole floor."""
    rng = np.random.default_rng([seed, weeks, size or 0])
    first, before = pd.Timestamp(first), pd.Timestamp(before)
    starts = (before - first).days - 7 * weeks + 1
    out = []
    for _ in range(repeats):
        a = first + pd.Timedelta(days=int(rng.integers(starts)))
        b = a + pd.Timedelta(days=7 * weeks - 1)
        chosen = None
        if size:
            under = machines.loc[(machines["records_start"] <= a) & (machines["records_end"] >= b), "machine_id"].to_numpy(dtype=str)
            chosen = rng.choice(np.sort(under), min(size, len(under)), replace=False)
        c, n = logged_share(breakdowns, a, b, chosen)
        out.append({"start": a, "end": b, "c": c, "breakdowns": n, "machines": len(chosen) if size else np.nan})
    return pd.DataFrame(out)
