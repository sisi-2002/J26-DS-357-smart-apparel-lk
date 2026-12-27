"""Does the own-record contribution follow the simulator's hidden truth? Impossible in a real factory (part 3)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from comparison.metrics import machine_draws
from survival.metrics import pair_counts


def pair_share(blocks: Sequence[pd.DataFrame], contribution: str, truth: str, group: Sequence[str], *, draws: int, seed: int) -> dict:
    """Share of pairs (same ``group``) in which the higher contribution goes with the higher truth, pooled over blocks.

    Interval from draws of whole machines. Pairs with equal truth are left out.
    """
    names = np.unique(np.concatenate([d["machine_id"].to_numpy(dtype=str) for d in blocks]))
    if not len(names):
        return {"share": np.nan, "low": np.nan, "high": np.nan, "pairs": 0, "rows": 0, "machines": 0}
    weights = np.vstack([np.ones(len(names)), machine_draws(names, draws, seed)]).astype(float)
    right, pairs = np.zeros((len(names), len(names))), np.zeros((len(names), len(names)))
    for d in blocks:
        if d.empty:
            continue
        order = np.unique(-d[truth].to_numpy(dtype=float), return_inverse=True)[1]  # 0 = the highest truth
        code = np.searchsorted(names, d["machine_id"].to_numpy(dtype=str))
        same = d.groupby(list(group), observed=True, sort=True).ngroup().to_numpy()
        r, n = pair_counts(d[contribution].to_numpy(dtype=float), order, np.ones(len(d), dtype=bool), code, len(names), same)
        right += r
        pairs += n
    total = ((weights @ pairs) * weights).sum(axis=1)
    share = np.divide(((weights @ right) * weights).sum(axis=1), total, out=np.full(len(total), np.nan), where=total > 0)
    low, high = np.nanquantile(share[1:], [0.025, 0.975])
    return {"share": float(share[0]), "low": float(low), "high": float(high), "pairs": int(pairs.sum()),
            "rows": int(sum(map(len, blocks))), "machines": len(names)}


def verdict(low: float, limits: dict) -> str:
    return "follows" if low > limits["follows"] else "follows weakly" if low > limits["weakly"] else "does not follow"


def size_slope(rows: pd.DataFrame, contribution: str, truth: str, group: Sequence[str], *, draws: int, seed: int) -> dict:
    """Slope of the truth on the contribution, both minus the mean of the same group. 1 = right size."""
    machine = rows["machine_id"].to_numpy(dtype=str)
    names = np.unique(machine)
    centred = rows[[contribution, truth]] - rows.groupby(list(group), observed=True)[[contribution, truth]].transform("mean")
    x, y = centred[contribution].to_numpy(), centred[truth].to_numpy()
    code = np.searchsorted(names, machine)
    xy, xx = np.bincount(code, x * y, len(names)), np.bincount(code, x * x, len(names))
    w = machine_draws(names, draws, seed)
    low, high = np.quantile((w @ xy) / (w @ xx), [0.025, 0.975])
    return {"slope": float(xy.sum() / xx.sum()), "low": float(low), "high": float(high)}


def days_group(days: pd.Series, edges: Sequence[int]) -> pd.Series:
    """0-90, 91-180, ..., over the last edge: the groups of RELIABILITY.md."""
    labels = [f"{a + 1 if a else 0}-{b}" for a, b in zip(edges, edges[1:])] + [f"over {edges[-1]}"]
    return pd.cut(days, [-1, *edges[1:], np.inf], labels=labels)


def judged(result: dict, need: dict, limits: dict) -> Optional[str]:
    enough = result["rows"] >= need["min_rows"] and result["machines"] >= need["min_machines"]
    return verdict(result["low"], limits) if enough else None
