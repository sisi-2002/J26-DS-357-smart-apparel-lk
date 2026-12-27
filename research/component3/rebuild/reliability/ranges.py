"""Part A: Gamma-Poisson ranges for a machine's risk, and how often they contain the true risk."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import gamma

from comparison.hazard import HazardModel, _log_odds, combine
from comparison.metrics import machine_draws
from dataset.protocol import HORIZONS

from .plan import mean_interval

LEVELS = (0.80, 0.90)


def rate_quantile(model: HazardModel, frame: pd.DataFrame, q: float) -> np.ndarray:
    """Quantile of the machine's rate: Gamma(k * type_rate + breakdowns, k + days_observed)."""
    m = model.model
    days = frame["days_observed"].to_numpy(dtype=float) + m.k
    return gamma.ppf(q, m.rate(frame) * days, scale=1 / days)  # rate * days = the Gamma shape


def carry(model: HazardModel, frame: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
    """A rate through the model's own exposure, stage calibration and combination: p7, p14, p30."""
    stage = -np.expm1(-rate[:, None] * model.model.exposure(frame))
    return combine(np.column_stack([c.predict_proba(_log_odds(stage[:, [j]]))[:, 1] for j, c in enumerate(model.calibrators)]))


def risk_ranges(model: HazardModel, frame: pd.DataFrame) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """{level: (low, high)}, each (rows, horizons). Needs positive calibration slopes."""
    if min(c["slope"] for c in model.calibration.values()) <= 0:
        raise ValueError("a calibration slope is not positive, so quantiles cannot be carried through")
    return {v: tuple(carry(model, frame, rate_quantile(model, frame, q)) for q in ((1 - v) / 2, (1 + v) / 2)) for v in LEVELS}


def likelihood_k(model: HazardModel, train: pd.DataFrame, limits: tuple[float, float]) -> dict:
    """k by negative-binomial likelihood: each machine once, at its last training row."""
    last = train.sort_values("landmark").groupby("machine_id").tail(1)
    last = last[last["days_observed"] > 0]
    n, days = last["bd_count_all"].fillna(0).to_numpy(dtype=float), last["days_observed"].to_numpy(dtype=float)
    prior = last["machine_type"].map(model.model.type_rate).astype(float).fillna(model.model.overall).to_numpy()

    def loss(log_k):
        k = np.exp(log_k)
        a = k * prior
        return -np.sum(gammaln(n + a) - gammaln(a) + a * np.log(k / (k + days)) + n * np.log(days / (k + days)))

    grid = np.linspace(*np.log(limits), 200)  # a coarse look first, so a local dip cannot trap the search
    i = int(np.argmin([loss(x) for x in grid]))
    best = minimize_scalar(loss, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded")
    k = float(np.exp(best.x))
    return {"k": k, "machines": len(last), "at_limit": bool(k < limits[0] * 1.02 or k > limits[1] * 0.98)}


def coverage(rows: pd.DataFrame, ranges: dict, rules: dict, boot: dict, truth: str = "p{}_true") -> pd.DataFrame:
    """Share of rows whose range contains the true risk: overall and by days observed."""
    names = np.unique(rows["machine_id"].to_numpy(dtype=str))
    weights = machine_draws(names, boot["draws"], boot["seed"])
    machines, days = rows["machine_id"].to_numpy(dtype=str), rows["days_observed"].to_numpy(dtype=float)
    edges, tol, need = [-1, *rules["days_bins"][1:], np.inf], rules["contains"]["tolerance"], rules["pass"]["bin_counts_if"]
    bins = [("all", np.ones(len(rows), dtype=bool))]
    for lo, hi in zip(edges, edges[1:]):
        name = f"over {lo}" if hi == np.inf else f"{lo + 1 if lo >= 0 else 0}-{hi}"
        bins.append((name, (days > lo) & (days <= hi)))
    out = []
    for level, (low, high) in ranges.items():
        for j, h in enumerate(HORIZONS):
            true = rows[truth.format(h)].to_numpy(dtype=float)
            inside = ((true >= low[:, j] - tol) & (true <= high[:, j] + tol)).astype(float)
            for name, keep in bins:
                if not keep.any():
                    continue
                n_machines = len(np.unique(machines[keep]))
                share, lo_ci, hi_ci = mean_interval(inside, machines, weights, names, keep)
                counts = name == "all" or (keep.sum() >= need["min_rows"] and n_machines >= need["min_machines"])
                limit = rules["pass"]["overall_within" if name == "all" else "every_bin_within"]
                out.append({"level": level, "horizon": h, "days": name, "rows": int(keep.sum()), "machines": n_machines,
                            "coverage": share, "low": lo_ci, "high": hi_ci,
                            "above_range": float((true > high[:, j] + tol)[keep].mean()),
                            "below_range": float((true < low[:, j] - tol)[keep].mean()),
                            "median_width": float(np.median((high - low)[keep, j])), "judged": bool(counts),
                            "ok": bool(abs(share - level) <= limit + 1e-12) if counts else None})
    return pd.DataFrame(out)


def passes(table: pd.DataFrame) -> bool:
    return bool(table.loc[table["judged"], "ok"].astype(bool).all())
