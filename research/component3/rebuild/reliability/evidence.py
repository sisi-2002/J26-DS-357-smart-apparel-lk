"""Part B: does the amount of evidence change how a forecast should be read?

logit P(y) = a + b*logit(p) + c*E + d*E*logit(p), standard errors clustered by machine.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2

from comparison.hazard import _log_odds, _ShrunkRate
from comparison.metrics import machine_draws


def fit_logit(x: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None, start: Optional[np.ndarray] = None) -> np.ndarray:
    """Maximum likelihood by Newton steps, with step halving."""
    w = np.ones(len(y)) if w is None else w
    beta = np.zeros(x.shape[1]) if start is None else start.copy()

    def loss(b):
        eta = x @ b
        return float(np.sum(w * (np.logaddexp(0, eta) - y * eta)))

    current = loss(beta)
    for _ in range(100):
        p = expit(x @ beta)
        step = np.linalg.solve((x * (w * p * (1 - p))[:, None]).T @ x, x.T @ (w * (y - p)))
        size = 1.0
        while loss(beta + size * step) > current + 1e-12 and size > 1e-6:
            size /= 2
        beta = beta + size * step
        new = loss(beta)
        if abs(current - new) < 1e-10 * (abs(current) + 1):
            return beta
        current = new
    raise RuntimeError("the logistic fit did not converge")


def clustered_covariance(x: np.ndarray, y: np.ndarray, beta: np.ndarray, cluster: np.ndarray) -> np.ndarray:
    """Sandwich covariance; rows of one machine may be correlated in any way."""
    p = expit(x @ beta)
    bread = np.linalg.inv((x * (p * (1 - p))[:, None]).T @ x)
    codes, names = pd.factorize(cluster)
    scores = np.zeros((len(names), x.shape[1]))
    np.add.at(scores, codes, x * (y - p)[:, None])
    g = len(names)
    return bread @ (scores.T @ scores) @ bread * g / (g - 1)


def design(p: np.ndarray, e: np.ndarray, folds: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """(without E, with E). E is centred; the last two columns of the second are E and E*logit(p)."""
    lp, e = _log_odds(p), e - e.mean()
    base = [np.ones(len(p)), lp]
    if folds is not None:
        base += [(folds == f).astype(float) for f in np.unique(folds)[1:]]
    return np.column_stack(base), np.column_stack([*base, e, e * lp])


def evidence_test(p: np.ndarray, y: np.ndarray, e: np.ndarray, machine: np.ndarray, *, draws: int = 0, seed: int = 0,
                  folds: Optional[np.ndarray] = None) -> dict:
    """Joint test of c = d = 0, and how much the recalibrated forecast moves when E is added."""
    y = np.asarray(y, dtype=float)
    small, full = design(p, e, folds)
    b0, b1 = fit_logit(small, y), fit_logit(full, y)
    cov = clustered_covariance(full, y, b1, machine)
    cd = b1[-2:]
    wald = float(cd @ np.linalg.solve(cov[-2:, -2:], cd))
    centred = e - e.mean()
    at = np.quantile(centred, [0.1, 0.9])
    out = {"rows": len(y), "machines": len(np.unique(machine)), "a": b1[0], "b": b1[1], "c": cd[0], "d": cd[1],
           "se_b": cov[1, 1] ** 0.5, "se_c": cov[-2, -2] ** 0.5, "se_d": cov[-1, -1] ** 0.5, "wald": wald, "p_value": float(chi2.sf(wald, 2)),
           "slope_low_evidence": b1[1] + cd[1] * at[0], "slope_high_evidence": b1[1] + cd[1] * at[1],
           "effect": float(np.mean(np.abs(expit(full @ b1) - expit(small @ b0))))}
    if draws:
        names, code = np.unique(machine, return_inverse=True)
        boot = np.empty(draws)
        for i, count in enumerate(machine_draws(names, draws, seed)):
            w = count[code].astype(float)
            keep = w > 0
            xs, xf, yk, wk = small[keep], full[keep], y[keep], w[keep]
            s, f = fit_logit(xs, yk, wk, b0), fit_logit(xf, yk, wk, b1)
            boot[i] = np.average(np.abs(expit(xf @ f) - expit(xs @ s)), weights=wk)
        out["effect_low"], out["effect_p95"] = (float(v) for v in np.quantile(boot, [0.05, 0.95]))
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in out.items()}


def holm(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1)
    return out


def verdict(adjusted_p: float, effect: float, effect_p95: float, rules: dict) -> str:
    if adjusted_p < rules["alpha"] and effect >= rules["effect_limit"]:
        return "evidence matters"
    return "no material effect" if effect_p95 < rules["effect_limit"] else "unclear"


class RawRate(_ShrunkRate):
    """Diagnostic only: breakdowns / days observed, no shrinkage; half a breakdown where none is recorded."""

    def rate(self, frame: pd.DataFrame) -> np.ndarray:
        n = np.maximum(frame["bd_count_all"].fillna(0).to_numpy(dtype=float), 0.5)
        days = frame["days_observed"].to_numpy(dtype=float)
        # Rows with 0 days are left out of the test; a finite value only keeps the calibration defined.
        return np.divide(n, days, out=np.full(len(days), self.overall), where=days > 0)
