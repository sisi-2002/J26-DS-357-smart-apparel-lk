"""True breakdown risk p7/p14/p30 (SIMULATOR_SPEC §7, §12).

For machine i on emitted date t, the window starts at 00:00 of t and covers days
t .. t+h-1. From the state at the start of day t (before that day's PM), the
engine's daily steps are replayed with no breakdowns: realised PM, hazard
increment, wear. p_h = 1 - exp(-sum dH). Given no breakdown the state evolves
deterministically, so this is the engine's exact probability of at least one
breakdown in the window.

SIMULATED GROUND TRUTH: for N2 analysis and simulator checks only, never a model feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZONS_DAYS, MAX_HORIZON_DAYS
from .engine import TrueHistory
from .failure import hazard_increment, hazard_scale

RISK_COLUMNS = ("machine_id", "date", *(f"p{h}_true" for h in HORIZONS_DAYS))


def cumulative_hazards(history: TrueHistory, *, chunk_days: int = 128) -> np.ndarray:
    """Return H with shape (len(HORIZONS_DAYS), T, n) for the T emitted days."""
    if history.v_start is None:
        raise ValueError("true risk needs the daily state: run simulate_truth(..., keep_state=True)")
    cfg, cal, fleet, modes, pm = history.config, history.calendar, history.fleet, history.modes, history.pm
    if cal.emitted_end_idx + MAX_HORIZON_DAYS - 1 >= cal.n_days:
        raise ValueError("calendar tail too short for the longest horizon")
    install_idx = (fleet.install_date - np.datetime64(cal.burn_in_start, "D")).astype(int)
    starts = np.arange(cal.emitted_start_idx, cal.emitted_end_idx + 1)
    keep_at = {h - 1: j for j, h in enumerate(HORIZONS_DAYS)}
    out = np.empty((len(HORIZONS_DAYS), len(starts), fleet.n))
    rho_pm = cfg.repair.rho_pm

    for lo in range(0, len(starts), chunk_days):
        t = starts[lo: lo + chunk_days]
        v = history.v_start[t].copy()  # (T, n, M)
        h_cum = np.zeros((len(t), fleet.n))
        for k in range(MAX_HORIZON_DAYS):
            d = t + k
            installed = install_idx[None, :] <= d[:, None]  # (T, n)
            pm_today = pm.done[:, d].T & installed
            v[pm_today] *= 1.0 - rho_pm
            hours = np.where(installed & cal.is_working[d][:, None], fleet.hours_per_day[None, :], 0.0)
            age = fleet.age_years[None, :] + (d[:, None] - cal.emitted_start_idx) / 365.25
            scale = hazard_scale(fleet, age, cfg.failure.hazard_ratio_per_year)
            h_cum += hazard_increment(v, hours, modes, scale).sum(axis=-1)
            v += hours[..., None] * modes.available
            if k in keep_at:
                out[keep_at[k], lo: lo + len(t)] = h_cum
    return out


def compute_true_risk(history: TrueHistory) -> pd.DataFrame:
    """One row per machine and emitted day: machine_id, date, p7_true, p14_true, p30_true."""
    cal, fleet = history.calendar, history.fleet
    p = -np.expm1(-cumulative_hazards(history))  # (H, T, n)
    dates = cal.dates[cal.emitted_start_idx: cal.emitted_end_idx + 1]
    n_t = len(dates)
    df = pd.DataFrame({
        "machine_id": np.repeat(fleet.machine_id, n_t),
        "date": pd.to_datetime(np.tile(dates, fleet.n)),
    })
    for j, h in enumerate(HORIZONS_DAYS):
        df[f"p{h}_true"] = p[j].T.reshape(-1)  # machine-major, matching the rows above
    return df.loc[:, list(RISK_COLUMNS)]


def realised_outcomes(history: TrueHistory, horizon: int) -> np.ndarray:
    """(T, n) bool: at least one TRUE breakdown in days t .. t+h-1 (tail included)."""
    cal = history.calendar
    c = np.vstack([np.zeros((1, history.fleet.n), dtype=int), np.cumsum(history.failed_day, axis=0)])
    t = np.arange(cal.emitted_start_idx, cal.emitted_end_idx + 1)
    return (c[t + horizon] - c[t]) > 0


def calibration_check(history: TrueHistory, risk: pd.DataFrame, *, n_bins: int = 10,
                      max_z: float = 4.0) -> pd.DataFrame:
    """Monte Carlo check that p_h_true is calibrated against the realised true breakdowns.

    Machine-days are binned by quantiles of p_h. Windows of one machine overlap, so a
    bin's effective sample size is taken as n / h. A row passes when
    |realised - mean p| <= max_z standard errors. One "all" row per horizon is added.
    """
    rows = []
    n_t = history.calendar.emitted_end_idx - history.calendar.emitted_start_idx + 1
    for h in HORIZONS_DAYS:
        p = risk[f"p{h}_true"].to_numpy()
        y = realised_outcomes(history, h).T.reshape(-1)  # machine-major, like `risk`
        assert len(y) == len(p) == history.fleet.n * n_t
        bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
        groups = [(str(b), bins == b) for b in np.unique(bins)] + [("all", np.ones(len(p), bool))]
        for label, mask in groups:
            n = int(mask.sum())
            mean_p, freq = float(p[mask].mean()), float(y[mask].mean())
            se = float(np.sqrt(max(mean_p * (1 - mean_p), 1e-12) / max(n / h, 1.0)))
            z = (freq - mean_p) / se
            rows.append({"horizon_days": h, "bin": label, "n": n, "mean_p_true": mean_p, "realised": freq,
                         "se_effective": se, "z": z, "ok": abs(z) <= max_z})
    return pd.DataFrame(rows)
