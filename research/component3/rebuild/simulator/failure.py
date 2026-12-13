"""Breakdown process: competing Weibull modes on virtual age (SIMULATOR_SPEC §3, §12).

Shapes: n machines, M modes. ``v`` is the (n, M) virtual age in operating hours.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import FailureParams, RepairParams
from .fleet import Fleet


@dataclass(frozen=True)
class ModeTable:
    keys: tuple[str, ...]  # (M,)
    shape: np.ndarray  # (M,)
    eta: np.ndarray  # (n, M) scale in operating hours, nan where the mode does not exist
    available: np.ndarray  # (n, M) bool
    fault_code: np.ndarray  # (n, M) object, None where unavailable
    component: tuple[str, ...]  # (M,)

    def index(self, key: str) -> int:
        return self.keys.index(key)


def build_mode_table(params: FailureParams, fleet: Fleet) -> ModeTable:
    keys = params.mode_keys
    n, m = fleet.n, len(keys)
    eta = np.full((n, m), np.nan)
    codes = np.full((n, m), None, dtype=object)
    for j, key in enumerate(keys):
        mode = params.modes[key]
        for t, modes_of_type in params.type_modes.items():
            if key in modes_of_type:
                rows = fleet.machine_type == t
                eta[rows, j] = mode.eta_hours * params.type_eta_multiplier[t]
                codes[rows, j] = mode.fault_code_by_type[t]
    return ModeTable(
        keys=keys,
        shape=np.array([params.modes[k].shape for k in keys]),
        eta=eta,
        available=~np.isnan(eta),
        fault_code=codes,
        component=tuple(params.modes[k].component for k in keys),
    )


def hazard_scale(fleet: Fleet, age_years: np.ndarray, hazard_ratio_per_year: float) -> np.ndarray:
    """frailty_i * exp(beta_age * age): the covariate multiplier on every mode's hazard."""
    return fleet.frailty * np.power(hazard_ratio_per_year, age_years)


def hazard_increment(v: np.ndarray, hours: np.ndarray, modes: ModeTable, scale: np.ndarray) -> np.ndarray:
    """Exact cumulative hazard accrued today per mode: scale * [((v+h)/eta)^k - (v/eta)^k].

    Zero for unavailable modes and for machines with no operating hours today.
    """
    with np.errstate(invalid="ignore"):
        eta = np.where(modes.available, modes.eta, 1.0)
        after = np.power((v + hours[..., None]) / eta, modes.shape)
        before = np.power(v / eta, modes.shape)
    dh = scale[..., None] * (after - before)
    return np.where(modes.available & (hours[..., None] > 0), dh, 0.0)


def draw_breakdowns(dh: np.ndarray, u_fail: np.ndarray, u_mode: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """At most one breakdown per machine per day.

    P(breakdown) = 1 - exp(-sum_m dH_m); the failing mode is chosen with probability
    dH_m / sum_m dH_m. Returns (failed bool (n,), mode index (n,), -1 where none).
    """
    total = dh.sum(axis=1)
    failed = u_fail < -np.expm1(-total)
    cum = np.cumsum(dh, axis=1)
    mode = (cum < (u_mode * total)[:, None]).sum(axis=1)
    mode = np.minimum(mode, dh.shape[1] - 1)
    # guard against picking a zero-hazard mode at a floating-point boundary
    bad = failed & (dh[np.arange(len(mode)), mode] <= 0)
    if bad.any():
        mode[bad] = np.argmax(dh[bad], axis=1)
    return failed, np.where(failed, mode, -1)


def apply_repairs(v: np.ndarray, failed: np.ndarray, mode: np.ndarray, u_part: np.ndarray, u_poor: np.ndarray,
                  params: RepairParams) -> tuple[np.ndarray, np.ndarray]:
    """Kijima type II repair of the failed mode only (in place).

    Part replaced (prob p_part_replaced): v_m <- 0. Otherwise an adjustment:
    v_m <- (1 - rho) v_m, with rho = rho_poor for a poor repair (prob p_poor_repair),
    else rho_adjust. Returns (part_replaced, poor_repair) flags per machine.
    """
    part = failed & (u_part < params.p_part_replaced)
    poor = failed & ~part & (u_poor < params.p_poor_repair)
    rows = np.flatnonzero(failed)
    cols = mode[rows]
    rho = np.where(poor[rows], params.rho_poor, params.rho_adjust)
    v[rows, cols] = np.where(part[rows], 0.0, (1.0 - rho) * v[rows, cols])
    return part, poor
