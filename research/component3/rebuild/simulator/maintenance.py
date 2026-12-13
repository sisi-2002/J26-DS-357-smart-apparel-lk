"""Preventive maintenance schedule and repair/PM durations (SIMULATOR_SPEC §3.4, §5, §12)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DurationParams, PMParams
from .sim_calendar import SimCalendar


@dataclass(frozen=True)
class PMSchedule:
    done: np.ndarray  # (n, D) bool: PM performed on that day
    offset: np.ndarray  # (n,) staggered first slot, in working days
    n_planned: int
    n_on_time: int
    n_delayed: int
    n_skipped: int


def build_pm_schedule(calendar: SimCalendar, n: int, params: PMParams, rng: np.random.Generator) -> PMSchedule:
    """Fixed in advance and independent of breakdowns.

    Slots are every ``interval`` working days from a staggered offset, counted from the
    planned slot (a delay never shifts later slots). Each slot is on time, delayed by
    U{delay_min..delay_max} working days, or skipped.
    """
    working = calendar.working_idx
    n_work = len(working)
    k = params.interval_working_days
    slots = n_work // k + 2
    offset = rng.integers(0, k, size=n)
    u = rng.random((n, slots))
    delay = rng.integers(params.delay_min, params.delay_max + 1, size=(n, slots))

    planned = offset[:, None] + k * np.arange(slots)[None, :]
    on_time = u < params.p_on_time
    delayed = ~on_time & (u < params.p_on_time + params.p_delayed)
    actual = np.where(delayed, planned + delay, planned)
    keep = (on_time | delayed) & (actual < n_work)
    in_range = planned < n_work

    done = np.zeros((n, calendar.n_days), dtype=bool)
    rows, cols = np.nonzero(keep)
    done[rows, working[actual[rows, cols]]] = True
    return PMSchedule(
        done=done,
        offset=offset,
        n_planned=int(in_range.sum()),
        n_on_time=int((on_time & in_range).sum()),
        n_delayed=int((delayed & in_range).sum()),
        n_skipped=int((~on_time & ~delayed & in_range).sum()),
    )


def lognormal(median: float, sigma: float, z: np.ndarray) -> np.ndarray:
    return median * np.exp(sigma * z)


def breakdown_durations(params: DurationParams, part: np.ndarray, mode_keys: np.ndarray, z_wait: np.ndarray,
                        z_repair: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (waiting_min, repair_min) per breakdown. Mode multipliers apply to repair only."""
    waiting = lognormal(params.waiting_median_min, params.waiting_sigma, z_wait)
    median = np.where(part, params.repair_part_median_min, params.repair_adjust_median_min)
    sigma = np.where(part, params.repair_part_sigma, params.repair_adjust_sigma)
    mult = np.array([params.repair_mode_multiplier.get(k, 1.0) for k in mode_keys], dtype=float)
    repair = median * np.exp(sigma * z_repair) * mult
    return waiting, repair
