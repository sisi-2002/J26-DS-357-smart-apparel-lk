"""Factory calendar: simulated days, working days, shutdowns, shift windows.

(Named ``sim_calendar`` so it does not shadow the standard-library ``calendar``.)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .config import CalendarParams


def _add_years(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 Feb in a non-leap year
        return d.replace(year=d.year + years, day=28)


def _add_months(d: date, months: int) -> date:
    m = d.month - 1 + months
    y, m = d.year + m // 12, m % 12 + 1
    for day in (d.day, 30, 29, 28):
        try:
            return date(y, m, day)
        except ValueError:
            continue
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class SimCalendar:
    dates: np.ndarray  # datetime64[D], every simulated day (burn-in + emitted + tail)
    is_working: np.ndarray  # bool per day
    burn_in_start: date
    emitted_start: date
    emitted_end: date  # inclusive
    sim_end: date  # inclusive, includes the tail
    emitted_start_idx: int
    emitted_end_idx: int  # inclusive
    quarter_end_idx: int  # index of the first day after the first emitted quarter
    shift_start_hours: float  # e.g. 7.5
    base_shift_hours: float
    max_shift_end_hours: float

    @property
    def n_days(self) -> int:
        return len(self.dates)

    @property
    def working_idx(self) -> np.ndarray:
        return np.flatnonzero(self.is_working)

    def index_of(self, d: date) -> int:
        return (d - self.burn_in_start).days

    def emitted_mask(self) -> np.ndarray:
        idx = np.arange(self.n_days)
        return (idx >= self.emitted_start_idx) & (idx <= self.emitted_end_idx)

    def window_hours(self, hours_per_day: np.ndarray) -> np.ndarray:
        """Length of the shift window in which events can occur, per machine."""
        return np.minimum(np.maximum(self.base_shift_hours, hours_per_day),
                          self.max_shift_end_hours - self.shift_start_hours)


def is_shutdown(d: date, shutdowns) -> bool:
    md = (d.month, d.day)
    return any(start <= md <= end for start, end in shutdowns)


def build_calendar(params: CalendarParams) -> SimCalendar:
    emitted_start = params.emitted_start
    emitted_end = _add_years(emitted_start, params.emitted_years) - timedelta(days=1)
    burn_in_start = _add_years(emitted_start, -params.burn_in_years)
    sim_end = emitted_end + timedelta(days=params.tail_days)
    n = (sim_end - burn_in_start).days + 1
    days = [burn_in_start + timedelta(days=i) for i in range(n)]
    weekdays = set(params.working_weekdays)
    working = np.array([d.weekday() in weekdays and not is_shutdown(d, params.shutdowns) for d in days])
    hours = lambda t: t.hour + t.minute / 60 + t.second / 3600  # noqa: E731
    return SimCalendar(
        dates=np.array(days, dtype="datetime64[D]"),
        is_working=working,
        burn_in_start=burn_in_start,
        emitted_start=emitted_start,
        emitted_end=emitted_end,
        sim_end=sim_end,
        emitted_start_idx=(emitted_start - burn_in_start).days,
        emitted_end_idx=(emitted_end - burn_in_start).days,
        quarter_end_idx=(_add_months(emitted_start, 3) - burn_in_start).days,
        shift_start_hours=hours(params.shift_start),
        base_shift_hours=params.base_shift_hours,
        max_shift_end_hours=hours(params.max_shift_end),
    )
