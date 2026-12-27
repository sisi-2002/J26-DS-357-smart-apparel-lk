"""Planned factory calendars: working days and closures known in advance."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .protocol import HORIZONS


class CalendarError(ValueError):
    pass


@dataclass(frozen=True)
class FactoryCalendar:
    name: str
    sha256: str
    first: pd.Timestamp
    working: np.ndarray  # bool per day from ``first``
    closure: np.ndarray  # bool per day; weekly days off are not closures

    def _count(self, days: np.ndarray, landmarks: pd.Series, horizon: int) -> np.ndarray:
        start = (landmarks - self.first).dt.days.to_numpy()
        if len(start) and (start.min() < 0 or start.max() + horizon > len(days)):
            raise CalendarError(f"calendar {self.name!r} does not cover every {horizon}-day window; "
                                "extend it, or build without a calendar")
        total = np.concatenate([[0], np.cumsum(days)])
        return total[start + horizon] - total[start]

    def working_days_next(self, landmarks: pd.Series, horizon: int) -> np.ndarray:
        """Planned working days among days t .. t+h-1."""
        return self._count(self.working, landmarks, horizon)

    def has_closure(self, landmarks: pd.Series, horizon: int) -> np.ndarray:
        return self._count(self.closure, landmarks, horizon) > 0


def load_calendar(path: Path) -> FactoryCalendar:
    path = Path(path)
    data = path.read_bytes().replace(b"\r\n", b"\n")
    raw = yaml.safe_load(data)
    try:
        first, last = pd.Timestamp(raw["valid_from"]), pd.Timestamp(raw["valid_to"])
        days = pd.date_range(first, last, freq="D")
        weekdays = set(raw["working_weekdays"])
        if not weekdays or not weekdays <= set(range(7)):
            raise CalendarError("working_weekdays must be numbers 0 (Mon) to 6 (Sun)")
        closure = np.zeros(len(days), dtype=bool)
        monthday = np.array([f"{d:%m-%d}" for d in days])
        for start, end in raw.get("yearly_closures") or []:
            for text in (start, end):
                date.fromisoformat(f"2024-{text}")
            if end < start:
                raise CalendarError(f"yearly closure {start} to {end}: split it at the end of the year")
            closure |= (monthday >= start) & (monthday <= end)
        for start, end in raw.get("closures") or []:
            start, end = pd.Timestamp(start), pd.Timestamp(end)
            if end < start or start < first or end > last:
                raise CalendarError(f"closure {start.date()} to {end.date()} is reversed or outside the calendar")
            closure |= (days >= start) & (days <= end)
    except (KeyError, TypeError, ValueError) as exc:
        raise exc if isinstance(exc, CalendarError) else CalendarError(f"{path.name}: {exc!r}") from exc
    working = np.isin(days.dayofweek, list(weekdays)) & ~closure
    return FactoryCalendar(raw["name"], hashlib.sha256(data).hexdigest(), first, working, closure)


CALENDAR_COLUMNS = tuple(f"working_days_next_{h}" for h in HORIZONS)
