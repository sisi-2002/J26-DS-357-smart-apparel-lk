"""Prediction times and eligibility. The outcome is never consulted."""
from __future__ import annotations

import math
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from .protocol import HORIZONS


def grid(first: pd.Timestamp, last: pd.Timestamp, anchor: date, step_days: int) -> pd.DatetimeIndex:
    """All landmarks (00:00) in [first, last] on the grid that passes through ``anchor``."""
    anchor = pd.Timestamp(anchor)
    k = math.ceil((first - anchor).days / step_days)
    return pd.date_range(anchor + pd.Timedelta(days=k * step_days), last, freq=f"{step_days}D")


def eligible_landmarks(machines: pd.DataFrame, *, anchor: date, step_days: int, mode: str,
                       last_label_day: Optional[date] = None) -> pd.DataFrame:
    """One row per machine and landmark that is eligible for at least one horizon.

    Horizon h is eligible when days t .. t+h-1 are inside the machine's record window.
    ``shared`` asks for the longest horizon before any row is kept, so all horizons use one cohort;
    ``per_horizon`` (factory data only) decides separately for each h.
    ``last_label_day`` additionally cuts every label window at that day.
    """
    if mode not in ("shared", "per_horizon"):
        raise ValueError(f"unknown eligibility mode {mode!r}")
    ends = machines["records_end"]
    if last_label_day is not None:
        ends = ends.clip(upper=pd.Timestamp(last_label_day))
    frames = []
    for machine, start, end in zip(machines["machine_id"], machines["records_start"], ends):
        t = grid(start, end, anchor, step_days) if start <= end else pd.DatetimeIndex([])
        frames.append(pd.DataFrame({"machine_id": machine, "landmark": t, "_days": (end - t).days + 1}))
    rows = pd.concat(frames, ignore_index=True)
    for h in HORIZONS:
        need = max(HORIZONS) if mode == "shared" else h
        rows[f"eligible_{h}"] = rows["_days"] >= need
    keep = rows[[f"eligible_{h}" for h in HORIZONS]].any(axis=1)
    rows = rows[keep].drop(columns="_days").sort_values(["machine_id", "landmark"], ignore_index=True)
    rows["landmark"] = rows["landmark"].astype("datetime64[ns]")
    return rows


def dropped_by_early_record_end(machines: pd.DataFrame, rows: pd.DataFrame, *, anchor: date, step_days: int,
                                last_label_day: date) -> int:
    """Landmarks inside a window that ends early and lost to the eligibility rule because of it."""
    cut = pd.Timestamp(last_label_day)
    early = machines[machines["records_end"] < cut]
    full = early.assign(records_end=cut)
    would = eligible_landmarks(full, anchor=anchor, step_days=step_days, mode="shared") if len(early) else rows[:0]
    end = would["machine_id"].map(early.set_index("machine_id")["records_end"])
    present = would[would["landmark"] <= end]
    return len(present) - int(np.isin(rows["machine_id"], early["machine_id"]).sum())
