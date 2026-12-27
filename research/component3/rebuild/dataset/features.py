"""Features and evidence variables at weekly landmarks.

Pure functions on tables: this module opens no files. For a landmark t (00:00) it uses only
recorded events with timestamp < t. Details of an event (fault, component, downtime, wait,
repair) are used only once the event has finished by t, because a breakdown still open at t
has a duration nobody knows yet.

Missing versus zero:
* event type not recorded by the source, or no observed day in the window -> missing;
* recorded type, observed days, no events -> 0.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .calendars import CALENDAR_COLUMNS, FactoryCalendar
from .protocol import HORIZONS

WINDOWS = (30, 90, 180)
MINOR_WINDOWS = (7, 30, 90)
DETAIL_WINDOW = 180
KEYS = ("machine_id", "landmark")
CATEGORICAL = ("machine_type",)
EVIDENCE_FIELDS = ("fault_code", "component", "downtime_min", "wait_min")

BREAKDOWN_NOCAL = (
    "machine_type", "days_observed", *(f"days_observed_{w}" for w in WINDOWS),
    *(f"bd_count_{w}" for w in (*WINDOWS, "all")), *(f"bd_rate_{w}" for w in (*WINDOWS, "all")),
    "days_since_last_bd", "breakdown_free_days", "bd_mean_gap_days",
    "downtime_mean_180", "downtime_mean_all", "downtime_last",
    "wait_mean_180", "wait_mean_all", "wait_last",
)
FULL_EXTRA = (
    *(f"pm_count_{w}" for w in (*WINDOWS, "all")), *(f"pm_rate_{w}" for w in (*WINDOWS, "all")),
    "days_since_last_pm", "bd_since_last_pm",
    *(f"ms_count_{w}" for w in MINOR_WINDOWS), *(f"ms_rate_{w}" for w in MINOR_WINDOWS),
    "fault_distinct_180", "fault_max_repeat_180", "fault_same_as_previous",
    "repair_mean_180", "repair_mean_all", "machine_age_years",
)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "breakdown_only": BREAKDOWN_NOCAL + CALENDAR_COLUMNS,
    "breakdown_only_nocal": BREAKDOWN_NOCAL,
    "full": BREAKDOWN_NOCAL + CALENDAR_COLUMNS + FULL_EXTRA,
}
FEATURE_COLUMNS = FEATURE_SETS["full"]
EVIDENCE_COLUMNS = (
    "ev_days_observed", "ev_breakdowns_recorded", "ev_days_since_last_bd",
    "ev_share_fault_code", "ev_share_component", "ev_share_downtime", "ev_share_wait", "ev_completeness",
)
_DAY = np.timedelta64(1, "D")


class FeatureSetError(ValueError):
    pass


def usable_feature_sets(has_calendar: bool) -> tuple[str, ...]:
    return tuple(n for n, cols in FEATURE_SETS.items() if has_calendar or not set(cols) & set(CALENDAR_COLUMNS))


def select_features(features: pd.DataFrame, feature_set: str, *, has_calendar: bool) -> pd.DataFrame:
    """Model inputs of one feature set. Refuses a calendar set for a source without a calendar."""
    if feature_set not in FEATURE_SETS:
        raise FeatureSetError(f"unknown feature set {feature_set!r}; use one of {list(FEATURE_SETS)}")
    if feature_set not in usable_feature_sets(has_calendar):
        raise FeatureSetError(f"{feature_set!r} needs planned working days, but this data has no calendar. Use the model "
                              "trained on 'breakdown_only_nocal', never the calendar model with blanks.")
    return features[list(FEATURE_SETS[feature_set])]


# --------------------------------------------------------------------------- per-machine parts


def _days(delta: np.ndarray) -> np.ndarray:
    return delta / _DAY


def _counts(ts: np.ndarray, t: np.ndarray, window: Optional[int]) -> np.ndarray:
    """Events with t-window <= timestamp < t (all earlier events when window is None)."""
    before = np.searchsorted(ts, t, side="left")
    return before if window is None else before - np.searchsorted(ts, t - window * _DAY, side="left")


def _count_and_rate(out: dict, prefix: str, ts: np.ndarray, t: np.ndarray, observed: np.ndarray,
                    windows: Iterable[int], with_all: bool) -> None:
    for w in [*windows, *([None] if with_all else [])]:
        days = observed if w is None else np.minimum(observed, w)
        count = np.where(days > 0, _counts(ts, t, w), np.nan)
        name = "all" if w is None else w
        out[f"{prefix}_count_{name}"] = count
        out[f"{prefix}_rate_{name}"] = np.divide(count, days, out=np.full(len(t), np.nan), where=days > 0)


def _last_time(ts: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Days since the latest event before t; missing when there is none."""
    i = np.searchsorted(ts, t, side="left")
    out = np.full(len(t), np.nan)
    has = i > 0
    out[has] = _days(t[has] - ts[i[has] - 1])
    return out


def _finish(ev: pd.DataFrame) -> np.ndarray:
    """When an event was over: end_time, else start + downtime, else start + what is known of it."""
    minutes = ev["downtime_min"].fillna(ev["wait_min"].fillna(0) + ev["repair_min"].fillna(0))
    return ev["end_time"].fillna(ev["timestamp"] + pd.to_timedelta((minutes * 60).round(), unit="s")).to_numpy()


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row means of ``values`` over ``mask`` (L x E), missing where a row selects nothing."""
    n = mask.sum(axis=1)
    total = mask @ np.nan_to_num(values)
    return np.divide(total, n, out=np.full(len(n), np.nan), where=n > 0)


def _breakdown_details(out: dict, bd: pd.DataFrame, t: np.ndarray, observed: np.ndarray) -> None:
    ts = bd["timestamp"].to_numpy()
    before = ts[None, :] < t[:, None]  # (L, E)
    over = before & (_finish(bd)[None, :] <= t[:, None])
    recent = before & (ts[None, :] >= t[:, None] - DETAIL_WINDOW * _DAY)
    n_before = before.sum(axis=1)

    for field, name in (("downtime_min", "downtime"), ("wait_min", "wait"), ("repair_min", "repair")):
        values = bd[field].to_numpy(dtype=float)
        known = over & ~np.isnan(values)[None, :]
        out[f"{name}_mean_180"] = _masked_mean(values, known & recent)
        out[f"{name}_mean_all"] = _masked_mean(values, known)
        if name != "repair":
            last = np.full(len(t), np.nan)
            has = known.any(axis=1)
            if has.any():
                last[has] = values[known.shape[1] - 1 - np.argmax(known[has][:, ::-1], axis=1)]
            out[f"{name}_last"] = last

    gap = np.full(len(t), np.nan)
    two = n_before >= 2
    if two.any():
        gap[two] = _days(ts[n_before[two] - 1] - ts[0]) / (n_before[two] - 1)
    out["bd_mean_gap_days"] = gap

    # Faults compare codes only with each other, so free-text factory problems work too.
    codes, _ = pd.factorize(bd["fault_code"])  # -1 = blank
    coded = over & (codes >= 0)[None, :]
    n_recent = recent.sum(axis=1)
    distinct, repeat, same = (np.full(len(t), np.nan) for _ in range(3))
    for i in range(len(t)):
        seen = codes[coded[i] & recent[i]]
        if len(seen):
            tally = np.bincount(seen)
            distinct[i], repeat[i] = np.count_nonzero(tally), tally.max()
        elif n_recent[i] == 0 and observed[i] > 0:
            distinct[i] = repeat[i] = 0
        both = codes[coded[i]][-2:]
        if len(both) == 2:
            same[i] = float(both[0] == both[1])
    out["fault_distinct_180"], out["fault_max_repeat_180"], out["fault_same_as_previous"] = distinct, repeat, same

    shares = []
    for field, name in zip(EVIDENCE_FIELDS, ("fault_code", "component", "downtime", "wait")):
        filled = (over & bd[field].notna().to_numpy()[None, :]).sum(axis=1)
        share = np.divide(filled, n_before, out=np.full(len(t), np.nan), where=n_before > 0)
        out[f"ev_share_{name}"] = share
        shares.append(share)
    out["ev_completeness"] = np.mean(shares, axis=0)


def _machine_features(events: dict[str, pd.DataFrame], recorded: set[str], t: np.ndarray,
                      start: np.datetime64) -> dict[str, np.ndarray]:
    observed = _days(t - start)
    out: dict[str, np.ndarray] = {"days_observed": observed, "ev_days_observed": observed}
    for w in WINDOWS:
        out[f"days_observed_{w}"] = np.minimum(observed, w)
    if "breakdown" in recorded:
        bd = events["breakdown"]
        ts = bd["timestamp"].to_numpy()
        _count_and_rate(out, "bd", ts, t, observed, WINDOWS, True)
        since = _last_time(ts, t)
        out["days_since_last_bd"] = out["ev_days_since_last_bd"] = since
        out["breakdown_free_days"] = np.where(np.isnan(since), observed, since)
        out["ev_breakdowns_recorded"] = _counts(ts, t, None).astype(float)
        _breakdown_details(out, bd, t, observed)
    if "pm" in recorded:
        ts = events["pm"]["timestamp"].to_numpy()
        _count_and_rate(out, "pm", ts, t, observed, WINDOWS, True)
        out["days_since_last_pm"] = _last_time(ts, t)
        if "breakdown" in recorded:
            i = np.searchsorted(ts, t, side="left")
            has = i > 0
            since_pm = np.full(len(t), np.nan)
            b = events["breakdown"]["timestamp"].to_numpy()
            since_pm[has] = np.searchsorted(b, t[has], side="left") - np.searchsorted(b, ts[i[has] - 1], side="left")
            out["bd_since_last_pm"] = since_pm
    if "minor_stop" in recorded:
        _count_and_rate(out, "ms", events["minor_stop"]["timestamp"].to_numpy(), t, observed, MINOR_WINDOWS, False)
    return out


# --------------------------------------------------------------------------- public


def compute_features(machines: pd.DataFrame, events: pd.DataFrame, recorded_types: Iterable[str], rows: pd.DataFrame,
                     calendar: Optional[FactoryCalendar] = None) -> pd.DataFrame:
    """One output row per input row (machine_id, landmark), in the same order.

    Columns: the keys, FEATURE_COLUMNS and EVIDENCE_COLUMNS. ``recorded_types`` comes from the
    source's metadata; a type not listed gives missing values, never zeros.
    """
    recorded = set(recorded_types)
    rows = rows[list(KEYS)].reset_index(drop=True)
    info = machines.set_index("machine_id")
    empty = events.iloc[:0]
    ordered = events.sort_values(["machine_id", "timestamp"], kind="stable")
    by_key = {k: g for k, g in ordered.groupby(["machine_id", "event_type"], sort=False)}

    columns = [c for c in (*FEATURE_COLUMNS, *EVIDENCE_COLUMNS) if c not in CATEGORICAL]
    values = {c: np.full(len(rows), np.nan) for c in columns}
    for machine, index in rows.groupby("machine_id", sort=False).indices.items():
        t = rows["landmark"].to_numpy()[index]
        mine = {k: by_key.get((machine, k), empty) for k in ("breakdown", "pm", "minor_stop")}
        start = info.at[machine, "records_start"].to_datetime64()
        for name, column in _machine_features(mine, recorded, t, start).items():
            values[name][index] = column

    install = rows["machine_id"].map(info["install_date"])
    values["machine_age_years"] = ((rows["landmark"] - install) / pd.Timedelta(days=365.25)).to_numpy(dtype=float)
    if calendar is not None:
        for h in HORIZONS:
            values[f"working_days_next_{h}"] = calendar.working_days_next(rows["landmark"], h).astype(float)
    out = pd.concat([rows, pd.DataFrame(values)], axis=1)
    out["machine_type"] = rows["machine_id"].map(info["machine_type"])
    return out[[*KEYS, *FEATURE_COLUMNS, *EVIDENCE_COLUMNS]]
