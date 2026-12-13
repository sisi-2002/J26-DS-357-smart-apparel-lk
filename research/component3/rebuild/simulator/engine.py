"""Daily simulation of the TRUE history (no recording effects).

Order within a day (SIMULATOR_SPEC §12):
  1. PM, if scheduled and the machine is installed: all v_m <- (1 - rho_pm) v_m
  2. hazard increment and minor-stop rate from the state after PM
  3. the day's wear: v += operating hours
  4. at most one breakdown, then repair of the failed mode

Only burn-in is simulated before the emitted period, and a tail after it; neither is
emitted. Every stream draw has a fixed size per day, so changing a rate parameter
changes outcomes but never misaligns another stream.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .config import SimConfig
from .failure import ModeTable, apply_repairs, build_mode_table, draw_breakdowns, hazard_increment, hazard_scale
from .fleet import Fleet, build_fleet
from .maintenance import PMSchedule, breakdown_durations, build_pm_schedule, lognormal
from .minor_stops import minor_stop_rate
from .rng import make_streams
from .sim_calendar import SimCalendar, build_calendar

TRUE_EVENT_COLUMNS = (
    "event_id", "machine_id", "timestamp", "end_time", "event_type", "fault_code", "component",
    "downtime_min", "repair_min", "waiting_min", "mode", "part_replaced", "poor_repair", "data_source",
)
_TYPE_ORDER = {"pm": 0, "breakdown": 1, "minor_stop": 2}


@dataclass(frozen=True)
class TrueHistory:
    config: SimConfig
    seed: int
    calendar: SimCalendar
    fleet: Fleet
    modes: ModeTable
    pm: PMSchedule
    events: pd.DataFrame  # true events in the emitted period, TRUE_EVENT_COLUMNS
    burnin_check: pd.DataFrame
    v_start: Optional[np.ndarray]  # (D, n, M) float64 state at the start of each day, before PM (if kept)
    hazard_total: np.ndarray  # (D, n) realised total cumulative hazard accrued each day
    failed_day: np.ndarray  # (D, n) bool: true breakdown that day (burn-in and tail included)
    # Emitted-period diagnostics used by calibration and the report:
    expected_breakdowns: np.ndarray  # (n, M) sum of daily P(breakdown) split by mode
    expected_minor_stops: np.ndarray  # (n,) sum of daily expected minor-stop counts
    operating_hours: np.ndarray  # (n,) scheduled operating hours

    @property
    def machine_months(self) -> float:
        cal = self.calendar
        return self.fleet.n * ((cal.emitted_end - cal.emitted_start).days + 1) / 30.4375


def _snapshot(v: np.ndarray, modes: ModeTable, installed: np.ndarray) -> dict[str, float]:
    out = {}
    for j, key in enumerate(modes.keys):
        rows = modes.available[:, j] & installed
        out[key] = float(np.mean(v[rows, j] / modes.eta[rows, j])) if rows.any() else float("nan")
    return out


def _timestamps(dates: np.ndarray, start_hours: float, offset_hours: np.ndarray) -> np.ndarray:
    secs = np.floor((start_hours + offset_hours) * 3600).astype("int64")
    return dates.astype("datetime64[s]") + secs.astype("timedelta64[s]")


def _end_times(ts: np.ndarray, downtime_min: np.ndarray) -> np.ndarray:
    return ts + np.round(downtime_min * 60).astype("int64").astype("timedelta64[s]")


def simulate_truth(config: SimConfig, seed: int, *, keep_state: bool = False) -> TrueHistory:
    streams = make_streams(seed)
    cal = build_calendar(config.calendar)
    fleet = build_fleet(config.fleet, cal, streams["fleet"])
    modes = build_mode_table(config.failure, fleet)
    pm = build_pm_schedule(cal, fleet.n, config.pm, streams["pm_schedule"])

    n, m, n_days = fleet.n, len(modes.keys), cal.n_days
    install_idx = (fleet.install_date - np.datetime64(cal.burn_in_start, "D")).astype(int)
    v = np.zeros((n, m))
    v_start = np.empty((n_days, n, m)) if keep_state else None
    hazard_total = np.zeros((n_days, n))
    failed_day = np.zeros((n_days, n), dtype=bool)
    exp_bd = np.zeros((n, m))
    exp_minor = np.zeros(n)
    op_hours = np.zeros(n)
    repair, minor = config.repair, config.minor_stops

    bd_rows, bd_days, bd_modes, bd_part, bd_poor = [], [], [], [], []
    pm_rows, pm_days = [], []
    ms_rows, ms_days, ms_counts = [], [], []
    checkpoints = {0: "burn_in_start", cal.emitted_start_idx: "burn_in_end", cal.quarter_end_idx: "first_quarter_end"}
    snapshots = []

    for d in range(n_days):
        installed = install_idx <= d
        hours = np.where(installed & cal.is_working[d], fleet.hours_per_day, 0.0)
        # Fixed-size draws every day, used or not.
        u_fail = streams["failure_draw"].random(n)
        u_mode = streams["failure_mode"].random(n)
        u_rep = streams["repair_effect"].random((n, 2))

        if d in checkpoints:
            snapshots.append((checkpoints[d], str(cal.dates[d]), _snapshot(v, modes, installed)))
        if keep_state:
            v_start[d] = v

        pm_today = pm.done[:, d] & installed
        if pm_today.any():
            v[pm_today] *= 1.0 - repair.rho_pm
            rows = np.flatnonzero(pm_today)
            pm_rows.append(rows)
            pm_days.append(np.full(len(rows), d))

        age = fleet.age_years + (d - cal.emitted_start_idx) / 365.25
        dh = hazard_increment(v, hours, modes, hazard_scale(fleet, age, config.failure.hazard_ratio_per_year))
        rate = minor_stop_rate(v, hours, modes, minor)
        counts = streams["minor_count"].poisson(rate)

        total = dh.sum(axis=1)
        hazard_total[d] = total
        if cal.emitted_start_idx <= d <= cal.emitted_end_idx:
            p_day = -np.expm1(-total)
            with np.errstate(invalid="ignore", divide="ignore"):
                share = np.where(total[:, None] > 0, dh / total[:, None], 0.0)
            exp_bd += p_day[:, None] * share
            exp_minor += rate
            op_hours += hours

        v += hours[:, None] * modes.available
        failed, mode = draw_breakdowns(dh, u_fail, u_mode)
        failed_day[d] = failed
        part, poor = apply_repairs(v, failed, mode, u_rep[:, 0], u_rep[:, 1], repair)

        if failed.any():
            rows = np.flatnonzero(failed)
            bd_rows.append(rows)
            bd_days.append(np.full(len(rows), d))
            bd_modes.append(mode[rows])
            bd_part.append(part[rows])
            bd_poor.append(poor[rows])
        if counts.any():
            rows = np.flatnonzero(counts)
            ms_rows.append(rows)
            ms_days.append(np.full(len(rows), d))
            ms_counts.append(counts[rows])

    cat = lambda parts, dtype=int: np.concatenate(parts) if parts else np.array([], dtype=dtype)  # noqa: E731
    events = _build_events(
        config, cal, fleet, modes, streams,
        breakdowns=(cat(bd_rows), cat(bd_days), cat(bd_modes), cat(bd_part, bool), cat(bd_poor, bool)),
        pms=(cat(pm_rows), cat(pm_days)),
        minors=(cat(ms_rows), cat(ms_days), cat(ms_counts)),
    )
    burnin = pd.DataFrame(
        [{"checkpoint": name, "date": day, "mode": key, "mean_v_over_eta": val}
         for name, day, snap in snapshots for key, val in snap.items()]
    )
    return TrueHistory(config, seed, cal, fleet, modes, pm, events, burnin, v_start,
                       hazard_total, failed_day, exp_bd, exp_minor, op_hours)


def _emitted(cal: SimCalendar, days: np.ndarray) -> np.ndarray:
    return (days >= cal.emitted_start_idx) & (days <= cal.emitted_end_idx)


def _build_events(config, cal, fleet, modes, streams, *, breakdowns, pms, minors) -> pd.DataFrame:
    frames = []
    window = cal.window_hours(fleet.hours_per_day)

    # Breakdowns
    rows, days, mode, part, poor = breakdowns
    keep = _emitted(cal, days)
    rows, days, mode, part, poor = rows[keep], days[keep], mode[keep], part[keep], poor[keep]
    rng = streams["breakdown_detail"]
    u_ts, z_wait, z_rep = rng.random(len(rows)), rng.standard_normal(len(rows)), rng.standard_normal(len(rows))
    mode_keys = np.array(modes.keys, dtype=object)[mode] if len(rows) else np.array([], dtype=object)
    waiting, rep = breakdown_durations(config.durations, part, mode_keys, z_wait, z_rep)
    waiting, rep = np.round(waiting, 2), np.round(rep, 2)
    downtime = np.round(waiting + rep, 2)
    ts = _timestamps(cal.dates[days], cal.shift_start_hours, u_ts * window[rows])
    frames.append(pd.DataFrame({
        "machine_idx": rows, "timestamp": ts, "end_time": _end_times(ts, downtime), "event_type": "breakdown",
        "fault_code": modes.fault_code[rows, mode] if len(rows) else np.array([], dtype=object),
        "component": np.array(modes.component, dtype=object)[mode] if len(rows) else np.array([], dtype=object),
        "downtime_min": downtime, "repair_min": rep, "waiting_min": waiting,
        "mode": mode_keys, "part_replaced": part, "poor_repair": poor,
    }))

    # Preventive maintenance: timestamp within the first shift hour
    rows, days = pms
    keep = _emitted(cal, days)
    rows, days = rows[keep], days[keep]
    rng = streams["pm_detail"]
    u_ts, z_dur = rng.random(len(rows)), rng.standard_normal(len(rows))
    dur = np.round(lognormal(config.pm.duration_median_min, config.pm.duration_sigma, z_dur), 2)
    ts = _timestamps(cal.dates[days], cal.shift_start_hours, u_ts * 1.0)
    frames.append(pd.DataFrame({
        "machine_idx": rows, "timestamp": ts, "end_time": _end_times(ts, dur), "event_type": "pm",
        "fault_code": None, "component": None, "downtime_min": dur, "repair_min": dur, "waiting_min": np.nan,
        "mode": None, "part_replaced": pd.NA, "poor_repair": pd.NA,
    }))

    # Minor stops: one row per stop
    rows, days, counts = minors
    keep = _emitted(cal, days)
    rows, days = np.repeat(rows[keep], counts[keep]), np.repeat(days[keep], counts[keep])
    ms = config.minor_stops
    rng = streams["minor_detail"]
    u_ts, z_dur, u_code = rng.random(len(rows)), rng.standard_normal(len(rows)), rng.random(len(rows))
    codes = list(ms.fault_code_shares)
    cum = np.cumsum([ms.fault_code_shares[c] for c in codes])
    code_idx = np.minimum(np.searchsorted(cum, u_code, side="right"), len(codes) - 1)
    code = np.array(codes, dtype=object)[code_idx] if len(rows) else np.array([], dtype=object)
    dur = np.round(lognormal(ms.duration_median_min, ms.duration_sigma, z_dur), 2)
    ts = _timestamps(cal.dates[days], cal.shift_start_hours, u_ts * window[rows])
    frames.append(pd.DataFrame({
        "machine_idx": rows, "timestamp": ts, "end_time": _end_times(ts, dur), "event_type": "minor_stop",
        "fault_code": code, "component": np.array([ms.fault_code_component[c] for c in code], dtype=object),
        "downtime_min": dur, "repair_min": np.nan, "waiting_min": np.nan,
        "mode": None, "part_replaced": pd.NA, "poor_repair": pd.NA,
    }))

    ev = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else frames[0]
    ev["machine_id"] = fleet.machine_id[ev["machine_idx"].to_numpy(dtype=int)]
    ev["_type_order"] = ev["event_type"].map(_TYPE_ORDER)
    ev = ev.sort_values(["timestamp", "machine_id", "_type_order"], kind="stable").reset_index(drop=True)
    ev["event_id"] = [f"T{i + 1:08d}" for i in range(len(ev))]
    ev["data_source"] = "simulated"
    ev["timestamp"] = pd.to_datetime(ev["timestamp"]).astype("datetime64[ns]")
    ev["end_time"] = pd.to_datetime(ev["end_time"]).astype("datetime64[ns]")
    for col in ("part_replaced", "poor_repair"):
        ev[col] = ev[col].astype("boolean")
    for col in ("fault_code", "component", "mode"):
        ev[col] = ev[col].astype(object).where(ev[col].notna(), None)
    return ev.loc[:, list(TRUE_EVENT_COLUMNS)]
