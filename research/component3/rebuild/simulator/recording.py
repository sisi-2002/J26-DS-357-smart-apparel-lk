"""Recording layer: what of the true history gets written down (SIMULATOR_SPEC §6, §12).

Uses only the recording streams, so the true history is untouched. Every decision
draws one uniform per true event (or per machine / line) in a fixed order whatever
the preset, and an item is dropped when u < p. Presets are therefore nested: an
event left unlogged under ``typical`` is also unlogged under ``poor``. ``factory_like``
shares the same random numbers but describes a different kind of source, so it is not
part of that nesting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from canonical import EVENT_COLUMNS, MACHINE_COLUMNS

from .config import RecordingPreset
from .engine import TrueHistory
from .rng import make_streams


@dataclass(frozen=True)
class RecordedRun:
    preset: RecordingPreset
    machines: pd.DataFrame  # canonical machines table
    events: pd.DataFrame  # canonical events table (recorded view)
    log: pd.DataFrame  # one row per TRUE event: what happened to it in recording
    line_multiplier: np.ndarray  # (n_lines,)
    minor_stops_logged: bool


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def _blank(table: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """Blank the columns this source does not keep (in place)."""
    for col in columns:
        if col in table.columns:
            if pd.api.types.is_datetime64_any_dtype(table[col]):
                table[col] = pd.NaT
            else:
                table[col] = np.nan if pd.api.types.is_float_dtype(table[col]) else None


def record(history: TrueHistory, preset: RecordingPreset) -> RecordedRun:
    streams = make_streams(history.seed)
    cfg, cal, fleet, modes = history.config, history.calendar, history.fleet, history.modes
    ev = history.events
    n, n_ev = fleet.n, len(ev)

    # Record window per machine.
    u_from_start = streams["rec_window"].random(n)
    u_offset = streams["rec_window"].random(n)
    from_start = u_from_start < preset.records_from_start_fraction
    # Staggered starts fall in the first `stagger` days, never past the emitted period.
    emitted_days = (cal.emitted_end - cal.emitted_start).days + 1
    stagger = min(cfg.recording.records_start_stagger_days, emitted_days)
    offset_days = np.where(from_start, 0, np.floor(u_offset * stagger)).astype(int)
    records_start = np.datetime64(cal.emitted_start, "D") + offset_days.astype("timedelta64[D]")
    # Early end (e.g. rent end): only observation stops, the true history goes on.
    # Uniform over the days from start + minimum stay up to, not including, the period end.
    u_early, u_end = streams["rec_early_end"].random(n), streams["rec_early_end"].random(n)
    room = emitted_days - 1 - (offset_days + cfg.recording.early_end_min_days)
    early = (u_early < preset.p_early_end) & (room > 0)
    end_offset = np.where(early, offset_days + cfg.recording.early_end_min_days + np.floor(u_end * room),
                          emitted_days - 1).astype(int)
    records_end = np.datetime64(cal.emitted_start, "D") + end_offset.astype("timedelta64[D]")

    # Line-level recording quality: lognormal with mean 1.
    sigma = preset.line_multiplier_sigma
    z = streams["rec_line_mult"].standard_normal(cfg.fleet.n_lines)
    line_mult = np.exp(sigma * z - sigma**2 / 2)

    # One uniform per true event per decision, drawn whatever the preset.
    u = {name: streams[name].random(n_ev) for name in
         ("rec_logged", "rec_wait_missing", "rec_fault_missing", "rec_misclass", "rec_misclass_pick", "rec_downtime_missing",
          "rec_component_missing")}

    machine_idx = pd.Index(fleet.machine_id).get_indexer(ev["machine_id"])
    mult = line_mult[fleet.line_index[machine_idx]]
    p = lambda base: _clip01(base * mult)  # noqa: E731
    etype = ev["event_type"].to_numpy()
    is_bd, is_pm, is_ms = etype == "breakdown", etype == "pm", etype == "minor_stop"
    has_fault = is_bd | is_ms

    logged = np.where(is_bd, u["rec_logged"] >= p(preset.p_breakdown_unlogged),
                      np.where(is_pm, preset.pm_logged & (u["rec_logged"] >= p(preset.p_pm_unlogged)),
                               u["rec_logged"] < preset.minor_stop_logged_fraction))
    day = ev["timestamp"].dt.normalize().to_numpy().astype("datetime64[D]")
    in_window = (day >= records_start[machine_idx]) & (day <= records_end[machine_idx])
    recorded = logged & in_window

    # Fault codes: misclassify first, then blank.
    codes = ev["fault_code"].to_numpy(dtype=object).copy()
    misclassified = has_fault & (u["rec_misclass"] < p(preset.p_fault_misclassified))
    minor_codes = sorted(cfg.minor_stops.fault_code_shares)
    for i in np.flatnonzero(misclassified):
        if is_bd[i]:
            pool = sorted({c for c in modes.fault_code[machine_idx[i]] if c is not None})
        else:
            pool = minor_codes
        others = [c for c in pool if c != codes[i]]
        codes[i] = others[min(int(u["rec_misclass_pick"][i] * len(others)), len(others) - 1)]
    fault_missing = has_fault & (u["rec_fault_missing"] < p(preset.p_missing_fault_code))
    codes[fault_missing] = None

    component = ev["component"].to_numpy(dtype=object).copy()
    component_missing = has_fault & (u["rec_component_missing"] < p(preset.p_missing_component))
    component[component_missing] = None

    downtime_missing = u["rec_downtime_missing"] < p(preset.p_missing_downtime)
    wait_missing = is_bd & (u["rec_wait_missing"] < p(preset.p_missing_wait))

    # Timestamp rounding; end_time follows the recorded timestamp so the row stays consistent.
    ts = ev["timestamp"]
    if preset.timestamp_rounding == "hour":
        ts = ts.dt.floor("h")
    elif preset.timestamp_rounding == "day":
        t = cfg.recording.day_rounding_time
        ts = ts.dt.normalize() + pd.Timedelta(hours=t.hour, minutes=t.minute)
    downtime = ev["downtime_min"].where(~downtime_missing)
    wait = ev["waiting_min"].where(~wait_missing)
    repair = ev["repair_min"].where(~downtime_missing)
    end = ts + pd.to_timedelta((downtime * 60).round(), unit="s")
    window_close = pd.to_datetime(records_end[machine_idx]) + pd.Timedelta(days=1)
    cut = (end >= window_close).to_numpy() & downtime.notna().to_numpy()
    if "end_time" in preset.fields_not_kept:
        cut = np.zeros(n_ev, dtype=bool)  # nothing to cut: no end_time is written
    downtime, wait, repair, end = (x.where(~cut) for x in (downtime, wait, repair, end))

    out = pd.DataFrame({
        "event_id": ev["event_id"],
        "machine_id": ev["machine_id"],
        "timestamp": ts,
        "end_time": end,
        "event_type": ev["event_type"],
        "fault_code": codes,
        "component": component,
        "downtime_min": downtime,
        "wait_min": wait,
        "repair_min": repair,
        "data_source": "simulated",
    })
    events = out.loc[recorded, list(EVENT_COLUMNS)].reset_index(drop=True)
    _blank(events, preset.fields_not_kept)
    for col in ("fault_code", "component"):
        events[col] = events[col].astype(object).where(events[col].notna(), None)

    log = pd.DataFrame({
        "event_id": ev["event_id"],
        "machine_id": ev["machine_id"],
        "event_type": ev["event_type"],
        "logged": logged,
        "in_record_window": in_window,
        "recorded": recorded,
        "fault_misclassified": misclassified,
        "fault_code_missing": fault_missing,
        "component_missing": component_missing,
        "downtime_missing": downtime_missing,
        "wait_missing": wait_missing,
        "time_fields_cut_at_window_end": cut,
        "recorded_timestamp": ts,
        "recorded_fault_code": codes,
    })

    machines = pd.DataFrame({
        "machine_id": fleet.machine_id,
        "machine_type": fleet.machine_type,
        "line_id": fleet.line_id,
        "criticality": fleet.criticality,
        "install_date": pd.to_datetime(fleet.install_date),
        "records_start": pd.to_datetime(records_start),
        "records_end": pd.to_datetime(records_end),
        "hours_per_day": fleet.hours_per_day,
        "data_source": "simulated",
    }).loc[:, list(MACHINE_COLUMNS)]
    _blank(machines, preset.fields_not_kept)

    return RecordedRun(preset, machines, events, log, line_mult, preset.minor_stop_logged_fraction > 0)
