from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import SMALL, V1_PATH

from canonical import validate_tables
from simulator.config import load_config
from simulator.engine import simulate_truth
from simulator.recording import record

ONE_YEAR_FULL_FLEET = {"calendar.emitted_years": 1}


@pytest.fixture(scope="module")
def hist():
    return simulate_truth(load_config(V1_PATH, SMALL), 21)


@pytest.fixture(scope="module")
def big_hist():
    return simulate_truth(load_config(V1_PATH, ONE_YEAR_FULL_FLEET), 21)


@pytest.fixture(scope="module")
def runs(hist):
    return {name: record(hist, p) for name, p in hist.config.recording.presets.items()}


@pytest.mark.parametrize("preset", ["complete", "typical", "poor", "factory_like"])
def test_recorded_tables_pass_validator(runs, preset):
    run = runs[preset]
    report = validate_tables(run.machines, run.events)
    assert report.errors == (), report.summary()


@pytest.mark.parametrize("preset", ["complete", "typical", "poor", "factory_like"])
def test_no_recorded_event_outside_window(runs, preset):
    run = runs[preset]
    m = run.machines.set_index("machine_id")
    day = run.events.timestamp.dt.normalize()
    start = run.events.machine_id.map(m.records_start)
    end = run.events.machine_id.map(m.records_end)
    assert ((day >= start) & (day <= end)).all()
    assert m.records_start.notna().all() and m.records_end.notna().all()


def test_recording_does_not_touch_truth(hist, runs):
    again = simulate_truth(hist.config, hist.seed)
    pd.testing.assert_frame_equal(hist.events, again.events)


def test_complete_records_everything_exactly(hist, runs):
    run = runs["complete"]
    assert (run.machines.records_start == pd.Timestamp(hist.calendar.emitted_start)).all()
    assert (run.line_multiplier == 1.0).all()
    cols = ["event_id", "machine_id", "timestamp", "end_time", "event_type", "fault_code", "component",
            "downtime_min", "repair_min"]
    pd.testing.assert_frame_equal(run.events[cols], hist.events[cols])
    pd.testing.assert_series_equal(run.events.wait_min, hist.events.waiting_min, check_names=False)
    true_bd = (hist.events.event_type == "breakdown").sum()
    assert (run.events.event_type == "breakdown").sum() == true_bd > 0


def test_unlogged_fraction(big_hist):
    preset = replace(big_hist.config.recording.presets["complete"], p_breakdown_unlogged=0.3)
    run = record(big_hist, preset)
    n_true = (big_hist.events.event_type == "breakdown").sum()
    n_rec = (run.events.event_type == "breakdown").sum()
    assert n_true > 2000
    assert n_rec / n_true == pytest.approx(0.7, abs=0.03)
    # other event types untouched
    assert (run.events.event_type == "pm").sum() == (big_hist.events.event_type == "pm").sum()


def test_presets_are_nested(runs):
    typ, poor = runs["typical"].log.set_index("event_id"), runs["poor"].log.set_index("event_id")
    for kind in ("breakdown", "pm"):
        rows = typ.event_type == kind
        assert (~typ.logged[rows] <= ~poor.logged[rows]).all()  # unlogged(typical) ⊆ unlogged(poor)
    for flag in ("fault_code_missing", "component_missing", "downtime_missing", "fault_misclassified"):
        assert (typ[flag] <= poor[flag]).all(), flag
    assert (poor.in_record_window <= typ.in_record_window).all()


def test_typical_window_staggering(big_hist):
    run = record(big_hist, big_hist.config.recording.presets["typical"])
    start = run.machines.records_start
    from_start = start == pd.Timestamp(big_hist.calendar.emitted_start)
    assert from_start.mean() == pytest.approx(0.6, abs=0.1)
    offset = (start - pd.Timestamp(big_hist.calendar.emitted_start)).dt.days
    assert offset.max() < 730 and offset.min() == 0


def test_minor_stop_logging(runs, hist):
    assert (runs["poor"].events.event_type == "minor_stop").sum() == 0
    assert not runs["poor"].minor_stops_logged and runs["typical"].minor_stops_logged
    log = runs["typical"].log
    rows = log.event_type == "minor_stop"
    assert log.logged[rows].mean() == pytest.approx(0.5, abs=0.03)


def test_timestamp_rounding(runs):
    ts = runs["typical"].events.timestamp
    assert (ts.dt.minute == 0).all() and (ts.dt.second == 0).all()
    ts = runs["poor"].events.timestamp
    assert ((ts.dt.hour == 8) & (ts.dt.minute == 0)).all()


def test_end_time_follows_recorded_timestamp(runs):
    for name in ("complete", "typical", "poor"):  # factory_like keeps no end_time
        e = runs[name].events.dropna(subset=["downtime_min"])
        elapsed = (e.end_time - e.timestamp).dt.total_seconds() / 60
        assert (elapsed - e.downtime_min).abs().max() <= 1 / 60 + 1e-9
        ev = runs[name].events
        assert ev.loc[ev.downtime_min.isna(), ["end_time", "repair_min"]].isna().all().all()


def test_misclassified_codes_are_valid_and_different(hist, runs):
    log = runs["poor"].log.set_index("event_id")
    true = hist.events.set_index("event_id")
    mis = log.index[log.fault_misclassified & ~log.fault_code_missing]
    assert len(mis) > 10
    assert (log.recorded_fault_code[mis] != true.fault_code[mis]).all()
    types = dict(zip(hist.fleet.machine_id, hist.fleet.machine_type))
    tm = hist.config.failure.type_modes
    modes = hist.config.failure.modes
    for eid in mis:
        if true.event_type[eid] == "breakdown":
            t = types[true.machine_id[eid]]
            valid = {modes[m].fault_code_by_type[t] for m in tm[t]}
        else:
            valid = set(hist.config.minor_stops.fault_code_shares)
        assert log.recorded_fault_code[eid] in valid


def test_pm_rows_have_no_fault_or_component(runs):
    pm = runs["complete"].events[runs["complete"].events.event_type == "pm"]
    assert pm.fault_code.isna().all() and pm.component.isna().all()


def test_everything_labelled_simulated(runs):
    for run in runs.values():
        assert (run.machines.data_source == "simulated").all()
        assert (run.events.data_source == "simulated").all()
        assert run.machines.machine_id.str.startswith("SIM-").all()


# ----------------------------------------------------------------- factory_like


@pytest.fixture(scope="module")
def factory(big_hist):
    return record(big_hist, big_hist.config.recording.presets["factory_like"])


def test_factory_like_records_breakdowns_only(factory):
    assert set(factory.events.event_type) == {"breakdown"}
    assert factory.preset.event_types_recorded == ("breakdown",)


def test_factory_like_blank_fields(factory):
    assert factory.machines[["install_date", "line_id", "criticality", "hours_per_day"]].isna().all(axis=None)
    assert factory.machines[["machine_type", "records_start", "records_end"]].notna().all(axis=None)
    assert factory.events[["end_time", "repair_min"]].isna().all(axis=None)
    for col in ("fault_code", "component"):
        assert 0.7 < factory.events[col].isna().mean() < 0.9, col


def test_factory_like_downtime_and_wait(factory, big_hist):
    ev = factory.events
    assert ev.downtime_min.isna().mean() == pytest.approx(0.05, abs=0.03)
    assert ev.wait_min.isna().mean() == pytest.approx(0.10, abs=0.04)
    truth = big_hist.events.set_index("event_id").loc[ev.event_id]
    for col, true_col in (("downtime_min", "downtime_min"), ("wait_min", "waiting_min")):
        got = ev.set_index("event_id")[col].dropna()
        pd.testing.assert_series_equal(got, truth.loc[got.index, true_col], check_names=False)


def test_factory_like_arrivals_and_rent_ends(factory, big_hist):
    m, cal = factory.machines, big_hist.calendar
    min_days = big_hist.config.recording.early_end_min_days
    start, end = pd.Timestamp(cal.emitted_start), pd.Timestamp(cal.emitted_end)
    assert (m.records_start == start).mean() == pytest.approx(0.3, abs=0.1)
    early = m.records_end < end
    could_end = (end - m.records_start).dt.days > min_days
    assert early[could_end].mean() == pytest.approx(0.25, abs=0.08)
    assert not early[~could_end].any()
    assert ((m.records_end - m.records_start).dt.days[early] >= min_days).all()


def test_pm_switch_beats_the_line_multiplier(big_hist):
    preset = replace(big_hist.config.recording.presets["typical"], pm_logged=False)
    assert "pm" not in set(record(big_hist, preset).events.event_type)


def test_wait_is_blank_where_the_preset_does_not_keep_it(runs):
    assert runs["typical"].events.wait_min.isna().all() and runs["poor"].events.wait_min.isna().all()


def test_early_end_moves_no_other_recording_decision(hist):
    base = hist.config.recording.presets["typical"]
    a, b = record(hist, base), record(hist, replace(base, p_early_end=0.5))
    drop = ["in_record_window", "recorded", "time_fields_cut_at_window_end"]
    pd.testing.assert_frame_equal(a.log.drop(columns=drop), b.log.drop(columns=drop))
    assert b.machines.records_end.lt(a.machines.records_end).any()
