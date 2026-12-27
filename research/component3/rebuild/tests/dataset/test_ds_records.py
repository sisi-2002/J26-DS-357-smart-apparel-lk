"""Record loader, landmarks, eligibility and planned calendars."""
import json
import shutil
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml
from dataset_helpers import V1, factory_import, small_runs

from canonical import CanonicalValidationError
from dataset.calendars import CalendarError, load_calendar
from dataset.landmarks import dropped_by_early_record_end, eligible_landmarks, grid
from dataset.protocol import load_protocol
from dataset.records import RecordsError, read_records

P = load_protocol()
ANCHOR = P.first_landmark


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return small_runs(tmp_path_factory)


@pytest.fixture
def copy_of(runs, tmp_path):
    return shutil.copytree(runs["factory_like"], tmp_path / "simulated_copy")


def edit_meta(folder, change):
    path = folder / "run_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    change(meta)
    path.write_text(json.dumps(meta), encoding="utf-8")


def machines(*windows):
    rows = [{"machine_id": f"M{i}", "records_start": pd.Timestamp(a), "records_end": pd.Timestamp(b)}
            for i, (a, b) in enumerate(windows)]
    return pd.DataFrame(rows)


def rows_for(mode, *windows, **kw):
    return eligible_landmarks(machines(*windows), anchor=ANCHOR, step_days=7, mode=mode, **kw)


# ----------------------------------------------------------------- loader


@pytest.mark.parametrize("preset, types", [
    ("complete", {"breakdown", "pm", "minor_stop"}), ("typical", {"breakdown", "pm", "minor_stop"}),
    ("poor", {"breakdown", "pm"}), ("factory_like", {"breakdown"}),
])
def test_recorded_types_come_from_the_metadata(runs, preset, types):
    rec = read_records(runs[preset])
    assert set(rec.event_types_recorded) == types == set(rec.events.event_type)
    assert rec.data_source == "simulated" and rec.name.startswith("simulated_")


def test_factory_example_loads(tmp_path):
    rec = read_records(factory_import(tmp_path / "imp"))
    assert rec.data_source == "factory" and rec.event_types_recorded == ("breakdown",)
    assert rec.provenance["import_counts"]["book_rows_without_machine_number"] == 3
    assert len(rec.provenance["weeks_without_entries"]) == 3


def test_no_hidden_truth_gets_through(runs):
    rec = read_records(runs["typical"])
    assert "event_id" not in rec.events.columns
    text = json.dumps(rec.provenance)
    for word in ("true", "counts", "checks", "burnin", "rates"):
        assert word not in text, word


def test_only_the_recorded_files_are_opened(copy_of):
    opened, active = [], [True]

    def hook(event, args):
        if event == "open" and active[0] and str(copy_of) in str(args[0]):
            opened.append(str(args[0]))

    sys.addaudithook(hook)  # cannot be removed, so it is switched off below
    try:
        read_records(copy_of)
    finally:
        active[0] = False
    assert {p.replace(str(copy_of), "").strip("\\/") for p in opened} == {"machines.csv", "events.csv", "run_meta.json"}


def test_ground_truth_is_not_needed(runs, copy_of):
    shutil.rmtree(copy_of / "ground_truth")
    a, b = read_records(runs["factory_like"]), read_records(copy_of)
    pd.testing.assert_frame_equal(a.events, b.events)


def test_missing_recorded_types_are_refused(copy_of):
    edit_meta(copy_of, lambda m: m["recording"].pop("event_types_recorded"))
    with pytest.raises(RecordsError, match="event_types_recorded is missing"):
        read_records(copy_of)


def test_undeclared_event_type_is_refused(copy_of):
    edit_meta(copy_of, lambda m: m["recording"].update(event_types_recorded=["pm"]))
    with pytest.raises(RecordsError, match="breakdown"):
        read_records(copy_of)


def test_blank_record_window_is_refused(copy_of):
    path = copy_of / "machines.csv"
    df = pd.read_csv(path, dtype=str)
    df.loc[3, "records_end"] = None
    df.to_csv(path, index=False)
    with pytest.raises(RecordsError, match="no complete record window"):
        read_records(copy_of)


def test_invalid_tables_are_refused(copy_of):
    path = copy_of / "events.csv"
    df = pd.read_csv(path, dtype=str)
    df.loc[0, "machine_id"] = "NOBODY"
    df.to_csv(path, index=False)
    with pytest.raises(CanonicalValidationError):
        read_records(copy_of)


# ----------------------------------------------------------------- landmarks and eligibility


def test_grid_runs_both_ways_from_the_anchor():
    g = grid(pd.Timestamp("2022-12-20"), pd.Timestamp("2023-01-16"), ANCHOR, 7)
    assert [str(d.date()) for d in g] == ["2022-12-26", "2023-01-02", "2023-01-09", "2023-01-16"]
    assert grid(pd.Timestamp("2023-01-02"), pd.Timestamp("2023-01-02"), ANCHOR, 7).tolist() == [pd.Timestamp("2023-01-02")]


def test_shared_eligibility_edges():
    # t = 2 January needs days up to and including 31 January.
    assert len(rows_for("shared", ("2023-01-02", "2023-01-31"))) == 1
    assert len(rows_for("shared", ("2023-01-02", "2023-01-30"))) == 0
    assert rows_for("shared", ("2023-01-03", "2023-02-07")).landmark.tolist() == [pd.Timestamp("2023-01-09")]


def test_shared_rows_are_one_cohort():
    r = rows_for("shared", ("2023-01-01", "2023-12-31"), ("2023-05-01", "2023-08-10"))
    assert r[["eligible_7", "eligible_14", "eligible_30"]].all(axis=None)


def test_factory_eligibility_is_per_horizon():
    r = rows_for("per_horizon", ("2024-01-01", "2024-02-15")).set_index("landmark")  # 46 days, 7 Mondays
    assert r[["eligible_7", "eligible_14", "eligible_30"]].sum().tolist() == [6, 5, 3]
    assert r.eligible_7["2024-02-05"] and not r.eligible_14["2024-02-05"]
    assert pd.Timestamp("2024-02-12") not in r.index  # only 4 days left: eligible for nothing
    assert len(rows_for("shared", ("2024-01-01", "2024-02-15"))) == 3


def test_machines_without_history_are_kept():
    r = rows_for("shared", ("2023-01-02", "2023-12-31"))
    assert r.landmark.min() == pd.Timestamp("2023-01-02")  # zero days observed


def test_last_label_day():
    r = rows_for("shared", ("2025-01-01", "2025-12-31"), last_label_day=date(2025, 6, 30))
    assert r.landmark.max() == pd.Timestamp("2025-05-26")  # + 29 days = 24 June; 2 June would end on 1 July


def test_unusable_window_gives_no_rows():
    assert rows_for("shared", ("2025-07-05", "2025-12-31"), last_label_day=date(2025, 6, 30)).empty
    assert rows_for("shared", ("2024-01-02", "2024-01-05")).empty


def test_landmarks_lost_to_an_early_record_end():
    m = machines(("2023-01-02", "2023-02-20"), ("2023-01-02", "2023-12-31"))
    args = dict(anchor=ANCHOR, step_days=7)
    rows = eligible_landmarks(m, mode="shared", last_label_day=date(2023, 12, 31), **args)
    # M0: 8 Mondays in the window, 3 of them eligible.
    assert dropped_by_early_record_end(m, rows, last_label_day=date(2023, 12, 31), **args) == 5


# ----------------------------------------------------------------- calendars


CAL = load_calendar(P.simulated_calendar)


def test_simulated_calendar_agrees_with_the_simulator():
    from simulator.config import load_config
    from simulator.sim_calendar import build_calendar

    sim = build_calendar(load_config(V1.with_name("v1_calibrated.yaml")).calendar)
    days = pd.DatetimeIndex(sim.dates)
    keep = (days >= CAL.first) & (days < CAL.first + pd.Timedelta(days=len(CAL.working)))
    assert keep.sum() == len(CAL.working)
    np.testing.assert_array_equal(np.asarray(sim.is_working)[keep], CAL.working)


def test_working_days_and_closures():
    t = pd.Series(pd.to_datetime(["2024-01-01", "2024-04-08", "2024-04-15"]))
    assert CAL.working_days_next(t, 7).tolist() == [6, 5, 1]  # closed 13-19 April; Saturday 20 April is worked
    assert CAL.has_closure(t, 7).tolist() == [False, True, True]
    assert CAL.has_closure(pd.Series(pd.to_datetime(["2024-04-06", "2024-04-20"])), 7).tolist() == [False, False]


def test_windows_outside_the_calendar_are_an_error():
    with pytest.raises(CalendarError, match="does not cover"):
        CAL.working_days_next(pd.Series([pd.Timestamp("2026-01-05")]), 30)


def test_factory_calendar_with_dated_closures(tmp_path):
    path = tmp_path / "TEST_calendar.yaml"
    raw = {"name": "TEST", "valid_from": date(2024, 1, 1), "valid_to": date(2024, 3, 31),
           "working_weekdays": [0, 1, 2, 3, 4], "closures": [[date(2024, 1, 15), date(2024, 1, 16)]]}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_calendar(path).working_days_next(pd.Series([pd.Timestamp("2024-01-15")]), 7).tolist() == [3]
    raw["closures"] = [[date(2024, 3, 30), date(2024, 4, 2)]]
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(CalendarError, match="outside the calendar"):
        load_calendar(path)
