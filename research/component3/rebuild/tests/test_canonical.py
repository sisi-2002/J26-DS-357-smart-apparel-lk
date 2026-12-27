"""Tests for the canonical schema and validator (Phase 1)."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from canonical import (
    EVENT_COLUMNS,
    MACHINE_COLUMNS,
    CanonicalValidationError,
    validate_events,
    validate_machines,
    validate_tables,
)

NaN = np.nan


def machines_df(**overrides) -> pd.DataFrame:
    base = {
        "machine_id": ["M1", "M2"],
        "machine_type": ["lockstitch", "overlock"],
        "line_id": ["L1", NaN],
        "criticality": ["high", NaN],
        "install_date": [pd.Timestamp("2014-01-01"), pd.NaT],
        "records_start": [pd.Timestamp("2015-01-01"), pd.NaT],
        "records_end": [pd.Timestamp("2015-12-31"), pd.NaT],
        "hours_per_day": [16.0, NaN],
        "data_source": ["simulated", "simulated"],
    }
    base.update(overrides)
    return pd.DataFrame(base, columns=list(MACHINE_COLUMNS))


def events_df(**overrides) -> pd.DataFrame:
    base = {
        "event_id": ["E1", "E2", "E3"],
        "machine_id": ["M1", "M1", "M2"],
        "timestamp": pd.to_datetime(["2015-03-01 08:00", "2015-04-01 09:00", "2015-05-01 10:00"]),
        "end_time": pd.to_datetime(["2015-03-01 10:00", pd.NaT, pd.NaT]),
        "event_type": ["breakdown", "pm", "minor_stop"],
        "fault_code": ["F01", NaN, "thread_break"],
        "component": ["hook", NaN, NaN],
        "downtime_min": [120.0, NaN, 5.0],
        "wait_min": [NaN, NaN, NaN],
        "repair_min": [90.0, NaN, NaN],
        "data_source": ["simulated", "simulated", "simulated"],
    }
    base.update(overrides)
    return pd.DataFrame(base, columns=list(EVENT_COLUMNS))


def issues_for(report, rule):
    return [i for i in report.issues if i.rule == rule]


# ----------------------------------------------------------------- valid data


def test_full_valid_tables_pass():
    report = validate_tables(machines_df(), events_df())
    assert report.ok, report.summary()
    assert report.issues == ()
    assert "no issues" in report.summary()


def test_minimal_valid_tables_pass_with_all_optionals_missing():
    machines = pd.DataFrame(
        {c: [NaN] for c in MACHINE_COLUMNS} | {"machine_id": ["X"], "machine_type": ["t"], "data_source": ["factory"]}
    )
    events = pd.DataFrame(
        {c: [NaN] for c in EVENT_COLUMNS}
        | {
            "event_id": ["1"],
            "machine_id": ["X"],
            "timestamp": [pd.Timestamp("2020-01-01")],
            "event_type": ["pm"],
            "data_source": ["factory"],
        }
    )
    report = validate_tables(machines, events)
    assert report.ok, report.summary()


def test_source_without_minor_stop_rows_is_valid():
    events = events_df().iloc[:2]
    assert validate_tables(machines_df(), events).ok


def test_empty_events_table_is_valid():
    events = events_df().iloc[:0]
    assert validate_tables(machines_df(), events).ok


def test_iso_strings_are_accepted_for_times():
    events = events_df(
        timestamp=["2015-03-01T08:00:00", "2015-04-01 09:00", "2015-05-01 10:00"],
        end_time=["2015-03-01T10:00:00", None, None],
    )
    assert validate_tables(machines_df(), events).ok


# ----------------------------------------------------------------- missing fields


@pytest.mark.parametrize("column", MACHINE_COLUMNS)
def test_missing_machine_column(column):
    report = validate_machines(machines_df().drop(columns=column))
    assert not report.ok
    [issue] = issues_for(report, "missing_column")
    assert issue.column == column and issue.table == "machines"


@pytest.mark.parametrize("column", EVENT_COLUMNS)
def test_missing_event_column(column):
    report = validate_events(events_df().drop(columns=column), machines_df())
    [issue] = issues_for(report, "missing_column")
    assert issue.column == column and issue.table == "events"


def test_unexpected_column_is_error():
    machines = machines_df().assign(colour="red")
    report = validate_machines(machines)
    assert not report.ok
    [issue] = issues_for(report, "unexpected_column")
    assert issue.column == "colour"


@pytest.mark.parametrize("column", ["machine_id", "machine_type", "data_source"])
def test_required_machine_value_missing(column):
    machines = machines_df()
    machines.loc[1, column] = NaN
    report = validate_machines(machines)
    assert not report.ok
    [issue] = issues_for(report, "required")
    assert (issue.row, issue.column) == (1, column)


@pytest.mark.parametrize("column", ["event_id", "machine_id", "timestamp", "event_type", "data_source"])
def test_required_event_value_missing(column):
    events = events_df()
    events[column] = events[column].astype(object)
    events.loc[2, column] = None
    report = validate_events(events, machines_df())
    assert not report.ok
    required = issues_for(report, "required")
    assert [(i.row, i.column) for i in required] == [(2, column)]


def test_blank_required_string_counts_as_missing():
    machines = machines_df(machine_type=["  ", "overlock"])
    [issue] = issues_for(validate_machines(machines), "required")
    assert (issue.row, issue.column) == (0, "machine_type")


def test_integer_machine_id_is_rejected_not_coerced():
    machines = machines_df(machine_id=[1, 2])
    report = validate_machines(machines)
    assert {i.column for i in issues_for(report, "bad_value")} == {"machine_id"}


# ----------------------------------------------------------------- bad enums


@pytest.mark.parametrize("bad", ["repair", "Breakdown", "error", ""])
def test_bad_event_type(bad):
    events = events_df(event_type=["breakdown", bad, "pm"])
    report = validate_events(events, machines_df())
    assert not report.ok
    [issue] = issues_for(report, "bad_enum")
    assert (issue.row, issue.column, issue.key) == (1, "event_type", "E2")
    assert repr(bad) in issue.message


def test_bad_data_source_and_criticality():
    machines = machines_df(data_source=["simulated", "azure"], criticality=["critical", NaN])
    report = validate_machines(machines)
    assert {(i.row, i.column) for i in issues_for(report, "bad_enum")} == {(1, "data_source"), (0, "criticality")}


def test_numeric_ranges():
    machines = machines_df(hours_per_day=[0.0, 25.0])
    events = events_df(downtime_min=[120.0, -1.0, NaN], repair_min=[-5.0, NaN, NaN])
    report = validate_tables(machines, events)
    assert {(i.table, i.row, i.column) for i in issues_for(report, "out_of_range")} == {
        ("machines", 0, "hours_per_day"),
        ("machines", 1, "hours_per_day"),
        ("events", 1, "downtime_min"),
        ("events", 0, "repair_min"),
    }


# ----------------------------------------------------------------- time ordering


def test_event_before_install_date():
    events = events_df(machine_id=["M1", "M1", "M1"])
    machines = machines_df(install_date=[pd.Timestamp("2015-04-01"), pd.NaT], records_start=[pd.NaT, pd.NaT])
    report = validate_tables(machines, events)
    [issue] = issues_for(report, "before_install")
    assert (issue.row, issue.key) == (0, "E1")


def test_event_on_install_day_is_allowed():
    machines = machines_df(install_date=[pd.Timestamp("2015-03-01"), pd.NaT], records_start=[pd.NaT, pd.NaT])
    assert validate_tables(machines, events_df()).ok


def test_after_as_of_only_when_given():
    events = events_df()
    assert validate_events(events, machines_df()).ok
    report = validate_events(events, machines_df(), as_of=datetime(2015, 3, 1, 9, 0))
    found = {(i.key, i.column) for i in issues_for(report, "after_as_of")}
    # E1's start is before as_of but its end_time is after; E2/E3 start after.
    assert found == {("E1", "end_time"), ("E2", "timestamp"), ("E3", "timestamp")}


def test_tz_aware_as_of_is_refused():
    with pytest.raises(ValueError):
        validate_events(events_df(), machines_df(), as_of=pd.Timestamp("2015-06-01", tz="UTC"))


def test_end_time_before_timestamp():
    events = events_df(end_time=pd.to_datetime(["2015-03-01 07:00", pd.NaT, pd.NaT]), downtime_min=[NaN, NaN, 5.0])
    [issue] = issues_for(validate_events(events, machines_df()), "end_before_start")
    assert (issue.row, issue.column) == (0, "end_time")


def test_downtime_must_agree_with_end_time_within_tolerance():
    within = events_df(downtime_min=[120.5, NaN, 5.0])
    assert validate_events(within, machines_df()).ok
    outside = events_df(downtime_min=[100.0, NaN, 5.0])
    [issue] = issues_for(validate_events(outside, machines_df()), "downtime_mismatch")
    assert (issue.row, issue.column) == (0, "downtime_min")
    # Tolerance is configurable.
    assert validate_events(outside, machines_df(), downtime_tolerance_min=30.0).ok


def test_unsorted_rows_are_not_an_error():
    shuffled = events_df().iloc[[2, 0, 1]]
    assert validate_tables(machines_df(), shuffled).ok


def test_tz_aware_timestamp_rejected():
    events = events_df(timestamp=pd.to_datetime(["2015-03-01 08:00"] * 3).tz_localize("UTC"), end_time=[pd.NaT] * 3)
    report = validate_events(events, machines_df())
    assert [i.row for i in issues_for(report, "tz_aware")] == [0, 1, 2]


# ----------------------------------------------------------------- record window


def test_records_end_before_start():
    machines = machines_df(records_start=[pd.Timestamp("2015-06-01"), pd.NaT], records_end=[pd.Timestamp("2015-05-01"), pd.NaT])
    [issue] = issues_for(validate_machines(machines), "records_end_before_start")
    assert (issue.row, issue.column) == (0, "records_end")


def test_records_start_before_install():
    machines = machines_df(records_start=[pd.Timestamp("2013-01-01"), pd.NaT])
    [issue] = issues_for(validate_machines(machines), "records_before_install")
    assert (issue.row, issue.column) == (0, "records_start")


def test_events_outside_record_window():
    machines = machines_df(records_start=[pd.Timestamp("2015-03-15"), pd.NaT], records_end=[pd.Timestamp("2015-03-31"), pd.NaT])
    events = events_df(
        timestamp=pd.to_datetime(["2015-03-31 23:00", "2015-03-01 09:00", "2015-05-01 10:00"]),
        end_time=pd.to_datetime(["2015-04-01 01:00", pd.NaT, pd.NaT]),
    )
    report = validate_tables(machines, events)
    found = {(i.key, i.column) for i in issues_for(report, "outside_record_window")}
    # E1 starts on the last recorded day (allowed) but ends after it; E2 is before the window.
    assert found == {("E1", "end_time"), ("E2", "timestamp")}


def test_record_window_is_inclusive_of_whole_end_day():
    machines = machines_df(records_end=[pd.Timestamp("2015-04-01"), pd.NaT])
    events = events_df(end_time=[pd.NaT] * 3, downtime_min=[NaN, NaN, 5.0])
    events.loc[1, "timestamp"] = pd.Timestamp("2015-04-01 23:59")
    assert validate_tables(machines, events).ok


# ----------------------------------------------------------------- references


def test_unknown_machine():
    events = events_df(machine_id=["M1", "M9", "M2"])
    report = validate_tables(machines_df(), events)
    [issue] = issues_for(report, "unknown_machine")
    assert (issue.row, issue.key, issue.column) == (1, "E2", "machine_id")
    assert "M9" in issue.message


def test_unknown_machine_reported_even_when_row_has_other_errors():
    events = events_df(machine_id=["M1", "M9", "M2"], event_type=["breakdown", "repair", "minor_stop"])
    report = validate_tables(machines_df(), events)
    assert {i.rule for i in report.issues if i.row == 1} == {"bad_enum", "unknown_machine"}


def test_event_of_invalid_machine_row_is_not_reported_unknown():
    machines = machines_df(machine_type=["lockstitch", NaN])
    report = validate_tables(machines, events_df())
    assert not issues_for(report, "unknown_machine")
    assert issues_for(report, "required")


def test_source_mismatch():
    events = events_df(data_source=["simulated", "factory", "simulated"])
    [issue] = issues_for(validate_tables(machines_df(), events), "source_mismatch")
    assert issue.key == "E2"


def test_duplicate_ids():
    machines = machines_df(machine_id=["M1", "M1"])
    events = events_df(event_id=["E1", "E1", "E3"])
    report = validate_tables(machines, events)
    dups = {(i.table, i.row) for i in issues_for(report, "duplicate_id")}
    assert dups == {("machines", 0), ("machines", 1), ("events", 0), ("events", 1)}


# ----------------------------------------------------------------- warnings


def test_duplicate_event_is_warning_only():
    events = events_df(timestamp=pd.to_datetime(["2015-03-01 08:00", "2015-03-01 08:00", "2015-05-01 10:00"]))
    events["event_type"] = ["breakdown", "breakdown", "minor_stop"]
    events["end_time"] = pd.NaT
    report = validate_tables(machines_df(), events)
    assert report.ok, report.summary()
    warned = issues_for(report, "duplicate_event")
    assert {i.row for i in warned} == {0, 1}
    assert all(i.severity == "warning" for i in warned)
    assert report.errors == ()


def test_same_time_different_type_is_not_duplicate_event():
    events = events_df(timestamp=pd.to_datetime(["2015-03-01 08:00", "2015-03-01 08:00", "2015-05-01 10:00"]))
    assert not issues_for(validate_tables(machines_df(), events), "duplicate_event")


def test_long_downtime_warning_and_threshold():
    events = events_df(end_time=[pd.NaT] * 3, downtime_min=[2000.0, NaN, 5.0])
    report = validate_tables(machines_df(), events)
    assert report.ok
    [issue] = issues_for(report, "long_downtime")
    assert (issue.row, issue.severity) == (0, "warning")
    assert not issues_for(validate_tables(machines_df(), events, long_downtime_min=3000.0), "long_downtime")


# ----------------------------------------------------------------- reporting and integrity


def test_all_problems_collected_and_summarised():
    machines = machines_df()
    events = events_df(event_type=["breakdown", "repair", "pm"], machine_id=["M1", "M1", "M9"])
    events.loc[0, "downtime_min"] = 5000.0
    report = validate_tables(machines, events)
    assert {"bad_enum", "unknown_machine", "downtime_mismatch"} <= report.rules("error")
    summary = report.summary()
    assert "FAILED" in summary
    assert "events.bad_enum" in summary and "row=1" in summary and "key='E2'" in summary
    assert "events.unknown_machine" in summary
    frame = report.to_frame()
    assert list(frame.columns) == ["table", "row", "key", "column", "rule", "message", "severity"]
    assert len(frame) == len(report.issues)


def test_summary_truncates_per_rule():
    events = events_df(event_type=["x", "y", "z"])
    summary = validate_events(events, machines_df()).summary(max_per_rule=1)
    assert "3 issue(s)" in summary and "and 2 more" in summary


def test_raise_if_invalid():
    validate_tables(machines_df(), events_df()).raise_if_invalid()  # no error
    report = validate_tables(machines_df(), events_df(machine_id=["M1", "M9", "M2"]))
    with pytest.raises(CanonicalValidationError) as exc:
        report.raise_if_invalid()
    assert "unknown_machine" in str(exc.value)
    assert exc.value.report is report


def test_inputs_are_not_mutated_and_missing_values_stay_missing():
    machines, events = machines_df(), events_df(event_type=["breakdown", "repair", "pm"])
    machines_before, events_before = machines.copy(deep=True), events.copy(deep=True)
    validate_tables(machines, events, as_of=datetime(2015, 4, 1))
    pd.testing.assert_frame_equal(machines, machines_before)
    pd.testing.assert_frame_equal(events, events_before)
    assert events["fault_code"].isna().sum() == 1
    assert machines["install_date"].isna().sum() == 1


# ----------------------------------------------------------------- waiting time


def wait_report(event_type="breakdown", downtime=60.0, wait=20.0, repair=40.0, **kwargs):
    events = events_df(
        event_type=[event_type, "pm", "minor_stop"],
        end_time=[pd.NaT] * 3,
        downtime_min=[downtime, NaN, NaN],
        wait_min=[wait, NaN, NaN],
        repair_min=[repair, NaN, NaN],
    )
    return validate_events(events, machines_df(), **kwargs)


@pytest.mark.parametrize("wait, repair", [(20.0, 40.0), (0.0, 60.0), (60.0, 0.0), (60.0, NaN), (NaN, 40.0), (20.0, 41.0)])
def test_valid_wait(wait, repair):
    assert wait_report(wait=wait, repair=repair).issues == ()


def test_wait_without_downtime_is_allowed():
    assert wait_report(downtime=NaN).issues == ()


def test_negative_wait():
    [issue] = wait_report(wait=-1.0, repair=NaN).issues
    assert (issue.rule, issue.column) == ("out_of_range", "wait_min")


@pytest.mark.parametrize("event_type", ["breakdown", "pm", "minor_stop"])
def test_wait_exceeds_downtime(event_type):
    [issue] = wait_report(event_type, wait=60.5, repair=NaN).issues
    assert (issue.rule, issue.column, issue.key) == ("wait_exceeds_downtime", "wait_min", "E1")


def test_wait_plus_repair_must_match_downtime():
    [issue] = wait_report(repair=50.0).issues
    assert issue.rule == "wait_repair_mismatch" and "70.0" in issue.message
    assert wait_report(repair=50.0, downtime_tolerance_min=10.0).ok


def test_wait_repair_rule_is_for_breakdowns_only():
    assert wait_report("pm", repair=50.0).ok


def test_wait_column_must_be_present():
    report = validate_events(events_df().drop(columns="wait_min"), machines_df())
    assert [(i.rule, i.column) for i in report.issues] == [("missing_column", "wait_min")]
