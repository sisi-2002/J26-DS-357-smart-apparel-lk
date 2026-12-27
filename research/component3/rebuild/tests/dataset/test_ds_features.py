"""Features: strictly before t, missing versus zero, evidence, and the same code on every source."""
import ast

import numpy as np
import pandas as pd
import pytest
from dataset_helpers import PRESETS, REBUILD, factory_import, small_runs

from dataset.calendars import CALENDAR_COLUMNS, load_calendar
from dataset.features import (
    EVIDENCE_COLUMNS,
    FEATURE_COLUMNS,
    FEATURE_SETS,
    FeatureSetError,
    compute_features,
    select_features,
    usable_feature_sets,
)
from dataset.landmarks import eligible_landmarks
from dataset.protocol import load_protocol
from dataset.records import read_records

P = load_protocol()
CAL = load_calendar(P.simulated_calendar)
ALL = ("breakdown", "pm", "minor_stop")
T = pd.Timestamp


@pytest.fixture(scope="module")
def recs(tmp_path_factory):
    out = {p: read_records(f) for p, f in small_runs(tmp_path_factory).items()}
    out["factory_example"] = read_records(factory_import(tmp_path_factory.mktemp("imp")))
    return out


def rows_of(rec):
    return eligible_landmarks(rec.machines, anchor=P.first_landmark, step_days=P.step_days,
                              mode=P.eligibility_mode(rec.data_source))


def one(events, t="2023-04-10", start="2023-01-02", recorded=ALL, install=None, calendar=None):
    """Features of one machine at t, from (timestamp, type, extra fields) tuples."""
    base = dict(machine_id="M", end_time=pd.NaT, fault_code=None, component=None, downtime_min=np.nan,
                wait_min=np.nan, repair_min=np.nan, data_source="simulated")
    frame = pd.DataFrame([{**base, "timestamp": T(ts), "event_type": kind, **extra} for ts, kind, extra in events],
                         columns=[*base, "timestamp", "event_type"])
    frame["timestamp"], frame["end_time"] = pd.to_datetime(frame["timestamp"]), pd.to_datetime(frame["end_time"])
    frame = frame.astype({c: float for c in ("downtime_min", "wait_min", "repair_min")})
    machines = pd.DataFrame({"machine_id": ["M"], "machine_type": ["overlock"], "records_start": [T(start)],
                             "records_end": [T("2025-12-31")], "install_date": [T(install) if install else pd.NaT]})
    rows = pd.DataFrame({"machine_id": ["M"], "landmark": [T(t)]})
    return compute_features(machines, frame, recorded, rows, calendar).iloc[0]


def bd(ts, **extra):
    return (ts, "breakdown", extra)


# ----------------------------------------------------------------- no future information


@pytest.mark.parametrize("source", [*PRESETS, "factory_example"])
def test_events_at_or_after_t_never_change_features(recs, source):
    rec = recs[source]
    rows = rows_of(rec)
    base = compute_features(rec.machines, rec.events, rec.event_types_recorded, rows)
    rng = np.random.default_rng(0)
    for t in sorted(rng.choice(rows.landmark.unique(), size=min(6, rows.landmark.nunique()), replace=False)):
        at = rows[rows.landmark == t]
        past, future = rec.events[rec.events.timestamp < t], rec.events[rec.events.timestamp >= t]
        moved = future.assign(timestamp=t, end_time=pd.NaT, downtime_min=999.0, wait_min=998.0, repair_min=1.0,
                              fault_code="CHANGED", component="CHANGED")
        extra = pd.DataFrame([{"machine_id": m, "timestamp": T(t), "event_type": k, "downtime_min": 5.0,
                               "data_source": rec.data_source} for m in at.machine_id for k in rec.event_types_recorded])
        want = base[base.landmark == t].reset_index(drop=True)
        extra["end_time"] = pd.NaT
        for events in (past, pd.concat([past, moved]), pd.concat([rec.events, extra])):
            events = events.reindex(columns=rec.events.columns).astype(rec.events.dtypes.to_dict())
            got = compute_features(rec.machines, events, rec.event_types_recorded, at)
            pd.testing.assert_frame_equal(got, want)


def test_event_exactly_at_t_is_excluded_and_just_before_is_counted():
    assert one([bd("2023-04-10 00:00:00")]).bd_count_all == 0
    assert one([bd("2023-04-09 23:59:59")]).bd_count_all == 1


def test_details_of_an_event_still_open_at_t_are_hidden():
    kw = dict(downtime_min=180.0, wait_min=60.0, repair_min=120.0, fault_code="NEEDLE", component="needle_bar")
    f = one([bd("2023-04-09 23:00", **kw)])
    assert f.bd_count_all == 1 and f.days_since_last_bd == pytest.approx(1 / 24)
    hidden = ["downtime_mean_all", "downtime_last", "wait_last", "repair_mean_all", "fault_distinct_180"]
    assert f[hidden].isna().all()
    assert f.ev_completeness == 0
    f = one([bd("2023-04-09 20:59", **kw)])
    assert f.downtime_last == 180 and f.wait_last == 60 and f.ev_completeness == 1
    # end_time decides when it is given
    assert np.isnan(one([bd("2023-04-09 20:59", end_time=T("2023-04-10 00:01"), downtime_min=181.0)]).downtime_last)


def test_the_future_length_of_the_record_is_not_used(recs):
    rec = recs["factory_like"]
    rows = rows_of(rec)
    a = compute_features(rec.machines, rec.events, rec.event_types_recorded, rows)
    longer = rec.machines.assign(records_end=T("2030-01-01"))
    pd.testing.assert_frame_equal(a, compute_features(longer, rec.events, rec.event_types_recorded, rows))


# ----------------------------------------------------------------- missing versus zero


def test_unrecorded_types_are_missing_and_recorded_ones_are_zero():
    f = one([], recorded=("breakdown",))
    assert f.bd_count_30 == f.bd_rate_30 == f.bd_count_all == 0
    assert f[[c for c in FEATURE_COLUMNS if c.startswith(("pm_", "ms_"))]].isna().all()
    assert np.isnan(f.days_since_last_pm) and np.isnan(f.bd_since_last_pm)
    f = one([], recorded=ALL)
    assert f.pm_count_30 == f.ms_count_7 == f.ms_rate_90 == 0


def test_no_observed_days_gives_missing_not_zero():
    f = one([], t="2023-01-02")
    assert f.days_observed == 0 and f.breakdown_free_days == 0
    assert f[["bd_count_30", "bd_rate_30", "bd_count_all", "bd_rate_all", "pm_count_90", "ms_rate_7",
              "fault_distinct_180"]].isna().all()


def test_no_earlier_breakdown():
    f = one([])
    assert np.isnan(f.days_since_last_bd) and np.isnan(f.ev_days_since_last_bd)
    assert f.breakdown_free_days == f.days_observed == 98
    assert f.ev_breakdowns_recorded == 0
    assert f[["ev_completeness", "ev_share_wait", "bd_mean_gap_days", "downtime_mean_all"]].isna().all()
    assert f.fault_distinct_180 == 0


def test_typical_and_factory_like_differ_in_missingness(recs):
    ty, fa = (compute_features(recs[p].machines, recs[p].events, recs[p].event_types_recorded, rows_of(recs[p]))
              for p in ("typical", "factory_like"))
    assert ty.pm_count_all[ty.days_observed > 0].notna().all() and ty.ms_count_30.max() > 0
    assert fa[[c for c in fa if c.startswith(("pm_", "ms_"))]].isna().all(axis=None)
    assert fa.machine_age_years.isna().all() and ty.machine_age_years.notna().all()
    assert fa.wait_mean_all.notna().any() and ty.wait_mean_all.isna().all()


# ----------------------------------------------------------------- values


def test_counts_rates_and_windows_account_for_observed_days():
    events = [bd("2023-03-01 09:00"), bd("2023-03-11 09:00"), bd("2023-04-01 09:00")]
    f = one(events, start="2023-02-27")  # 42 days observed at 10 April
    assert (f.days_observed, f.days_observed_30, f.days_observed_90) == (42, 30, 42)
    assert (f.bd_count_30, f.bd_count_90, f.bd_count_all) == (2, 3, 3)  # window starts 11 March 00:00
    assert f.bd_rate_30 == pytest.approx(2 / 30) and f.bd_rate_90 == pytest.approx(3 / 42)
    assert f.bd_mean_gap_days == pytest.approx(15.5)
    assert f.days_since_last_bd == f.breakdown_free_days == pytest.approx(8.625)


def test_new_machine_does_not_look_like_a_healthy_one():
    new, old = one([], start="2023-04-03"), one([], start="2022-01-01")
    assert new.bd_count_all == old.bd_count_all == 0
    assert new.days_observed == 7 and old.days_observed == 464 and new.days_observed_30 == 7


def test_durations_use_known_values_only():
    f = one([bd("2023-02-01 09:00", downtime_min=60.0, wait_min=10.0), bd("2023-03-01 09:00"),
             bd("2023-04-01 09:00", downtime_min=20.0)])
    assert f.downtime_mean_180 == 40 and f.downtime_last == 20
    assert f.wait_mean_all == f.wait_last == 10
    assert f.ev_share_downtime == pytest.approx(2 / 3) and f.ev_share_wait == pytest.approx(1 / 3)
    assert f.ev_completeness == pytest.approx((0 + 0 + 2 / 3 + 1 / 3) / 4)


def test_fault_features_need_no_vocabulary():
    f = one([bd("2023-02-01", fault_code="belt came off"), bd("2023-02-02", fault_code="oil"), bd("2023-02-03"),
             bd("2023-02-04", fault_code="oil")])
    assert (f.fault_distinct_180, f.fault_max_repeat_180, f.fault_same_as_previous) == (2, 2, 1)
    f = one([bd("2023-02-01"), bd("2023-02-02")])  # breakdowns, but no fault written
    assert f[["fault_distinct_180", "fault_max_repeat_180", "fault_same_as_previous"]].isna().all()


def test_pm_minor_stops_age_and_calendar():
    events = [("2023-03-20 08:00", "pm", {}), bd("2023-03-25"), bd("2023-04-02"), bd("2023-03-01"),
              ("2023-04-04 10:00", "minor_stop", {}), ("2023-03-30 10:00", "minor_stop", {})]
    f = one(events, install="2021-04-10", calendar=CAL)
    assert f.bd_since_last_pm == 2 and f.pm_count_30 == 1 and f.days_since_last_pm == pytest.approx(20 + 2 / 3)
    assert (f.ms_count_7, f.ms_count_30) == (1, 2)
    assert f.machine_age_years == pytest.approx(2, abs=0.01)
    assert (f.working_days_next_7, f.working_days_next_14) == (3, 6)  # closed 13-19 April


def test_matches_a_slow_independent_count(recs):
    rec = recs["complete"]
    rows = rows_of(rec)
    sample = rows.sample(60, random_state=1)
    feats = compute_features(rec.machines, rec.events, rec.event_types_recorded, rows)
    start = rec.machines.set_index("machine_id").records_start
    for i, r in sample.iterrows():
        e = rec.events[(rec.events.machine_id == r.machine_id) & (rec.events.timestamp < r.landmark)]
        f, b = feats.loc[i], e[e.event_type == "breakdown"]
        days = (r.landmark - start[r.machine_id]).days
        assert f.days_observed == days
        if days == 0:
            continue
        for w in (30, 90, 180):
            n = (b.timestamp >= r.landmark - pd.Timedelta(days=w)).sum()
            assert f[f"bd_count_{w}"] == n and f[f"bd_rate_{w}"] == pytest.approx(n / min(w, days))
        assert f.pm_count_all == (e.event_type == "pm").sum()
        assert f.ms_count_30 == ((e.event_type == "minor_stop") & (e.timestamp >= r.landmark - pd.Timedelta(days=30))).sum()
        if len(b):
            assert f.downtime_mean_all == pytest.approx(b[b.end_time <= r.landmark].downtime_min.mean())
        recent = b[b.timestamp >= r.landmark - pd.Timedelta(days=180)]
        assert (recent.end_time <= r.landmark).all()  # none of the sampled rows has an open breakdown
        assert f.fault_max_repeat_180 == (recent.fault_code.value_counts().max() if len(recent) else 0)


# ----------------------------------------------------------------- feature sets and isolation


@pytest.mark.parametrize("source", [*PRESETS, "factory_example"])
def test_same_code_and_columns_for_every_source(recs, source):
    rec = recs[source]
    rows = rows_of(rec)
    f = compute_features(rec.machines, rec.events, rec.event_types_recorded, rows)
    assert len(f) == len(rows) > 0
    assert list(f.columns) == ["machine_id", "landmark", *FEATURE_COLUMNS, *EVIDENCE_COLUMNS]
    pd.testing.assert_frame_equal(f[["machine_id", "landmark"]], rows[["machine_id", "landmark"]])


def test_feature_sets():
    bo, nocal, full = (set(FEATURE_SETS[n]) for n in ("breakdown_only", "breakdown_only_nocal", "full"))
    assert bo - nocal == set(CALENDAR_COLUMNS) and nocal < bo < full
    for names in FEATURE_SETS.values():
        assert len(names) == len(set(names))
        assert not {"machine_id", "landmark", "event_id", "line_id", "records_end"} & set(names)
        assert not [n for n in names if n.startswith("ev_") or "true" in n]


def test_calendar_model_is_never_given_blanks():
    frame = pd.DataFrame(columns=["machine_id", "landmark", *FEATURE_COLUMNS])
    assert usable_feature_sets(False) == ("breakdown_only_nocal",)
    for name in ("breakdown_only", "full"):
        with pytest.raises(FeatureSetError, match="never the calendar model with blanks"):
            select_features(frame, name, has_calendar=False)
        assert list(select_features(frame, name, has_calendar=True)) == list(FEATURE_SETS[name])
    assert not set(select_features(frame, "breakdown_only_nocal", has_calendar=False)) & set(CALENDAR_COLUMNS)


@pytest.mark.parametrize("module", ["records", "landmarks", "features", "labels", "calendars", "build"])
def test_feature_code_cannot_reach_ground_truth(module):
    path = REBUILD / "dataset" / f"{module}.py"
    if not path.exists():
        pytest.skip(f"{module} not written yet")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not [m for m in imported if "simulator" in m or "truth" in m]
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr)}
    text = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]
    assert not [s for s in text if "ground_truth" in s or "true_" in s]
    if module == "features":
        calls = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
                 for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert not calls & {"open", "read_csv", "read_text", "read_bytes", "load_calendar", "read_records"}
