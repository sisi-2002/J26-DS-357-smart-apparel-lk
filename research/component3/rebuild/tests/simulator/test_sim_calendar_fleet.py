from datetime import date

import numpy as np
import pytest
from conftest import V1_PATH

from simulator.config import load_config
from simulator.fleet import build_fleet, criticality_for
from simulator.rng import STREAM_NAMES, make_streams, recording_stream_names, true_stream_names
from simulator.sim_calendar import build_calendar


@pytest.fixture(scope="module")
def cfg():
    return load_config(V1_PATH)


@pytest.fixture(scope="module")
def cal(cfg):
    return build_calendar(cfg.calendar)


# ------------------------------------------------------------------ streams

def test_streams_are_reproducible_and_independent():
    a, b = make_streams(7), make_streams(7)
    for name in STREAM_NAMES:
        assert np.array_equal(a[name].random(5), b[name].random(5))
    c = make_streams(7)
    c["minor_count"].random(1000)  # heavy use of one stream ...
    d = make_streams(7)
    assert np.array_equal(c["failure_draw"].random(5), d["failure_draw"].random(5))  # ... leaves others alone
    assert not np.array_equal(make_streams(8)["fleet"].random(5), make_streams(7)["fleet"].random(5))


def test_true_and_recording_streams_partition_names():
    assert set(true_stream_names()) | set(recording_stream_names()) == set(STREAM_NAMES)
    assert not set(true_stream_names()) & set(recording_stream_names())
    assert all(n.startswith("rec_") for n in recording_stream_names())


@pytest.mark.parametrize("bad", [-1, 1.5, "1", True])
def test_bad_seed_rejected(bad):
    with pytest.raises(ValueError):
        make_streams(bad)


# ------------------------------------------------------------------ calendar

def test_calendar_span(cal):
    assert cal.burn_in_start == date(2022, 1, 1)
    assert cal.emitted_start == date(2023, 1, 1)
    assert cal.emitted_end == date(2025, 12, 31)
    assert cal.sim_end == date(2026, 1, 30)
    assert cal.dates[cal.emitted_start_idx] == np.datetime64("2023-01-01")
    assert cal.dates[cal.emitted_end_idx] == np.datetime64("2025-12-31")
    assert cal.dates[cal.quarter_end_idx] == np.datetime64("2023-04-01")
    assert cal.n_days == (date(2026, 1, 30) - date(2022, 1, 1)).days + 1


def test_sundays_and_shutdowns_are_off(cal):
    weekday = (cal.dates.astype("datetime64[D]").astype(int) + 3) % 7  # 1970-01-01 was a Thursday (3)
    assert not cal.is_working[weekday == 6].any()
    for d in ["2023-04-13", "2023-04-19", "2024-12-24", "2025-12-31"]:
        assert not cal.is_working[cal.index_of(date.fromisoformat(d))]
    assert cal.is_working[cal.index_of(date(2023, 4, 20))]  # Thursday after shutdown
    assert cal.is_working[cal.index_of(date(2023, 4, 22))]  # Saturday is a working day


def test_shift_window(cal):
    assert cal.shift_start_hours == 7.5
    w = cal.window_hours(np.array([7.0, 9.0, 10.0, 11.0]))
    assert w.tolist() == [9.0, 9.0, 10.0, 11.0]  # ends 16:30 at minimum, 18:30 at most


# ------------------------------------------------------------------ fleet

def test_fleet_shape_and_bounds(cfg, cal):
    fleet = build_fleet(cfg.fleet, cal, make_streams(1)["fleet"])
    assert fleet.n == 300
    assert fleet.machine_id[0] == "SIM-0001" and len(set(fleet.machine_id)) == 300
    assert np.bincount(fleet.line_index).tolist() == [30] * 10
    assert set(fleet.line_id) == {f"L{i:02d}" for i in range(1, 11)}
    assert fleet.hours_per_day.min() >= 7 and fleet.hours_per_day.max() <= 11
    assert fleet.age_years.min() >= 0 and fleet.age_years.max() <= 12
    assert (fleet.frailty > 0).all()
    shares = {t: (fleet.machine_type == t).mean() for t in cfg.fleet.type_mix}
    for t, p in cfg.fleet.type_mix.items():
        assert abs(shares[t] - p) < 0.08, (t, shares[t])


def test_install_date_is_start_minus_age(cfg, cal):
    fleet = build_fleet(cfg.fleet, cal, make_streams(2)["fleet"])
    days = (np.datetime64("2023-01-01") - fleet.install_date).astype(int)
    assert np.all(np.abs(days - fleet.age_years * 365.25) <= 0.5)


def test_fleet_reproducible(cfg, cal):
    a = build_fleet(cfg.fleet, cal, make_streams(3)["fleet"])
    b = build_fleet(cfg.fleet, cal, make_streams(3)["fleet"])
    assert np.array_equal(a.machine_type, b.machine_type) and np.array_equal(a.frailty, b.frailty)


def test_criticality_rules(cfg):
    types = np.array(["lockstitch", "lockstitch", "overlock", "overlock", "flatlock", "lockstitch", "overlock"],
                     dtype=object)
    lines = np.array([0, 0, 0, 0, 0, 1, 1])
    crit = criticality_for(types, lines, cfg.fleet).tolist()
    assert crit == [
        "low",  # lockstitch, two on line 0
        "low",
        "medium",  # overlock, two on line 0
        "medium",
        "high",  # flatlock is always high
        "high",  # only lockstitch on line 1
        "high",  # only overlock on line 1 (uniqueness beats medium)
    ]
