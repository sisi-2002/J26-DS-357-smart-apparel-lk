import numpy as np
import pandas as pd
import pytest
from conftest import SMALL, V1_PATH

from simulator.config import load_config
from simulator.engine import simulate_truth
from simulator.failure import ModeTable, apply_repairs, draw_breakdowns, hazard_increment
from simulator.minor_stops import minor_stop_rate


@pytest.fixture(scope="module")
def cfg():
    return load_config(V1_PATH, SMALL)


@pytest.fixture(scope="module")
def hist(cfg):
    return simulate_truth(cfg, 11, keep_state=True)


def one_mode_table(shape, eta, n=1):
    return ModeTable(keys=("A",), shape=np.array([shape]), eta=np.full((n, 1), eta),
                     available=np.ones((n, 1), bool), fault_code=np.full((n, 1), "A", object), component=("a",))


# ------------------------------------------------------------------ hazard

@pytest.mark.parametrize("shape", [1.0, 1.5, 2.3])
@pytest.mark.parametrize("v0", [0.0, 37.0, 900.0])
def test_hazard_increment_matches_numerical_integral(shape, v0):
    eta, hours, scale = 1500.0, 9.5, 1.7
    modes = one_mode_table(shape, eta)
    got = hazard_increment(np.array([[v0]]), np.array([hours]), modes, np.array([scale]))[0, 0]
    s = np.linspace(v0, v0 + hours, 200_001)
    h = (shape / eta) * (s / eta) ** (shape - 1)
    expected = scale * np.sum((h[1:] + h[:-1]) / 2 * np.diff(s))
    assert got == pytest.approx(expected, rel=1e-6)


def test_hazard_increment_positive_right_after_part_replacement():
    """With k > 1 the start-of-day hazard at v = 0 is 0, but a day of use still carries risk."""
    modes = one_mode_table(1.5, 1500.0)
    assert hazard_increment(np.array([[0.0]]), np.array([9.0]), modes, np.array([1.0]))[0, 0] > 0


def test_constant_hazard_when_shape_is_one():
    modes = one_mode_table(1.0, 2000.0, n=3)
    dh = hazard_increment(np.array([[0.0], [500.0], [5000.0]]), np.full(3, 8.0), modes, np.ones(3))
    assert np.allclose(dh, 8.0 / 2000.0)


def test_no_hazard_for_missing_mode_or_idle_day():
    modes = ModeTable(keys=("A", "B"), shape=np.array([1.5, 1.5]), eta=np.array([[1000.0, np.nan]] * 2),
                      available=np.array([[True, False]] * 2), fault_code=np.full((2, 2), None, object),
                      component=("a", "b"))
    dh = hazard_increment(np.full((2, 2), 100.0), np.array([9.0, 0.0]), modes, np.ones(2))
    assert dh[0, 0] > 0 and dh[0, 1] == 0 and (dh[1] == 0).all()


# ------------------------------------------------------------------ breakdown draw and repairs

def test_breakdown_probability_and_mode_choice():
    rng = np.random.default_rng(0)
    n = 200_000
    dh = np.tile([0.1, 0.3, 0.0, 0.2], (n, 1))
    failed, mode = draw_breakdowns(dh, rng.random(n), rng.random(n))
    assert failed.mean() == pytest.approx(1 - np.exp(-0.6), abs=0.005)
    shares = np.bincount(mode[failed], minlength=4) / failed.sum()
    assert shares == pytest.approx([1 / 6, 3 / 6, 0.0, 2 / 6], abs=0.006)
    assert (mode[~failed] == -1).all()


def test_zero_hazard_never_fails():
    failed, mode = draw_breakdowns(np.zeros((5, 3)), np.zeros(5), np.full(5, 0.5))
    assert not failed.any() and (mode == -1).all()


def test_repair_effects(cfg):
    p = cfg.repair
    v = np.full((4, 2), 1000.0)
    failed = np.array([True, True, True, False])
    mode = np.array([0, 0, 1, -1])
    u_part = np.array([0.0, 0.99, 0.99, 0.0])  # machine 0: part replaced
    u_poor = np.array([0.0, 0.99, 0.0, 0.0])  # machine 2: poor adjustment
    part, poor = apply_repairs(v, failed, mode, u_part, u_poor, p)
    assert part.tolist() == [True, False, False, False]
    assert poor.tolist() == [False, False, True, False]  # part replacement is never "poor"
    assert v[0].tolist() == [0.0, 1000.0]
    assert v[1].tolist() == [pytest.approx(1000 * (1 - p.rho_adjust)), 1000.0]
    assert v[2].tolist() == [1000.0, pytest.approx(1000 * (1 - p.rho_poor))]
    assert v[3].tolist() == [1000.0, 1000.0]


# ------------------------------------------------------------------ minor-stop rate

def test_gamma_zero_rate_ignores_wear(cfg):
    from dataclasses import replace
    from simulator.failure import build_mode_table
    from simulator.fleet import build_fleet
    from simulator.rng import make_streams
    from simulator.sim_calendar import build_calendar

    fleet = build_fleet(cfg.fleet, build_calendar(cfg.calendar), make_streams(1)["fleet"])
    modes = build_mode_table(cfg.failure, fleet)
    hours = np.full(fleet.n, 9.0)
    worn, fresh = np.full((fleet.n, len(modes.keys)), 2000.0), np.zeros((fleet.n, len(modes.keys)))
    flat = replace(cfg.minor_stops, gamma=0.0)
    assert np.allclose(minor_stop_rate(worn, hours, modes, flat), minor_stop_rate(fresh, hours, modes, flat))
    assert (minor_stop_rate(worn, hours, modes, cfg.minor_stops) > minor_stop_rate(fresh, hours, modes, cfg.minor_stops)).all()


# ------------------------------------------------------------------ engine

def test_deterministic(cfg, hist):
    again = simulate_truth(cfg, 11)
    pd.testing.assert_frame_equal(hist.events, again.events)
    assert not simulate_truth(cfg, 12).events.equals(hist.events)


def test_events_inside_emitted_period_and_shift(hist):
    ev, cal = hist.events, hist.calendar
    assert ev["timestamp"].min() >= pd.Timestamp(cal.emitted_start)
    assert ev["timestamp"].max() < pd.Timestamp(cal.emitted_end) + pd.Timedelta(days=1)
    tod = (ev["timestamp"] - ev["timestamp"].dt.normalize()) / pd.Timedelta(hours=1)
    assert tod.min() >= 7.5 and tod.max() < 18.5
    assert (ev["end_time"] >= ev["timestamp"]).all()
    assert (ev["data_source"] == "simulated").all()
    assert ev["event_id"].is_unique


def test_no_events_on_non_working_days(hist):
    cal = hist.calendar
    day_idx = (hist.events["timestamp"].dt.normalize() - pd.Timestamp(cal.burn_in_start)).dt.days.to_numpy()
    assert cal.is_working[day_idx].all()


def test_at_most_one_breakdown_per_machine_day(hist):
    b = hist.events[hist.events.event_type == "breakdown"]
    assert b.groupby([b.machine_id, b.timestamp.dt.date]).size().max() == 1


def test_breakdown_modes_exist_for_machine_type(hist):
    b = hist.events[hist.events.event_type == "breakdown"]
    types = dict(zip(hist.fleet.machine_id, hist.fleet.machine_type))
    allowed = hist.config.failure.type_modes
    assert all(m in allowed[types[mid]] for mid, m in zip(b.machine_id, b["mode"]))
    lock = b[b.machine_id.map(types) == "lockstitch"]
    assert not lock["mode"].isin(["KNIFE", "LOOPER_PLAY"]).any()
    assert set(lock["fault_code"]) <= {"NEEDLE", "HOOK_TIMING", "TENSION", "FEED", "LUBRICATION", "MOTOR_ELECTRICAL"}


def test_breakdown_fields(hist):
    b = hist.events[hist.events.event_type == "breakdown"]
    assert np.allclose(b.downtime_min, b.waiting_min + b.repair_min, atol=0.011)
    assert b.part_replaced.notna().all() and not (b.part_replaced & b.poor_repair).any()
    elapsed = (b.end_time - b.timestamp).dt.total_seconds() / 60
    assert (elapsed - b.downtime_min).abs().max() <= 1 / 60 + 1e-9


def test_pm_reduces_all_modes(hist):
    """For machines with a PM and no breakdown that day: v_next = (1 - rho_pm) v + hours."""
    cal, fleet, modes, pm = hist.calendar, hist.fleet, hist.modes, hist.pm
    rho = hist.config.repair.rho_pm
    b = hist.events[hist.events.event_type == "breakdown"]
    bd = set(zip(b.machine_id, (b.timestamp.dt.normalize() - pd.Timestamp(cal.burn_in_start)).dt.days))
    rows, days = np.nonzero(pm.done[:, : cal.n_days - 1])
    checked = 0
    for i, d in zip(rows, days):
        if d < 1 or (fleet.machine_id[i], d) in bd or not (cal.emitted_start_idx <= d <= cal.emitted_end_idx):
            continue
        hours = fleet.hours_per_day[i] if cal.is_working[d] else 0.0
        expect = (1 - rho) * hist.v_start[d, i] + hours * modes.available[i]
        np.testing.assert_allclose(hist.v_start[d + 1, i], expect, rtol=1e-5)
        checked += 1
    assert checked > 50


def test_pm_schedule_compliance_and_gaps(cfg):
    big = load_config(V1_PATH)
    h = simulate_truth(big, 5)
    pm = h.pm
    assert pm.n_on_time / pm.n_planned == pytest.approx(0.85, abs=0.015)
    assert pm.n_delayed / pm.n_planned == pytest.approx(0.10, abs=0.015)
    assert pm.n_skipped / pm.n_planned == pytest.approx(0.05, abs=0.01)
    pos = np.cumsum(h.calendar.is_working) - 1  # working-day position of each day
    for i in range(0, h.fleet.n, 37):
        gaps = np.diff(pos[np.flatnonzero(pm.done[i])])
        assert gaps.min() >= 30 - 10 and gaps.max() <= 3 * 30 + 10
        assert np.median(gaps) == 30


def test_pm_schedule_independent_of_hazards(cfg, hist):
    hot = load_config(V1_PATH, {**SMALL, **{f"failure.modes.{k}.eta_hours": 300.0
                                            for k in ("NEEDLE", "TIMING", "TENSION", "FEED", "LUBRICATION", "MOTOR_ELECTRICAL")}})
    h2 = simulate_truth(hot, 11)
    assert np.array_equal(h2.pm.done, hist.pm.done)
    pms = lambda e: e[e.event_type == "pm"][["machine_id", "timestamp", "downtime_min"]].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(pms(h2.events), pms(hist.events))
    assert (h2.events.event_type == "breakdown").sum() > 2 * (hist.events.event_type == "breakdown").sum()


def test_gamma_changes_only_minor_stops(hist):
    flat = simulate_truth(load_config(V1_PATH, {**SMALL, "minor_stops.gamma": 0.0}), 11)
    cols = ["machine_id", "timestamp", "end_time", "fault_code", "mode", "downtime_min"]
    for kind in ("breakdown", "pm"):
        a = hist.events[hist.events.event_type == kind][cols].reset_index(drop=True)
        b = flat.events[flat.events.event_type == kind][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)
    assert (flat.events.event_type == "minor_stop").sum() < (hist.events.event_type == "minor_stop").sum()


def test_burnin_check(hist):
    bc = hist.burnin_check
    assert set(bc.checkpoint) == {"burn_in_start", "burn_in_end", "first_quarter_end"}
    assert len(bc) == 3 * len(hist.modes.keys)
    assert np.isfinite(bc.mean_v_over_eta).all()
    assert (bc[bc.checkpoint == "burn_in_start"].mean_v_over_eta == 0).all()
    assert (bc[bc.checkpoint == "burn_in_end"].mean_v_over_eta > 0).all()


def test_full_size_runtime():
    import time
    t0 = time.perf_counter()
    simulate_truth(load_config(V1_PATH), 42)
    assert time.perf_counter() - t0 < 30
