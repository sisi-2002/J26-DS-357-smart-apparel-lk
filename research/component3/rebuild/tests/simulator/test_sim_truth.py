from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import SMALL, V1_PATH

from simulator.config import HORIZONS_DAYS, load_config
from simulator.engine import simulate_truth
from simulator.truth import calibration_check, compute_true_risk, realised_outcomes


@pytest.fixture(scope="module")
def small():
    h = simulate_truth(load_config(V1_PATH, SMALL), 31, keep_state=True)
    return h, compute_true_risk(h)


@pytest.fixture(scope="module")
def full():
    h = simulate_truth(load_config(V1_PATH), 42, keep_state=True)
    return h, compute_true_risk(h)


def test_one_row_per_machine_and_emitted_day(small):
    h, risk = small
    n_days = (h.calendar.emitted_end - h.calendar.emitted_start).days + 1
    assert len(risk) == h.fleet.n * n_days
    assert not risk.duplicated(["machine_id", "date"]).any()
    assert risk.date.min() == pd.Timestamp(h.calendar.emitted_start)
    assert risk.date.max() == pd.Timestamp(h.calendar.emitted_end)
    assert list(risk.columns) == ["machine_id", "date", "p7_true", "p14_true", "p30_true"]


def test_bounds_and_ordering(full):
    _, risk = full
    p = risk[["p7_true", "p14_true", "p30_true"]].to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert (p[:, 0] <= p[:, 1]).all() and (p[:, 1] <= p[:, 2]).all()


def test_exact_on_breakdown_free_windows(small):
    """Where no breakdown happened, the realised daily hazards give the same probability."""
    h, risk = small
    cal = h.calendar
    c = np.vstack([np.zeros((1, h.fleet.n)), np.cumsum(h.hazard_total, axis=0)])
    t = np.arange(cal.emitted_start_idx, cal.emitted_end_idx + 1)
    for hz in HORIZONS_DAYS:
        p_realised = -np.expm1(-(c[t + hz] - c[t])).T.reshape(-1)
        free = ~realised_outcomes(h, hz).T.reshape(-1)
        assert free.sum() > 1000
        np.testing.assert_allclose(risk[f"p{hz}_true"].to_numpy()[free], p_realised[free], rtol=1e-12, atol=1e-13)


def test_zero_risk_over_a_full_shutdown_week(small):
    h, risk = small
    # 24-30 Dec 2023 is all shutdown (24-31 Dec is off every year).
    row = risk[risk.date == pd.Timestamp(date(2023, 12, 24))]
    assert (row.p7_true == 0).all()
    assert (row.p14_true > 0).all()  # reaches working days in January


def test_requires_daily_state():
    h = simulate_truth(load_config(V1_PATH, SMALL), 31)
    with pytest.raises(ValueError, match="keep_state"):
        compute_true_risk(h)


def test_monte_carlo_calibration(full):
    """SIMULATOR_SPEC §8: realised breakdown frequency matches p_true in every decile bin."""
    h, risk = full
    chk = calibration_check(h, risk)
    assert set(chk.horizon_days) == set(HORIZONS_DAYS)
    assert (chk.groupby("horizon_days").size() == 11).all()  # 10 deciles + "all"
    bad = chk[~chk.ok]
    assert bad.empty, bad.to_string()


def test_calibration_check_detects_miscalibration(full):
    h, risk = full
    skewed = risk.copy()
    skewed["p7_true"] = np.clip(skewed.p7_true * 1.3, 0, 1)
    chk = calibration_check(h, skewed)
    assert not chk[(chk.horizon_days == 7)].ok.all()


def test_expected_counts_match_realised(full):
    h, _ = full
    bd = (h.events.event_type == "breakdown").sum()
    ms = (h.events.event_type == "minor_stop").sum()
    assert h.expected_breakdowns.sum() == pytest.approx(bd, rel=0.03)
    assert h.expected_minor_stops.sum() == pytest.approx(ms, rel=0.01)
    expected_hours = (h.calendar.is_working[h.calendar.emitted_start_idx: h.calendar.emitted_end_idx + 1].sum()
                      * h.fleet.hours_per_day)
    np.testing.assert_allclose(h.operating_hours, expected_hours)
