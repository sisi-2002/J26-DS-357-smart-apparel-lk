"""Outcome, curves, gaps and metrics, by hand and against scikit-survival."""
import numpy as np
import pandas as pd
import pytest
from sksurv.metrics import concordance_index_censored, integrated_brier_score
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv

from dataset.protocol import load_protocol
from survival.curves import DAYS, corrected, kaplan_meier, median_day, stage_risks, through
from survival.metrics import c_index_draws, happened, ibs, ibs_difference, pair_counts, risk_score
from survival.outcome import cut, fold_outcome, gaps, time_to_next
from survival.plan import SurvivalError, load_rules

T = pd.Timestamp


def days(*pairs):
    return pd.DataFrame([(m, T(d)) for m, d in pairs], columns=["machine_id", "day"])


# ----------------------------------------------------------------- outcome


def test_time_to_next_by_hand():
    rows = pd.DataFrame({"machine_id": list("AABCD"), "landmark": [T("2024-07-01"), T("2024-07-08"), *[T("2024-07-01")] * 3]})
    b = days(("A", "2024-06-30"), ("A", "2024-07-01"), ("B", "2024-07-30"), ("C", "2024-08-20"))
    out = time_to_next(rows, b, pd.Series([T("2024-08-10")] * 5))
    assert out["time"].tolist() == [1, 34, 30, 41, 41] and out["event"].tolist() == [True, False, True, False, False]
    short = cut(out)
    assert short["time"].tolist() == [1, 30, 30, 30, 30] and short["event"].tolist() == [True, False, True, False, False]
    with pytest.raises(SurvivalError, match="ends before"):
        time_to_next(rows, b, pd.Series([T("2024-07-05")] * 5))


def test_nothing_after_the_block_or_record_end_is_read():
    fold = load_protocol().folds[3]  # evaluation 2025-04-01 to 2025-06-30, the last development day
    table = pd.DataFrame({"machine_id": ["A", "B", "A", "A"], "landmark": pd.to_datetime(["2025-05-26", "2025-05-26", "2025-01-06", "2025-06-09"])})
    ends = pd.Series({"A": T("2025-12-31"), "B": T("2025-06-26")})
    b = days(("A", "2025-07-01"), ("A", "2025-04-02"), ("B", "2025-07-01"))
    out = fold_outcome(table, fold, b, ends)
    assert out["time"].tolist()[:3] == [36, 32, 85] and not out["event"][:3].any()
    assert out["time"].isna().tolist() == [False, False, False, True]  # fewer than 30 days left: in no block
    none = fold_outcome(table, fold, b.iloc[:0], ends)
    pd.testing.assert_frame_equal(out, none)


def test_gaps_by_hand():
    machines = pd.DataFrame({"machine_id": ["A", "B", "C"], "machine_type": ["x", "x", "y"],
                             "records_end": pd.to_datetime(["2025-12-31", "2025-03-01", "2025-12-31"])})
    b = days(("A", "2025-06-20"), ("A", "2025-01-01"), ("A", "2025-01-01"), ("A", "2025-07-01"), ("B", "2025-02-01"))
    g = gaps(b, machines, load_rules()["gaps"]["events_before"])
    assert g["gap"].tolist() == [0, 170, 10, 28] and g["event"].tolist() == [True, True, False, False]
    assert set(g["machine_id"]) == {"A", "B"}  # C has no breakdown, so no gap


# ----------------------------------------------------------------- curves


def test_kaplan_meier_equals_scikit_survival_and_repeated_rows():
    r = np.random.default_rng(0)
    time, event = r.integers(1, 40, 300), r.random(300) < 0.6
    x, s = kaplan_meier_estimator(event, time)
    mine = kaplan_meier(time, event, 45)
    np.testing.assert_allclose(mine, [s[np.searchsorted(x, d, side="right") - 1] if d >= x[0] else 1 for d in range(1, 46)])
    w = r.integers(0, 3, (4, 300))
    for row, got in zip(w, kaplan_meier(time, event, 45, weights=w)):
        np.testing.assert_allclose(got, kaplan_meier(np.repeat(time, row), np.repeat(event, row), 45))
    zero = kaplan_meier(np.array([0, 0, 3, 5]), np.array([True, True, True, False]), 6, first=0)
    np.testing.assert_allclose(zero, [0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25])


def test_through_hits_the_knots_and_keeps_the_shape():
    r = np.random.default_rng(1)
    s = np.exp(-np.cumsum(r.random((50, 30)) * 0.05, axis=1))
    s[0, 7:14] = s[0, 6]  # no risk at all in the second stage
    p = np.sort(r.uniform(0.05, 0.9, (50, 3)), axis=1)
    out = through(s, p)
    np.testing.assert_allclose(1 - out[:, [6, 13, 29]], p)
    assert (np.diff(np.column_stack([np.ones(50), out]), axis=1) <= 1e-15).all()
    steps = -np.diff(np.log(out[0, 6:14]))
    np.testing.assert_allclose(steps, steps[0])  # spread evenly
    own = 1 - s[:, [6, 13, 29]]
    np.testing.assert_allclose(through(s, own), s)  # its own risks change nothing
    np.testing.assert_allclose(1 - np.cumprod(1 - stage_risks(s), axis=1), own)


def test_median_and_correction():
    s = np.tile(np.linspace(0.99, 0.70, 30), (3, 1))
    s[1, 11:], s[2, 29] = 0.5, 0.499
    assert median_day(s).tolist() == [0, 12, 30]
    np.testing.assert_allclose(1 - corrected(np.array([[0.8]]), 0.9), 1 - 0.8 ** (1 / 0.9))


# ----------------------------------------------------------------- metrics


def panel(seed=2, n=240):
    r = np.random.default_rng(seed)
    rate = r.gamma(2, 0.02, 40)[np.arange(n) % 40]
    time = np.ceil(r.exponential(1 / rate)).astype(int)
    d = pd.DataFrame({"machine_id": [f"M{i % 40:02d}" for i in range(n)], "landmark": pd.date_range("2024-07-01", periods=6, freq="7D").repeat(40),
                      "time": np.minimum(time, 30), "event": time <= 30})
    s = np.exp(-rate[:, None] * r.uniform(0.5, 2, (n, 1)) * DAYS)
    return d, s, np.exp(-0.04 * np.tile(DAYS, (n, 1)))


def test_ibs_and_c_index_equal_scikit_survival():
    d, s, _ = panel()
    longer = Surv.from_arrays(d["event"], np.where(d["event"], d["time"], 60))
    days = DAYS.astype(float)
    keep = days >= d["time"].min()
    from sksurv.metrics import brier_score
    direct = ((1 - s - happened(d["time"], d["event"])) ** 2).mean(axis=0)
    np.testing.assert_allclose(direct[keep], brier_score(longer, longer, s[:, keep], days[keep])[1])
    assert ibs(s, d["time"], d["event"]) == pytest.approx(direct.mean())
    trapezoid = np.trapezoid(direct[keep], days[keep]) / (days[-1] - days[keep][0])
    assert integrated_brier_score(longer, longer, s[:, keep], days[keep]) == pytest.approx(trapezoid)
    d["score"] = risk_score(s)
    c = c_index_draws([d], ["score"], draws=2, seed=0, same_week=False)["score"][0]
    assert c == pytest.approx(concordance_index_censored(d["event"], d["time"], d["score"])[0])
    weekly = [pair_counts(g["score"].to_numpy(), g["time"], g["event"], np.arange(len(g)), len(g)) for _, g in d.groupby("landmark")]
    by_week = sum(a.sum() for a, _ in weekly) / sum(b.sum() for _, b in weekly)
    assert c_index_draws([d], ["score"], draws=2, seed=0, same_week=True)["score"][0] == pytest.approx(by_week)


def test_draws_equal_repeating_the_machines():
    from comparison.metrics import machine_draws
    d, s, flat = panel()
    d["score"] = risk_score(s)
    names = np.unique(d["machine_id"])
    w = machine_draws(names, 5, 3)
    c = c_index_draws([d], ["score"], draws=5, seed=3, same_week=False)["score"][1:]
    for row, got in zip(w, c):
        i = np.repeat(np.arange(len(d)), row[np.searchsorted(names, d["machine_id"])])
        assert got == pytest.approx(concordance_index_censored(d["event"].to_numpy()[i], d["time"].to_numpy()[i], d["score"].to_numpy()[i])[0])
    diff = ibs_difference([d, d], [s, s], [flat, flat], draws=200, seed=3)
    assert diff["difference"] == pytest.approx(ibs(s, d["time"], d["event"]) - ibs(flat, d["time"], d["event"]))
    assert diff["low"] < diff["difference"] < diff["high"]


def test_early_censoring_is_refused():
    with pytest.raises(ValueError, match="before day 30"):
        happened(np.array([12]), np.array([False]))
