"""Ranges and correction, on made-up data where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

from comparison.hazard import HazardModel, combine
from comparison.metrics import machine_draws
from dataset.protocol import HORIZONS
from reliability.correction import audit_window, correct, logged_share, repeated_audits
from reliability.plan import load_plan, mean_interval
from reliability.ranges import LEVELS, coverage, likelihood_k, passes, rate_quantile, risk_ranges

RULES, BOOT = load_plan()["A_ranges"], {"draws": 200, "seed": 1}
TYPE_RATE = {"A": 0.03, "B": 0.05}


class Same:
    """A calibrator that changes nothing."""

    def predict_proba(self, x):
        p = 1 / (1 + np.exp(-x[:, 0]))
        return np.column_stack([1 - p, p])


def world(k, n=3000, seed=0, thin=1.0):
    """Machines that really follow the model: rate ~ Gamma(k * type_rate, k), breakdowns ~ Poisson(rate * days)."""
    r = np.random.default_rng(seed)
    kind = r.choice(["A", "B"], n)
    base = pd.Series(kind).map(TYPE_RATE).to_numpy()
    rate = r.gamma(k * base, 1 / k)
    days = r.integers(5, 900, n).astype(float)
    d = pd.DataFrame({"machine_id": [f"M{i:05d}" for i in range(n)], "landmark": pd.Timestamp("2024-07-01"), "machine_type": kind,
                      "days_observed": days, "bd_count_all": r.poisson(thin * rate * days).astype(float),
                      "working_days_next_7": 6.0, "working_days_next_14": 12.0, "working_days_next_30": 26.0})
    for h in HORIZONS:
        d[f"p{h}_true"] = 1 - np.exp(-rate * h)
    return d


def model(k, scale=1.0):
    m = HazardModel("shrunk_rate", {"k": k}, "breakdown_only_nocal")  # calendar days: exposure 7, 7, 16
    m.model.type_rate, m.model.overall = {t: v * scale for t, v in TYPE_RATE.items()}, 0.04 * scale
    m.model.calendar, m.model.working_share = False, None
    m.calibrators, m.calibration = [Same()] * 3, {str(h): {"slope": 1.0} for h in HORIZONS}
    return m


def test_gamma_mean_is_the_shrunk_rate_and_quantiles_bracket_it():
    d, m = world(180, 50), model(180)
    grid = np.column_stack([rate_quantile(m, d, q) for q in (np.arange(2000) + 0.5) / 2000])
    np.testing.assert_allclose(grid.mean(axis=1), m.model.rate(d), rtol=2e-3)
    assert (rate_quantile(m, d, 0.1) < m.model.rate(d)).all() and (rate_quantile(m, d, 0.9) > m.model.rate(d)).all()


def test_ranges_are_right_when_the_model_is_true():
    d, m = world(180), model(180)
    t = coverage(d, risk_ranges(m, d), RULES, BOOT)
    assert passes(t) and (t[t.days == "all"].coverage - t[t.days == "all"].level).abs().max() < 0.02
    assert set(t.days) == {"all", "0-90", "91-180", "181-365", "366-730", "over 730"}
    assert t[t.days == "all"].rows.eq(len(d)).all() and t[(t.days != "all") & (t.level == 0.8) & (t.horizon == 7)].rows.sum() == len(d)


def test_too_narrow_ranges_fail():
    d, m = world(60), model(3000)
    assert not passes(coverage(d, risk_ranges(m, d), RULES, BOOT))


def test_ranges_stay_ordered_nested_and_narrow_with_history():
    d, m = world(180, 400), model(180)
    r = risk_ranges(m, d)
    for level in LEVELS:
        for end in r[level]:
            assert (np.diff(end, axis=1) >= 0).all()
    assert (r[0.9][0] <= r[0.8][0]).all() and (r[0.9][1] >= r[0.8][1]).all()
    same = d.iloc[[0] * 3].assign(days_observed=[30.0, 300.0, 900.0], bd_count_all=[1.0, 10.0, 30.0])
    low, high = risk_ranges(m, same)[0.8]
    assert (np.diff((high - low)[:, 0]) < 0).all()


def test_negative_slope_is_refused():
    m = model(180)
    m.calibration["14"]["slope"] = -0.1
    with pytest.raises(ValueError, match="slope"):
        risk_ranges(m, world(180, 5))


def test_full_closure_week_counts_as_covered():
    d, m = world(180, 300), model(180)
    d["p7_true"] = 0.0
    r = {v: (np.full((300, 3), 5e-7), np.full((300, 3), 6e-7)) for v in LEVELS}
    t = coverage(d, r, RULES, BOOT)
    assert t[(t.horizon == 7) & (t.days == "all")].coverage.eq(1).all()


@pytest.mark.parametrize("k", [60, 400])
def test_likelihood_finds_k(k):
    found = likelihood_k(model(180), world(k, 6000), (10, 100000))
    assert found["k"] == pytest.approx(k, rel=0.2) and not found["at_limit"]


def test_likelihood_reports_its_limit():
    d = world(180, 500)
    d["bd_count_all"] = np.round(d.machine_type.map(TYPE_RATE) * d.days_observed)  # no difference between machines at all
    assert likelihood_k(model(180), d, (10, 100000))["at_limit"]


def test_mean_interval_resamples_machines():
    names = np.array(["A", "B", "C"])
    w = machine_draws(names, 500, 0)
    v, m = np.array([1.0, 1, 0, 0, 1]), np.array(["A", "A", "B", "B", "C"])
    boot = [v[np.concatenate([np.flatnonzero(m == x) for x, n in zip(names, c) for _ in range(n)])].mean() for c in w]
    np.testing.assert_allclose(mean_interval(v, m, w, names), [0.6, *np.quantile(boot, [0.025, 0.975])])


# ----------------------------------------------------------------- correction


def test_correct_by_hand():
    assert correct(0.36, 0.5) == pytest.approx(1 - 0.64 ** 2)
    p = np.random.default_rng(0).random((50, 3))
    np.testing.assert_allclose(correct(p, 1.0), p)
    ordered = combine(p)
    assert (np.diff(correct(ordered, 0.7), axis=1) >= 0).all() and (correct(p, 0.7) > p).all()
    for bad in (0, 1.2):
        with pytest.raises(ValueError):
            correct(p, bad)


def test_correction_recovers_the_truth_when_misses_are_random():
    rate, c = np.array([0.01, 0.03, 0.08]), 0.7
    np.testing.assert_allclose(correct(1 - np.exp(-c * rate * 14), c), 1 - np.exp(-rate * 14))
    d = world(180, 8000, thin=c)  # only a share c is written down, at random
    recorded = model(180 / c, scale=c)  # the same Gamma for the recorded rate c * rate
    plain = risk_ranges(recorded, d)
    fixed = {v: tuple(correct(x, c) for x in ends) for v, ends in plain.items()}
    assert not passes(coverage(d, plain, RULES, BOOT)) and passes(coverage(d, fixed, RULES, BOOT))


def books():
    return pd.DataFrame({"machine_id": ["A", "A", "B", "B", "C"], "logged": [True, False, True, True, False],
                         "day": pd.to_datetime(["2024-06-16", "2024-06-17", "2024-06-30", "2024-07-01", "2024-01-01"])})


def test_logged_share_and_audit_window():
    a, b = audit_window("2024-07-01", 2)
    assert (str(a.date()), str(b.date())) == ("2024-06-17", "2024-06-30")
    assert logged_share(books(), a, b) == (0.5, 2)  # the day before, and the first evaluation day, are left out
    assert logged_share(books(), a, b, ["B"]) == (1.0, 1)
    assert logged_share(books(), "2023-01-01", "2023-02-01") == (1.0, 0)
    assert logged_share(books(), "2024-01-01", "2024-01-01") == (1.0, 1)


def test_repeated_audits_stay_before_the_first_evaluation_block():
    r = np.random.default_rng(0)
    days = pd.date_range("2023-01-01", "2024-12-31")
    b = pd.DataFrame({"machine_id": r.choice([f"M{i}" for i in range(80)], 5000), "day": r.choice(days, 5000), "logged": r.random(5000) < 0.7})
    m = pd.DataFrame({"machine_id": [f"M{i}" for i in range(80)], "records_start": pd.Timestamp("2023-01-01"),
                      "records_end": pd.Timestamp("2025-12-31")})
    m.loc[:9, "records_start"] = pd.Timestamp("2025-01-01")  # never under record during an audit
    args = dict(repeats=200, first="2023-01-01", before="2024-07-01", seed=42)
    floor, some = repeated_audits(b, m, 4, size=None, **args), repeated_audits(b, m, 4, size=50, **args)
    for t in (floor, some):
        assert t.start.min() >= pd.Timestamp("2023-01-01") and t.end.max() < pd.Timestamp("2024-07-01")
        assert ((t.end - t.start).dt.days == 27).all() and abs(t.c.mean() - 0.7) < 0.03
    assert some.machines.eq(50).all() and some.c.std() > floor.c.std()
    pd.testing.assert_frame_equal(some, repeated_audits(b, m, 4, size=50, **args))
