"""The evidence test and the ranking intervals, on made-up data."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from comparison.metrics import machine_draws, top10, weighted_ap
from reliability.evidence import clustered_covariance, design, evidence_test, fit_logit, holm, verdict
from reliability.plan import load_plan
from reliability.ranking import preset_minus_complete, ranking_verdict, top10_interval, weighted_top10


def panel(seed, machines=250, weeks=9, c=0.0, d=0.0, shared=0.3):
    """Weekly rows whose outcomes are correlated within a machine; c and d are planted effects."""
    r = np.random.default_rng(seed)
    m = np.repeat(np.arange(machines), weeks)
    lp = np.repeat(r.normal(-0.5, 0.5, machines), weeks) + r.normal(0, 0.1, len(m))
    e = np.repeat(r.normal(0, 1, machines), weeks)
    y = r.random(len(m)) < expit(lp + c * e + d * e * lp + np.repeat(r.normal(0, shared, machines), weeks))
    return expit(lp), y.astype(float), e, m


def test_no_effect_is_rejected_about_one_time_in_twenty():
    p = np.array([evidence_test(*panel(s))["p_value"] for s in range(400)])
    assert 0.025 <= (p < 0.05).mean() <= 0.085


def test_a_planted_effect_is_found():
    t = evidence_test(*panel(1, c=0.4), draws=50, seed=1)
    assert t["p_value"] < 0.001 and t["c"] == pytest.approx(0.4, abs=0.12)
    assert verdict(t["p_value"], t["effect"], t["effect_p95"], load_plan()["B_evidence"]) == "evidence matters"
    t = evidence_test(*panel(2, d=0.5))
    assert t["p_value"] < 0.001 and t["slope_high_evidence"] > t["slope_low_evidence"]


def test_clustered_errors_agree_with_resampling_machines():
    p, y, e, m = panel(3, shared=1.0)
    _, x = design(p, e)
    b = fit_logit(x, y)
    se = np.sqrt(np.diag(clustered_covariance(x, y, b, m)))
    boot = [fit_logit(x, y, w[m].astype(float), b) for w in machine_draws(np.arange(250), 400, 0)]
    np.testing.assert_allclose(se, np.std(boot, axis=0), rtol=0.2)
    p1 = expit(x @ b)
    naive = np.sqrt(np.diag(np.linalg.inv((x * (p1 * (1 - p1))[:, None]).T @ x)))
    assert se[2] > 1.3 * naive[2]  # ignoring the machines would overstate the certainty


def test_fit_logit_reaches_the_maximum():
    p, y, e, _ = panel(4)
    _, x = design(p, e)
    b = fit_logit(x, y)
    np.testing.assert_allclose(x.T @ (y - expit(x @ b)), 0, atol=1e-4)


def test_holm_by_hand():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(holm([0.5, 0.9]), [1.0, 1.0])


def test_verdicts():
    r = load_plan()["B_evidence"]
    assert verdict(0.01, 0.03, 0.05, r) == "evidence matters"
    assert verdict(0.01, 0.005, 0.01, r) == "no material effect"  # significant but tiny
    assert verdict(0.30, 0.015, 0.03, r) == "unclear"


# ----------------------------------------------------------------- ranking


def test_weighted_top10_equals_repeating_machines():
    r = np.random.default_rng(0)
    y, p, date = r.integers(0, 2, 120).astype(float), r.integers(0, 15, 120) / 15, np.repeat([1, 2, 3], 40)
    w = r.integers(0, 4, (6, 120))
    expected = [top10(y[i], p[i], date[i])["top10_hits"] for i in (np.repeat(np.arange(120), x) for x in w)]
    np.testing.assert_allclose(weighted_top10(y, p, date, w), expected)


def block(seed):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"machine_id": np.repeat([f"M{i:02d}" for i in range(40)], 5), "landmark": np.tile(pd.date_range("2024-07-01", periods=5, freq="7D"), 40)})
    for h in (7, 14, 30):
        d[f"b{h}"] = np.repeat(r.random(40), 5)
        d[f"y{h}"] = (r.random(200) < d[f"b{h}"]).astype(int)
        d[f"a{h}"] = d[f"b{h}"] * 0.7  # the same order, but too low
    return d


def test_same_order_but_too_low_reads_as_ranking_survives():
    blocks = [block(1), block(2)]
    t = preset_minus_complete(blocks, draws=100, seed=0)
    m = t[t.horizon == "mean"].set_index("metric")
    assert m.loc[["average_precision", "top10_hits"], ["difference", "low", "high"]].abs().to_numpy().max() < 1e-12
    assert m.at["bias", "difference"] == pytest.approx(np.mean([(d[f"a{h}"] - d[f"b{h}"]).mean() for d in blocks for h in (7, 14, 30)]))
    direct = np.mean([weighted_ap(d[f"y{h}"].to_numpy(float), d[f"b{h}"].to_numpy(), np.ones((1, 200)))[0] for d in blocks for h in (7, 14, 30)])
    assert m.at["average_precision", "complete"] == pytest.approx(direct)
    v = ranking_verdict(t, load_plan()["D_ranking_vs_probability"])
    assert v["wording"] == "ranking survives, probabilities do not"


def test_seed_check_is_the_same_interval_under_another_seed():
    r = np.random.default_rng(3)
    blocks = [pd.DataFrame({"machine_id": [f"M{i % 40:02d}" for i in range(160)], "landmark": np.repeat(pd.date_range("2024-07-01", periods=4, freq="7D"), 40),
                            **{f"y{h}": r.integers(0, 2, 160) for h in (7, 14, 30)}, **{f"{s}{h}": r.random(160).round(1) for s in "ab" for h in (7, 14, 30)}})]
    t = preset_minus_complete(blocks, draws=200, seed=5).query("metric == 'top10_hits' and horizon == 'mean'").iloc[0]
    assert top10_interval(blocks, draws=200, seed=5) == pytest.approx((t.low, t.high))
    assert top10_interval(blocks, draws=200, seed=6) != pytest.approx((t.low, t.high))


def test_a_narrow_miss_is_not_called_survival():
    rules = load_plan()["D_ranking_vs_probability"]

    def table(ap_low, ap_high):
        rows = {"average_precision": (ap_low, ap_high), "top10_hits": (-0.2, 0.2), "brier": (0.01, 0.02), "bias": (-0.1, -0.08)}
        return pd.DataFrame([{"metric": k, "horizon": "mean", "difference": (a + b) / 2, "low": a, "high": b} for k, (a, b) in rows.items()])

    assert ranking_verdict(table(-0.019, 0.001), rules)["wording"].startswith("ranking survives")
    assert ranking_verdict(table(-0.0201, 0.001), rules)["wording"] == "ranking falls slightly, probabilities are damaged"
    assert ranking_verdict(table(-0.05, -0.03), rules)["wording"] == "ranking falls, probabilities are damaged"
