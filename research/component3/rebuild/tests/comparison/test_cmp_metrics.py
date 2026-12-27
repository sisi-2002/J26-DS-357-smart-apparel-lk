"""Scores and the machine bootstrap, against hand calculations and scikit-learn."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from comparison.metrics import ece, machine_draws, ordering_violations, paired_bootstrap, scores, top10, weighted_ap


def test_ece_by_hand():
    # Bin 0.1-0.2: mean p 0.15, half positive; bin 0.9-1.0: p 1.0 (upper edge stays in the last bin), both positive.
    y, p = np.array([0, 1, 1, 1.0]), np.array([0.1, 0.2 - 1e-12, 1.0, 1.0])
    assert ece(y, p) == pytest.approx(0.5 * 0.35)


def test_top10_shares_places_between_equal_scores():
    y = np.array([1, 0, 1, 0, 0.0])
    p = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    out = top10(y, p, np.zeros(5), k=2)  # one sure place (positive) + one place shared by three rows with one positive
    assert out["top10_hits"] == pytest.approx(1 + 1 / 3)
    assert out["top10_capture"] == pytest.approx((1 + 1 / 3) / 2) and out["top10_max_capture"] == 1
    constant = top10(np.r_[np.ones(30), np.zeros(70)], np.full(100, 0.3), np.zeros(100))
    assert constant["top10_hits"] == pytest.approx(3) and constant["top10_max_capture"] == pytest.approx(10 / 30)


def test_top10_is_per_date():
    y, p = np.array([1, 0, 0, 1.0]), np.array([0.2, 0.1, 0.9, 0.8])
    assert top10(y, p, np.array([1, 1, 2, 2]), k=1)["top10_hits"] == pytest.approx(0.5)


def test_ordering_violations():
    assert ordering_violations(np.array([[0.1, 0.2, 0.3], [0.2, 0.2, 0.2], [0.3, 0.2, 0.4], [0.1, 0.5, 0.4]])) == 2


def test_weighted_ap_equals_sklearn():
    r = np.random.default_rng(1)
    y, p, w = r.integers(0, 2, 200).astype(float), r.integers(0, 20, 200) / 20, r.integers(0, 4, (5, 200))
    expected = [average_precision_score(y, p, sample_weight=x) for x in w]
    np.testing.assert_allclose(weighted_ap(y, p, w), expected)


def frame(seed, machines=30, weeks=6):
    r = np.random.default_rng(seed)
    n = machines * weeks
    d = pd.DataFrame({"machine_id": np.repeat([f"M{i:02d}" for i in range(machines)], weeks)})
    for h in (7, 14, 30):
        d[f"y{h}"], d[f"a{h}"], d[f"b{h}"] = r.integers(0, 2, n), r.random(n), r.random(n)
    return d


@pytest.mark.parametrize("metric", ["brier", "average_precision"])
def test_paired_bootstrap_resamples_whole_machines_across_folds(metric):
    blocks = [frame(1), frame(2).iloc[:120]]  # the second fold lacks some machines
    out = paired_bootstrap(blocks, "a{}", "b{}", "y{}", draws=40, seed=3, metric=metric)
    names = np.unique(blocks[0].machine_id)
    counts = machine_draws(names, 40, 3)
    assert (counts.sum(axis=1) == 30).all()

    def difference(c):
        parts = []
        for d in blocks:
            e = d.loc[d.index.repeat(c[np.searchsorted(names, d.machine_id)])]
            for h in (7, 14, 30):
                s = [scores(e[f"y{h}"], e[f"{m}{h}"], np.zeros(len(e)), e.machine_id)[metric] for m in "ab"]
                parts.append(s[0] - s[1])
        return np.mean(parts)

    boot = [difference(c) for c in counts]
    assert out["difference"] == pytest.approx(difference(np.ones(30, dtype=int)))
    np.testing.assert_allclose([out["low"], out["high"]], np.quantile(boot, [0.025, 0.975]))
