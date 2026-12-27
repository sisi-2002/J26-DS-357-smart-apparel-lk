"""The gap check: floor, best score and the declared stop rule."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from comparison.candidates import load_candidates
from comparison.gap import gap_table
from dataset.protocol import load_protocol

P = load_protocol()
RULES = load_candidates()["gap_check"]
ONE = replace(P, folds=P.folds[:1])


def table(spread, n=400, seed=0):
    r = np.random.default_rng(seed)
    weeks = pd.date_range("2024-04-01", "2024-08-31", freq="7D")
    d = pd.DataFrame({"machine_id": np.repeat([f"M{i:03d}" for i in range(n)], len(weeks)), "landmark": np.tile(weeks, n)})
    level = np.repeat(np.linspace(-spread, spread, n), len(weeks))
    for h, base in ((7, 0.2), (14, 0.35), (30, 0.6)):
        d[f"p{h}_true"] = base + level
        d[f"y{h}_true"] = pd.array(r.random(len(d)) < d[f"p{h}_true"], dtype="Int8")
        d[f"eligible_{h}"], d[f"closure_{h}"] = True, d.landmark == pd.Timestamp("2024-07-01")
    return d


def test_gap_matches_direct_calculation():
    d = table(0.15)
    t, s = gap_table(d, ONE, RULES)
    cal = d[(d.landmark >= "2024-04-01") & (d.landmark <= "2024-06-01")]
    ev = d[(d.landmark >= "2024-07-01") & (d.landmark <= "2024-09-01")]
    c = cal.y7_true.mean()
    row = t[t.horizon == 7].iloc[0]
    y = ev.y7_true.astype(float)
    assert row.constant == pytest.approx(c) and row.rows == len(ev)
    assert row.gap == pytest.approx(((c - y) ** 2).mean() - ((ev.p7_true - y) ** 2).mean())
    assert row.expected_gap == pytest.approx(((c - ev.p7_true) ** 2).mean())
    assert row.rows_no_closure == len(ev) - 400
    assert s["realised_gap"]["difference"] == pytest.approx(t.gap.mean())
    assert not s["stop"] and s["flagged_horizons"] == []


def test_stop_rule():
    _, s = gap_table(table(0.03), ONE, RULES)  # true risk hardly differs between machines
    assert s["mean_expected_gap"] < 0.005 and s["stop"] and s["flagged_horizons"] == [7, 14, 30]
