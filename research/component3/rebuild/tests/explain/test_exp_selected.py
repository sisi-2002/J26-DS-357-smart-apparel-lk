"""Exact contributions of the selected model, and the sentences, on hand-made rows."""
import re
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from comparison.hazard import HazardModel
from dataset.protocol import HORIZONS
from explain.plan import GROUPS, load_rules
from explain.shapley import AVERAGE_TYPE, as_comparison, average_breakdowns, own_share, shapley, stage_log_odds
from explain.wording import ABOUT, Facts, driver, explain, level

RULES = load_rules()
NORMAL = RULES["part1_selected"]["comparison_machine"]["calendar"]
TYPE, RECORD, CALENDAR = range(3)


def model(k=180.0, slopes=(0.9, 1.1, 1.0)):
    m = HazardModel("shrunk_rate", {"k": k}, "breakdown_only")
    r = m.model
    r.type_rate, r.overall, r.calendar, r.working_share = {"overlock": 0.045, "lockstitch": 0.022}, 0.03, True, 0.83
    from comparison.hazard import _LogOdds
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator
    rng = np.random.default_rng(0)
    m.calibrators, m.calibration = [], {}
    for h, s in zip(HORIZONS, slopes):  # calibrators with roughly the wanted slopes
        x = rng.normal(-1, 1, (4000, 1))
        c = CalibratedClassifierCV(FrozenEstimator(_LogOdds().fit()), method="sigmoid").fit(x, rng.random(4000) < 1 / (1 + np.exp(-s * x[:, 0])))
        f = c.calibrated_classifiers_[0].calibrators[0]
        m.calibrators.append(c)
        m.calibration[str(h)] = {"slope": -float(f.a_), "intercept": -float(f.b_)}
    return m


def rows(*items):
    """(type, breakdowns, days, working days 7 / 14 / 30)"""
    d = pd.DataFrame([(t, float(n) if n is not None else np.nan, float(o), *map(float, w)) for t, n, o, w in items],
                     columns=["machine_type", "bd_count_all", "days_observed", *(f"working_days_next_{h}" for h in HORIZONS)])
    return d


OPEN = (6, 12, 26)
CASES = rows(("overlock", 40, 700, OPEN), ("lockstitch", 3, 700, OPEN), ("overlock", None, 0, OPEN), ("unknown", 9, 120, OPEN),
             ("overlock", 5, 120, (0, 6, 20)), ("unknown", None, 0, OPEN), ("lockstitch", 5, 60, (1, 7, 21)))


def test_adds_up_and_matches_all_orders():
    m = model()
    base, phi = shapley(m, CASES, NORMAL)
    np.testing.assert_allclose(base + phi.sum(axis=2), m.predict(CASES), atol=1e-12)
    np.testing.assert_allclose(base, np.tile(base[:1], (len(CASES), 1)), atol=1e-12)  # one comparison forecast for every machine
    slow = np.zeros_like(phi)  # the definition: average over the 6 orders of adding the groups
    for order in permutations(range(3)):
        have, before = frozenset(), base
        for i in order:
            have |= {GROUPS[i]}
            now = m.predict(as_comparison(m, CASES, have, NORMAL))
            slow[..., i] += (now - before) / 6
            before = now
    np.testing.assert_allclose(phi, slow, atol=1e-12)


def test_zero_where_nothing_is_known_or_normal():
    _, phi = shapley(model(), CASES, NORMAL)
    assert np.abs(phi[[2, 5], :, RECORD]).max() < 1e-12  # no records
    assert np.abs(phi[[3, 5], :, TYPE]).max() < 1e-12  # unknown type
    assert np.abs(phi[[0, 1, 2, 3, 5], :, CALENDAR]).max() < 1e-12  # normal week
    assert (phi[4, :, CALENDAR] < 0).all() and phi[0, 0, RECORD] > 0 > phi[1, 0, RECORD]


def test_split_follows_the_model_weights():
    """On the rate itself the split is own share x (own rate - average) and (1 - own share) x (type rate - average)."""
    m = model()
    _, phi = shapley(m, CASES, NORMAL, lambda model_, f: np.tile(model_.model.rate(f)[:, None], (1, 3)))
    days, w, average = CASES["days_observed"], own_share(m, CASES), m.model.overall
    own = (CASES["bd_count_all"].fillna(0) - average_breakdowns(m, CASES)) / days.where(days > 0, 1)
    np.testing.assert_allclose(phi[:, 0, RECORD], w * own, atol=1e-15)
    np.testing.assert_allclose(phi[:, 0, TYPE], (1 - w) * (CASES["machine_type"].map(m.model.type_rate).fillna(average) - average), atol=1e-15)
    # the plan's example: 700 days, k = 180, own rate and type rate both 50% above average
    one = rows(("overlock", 0.045 * 700, 700, OPEN))
    _, phi = shapley(m, one, NORMAL, lambda model_, f: np.tile(model_.model.rate(f)[:, None], (1, 3)))
    assert phi[0, 0, RECORD] / phi[0, 0].sum() == pytest.approx(700 / 880)


def test_closed_week_and_log_odds():
    m = model()
    base, phi = shapley(m, CASES, NORMAL)
    assert m.predict(CASES)[4, 0] < 1e-3 and phi[4, 0, CALENDAR] < 0
    assert phi[4, 0].argmin() == CALENDAR
    p = m.predict(CASES)
    np.testing.assert_allclose(1 / (1 + np.exp(-stage_log_odds(m, CASES)[:, 0])), p[:, 0], atol=1e-9)
    b, f = shapley(m, CASES, NORMAL, stage_log_odds)
    np.testing.assert_allclose(b + f.sum(axis=2), stage_log_odds(m, CASES), atol=1e-9)


def test_a_type_with_the_reserved_name_is_refused():
    m = model()
    m.model.type_rate[AVERAGE_TYPE] = 0.1
    with pytest.raises(RuntimeError, match="used as a machine type"):
        shapley(m, CASES, NORMAL)


# --------------------------------------------------------------------------- sentences


def facts(**change):
    base = dict(horizon=30, risk=0.70, comparison=0.60, contributions={"type": 0.02, "record": 0.08, "calendar": 0.0}, machine_type="overlock",
                type_known=True, days_observed=400, breakdowns=18, average_breakdowns=11.6, own_share=0.69, working_days=26, normal_working_days=26)
    return Facts(**{**base, **change})


def test_high_and_low():
    assert explain(facts()) == ("Higher than average for the next 30 days; main risk driver: its own record, "
                                "18 recorded breakdowns in 400 days (about 12 is average).")
    low = facts(risk=0.45, contributions={"type": -0.03, "record": -0.12, "calendar": 0.0}, breakdowns=1)
    assert explain(low) == ("Lower than average for the next 30 days; main risk driver: its own record, "
                            "1 recorded breakdown in 400 days (about 12 is average).")
    none = facts(risk=0.45, contributions={"type": -0.03, "record": -0.12, "calendar": 0.0}, breakdowns=0, average_breakdowns=0.6)
    assert "no recorded breakdowns in 400 days (less than 1 is average)" in explain(none)


def test_little_history():
    text = explain(facts(days_observed=60, breakdowns=5, average_breakdowns=1.7, own_share=0.25))
    assert text.endswith("(about 2 is average). Only 60 days of records, so the average for its type still counts for more than its own record.")
    assert "Only 1 day of records, so" in explain(facts(days_observed=1, breakdowns=1, average_breakdowns=0.03, own_share=1 / 181))
    assert "counts for more" not in explain(facts(own_share=0.5))  # exactly half is not less than half


def test_new_machine_and_unknown_type():
    new = facts(days_observed=0, breakdowns=0, average_breakdowns=0.0, own_share=0.0, contributions={"type": 0.10, "record": 0.0, "calendar": 0.0})
    assert explain(new) == ("Higher than average for the next 30 days; main risk driver: its machine type (overlock), with more breakdowns than average. "
                            "There are no records yet, so this is based on the average for its type.")
    both = facts(risk=0.60, days_observed=0, breakdowns=0, average_breakdowns=0.0, own_share=0.0, type_known=False,
                 contributions={"type": 0.0, "record": 0.0, "calendar": 0.0})
    assert explain(both) == ("About average for the next 30 days. There are no records yet and its type is not known to the model, "
                             "so this is based on the average of all machines.")
    assert "Its type is not known to the model" in explain(facts(type_known=False))
    assert explain(facts(type_known=False, days_observed=60, own_share=0.25)).endswith(
        "Only 60 days of records and its type is not known to the model, so the average of all machines still counts for more than its own record.")


def test_closure_week():
    closed = facts(horizon=7, risk=0.0, comparison=0.21, contributions={"type": 0.01, "record": 0.03, "calendar": -0.25}, working_days=0, normal_working_days=6)
    assert explain(closed) == ("Lower than average for the next 7 days; main risk driver: no planned working days in the next 7 days (6 is normal).")
    one = facts(horizon=7, risk=0.05, comparison=0.21, contributions={"type": 0.01, "record": 0.03, "calendar": -0.20}, working_days=1, normal_working_days=6)
    assert "only 1 planned working day in the next 7 days" in explain(one)


def test_same_rounded_number_gets_a_decimal():
    text = explain(facts(breakdowns=12, average_breakdowns=11.6))
    assert "12 recorded breakdowns in 400 days (about 11.6 is average)" in text


def test_about_average_names_no_driver_and_limits_come_from_the_rules():
    f = facts(risk=0.61, breakdowns=12)
    assert level(f) == "about" and driver(f) is None and "driver" not in explain(f)
    assert explain(f) == "About average for the next 30 days, with 12 recorded breakdowns in 400 days (about 12 is average)."
    assert ABOUT == RULES["part4_wording"]["about_average_within"]


def test_no_banned_word_and_at_most_two_sentences():
    rng = np.random.default_rng(3)
    for _ in range(3000):
        c = dict(zip(GROUPS, rng.normal(0, 0.05, 3)))
        days = int(rng.integers(0, 900))
        w = int(rng.integers(0, 27))
        f = facts(risk=0.6 + sum(c.values()), contributions=c, days_observed=days, breakdowns=int(rng.integers(0, 30)) if days else 0,
                  average_breakdowns=days * 0.03, own_share=days / (days + 180), type_known=bool(rng.random() < 0.8), working_days=w)
        text = explain(f)
        assert not re.search("|".join(RULES["part4_wording"]["banned"]), text, re.I)
        assert len(re.findall(r"\.(?:\s|$)", text)) <= RULES["part4_wording"]["max_sentences"] and text.endswith(".")
        if driver(f):
            assert np.sign(c[driver(f)]) == np.sign(f.risk - f.comparison)
