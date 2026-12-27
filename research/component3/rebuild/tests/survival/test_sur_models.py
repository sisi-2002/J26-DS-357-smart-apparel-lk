"""The candidates on small SIMULATED runs and made-up data, and the proportional-hazards check."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from dataset_helpers import SEED, small_runs
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

import survival.models as models
from comparison.hazard import HazardModel, stage_rows
from dataset.build import main as build_main
from dataset.calendars import load_calendar
from dataset.protocol import HORIZONS, load_protocol
from dataset.tables import read_table
from survival.curves import DAYS
from survival.hazards_check import proportional_hazards
from survival.metrics import happened, ibs
from survival.models import SurvivalModel, fitting_rows, stages_of, tune
from survival.outcome import check_against_labels, cut, fold_outcome, recorded

P = replace(load_protocol(), development_seed=SEED, folds=load_protocol().folds[:1])
F1, SET = P.folds[0], "breakdown_only"
CALENDAR = load_calendar(P.simulated_calendar)
FAST = {"kaplan_meier": {}, "shrunk_rate": {"k": 180}, "cox": {"alpha": 100}, "cox_per_stage": {"alpha": 100}, "random_survival_forest": {"min_samples_leaf": 50}}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    run, out = small_runs(tmp_path_factory)["factory_like"], tmp_path_factory.mktemp("datasets")
    assert build_main(["--source", str(run), "--out", str(out)]) == 0
    table = read_table(out / run.name / "features.csv.gz").merge(read_table(out / run.name / "labels_recorded.csv.gz"), on=["machine_id", "landmark"])
    records, breakdowns = recorded(run, out / run.name)
    ends = records.machines.set_index(records.machines["machine_id"].astype(str))["records_end"]
    full = fold_outcome(table, F1, breakdowns, ends)
    return table, full, breakdowns, ends


@pytest.fixture(autouse=True)
def small_forest(monkeypatch):
    real = models.load_rules()
    m = {**real["models"], "random_survival_forest": {**real["models"]["random_survival_forest"], "fixed": {
        "n_estimators": 10, "max_features": "sqrt", "max_samples": 0.25, "levels": 64}}}
    monkeypatch.setattr(models, "load_rules", lambda: {**real, "models": m})


def fitted(name, table, full):
    outcome = cut(full)
    m = SurvivalModel(name, FAST[name], SET, CALENDAR)
    m.fit(table, fitting_rows(P, table, F1, SET), outcome, stages_of(P, table, F1, "train", SET))
    return m.calibrate(table, stages_of(P, table, F1, "calibration", SET))


def evaluation(table):
    return table[P.block_rows(table, F1, "evaluation", SET, 30)]


def test_outcome_reproduces_the_labels(world):
    table, full, breakdowns, ends = world
    check_against_labels(table, full)
    wrong = full.copy()
    i = wrong.index[wrong["event"].fillna(False).astype(bool) & (wrong["time"] == 6).fillna(False)][0]  # day 7 is a Sunday
    wrong.loc[i, "time"] = 8
    with pytest.raises(Exception, match="does not reproduce y7"):
        check_against_labels(table, wrong)


@pytest.mark.parametrize("name", list(FAST))
def test_curves_are_proper_and_calibrated_at_the_stage_ends(world, name):
    table, full, *_ = world
    m, ev = fitted(name, table, full), evaluation(table)
    for s in (m.predict(ev), m.predict(ev, calibrated=False)):
        assert s.shape == (len(ev), 30) and s.max() <= 1 and s.min() >= 0
        assert (np.diff(np.column_stack([np.ones(len(s)), s]), axis=1) <= 1e-12).all()
    np.testing.assert_allclose(1 - m.predict(ev)[:, [6, 13, 29]], m.wrapper.predict(ev), atol=1e-12)
    np.testing.assert_array_equal(m.predict(ev), fitted(name, table, full).predict(ev))


def test_shrunk_curve_is_the_phase_6a_model_and_flat_on_closed_days(world):
    table, full, *_ = world
    old = HazardModel("shrunk_rate", {"k": 180}, SET)
    old.fit(table, stage_rows(P, table, F1, "train", SET, models.LABELS)).calibrate(table, stage_rows(P, table, F1, "calibration", SET, models.LABELS))
    ev = evaluation(table)
    s = fitted("shrunk_rate", table, full).predict(ev)
    np.testing.assert_allclose(1 - s[:, [6, 13, 29]], old.predict(ev), atol=1e-9)
    np.testing.assert_allclose(s[:, 6], s[:, 5])  # day 7 is a Sunday
    assert (s[:, 5] < s[:, 4]).all()


def test_later_blocks_never_reach_tuning_fitting_or_calibration(world):
    table, full, breakdowns, ends = world
    changed = breakdowns[breakdowns["day"] < pd.Timestamp(F1.evaluation.start)]
    other = fold_outcome(table, F1, changed, ends)
    spoiled = table.copy()
    late = (spoiled["landmark"] >= pd.Timestamp(F1.evaluation.start)).to_numpy()
    spoiled.loc[late, ["bd_count_all", "bd_rate_all"]] = 99.0
    spoiled.loc[late, ["y7", "y14", "y30"]] = 1
    ev = evaluation(table)
    for name in ("cox", "random_survival_forest"):
        assert tune(name, SET, table, F1, P, cut(full)) == tune(name, SET, spoiled, F1, P, cut(other))
    for name in FAST:
        np.testing.assert_array_equal(fitted(name, table, full).predict(ev), fitted(name, spoiled, other).predict(ev))
    # The training quarter used for tuning does matter.
    train = cut(full)
    train.loc[F1.train.mask(table["landmark"]), ["time", "event"]] = [5, True]
    assert tune("cox", SET, table, F1, P, train) != tune("cox", SET, table, F1, P, cut(full))


def test_kaplan_meier_of_a_type_is_the_training_share(world):
    table, full, *_ = world
    o, rows = cut(full), fitting_rows(P, table, F1, SET)
    m = SurvivalModel("kaplan_meier", {}, SET).fit(table, rows, o)
    ev, train = evaluation(table), table.iloc[rows]
    kind = ev["machine_type"].iloc[0]
    share = happened(o["time"].iloc[rows].astype(int), o["event"].iloc[rows].astype(bool))[(train["machine_type"] == kind).to_numpy()].mean(axis=0)
    np.testing.assert_allclose(1 - m.predict(ev.iloc[[0]], calibrated=False)[0], share)
    unseen = ev.iloc[[0]].assign(machine_type="new")
    np.testing.assert_allclose(m.predict(unseen, calibrated=False)[0], m.model.everyone)


# ----------------------------------------------------------------- hazards check


def cox_data(seed, machines=250, weeks=6, change=0.0, shared=0.4):
    """Daily hazard 0.04 exp(0.6 x1 + change * x1 * (log day - 2)), plus a machine effect; x2 does nothing."""
    r = np.random.default_rng(seed)
    m = np.repeat(np.arange(machines), weeks)
    x = np.column_stack([np.repeat(r.normal(size=machines), weeks) * 0.8 + 0.6 * r.normal(size=len(m)), r.normal(size=len(m))])
    hazard = 0.04 * np.exp(0.6 * x[:, [0]] + change * x[:, [0]] * (np.log(DAYS) - 2) + np.repeat(r.normal(0, shared, machines), weeks)[:, None])
    broke = r.random((len(m), 30)) < 1 - np.exp(-hazard)
    event = broke.any(axis=1)
    return x, np.where(event, broke.argmax(axis=1) + 1, 30), event, m


def check(seed, **kw):
    x, time, event, m = cox_data(seed, **kw)
    beta = CoxPHSurvivalAnalysis(alpha=1, ties="efron").fit(x, Surv.from_arrays(event, time)).coef_
    return beta, proportional_hazards(x, ["x1", "x2"], time, event, beta, m).set_index("feature")


def test_check_has_the_right_error_rate():
    p = np.array([check(s, machines=120, weeks=4, shared=0.0)[1]["p_value"].to_numpy() for s in range(300)])
    assert (np.abs((p < 0.05).mean(axis=0) - 0.05) < 0.035).all()  # 300 tries: standard error 0.013


def test_check_finds_a_planted_change_and_cox_the_planted_effect():
    beta, _ = check(1, machines=2000, shared=0.0)
    np.testing.assert_allclose(beta, [0.6, 0.0], atol=0.05)
    t = check(2, change=-0.4)[1]
    assert t.at["x1", "p_adjusted"] < 0.001 and t.at["x1", "z"] < 0 and t.at["overall risk score", "p_adjusted"] < 0.001
    assert t.at["x2", "p_value"] > 0.01


def test_per_stage_cox_wins_only_when_the_effect_changes():
    for change, better in ((-0.8, True), (0.0, False)):
        x, time, event, _ = cox_data(5, machines=1500, change=change, shared=0.0)
        d = pd.DataFrame({"machine_type": "a", "days_observed": x[:, 0], "bd_count_all": x[:, 1]})
        half = len(d) // 2
        score = {}
        for kind in (models._Cox, models._CoxPerStage):
            m = kind(["machine_type", "days_observed", "bd_count_all"], alpha=1)
            m.fit(d[:half], time[:half], event[:half])
            score[kind.__name__] = ibs(m.predict(d[half:]), time[half:], event[half:])
        gain = score["_Cox"] - score["_CoxPerStage"]
        assert (gain > 0.001) == better, (change, score)
