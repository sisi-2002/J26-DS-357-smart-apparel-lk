"""The staged models: rows, hand-calculated baseline, calibration, tuning and no leakage. Small SIMULATED runs."""
import json
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from dataset_helpers import PRESETS, SEED, small_runs

import comparison.run as run
from comparison.candidates import LEARNED, MODELS, load_candidates
from comparison.hazard import HazardModel, combine, stage_rows
from comparison.tuning import inner_splits, tune
from dataset.build import main as build_main
from dataset.protocol import HORIZONS, load_protocol
from dataset.tables import read_table
from dataset.truth_labels import main as truth_main

P = load_protocol()
F1 = P.folds[0]
Y = {h: f"y{h}" for h in HORIZONS}
FAST = {"prevalence": {}, "shrunk_rate": {"k": 90}, "logistic_regression": {"C": 0.01}, "random_forest": {"min_samples_leaf": 150},
        "hist_gradient_boosting": {"max_leaf_nodes": 4, "max_iter": 50}, "xgboost": {"max_depth": 2, "n_estimators": 50}}


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    runs, out = small_runs(tmp_path_factory), tmp_path_factory.mktemp("datasets")
    assert build_main(["--source", *map(str, runs.values()), "--out", str(out)]) == 0
    for r in runs.values():
        assert truth_main(["--run", str(r), "--dataset", str(out / r.name)]) == 0
    return {p: out / r.name for p, r in runs.items()}


@pytest.fixture(scope="module")
def table(datasets):
    folder = datasets["factory_like"]
    return read_table(folder / "features.csv.gz").merge(read_table(folder / "labels_recorded.csv.gz"), on=["machine_id", "landmark"])


def fitted(table, name, feature_set="breakdown_only", params=None, staged=True, fold=F1):
    m = HazardModel(name, FAST[name] if params is None else params, feature_set, staged=staged)
    m.fit(table, stage_rows(P, table, fold, "train", feature_set, Y, staged))
    return m.calibrate(table, stage_rows(P, table, fold, "calibration", feature_set, Y, staged))


# ----------------------------------------------------------------- structure


def test_combine_by_hand():
    np.testing.assert_allclose(combine(np.array([[0.2, 0.25, 0.5]])), [[0.2, 0.4, 0.7]])


@pytest.mark.parametrize("name", MODELS)
def test_probabilities_are_ordered(table, name):
    m = fitted(table, name)
    ev = table[P.block_rows(table, F1, "evaluation", "breakdown_only", 7)]
    for calibrated in (True, False):
        p = m.predict(ev, calibrated)
        assert p.shape == (len(ev), 3) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        assert (np.diff(p, axis=1) >= 0).all()


@pytest.mark.parametrize("name", MODELS)
def test_same_seed_same_predictions(table, name):
    np.testing.assert_array_equal(fitted(table, name).predict(table), fitted(table, name).predict(table))


def test_stage_rows_use_the_rule_of_the_stage_end(table):
    for feature_set in ("breakdown_only", "breakdown_only_nocal"):
        for block in ("train", "calibration"):
            rows = stage_rows(P, table, F1, block, feature_set, Y)
            for h, before in zip(HORIZONS, (None, 7, 14)):
                expected = P.block_rows(table, F1, block, feature_set, h)
                if before:
                    expected &= table[f"y{before}"] == 0
                assert rows[h].tolist() == np.flatnonzero(expected).tolist()
                closed = table.iloc[rows[h]][f"closure_{h}"].astype(bool).any()
                assert closed == (feature_set == "breakdown_only")


# ----------------------------------------------------------------- the simple baseline, by hand


def hand_rows():
    """Two training machines (type A) and forecast rows. Working days: a normal week has 6."""
    base = {"machine_type": "A", "working_days_next_7": 6.0, "working_days_next_14": 12.0, "working_days_next_30": 26.0}
    train = [
        {**base, "machine_id": "M1", "landmark": "2024-01-01", "days_observed": 93.0, "bd_count_all": 2.0},
        {**base, "machine_id": "M1", "landmark": "2024-01-08", "days_observed": 100.0, "bd_count_all": 3.0},
        {**base, "machine_id": "M2", "landmark": "2024-01-01", "days_observed": 93.0, "bd_count_all": 1.0},
        # a week with a closure: 3 working days. r = (6 + 6 + 6 + 3) / (7 * 4) = 0.75
        {**base, "machine_id": "M2", "landmark": "2024-01-08", "days_observed": 100.0, "bd_count_all": 1.0,
         "working_days_next_7": 3.0, "working_days_next_14": 9.0, "working_days_next_30": 23.0},
    ]
    ahead = [
        {**base, "machine_id": "M1", "days_observed": 150.0, "bd_count_all": 5.0},
        # closure in the whole first week and one day of the second: 0, then 5, then 14 working days
        {**base, "machine_id": "M1", "days_observed": 150.0, "bd_count_all": 5.0,
         "working_days_next_7": 0.0, "working_days_next_14": 5.0, "working_days_next_30": 19.0},
        # blank calendar, nothing observed yet, type never seen in training
        {**base, "machine_id": "M9", "machine_type": "Z", "days_observed": 0.0, "bd_count_all": np.nan,
         "working_days_next_7": np.nan, "working_days_next_14": np.nan, "working_days_next_30": np.nan},
    ]
    return pd.DataFrame(train), pd.DataFrame(ahead)


@pytest.mark.parametrize("feature_set", ["breakdown_only", "full", "breakdown_only_nocal"])
def test_shrunk_rate_by_hand(feature_set):
    train, ahead = hand_rows()
    m = HazardModel("shrunk_rate", {"k": 50}, feature_set)
    m.fit(train, {h: np.arange(4) for h in HORIZONS})
    # Type rate from each machine's last row: (3 + 1) / (100 + 100) = 0.02 per calendar day.
    # M1: (5 + 50 * 0.02) / (150 + 50) = 0.03. Unseen machine and type: 0.02.
    np.testing.assert_allclose(m.model.rate(ahead), [0.03, 0.03, 0.02])
    calendar = [[7, 7, 16]] * 3
    working = [[6 / 0.75, 6 / 0.75, 14 / 0.75], [0, 5 / 0.75, 14 / 0.75], [7, 7, 16]]  # blank row: calendar days
    exposure = calendar if feature_set == "breakdown_only_nocal" else working
    stage = 1 - np.exp(-np.array([[0.03], [0.03], [0.02]]) * np.array(exposure))
    np.testing.assert_allclose(m.model.predict(ahead), stage)
    p = m.predict(ahead, calibrated=False)
    np.testing.assert_allclose(p[:, 2], 1 - np.exp(-np.array([0.03, 0.03, 0.02]) * np.sum(exposure, axis=1)))
    if feature_set != "breakdown_only_nocal":
        assert p[1, 0] == 0  # the factory is closed all week


def test_working_share_matches_the_calendar(table):
    """r over real training rows: Mondays to Saturdays without closures, about 0.82."""
    m = HazardModel("shrunk_rate", {"k": 90}, "breakdown_only").fit(table, stage_rows(P, table, F1, "train", "breakdown_only", Y))
    train = table[P.block_rows(table, F1, "train", "breakdown_only", 7)]
    working = 0
    for t in train.landmark:
        for d in pd.date_range(t, periods=7):
            md = f"{d:%m-%d}"
            working += d.dayofweek != 6 and not ("04-13" <= md <= "04-19" or "12-24" <= md <= "12-31")
    assert m.model.working_share == pytest.approx(working / (7 * len(train))) and 0.8 < m.model.working_share < 6 / 7


def test_prevalence_is_constant_and_calibrated_to_the_calibration_block(table):
    m = fitted(table, "prevalence")
    p = m.predict(table)
    assert (p == p[0]).all()
    cal = table[P.block_rows(table, F1, "calibration", "breakdown_only", 7)]
    assert p[0, 0] == pytest.approx(cal.y7.astype(float).mean(), abs=0.005)


# ----------------------------------------------------------------- tuning and leakage


def test_inner_splits():
    (a1, q1), (a2, q2) = inner_splits(F1.train)
    assert [str(x) for x in (a1.end, q1.start, q1.end)] == ["2023-09-30", "2023-10-01", "2023-12-31"]
    assert [str(x) for x in (a2.end, q2.start, q2.end)] == ["2023-12-31", "2024-01-01", "2024-03-31"]
    weeks = pd.Series(pd.date_range("2023-01-02", "2024-03-31", freq="7D"))
    for a, q in ((a1, q1), (a2, q2)):
        assert weeks[a.mask(weeks)].max() + pd.Timedelta(days=30) <= weeks[q.mask(weeks)].min()


def test_later_blocks_never_reach_tuning_fitting_or_calibration(table):
    def changed(block):
        """Labels of this block and later handed to other rows (as triples, so they stay valid); history altered."""
        t = table.copy()
        rows = np.flatnonzero(t.landmark >= pd.Timestamp(getattr(F1, block).start))
        cols = [t.columns.get_loc(f"y{h}") for h in HORIZONS]
        t.iloc[rows, cols] = t.iloc[np.random.default_rng(0).permutation(rows), cols].to_numpy()
        t.iloc[rows, t.columns.get_loc("bd_count_all")] = 99.0
        assert not t["y7"].equals(table["y7"])
        return t

    ev = table[table.landmark >= "2024-07-01"]
    for name in ("shrunk_rate", "logistic_regression", "xgboost"):
        base = fitted(table, name)
        after_cal, after_ev = changed("calibration"), changed("evaluation")
        assert tune(name, "breakdown_only", after_cal, F1, P, Y) == tune(name, "breakdown_only", table, F1, P, Y)
        np.testing.assert_array_equal(fitted(after_cal, name).predict(ev, False), base.predict(ev, False))
        np.testing.assert_array_equal(fitted(after_ev, name).predict(ev), base.predict(ev))


def test_blank_columns_are_dropped(table):
    m = fitted(table, "logistic_regression", "full")
    used = m.model.stages[7][0]
    assert not [c for c in used if c.startswith(("pm_", "ms_")) or c == "machine_age_years"] and "fault_distinct_180" in used


# ----------------------------------------------------------------- the runner


@pytest.fixture
def small(monkeypatch):
    """The small runs have seed 7 and end in 2024, so only F1 is used. A shorter grid keeps this quick."""
    monkeypatch.setattr(run, "load_protocol", lambda: replace(P, development_seed=SEED, folds=P.folds[:1]))


def files(out):
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*.csv.gz"))}


def test_results_do_not_depend_on_workers_or_truth(datasets, tmp_path, small):
    protocol = run.load_protocol()
    jobs = [{"labels": "recorded", "preset": "poor", "feature_set": "breakdown_only", "fold": "F1", "model": m, "staged": True}
            for m in ("shrunk_rate", "logistic_regression", "hist_gradient_boosting", "xgboost")]
    alone = tmp_path / "no_truth" / datasets["poor"].name
    shutil.copytree(datasets["poor"], alone)  # no truth folder beside it
    for j in jobs:
        run.run_job(j, alone, tmp_path / "one")
    first = files(tmp_path / "one")
    assert len(first) == 4
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:  # other order, two at a time
        list(pool.map(lambda j: run.run_job(j, datasets["poor"], tmp_path / "two"), jobs[::-1]))
    assert files(tmp_path / "two") == first
    assert run.run_job(jobs[0], alone, tmp_path / "one").startswith("kept")
    record = json.loads(run.job_path(tmp_path / "one", jobs[1]).with_suffix(".json").read_text())
    assert record["protocol"] == protocol.sha256 and record["candidates"] == load_candidates()["sha256"]
    assert len(record["inner_scores"]) == 4 and record["settings"] in load_candidates()["models"]["logistic_regression"]["grid"]


def test_runner_refuses_other_seeds_and_early_cells(datasets, tmp_path):
    job = {"labels": "recorded", "preset": "poor", "feature_set": "full", "fold": "F1", "model": "prevalence", "staged": True}
    with pytest.raises(run.RunError, match="development seed"):  # the small runs have seed 7, not 42
        run.run_job(job, datasets["poor"], tmp_path)
    with pytest.raises(run.RunError, match="save its selection first"):
        run.jobs_for("cells", tmp_path)


def test_job_lists(tmp_path):
    primary = run.jobs_for("primary", tmp_path)
    assert len(primary) == 4 * (len(MODELS) + len(LEARNED))
    assert {(j["preset"], j["feature_set"], j["labels"]) for j in primary} == {("factory_like", "breakdown_only", "recorded")}
    (tmp_path / "selection.json").write_text('{"winner": "xgboost"}', encoding="utf-8")
    cells = run.jobs_for("cells", tmp_path)
    assert len(cells) == 11 * 4 * 6 and {j["labels"] for j in cells} == {"recorded"}
    diagnostic = run.jobs_for("diagnostic", tmp_path)
    assert {j["model"] for j in diagnostic} == {"xgboost"} and {j["labels"] for j in diagnostic} == {"true"}
    assert {j["preset"] for j in diagnostic} == set(PRESETS)
