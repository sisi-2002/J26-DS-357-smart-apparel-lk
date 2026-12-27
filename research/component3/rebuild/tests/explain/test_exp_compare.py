"""SHAP groups, permutation, refits and the truth check, on a small SIMULATED run and hand-made cases."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from dataset_helpers import SEED, small_runs
from xgboost import DMatrix

import comparison.run as crun
from comparison.hazard import HazardModel, _log_odds
from dataset.build import main as build_main
from dataset.features import FEATURE_SETS
from dataset.protocol import HORIZONS, load_protocol
from dataset.truth_labels import TruthError, hidden_quality
from explain.compare import (contributions, importance, largest, orders, permutation_importance, record_above_type, redrawn, refit_importance,
                             training_rows)
from explain.learned import between_groups, group_of, group_shap, raw_name, shap_values, stage_parts
from explain.plan import GROUPS, MODELS, fit_model
from explain.truth_check import days_group, judged, pair_share, size_slope, verdict

FSET = "breakdown_only"
SETTINGS = {"shrunk_rate": {"k": 180}, "logistic_regression": {"C": 0.01}, "xgboost": {"max_depth": 3, "n_estimators": 50}}
SMALL = replace(load_protocol(), development_seed=SEED, folds=load_protocol().folds[:1])
FOLD = SMALL.folds[0]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    source, out = small_runs(tmp_path_factory)["factory_like"], tmp_path_factory.mktemp("datasets")
    assert build_main(["--source", str(source), "--out", str(out)]) == 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(crun, "load_protocol", lambda: SMALL)
        crun.load_table.cache_clear()
        table, _ = crun.load_table(out / source.name, False)
        crun.load_table.cache_clear()
    rows = table[SMALL.block_rows(table, FOLD, "evaluation", FSET, 30)].reset_index(drop=True)
    models = {m: fit_model(SMALL, table, FOLD, m, SETTINGS[m], FSET) for m in MODELS}
    training = {h: table.iloc[i] for h, i in training_rows(SMALL, table, FOLD, FSET).items()}
    return source, table, rows, models, training


def test_every_feature_has_one_group(world):
    groups = [group_of(c) for c in FEATURE_SETS[FSET]]
    assert groups.count("type") == 1 and groups.count("calendar") == 3 and set(groups) == set(GROUPS)
    assert raw_name("type__machine_type_overlock", ["wait_last"]) == "machine_type"
    assert raw_name("numbers__missingindicator_wait_last", ["wait_last"]) == "wait_last"
    with pytest.raises(ValueError, match="no feature behind"):
        raw_name("numbers__something", ["wait_last"])
    columns, prepare, _, names = stage_parts(world[3]["logistic_regression"], 7)
    assert len(names) == len(prepare.get_feature_names_out()) and set(names) <= set(columns)


@pytest.mark.parametrize("name", ["logistic_regression", "xgboost"])
def test_shap_adds_up_to_the_stage_log_odds(world, name):
    _, _, rows, models, training = world
    m = models[name]
    raw = _log_odds(m.model.predict(rows))
    phi, details = group_shap(m, rows, training)
    for k, h in enumerate(HORIZONS):
        v, average, names = shap_values(m, rows, h, training[h])
        np.testing.assert_allclose(v.sum(axis=1) + average, raw[:, k], atol=1e-4)
        slope = m.calibration[str(h)]["slope"]
        np.testing.assert_allclose(phi[:, k].sum(axis=1), slope * v.sum(axis=1), atol=1e-9)
        columns, prepare, estimator, _ = stage_parts(m, h)
        x = np.asarray(prepare.transform(rows[columns]), dtype=float)
        if name == "xgboost":
            np.testing.assert_allclose(v, estimator.get_booster().predict(DMatrix(x), pred_contribs=True)[:, :-1], atol=1e-5)
        else:
            mean = np.asarray(prepare.transform(training[h][columns])).mean(axis=0)
            np.testing.assert_allclose(v, estimator.coef_[0] * (x - mean), atol=1e-9)
    assert np.abs(details).max() > 0
    if name == "xgboost":
        assert all(0 <= s < 1 for s in between_groups(m, rows))


def test_permutation_is_zero_for_a_group_the_model_ignores(world):
    _, _, rows, models, _ = world
    m = models["shrunk_rate"]
    b = permutation_importance(m, rows, 3, 42)
    assert b.shape == (3, 3, 3) and np.array_equal(b, permutation_importance(m, rows, 3, 42))
    same = rows.assign(machine_type="overlock")
    assert np.abs(permutation_importance(m, same, 2, 42)[..., GROUPS.index("type")]).max() == 0  # nothing to shuffle
    nocal = HazardModel("shrunk_rate", {"k": 180}, "breakdown_only_nocal")
    nocal.model, nocal.calibrators = m.model, m.calibrators
    assert np.abs(permutation_importance(nocal, rows, 2, 42)[..., GROUPS.index("calendar")]).max() == 0  # not a feature of this set


def test_redrawn_machines_count_as_different_machines(world):
    _, table, _, models, _ = world
    index = training_rows(SMALL, table, FOLD, FSET)
    ids = table["machine_id"].to_numpy(dtype=str)
    names = np.unique(ids[index[7]])
    w = np.zeros(len(names), dtype=int)
    w[0], w[1] = 3, 1
    frame, parts = redrawn(table, index, w, names)
    for h, i in index.items():
        assert len(parts[h]) == 3 * (ids[i] == names[0]).sum() + (ids[i] == names[1]).sum()
    assert sorted(frame["machine_id"].unique()) == [f"{names[0]}#0", f"{names[0]}#1", f"{names[0]}#2", f"{names[1]}#0"]
    every, parts = redrawn(table, index, np.ones(len(names), dtype=int), names)
    again = HazardModel("shrunk_rate", {"k": 180}, FSET).fit(every, parts)
    assert again.model.overall == models["shrunk_rate"].model.overall and again.model.type_rate == models["shrunk_rate"].model.type_rate


@pytest.mark.parametrize("name", MODELS)
def test_refits_never_see_later_blocks(world, name):
    _, table, rows, models, _ = world
    changed = table.copy()
    later = (changed["landmark"] >= pd.Timestamp(FOLD.calibration.start)).to_numpy()
    changed.loc[later, ["bd_count_all", "days_since_last_bd"]] = 999.0
    changed.loc[later, ["y7", "y14", "y30"]] = 1
    a, b = (refit_importance(SMALL, t, FOLD, models[name], FSET, rows, 2, 42) for t in (table, changed))
    assert a.shape == (2, 3, 3)
    np.testing.assert_array_equal(a, b)


def test_importance_with_draws_equals_repeating_machines(world):
    _, _, rows, models, training = world
    phi = contributions(models["shrunk_rate"], rows, training)
    names, code = np.unique(rows["machine_id"].to_numpy(dtype=str), return_inverse=True)
    w = np.random.default_rng(0).integers(0, 3, (4, len(names)))
    fast = importance(phi, code, w)
    for i in range(4):
        np.testing.assert_allclose(fast[i], importance(np.repeat(phi, w[i][code], axis=0)))
    np.testing.assert_allclose(importance(phi, code, np.ones((1, len(names)), dtype=int))[0], importance(phi))


def test_orders():
    v = np.array([[0.1, 0.3, 0.2], [0.5, 0.3, 0.2]])
    assert largest(v) == ["record", "type"] and orders(v) == ["record > calendar > type", "type > record > calendar"]
    assert record_above_type(v).tolist() == [True, False]


# --------------------------------------------------------------------------- truth


def truth_rows(n=60, weeks=6, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([(f"M{i:02d}", w, "ab"[i % 2]) for w in range(weeks) for i in range(n)], columns=["machine_id", "landmark", "machine_type"])
    d["quality"] = np.tile(rng.lognormal(0, 0.35, n), weeks)
    d["noise"] = rng.normal(size=len(d))
    return d


def test_pair_share():
    d, by = truth_rows(), ["machine_type", "landmark"]
    options = dict(draws=300, seed=42)
    perfect = pair_share([d], "quality", "quality", by, **options)
    assert perfect["share"] == perfect["low"] == perfect["high"] == 1 and perfect["pairs"] == 6 * 2 * 30 * 29 / 2
    assert pair_share([d.assign(x=-d.quality)], "x", "quality", by, **options)["share"] == 0
    assert pair_share([d.assign(x=1.0)], "x", "quality", by, **options)["share"] == 0.5
    noise = pair_share([d], "noise", "quality", by, **options)
    assert noise["low"] < 0.5 < noise["high"]
    # a type difference alone gives no credit, because pairs are of one type
    typed = d.assign(x=(d.machine_type == "a") * 1.0, y=(d.machine_type == "a") + d.quality * 1e-6)
    assert pair_share([typed], "x", "y", by, **options)["share"] == 0.5
    slow = [(a.noise > b.noise) == (a.quality > b.quality) for _, g in d.groupby(by) for i, a in enumerate(g.itertuples()) for b in list(g.itertuples())[:i]]
    assert noise["share"] == pytest.approx(np.mean(slow))
    halves = [d[d.landmark < 3], d[d.landmark >= 3]]
    assert pair_share(halves, "noise", "quality", by, **options)["share"] == pytest.approx(noise["share"])


def test_verdicts_slope_and_groups():
    limits = {"follows": 0.6, "weakly": 0.5}
    assert [verdict(x, limits) for x in (0.61, 0.6, 0.51, 0.5)] == ["follows", "follows weakly", "follows weakly", "does not follow"]
    need = {"min_rows": 200, "min_machines": 20}
    assert judged({"rows": 199, "machines": 30, "low": 0.9}, need, limits) is None
    d = truth_rows()
    d["truth"] = 2 * d["quality"] + (d.machine_type == "a") * 5 + d.landmark
    s = size_slope(d, "quality", "truth", ["machine_type", "landmark"], draws=100, seed=42)
    assert s["slope"] == pytest.approx(2) and s["low"] == pytest.approx(2)
    assert days_group(pd.Series([0, 90, 91, 730, 731]), [0, 90, 180, 365, 730]).tolist() == ["0-90", "0-90", "91-180", "366-730", "over 730"]


def test_hidden_quality_is_checked_against_its_hash(world, tmp_path):
    source = world[0]
    q = hidden_quality(source)
    assert len(q) == 40 and (q > 0).all()
    import shutil
    copy = tmp_path / "run"
    shutil.copytree(source, copy)
    path = copy / "ground_truth" / "machine_latent.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("SIM-0001", "SIM-9999"), encoding="utf-8")
    with pytest.raises(TruthError, match="hash"):
        hidden_quality(copy)
