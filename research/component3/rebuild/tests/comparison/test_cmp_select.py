"""The declared selection rule."""
from comparison.select import rank_models, tied_models


def s(**brier_ap):
    return {m: {"brier": b, "average_precision": a} for m, (b, a) in brier_ap.items()}


def test_lowest_brier_wins_outside_the_tie_width():
    x = s(shrunk_rate=(0.2015, 0.9), xgboost=(0.2000, 0.5), random_forest=(0.2030, 0.8))
    assert rank_models(x, 0.001) == ["xgboost", "shrunk_rate", "random_forest"] and tied_models(x, 0.001) == ["xgboost"]


def test_three_way_tie_goes_to_average_precision_and_a_simple_model_can_win():
    x = s(shrunk_rate=(0.2009, 0.60), logistic_regression=(0.2005, 0.58), xgboost=(0.2000, 0.59), random_forest=(0.2011, 0.99))
    assert tied_models(x, 0.001) == ["shrunk_rate", "logistic_regression", "xgboost"]
    # The runner-up is found by the same rule among the rest: 0.2011 is not within 0.001 of 0.2000.
    assert rank_models(x, 0.001)[:2] == ["shrunk_rate", "xgboost"]


def test_exact_tie_goes_to_the_simpler_model():
    assert rank_models(s(xgboost=(0.2, 0.5), shrunk_rate=(0.2, 0.5)), 0.001)[0] == "shrunk_rate"


# ----------------------------------------------------------------- on saved predictions (small SIMULATED run)


def test_selection_reads_recorded_labels_and_refuses_changed_files(tmp_path, tmp_path_factory, monkeypatch):
    from dataclasses import replace

    import numpy as np
    import pytest
    from dataset_helpers import SEED, small_runs

    import comparison.run as run
    from comparison.candidates import MODELS
    from comparison.report import load_predictions, select_primary
    from dataset.build import main as build_main
    from dataset.protocol import load_protocol
    from dataset.tables import read_table

    small = replace(load_protocol(), development_seed=SEED, folds=load_protocol().folds[:1])
    monkeypatch.setattr(run, "load_protocol", lambda: small)
    source = small_runs(tmp_path_factory)["factory_like"]
    assert build_main(["--source", str(source), "--out", str(tmp_path)]) == 0
    out = tmp_path / "results"
    for m in MODELS:
        run.run_job({"labels": "recorded", "preset": "factory_like", "feature_set": "breakdown_only", "fold": "F1", "model": m,
                     "staged": True}, tmp_path / source.name, out)
    labels = read_table(tmp_path / source.name / "labels_recorded.csv.gz")
    chosen = select_primary(out, labels, small)
    assert sorted(chosen["order"]) == sorted(MODELS) and chosen["winner"] == chosen["order"][0]
    with_truth = labels.assign(y7_true=0, y14_true=0, y30_true=0)
    assert select_primary(out, with_truth, small) == chosen

    # Mean Brier straight from the file.
    path = out / "recorded_labels" / "factory_like" / "breakdown_only" / "F1" / "xgboost.csv.gz"
    d = read_table(path).merge(labels, on=["machine_id", "landmark"])
    direct = np.mean([((d[f"p{h}"] - d[f"y{h}"].astype(float)) ** 2).mean() for h in (7, 14, 30)])
    assert abs(chosen["scores"]["xgboost"]["brier"] - direct) < 1e-12

    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(run.RunError, match="does not match"):
        load_predictions(out, labels, small, "factory_like", "breakdown_only", "xgboost")
