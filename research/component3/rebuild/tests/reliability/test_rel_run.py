"""The runner on small SIMULATED runs: guards, no look-ahead in the audits, and the report's own checks."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from dataset_helpers import SEED, small_runs

import comparison.run as crun
import reliability.plan as plan_module
import reliability.report as report
import reliability.run as run
from dataset.build import main as build_main
from dataset.protocol import load_protocol
from dataset.tables import read_table, write_table
from dataset.truth_labels import main as truth_main, true_breakdowns
from reliability.correction import logged_share
from reliability.plan import FEATURE_SET, MODEL, PlanError, load_plan, refit_saved

PROTOCOL = load_protocol()
SMALL = replace(PROTOCOL, development_seed=SEED, folds=PROTOCOL.folds[:1])
ARGS = ["--runs", "x", "--datasets", "x", "--prefix", "x", "--results", "x", "--out", "x"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    runs, out = small_runs(tmp_path_factory), tmp_path_factory.mktemp("datasets")
    r = runs["factory_like"]
    assert build_main(["--source", str(r), "--out", str(out)]) == 0
    assert truth_main(["--run", str(r), "--dataset", str(out / r.name)]) == 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(crun, "load_protocol", lambda: SMALL)
        job = {"labels": "recorded", "preset": "factory_like", "feature_set": FEATURE_SET, "fold": "F1", "model": MODEL, "staged": True}
        crun.run_job(job, out / r.name, out / "results")
        table, _ = crun.load_table(out / r.name, True)
        crun.load_table.cache_clear()  # it was loaded under the test's own seed; the guard must be asked again
    return r, table, out / "results", crun.job_path(out / "results", job).with_suffix(".csv.gz")


def test_refit_gives_the_saved_forecasts_and_refuses_changed_ones(world):
    _, table, results, path = world
    assert len(refit_saved(SMALL, table, results, "factory_like")) == 1
    record, before = path.with_suffix("").with_suffix(".json"), path.read_bytes()
    text = record.read_text(encoding="utf-8")
    d = read_table(path)
    d.loc[0, "p7"] += 1e-4
    try:
        write_table(d, path)
        with pytest.raises(crun.RunError, match="does not match"):  # the file's hash
            refit_saved(SMALL, table, results, "factory_like")
        record.write_text(json.dumps({**json.loads(text), "predictions": crun.sha256(path)}), encoding="utf-8")
        with pytest.raises(PlanError, match="does not reproduce"):  # the numbers themselves
            refit_saved(SMALL, table, results, "factory_like")
    finally:
        path.write_bytes(before)
        record.write_text(text, encoding="utf-8")


def test_nothing_runs_without_the_committed_plan(monkeypatch, capsys):
    monkeypatch.setattr(run, "analyse", lambda *a: pytest.fail("the analysis was started"))
    monkeypatch.setattr(plan_module, "is_committed", lambda path: False)
    assert run.main(ARGS) == 2
    assert "must be committed" in capsys.readouterr().err


def test_other_seeds_are_refused(world):
    r, _, results, _ = world
    with pytest.raises(crun.RunError, match="development seed"):  # the small runs have seed 7, not 42
        crun.load_table(results.parent / r.name, True)


def test_shares_use_only_days_before_the_evaluation_block(world):
    b, plan = true_breakdowns(world[0]), load_plan()["C_correction"]
    fold = SMALL.folds[0]
    got = run.shares({"factory_like": b}, SMALL, plan)
    later = b.assign(logged=b.logged.where(b.day < pd.Timestamp(fold.evaluation.start), False))
    pd.testing.assert_frame_equal(got, run.shares({"factory_like": later}, SMALL, plan))
    exact = b[(b.day >= pd.Timestamp(fold.train.start)) & (b.day <= pd.Timestamp(fold.calibration.end))]
    assert got.c.iloc[0] == exact.logged.mean() and got.breakdowns.iloc[0] == len(exact)
    four = got[got.source == "audit 4 weeks"].iloc[0]
    end = pd.Timestamp(fold.evaluation.start)
    assert (four.c, four.breakdowns) == logged_share(b, end - pd.Timedelta(days=28), end - pd.Timedelta(days=1))


def test_curve_and_summary_by_hand():
    d = pd.DataFrame({f"p{h}": np.tile([0.1, 0.5], 50) for h in (7, 14, 30)} | {f"y{h}_true": np.tile([0, 1, 0, 0], 25) for h in (7, 14, 30)})
    s = run.summary([d], "p{}")
    assert s["brier"] == pytest.approx((0.01 * 50 + 0.25 * 50) / 100) and s["bias_7"] == pytest.approx(0.3 - 0.25)
    c = run.curve([d], "p{}", bins=2)
    assert c.groupby("horizon").rows.sum().eq(100).all() and c.observed[:2].tolist() == [0.0, 0.5]


def test_report_refuses_changed_results(tmp_path, capsys):
    (tmp_path / "results.json").write_text("{}", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"results": "other", "plan": load_plan()["sha256"]}), encoding="utf-8")
    assert report.main(["--out", str(tmp_path)]) == 2
    assert "does not match" in capsys.readouterr().err and not (tmp_path / "RELIABILITY.md").exists()
