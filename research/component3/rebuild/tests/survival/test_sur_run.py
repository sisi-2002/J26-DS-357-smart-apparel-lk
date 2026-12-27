"""Runner, evaluation rules and guards, on small SIMULATED runs."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from dataset_helpers import SEED, small_runs

import comparison.run as crun
import survival.evaluate as ev
import survival.models as models
import survival.plan as plan
import survival.run as run
from dataset.build import main as build_main
from dataset.protocol import load_protocol
from dataset.records import read_records
from survival.curves import DAYS
from survival.plan import SurvivalError, load_rules

SMALL = replace(load_protocol(), development_seed=SEED, folds=load_protocol().folds[:1])
ARGS = ["--runs", "x", "--datasets", "x", "--prefix", "x"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    source, out = small_runs(tmp_path_factory)["factory_like"], tmp_path_factory.mktemp("datasets")
    assert build_main(["--source", str(source), "--out", str(out)]) == 0
    return source.parent, out, source.name.removesuffix(f"_factory_like_s{SEED}")


@pytest.fixture
def small(monkeypatch):
    for m in (crun, run):
        monkeypatch.setattr(m, "load_protocol", lambda: SMALL)
    crun.load_table.cache_clear()
    yield
    crun.load_table.cache_clear()


def job(model):
    return {"preset": "factory_like", "feature_set": "breakdown_only", "fold": "F1", "model": model}


def test_job_list_follows_the_rules():
    todo = run.jobs()
    assert len(todo) == 4 + 7 * 4 * 4 and {j["model"] for j in todo[4:]} == set(plan.MODELS)
    assert [j["model"] for j in todo[:4]] == [plan.DIAGNOSTIC] * 4
    assert ("factory_like", "full") not in run.cells() and run.cells()[0] == ("factory_like", "breakdown_only")


def test_runner_checks_phase_6a_keeps_finished_work_and_refuses_changes(world, small, tmp_path):
    runs, datasets, prefix = world
    old, out = tmp_path / "phase6a", tmp_path / "out"
    kind = {**job("shrunk_rate"), "labels": "recorded", "staged": True}
    crun.run_job(kind, datasets / f"{prefix}_factory_like_s{SEED}", old)
    common = (runs, datasets, prefix, old, out)
    for m in ("shrunk_rate", "kaplan_meier"):
        assert not run.run_job(job(m), *common).startswith("kept")
        assert run.run_job(job(m), *common).startswith("kept")
    path = crun.job_path(old, kind)
    record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    path.with_suffix(".json").write_text(json.dumps({**record, "settings": {"k": 30 if record["settings"]["k"] != 30 else 90}}), encoding="utf-8")
    run.job_path(out, job("shrunk_rate")).with_suffix(".json").unlink()
    with pytest.raises(SurvivalError, match="does not pass through"):
        run.run_job(job("shrunk_rate"), *common)
    path.with_suffix(".json").write_text(json.dumps({**record, "predictions": "other"}), encoding="utf-8")
    with pytest.raises(SurvivalError, match="does not match its record"):
        run.run_job(job("shrunk_rate"), *common)


def test_other_seeds_and_uncommitted_rules_are_refused(world, tmp_path, monkeypatch, capsys):
    runs, datasets, prefix = world
    crun.load_table.cache_clear()
    with pytest.raises(crun.RunError, match="development seed"):  # seed 7 under the real protocol
        crun.load_table(datasets / f"{prefix}_factory_like_s{SEED}", False)
    monkeypatch.setattr(plan, "is_committed", lambda path: False)
    assert run.main([*ARGS, "--phase6a", "x", "--out", "x"]) == 2
    assert ev.main([*ARGS, "--results", "x", "--out", "x"]) == 2
    assert capsys.readouterr().err.count("must be committed") == 2


@pytest.mark.parametrize("difference, high, adds", [(-0.0011, -0.0001, True), (-0.0009, -0.0001, False), (-0.0020, 0.0001, False), (0.002, 0.003, False)])
def test_selection_rule(difference, high, adds):
    t = pd.DataFrame({"model": [*plan.MODELS, plan.DIAGNOSTIC], "ibs": [0.2, 0.18, 0.18 + difference, 0.19, 0.1],
                      "ibs_minus_reference": [0.02, np.nan, difference, 0.01, -0.08], "ibs_high": [0.03, np.nan, high, 0.02, -0.07]})
    got = ev.select(t, load_rules()["selection"])
    assert got["selected"] == ("cox" if adds else "shrunk_rate") and got["adds_something"]["cox"] is adds
    assert plan.DIAGNOSTIC not in got["adds_something"]  # never a candidate, however good


def test_medians_by_hand():
    s = np.ones((600, 30)) * 0.9
    s[:200, 4:], s[200:400, 19:] = 0.4, 0.5
    b = pd.DataFrame({"machine_id": [f"M{i % 40}" for i in range(600)], "time": 30, "event": False})
    b.loc[:119, ["time", "event"]] = [5, True]
    b.loc[120:130, ["time", "event"]] = [6, True]  # after the median day
    b.loc[200:239, ["time", "event"]] = [20, True]
    t = ev.medians([b], [s], load_rules()["app"]["median"]).set_index("median_day")
    assert t.loc["1-10", ["rows", "observed"]].tolist() == [200, 0.6] and t.at["1-10", "forecast"] == pytest.approx(0.6) and t.at["1-10", "ok"]
    assert t.at["16-20", "observed"] == 0.2 and not t.at["16-20", "ok"]
    assert t.at["more than 30", "rows"] == 200 and not t.at["11-15", "judged"]


def test_daily_gap_and_risk_groups():
    b = pd.DataFrame({"machine_id": list("ABCD"), "time": [1, 10, 30, 30], "event": [True, True, True, False]})
    s = np.tile(np.linspace(1, 0.4, 30), (4, 1)) - np.arange(4)[:, None] * 0.01
    d = ev.daily([b], [s])
    assert d["observed"].iloc[[0, 9, 28, 29]].tolist() == [0.25, 0.5, 0.5, 0.75]
    np.testing.assert_allclose(d["forecast"], 1 - s.mean(axis=0))
    g = ev.risk_groups([b], [s], groups=4)
    assert g[(g.group == 4) & (g.day == 29)].observed.item() == 1 and g[(g.group == 1) & (g.day == 1)].observed.item() == 0


def test_gap_table_on_a_small_run(world):
    runs, datasets, prefix = world
    name = f"{prefix}_factory_like_s{SEED}"
    rules = {**load_rules()["gaps"], "events_before": pd.Timestamp("2024-07-01")}
    curves, table = ev.gap_tables(runs / name, datasets / name, rules)
    t = table.set_index("machine_type")
    r = read_records(runs / name)
    e = r.events[(r.events["event_type"] == "breakdown") & (r.events["timestamp"] < "2024-07-01")]
    assert t.at["all types", "gaps"] == len(e) and t.at["all types", "censored"] == e["machine_id"].nunique()
    assert t.drop("all types")["gaps"].sum() == len(e)
    c = curves[curves.machine_type == "all types"]
    assert len(c) == 181 and (c.low <= c.s + 1e-12).all() and (c.s <= c.high + 1e-12).all()
    m = t.at["all types", "median"]
    assert c.s.iloc[m] <= 0.5 < c.s.iloc[m - 1] and t.at["all types", "median_low"] <= m <= t.at["all types", "median_high"]


def test_scoring_does_not_depend_on_the_number_of_workers():
    rng = np.random.default_rng(1)
    b = pd.DataFrame({"machine_id": [f"M{i % 20}" for i in range(80)], "landmark": pd.Timestamp("2024-07-01"), "event": rng.random(80) < 0.6})
    b["time"] = np.where(b["event"], rng.integers(1, 31, 80), 30)
    curves = {m: [np.cumprod(1 - rng.random((80, 30)) * 0.05, axis=1)] for m in ("shrunk_rate", "cox")}
    tasks = [(ev.score, ([b], curves, {"draws": 200, "seed": s}, {"seed": s})) for s in range(4)]
    one, two = ev.in_order(tasks, 1), ev.in_order(tasks, 2)
    assert [t["seed"].iloc[0] for t in two] == [0, 1, 2, 3]
    for x, y in zip(one, two):
        pd.testing.assert_frame_equal(x, y, check_exact=True)


def test_days_match_the_supported_horizon():
    assert DAYS[0] == 1 and DAYS[-1] == load_rules()["outcome"]["supported_horizon_days"] == 30
    assert set(models.KINDS) | {plan.REFERENCE} == {*plan.MODELS, plan.DIAGNOSTIC}


def test_report_refuses_changed_results_and_changed_decisions(tmp_path, capsys):
    import survival.report as report
    (tmp_path / "results.json").write_text("{}", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"results": "other", "rules": load_rules()["sha256"]}), encoding="utf-8")
    assert report.main(["--out", str(tmp_path)]) == 2 and "does not match" in capsys.readouterr().err
    with pytest.raises(SurvivalError, match="must be rewritten"):
        report.build({"tables": {}, "choice": {"selected": "cox", "show_curve": True, "show_median": True}}, load_rules(), {})
