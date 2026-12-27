"""The runner, its guards and the sentence check, on a small SIMULATED run."""
import copy
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from dataset_helpers import SEED, small_runs

import comparison.run as crun
import explain.plan as plan
import explain.report as report
import explain.run as run
from dataset.build import main as build_main
from dataset.protocol import load_protocol
from dataset.tables import read_table, write_table
from dataset.truth_labels import hidden_quality, main as truth_main
from explain.plan import ExplainError, GROUPS, load_rules, refit
from explain.sentences import problems
from explain.wording import Facts, explain

SMALL = replace(load_protocol(), development_seed=SEED, folds=load_protocol().folds[:2])
RULES = copy.deepcopy(load_rules())
RULES["part2_comparison"]["permutation"]["repeats"] = 2
RULES["part2_comparison"]["refits"]["number"] = 2
RULES["bootstrap"]["draws"] = 50
ARGS = ["--runs", "x", "--datasets", "x", "--prefix", "x", "--results", "x", "--out", "x"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    source, out = small_runs(tmp_path_factory)["factory_like"], tmp_path_factory.mktemp("datasets")
    assert build_main(["--source", str(source), "--out", str(out)]) == 0
    assert truth_main(["--run", str(source), "--dataset", str(out / source.name)]) == 0
    with pytest.MonkeyPatch.context() as mp:
        for m in (crun, run):
            mp.setattr(m, "load_protocol", lambda: SMALL)
        mp.setattr(run, "load_rules", lambda: RULES)
        crun.load_table.cache_clear()
        for fold in ("F1", "F2"):
            crun.run_job({"labels": "recorded", "preset": "factory_like", "feature_set": "breakdown_only", "fold": fold, "model": "shrunk_rate",
                          "staged": True}, out / source.name, out / "results")
        jobs = [run.fold_job("shrunk_rate", f, out / source.name, out / "results") for f in ("F1", "F2")]
        table, _ = crun.load_table(out / source.name, True)
        crun.load_table.cache_clear()
    return source, out, table, jobs


def test_one_model_end_to_end(world):
    source, _, table, jobs = world
    check, tables = run.part1(jobs, RULES)
    assert check["passes"] and check["rows"] == sum(len(j["rows"]) for j in jobs)
    assert tables["levels"][["higher", "about", "lower"]].sum(axis=1).to_numpy() == pytest.approx(1)
    assert "facts_before" not in jobs[0] and len(jobs[1]["facts_before"]) == len(jobs[1]["rows"])
    assert (~jobs[1]["open"]).any() and jobs[0]["refits"].shape == (2, 3, 3)
    truth = table[["machine_id", "landmark", "p7_true", "p14_true", "p30_true"]]
    verdicts, t, _ = run.part3(jobs, truth, hidden_quality(source), RULES)
    assert set(verdicts) == {"quality", "true 7-day risk", "true 14-day risk", "true 30-day risk"} and len(t) == 4 * 6
    with pytest.raises(ExplainError, match="does not cover"):
        run.part3(jobs, truth.iloc[:5], hidden_quality(source), RULES)
    check, tables = run.part4(jobs, RULES)
    assert check["passes"] and check["sentences"] == 3 * sum(len(j["rows"]) for j in jobs)
    assert tables["drivers"]["rows"].sum() == check["sentences"]


def test_changed_forecasts_are_refused(world):
    _, out, table, _ = world
    job = {"labels": "recorded", "preset": "factory_like", "feature_set": "breakdown_only", "fold": "F1", "model": "shrunk_rate", "staged": True}
    path = crun.job_path(out / "results", job).with_suffix(".csv.gz")
    record, before = path.with_suffix("").with_suffix(".json"), path.read_bytes()
    text = record.read_text(encoding="utf-8")
    d = read_table(path)
    d.loc[0, "p14"] += 1e-4
    try:
        write_table(d, path)
        with pytest.raises(crun.RunError, match="does not match"):
            refit(SMALL, table, out / "results", "factory_like", "breakdown_only", "shrunk_rate", "F1")
        record.write_text(json.dumps({**json.loads(text), "predictions": crun.sha256(path)}), encoding="utf-8")
        with pytest.raises(ExplainError, match="does not reproduce"):
            refit(SMALL, table, out / "results", "factory_like", "breakdown_only", "shrunk_rate", "F1")
    finally:
        path.write_bytes(before)
        record.write_text(text, encoding="utf-8")


def test_other_seeds_and_uncommitted_rules_are_refused(world, monkeypatch, capsys):
    source, out, _, _ = world
    with pytest.raises(crun.RunError, match="development seed"):
        run.fold_job("shrunk_rate", "F1", out / source.name, out / "results")
    monkeypatch.setattr(plan, "is_committed", lambda path: False)
    assert run.main(ARGS) == 2 and "must be committed" in capsys.readouterr().err


GOOD = Facts(horizon=30, risk=0.70, comparison=0.60, contributions={"type": 0.02, "record": 0.08, "calendar": 0.0}, machine_type="overlock", type_known=True,
             days_observed=400, breakdowns=18, average_breakdowns=11.6, own_share=0.69, working_days=26, normal_working_days=26)


@pytest.mark.parametrize("change, problem", [
    (("Higher", "Lower"), "level"), (("its own record, 18", "its machine type (overlock), with more breakdowns than average. 18"), "driver"),
    (("18", "17"), "numbers of the record"), (("about 12", "about 14"), "numbers of the record"), (("30 days;", "14 days;"), "horizon"),
    (("main risk driver", "because of the main risk driver"), "banned word"), (("average).", "average). One. Two."), "too long"),
    (("average).", "average). There are no records yet."), "new machine"), (("average).", "average). Only 400 days of records, so the average for its type still counts for more than its own record."), "little history"),
    (("average).", "average), type not known to the model."), "unknown type")])
def test_the_sentence_check_finds_mistakes(change, problem):
    rules, text = RULES["part4_wording"], explain(GOOD)
    assert problems(text, GOOD, rules) == []
    assert change[0] in text and problem in problems(text.replace(*change), GOOD, rules)


def test_the_sentence_check_reads_the_little_history_sentence():
    rules, f = RULES["part4_wording"], replace(GOOD, days_observed=150, breakdowns=9, average_breakdowns=4.5, own_share=0.29)
    text = explain(f)
    assert problems(text, f, rules) == []
    for a, b, problem in (("Only 150", "Only 160", "numbers of the little history"), ("for its type", "of all machines", "numbers of the little history"),
                          ("so the average", "and the average", "little history")):
        assert a in text and problem in problems(text.replace(a, b), f, rules)


def test_the_check_agrees_with_the_template_on_random_facts():
    rng, rules = np.random.default_rng(5), RULES["part4_wording"]
    for _ in range(2000):
        days, known = int(rng.integers(0, 900)) if rng.random() < 0.9 else 0, bool(rng.random() < 0.8)
        n, average = int(rng.integers(0, 40)) if days else 0, days * 0.03
        share = days / (days + 365)
        c = {"record": share * (n - average) / max(days, 1), "type": (1 - share) * float(rng.normal(0, 0.01)) if known else 0.0, "calendar": -0.1 * (rng.random() < 0.2)}
        c = {g: 5 * float(c[g]) for g in GROUPS}
        f = replace(GOOD, risk=0.6 + sum(c.values()), contributions=c, days_observed=days, breakdowns=n, average_breakdowns=average, own_share=share, type_known=known,
                    working_days=6 if c["calendar"] else 26)
        assert problems(explain(f), f, rules) == [], (explain(f), f)


def test_report_refuses_changed_results(tmp_path, capsys):
    (tmp_path / "results.json").write_text("{}", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"results": "other", "rules": load_rules()["sha256"]}), encoding="utf-8")
    assert report.main(["--out", str(tmp_path)]) == 2 and "does not match" in capsys.readouterr().err
    checks = {"adds_up": {"passes": True}, "models_agree": {"passes": False}, "permutation_agrees": {}, "stable_folds": {}, "stable_machines": {},
              "stable_refit": {"passes": True}, "truth": {}, "wording": {"passes": True}}
    with pytest.raises(ExplainError, match="must be rewritten"):
        report.build({"tables": {}, "checks": checks}, load_rules(), {})


def test_tables_are_plain(world):
    assert isinstance(run.long(np.zeros((3, 3)), model="m"), list) and len(pd.DataFrame(run.long(np.zeros((3, 3)), model="m"))) == 9
