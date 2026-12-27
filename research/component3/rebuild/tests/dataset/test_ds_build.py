"""The build, truth and report commands on every source."""
import json
import shutil
from dataclasses import replace
from datetime import timedelta

import pandas as pd
import pytest
from dataset_helpers import PRESETS, SEED, factory_import, small_runs

from dataset import fold_report
from dataset.build import build_dataset, main as build_main
from dataset.calendars import load_calendar
from dataset.protocol import ReservedSeedError, load_protocol
from dataset.records import read_records
from dataset.tables import read_meta, read_table, write_meta
from dataset.truth_labels import TruthError, build_truth, main as truth_main

P = load_protocol()
CAL = load_calendar(P.simulated_calendar)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return small_runs(tmp_path_factory)


@pytest.fixture(scope="module")
def built(runs, tmp_path_factory):
    out = tmp_path_factory.mktemp("datasets")
    assert build_main(["--source", *map(str, runs.values()), "--out", str(out)]) == 0
    for run in runs.values():
        assert truth_main(["--run", str(run), "--dataset", str(out / run.name)]) == 0
    return out


# ----------------------------------------------------------------- whole datasets


@pytest.mark.parametrize("preset", PRESETS)
def test_simulated_datasets(runs, built, preset):
    folder = built / runs[preset].name
    features, labels, meta = read_table(folder / "features.csv.gz"), read_table(folder / "labels_recorded.csv.gz"), read_meta(folder)
    assert folder.name.startswith("simulated_") and meta["simulated"] is True
    pd.testing.assert_frame_equal(features[["machine_id", "landmark"]], labels[["machine_id", "landmark"]])
    assert labels[["eligible_7", "eligible_14", "eligible_30"]].all(axis=None)
    assert ((labels.y7 <= labels.y14) & (labels.y14 <= labels.y30)).all()
    assert meta["rows_per_horizon"] == {"7": len(labels), "14": len(labels), "30": len(labels)}
    assert meta["protocol"]["sha256"] == P.sha256
    assert not [c for c in [*features, *labels] if "true" in c]
    assert set(meta["usable_feature_sets"]) == {"breakdown_only", "breakdown_only_nocal", "full"}


def test_recorded_labels_against_true_labels(runs, built):
    def both(preset):
        name = runs[preset].name
        return (read_table(built / name / "labels_recorded.csv.gz"),
                read_table(built / f"{name}_truth" / "labels_true.csv.gz"))

    rec, true = both("complete")
    assert (rec.y30 == true.y30_true).all()
    rec, true = both("poor")  # unlogged breakdowns only ever remove positives
    assert (rec.y30 <= true.y30_true).all() and rec.y30.sum() < true.y30_true.sum()


def test_outcomes_do_not_change_eligibility(runs):
    rec = read_records(runs["typical"])
    a = build_dataset(rec, P, CAL).labels
    no_events = type(rec)(**{**rec.__dict__, "events": rec.events.iloc[:0]})
    b = build_dataset(no_events, P, CAL).labels
    pd.testing.assert_frame_equal(a[["machine_id", "landmark"]], b[["machine_id", "landmark"]])
    assert b[["y7", "y14", "y30"]].eq(0).all(axis=None)


def test_features_and_labels_split_every_breakdown_once(runs):
    rec = read_records(runs["complete"])
    ds = build_dataset(rec, P, CAL)
    d = ds.features.merge(ds.labels, on=["machine_id", "landmark"])
    bd = rec.events[rec.events.event_type == "breakdown"]
    m = d[d.machine_id == d.machine_id.iloc[0]].reset_index(drop=True)
    times = bd[bd.machine_id == m.machine_id[0]].timestamp
    for a, b in zip(m.itertuples(), m.iloc[1:].itertuples()):
        gained = b.ev_breakdowns_recorded - a.ev_breakdowns_recorded
        assert gained == ((times >= a.landmark) & (times < b.landmark)).sum() and (gained > 0) == bool(a.y7)


# ----------------------------------------------------------------- development cut and reserved seeds


def with_seed(rec, seed):
    return type(rec)(**{**rec.__dict__, "provenance": {**rec.provenance, "seed": seed}})


def test_rows_after_development_are_not_written(runs):
    rec = read_records(runs["complete"])
    late = type(rec)(**{**rec.__dict__, "machines": rec.machines.assign(records_end=pd.Timestamp("2025-12-31"))})
    ds = build_dataset(late, P, CAL)
    assert ds.labels.landmark.max() == pd.Timestamp("2025-05-26")
    assert ds.meta["last_label_day"] == "2025-06-30"
    reserved = with_seed(late, P.reserved_seeds[0])
    with pytest.raises(ReservedSeedError):
        build_dataset(reserved, P, CAL)
    assert build_dataset(reserved, P, CAL, final_evaluation=True).labels.landmark.max() == pd.Timestamp("2025-12-01")


# ----------------------------------------------------------------- truth stays apart


def test_dataset_is_identical_without_ground_truth(runs, built, tmp_path):
    copy = shutil.copytree(runs["typical"], tmp_path / runs["typical"].name)
    shutil.rmtree(copy / "ground_truth")
    assert build_main(["--source", str(copy), "--out", str(tmp_path / "out")]) == 0
    for name in ("features.csv.gz", "labels_recorded.csv.gz"):
        assert (tmp_path / "out" / copy.name / name).read_bytes() == (built / copy.name / name).read_bytes()


def test_truth_needs_the_matching_run(runs, built):
    with pytest.raises(TruthError, match="was not built from"):
        build_truth(runs["poor"], built / runs["typical"].name)


def test_truth_folder_is_marked(runs, built):
    meta = read_meta(built / f"{runs['poor'].name}_truth")
    assert "SIMULATED GROUND TRUTH" in meta["notice"] and "never a model feature" in meta["notice"]
    assert meta["seed"] == SEED


# ----------------------------------------------------------------- factory data


def test_factory_example_end_to_end(tmp_path, capsys):
    source = factory_import(tmp_path / "TEST_ONLY_import")
    assert build_main(["--source", str(source), "--out", str(tmp_path / "out")]) == 0
    assert "only breakdown_only_nocal can be used" in capsys.readouterr().out
    folder = tmp_path / "out" / "factory_TEST_ONLY_import"
    meta, labels = read_meta(folder), read_table(folder / "labels_recorded.csv.gz")
    assert meta["eligibility"] == "per_horizon" and meta["calendar"] is None and meta["simulated"] is False
    assert meta["usable_feature_sets"] == ["breakdown_only_nocal"]
    n = meta["rows_per_horizon"]
    # Two machines have 60 days (8/7/5 Mondays), TEST-002 has 10 Jan to 15 Feb (4/3/1).
    assert n == {"7": 20, "14": 17, "30": 11} and meta["rows"] == n["7"]
    for h in (7, 14, 30):
        assert (labels[f"y{h}"].notna() == labels[f"eligible_{h}"]).all()
    assert labels.closure_7.isna().all()
    text = json.dumps(meta)
    assert "book_rows_without_machine_number" in text and "weeks_without_entries" in text
    assert truth_main(["--run", str(source), "--dataset", str(folder)]) == 2


def test_simulated_data_cannot_take_another_calendar(runs, tmp_path, capsys):
    args = ["--source", str(runs["poor"]), "--out", str(tmp_path / "out"), "--calendar", str(P.simulated_calendar)]
    assert build_main(args) == 2
    assert "always uses the protocol's calendar" in capsys.readouterr().err


def test_overwrite_only_replaces_datasets(runs, built, tmp_path):
    args = ["--source", str(runs["poor"]), "--out", str(tmp_path)]
    other = tmp_path / runs["poor"].name
    other.mkdir()
    (other / "notes.txt").write_text("keep", encoding="utf-8")
    assert build_main([*args, "--overwrite"]) == 2 and (other / "notes.txt").exists()


# ----------------------------------------------------------------- fold report


def test_fold_report(built, tmp_path, monkeypatch, capsys):
    """Counts agree with a direct calculation. The small run (seed 7) covers fold F1 only."""
    # The small run ends in 2024, so F2 stands in for the FINAL fold.
    small = replace(P, development_seed=SEED, folds=P.folds[:1], final=replace(P.folds[1], name="FINAL"))
    monkeypatch.setattr(fold_report, "load_protocol", lambda: small)
    prefix = read_meta(next(d for d in built.iterdir() if d.name.endswith("_poor_s7")))["name"].removesuffix("_poor_s7")
    args = ["--datasets", str(built), "--prefix", prefix, "--out"]
    assert fold_report.main([*args, str(tmp_path / "a.md")]) == 0 == fold_report.main([*args, str(tmp_path / "b.md")])
    text = (tmp_path / "a.md").read_text(encoding="utf-8")
    assert (tmp_path / "b.md").read_text(encoding="utf-8") == text
    assert "**SIMULATED DATA.**" in text and "no model has been trained" in text

    block, common = P.folds[0].evaluation, None
    for preset in PRESETS:
        d = read_table(built / f"{prefix}_{preset}_s7" / "labels_recorded.csv.gz")
        day = d.landmark.dt.date
        d = d[(day >= block.start) & (day + timedelta(days=29) <= block.end)]
        positives = " / ".join(f"{int(d[y].sum()):,}" for y in ("y7", "y14", "y30"))
        line = next(x for x in text.splitlines() if x.startswith(f"| F1 | evaluation | {preset} |"))
        assert f"| {d.landmark.nunique()} | {len(d):,} | {d.machine_id.nunique()} | {positives} |" in line
        keys = set(zip(d.machine_id, d.landmark))
        common = keys if common is None else common & keys
    d = read_table(built / f"{prefix}_factory_like_s7" / "labels_recorded.csv.gz")
    d = d[(d.landmark >= "2024-04-01") & (d.landmark <= "2024-06-01")]  # F1 calibration
    april = [(d.landmark <= "2024-04-19") & (d.landmark + pd.Timedelta(days=h - 1) >= "2024-04-13") for h in (7, 14, 30)]
    kept = " / ".join(f"{int((~a).sum()):,}" for a in april)
    assert f"| F1 | calibration | factory_like | {len(d):,} | {kept} |" in text and april[0].sum() < april[1].sum()
    section = text.split("## Common rows")[1]
    assert f"| F1 | {len(common):,} | {len({m for m, _ in common})} |" in section


def test_fold_report_refuses_another_protocol_version(built, tmp_path, capsys):
    copy = tmp_path / "datasets"
    shutil.copytree(built, copy)
    folder = next(d for d in copy.iterdir() if d.name.endswith("_complete_s7"))
    meta = read_meta(folder)
    meta["protocol"]["sha256"] = "0" * 64
    write_meta(meta, folder)
    with pytest.raises(fold_report.ReportError, match="another version of the protocol"):
        fold_report.load_preset(copy, folder.name.removesuffix("_complete_s7"), "complete", replace(P, development_seed=SEED))
