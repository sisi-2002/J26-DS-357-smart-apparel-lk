"""End-to-end: CLI -> run folders -> canonical validator."""
import json
import time

import pandas as pd
import pytest
import yaml
from conftest import SMALL, V1_PATH

from canonical import validate_tables
from simulator.cli import main
from simulator.config import load_config, parse_config
from simulator.output import _sha256

PRESETS = ["complete", "typical", "poor", "factory_like"]
OVERRIDES = [arg for k, v in SMALL.items() for arg in ("--override", f"{k}={v}")]


def run_cli(out, *extra, seed=42, presets=PRESETS):
    return main(["--config", str(V1_PATH), "--preset", *presets, "--seed", str(seed), "--out", str(out),
                 *OVERRIDES, *extra])


def read_tables(run_dir):
    machines = pd.read_csv(run_dir / "machines.csv", parse_dates=["install_date", "records_start", "records_end"])
    events = pd.read_csv(run_dir / "events.csv", parse_dates=["timestamp", "end_time"],
                         dtype={"fault_code": object, "component": object})
    return machines, events


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    path = tmp_path_factory.mktemp("runs")
    assert run_cli(path) == 0
    return path


def run_dir(out, preset, seed=42):
    return out / f"simulated_v1_{preset}_s{seed}"


def test_run_folders_are_labelled_simulated(out):
    for p in PRESETS:
        d = run_dir(out, p)
        assert d.is_dir()
        meta = json.loads((d / "run_meta.json").read_text(encoding="utf-8"))
        assert meta["data_source"] == "simulated" and meta["simulated"] is True
        assert "SIMULATED" in meta["notice"]
        assert meta["preset"] == p and meta["seed"] == 42
        assert (d / "config_resolved.yaml").read_text(encoding="utf-8").startswith("# SIMULATED DATA")


@pytest.mark.parametrize("preset", PRESETS)
def test_written_csvs_pass_validator(out, preset):
    machines, events = read_tables(run_dir(out, preset))
    report = validate_tables(machines, events)
    assert report.errors == (), report.summary()


def test_true_events_identical_across_presets(out):
    hashes = {_sha256(run_dir(out, p) / "ground_truth" / "true_events.csv") for p in PRESETS}
    assert len(hashes) == 1
    latent = [pd.read_csv(run_dir(out, p) / "ground_truth" / "machine_latent.csv") for p in PRESETS]
    true_cols = [c for c in latent[0].columns if c != "line_recording_multiplier"]
    for other in latent[1:]:
        pd.testing.assert_frame_equal(latent[0][true_cols], other[true_cols])


def test_true_risk_file(out):
    paths = [run_dir(out, p) / "ground_truth" / "true_risk.csv.gz" for p in PRESETS]
    assert len({_sha256(p) for p in paths}) == 1  # identical under every preset
    risk = pd.read_csv(paths[0], parse_dates=["date"])
    assert list(risk.columns) == ["machine_id", "date", "p7_true", "p14_true", "p30_true"]
    assert len(risk) == SMALL["fleet.n_machines"] * 365
    assert ((risk.p7_true <= risk.p14_true) & (risk.p14_true <= risk.p30_true)).all()
    assert risk.machine_id.str.startswith("SIM-").all()


def test_calibration_report_file(out):
    for p in PRESETS:
        text = (run_dir(out, p) / "calibration_report.md").read_text(encoding="utf-8")
        assert "SIMULATED DATA" in text and "UNCALIBRATED" in text
        assert f"preset `{p}`" in text
    meta = json.loads((run_dir(out, "typical") / "run_meta.json").read_text(encoding="utf-8"))
    assert "calibration_report.md" in meta["files"] and "ground_truth/true_risk.csv.gz" in meta["files"]
    assert meta["calibrated_config"] is False and meta["calibration_seed"] is None
    assert meta["checks"]["truth_calibration"] in ("PASS", "MISS")


def test_same_seed_gives_identical_files(out, tmp_path):
    assert run_cli(tmp_path) == 0
    for p in PRESETS:
        a, b = run_dir(out, p), run_dir(tmp_path, p)
        names = sorted(f.relative_to(a).as_posix() for f in a.rglob("*") if f.is_file() and f.name != "run_meta.json")
        assert names
        for name in names:
            assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_different_seed_changes_truth(out, tmp_path):
    assert run_cli(tmp_path, seed=43, presets=["complete"]) == 0
    a = _sha256(run_dir(out, "complete") / "ground_truth" / "true_events.csv")
    b = _sha256(run_dir(tmp_path, "complete", 43) / "ground_truth" / "true_events.csv")
    assert a != b


def test_run_meta_contents(out):
    meta = json.loads((run_dir(out, "poor") / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["recording"]["minor_stops_logged"] is False
    assert meta["counts"]["recorded"].get("minor_stop", 0) == 0
    assert meta["counts"]["true"]["minor_stop"] > 0
    assert set(meta["burnin_check_mean_v_over_eta"]) == {"burn_in_start", "burn_in_end", "first_quarter_end"}
    for rel, digest in meta["files"].items():
        assert _sha256(run_dir(out, "poor") / rel) == digest
    assert "run_meta.json" not in meta["files"]
    typical = json.loads((run_dir(out, "typical") / "run_meta.json").read_text(encoding="utf-8"))
    assert typical["recording"]["minor_stops_logged"] is True


def test_run_meta_states_what_factory_like_does_not_record(out):
    meta = json.loads((run_dir(out, "factory_like") / "run_meta.json").read_text(encoding="utf-8"))
    rec = meta["recording"]
    assert rec["event_types_recorded"] == ["breakdown"]
    assert rec["pm_logged"] is False and rec["minor_stops_logged"] is False
    assert "install_date" in rec["fields_not_kept"]
    assert set(meta["counts"]["recorded"]) == {"breakdown"} and meta["counts"]["true"]["pm"] > 0


def test_resolved_config_reloads_with_sources(out):
    raw = yaml.safe_load((run_dir(out, "typical") / "config_resolved.yaml").read_text(encoding="utf-8"))
    cfg = parse_config(raw)
    assert cfg.fleet.n_machines == SMALL["fleet.n_machines"]
    assert all(s.strip() for s in cfg.sources.values())


def test_burnin_check_file(out):
    bc = pd.read_csv(run_dir(out, "complete") / "ground_truth" / "burnin_check.csv")
    assert len(bc) == 3 * len(load_config(V1_PATH).failure.modes)
    assert bc.mean_v_over_eta.notna().all()


def test_refuses_to_overwrite(out, capsys):
    assert run_cli(out, presets=["complete"]) == 1
    assert "exists" in capsys.readouterr().err
    assert run_cli(out, "--overwrite", presets=["complete"]) == 0


def test_bad_config_reported(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    raw = yaml.safe_load(V1_PATH.read_text(encoding="utf-8"))
    del raw["repair"]["rho_pm"]["source"]
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    code = main(["--config", str(bad), "--preset", "typical", "--seed", "1", "--out", str(tmp_path)])
    assert code == 2
    assert "repair.rho_pm: missing or empty source" in capsys.readouterr().err
    assert not any(tmp_path.glob("simulated_*"))


def test_full_size_all_presets(tmp_path):
    """Default config (300 machines, 3 + 1 years): all presets valid, well under a minute."""
    t0 = time.perf_counter()
    code = main(["--config", str(V1_PATH), "--preset", *PRESETS, "--seed", "42", "--out", str(tmp_path)])
    elapsed = time.perf_counter() - t0
    assert code == 0
    assert elapsed < 60, elapsed
    for p in PRESETS:
        machines, events = read_tables(tmp_path / f"simulated_v1_{p}_s42")
        report = validate_tables(machines, events)
        assert report.errors == (), report.summary()
