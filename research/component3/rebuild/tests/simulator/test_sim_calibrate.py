import pytest
import yaml
from conftest import SMALL, V1_PATH

from simulator import calibrate as cal_mod
from simulator.calibrate import (ETA_SOURCE, LAMBDA_SOURCE, CalibrationError, calibrate, dump,
                                 parse_target_basis)
from simulator.cli import main as run_main
from simulator.config import parse_config
from simulator.engine import simulate_truth

BASE = ["NEEDLE", "TIMING", "TENSION", "FEED", "LUBRICATION", "MOTOR_ELECTRICAL"]


@pytest.fixture(scope="module")
def small_v1(tmp_path_factory):
    """v1 with the small fleet baked in (calibrate reads a file, like the real step)."""
    raw = yaml.safe_load(V1_PATH.read_text(encoding="utf-8"))
    cfg = parse_config(raw, SMALL)
    path = tmp_path_factory.mktemp("cal") / "small_v1.yaml"
    path.write_text(yaml.safe_dump(cfg.raw, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def result(small_v1):
    return calibrate(small_v1, seed=900001, fleet_multiplier=5)


def test_converges_and_hits_targets(result):
    a = result.achieved
    assert a["breakdowns_per_machine_month"] == pytest.approx(1.0, rel=0.005)
    assert a["all_stops_per_machine_month"] == pytest.approx(14.0, rel=1e-4)  # lambda0 is solved exactly
    shares = result.raw["meta"]["calibration"]["targets"]["lockstitch_mode_shares"]
    assert sum(shares.values()) == pytest.approx(1.0) and "OTHER" not in shares
    for k in BASE:
        assert a["lockstitch_mode_shares"][k] == pytest.approx(shares[k], abs=0.005)


def test_output_is_a_calibrated_config(result):
    cfg = parse_config(result.raw)
    assert cfg.is_calibrated
    assert cfg.calibration_seed == 900001
    assert cfg.name == "v1_calibrated"
    for k in BASE:
        assert cfg.sources[f"failure.modes.{k}.eta_hours"] == ETA_SOURCE
        assert cfg.failure.modes[k].eta_hours == result.eta[k]
    assert cfg.sources["minor_stops.lambda0_per_hour"] == LAMBDA_SOURCE
    # tied modes still follow FEED
    assert cfg.failure.modes["KNIFE"].eta_hours == cfg.failure.modes["FEED"].eta_hours
    # the targets keep their own (uncalibrated) sources
    assert cfg.sources["calibration_targets.all_stops_per_machine_month_point"] == "assumption"


def test_dump_reloads(result):
    raw = yaml.safe_load(dump(result))
    assert parse_config(raw).is_calibrated


def test_deterministic(small_v1, result):
    again = calibrate(small_v1, seed=900001, fleet_multiplier=5)
    assert dump(again) == dump(result)


def test_calibrated_rate_holds_on_another_seed(result):
    cfg = parse_config(result.raw, {"fleet.n_machines": 300})
    h = simulate_truth(cfg, 4242)
    assert h.expected_breakdowns.sum() / h.machine_months == pytest.approx(1.0, rel=0.05)


def test_target_basis():
    assert parse_target_basis("true") == ("true", None)
    assert parse_target_basis("recorded:typical") == ("recorded", "typical")
    for bad in ("recorded:sloppy", "recorded", "TRUE", ""):
        with pytest.raises(ValueError):
            parse_target_basis(bad)


def test_recorded_basis_not_implemented(small_v1):
    with pytest.raises(NotImplementedError, match="recorded"):
        calibrate(small_v1, target_basis="recorded:typical")


def test_nonconvergence_raises_and_cli_writes_nothing(small_v1, tmp_path, capsys):
    with pytest.raises(CalibrationError, match="did not converge"):
        calibrate(small_v1, max_iter=1, rate_tol=1e-9)
    out = tmp_path / "out.yaml"
    code = cal_mod.main(["--config", str(small_v1), "--out", str(out), "--max-iter", "1",
                         "--target-basis", "recorded:poor"])
    assert code == 2 and not out.exists()
    assert "NotImplementedError" in capsys.readouterr().err


def test_cli_writes_and_refuses_overwrite(small_v1, tmp_path):
    out = tmp_path / "cal.yaml"
    assert cal_mod.main(["--config", str(small_v1), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# SIMULATED DATA config")
    assert cal_mod.main(["--config", str(small_v1), "--out", str(out)]) == 1


def test_run_cli_refuses_calibration_seed(result, tmp_path, capsys):
    path = tmp_path / "cal.yaml"
    path.write_text(dump(result), encoding="utf-8")
    code = run_main(["--config", str(path), "--preset", "complete", "--seed", "900001", "--out", str(tmp_path)])
    assert code == 2
    assert "calibration seed" in capsys.readouterr().err
    assert not any(tmp_path.glob("simulated_*"))
