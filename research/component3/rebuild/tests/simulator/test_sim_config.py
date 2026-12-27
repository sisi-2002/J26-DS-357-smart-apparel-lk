import copy
from datetime import date, time

import pytest
import yaml
from conftest import V1_PATH

from simulator.config import ConfigError, load_config, parse_config


def problems_of(raw, overrides=None):
    with pytest.raises(ConfigError) as exc:
        parse_config(raw, overrides)
    return exc.value.problems


def test_v1_loads_with_expected_values():
    cfg = load_config(V1_PATH)
    assert cfg.name == "v1"
    assert cfg.calendar.emitted_start == date(2023, 1, 1)
    assert cfg.calendar.shift_start == time(7, 30)
    assert cfg.fleet.n_machines == 300
    assert cfg.failure.modes["KNIFE"].eta_hours == cfg.failure.modes["FEED"].eta_hours
    assert cfg.failure.modes["TIMING"].fault_code_by_type["overlock"] == "LOOPER_TIMING"
    assert cfg.failure.modes["TIMING"].fault_code_by_type["lockstitch"] == "HOOK_TIMING"
    assert set(cfg.recording.presets) == {"complete", "typical", "poor", "factory_like"}
    assert cfg.durations.waiting_sigma == pytest.approx(1.0313, abs=1e-3)


def test_every_parameter_has_a_source():
    cfg = load_config(V1_PATH)
    assert cfg.sources, "no parameters found"
    assert all(s.strip() for s in cfg.sources.values())
    # every leaf outside meta is a sourced parameter
    def leaves(tree, prefix=""):
        for k, v in tree.items():
            path = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict) and "value" in v:
                yield path
            elif isinstance(v, dict):
                yield from leaves(v, path)
    body = {k: v for k, v in cfg.raw.items() if k != "meta"}
    assert set(leaves(body)) == set(cfg.sources)


def test_missing_source_rejected_with_path(v1_raw):
    del v1_raw["failure"]["modes"]["TENSION"]["shape"]["source"]
    assert any(p.startswith("failure.modes.TENSION.shape: missing or empty source") for p in problems_of(v1_raw))


@pytest.mark.parametrize("bad", ["", "   ", None, 5])
def test_empty_or_non_string_source_rejected(v1_raw, bad):
    v1_raw["pm"]["p_on_time"]["source"] = bad
    assert any(p.startswith("pm.p_on_time: missing or empty source") for p in problems_of(v1_raw))


def test_bare_value_rejected(v1_raw):
    v1_raw["repair"]["rho_pm"] = 0.3
    assert any(p.startswith("repair.rho_pm: bare value") for p in problems_of(v1_raw))


@pytest.mark.parametrize("bad", ["Assumption", "paper", "expert:", "SAHAL", "calibrated:"])
def test_unknown_source_form_rejected(v1_raw, bad):
    v1_raw["repair"]["rho_pm"]["source"] = bad
    assert any(p.startswith("repair.rho_pm: unknown source") for p in problems_of(v1_raw))


@pytest.mark.parametrize("good", ["SAHAL2019", "expert:EXP-01", "assumption",
                                  "calibrated:calibration_targets.breakdowns_per_machine_month"])
def test_valid_source_forms_accepted(v1_raw, good):
    v1_raw["repair"]["rho_pm"]["source"] = good
    assert parse_config(v1_raw).sources["repair.rho_pm"] == good


def test_multi_target_calibrated_source(v1_raw):
    good = ("calibrated:calibration_targets.breakdowns_per_machine_month_point"
            "+calibration_targets.lockstitch_mode_shares")
    v1_raw["failure"]["modes"]["FEED"]["eta_hours"]["source"] = good
    assert parse_config(v1_raw).sources["failure.modes.FEED.eta_hours"] == good
    v1_raw["failure"]["modes"]["FEED"]["eta_hours"]["source"] = good + "+calibration_targets.nope"
    assert any("names unknown parameter 'calibration_targets.nope'" in p for p in problems_of(v1_raw))
    v1_raw["failure"]["modes"]["FEED"]["eta_hours"]["source"] = good + "+"
    assert any("empty target" in p for p in problems_of(v1_raw))


def test_uncalibrated_v1_and_calibration_seed(v1_raw):
    cfg = parse_config(v1_raw)
    assert not cfg.is_calibrated and cfg.calibration_seed is None
    assert "failure.modes.KNIFE.eta_hours" not in cfg.calibrated_paths()  # follows FEED via eta_from
    v1_raw["meta"]["calibration"] = {"seed": "x"}
    assert any(p.startswith("meta.calibration.seed") for p in problems_of(v1_raw))


def test_tail_must_cover_longest_horizon(v1_raw):
    assert any(p.startswith("calendar.tail_days") for p in problems_of(v1_raw, {"calendar.tail_days": 28}))
    parse_config(v1_raw, {"calendar.tail_days": 29})


def test_dangling_calibrated_source_rejected(v1_raw):
    v1_raw["failure"]["modes"]["FEED"]["eta_hours"]["source"] = "calibrated:calibration_targets.nope"
    assert any("names unknown parameter" in p for p in problems_of(v1_raw))


def test_unknown_ref_rejected(v1_raw):
    v1_raw["fleet"]["frailty_sigma"]["refs"] = ["MADUSHANI2015", "SMITH2020"]
    assert any(p.startswith("fleet.frailty_sigma: refs") for p in problems_of(v1_raw))


def test_unknown_node_key_rejected(v1_raw):
    v1_raw["fleet"]["n_lines"]["sorce"] = "assumption"
    assert any("unknown key" in p for p in problems_of(v1_raw))


@pytest.mark.parametrize(
    "path, value",
    [
        ("fleet.type_mix", {"lockstitch": 0.5, "overlock": 0.25, "flatlock": 0.15, "other": 0.2}),
        ("minor_stops.fault_code_shares", {"TENSION": 0.5, "NEEDLE": 0.3, "JAM": 0.3}),
    ],
)
def test_shares_must_sum_to_one(v1_raw, path, value):
    assert any("sum to 1" in p for p in problems_of(v1_raw, {path: value}))


def test_pm_compliance_must_sum_to_one(v1_raw):
    assert any("must sum to 1" in p for p in problems_of(v1_raw, {"pm.p_skipped": 0.2}))


def test_out_of_range_and_wrong_types(v1_raw):
    probs = problems_of(v1_raw, {"repair.rho_adjust": 1.5, "fleet.n_machines": 2.5, "pm.duration_sigma": "x"})
    assert any(p.startswith("repair.rho_adjust") for p in probs)
    assert any(p.startswith("fleet.n_machines") for p in probs)
    assert any(p.startswith("pm.duration_sigma") for p in probs)


def test_all_problems_reported_together(v1_raw):
    del v1_raw["repair"]["rho_pm"]["source"]
    v1_raw["pm"]["p_on_time"] = 0.85
    assert len(problems_of(v1_raw)) >= 2


def test_preset_switches_are_checked(v1_raw):
    base = "recording.presets.factory_like"
    probs = problems_of(v1_raw, {f"{base}.pm_logged": 0, f"{base}.fields_not_kept": ["timestamp"]})
    assert any(p.startswith(f"{base}.pm_logged") for p in probs)
    assert any(p.startswith(f"{base}.fields_not_kept") for p in probs)


def test_every_factory_like_value_is_an_assumption():
    cfg = load_config(V1_PATH)
    sources = {s for p, s in cfg.sources.items() if p.startswith("recording.presets.factory_like.")}
    assert sources == {"assumption"}


def test_unknown_override_rejected(v1_raw):
    assert any("no such parameter" in p for p in problems_of(v1_raw, {"fleet.n_machinez": 3}))


def test_resolved_yaml_round_trips(small_config):
    again = parse_config(yaml.safe_load(small_config.to_yaml()))
    assert again.fleet == small_config.fleet
    assert again.failure == small_config.failure
    assert again.sources == small_config.sources


def test_overrides_do_not_mutate_input(v1_raw):
    before = copy.deepcopy(v1_raw)
    parse_config(v1_raw, {"fleet.n_machines": 10})
    assert v1_raw == before
