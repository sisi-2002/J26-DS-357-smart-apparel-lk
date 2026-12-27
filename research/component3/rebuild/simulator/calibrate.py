"""Frozen calibration step (SIMULATOR_SPEC §8, §12).

    python -m simulator.calibrate --config simulator/config/v1.yaml --out simulator/config/v1_calibrated.yaml

Solves the base eta_m so the fleet breakdown rate (hard target) and the lockstitch
mode shares are met, then lambda0 for the all-stops soft target, on a fixed
calibration seed with an enlarged fleet. The solved values are written to a NEW
config with ``source: calibrated:<target>[+<target>]``; the input config is untouched.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from dataset.protocol import refuse_reserved_seed

from . import SIMULATOR_VERSION
from .config import PRESET_NAMES, ConfigError, SimConfig, parse_config
from .engine import TrueHistory, simulate_truth
from .output import _git_info

DEFAULT_SEED = 900001
DEFAULT_FLEET_MULTIPLIER = 5
RATE_TARGET = "calibration_targets.breakdowns_per_machine_month_point"
SHARES_TARGET = "calibration_targets.lockstitch_mode_shares"
STOPS_TARGET = "calibration_targets.all_stops_per_machine_month_point"
ETA_SOURCE = f"calibrated:{RATE_TARGET}+{SHARES_TARGET}"
LAMBDA_SOURCE = f"calibrated:{STOPS_TARGET}"


class CalibrationError(RuntimeError):
    pass


@dataclass
class CalibrationResult:
    raw: dict  # calibrated config tree, ready to dump
    eta: dict[str, float]
    lambda0: float
    iterations: int
    achieved: dict
    trace: list = field(default_factory=list)


def parse_target_basis(text: str) -> tuple[str, Optional[str]]:
    if text == "true":
        return "true", None
    if text.startswith("recorded:"):
        preset = text.split(":", 1)[1]
        if preset not in PRESET_NAMES:
            raise ValueError(f"--target-basis recorded:<preset> needs one of {list(PRESET_NAMES)}, got {preset!r}")
        return "recorded", preset
    raise ValueError(f"--target-basis must be 'true' or 'recorded:<preset>', got {text!r}")


def _base_modes(cfg: SimConfig) -> list[str]:
    return [k for k in cfg.failure.modes if f"failure.modes.{k}.eta_hours" in cfg.sources]


def _target_shares(cfg: SimConfig, base: list[str]) -> dict[str, float]:
    raw = {k: v for k, v in cfg.targets["lockstitch_mode_shares"].items() if k != "OTHER"}
    if set(raw) != set(base):
        raise CalibrationError(f"{SHARES_TARGET} must name exactly the modes with their own eta_hours "
                               f"{sorted(base)} (plus OTHER); got {sorted(raw)}")
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def _measure(h: TrueHistory, base: list[str]) -> dict:
    mm = h.machine_months
    lock = h.fleet.machine_type == "lockstitch"
    per_mode = {k: float(h.expected_breakdowns[lock, h.modes.index(k)].sum()) for k in base}
    lock_total = sum(per_mode.values())
    return {
        "breakdowns_per_machine_month": float(h.expected_breakdowns.sum()) / mm,
        "minor_stops_per_machine_month": float(h.expected_minor_stops.sum()) / mm,
        "lockstitch_rates": per_mode,
        "lockstitch_total": lock_total,
        "lockstitch_mode_shares": {k: v / lock_total for k, v in per_mode.items()},
    }


def _overrides(n_machines: int, eta: dict[str, float], lambda0: float) -> dict:
    out = {"fleet.n_machines": n_machines, "minor_stops.lambda0_per_hour": lambda0}
    out.update({f"failure.modes.{k}.eta_hours": v for k, v in eta.items()})
    return out


def calibrate(config_path: Path, *, seed: int = DEFAULT_SEED, fleet_multiplier: int = DEFAULT_FLEET_MULTIPLIER,
              target_basis: str = "true", rate_tol: float = 0.005, share_tol: float = 0.005,
              max_iter: int = 25) -> CalibrationResult:
    refuse_reserved_seed(seed)
    basis, preset = parse_target_basis(target_basis)
    if basis == "recorded":
        raise NotImplementedError(
            "target basis 'recorded:<preset>' is reserved for expert/logbook targets (SIMULATOR_SPEC §12) "
            "and is not implemented in v1")
    raw_in = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    cfg = parse_config(raw_in)
    base = _base_modes(cfg)
    shares_t = _target_shares(cfg, base)
    rate_t = float(cfg.targets["breakdowns_per_machine_month_point"])
    stops_t = float(cfg.targets["all_stops_per_machine_month_point"])
    n_cal = cfg.fleet.n_machines * fleet_multiplier
    eta = {k: float(cfg.failure.modes[k].eta_hours) for k in base}
    lambda0 = float(cfg.minor_stops.lambda0_per_hour)
    shape = {k: cfg.failure.modes[k].shape for k in base}

    def run(eta_values, lam):
        return simulate_truth(parse_config(raw_in, _overrides(n_cal, eta_values, lam)), seed)

    trace = []
    for it in range(1, max_iter + 1):
        eta = {k: round(v, 1) for k, v in eta.items()}
        m = _measure(run(eta, lambda0), base)
        rate_err = m["breakdowns_per_machine_month"] / rate_t - 1
        share_err = max(abs(m["lockstitch_mode_shares"][k] - shares_t[k]) for k in base)
        trace.append({"iteration": it, "breakdowns_per_machine_month": m["breakdowns_per_machine_month"],
                      "max_share_error": share_err})
        if abs(rate_err) <= rate_tol and share_err <= share_tol:
            break
        lock_target = m["lockstitch_total"] * rate_t / m["breakdowns_per_machine_month"]
        for k in base:
            wanted = shares_t[k] * lock_target
            eta[k] *= (m["lockstitch_rates"][k] / wanted) ** (1.0 / shape[k])
    else:
        raise CalibrationError(f"eta did not converge in {max_iter} iterations; last: {trace[-1]}")

    # lambda0: the expected minor-stop count is linear in lambda0 and wear does not depend on it.
    minor_target = stops_t - m["breakdowns_per_machine_month"]
    if minor_target <= 0:
        raise CalibrationError("all-stops target is below the breakdown rate")
    lambda0 = round(lambda0 * minor_target / m["minor_stops_per_machine_month"], 6)
    final = _measure(run(eta, lambda0), base)
    if abs(final["breakdowns_per_machine_month"] - m["breakdowns_per_machine_month"]) > 1e-12:
        raise CalibrationError("breakdowns changed with lambda0; stream separation is broken")

    achieved = {
        "breakdowns_per_machine_month": final["breakdowns_per_machine_month"],
        "all_stops_per_machine_month": final["breakdowns_per_machine_month"] + final["minor_stops_per_machine_month"],
        "lockstitch_mode_shares": final["lockstitch_mode_shares"],
        "basis": "expected counts on true events, calibration seed",
    }
    out = copy.deepcopy(raw_in)
    for k in base:
        node = out["failure"]["modes"][k]["eta_hours"]
        node.update(value=eta[k], source=ETA_SOURCE,
                    note=f"solved by calibrate.py (input value {node['value']})")
    node = out["minor_stops"]["lambda0_per_hour"]
    node.update(value=lambda0, source=LAMBDA_SOURCE,
                note=f"solved by calibrate.py (input value {node['value']}); target is a soft assumption")
    name = str(raw_in.get("meta", {}).get("name", "unnamed"))
    out.setdefault("meta", {})
    out["meta"]["name"] = name if name.endswith("_calibrated") else f"{name}_calibrated"
    out["meta"]["calibration"] = {
        "seed": seed,
        "fleet_multiplier": fleet_multiplier,
        "n_machines": n_cal,
        "target_basis": target_basis,
        "rate_tolerance": rate_tol,
        "share_tolerance": share_tol,
        "iterations": len(trace),
        "input_config": Path(config_path).name,
        "input_config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        "simulator_version": SIMULATOR_VERSION,
        "git_commit": _git_info(Path(__file__).resolve().parent)["git_commit"],
        "targets": {"breakdowns_per_machine_month": rate_t, "lockstitch_mode_shares": shares_t,
                    "all_stops_per_machine_month": stops_t},
        "achieved": achieved,
    }
    parse_config(out)  # the result must itself be a valid config
    return CalibrationResult(out, eta, lambda0, len(trace), achieved, trace)


def dump(result: CalibrationResult) -> str:
    header = ("# SIMULATED DATA config, written by simulator/calibrate.py. Do not edit by hand:\n"
              f"# edit {result.raw['meta']['calibration']['input_config']} and re-run calibration.\n")
    return header + yaml.safe_dump(result.raw, sort_keys=False, allow_unicode=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m simulator.calibrate",
                                 description="Solve eta_m and lambda0 for the calibration targets (SIMULATED DATA).")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--fleet-multiplier", type=int, default=DEFAULT_FLEET_MULTIPLIER)
    ap.add_argument("--target-basis", default="true", metavar="true|recorded:<preset>",
                    help="'true' (v1) or 'recorded:<preset>' for expert/logbook targets (not implemented yet)")
    ap.add_argument("--max-iter", type=int, default=25)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    if args.out.exists() and not args.overwrite:
        print(f"{args.out} exists; pass --overwrite to replace it", file=sys.stderr)
        return 1
    try:
        result = calibrate(args.config, seed=args.seed, fleet_multiplier=args.fleet_multiplier,
                           target_basis=args.target_basis, max_iter=args.max_iter)
    except (ConfigError, CalibrationError, ValueError, NotImplementedError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    args.out.write_text(dump(result), encoding="utf-8", newline="\n")
    a = result.achieved
    print(f"Converged in {result.iterations} iterations on seed {args.seed}: "
          f"{a['breakdowns_per_machine_month']:.4f} breakdowns and {a['all_stops_per_machine_month']:.4f} stops "
          f"per machine-month. Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
