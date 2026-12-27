"""Command line entry point (run from research/component3/rebuild).

    python -m simulator.cli --config simulator/config/v1.yaml --preset typical --seed 42 --out simulator/runs

Several presets in one call share one simulated true history:
    python -m simulator.cli ... --preset complete typical poor
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

from dataset.protocol import ReservedSeedError, refuse_reserved_seed

from .config import PRESET_NAMES, ConfigError, load_config
from .engine import simulate_truth
from .truth import calibration_check, compute_true_risk
from .output import InvalidOutputError, SharedFiles, write_run
from .recording import record


def _parse_override(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"override must be path=value, got {text!r}")
    path, value = text.split("=", 1)
    return path.strip(), yaml.safe_load(value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m simulator.cli",
                                 description="Apparel maintenance simulator (SIMULATED DATA).")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--preset", required=True, nargs="+", choices=PRESET_NAMES)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--override", action="append", default=[], type=_parse_override, metavar="PATH=VALUE",
                    help="replace a parameter value, e.g. fleet.n_machines=40 (its source is kept)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing run folders")
    ap.add_argument("--final-evaluation", action="store_true",
                    help="allow a seed reserved for the final test (protocol/protocol_v1.yaml); final evaluation only")
    args = ap.parse_args(argv)
    try:
        refuse_reserved_seed(args.seed, final_evaluation=args.final_evaluation)
    except ReservedSeedError as exc:
        print(exc, file=sys.stderr)
        return 2

    try:
        cfg = load_config(args.config, dict(args.override))
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    if cfg.calibration_seed is not None and args.seed == cfg.calibration_seed:
        print(f"Seed {args.seed} is this config's calibration seed (meta.calibration.seed); "
              "use a different seed so runs are not evaluated on calibration data.", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    history = simulate_truth(cfg, args.seed, keep_state=True)
    risk = compute_true_risk(history)
    check = calibration_check(history, risk)
    print(f"Simulated true history and risk: {len(history.events)} events, {history.fleet.n} machines "
          f"({time.perf_counter() - t0:.1f} s). SIMULATED DATA.")
    if not cfg.is_calibrated:
        print("  note: UNCALIBRATED config (eta/lambda0 placeholders); see calibration_report.md")
    if not check.ok.all():
        print("  warning: truth calibration check MISSED; see calibration_report.md", file=sys.stderr)
    shared = SharedFiles(history, risk)
    for name in dict.fromkeys(args.preset):
        run = record(history, cfg.recording.presets[name])
        try:
            run_dir = write_run(history, run, args.out, config_path=args.config, overwrite=args.overwrite,
                                check=check, shared=shared)
        except (InvalidOutputError, FileExistsError) as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"  {name:8s} -> {run_dir}  ({len(run.events)} recorded events)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
