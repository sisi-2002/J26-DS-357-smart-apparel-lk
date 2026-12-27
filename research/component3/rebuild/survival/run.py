"""Fit the survival candidates on the development folds and save their curves. SIMULATED DATA.

    python -m survival.run --runs simulator/runs --datasets datasets --prefix simulated_v1_calibrated \
        --phase6a comparison/results --out survival/results [--workers 2]

Reads recorded data only, seed 42, folds F1 to F4. One job per model, cell and fold; an interrupted run
continues where it stopped, and results do not depend on the number of workers.
Then: python -m survival.evaluate and python -m survival.report
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from comparison.run import KEYS, RunError, load_table, sha256  # first: it sets one thread per model
from comparison.run import job_path as phase6a_path

import numpy as np
import pandas as pd

from dataset.calendars import load_calendar
from dataset.protocol import DEFAULT_PROTOCOL, HORIZONS, is_committed, load_protocol
from dataset.records import RecordsError
from dataset.tables import read_table, write_table

from .curves import DAYS
from .hazards_check import proportional_hazards
from .models import SurvivalModel, fitting_rows, stages_of, tune
from .outcome import check_against_labels, cut, fold_outcome, recorded
from .plan import DIAGNOSTIC, MODELS, REFERENCE, RULES, SurvivalError, load_rules, require_committed

CODE = ("curves.py", "metrics.py", "models.py", "outcome.py", "hazards_check.py", "run.py", "../comparison/hazard.py", "../comparison/tuning.py",
        "../dataset/protocol.py", "../dataset/features.py", "../dataset/calendars.py")


def code_hash() -> str:
    return hashlib.sha256(b"".join((Path(__file__).parent / n).read_bytes().replace(b"\r\n", b"\n") for n in CODE)).hexdigest()


def primary() -> tuple[str, str]:
    cell = load_rules()["selection"]["cell"]
    return cell["preset"], cell["feature_set"]


def cells() -> list[tuple[str, str]]:
    extra = next(x["cells"] for x in load_rules()["secondary"] if isinstance(x, dict))
    return [primary(), *((p, s) for s, presets in extra.items() for p in presets)]


def jobs() -> list[dict]:
    folds = [f.name for f in load_protocol().folds]
    out = [{"preset": p, "feature_set": s, "fold": f, "model": m} for p, s in cells() for f in folds for m in MODELS]
    return [*(dict(zip(("preset", "feature_set"), primary()), fold=f, model=DIAGNOSTIC) for f in folds), *out]


def job_path(out: Path, job: dict) -> Path:
    return Path(out) / job["preset"] / job["feature_set"] / job["fold"] / job["model"]


def saved_shrunk_rate(phase6a: Path, job: dict) -> tuple[dict, pd.DataFrame]:
    """Phase 6a's settings and forecasts for this cell and fold."""
    path = phase6a_path(phase6a, {**job, "labels": "recorded", "model": REFERENCE, "staged": True})
    record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if record["protocol"] != load_protocol().sha256 or record["predictions"] != sha256(path.with_suffix(".csv.gz")):
        raise SurvivalError(f"{path} does not match its record; run Phase 6a again")
    return record["settings"], read_table(path.with_suffix(".csv.gz"))


def peak_memory_mb() -> float:
    if sys.platform != "win32":
        return float("nan")

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32), *((f"v{i}", ctypes.c_size_t) for i in range(8))]
    c = Counters(cb=ctypes.sizeof(Counters))
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.v0 / 1e6


def run_job(job: dict, runs: Path, datasets: Path, prefix: str, phase6a: Path, out: Path) -> str:
    protocol, rules, started = load_protocol(), load_rules(), time.perf_counter()
    name = f"{prefix}_{job['preset']}_s{protocol.development_seed}"
    table, hashes = load_table(Path(datasets) / name, False)
    path = job_path(out, job)
    calendar = load_calendar(protocol.simulated_calendar)
    stamp = {"job": job, "data": hashes, "protocol": protocol.sha256, "rules": rules["sha256"], "calendar": calendar.sha256, "code": code_hash()}
    done, curves = path.with_suffix(".json"), path.with_suffix(".csv.gz")
    if done.is_file():
        old = json.loads(done.read_text(encoding="utf-8"))
        if all(old.get(k) == v for k, v in stamp.items()) and sha256(curves) == old["curves"]:
            return f"kept    {path.relative_to(out)}"
    fold = {f.name: f for f in protocol.folds}[job["fold"]]
    fset, model_name = job["feature_set"], job["model"]
    records, breakdowns = recorded(Path(runs) / name, Path(datasets) / name)
    ends = records.machines.set_index(records.machines["machine_id"].astype(str))["records_end"]
    full = fold_outcome(table, fold, breakdowns, ends)
    check_against_labels(table, full)
    outcome, inner, saved, extra = cut(full), [], None, {}
    if model_name == REFERENCE:
        params, saved = saved_shrunk_rate(phase6a, job)
    else:
        params, inner = tune("cox" if model_name == DIAGNOSTIC else model_name, fset, table, fold, protocol, outcome)
    model = SurvivalModel(model_name, params, fset, calendar)
    rows = fitting_rows(protocol, table, fold, fset)
    model.fit(table, rows, outcome, stages_of(protocol, table, fold, "train", fset))
    model.calibrate(table, stages_of(protocol, table, fold, "calibration", fset))
    ev = table[protocol.block_rows(table, fold, "evaluation", fset, HORIZONS[-1])]
    s = model.predict(ev)
    if saved is not None:
        both = ev[KEYS].assign(**{f"m{h}": 1 - s[:, h - 1] for h in HORIZONS}).merge(saved, on=KEYS, validate="one_to_one")
        if len(both) != len(saved) or max((both[f"m{h}"] - both[f"p{h}"]).abs().max() for h in HORIZONS) > 1e-8:
            raise SurvivalError(f"{job}: the curve does not pass through Phase 6a's saved forecasts")
    result = pd.concat([ev[KEYS].reset_index(drop=True), pd.DataFrame(s, columns=[f"s{d}" for d in DAYS])], axis=1)
    if (job["preset"], fset) == primary():
        result = pd.concat([result, pd.DataFrame(model.predict(ev, calibrated=False), columns=[f"raw{d}" for d in DAYS])], axis=1)
        if model_name in ("cox", DIAGNOSTIC):
            parts = [model.model] if model_name == "cox" else model.model.stages
            extra["coefficients"] = [dict(zip(map(str, m.prepare.get_feature_names_out()), m.model.coef_.tolist())) for m in parts]
        if model_name == "cox":
            o, m = outcome.iloc[rows], model.model
            extra["proportional_hazards"] = proportional_hazards(
                m.matrix(table.iloc[rows]), list(map(str, m.prepare.get_feature_names_out())), o["time"].to_numpy(dtype=int),
                o["event"].to_numpy(dtype=bool), m.model.coef_, table["machine_id"].iloc[rows].to_numpy(dtype=str)).to_dict("records")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table(result, curves)
    record = {**stamp, "simulated": True, "settings": params, "inner_scores": inner, "calibration": model.wrapper.calibration,
              "training_rows": len(rows), "rows": len(result), **extra, "curves": sha256(curves)}
    done.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return f"{time.perf_counter() - started:7.1f}s {peak_memory_mb():5.0f} MB {path.relative_to(out)} {params}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m survival.run", description="Fit the survival candidates (SIMULATED).")
    for a in ("runs", "datasets", "phase6a", "out"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", help="run only jobs whose path contains this text")
    args = ap.parse_args(argv)
    common = (args.runs, args.datasets, args.prefix, args.phase6a, args.out)
    try:
        require_committed()
        if not is_committed(DEFAULT_PROTOCOL):
            raise SurvivalError("protocol_v1.yaml must be committed")
        todo = [j for j in jobs() if not args.only or args.only in job_path(args.out, j).as_posix()]
        if args.workers == 1:
            for i, j in enumerate(todo, 1):
                print(f"[{i}/{len(todo)}] {run_job(j, *common)}", flush=True)
            return 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_job, j, *common) for j in todo]
            try:
                for i, f in enumerate(as_completed(futures), 1):
                    print(f"[{i}/{len(todo)}] {f.result()}", flush=True)
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
    except (SurvivalError, RunError, RecordsError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
