"""Fit the candidates on the development folds and save their predictions.

    python -m comparison.run --stage primary --datasets datasets --prefix simulated_v1_calibrated --out comparison/results
    python -m comparison.run --stage cells ...       after the primary selection has been saved
    python -m comparison.run --stage diagnostic ...  true-label training, selected model only

Reads recorded labels only; the diagnostic stage is the one exception. Knows no other seed or
period than the development folds. Each model, cell and fold is one job with its own files, so an
interrupted run continues where it stopped, and results do not depend on the number of workers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # one thread per model, set before the numeric libraries load

import pandas as pd  # noqa: E402

from dataset.features import FEATURE_SETS  # noqa: E402
from dataset.protocol import DEFAULT_PROTOCOL, HORIZONS, is_committed, load_protocol  # noqa: E402
from dataset.tables import read_meta, read_table, write_table  # noqa: E402

from .candidates import CANDIDATES, LEARNED, MODELS, load_candidates  # noqa: E402

KEYS = ["machine_id", "landmark"]
CODE = ("hazard.py", "tuning.py", "run.py", "candidates.py", "../dataset/protocol.py", "../dataset/features.py")


class RunError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash() -> str:
    h = hashlib.sha256()
    for name in CODE:
        h.update((Path(__file__).parent / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


@lru_cache(maxsize=1)  # one preset at a time, to keep memory low
def load_table(folder: Path, truth: bool) -> tuple[pd.DataFrame, dict[str, str]]:
    protocol = load_protocol()
    meta = read_meta(folder)
    if meta["protocol"]["sha256"] != protocol.sha256:
        raise RunError(f"{folder.name} was built under another version of the protocol; build it again")
    if meta["source"]["seed"] != protocol.development_seed:
        raise RunError(f"{folder.name}: only the development seed may be used here")
    files = [folder / "features.csv.gz", folder / "labels_recorded.csv.gz"]
    if truth:
        files.append(folder.with_name(folder.name + "_truth") / "labels_true.csv.gz")
    table = read_table(files[0])
    for path in files[1:]:
        table = table.merge(read_table(path), on=KEYS, validate="one_to_one")
    if len(table) != meta["rows"]:
        raise RunError(f"{folder.name}: tables do not line up")
    return table, {f"{p.parent.name}/{p.name}": sha256(p) for p in files}


def job_path(out: Path, job: dict) -> Path:
    kind = job["model"] + ("" if job["staged"] else "_separate")
    return Path(out) / f"{job['labels']}_labels" / job["preset"] / job["feature_set"] / job["fold"] / kind


def run_job(job: dict, folder: Path, out: Path) -> str:
    """Tune, fit, calibrate and predict one model on one fold of one cell."""
    from .hazard import HazardModel, stage_rows
    from .tuning import tune

    protocol, started = load_protocol(), time.perf_counter()
    truth = job["labels"] == "true"
    table, hashes = load_table(Path(folder), truth)
    path = job_path(out, job)
    stamp = {"job": job, "data": hashes, "protocol": protocol.sha256, "candidates": load_candidates()["sha256"],
             "code": code_hash()}
    done = path.with_suffix(".json")
    if done.is_file():
        old = json.loads(done.read_text(encoding="utf-8"))
        if all(old.get(k) == v for k, v in stamp.items()) and sha256(path.with_suffix(".csv.gz")) == old["predictions"]:
            return f"kept    {path.relative_to(out)}"
    fold = {f.name: f for f in protocol.folds}[job["fold"]]
    labels = {h: f"y{h}" + ("_true" if truth else "") for h in HORIZONS}
    name, fset, staged = job["model"], job["feature_set"], job["staged"]
    params, inner = tune(name, fset, table, fold, protocol, labels)  # the separate check reuses the staged settings
    model = HazardModel(name, params, fset, labels, staged)
    model.fit(table, stage_rows(protocol, table, fold, "train", fset, labels, staged))
    model.calibrate(table, stage_rows(protocol, table, fold, "calibration", fset, labels, staged))
    rows = [protocol.block_rows(table, fold, "evaluation", fset, h) for h in HORIZONS]
    if not all((r == rows[0]).all() for r in rows):
        raise RunError("simulated data must have one evaluation cohort for all horizons")
    ev = table[rows[0]]
    result = ev[KEYS].copy()
    for label, calibrated in (("p", True), ("raw", False)):
        p = model.predict(ev, calibrated)
        for k, h in enumerate(HORIZONS):
            result[f"{label}{h}"] = p[:, k]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table(result, path.with_suffix(".csv.gz"))
    record = {**stamp, "simulated": True, "settings": params, "inner_scores": inner, "calibration": model.calibration,
              "rows": len(result), "seconds": round(time.perf_counter() - started, 1),
              "predictions": sha256(path.with_suffix(".csv.gz"))}
    done.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return f"{record['seconds']:7.1f}s {path.relative_to(out)} {params}"


def jobs_for(stage: str, out: Path) -> list[dict]:
    protocol = load_protocol()
    cell = protocol.raw["selection"]["cell"]
    primary = (cell["preset"], cell["feature_set"])
    folds = [f.name for f in protocol.folds]

    def make(cells, models, labels="recorded", staged=True):
        return [{"labels": labels, "preset": p, "feature_set": s, "fold": f, "model": m, "staged": staged}
                for p, s in cells for f in folds for m in models]

    if stage == "primary":
        return make([primary], MODELS) + make([primary], LEARNED, staged=False)
    selection = Path(out) / "selection.json"
    if not selection.is_file():
        raise RunError("run the primary cell and save its selection first (comparison.report --select)")
    cells = [(p, s) for p in protocol.presets for s in FEATURE_SETS]
    if stage == "cells":
        return make([c for c in cells if c != primary], MODELS)
    winner = json.loads(selection.read_text(encoding="utf-8"))["winner"]
    return make(cells, [winner], labels="true")


def run_all(jobs: list[dict], datasets: Path, prefix: str, out: Path, workers: int) -> None:
    seed = load_protocol().development_seed
    folder = {j["preset"]: Path(datasets) / f"{prefix}_{j['preset']}_s{seed}" for j in jobs}
    if workers == 1:
        for i, j in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {run_job(j, folder[j['preset']], out)}", flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_job, j, folder[j["preset"]], out) for j in jobs]
        try:
            for i, f in enumerate(as_completed(futures), 1):
                print(f"[{i}/{len(jobs)}] {f.result()}", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def environment() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()

    packages = ("numpy", "pandas", "scikit-learn", "scipy", "xgboost")
    return {"python": platform.python_version(), **{p: version(p) for p in packages}, "git_commit": git("rev-parse", "HEAD"),
            "uncommitted_code": bool(git("status", "--porcelain", "--", ".", "../dataset"))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m comparison.run", description="Fit the candidates on the development folds.")
    ap.add_argument("--stage", required=True, choices=("primary", "cells", "diagnostic"))
    ap.add_argument("--datasets", required=True, type=Path)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    try:
        for path in (DEFAULT_PROTOCOL, CANDIDATES):
            if not is_committed(path):
                raise RunError(f"{path.name} must be committed before any model is run")
        jobs = jobs_for(args.stage, args.out)
        args.out.mkdir(parents=True, exist_ok=True)
        run_all(jobs, args.datasets, args.prefix, args.out, args.workers)
        (args.out / f"environment_{args.stage}.json").write_text(json.dumps(environment(), indent=2) + "\n", encoding="utf-8")
    except (RunError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
