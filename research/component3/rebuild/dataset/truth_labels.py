"""True labels and true risk for a SIMULATED dataset, in a folder of their own.

    python -m dataset.truth_labels --run simulator/runs/RUN --dataset datasets/RUN

The only module here that reads ground_truth/. Its output is for evaluation and for the
declared diagnostic (protocol: comparisons_between_presets). It is never a model feature,
and it does not exist for a real factory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from .labels import breakdown_labels
from .protocol import HORIZONS
from .tables import new_folder, read_meta, read_table, write_meta, write_table

NOTICE = ("SIMULATED GROUND TRUTH. For evaluation and the declared diagnostic only; never a model feature. "
          "Impossible to obtain in a real factory.")


class TruthError(ValueError):
    pass


def true_labels(rows: pd.DataFrame, true_events: pd.DataFrame, risk: pd.DataFrame) -> pd.DataFrame:
    """Keys, y_h_true and p_h_true, one row per dataset row."""
    out = breakdown_labels(rows, true_events, suffix="_true")
    risk = risk.rename(columns={"date": "landmark"})[["machine_id", "landmark", *(f"p{h}_true" for h in HORIZONS)]]
    merged = out.merge(risk, on=["machine_id", "landmark"], how="left", validate="one_to_one")
    if merged[[f"p{h}_true" for h in HORIZONS]].isna().any(axis=None):
        raise TruthError("true risk is missing for some rows")
    return merged


def build_truth(run: Path, dataset: Path) -> tuple[pd.DataFrame, dict]:
    run, dataset = Path(run), Path(dataset)
    meta = read_meta(dataset)
    run_meta = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))
    if meta["data_source"] != "simulated" or run_meta.get("data_source") != "simulated":
        raise TruthError("true labels exist only for simulated data")
    if meta["source"]["files"]["events.csv"] != run_meta["files"]["events.csv"]:
        raise TruthError(f"{dataset.name} was not built from {run.name} as it is now; build the dataset again")
    names = ("ground_truth/true_events.csv", "ground_truth/true_risk.csv.gz")
    for name in names:
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != run_meta["files"][name]:
            raise TruthError(f"{name} does not match the hash in run_meta.json")
    events = pd.read_csv(run / names[0], usecols=["machine_id", "timestamp", "event_type"], parse_dates=["timestamp"])
    risk = pd.read_csv(run / names[1], parse_dates=["date"])
    rows = read_table(dataset / "labels_recorded.csv.gz")
    out = {"name": f"{meta['name']}_truth", "notice": NOTICE, "simulated": True, "data_source": "simulated",
           "dataset": meta["name"], "protocol": meta["protocol"], "seed": meta["source"]["seed"],
           "preset": meta["source"]["preset"], "files": {n: run_meta["files"][n] for n in names}}
    return true_labels(rows, events, risk), out


def true_breakdowns(run: Path) -> pd.DataFrame:
    """Every true breakdown inside the record windows, and whether it was written down.

    For the exact and audited share of logged breakdowns (protocol/reliability_v1.yaml, part C).
    """
    run = Path(run)
    files = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))["files"]
    names = ("ground_truth/true_events.csv", "ground_truth/recording_log.csv")
    for name in names:
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != files[name]:
            raise TruthError(f"{name} does not match the hash in run_meta.json")
    events = pd.read_csv(run / names[0], usecols=["event_id", "machine_id", "timestamp", "event_type"], parse_dates=["timestamp"])
    log = pd.read_csv(run / names[1], usecols=["event_id", "logged", "in_record_window"])
    out = events[events["event_type"] == "breakdown"].merge(log, on="event_id", how="left", validate="one_to_one")
    if out["logged"].isna().any():
        raise TruthError("recording_log.csv does not cover every true breakdown")
    out = out[out["in_record_window"].astype(bool)]
    return pd.DataFrame({"machine_id": out["machine_id"].astype(str), "day": out["timestamp"].dt.normalize(),
                         "logged": out["logged"].astype(bool)}).reset_index(drop=True)


def hidden_quality(run: Path) -> pd.Series:
    """The simulator's lasting hidden quality per machine (frailty; higher = more breakdowns).

    For the truth check of the explanations (protocol/explanations_v1.yaml, part 3).
    """
    run, name = Path(run), "ground_truth/machine_latent.csv"
    files = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))["files"]
    if hashlib.sha256((run / name).read_bytes()).hexdigest() != files[name]:
        raise TruthError(f"{name} does not match the hash in run_meta.json")
    d = pd.read_csv(run / name, usecols=["machine_id", "frailty"], dtype={"machine_id": str})
    return d.set_index("machine_id")["frailty"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dataset.truth_labels", description=NOTICE)
    ap.add_argument("--run", required=True, type=Path, help="simulator run folder")
    ap.add_argument("--dataset", required=True, type=Path, help="dataset folder built from that run")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    try:
        table, meta = build_truth(args.run, args.dataset)
        folder = new_folder(args.dataset.parent / meta["name"], args.overwrite)
    except (TruthError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    write_table(table, folder / "labels_true.csv.gz")
    write_meta(meta, folder)
    print(f"{len(table)} rows of SIMULATED ground truth -> {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
