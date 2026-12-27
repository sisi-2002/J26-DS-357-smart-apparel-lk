"""Build weekly features and recorded labels from run or import folders.

    python -m dataset.build --source simulator/runs/simulated_v1_calibrated_typical_s42 --out datasets
    python -m dataset.build --source factory_data/import_1 --out datasets [--calendar CALENDAR.yaml]

Writes one folder per source: features.csv.gz, labels_recorded.csv.gz and dataset_meta.json.
Labels from the hidden truth are written by a separate command, dataset.truth_labels.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from canonical import CanonicalValidationError

from .calendars import CalendarError, FactoryCalendar, load_calendar
from .features import EVIDENCE_COLUMNS, FEATURE_SETS, compute_features, usable_feature_sets
from .labels import breakdown_labels
from .landmarks import dropped_by_early_record_end, eligible_landmarks
from .protocol import HORIZONS, Protocol, ProtocolError, is_committed, load_protocol, refuse_reserved_seed
from .records import Records, RecordsError, read_records
from .tables import new_folder, write_meta, write_table


@dataclass(frozen=True)
class Dataset:
    name: str
    features: pd.DataFrame
    labels: pd.DataFrame  # keys, eligible_h, closure_h, y_h
    meta: dict


def build_dataset(records: Records, protocol: Protocol, calendar: Optional[FactoryCalendar] = None, *,
                  final_evaluation: bool = False) -> Dataset:
    simulated = records.data_source == "simulated"
    last_day = None
    if simulated:
        seed = records.provenance["seed"]
        refuse_reserved_seed(seed, final_evaluation=final_evaluation)
        if seed not in protocol.reserved_seeds:
            last_day = protocol.development_end  # the development seed's final period is never written
    mode = protocol.eligibility_mode(records.data_source)
    grid = dict(anchor=protocol.first_landmark, step_days=protocol.step_days)
    rows = eligible_landmarks(records.machines, mode=mode, last_label_day=last_day, **grid)
    if rows.empty:
        raise RecordsError(f"{records.name}: no eligible landmark; the record windows are too short")

    features = compute_features(records.machines, records.events, records.event_types_recorded, rows, calendar)
    labels = rows.copy()
    for h in HORIZONS:
        labels[f"closure_{h}"] = pd.NA if calendar is None else calendar.has_closure(rows["landmark"], h)
    y = breakdown_labels(rows, records.events)
    labels = pd.concat([labels, y.drop(columns=["machine_id", "landmark"])], axis=1)

    prefix = "simulated_" if simulated else f"{records.data_source}_"
    name = records.name if records.name.startswith(prefix) else prefix + records.name
    meta = {
        "name": name,
        "data_source": records.data_source,
        "simulated": simulated,
        "protocol": {"name": protocol.name, "sha256": protocol.sha256, "committed": is_committed(protocol.path)},
        "event_types_recorded": list(records.event_types_recorded),
        "fields_not_kept": list(records.fields_not_kept),
        "calendar": None if calendar is None else {"name": calendar.name, "sha256": calendar.sha256},
        "usable_feature_sets": list(usable_feature_sets(calendar is not None)),
        "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()},
        "evidence_columns": list(EVIDENCE_COLUMNS),
        "eligibility": mode,
        "last_label_day": None if last_day is None else str(last_day),
        "machines": {"in_source": len(records.machines), "with_landmarks": int(rows["machine_id"].nunique())},
        "rows": len(rows),
        "rows_per_horizon": {str(h): int(rows[f"eligible_{h}"].sum()) for h in HORIZONS},
        "landmarks_lost_to_early_record_end": None if last_day is None else dropped_by_early_record_end(
            records.machines, rows, last_label_day=last_day, **grid),
        "source": records.provenance,
    }
    return Dataset(name, features, labels, meta)


def write_dataset(ds: Dataset, out: Path, *, overwrite: bool = False) -> Path:
    folder = new_folder(Path(out) / ds.name, overwrite)
    write_table(ds.features, folder / "features.csv.gz")
    write_table(ds.labels, folder / "labels_recorded.csv.gz")
    write_meta(ds.meta, folder)
    return folder


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dataset.build", description="Weekly features and recorded labels.")
    ap.add_argument("--source", required=True, nargs="+", type=Path, help="simulator run or factory import folder(s)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--calendar", type=Path,
                    help="planned factory calendar; simulated data uses the protocol's own calendar")
    ap.add_argument("--final-evaluation", action="store_true", help="allow a reserved seed; final evaluation only")
    ap.add_argument("--overwrite", action="store_true", help="replace existing dataset folders")
    args = ap.parse_args(argv)
    try:
        protocol = load_protocol()
        for source in args.source:
            records = read_records(source)
            if records.data_source == "simulated" and args.calendar:
                raise CalendarError("simulated data always uses the protocol's calendar; drop --calendar")
            path = protocol.simulated_calendar if records.data_source == "simulated" else args.calendar
            ds = build_dataset(records, protocol, load_calendar(path) if path else None,
                               final_evaluation=args.final_evaluation)
            folder = write_dataset(ds, args.out, overwrite=args.overwrite)
            n = ds.meta["rows_per_horizon"]
            print(f"{ds.name}: {ds.meta['machines']['with_landmarks']} machines, rows for 7/14/30 days: "
                  f"{n['7']}/{n['14']}/{n['30']} -> {folder}")
            if ds.meta["calendar"] is None:
                print("  no calendar: only breakdown_only_nocal can be used")
    except (CalendarError, CanonicalValidationError, ProtocolError, RecordsError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
