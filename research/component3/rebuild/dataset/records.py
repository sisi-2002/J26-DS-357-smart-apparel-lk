"""Read recorded data from a simulator run or factory import folder.

This is the only way recorded data enters the feature code. It opens exactly three files
(machines.csv, events.csv and one metadata file) and never anything under ground_truth/.
Two leaks of the hidden truth are closed here:

* run_meta.json also holds true event counts and rates, so only listed keys are copied;
* a recorded event_id keeps the true event's number, so gaps would show how many events
  were never written down. The column is dropped.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from canonical import validate_tables

META_FILES = ("run_meta.json", "import_meta.json")
RECORDING_KEYS = ("event_types_recorded", "fields_not_kept")
RUN_KEYS = ("run_id", "seed", "preset", "config_name", "config_sha256", "simulator_version", "emitted_period")
IMPORT_KEYS = ("inputs", "options", "weeks_without_entries")
IMPORT_COUNT_KEYS = ("book_rows", "breakdowns", "held_rows", "book_rows_without_machine_number", "unknown_machine_type")


class RecordsError(ValueError):
    pass


@dataclass(frozen=True)
class Records:
    name: str
    data_source: str
    machines: pd.DataFrame
    events: pd.DataFrame  # without event_id
    event_types_recorded: tuple[str, ...]
    fields_not_kept: tuple[str, ...]
    provenance: dict


def _read_csv(path: Path, dates: list[str], numbers: list[str]) -> tuple[pd.DataFrame, str]:
    if not path.is_file():
        raise RecordsError(f"{path.name} not found in {path.parent}")
    # Only an empty cell is missing: a free-text problem such as "NA" or "none" stays as written.
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")
    for col in dates:
        df[col] = pd.to_datetime(df[col])
    for col in numbers:
        df[col] = pd.to_numeric(df[col]).astype(float)
    return df, hashlib.sha256(path.read_bytes()).hexdigest()


def read_records(folder: Path) -> Records:
    folder = Path(folder)
    found = [n for n in META_FILES if (folder / n).is_file()]
    if len(found) != 1:
        raise RecordsError(f"{folder}: expected exactly one of {list(META_FILES)}, found {found}")
    meta = json.loads((folder / found[0]).read_text(encoding="utf-8"))
    recording = {k: meta.get("recording", {}).get(k) for k in RECORDING_KEYS}
    if not recording["event_types_recorded"]:
        raise RecordsError(f"{found[0]}: recording.event_types_recorded is missing. Without it an unrecorded event "
                           "type would look like zero events. Generate or import the data again.")

    machines, sha_m = _read_csv(folder / "machines.csv", ["install_date", "records_start", "records_end"],
                                ["hours_per_day"])
    events, sha_e = _read_csv(folder / "events.csv", ["timestamp", "end_time"],
                              ["downtime_min", "wait_min", "repair_min"])
    validate_tables(machines, events).raise_if_invalid()
    blank = machines.loc[machines[["records_start", "records_end"]].isna().any(axis=1), "machine_id"]
    if len(blank):
        raise RecordsError(f"{len(blank)} machine(s) have no complete record window, e.g. {blank.iloc[0]!r}; "
                           "outside a window nothing is known, so no features or labels can be built")
    sources = set(machines["data_source"])
    if sources != {meta.get("data_source")}:
        raise RecordsError(f"tables say data_source {sorted(sources)}, {found[0]} says {meta.get('data_source')!r}")
    types = tuple(recording["event_types_recorded"])
    extra = set(events["event_type"]) - set(types)
    if extra:
        raise RecordsError(f"events.csv has {sorted(extra)} but {found[0]} says only {list(types)} are recorded")

    simulated = found[0] == "run_meta.json"
    provenance = {k: meta[k] for k in (RUN_KEYS if simulated else IMPORT_KEYS) if k in meta}
    if not simulated:
        provenance["import_counts"] = {k: meta.get("counts", {}).get(k) for k in IMPORT_COUNT_KEYS}
    provenance["files"] = {"machines.csv": sha_m, "events.csv": sha_e}
    return Records(folder.name, meta["data_source"], machines, events.drop(columns="event_id"), types,
                   tuple(recording["fields_not_kept"] or ()), provenance)
