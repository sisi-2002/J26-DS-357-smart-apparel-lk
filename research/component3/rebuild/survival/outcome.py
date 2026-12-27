"""Time to next breakdown, and the gaps between breakdowns. Whole calendar days."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dataset.protocol import BLOCKS, HORIZONS, Fold
from dataset.records import Records, read_records
from dataset.tables import read_meta

from .plan import LAST_DAY, SurvivalError

DAY = np.timedelta64(1, "D")


def recorded(run: Path, dataset: Path) -> tuple[Records, pd.DataFrame]:
    """The run's records and its breakdown days, checked to be what the dataset was built from."""
    records = read_records(run)
    if read_meta(dataset)["source"]["files"]["events.csv"] != records.provenance["files"]["events.csv"]:
        raise SurvivalError(f"{Path(dataset).name} was not built from {Path(run).name} as it is now")
    b = records.events[records.events["event_type"] == "breakdown"]
    return records, pd.DataFrame({"machine_id": b["machine_id"].astype(str), "day": b["timestamp"].dt.normalize()})


def time_to_next(rows: pd.DataFrame, breakdowns: pd.DataFrame, end: pd.Series) -> pd.DataFrame:
    """``time`` (counted from 1: a breakdown on the landmark's own day is 1) and ``event``.

    ``end`` is the last day that may be read for each row. Without a breakdown by then, ``time`` is the
    number of days observed and the row is censored: the next breakdown comes later than that.
    """
    start, last = rows["landmark"].to_numpy("datetime64[D]"), pd.to_datetime(end).to_numpy("datetime64[D]")
    if (last < start).any():
        raise SurvivalError("a row ends before it starts")
    days = {m: np.sort(g.to_numpy("datetime64[D]")) for m, g in breakdowns.groupby("machine_id")["day"]}
    none, following = np.array([], dtype="datetime64[D]"), np.full(len(rows), np.datetime64("NaT", "D"))
    for machine, index in rows.groupby("machine_id", sort=False).indices.items():
        d = days.get(machine, none)
        i = np.searchsorted(d, start[index], side="left")
        following[index] = np.where(i < len(d), np.append(d, np.datetime64("NaT", "D"))[i], np.datetime64("NaT", "D"))
    event = following <= last  # False for NaT
    stop = np.where(event, following, last)
    return pd.DataFrame({"time": ((stop - start) / DAY).astype(int) + 1, "event": event}, index=rows.index)


def cut(outcome: pd.DataFrame, day: int = LAST_DAY) -> pd.DataFrame:
    """Nothing after ``day`` is used: later breakdowns become 'none by that day'."""
    return pd.DataFrame({"time": outcome["time"].clip(upper=day), "event": outcome["event"] & (outcome["time"] <= day)})


def fold_outcome(table: pd.DataFrame, fold: Fold, breakdowns: pd.DataFrame, records_end: pd.Series) -> pd.DataFrame:
    """Time and event for every row of a fold, each censored at its own block's end or its machine's record end."""
    block = fold.assign(table["landmark"])
    out = pd.DataFrame({"time": pd.array([pd.NA] * len(table), dtype="Int64"), "event": pd.array([pd.NA] * len(table), dtype="boolean")},
                       index=table.index)
    for name in BLOCKS:
        rows = table.loc[(block == name).fillna(False).astype(bool), ["machine_id", "landmark"]]
        block_end = pd.Timestamp(getattr(fold, name).end)
        end = rows["machine_id"].map(records_end).clip(upper=block_end)
        found = time_to_next(rows, breakdowns[breakdowns["day"] <= block_end], end)
        out.loc[rows.index, "time"], out.loc[rows.index, "event"] = found["time"].to_numpy(), found["event"].to_numpy()
    return out


def check_against_labels(table: pd.DataFrame, outcome: pd.DataFrame, suffix: str = "") -> None:
    known = outcome["time"].notna()
    for h in HORIZONS:
        y = table.loc[known, f"y{h}{suffix}"]
        mine = (outcome.loc[known, "event"] & (outcome.loc[known, "time"] <= h)).astype(int)
        if (y.notna() & (y.fillna(-1).astype(int) != mine)).any():
            raise SurvivalError(f"time to next breakdown does not reproduce y{h}{suffix}")


def gaps(breakdowns: pd.DataFrame, machines: pd.DataFrame, before) -> pd.DataFrame:
    """One row per recorded breakdown before ``before``: days to the machine's next one, or censored."""
    last_day = pd.Timestamp(before) - pd.Timedelta(days=1)
    info = machines.assign(machine_id=machines["machine_id"].astype(str)).set_index("machine_id")
    b = breakdowns[breakdowns["day"] <= last_day].sort_values(["machine_id", "day"], kind="stable").reset_index(drop=True)
    following = b.groupby("machine_id")["day"].shift(-1)
    end = b["machine_id"].map(info["records_end"]).clip(upper=last_day)
    if (b["day"] > end).any():
        raise SurvivalError("a breakdown lies outside its machine's record window")
    return pd.DataFrame({"machine_id": b["machine_id"], "machine_type": b["machine_id"].map(info["machine_type"]),
                         "gap": (following.fillna(end) - b["day"]).dt.days, "event": following.notna()})
