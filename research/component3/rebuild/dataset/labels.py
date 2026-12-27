"""Labels: at least one breakdown on days t .. t+h-1, i.e. in [t, t+h) with t at 00:00."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .protocol import HORIZONS


def breakdown_labels(rows: pd.DataFrame, events: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Add y7/y14/y30 (+ suffix) to the row keys. Missing where the row is not eligible for h.

    ``rows`` has machine_id, landmark and eligible_h; ``events`` is one events table, recorded
    or true. Only its breakdowns are used.
    """
    breakdowns = events[events["event_type"] == "breakdown"]
    times = {m: np.sort(g.to_numpy()) for m, g in breakdowns.groupby("machine_id")["timestamp"]}
    none = np.array([], dtype="datetime64[ns]")
    out = rows[["machine_id", "landmark"]].copy()
    label = {h: np.zeros(len(rows), dtype=bool) for h in HORIZONS}
    landmarks = rows["landmark"].to_numpy()
    for machine, index in rows.groupby("machine_id", sort=False).indices.items():
        ts, t = times.get(machine, none), landmarks[index]
        first = np.searchsorted(ts, t, side="left")  # an event at exactly t is in the window
        for h in HORIZONS:
            label[h][index] = np.searchsorted(ts, t + np.timedelta64(h, "D"), side="left") > first
    for h in HORIZONS:
        out[f"y{h}{suffix}"] = pd.array(label[h], dtype="Int8")
        out.loc[~rows[f"eligible_{h}"], f"y{h}{suffix}"] = pd.NA
    return out
