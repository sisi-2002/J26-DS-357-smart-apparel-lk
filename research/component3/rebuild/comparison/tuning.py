"""Tuning inside the training block, in time order (candidates_v1.yaml: tuning)."""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from dataset.protocol import HORIZONS, Block, Fold, Protocol

from .candidates import load_candidates
from .hazard import HazardModel, stage_rows


def inner_splits(train: Block) -> list[tuple[Block, Block]]:
    """(earlier weeks, quarter) for the last two whole quarters of the training block."""
    last = pd.Period(pd.Timestamp(train.end), freq="Q")
    if last.end_time.date() != train.end:
        raise ValueError("the training block must end with a quarter")
    out = []
    for quarter in (last - 1, last):
        start = quarter.start_time
        out.append((Block(train.start, (start - pd.Timedelta(days=1)).date()), Block(start.date(), quarter.end_time.date())))
    return out


def tune(name: str, feature_set: str, frame: pd.DataFrame, fold: Fold, protocol: Protocol,
         labels: Mapping[int, str]) -> tuple[dict, list[dict]]:
    """The best setting by mean inner Brier, and the score of every setting."""
    grid = load_candidates()["models"][name]["grid"]
    if len(grid) == 1:
        return dict(grid[0]), []
    staged = stage_rows(protocol, frame, fold, "train", feature_set, labels)
    every = stage_rows(protocol, frame, fold, "train", feature_set, labels, staged=False)
    splits = []
    for earlier, quarter in inner_splits(fold.train):
        a, b = earlier.mask(frame["landmark"]).to_numpy(), quarter.mask(frame["landmark"]).to_numpy()
        splits.append(({h: i[a[i]] for h, i in staged.items()}, {h: i[b[i]] for h, i in every.items()}))
    table = []
    for params in grid:
        parts = []
        for fit_rows, score_rows in splits:
            model = HazardModel(name, params, feature_set, labels).fit(frame, fit_rows)
            for k, h in enumerate(HORIZONS):
                part = frame.iloc[score_rows[h]]
                p = model.predict(part, calibrated=False)[:, k]
                parts.append(float(np.mean((p - part[labels[h]].to_numpy(dtype=float)) ** 2)))
        table.append({**params, "inner_brier": float(np.mean(parts))})
    best = min(range(len(grid)), key=lambda i: table[i]["inner_brier"])  # first listed wins an exact tie
    return dict(grid[best]), table
