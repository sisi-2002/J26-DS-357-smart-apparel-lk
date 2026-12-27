"""Group importance, permutation importance and stability (explanations_v1.yaml, part 2)."""
from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from comparison.hazard import HazardModel, stage_rows
from comparison.metrics import machine_draws
from dataset.protocol import HORIZONS, Fold, Protocol
from reliability.plan import RECORDED

from .learned import group_of, group_shap
from .plan import GROUPS, SELECTED
from .shapley import shapley, stage_log_odds


def training_rows(protocol: Protocol, table: pd.DataFrame, fold: Fold, feature_set: str) -> dict[int, np.ndarray]:
    return stage_rows(protocol, table, fold, "train", feature_set, RECORDED)


def contributions(model: HazardModel, frame: pd.DataFrame, training: Mapping[int, pd.DataFrame]) -> np.ndarray:
    """(rows, stages, groups) on calibrated log-odds, against the average training week. An uncalibrated model keeps its own log-odds."""
    if not hasattr(model, "calibration"):
        model.calibration = {str(h): {"slope": 1.0, "intercept": 0.0} for h in HORIZONS}
    if model.name != SELECTED:
        return group_shap(model, frame, training)[0]
    average = {h: float(training[HORIZONS[0]][f"working_days_next_{h}"].mean()) for h in HORIZONS}
    return shapley(model, frame, average, stage_log_odds)[1]


def importance(phi: np.ndarray, code: np.ndarray | None = None, weights: np.ndarray | None = None) -> np.ndarray:
    """Mean |contribution|, (stages, groups); or one per draw of machines, (draws, stages, groups)."""
    size = np.abs(phi)
    if weights is None:
        return size.mean(axis=0)
    total = np.zeros((weights.shape[1], *phi.shape[1:]))
    np.add.at(total, code, size)
    n = weights @ np.bincount(code, minlength=weights.shape[1])
    return np.tensordot(weights, total, axes=1) / n[:, None, None]


def permutation_importance(model: HazardModel, rows: pd.DataFrame, repeats: int, seed: int) -> np.ndarray:
    """(repeats, horizons, groups): rise in Brier when a group's columns are shuffled together across the rows."""
    y = rows[[RECORDED[h] for h in HORIZONS]].to_numpy(dtype=float)
    brier = lambda d: ((model.predict(d) - y) ** 2).mean(axis=0)  # noqa: E731
    base, out = brier(rows), np.zeros((repeats, len(HORIZONS), len(GROUPS)))
    rng = np.random.default_rng(seed)
    for r in range(repeats):
        for i, g in enumerate(GROUPS):
            order, columns = rng.permutation(len(rows)), [c for c in model.features if group_of(c) == g]
            shuffled = rows.copy()
            shuffled[columns] = rows[columns].iloc[order].to_numpy() if g == "type" else rows[columns].to_numpy(dtype=float)[order]
            out[r, :, i] = brier(shuffled) - base
    return out


def redrawn(table: pd.DataFrame, rows: Mapping[int, np.ndarray], weights: np.ndarray, names: np.ndarray) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Training rows of machines drawn with replacement. A machine drawn twice counts as two machines."""
    first = rows[HORIZONS[0]]  # contains the rows of the later stages
    times = weights[np.searchsorted(names, table["machine_id"].iloc[first].to_numpy(dtype=str))]
    copy = np.concatenate([np.full((times > j).sum(), j) for j in range(times.max())])
    where = np.concatenate([first[times > j] for j in range(times.max())])
    out = table.iloc[where].reset_index(drop=True)
    out["machine_id"] = out["machine_id"].astype(str) + "#" + pd.Series(copy).astype(str)
    return out, {h: np.flatnonzero(np.isin(where, i)) for h, i in rows.items()}


def refit_importance(protocol: Protocol, table: pd.DataFrame, fold: Fold, model: HazardModel, feature_set: str, rows: pd.DataFrame,
                     number: int, seed: int) -> np.ndarray:
    """(refits, stages, groups) on the same evaluation rows. Not recalibrated: that multiplies a stage's groups alike."""
    index = training_rows(protocol, table, fold, feature_set)
    names = np.unique(table["machine_id"].iloc[index[HORIZONS[0]]].to_numpy(dtype=str))
    out = []
    for w in machine_draws(names, number, seed):
        frame, parts = redrawn(table, index, w, names)
        again = HazardModel(model.name, model.params, feature_set).fit(frame, parts)
        out.append(importance(contributions(again, rows, {h: frame.iloc[i] for h, i in parts.items()})))
    return np.array(out)


def largest(values: np.ndarray) -> list[str]:
    """Name of the largest group in every stage, from (stages, groups)."""
    return [GROUPS[i] for i in np.argmax(values, axis=1)]


def record_above_type(values: np.ndarray) -> np.ndarray:
    return values[..., GROUPS.index("record")] > values[..., GROUPS.index("type")]


def orders(values: np.ndarray) -> Iterable[str]:
    return [" > ".join(GROUPS[i] for i in np.argsort(-v, kind="stable")) for v in values]
