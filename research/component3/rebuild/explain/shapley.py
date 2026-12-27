"""Exact Shapley values of the selected model over three groups: type, own record, planned working days."""
from __future__ import annotations

from itertools import combinations
from math import factorial
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from comparison.hazard import HazardModel, _log_odds
from dataset.protocol import HORIZONS

from .plan import GROUPS, ExplainError

AVERAGE_TYPE = "(average of all types)"


def as_comparison(model: HazardModel, frame: pd.DataFrame, keep: frozenset, normal: Mapping[int, float]) -> pd.DataFrame:
    """The rows with every group outside ``keep`` taken from the comparison machine."""
    rate = model.model
    out = frame.copy()
    if "type" not in keep:
        if AVERAGE_TYPE in rate.type_rate:
            raise ExplainError(f"{AVERAGE_TYPE!r} is used as a machine type")
        out["machine_type"] = AVERAGE_TYPE  # an unknown type gets the average rate of all machines
    if "record" not in keep:
        out["bd_count_all"] = average_breakdowns(model, frame)
    if "calendar" not in keep:
        for h in HORIZONS:
            out[f"working_days_next_{h}"] = float(normal[h])
    return out


def average_breakdowns(model: HazardModel, frame: pd.DataFrame) -> np.ndarray:
    """What an average machine has in the same number of days observed."""
    return model.model.overall * frame["days_observed"].to_numpy(dtype=float)


def own_share(model: HazardModel, frame: pd.DataFrame) -> np.ndarray:
    days = frame["days_observed"].to_numpy(dtype=float)
    return days / (days + model.model.k)


def stage_log_odds(model: HazardModel, frame: pd.DataFrame) -> np.ndarray:
    """Calibrated log-odds of each stage: the scale on which SHAP adds up for the learned models."""
    raw = _log_odds(model.model.predict(frame))
    return np.column_stack([c["intercept"] + c["slope"] * raw[:, k] for k, c in enumerate(model.calibration.values())])


def shapley(model: HazardModel, frame: pd.DataFrame, normal: Mapping[int, float],
            value: Callable[[HazardModel, pd.DataFrame], np.ndarray] = HazardModel.predict) -> tuple[np.ndarray, np.ndarray]:
    """(comparison machine's value (rows, 3), contributions (rows, 3, groups)) from all 8 combinations."""
    n = len(GROUPS)
    v = {frozenset(s): value(model, as_comparison(model, frame, frozenset(s), normal))
         for size in range(n + 1) for s in combinations(GROUPS, size)}
    phi = np.zeros((*v[frozenset()].shape, n))
    for i, g in enumerate(GROUPS):
        for s in (s for s in v if g not in s):
            phi[..., i] += factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n) * (v[s | {g}] - v[s])
    return v[frozenset()], phi
