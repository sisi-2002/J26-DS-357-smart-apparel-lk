"""The committed analysis plan, and the refitted Phase 6a model every part starts from."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from comparison.hazard import HazardModel, stage_rows
from comparison.report import load_predictions
from dataset.protocol import HORIZONS, Fold, Protocol, is_committed

PLAN = Path(__file__).resolve().parents[1] / "protocol" / "reliability_v1.yaml"
MODEL, FEATURE_SET = "shrunk_rate", "breakdown_only"
RECORDED = {h: f"y{h}" for h in HORIZONS}


class PlanError(RuntimeError):
    pass


@lru_cache(maxsize=None)
def load_plan(path: Path = PLAN) -> dict:
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    raw = yaml.safe_load(data)
    if raw["scope"]["model"] != MODEL or raw["scope"]["feature_set"] != FEATURE_SET:
        raise PlanError(f"{path.name} describes another model or feature set")
    raw["sha256"] = hashlib.sha256(data).hexdigest()
    return raw


def require_committed(path: Path = PLAN) -> None:
    if not is_committed(path):
        raise PlanError(f"{path.name} must be committed, unchanged, before any result is computed")


@dataclass(frozen=True)
class FoldFit:
    """One fold of one preset: the model, its evaluation rows (with labels) and its forecasts."""
    fold: Fold
    table: pd.DataFrame  # the whole preset
    rows: pd.DataFrame  # evaluation rows
    model: HazardModel
    p: np.ndarray  # calibrated p7, p14, p30


def fit_fold(protocol: Protocol, table: pd.DataFrame, fold: Fold, k: float) -> FoldFit:
    model = HazardModel(MODEL, {"k": k}, FEATURE_SET)
    model.fit(table, stage_rows(protocol, table, fold, "train", FEATURE_SET, RECORDED))
    model.calibrate(table, stage_rows(protocol, table, fold, "calibration", FEATURE_SET, RECORDED))
    rows = table[protocol.block_rows(table, fold, "evaluation", FEATURE_SET, HORIZONS[-1])].reset_index(drop=True)
    return FoldFit(fold, table, rows, model, model.predict(rows))


def refit_saved(protocol: Protocol, table: pd.DataFrame, results: Path, preset: str) -> list[FoldFit]:
    """Refit Phase 6a's selected model from its saved settings, and stop unless it gives the saved forecasts."""
    saved = load_predictions(results, table, protocol, preset, FEATURE_SET, MODEL)
    fits = []
    for fold in protocol.folds:
        fit = fit_fold(protocol, table, fold, saved[fold.name].attrs["record"]["settings"]["k"])
        before = saved[fold.name].sort_values(["machine_id", "landmark"])[[f"p{h}" for h in HORIZONS]].to_numpy()
        now = pd.DataFrame(fit.p, index=pd.MultiIndex.from_frame(fit.rows[["machine_id", "landmark"]])).sort_index().to_numpy()
        if before.shape != now.shape or np.abs(before - now).max() > 1e-8:
            raise PlanError(f"{preset} {fold.name}: the refitted model does not reproduce the saved predictions")
        fits.append(fit)
    return fits


def mean_interval(values: np.ndarray, machines: np.ndarray, weights: np.ndarray, names: np.ndarray,
                  keep: Optional[np.ndarray] = None) -> tuple[float, float, float]:
    """Mean over rows with a 95% interval from resampled machines. ``weights``: draws x machines."""
    keep = np.ones(len(values), dtype=bool) if keep is None else keep
    code = np.searchsorted(names, machines[keep])
    total, n = np.bincount(code, values[keep], len(names)), np.bincount(code, minlength=len(names))
    size = weights @ n
    draws = np.divide(weights @ total, size, out=np.full(len(size), np.nan), where=size > 0)
    low, high = np.nanquantile(draws, [0.025, 0.975])
    return float(values[keep].mean()), float(low), float(high)
