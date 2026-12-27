"""The committed rules (protocol/explanations_v1.yaml), and Phase 6a's models refitted from their saved settings."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from comparison.hazard import HazardModel, stage_rows
from comparison.report import load_predictions
from dataset.protocol import HORIZONS, Fold, Protocol, is_committed
from reliability.plan import RECORDED, FoldFit

RULES = Path(__file__).resolve().parents[1] / "protocol" / "explanations_v1.yaml"
GROUPS = ("type", "record", "calendar")
SELECTED, LEARNED = "shrunk_rate", ("logistic_regression", "xgboost")
MODELS = (SELECTED, *LEARNED)


class ExplainError(RuntimeError):
    pass


@lru_cache(maxsize=None)
def load_rules(path: Path = RULES) -> dict:
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    raw = yaml.safe_load(data)
    scope = raw["scope"]
    if (scope["selected"], *scope["compared"]) != MODELS or not set(GROUPS) <= set(raw["groups"]):
        raise ExplainError(f"{path.name} does not describe the models and groups this code knows")
    raw["sha256"] = hashlib.sha256(data).hexdigest()
    return raw


def require_committed(path: Path = RULES) -> None:
    if not is_committed(path):
        raise ExplainError(f"{path.name} must be committed, unchanged, before any result is computed")


def fit_model(protocol: Protocol, table: pd.DataFrame, fold: Fold, name: str, params: dict, feature_set: str) -> HazardModel:
    """Fitted on the fold's training block and calibrated on its calibration block, as in Phase 6a."""
    model = HazardModel(name, params, feature_set)
    model.fit(table, stage_rows(protocol, table, fold, "train", feature_set, RECORDED))
    return model.calibrate(table, stage_rows(protocol, table, fold, "calibration", feature_set, RECORDED))


def refit(protocol: Protocol, table: pd.DataFrame, results: Path, preset: str, feature_set: str, name: str, fold_name: str) -> FoldFit:
    """One saved Phase 6a model again. Stops unless it gives the saved forecasts."""
    fold = {f.name: f for f in protocol.folds}[fold_name]
    saved = load_predictions(results, table, protocol, preset, feature_set, name)[fold_name]
    model = fit_model(protocol, table, fold, name, saved.attrs["record"]["settings"], feature_set)
    rows = table[protocol.block_rows(table, fold, "evaluation", feature_set, HORIZONS[-1])].reset_index(drop=True)
    p = model.predict(rows)
    both = rows[["machine_id", "landmark"]].assign(**{f"now{h}": p[:, j] for j, h in enumerate(HORIZONS)}).merge(
        saved, on=["machine_id", "landmark"], validate="one_to_one")
    if len(both) != len(rows) or max(np.abs(both[f"now{h}"] - both[f"p{h}"]).max() for h in HORIZONS) > 1e-8:
        raise ExplainError(f"{name} {fold_name}: the refitted model does not reproduce the saved forecasts")
    return FoldFit(fold, table, rows, model, p)
