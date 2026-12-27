"""SHAP values of logistic regression and XGBoost, per stage, summed into the three groups."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import shap
from xgboost import DMatrix

from comparison.hazard import HazardModel
from dataset.calendars import CALENDAR_COLUMNS
from dataset.features import CATEGORICAL
from dataset.protocol import HORIZONS

from .plan import GROUPS

DETAILS = ("downtime_", "wait_")  # inside "record", and not used by the selected model


def group_of(feature: str) -> str:
    """Group of a raw feature."""
    return "type" if feature in CATEGORICAL else "calendar" if feature in CALENDAR_COLUMNS else "record"


def raw_name(prepared: str, features: Sequence[str]) -> str:
    """Raw feature behind a prepared column such as type__machine_type_overlock or numbers__missingindicator_wait_last."""
    name = prepared.split("__", 1)[1].removeprefix("missingindicator_")
    if name in features:
        return name
    match = [c for c in CATEGORICAL if name.startswith(f"{c}_")]
    if len(match) != 1:
        raise ValueError(f"no feature behind {prepared!r}")
    return match[0]


def stage_parts(model: HazardModel, h: int) -> tuple[list[str], object, object, list[str]]:
    """(raw columns, preparation, fitted estimator, raw feature of every prepared column) of one stage."""
    columns, pipeline = model.model.stages[h]
    prepare = pipeline.named_steps["prepare"]
    return columns, prepare, pipeline.named_steps["model"], [raw_name(str(n), columns) for n in prepare.get_feature_names_out()]


def shap_values(model: HazardModel, frame: pd.DataFrame, h: int, background: pd.DataFrame) -> tuple[np.ndarray, float, list[str]]:
    """(values (rows, prepared columns), average, raw names) on the stage's own log-odds.

    Compared with the average training row: exact for the linear model, by the trees' own training counts for XGBoost.
    """
    columns, prepare, estimator, names = stage_parts(model, h)
    x = np.asarray(prepare.transform(frame[columns]), dtype=float)
    if model.name == "logistic_regression":
        b = np.asarray(prepare.transform(background[columns]), dtype=float)
        e = shap.LinearExplainer(estimator, shap.maskers.Independent(b, max_samples=len(b)))
    elif model.name == "xgboost":
        e = shap.TreeExplainer(estimator)
    else:
        raise ValueError(f"no SHAP explainer declared for {model.name!r}")
    return np.asarray(e.shap_values(x), dtype=float), float(np.ravel(e.expected_value)[0]), names


def group_shap(model: HazardModel, frame: pd.DataFrame, training: Mapping[int, pd.DataFrame],
               slopes: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(contributions (rows, stages, groups), downtime and waiting time inside "record" (rows, stages)).

    On calibrated log-odds: the calibration multiplies every contribution of a stage by the same slope.
    """
    out, details = np.zeros((len(frame), len(HORIZONS), len(GROUPS))), np.zeros((len(frame), len(HORIZONS)))
    for k, h in enumerate(HORIZONS):
        v, _, names = shap_values(model, frame, h, training[h])
        v = v * (model.calibration[str(h)]["slope"] if slopes else 1.0)
        for i, g in enumerate(GROUPS):
            out[:, k, i] = v[:, [group_of(n) == g for n in names]].sum(axis=1)
        details[:, k] = v[:, [n.startswith(DETAILS) for n in names]].sum(axis=1)
    return out, details


def between_groups(model: HazardModel, frame: pd.DataFrame) -> list[float]:
    """XGBoost only: part of the SHAP interaction total that belongs to pairs of features from different groups, per stage."""
    out = []
    for h in HORIZONS:
        columns, prepare, estimator, names = stage_parts(model, h)
        x = np.asarray(prepare.transform(frame[columns]), dtype=float)
        v = estimator.get_booster().predict(DMatrix(x), pred_interactions=True)[:, :-1, :-1].astype(float)
        member = np.array([[group_of(n) == g for n in names] for g in GROUPS], dtype=float)
        blocks = np.abs(np.einsum("ga,rab,hb->rgh", member, v, member, optimize=True)).mean(axis=0)
        out.append(float((blocks.sum() - np.trace(blocks)) / blocks.sum()))
    return out
