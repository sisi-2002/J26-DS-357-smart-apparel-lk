"""One three-stage structure for every candidate (candidates_v1.yaml: structure, calibration, models)."""
from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from dataset.calendars import CALENDAR_COLUMNS
from dataset.features import CATEGORICAL, FEATURE_SETS
from dataset.protocol import HORIZONS, Fold, Protocol

from .candidates import load_candidates

DAYS = np.diff([0, *HORIZONS])  # stage lengths 7, 7, 16
CLIP = 1e-6


def combine(hazards: np.ndarray) -> np.ndarray:
    """p7 = h1; p14 = p7 + (1-p7) h2; p30 = p14 + (1-p14) h3."""
    p = hazards.copy()
    for k in range(1, p.shape[1]):
        p[:, k] = p[:, k - 1] + (1 - p[:, k - 1]) * hazards[:, k]
    return p


def stage_rows(protocol: Protocol, table: pd.DataFrame, fold: Fold, block: str, feature_set: str,
               labels: Mapping[int, str], staged: bool = True) -> dict[int, np.ndarray]:
    """Row positions per horizon for one block. Staged: only rows with no breakdown before the stage starts."""
    out, before = {}, None
    for h in HORIZONS:
        rows = protocol.block_rows(table, fold, block, feature_set, h)
        if staged and before is not None:
            rows &= table[labels[before]].eq(0).fillna(False).astype(bool)
        out[h] = np.flatnonzero(rows)
        before = h
    return out


# --------------------------------------------------------------------------- learned models


def _estimator(name: str, params: Mapping, numeric: list[str]) -> Pipeline:
    spec = load_candidates()
    fixed, seed = dict(spec["models"][name]["fixed"]), spec["common"]["random_state"]
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "logistic_regression":
        numbers = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
        model = LogisticRegression(**fixed, **params, random_state=seed)
    else:
        numbers = "passthrough"
        if name == "random_forest":
            model = RandomForestClassifier(**fixed, **params, random_state=seed, n_jobs=1)
        elif name == "hist_gradient_boosting":
            model = HistGradientBoostingClassifier(**fixed, **params, random_state=seed)
        elif name == "xgboost":
            model = XGBClassifier(**fixed, **params, random_state=seed, n_jobs=1, objective="binary:logistic")
        else:
            raise ValueError(f"unknown model {name!r}")
    return Pipeline([("prepare", ColumnTransformer([("type", onehot, list(CATEGORICAL)), ("numbers", numbers, numeric)])),
                     ("model", model)])


class _Learned:
    def __init__(self, name: str, params: Mapping):
        self.name, self.params = name, params

    def fit(self, frame: pd.DataFrame, rows: Mapping[int, np.ndarray], labels: Mapping[int, str], features: list[str]) -> None:
        self.stages = {}
        for h, index in rows.items():
            x = frame.iloc[index][features]
            numeric = [c for c in features if c not in CATEGORICAL and x[c].notna().any()]
            y = frame[labels[h]].iloc[index].to_numpy(dtype=int)
            model = _estimator(self.name, self.params, numeric).fit(x[[*CATEGORICAL, *numeric]], y)
            self.stages[h] = ([*CATEGORICAL, *numeric], model)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([m.predict_proba(frame[cols])[:, 1] for cols, m in self.stages.values()]).astype(float)


# --------------------------------------------------------------------------- simple models


class _Prevalence:
    def fit(self, frame, rows, labels, features) -> None:
        self.share = np.array([frame[labels[h]].iloc[i].to_numpy(dtype=float).mean() for h, i in rows.items()])

    def predict(self, frame) -> np.ndarray:
        return np.tile(self.share, (len(frame), 1))


class _ShrunkRate:
    """Past breakdowns per calendar day, shrunk to the type's average (formula in candidates_v1.yaml)."""

    def __init__(self, k: float):
        self.k = float(k)

    def fit(self, frame, rows, labels, features) -> None:
        train = frame.iloc[rows[HORIZONS[0]]]
        last = train.sort_values("landmark").groupby("machine_id").tail(1)
        count, days = last["bd_count_all"].fillna(0), last["days_observed"]
        self.overall = count.sum() / days.sum()
        by_type = pd.DataFrame({"type": last["machine_type"], "count": count, "days": days}).groupby("type").sum()
        by_type = by_type[by_type["days"] > 0]
        self.type_rate = (by_type["count"] / by_type["days"]).to_dict()
        self.calendar = set(CALENDAR_COLUMNS) <= set(features)
        week = train[CALENDAR_COLUMNS[0]].dropna() if self.calendar else pd.Series(dtype=float)
        self.working_share = float(week.mean() / HORIZONS[0]) if len(week) else None  # r

    def rate(self, frame) -> np.ndarray:
        prior = frame["machine_type"].map(self.type_rate).astype(float).fillna(self.overall).to_numpy()
        count = frame["bd_count_all"].fillna(0).to_numpy(dtype=float)
        return (count + self.k * prior) / (frame["days_observed"].to_numpy(dtype=float) + self.k)

    def exposure(self, frame) -> np.ndarray:
        """Stage lengths in calendar-equivalent days, (rows, stages)."""
        days = np.tile(DAYS.astype(float), (len(frame), 1))
        if not self.calendar or self.working_share is None:
            return days
        ahead = frame[list(CALENDAR_COLUMNS)].to_numpy(dtype=float)
        working = np.diff(ahead, axis=1, prepend=0)
        return np.where(np.isnan(ahead).any(axis=1)[:, None], days, working / self.working_share)

    def predict(self, frame) -> np.ndarray:
        return -np.expm1(-self.rate(frame)[:, None] * self.exposure(frame))


# --------------------------------------------------------------------------- the common wrapper


class _LogOdds(ClassifierMixin, BaseEstimator):
    """Hands log-odds to scikit-learn's sigmoid calibration, so every model is calibrated the same way."""

    def fit(self, x=None, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, x):
        return np.asarray(x)[:, 0]

    def predict(self, x):
        return (self.decision_function(x) > 0).astype(int)


def _log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


class HazardModel:
    """Fit on training rows, calibrate on calibration rows, predict (p7, p14, p30).

    ``staged=False`` gives the secondary check: one separate model per horizon, not combined.
    """

    def __init__(self, name: str, params: Mapping, feature_set: str, labels: Optional[Mapping[int, str]] = None,
                 staged: bool = True):
        self.name, self.params, self.features = name, dict(params), list(FEATURE_SETS[feature_set])
        self.labels = dict(labels or {h: f"y{h}" for h in HORIZONS})
        self.staged = staged
        simple = {"prevalence": _Prevalence, "shrunk_rate": _ShrunkRate}
        self.model = simple[name](**self.params) if name in simple else _Learned(name, self.params)
        if name in simple and not staged:
            raise ValueError("the separate-horizon check is for learned models only")

    def fit(self, frame: pd.DataFrame, rows: Mapping[int, np.ndarray]) -> "HazardModel":
        self.model.fit(frame, rows, self.labels, self.features)
        return self

    def calibrate(self, frame: pd.DataFrame, rows: Mapping[int, np.ndarray]) -> "HazardModel":
        self.calibrators, self.calibration = [], {}
        for k, (h, index) in enumerate(rows.items()):
            part = frame.iloc[index]
            x = _log_odds(self.model.predict(part)[:, [k]])
            c = CalibratedClassifierCV(FrozenEstimator(_LogOdds().fit()), method="sigmoid")
            c.fit(x, part[self.labels[h]].to_numpy(dtype=int))
            self.calibrators.append(c)
            fitted = c.calibrated_classifiers_[0].calibrators[0]
            self.calibration[str(h)] = {"slope": -float(fitted.a_), "intercept": -float(fitted.b_), "rows": len(index)}
        return self

    def predict(self, frame: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        stage = self.model.predict(frame)
        if calibrated:
            stage = np.column_stack([c.predict_proba(_log_odds(stage[:, [k]]))[:, 1] for k, c in enumerate(self.calibrators)])
        return combine(stage) if self.staged else stage
