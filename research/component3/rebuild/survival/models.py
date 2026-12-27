"""The four candidates, the per-stage Cox diagnostic, their tuning and their calibration (survival_v1.yaml)."""
from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import pandas as pd
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from comparison.hazard import HazardModel, _estimator, stage_rows
from comparison.tuning import inner_splits
from dataset.calendars import FactoryCalendar
from dataset.features import CATEGORICAL, FEATURE_SETS
from dataset.protocol import HORIZONS, Fold, Protocol

from .curves import DAYS, STAGES, kaplan_meier, stage_risks, through
from .metrics import ibs
from .plan import DIAGNOSTIC, MODELS, load_rules

LABELS = {h: f"y{h}" for h in HORIZONS}


def on_days(times: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Curves given at ``times``, read on days 1 .. 30 (a curve is flat until its next time)."""
    i = np.searchsorted(times, DAYS, side="right")
    return np.column_stack([np.ones(len(s)), s])[:, i]


class _KaplanMeier:
    def __init__(self, features, calendar=None):
        pass

    def fit(self, x: pd.DataFrame, time: np.ndarray, event: np.ndarray) -> None:
        kind = x["machine_type"].to_numpy(dtype=str)
        self.everyone = kaplan_meier(time, event, DAYS[-1])
        self.curves = {k: kaplan_meier(time[kind == k], event[kind == k], DAYS[-1]) for k in np.unique(kind)}

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.vstack([self.curves.get(k, self.everyone) for k in x["machine_type"].astype(str)])


class _ShrunkRate:
    """Phase 6a's selected model: its rate, on every planned working day of the next 30."""

    def __init__(self, features, calendar: FactoryCalendar, k: float, feature_set: str):
        self.calendar, self.wrapper = calendar, HazardModel("shrunk_rate", {"k": k}, feature_set)

    def fit_on(self, frame: pd.DataFrame, rows: Mapping[int, np.ndarray]) -> None:
        self.wrapper.fit(frame, rows)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        m = self.wrapper.model
        working = np.column_stack([self.calendar.working_days_next(x["landmark"], int(d)) for d in DAYS])
        return np.exp(-m.rate(x)[:, None] * working / m.working_share)


class _Prepared:
    """Columns that are blank in all training rows are dropped; the rest is prepared by the subclass."""

    def __init__(self, features, calendar=None, **params):
        self.features, self.params = list(features), params

    def _columns(self, x: pd.DataFrame) -> None:
        self.numeric = [c for c in self.features if c not in CATEGORICAL and x[c].notna().any()]


class _Cox(_Prepared):
    def fit(self, x: pd.DataFrame, time: np.ndarray, event: np.ndarray) -> None:
        self._columns(x)
        self.columns = [*CATEGORICAL, *self.numeric]
        # The very preparation of Phase 6a's logistic regression: median fill with flags, scaling, one-hot type.
        self.prepare = _estimator("logistic_regression", {"C": 1.0}, self.numeric).named_steps["prepare"]
        z = np.asarray(self.prepare.fit_transform(x[self.columns]), dtype=float)
        self.model = CoxPHSurvivalAnalysis(alpha=self.params["alpha"], ties="efron").fit(z, Surv.from_arrays(event, time))

    def matrix(self, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.prepare.transform(x[self.columns]), dtype=float)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return on_days(self.model.unique_times_, self.model.predict_survival_function(self.matrix(x), return_array=True))


class _CoxPerStage(_Prepared):
    """Diagnostic: hazard ratios may differ between days 1-7, 8-14 and 15-30."""

    def fit(self, x: pd.DataFrame, time: np.ndarray, event: np.ndarray) -> None:
        self.stages = []
        for a, b in STAGES:
            here = time > a
            m = _Cox(self.features, **self.params)
            m.fit(x[here], np.minimum(time[here], b), event[here] & (time[here] <= b))
            self.stages.append(m)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        out, so_far = np.empty((len(x), len(DAYS))), np.ones(len(x))
        for (a, b), m in zip(STAGES, self.stages):
            out[:, a:b] = so_far[:, None] * m.predict(x)[:, a:b]  # 1 until day a, then this stage's own curve
            so_far = out[:, b - 1]
        return out


class _Forest(_Prepared):
    def fit(self, x: pd.DataFrame, time: np.ndarray, event: np.ndarray) -> None:
        self._columns(x)
        rules = load_rules()
        fixed = dict(rules["models"]["random_survival_forest"]["fixed"])
        at = np.arange(1, levels := fixed.pop("levels")) / levels
        self.kinds = np.unique(x["machine_type"].astype(str))
        self.edges = {c: np.unique(np.nanquantile(x[c].to_numpy(dtype=float), at)) for c in self.numeric}
        self.model = RandomSurvivalForest(**fixed, **self.params, n_jobs=1, random_state=rules["common"]["random_state"])
        self.model.fit(self.matrix(x), Surv.from_arrays(event, time))

    def matrix(self, x: pd.DataFrame) -> np.ndarray:
        kind = x["machine_type"].to_numpy(dtype=str)
        out = [(kind == k).astype(np.float32) for k in self.kinds]
        for c in self.numeric:
            v = x[c].to_numpy(dtype=float)
            out.append(np.where(np.isnan(v), np.nan, np.searchsorted(self.edges[c], v)).astype(np.float32))
        return np.column_stack(out)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return on_days(self.model.unique_times_, self.model.predict_survival_function(self.matrix(x), return_array=True))


KINDS = {"kaplan_meier": _KaplanMeier, "cox": _Cox, DIAGNOSTIC: _CoxPerStage, "random_survival_forest": _Forest}


class _StageRisks:
    """Lets Phase 6a's calibration code work on any curve."""

    def __init__(self, model):
        self.model = model

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return stage_risks(self.model.predict(frame))


class SurvivalModel:
    """Fit on training rows, calibrate on calibration rows, predict S(1) .. S(30)."""

    def __init__(self, name: str, params: Mapping, feature_set: str, calendar: Optional[FactoryCalendar] = None):
        self.name, self.feature_set = name, feature_set
        features = FEATURE_SETS[feature_set]
        self.model = _ShrunkRate(features, calendar, params["k"], feature_set) if name == "shrunk_rate" else KINDS[name](features, calendar, **params)

    def fit(self, frame: pd.DataFrame, rows: np.ndarray, outcome: pd.DataFrame, stages: Optional[Mapping[int, np.ndarray]] = None) -> "SurvivalModel":
        """``outcome`` is already cut at day 30. ``stages``: training rows per stage, for the shrunk rate only."""
        if self.name == "shrunk_rate":
            self.model.fit_on(frame, stages)
        else:
            o = outcome.iloc[rows]
            self.model.fit(frame.iloc[rows], o["time"].to_numpy(dtype=int), o["event"].to_numpy(dtype=bool))
        return self

    def calibrate(self, frame: pd.DataFrame, stages: Mapping[int, np.ndarray]) -> "SurvivalModel":
        self.wrapper = HazardModel("prevalence", {}, self.feature_set, LABELS)
        self.wrapper.model = _StageRisks(self.model)
        self.wrapper.calibrate(frame, stages)
        return self

    def predict(self, frame: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        s = self.model.predict(frame)
        return through(s, self.wrapper.predict(frame)) if calibrated else s


def fitting_rows(protocol: Protocol, frame: pd.DataFrame, fold: Fold, feature_set: str) -> np.ndarray:
    return np.flatnonzero(protocol.block_rows(frame, fold, "train", feature_set, HORIZONS[-1]))


def stages_of(protocol: Protocol, frame: pd.DataFrame, fold: Fold, block: str, feature_set: str) -> dict[int, np.ndarray]:
    return stage_rows(protocol, frame, fold, block, feature_set, LABELS)


def tune(name: str, feature_set: str, frame: pd.DataFrame, fold: Fold, protocol: Protocol, outcome: pd.DataFrame) -> tuple[dict, list[dict]]:
    """The best setting by mean inner IBS, uncalibrated, and the score of every setting."""
    grid = load_rules()["models"][name]["grid"]
    if len(grid) == 1:
        return dict(grid[0]), []
    rows, splits = fitting_rows(protocol, frame, fold, feature_set), []
    for earlier, quarter in inner_splits(fold.train):
        a, b = earlier.mask(frame["landmark"]).to_numpy(), quarter.mask(frame["landmark"]).to_numpy()
        splits.append((rows[a[rows]], rows[b[rows]]))
    table = []
    for params in grid:
        parts = []
        for fit, score in splits:
            m, o = SurvivalModel(name, params, feature_set).fit(frame, fit, outcome), outcome.iloc[score]
            parts.append(ibs(m.predict(frame.iloc[score], calibrated=False), o["time"].to_numpy(dtype=int), o["event"].to_numpy(dtype=bool)))
        table.append({**params, "inner_ibs": float(np.mean(parts))})
    best = min(range(len(grid)), key=lambda i: table[i]["inner_ibs"])  # first listed wins an exact tie
    return dict(grid[best]), table


__all__ = ["DIAGNOSTIC", "MODELS", "SurvivalModel", "fitting_rows", "on_days", "stages_of", "tune"]
