"""The committed candidate file, and the settings read from it."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import yaml

CANDIDATES = Path(__file__).resolve().parents[1] / "protocol" / "candidates_v1.yaml"
MODELS = ("prevalence", "shrunk_rate", "logistic_regression", "random_forest", "hist_gradient_boosting", "xgboost")
SIMPLE = MODELS[:2]
LEARNED = MODELS[2:]


@lru_cache(maxsize=None)
def load_candidates(path: Path = CANDIDATES) -> dict:
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    raw = yaml.safe_load(data)
    if tuple(raw["models"]) != MODELS:
        raise ValueError(f"{path.name} must list {MODELS} in this order")
    raw["sha256"] = hashlib.sha256(data).hexdigest()
    return raw
