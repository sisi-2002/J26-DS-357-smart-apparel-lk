"""The committed survival rules (protocol/survival_v1.yaml)."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import yaml

from dataset.protocol import is_committed

RULES = Path(__file__).resolve().parents[1] / "protocol" / "survival_v1.yaml"
MODELS = ("kaplan_meier", "shrunk_rate", "cox", "random_survival_forest")
REFERENCE = "shrunk_rate"
DIAGNOSTIC = "cox_per_stage"  # never a candidate
LAST_DAY = 30


class SurvivalError(RuntimeError):
    pass


@lru_cache(maxsize=None)
def load_rules(path: Path = RULES) -> dict:
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    raw = yaml.safe_load(data)
    if tuple(raw["models"]) != MODELS or raw["outcome"]["supported_horizon_days"] != LAST_DAY \
            or raw["selection"]["reference"] != REFERENCE:
        raise SurvivalError(f"{path.name} does not describe the models this code knows")
    raw["sha256"] = hashlib.sha256(data).hexdigest()
    return raw


def require_committed(path: Path = RULES) -> None:
    if not is_committed(path):
        raise SurvivalError(f"{path.name} must be committed, unchanged, before any result is computed")
