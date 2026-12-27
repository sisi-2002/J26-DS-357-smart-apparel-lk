"""Load and check the validation protocol (protocol/protocol_v1.yaml)."""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional

import pandas as pd
import yaml

DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1] / "protocol" / "protocol_v1.yaml"
HORIZONS = (7, 14, 30)
BLOCKS = ("train", "calibration", "evaluation")


class ProtocolError(ValueError):
    pass


class ReservedSeedError(ProtocolError):
    pass


@dataclass(frozen=True)
class Block:
    start: date
    end: date

    def mask(self, landmarks: pd.Series) -> pd.Series:
        """Landmarks whose longest label window (days t .. t+29) lies inside the block."""
        last = landmarks + pd.Timedelta(days=max(HORIZONS) - 1)
        return (landmarks >= pd.Timestamp(self.start)) & (last <= pd.Timestamp(self.end))


@dataclass(frozen=True)
class Fold:
    name: str
    train: Block
    calibration: Block
    evaluation: Block

    def assign(self, landmarks: pd.Series) -> pd.Series:
        """Block name per landmark; missing for landmarks that belong to no block (purged)."""
        out = pd.Series(pd.NA, index=landmarks.index, dtype="string")
        for name in BLOCKS:
            out[getattr(self, name).mask(landmarks)] = name
        return out


@dataclass(frozen=True)
class Protocol:
    name: str
    path: Path
    sha256: str
    first_landmark: date
    step_days: int
    eligibility_by_source: dict[str, str]
    development_seed: int
    development_end: date
    reserved_seeds: tuple[int, ...]
    presets: tuple[str, ...]
    simulated_calendar: Path
    folds: tuple[Fold, ...]
    final: Fold
    closure_free_blocks: dict[str, tuple[str, ...]]  # feature set -> blocks fitted without closure windows
    raw: dict = field(repr=False)

    def eligibility_mode(self, data_source: str) -> str:
        try:
            return self.eligibility_by_source[data_source]
        except KeyError:
            raise ProtocolError(f"no eligibility rule for data_source {data_source!r}") from None

    def block_rows(self, labels: pd.DataFrame, fold: Fold, block: str, feature_set: str, horizon: int) -> pd.Series:
        """Mask of the rows to use for one block, feature set and horizon. Use this for every fit and evaluation.

        ``labels`` has landmark, eligible_h and closure_h. Evaluation rows never depend on the feature set.
        """
        if feature_set not in self.raw["feature_sets"] or block not in BLOCKS or horizon not in HORIZONS:
            raise ProtocolError(f"unknown feature set, block or horizon: {feature_set!r}, {block!r}, {horizon!r}")
        rows = (fold.assign(labels["landmark"]) == block).fillna(False).astype(bool)
        rows &= labels[f"eligible_{horizon}"].astype(bool)
        if block in self.closure_free_blocks.get(feature_set, ()):
            closure = labels[f"closure_{horizon}"]
            if closure[rows].isna().any():
                raise ProtocolError(f"{feature_set!r} is fitted without closure windows, but this data has no calendar")
            rows &= ~closure.fillna(False).astype(bool)
        return rows


def _fold(raw: Mapping, problems: list[str]) -> Optional[Fold]:
    name = raw.get("name", "?")
    blocks = {}
    for key in BLOCKS:
        value = raw.get(key)
        if not (isinstance(value, list) and len(value) == 2 and all(type(d) is date for d in value)):
            problems.append(f"{name}.{key}: expected [start, end] dates, got {value!r}")
            return None
        blocks[key] = Block(*value)
        if value[1] < value[0]:
            problems.append(f"{name}.{key}: ends before it starts")
    for a, b in zip(BLOCKS, BLOCKS[1:]):
        if blocks[b].start != blocks[a].end + timedelta(days=1):
            problems.append(f"{name}: {b} must start the day after {a} ends (blocks overlap or leave a gap)")
    return Fold(name, **blocks)


def parse_protocol(raw: Mapping, path: Path = DEFAULT_PROTOCOL, sha256: str = "") -> Protocol:
    problems: list[str] = []
    if tuple(raw["horizons_days"]) != HORIZONS:
        problems.append(f"horizons_days must be {list(HORIZONS)}")
    marks, data = raw["landmarks"], raw["data"]
    if not isinstance(marks["step_days"], int) or marks["step_days"] < 1:
        problems.append("landmarks.step_days must be a positive integer")
    modes = raw["eligibility"]["by_source"]
    if not set(modes.values()) <= {"shared", "per_horizon"}:
        problems.append("eligibility.by_source: use shared or per_horizon")
    folds = [_fold(f, problems) for f in raw["folds"]]
    final = _fold(raw["final"], problems)
    if not problems:
        for a, b in zip(folds, folds[1:]):
            if b.evaluation.start <= a.evaluation.end:
                problems.append(f"{b.name}: evaluation overlaps {a.name}'s or is out of order")
        if final.evaluation.start <= max(f.evaluation.end for f in folds):
            problems.append("final evaluation overlaps a development fold")
        if data["development_end"] != max(f.evaluation.end for f in folds):
            problems.append("data.development_end must be the end of the last development fold")
    rules = {name: tuple(rule["exclude_closure_windows_from"]) for name, rule in raw["fitting_row_rules"].items()}
    for name, blocks in rules.items():
        if name not in raw["feature_sets"]:
            problems.append(f"fitting_row_rules: unknown feature set {name!r}")
        if not set(blocks) <= {"train", "calibration"}:
            problems.append(f"fitting_row_rules.{name}: only train and calibration rows may be left out")
    seeds = data["reserved_seeds"]
    if len(set(seeds)) != len(seeds) or data["development_seed"] in seeds:
        problems.append("data.reserved_seeds must be distinct and must not include the development seed")
    if problems:
        raise ProtocolError("Invalid protocol:\n" + "\n".join(f"  - {p}" for p in problems))
    return Protocol(
        name=raw["name"], path=path, sha256=sha256, first_landmark=marks["first"], step_days=marks["step_days"],
        eligibility_by_source=dict(modes), development_seed=data["development_seed"],
        development_end=data["development_end"], reserved_seeds=tuple(seeds), presets=tuple(data["presets"]),
        simulated_calendar=path.parent / data["simulated_calendar"], folds=tuple(folds), final=final,
        closure_free_blocks=rules, raw=dict(raw),
    )


@lru_cache(maxsize=None)
def load_protocol(path: Path = DEFAULT_PROTOCOL) -> Protocol:
    data = Path(path).read_bytes()
    # Hash with LF endings so a checkout setting cannot change it.
    sha = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
    return parse_protocol(yaml.safe_load(data), Path(path), sha)


def refuse_reserved_seed(seed: int, *, final_evaluation: bool = False) -> None:
    """Raise for a seed reserved for the final test, unless this is the final evaluation."""
    if seed in load_protocol().reserved_seeds and not final_evaluation:
        raise ReservedSeedError(
            f"Seed {seed} is reserved for the final test ({DEFAULT_PROTOCOL.name}) and must not be generated or "
            "read before the final evaluation. Use another seed.")


def is_committed(path: Path) -> bool:
    """True when the file is tracked by git and unchanged since the last commit."""
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path.name], cwd=path.parent,
                                 capture_output=True, timeout=10).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path.name], cwd=path.parent,
                               capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    return tracked and clean


def factory_feature_set(has_calendar: bool) -> str:
    """The frozen model's feature set for real factory data (real_factory.feature_set)."""
    return "breakdown_only" if has_calendar else "breakdown_only_nocal"


def common_rows(keys: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """(machine_id, landmark) rows present in every preset, for comparisons between presets."""
    tables = [k[["machine_id", "landmark"]] for k in keys.values()]
    out = tables[0]
    for other in tables[1:]:
        out = out.merge(other, on=["machine_id", "landmark"], validate="one_to_one")
    return out.sort_values(["machine_id", "landmark"], ignore_index=True)
