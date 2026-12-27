"""Load and validate simulator YAML configs.

Every leaf of a config (outside ``meta``) must be a parameter node::

    {value: ..., source: ..., note: optional str, refs: optional [citation keys]}

A config with any bare value, missing or unknown source, or inconsistent
parameter set is rejected with a ``ConfigError`` that lists every problem by
its dotted path.
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

# Citation keys from SIMULATOR_SPEC §9.
CITATION_KEYS = frozenset(
    {"SAHAL2019", "HAEPRAKHON2012", "SILVA2012", "MADUSHANI2015", "COATS", "MANGOAPPS", "KIJIMA1989"}
)
MACHINE_TYPES = ("lockstitch", "overlock", "flatlock", "other")
PRESET_NAMES = ("complete", "typical", "poor", "factory_like")
# Optional canonical columns that a preset may never fill (recording.presets.*.fields_not_kept).
OMITTABLE_FIELDS = ("install_date", "line_id", "criticality", "hours_per_day", "end_time", "wait_min", "repair_min")
ROUNDING_MODES = ("exact", "hour", "day")
HORIZONS_DAYS = (7, 14, 30)
MAX_HORIZON_DAYS = max(HORIZONS_DAYS)
NODE_KEYS = frozenset({"value", "source", "note", "refs"})
_EXPERT = re.compile(r"^expert:\S+$")
_CALIBRATED = re.compile(r"^calibrated:(\S+)$")


class ConfigError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        lines = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"Invalid simulator config ({len(problems)} problem(s)):\n{lines}")


# --------------------------------------------------------------------------- typed parameters


@dataclass(frozen=True)
class CalendarParams:
    emitted_start: date
    emitted_years: int
    burn_in_years: int
    tail_days: int
    working_weekdays: tuple[int, ...]
    shutdowns: tuple[tuple[tuple[int, int], tuple[int, int]], ...]  # ((m, d), (m, d)) inclusive
    shift_start: time
    base_shift_hours: float
    max_shift_end: time


@dataclass(frozen=True)
class FleetParams:
    n_machines: int
    n_lines: int
    type_mix: dict[str, float]
    age_years_min: float
    age_years_max: float
    hpd_mean: float
    hpd_sd: float
    hpd_min: float
    hpd_max: float
    frailty_sigma: float
    criticality_high_types: tuple[str, ...]
    criticality_medium_types: tuple[str, ...]


@dataclass(frozen=True)
class ModeParams:
    key: str
    shape: float
    eta_hours: float  # lockstitch base scale, after eta_from resolution
    fault_code_by_type: dict[str, str]
    component: str


@dataclass(frozen=True)
class FailureParams:
    hazard_ratio_per_year: float
    type_eta_multiplier: dict[str, float]
    type_modes: dict[str, tuple[str, ...]]
    modes: dict[str, ModeParams]

    @property
    def mode_keys(self) -> tuple[str, ...]:
        return tuple(self.modes)


@dataclass(frozen=True)
class RepairParams:
    rho_adjust: float
    p_part_replaced: float
    rho_pm: float
    p_poor_repair: float
    rho_poor: float


@dataclass(frozen=True)
class PMParams:
    interval_working_days: int
    p_on_time: float
    p_delayed: float
    p_skipped: float
    delay_min: int
    delay_max: int
    duration_median_min: float
    duration_sigma: float


@dataclass(frozen=True)
class MinorStopParams:
    lambda0_per_hour: float
    gamma: float
    precursor_modes: tuple[str, ...]
    duration_median_min: float
    duration_sigma: float
    fault_code_shares: dict[str, float]
    fault_code_component: dict[str, Optional[str]]


@dataclass(frozen=True)
class DurationParams:
    waiting_median_min: float
    waiting_sigma: float
    repair_adjust_median_min: float
    repair_adjust_sigma: float
    repair_part_median_min: float
    repair_part_sigma: float
    repair_mode_multiplier: dict[str, float]


@dataclass(frozen=True)
class RecordingPreset:
    name: str
    records_from_start_fraction: float
    p_early_end: float
    p_breakdown_unlogged: float
    minor_stop_logged_fraction: float
    p_missing_fault_code: float
    p_missing_downtime: float
    p_missing_component: float
    p_fault_misclassified: float
    timestamp_rounding: str
    p_pm_unlogged: float
    line_multiplier_sigma: float
    pm_logged: bool
    p_missing_wait: float
    fields_not_kept: tuple[str, ...]

    @property
    def event_types_recorded(self) -> tuple[str, ...]:
        kept = ["breakdown"]
        if self.pm_logged:
            kept.append("pm")
        if self.minor_stop_logged_fraction > 0:
            kept.append("minor_stop")
        return tuple(kept)


@dataclass(frozen=True)
class RecordingParams:
    day_rounding_time: time
    records_start_stagger_days: int
    early_end_min_days: int
    presets: dict[str, RecordingPreset]


@dataclass(frozen=True)
class SimConfig:
    name: str
    calendar: CalendarParams
    fleet: FleetParams
    failure: FailureParams
    repair: RepairParams
    pm: PMParams
    minor_stops: MinorStopParams
    durations: DurationParams
    recording: RecordingParams
    targets: dict[str, Any]
    raw: dict = field(repr=False)  # full tree incl. sources, as loaded (after overrides)
    sources: dict[str, str] = field(repr=False)  # dotted path -> source
    calibration_seed: Optional[int] = None  # from meta.calibration.seed, set by calibrate.py

    def calibrated_paths(self) -> tuple[str, ...]:
        """Parameters that must be calibrated before a run counts as calibrated."""
        paths = [f"failure.modes.{k}.eta_hours" for k in self.failure.modes
                 if f"failure.modes.{k}.eta_hours" in self.sources]
        return tuple(paths) + ("minor_stops.lambda0_per_hour",)

    @property
    def is_calibrated(self) -> bool:
        return all(self.sources.get(p, "").startswith("calibrated:") for p in self.calibrated_paths())

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.raw, sort_keys=False, allow_unicode=True)


# --------------------------------------------------------------------------- tree checks


def _is_node(obj: Any) -> bool:
    return isinstance(obj, Mapping) and "value" in obj


def _walk(tree: Mapping, prefix: str, problems: list[str], values: dict, sources: dict) -> None:
    for key, child in tree.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if _is_node(child):
            extra = set(child) - NODE_KEYS
            if extra:
                problems.append(f"{path}: unknown key(s) {sorted(extra)} in parameter node")
            source = child.get("source")
            if source is None or not isinstance(source, str) or not source.strip():
                problems.append(f"{path}: missing or empty source")
            else:
                sources[path] = source.strip()
            refs = child.get("refs", [])
            if not isinstance(refs, list) or any(r not in CITATION_KEYS for r in refs):
                problems.append(f"{path}: refs must be a list of citation keys from §9 (got {refs!r})")
            if "note" in child and not isinstance(child["note"], str):
                problems.append(f"{path}: note must be a string")
            values[path] = child["value"]
        elif isinstance(child, Mapping):
            if not child:
                problems.append(f"{path}: empty group")
            _walk(child, path, problems, values, sources)
        else:
            problems.append(f"{path}: bare value {child!r} has no source; use {{value: ..., source: ...}}")


def _check_source_forms(sources: dict[str, str], values: dict, problems: list[str]) -> None:
    for path, source in sources.items():
        if source == "assumption" or source in CITATION_KEYS or _EXPERT.match(source):
            continue
        match = _CALIBRATED.match(source)
        if match:
            targets = match.group(1).split("+")
            if any(not t for t in targets):
                problems.append(f"{path}: source {source!r} has an empty target")
            for target in filter(None, targets):
                if target not in values:
                    problems.append(f"{path}: source {source!r} names unknown parameter {target!r}")
                elif target == path:
                    problems.append(f"{path}: source {source!r} names itself")
            continue
        problems.append(
            f"{path}: unknown source {source!r}; use a §9 citation key, expert:<id>, assumption, "
            "or calibrated:<param.path>"
        )


def _apply_overrides(raw: dict, overrides: Mapping[str, Any], problems: list[str]) -> None:
    for path, value in overrides.items():
        node: Any = raw
        parts = path.split(".")
        for part in parts:
            if not isinstance(node, Mapping) or part not in node:
                problems.append(f"override {path!r}: no such parameter")
                break
            node = node[part]
        else:
            if not _is_node(node):
                problems.append(f"override {path!r}: not a parameter node")
            else:
                node["value"] = value


# --------------------------------------------------------------------------- typed extraction


class _Reader:
    """Pull typed values out of the flat value map, recording problems instead of raising."""

    def __init__(self, values: dict, problems: list[str]):
        self.values = values
        self.problems = problems

    def _get(self, path: str) -> Any:
        if path not in self.values:
            self.problems.append(f"{path}: required parameter is missing")
            return None
        return self.values[path]

    def number(self, path: str, *, lo: float = -math.inf, hi: float = math.inf, lo_open=False, hi_open=False,
               integer=False) -> Any:
        v = self._get(path)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not float(v).is_integer()):
            self.problems.append(f"{path}: expected {'an integer' if integer else 'a number'}, got {v!r}")
            return None
        if not math.isfinite(v):
            self.problems.append(f"{path}: must be finite, got {v!r}")
            return None
        too_low = v <= lo if lo_open else v < lo
        too_high = v >= hi if hi_open else v > hi
        if too_low or too_high:
            lb = "(" if lo_open else "["
            ub = ")" if hi_open else "]"
            self.problems.append(f"{path}: {v!r} outside {lb}{lo}, {hi}{ub}")
            return None
        return int(v) if integer else float(v)

    def prob(self, path: str) -> Any:
        return self.number(path, lo=0.0, hi=1.0)

    def string(self, path: str, choices: Optional[tuple] = None) -> Any:
        v = self._get(path)
        if v is None:
            return None
        if not isinstance(v, str) or not v.strip():
            self.problems.append(f"{path}: expected a non-empty string, got {v!r}")
            return None
        if choices is not None and v not in choices:
            self.problems.append(f"{path}: {v!r} not one of {list(choices)}")
            return None
        return v

    def boolean(self, path: str) -> Any:
        v = self._get(path)
        if v is not None and not isinstance(v, bool):
            self.problems.append(f"{path}: expected true or false, got {v!r}")
            return None
        return v

    def date_(self, path: str) -> Any:
        v = self._get(path)
        if isinstance(v, date) and not isinstance(v, datetime):
            return v
        try:
            return date.fromisoformat(str(v))
        except ValueError:
            self.problems.append(f"{path}: expected YYYY-MM-DD, got {v!r}")
            return None

    def time_(self, path: str) -> Any:
        v = self._get(path)
        try:
            return time.fromisoformat(str(v))
        except ValueError:
            self.problems.append(f"{path}: expected HH:MM, got {v!r}")
            return None

    def str_list(self, path: str, choices: Optional[tuple] = None, *, allow_empty=False) -> Any:
        v = self._get(path)
        if not isinstance(v, list) or not (v or allow_empty) or not all(isinstance(x, str) for x in v):
            self.problems.append(f"{path}: expected a {'' if allow_empty else 'non-empty '}list of strings, got {v!r}")
            return None
        if choices is not None and not set(v) <= set(choices):
            self.problems.append(f"{path}: {sorted(set(v) - set(choices))} not in {list(choices)}")
            return None
        if len(set(v)) != len(v):
            self.problems.append(f"{path}: duplicate entries in {v!r}")
            return None
        return tuple(v)

    def mapping(self, path: str, keys: Optional[tuple] = None, *, numeric=True, shares=False,
                positive=False) -> Any:
        v = self._get(path)
        if not isinstance(v, Mapping) or not v:
            self.problems.append(f"{path}: expected a non-empty mapping, got {v!r}")
            return None
        if keys is not None and set(v) != set(keys):
            self.problems.append(f"{path}: keys must be exactly {sorted(keys)}, got {sorted(v)}")
            return None
        if numeric:
            bad = {k: x for k, x in v.items() if isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) or x < 0 or (positive and x == 0)}
            if bad:
                self.problems.append(f"{path}: values must be {'positive' if positive else 'non-negative'} numbers, got {bad!r}")
                return None
            if shares and abs(sum(v.values()) - 1.0) > 1e-9:
                self.problems.append(f"{path}: shares must sum to 1, got {sum(v.values())!r}")
                return None
            return {str(k): float(x) for k, x in v.items()}
        return dict(v)


def _build(raw: dict, values: dict, sources: dict, problems: list[str]) -> Optional[SimConfig]:
    r = _Reader(values, problems)

    # calendar
    shutdowns = []
    for i, rng in enumerate(values.get("calendar.shutdowns") or []):
        try:
            (m1, d1), (m2, d2) = [tuple(int(x) for x in s.split("-")) for s in rng]
            date(2001, m1, d1), date(2001, m2, d2)  # validates month/day (non-leap year)
            if (m2, d2) < (m1, d1):
                raise ValueError("range end before start")
            shutdowns.append(((m1, d1), (m2, d2)))
        except (ValueError, TypeError, AttributeError) as exc:
            problems.append(f"calendar.shutdowns[{i}]: expected ['MM-DD', 'MM-DD'] within one year ({exc})")
    weekdays = r._get("calendar.working_weekdays")
    if not (isinstance(weekdays, list) and weekdays and all(isinstance(d, int) and 0 <= d <= 6 for d in weekdays)
            and len(set(weekdays)) == len(weekdays)):
        problems.append(f"calendar.working_weekdays: expected distinct integers 0-6, got {weekdays!r}")
        weekdays = None
    calendar = CalendarParams(
        emitted_start=r.date_("calendar.emitted_start"),
        emitted_years=r.number("calendar.emitted_years", lo=1, integer=True),
        burn_in_years=r.number("calendar.burn_in_years", lo=0, integer=True),
        tail_days=r.number("calendar.tail_days", lo=MAX_HORIZON_DAYS - 1, integer=True),
        working_weekdays=tuple(weekdays or ()),
        shutdowns=tuple(shutdowns),
        shift_start=r.time_("calendar.shift_start"),
        base_shift_hours=r.number("calendar.base_shift_hours", lo=0, hi=24, lo_open=True),
        max_shift_end=r.time_("calendar.max_shift_end"),
    )

    # fleet
    fleet = FleetParams(
        n_machines=r.number("fleet.n_machines", lo=1, integer=True),
        n_lines=r.number("fleet.n_lines", lo=1, integer=True),
        type_mix=r.mapping("fleet.type_mix", MACHINE_TYPES, shares=True),
        age_years_min=r.number("fleet.age_years_min", lo=0),
        age_years_max=r.number("fleet.age_years_max", lo=0),
        hpd_mean=r.number("fleet.hours_per_day.mean", lo=0, hi=24, lo_open=True),
        hpd_sd=r.number("fleet.hours_per_day.sd", lo=0),
        hpd_min=r.number("fleet.hours_per_day.min", lo=0, hi=24, lo_open=True),
        hpd_max=r.number("fleet.hours_per_day.max", lo=0, hi=24, lo_open=True),
        frailty_sigma=r.number("fleet.frailty_sigma", lo=0),
        criticality_high_types=r.str_list("fleet.criticality_high_types", MACHINE_TYPES),
        criticality_medium_types=r.str_list("fleet.criticality_medium_types", MACHINE_TYPES),
    )

    # failure modes
    mode_keys = sorted({p.split(".")[2] for p in values if p.startswith("failure.modes.")})
    raw_modes = {}
    for key in mode_keys:
        base = f"failure.modes.{key}"
        has_eta, has_from = f"{base}.eta_hours" in values, f"{base}.eta_from" in values
        if has_eta == has_from:
            problems.append(f"{base}: give exactly one of eta_hours or eta_from")
        fc = values.get(f"{base}.fault_code")
        if isinstance(fc, str):
            fc_by_type = {t: fc for t in MACHINE_TYPES}
        else:
            fc_by_type = r.mapping(f"{base}.fault_code", MACHINE_TYPES, numeric=False)
            if fc_by_type and not all(isinstance(x, str) and x for x in fc_by_type.values()):
                problems.append(f"{base}.fault_code: per-type codes must be non-empty strings")
        raw_modes[key] = dict(
            shape=r.number(f"{base}.shape", lo=0, lo_open=True),
            eta=r.number(f"{base}.eta_hours", lo=0, lo_open=True) if has_eta else None,
            eta_from=r.string(f"{base}.eta_from", tuple(mode_keys)) if has_from else None,
            fault_code_by_type=fc_by_type,
            component=r.string(f"{base}.component"),
        )
    modes = {}
    for key, m in raw_modes.items():
        eta = m["eta"]
        if m["eta_from"] is not None:
            target = raw_modes.get(m["eta_from"], {})
            eta = target.get("eta")
            if target.get("eta_from") is not None or eta is None:
                problems.append(f"failure.modes.{key}.eta_from: {m['eta_from']!r} must have its own eta_hours")
        modes[key] = ModeParams(key, m["shape"], eta, m["fault_code_by_type"], m["component"])
    type_modes_raw = r.mapping("failure.type_modes", MACHINE_TYPES, numeric=False) or {}
    type_modes = {}
    for t, lst in type_modes_raw.items():
        if not isinstance(lst, list) or not lst or not set(lst) <= set(modes) or len(set(lst)) != len(lst):
            problems.append(f"failure.type_modes.{t}: expected distinct modes from {sorted(modes)}, got {lst!r}")
        else:
            type_modes[t] = tuple(lst)
    failure = FailureParams(
        hazard_ratio_per_year=r.number("failure.hazard_ratio_per_year_of_age", lo=0, lo_open=True),
        type_eta_multiplier=r.mapping("failure.type_eta_multiplier", MACHINE_TYPES, positive=True),
        type_modes=type_modes,
        modes=modes,
    )

    repair = RepairParams(
        rho_adjust=r.prob("repair.rho_adjust"),
        p_part_replaced=r.prob("repair.p_part_replaced"),
        rho_pm=r.prob("repair.rho_pm"),
        p_poor_repair=r.prob("repair.p_poor_repair"),
        rho_poor=r.prob("repair.rho_poor"),
    )

    pm = PMParams(
        interval_working_days=r.number("pm.interval_working_days", lo=1, integer=True),
        p_on_time=r.prob("pm.p_on_time"),
        p_delayed=r.prob("pm.p_delayed"),
        p_skipped=r.prob("pm.p_skipped"),
        delay_min=r.number("pm.delay_working_days_min", lo=1, integer=True),
        delay_max=r.number("pm.delay_working_days_max", lo=1, integer=True),
        duration_median_min=r.number("pm.duration_median_min", lo=0, lo_open=True),
        duration_sigma=r.number("pm.duration_sigma", lo=0),
    )
    if None not in (pm.p_on_time, pm.p_delayed, pm.p_skipped) and abs(pm.p_on_time + pm.p_delayed + pm.p_skipped - 1) > 1e-9:
        problems.append("pm: p_on_time + p_delayed + p_skipped must sum to 1")
    if None not in (pm.delay_min, pm.delay_max, pm.interval_working_days):
        if pm.delay_max < pm.delay_min:
            problems.append("pm: delay_working_days_max < delay_working_days_min")
        if pm.delay_max >= pm.interval_working_days:
            problems.append("pm: delay_working_days_max must be below interval_working_days (PMs must not collide)")

    shares = r.mapping("minor_stops.fault_code_shares", shares=True)
    comp = r.mapping("minor_stops.fault_code_component", numeric=False)
    if shares and comp is not None and set(comp) != set(shares):
        problems.append("minor_stops.fault_code_component: keys must match fault_code_shares")
    minor = MinorStopParams(
        lambda0_per_hour=r.number("minor_stops.lambda0_per_hour", lo=0),
        gamma=r.number("minor_stops.gamma", lo=0),
        precursor_modes=r.str_list("minor_stops.precursor_modes", tuple(modes)),
        duration_median_min=r.number("minor_stops.duration_median_min", lo=0, lo_open=True),
        duration_sigma=r.number("minor_stops.duration_sigma", lo=0),
        fault_code_shares=shares,
        fault_code_component=comp,
    )

    w_med = r.number("durations.waiting_median_min", lo=0, lo_open=True)
    w_p90 = r.number("durations.waiting_p90_min", lo=0, lo_open=True)
    w_sigma = None
    if w_med is not None and w_p90 is not None:
        if w_p90 <= w_med:
            problems.append("durations.waiting_p90_min must exceed waiting_median_min")
        else:
            w_sigma = math.log(w_p90 / w_med) / 1.2815515655446004
    mult = r.mapping("durations.repair_mode_multiplier", positive=True)
    if mult and not set(mult) <= set(modes):
        problems.append(f"durations.repair_mode_multiplier: unknown modes {sorted(set(mult) - set(modes))}")
    durations = DurationParams(
        waiting_median_min=w_med,
        waiting_sigma=w_sigma,
        repair_adjust_median_min=r.number("durations.repair_adjust_median_min", lo=0, lo_open=True),
        repair_adjust_sigma=r.number("durations.repair_adjust_sigma", lo=0),
        repair_part_median_min=r.number("durations.repair_part_median_min", lo=0, lo_open=True),
        repair_part_sigma=r.number("durations.repair_part_sigma", lo=0),
        repair_mode_multiplier=mult,
    )

    presets = {}
    preset_paths = {p.split(".")[2] for p in values if p.startswith("recording.presets.")}
    if preset_paths != set(PRESET_NAMES):
        problems.append(f"recording.presets: must be exactly {list(PRESET_NAMES)}, got {sorted(preset_paths)}")
    for name in PRESET_NAMES:
        b = f"recording.presets.{name}"
        presets[name] = RecordingPreset(
            name=name,
            records_from_start_fraction=r.prob(f"{b}.records_from_start_fraction"),
            p_early_end=r.prob(f"{b}.p_early_end"),
            p_breakdown_unlogged=r.prob(f"{b}.p_breakdown_unlogged"),
            minor_stop_logged_fraction=r.prob(f"{b}.minor_stop_logged_fraction"),
            p_missing_fault_code=r.prob(f"{b}.p_missing_fault_code"),
            p_missing_downtime=r.prob(f"{b}.p_missing_downtime"),
            p_missing_component=r.prob(f"{b}.p_missing_component"),
            p_fault_misclassified=r.prob(f"{b}.p_fault_misclassified"),
            timestamp_rounding=r.string(f"{b}.timestamp_rounding", ROUNDING_MODES),
            p_pm_unlogged=r.prob(f"{b}.p_pm_unlogged"),
            line_multiplier_sigma=r.number(f"{b}.line_multiplier_sigma", lo=0),
            pm_logged=r.boolean(f"{b}.pm_logged"),
            p_missing_wait=r.prob(f"{b}.p_missing_wait"),
            fields_not_kept=r.str_list(f"{b}.fields_not_kept", OMITTABLE_FIELDS, allow_empty=True),
        )
    recording = RecordingParams(
        day_rounding_time=r.time_("recording.day_rounding_time"),
        records_start_stagger_days=r.number("recording.records_start_stagger_days", lo=0, integer=True),
        early_end_min_days=r.number("recording.early_end_min_days", lo=1, integer=True),
        presets=presets,
    )

    # cross-section consistency
    if fleet.age_years_min is not None and fleet.age_years_max is not None and fleet.age_years_max < fleet.age_years_min:
        problems.append("fleet: age_years_max < age_years_min")
    if None not in (fleet.hpd_min, fleet.hpd_max, fleet.hpd_mean):
        if not fleet.hpd_min <= fleet.hpd_mean <= fleet.hpd_max:
            problems.append("fleet.hours_per_day: need min <= mean <= max")
        if calendar.shift_start and calendar.max_shift_end and calendar.base_shift_hours:
            start_h = calendar.shift_start.hour + calendar.shift_start.minute / 60
            end_h = calendar.max_shift_end.hour + calendar.max_shift_end.minute / 60
            if start_h + max(fleet.hpd_max, calendar.base_shift_hours) > end_h + 1e-9:
                problems.append("calendar: shift_start + max(hours_per_day.max, base_shift_hours) exceeds max_shift_end")
    if fleet.n_lines and fleet.n_machines and fleet.n_lines > fleet.n_machines:
        problems.append("fleet: more lines than machines")
    for t, lst in type_modes.items():
        for m in lst:
            code = (modes[m].fault_code_by_type or {}).get(t)
            if not code:
                problems.append(f"failure.modes.{m}.fault_code: no code for type {t!r}")

    cal_meta = (raw.get("meta") or {}).get("calibration") or {}
    calibration_seed = cal_meta.get("seed") if isinstance(cal_meta, Mapping) else None
    if calibration_seed is not None and (isinstance(calibration_seed, bool) or not isinstance(calibration_seed, int)):
        problems.append(f"meta.calibration.seed: expected an integer, got {calibration_seed!r}")

    if problems:
        return None
    return SimConfig(
        name=str((raw.get("meta") or {}).get("name", "unnamed")),
        calendar=calendar, fleet=fleet, failure=failure, repair=repair, pm=pm, minor_stops=minor,
        durations=durations, recording=recording,
        targets={p.removeprefix("calibration_targets."): v for p, v in values.items() if p.startswith("calibration_targets.")},
        raw=raw, sources=sources, calibration_seed=calibration_seed,
    )


# --------------------------------------------------------------------------- public API


def parse_config(raw: Mapping, overrides: Optional[Mapping[str, Any]] = None) -> SimConfig:
    """Validate an already-parsed config tree. ``overrides`` maps dotted paths to new values."""
    problems: list[str] = []
    if not isinstance(raw, Mapping):
        raise ConfigError(["top level must be a mapping"])
    raw = copy.deepcopy(dict(raw))
    if overrides:
        _apply_overrides(raw, overrides, problems)
    meta = raw.get("meta", {})
    if not isinstance(meta, Mapping):
        problems.append("meta: must be a mapping")
    body = {k: v for k, v in raw.items() if k != "meta"}
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    _walk(body, "", problems, values, sources)
    _check_source_forms(sources, values, problems)
    if not problems:
        cfg = _build(raw, values, sources, problems)
        if cfg is not None:
            return cfg
    raise ConfigError(problems)


def load_config(path: str | Path, overrides: Optional[Mapping[str, Any]] = None) -> SimConfig:
    text = Path(path).read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError([f"YAML parse error: {exc}"]) from exc
    return parse_config(raw, overrides)
