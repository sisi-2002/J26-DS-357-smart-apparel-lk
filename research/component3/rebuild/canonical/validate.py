"""Validate canonical machines/events tables and report every issue found.

The validator never modifies its inputs and never imputes: it reads copies of
row values, parses them with the pydantic models in ``schema.py``, then runs
table-level checks. All issues are collected; it does not stop at the first.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Hashable, Iterable, Optional

import pandas as pd
from pydantic import BaseModel, ValidationError

from .schema import (
    DEFAULT_DOWNTIME_TOLERANCE_MIN,
    EVENT_COLUMNS,
    MACHINE_COLUMNS,
    EventRecord,
    MachineRecord,
    day_end_exclusive,
    day_start,
)

ERROR = "error"
WARNING = "warning"
DEFAULT_LONG_DOWNTIME_MIN = 24 * 60.0

_RANGE_TYPES = {"greater_than", "greater_than_equal", "less_than", "less_than_equal"}


@dataclass(frozen=True)
class ValidationIssue:
    table: str  # "machines" or "events"
    row: Optional[Hashable]  # DataFrame index label; None for column/table issues
    key: Optional[str]  # machine_id or event_id when known
    column: Optional[str]
    rule: str  # stable code, e.g. "unknown_machine"
    message: str
    severity: str = ERROR  # "error" or "warning"


class CanonicalValidationError(ValueError):
    def __init__(self, report: "ValidationReport"):
        self.report = report
        super().__init__(report.summary())


@dataclass(frozen=True)
class ValidationReport:
    issues: tuple[ValidationIssue, ...] = ()

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(i for i in self.issues if i.severity == ERROR)

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(i for i in self.issues if i.severity == WARNING)

    @property
    def ok(self) -> bool:
        """True when there are no errors; warnings do not affect it."""
        return not self.errors

    def rules(self, severity: Optional[str] = None) -> set[str]:
        return {i.rule for i in self.issues if severity is None or i.severity == severity}

    def to_frame(self) -> pd.DataFrame:
        columns = list(ValidationIssue.__dataclass_fields__)
        return pd.DataFrame([asdict(i) for i in self.issues], columns=columns)

    def summary(self, max_per_rule: int = 5) -> str:
        if not self.issues:
            return "Canonical validation passed: no issues."
        head = (
            f"Canonical validation {'passed' if self.ok else 'FAILED'}: "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)."
        )
        lines = [head]
        groups: dict[tuple[str, str, str], list[ValidationIssue]] = {}
        for issue in self.issues:
            groups.setdefault((issue.severity, issue.table, issue.rule), []).append(issue)
        for (severity, table, rule), items in sorted(groups.items(), key=lambda kv: (kv[0][0] != ERROR, kv[0])):
            lines.append(f"[{severity}] {table}.{rule}: {len(items)} issue(s)")
            for issue in items[:max_per_rule]:
                where = []
                if issue.row is not None:
                    where.append(f"row={issue.row!r}")
                if issue.key is not None:
                    where.append(f"key={issue.key!r}")
                if issue.column is not None:
                    where.append(f"column={issue.column}")
                lines.append(f"  - {' '.join(where)}: {issue.message}")
            if len(items) > max_per_rule:
                lines.append(f"  ... and {len(items) - max_per_rule} more")
        return "\n".join(lines)

    def raise_if_invalid(self) -> None:
        if not self.ok:
            raise CanonicalValidationError(self)

    def __add__(self, other: "ValidationReport") -> "ValidationReport":
        return ValidationReport(self.issues + other.issues)


# --------------------------------------------------------------------------- helpers


def _check_columns(df: pd.DataFrame, table: str, expected: Iterable[str]) -> list[ValidationIssue]:
    expected = list(expected)
    issues = [
        ValidationIssue(table, None, None, col, "missing_column", f"required column '{col}' is missing")
        for col in expected
        if col not in df.columns
    ]
    issues += [
        ValidationIssue(table, None, None, str(col), "unexpected_column", f"column '{col}' is not in the canonical schema")
        for col in df.columns
        if col not in expected
    ]
    return issues


def _row_values(row: dict[str, Any]) -> dict[str, Any]:
    """Copy a row, turning pandas missing markers (NaN/NaT/None/NA) into None."""
    return {k: (None if _is_missing(v) else v) for k, v in row.items()}


def _is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # list-like values: not a missing marker
        return False


def _key(values: dict[str, Any], key_col: str) -> Optional[str]:
    value = values.get(key_col)
    return None if value is None else str(value)


def _map_error(err: dict[str, Any]) -> tuple[Optional[str], str, str]:
    """Return (column, rule, message) for one pydantic error entry."""
    ctx = err.get("ctx") or {}
    column = ctx.get("column") or (str(err["loc"][0]) if err.get("loc") else None)
    kind = err["type"]
    value = err.get("input")
    if value is None or kind == "missing":
        return column, "required", f"required value is missing"
    if kind == "required":
        return column, "required", f"required value is blank (got {value!r})"
    if kind == "enum":
        expected = ctx.get("expected", "")
        return column, "bad_enum", f"{value!r} is not allowed; expected one of {expected}"
    if kind in _RANGE_TYPES:
        return column, "out_of_range", f"{err['msg']} (got {value!r})"
    if kind.startswith(("string_", "float_", "int_", "date", "datetime", "bool_")) or kind in {
        "timezone_naive",
    }:
        return column, "bad_value", f"{err['msg']} (got {value!r})"
    # Custom rules raised by model/field validators keep their own code.
    if kind in {"tz_aware"}:
        return column, kind, f"{err['msg']} (got {value!r})"
    if kind in {"end_before_start", "downtime_mismatch", "wait_exceeds_downtime", "wait_repair_mismatch",
                "records_end_before_start", "records_before_install"}:
        return column, kind, err["msg"]
    return column, "bad_value", f"{err['msg']} (got {value!r})"


def _parse_rows(
    df: pd.DataFrame,
    table: str,
    model: type[BaseModel],
    columns: tuple[str, ...],
    key_col: str,
    context: Optional[dict[str, Any]] = None,
) -> tuple[list[ValidationIssue], list[tuple[Hashable, BaseModel]]]:
    issues: list[ValidationIssue] = []
    parsed: list[tuple[Hashable, BaseModel]] = []
    subset = df.loc[:, list(columns)]
    for label, raw in zip(subset.index, subset.to_dict("records")):
        values = _row_values(raw)
        try:
            parsed.append((label, model.model_validate(values, context=context)))
        except ValidationError as exc:
            key = _key(values, key_col)
            for err in exc.errors(include_url=False):
                column, rule, message = _map_error(err)
                issues.append(ValidationIssue(table, label, key, column, rule, message))
    return issues, parsed


def _duplicate_ids(df: pd.DataFrame, table: str, id_col: str) -> list[ValidationIssue]:
    ids = df[id_col]
    present = ids.notna()
    dup = ids[present & ids.duplicated(keep=False)]
    return [
        ValidationIssue(table, label, str(value), id_col, "duplicate_id", f"{id_col} {value!r} appears more than once")
        for label, value in dup.items()
    ]


# --------------------------------------------------------------------------- public API


def validate_machines(machines: pd.DataFrame) -> ValidationReport:
    report, _ = _validate_machines(machines)
    return report


def _validate_machines(machines: pd.DataFrame) -> tuple[ValidationReport, dict[str, MachineRecord]]:
    issues = _check_columns(machines, "machines", MACHINE_COLUMNS)
    if any(i.rule == "missing_column" for i in issues):
        return ValidationReport(tuple(issues)), {}
    row_issues, parsed = _parse_rows(machines, "machines", MachineRecord, MACHINE_COLUMNS, "machine_id")
    issues += row_issues
    issues += _duplicate_ids(machines, "machines", "machine_id")
    records: dict[str, MachineRecord] = {}
    for _, rec in parsed:
        records.setdefault(rec.machine_id, rec)  # first occurrence wins; duplicates are already errors
    return ValidationReport(tuple(issues)), records


def validate_events(
    events: pd.DataFrame,
    machines: pd.DataFrame,
    *,
    as_of: Optional[datetime] = None,
    downtime_tolerance_min: float = DEFAULT_DOWNTIME_TOLERANCE_MIN,
    long_downtime_min: float = DEFAULT_LONG_DOWNTIME_MIN,
) -> ValidationReport:
    """Validate the events table against ``machines``.

    Machine-table problems are not reported here (use ``validate_machines`` or
    ``validate_tables``); machines rows that fail validation are simply not
    used for the install/record-window/source checks.
    """
    if as_of is not None:
        as_of = pd.Timestamp(as_of).to_pydatetime()
        if as_of.tzinfo is not None:
            raise ValueError("as_of must be timezone-naive, like canonical timestamps")

    issues = _check_columns(events, "events", EVENT_COLUMNS)
    if any(i.rule == "missing_column" for i in issues):
        return ValidationReport(tuple(issues))

    context = {"downtime_tolerance_min": downtime_tolerance_min}
    row_issues, parsed = _parse_rows(events, "events", EventRecord, EVENT_COLUMNS, "event_id", context)
    issues += row_issues
    issues += _duplicate_ids(events, "events", "event_id")

    known_ids: set[str] = set()
    if "machine_id" in machines.columns:
        known_ids = {str(v) for v in machines["machine_id"] if not _is_missing(v)}
    _, machine_records = _validate_machines(machines)

    # Reference check on the raw column, so it is reported even when the rest
    # of the row fails parsing.
    for label, value, raw_key in zip(events.index, events["machine_id"], events["event_id"]):
        if not _is_missing(value) and str(value) not in known_ids:
            issues.append(
                ValidationIssue(
                    "events",
                    label,
                    None if _is_missing(raw_key) else str(raw_key),
                    "machine_id",
                    "unknown_machine",
                    f"machine_id {value!r} is not in the machines table",
                )
            )

    repeat_counts = Counter((r.machine_id, r.timestamp, r.event_type) for _, r in parsed)

    for label, ev in parsed:
        assert isinstance(ev, EventRecord)
        add = lambda column, rule, message, severity=ERROR: issues.append(  # noqa: E731
            ValidationIssue("events", label, ev.event_id, column, rule, message, severity)
        )
        times = [("timestamp", ev.timestamp)] + ([("end_time", ev.end_time)] if ev.end_time else [])

        machine = machine_records.get(ev.machine_id)
        if machine is not None:
            if machine.data_source != ev.data_source:
                add(
                    "data_source",
                    "source_mismatch",
                    f"event data_source {ev.data_source.value!r} differs from machine's "
                    f"{machine.data_source.value!r}",
                )
            if machine.install_date and ev.timestamp < day_start(machine.install_date):
                add(
                    "timestamp",
                    "before_install",
                    f"timestamp {ev.timestamp} is before install_date {machine.install_date}",
                )
            for column, value in times:
                if machine.records_start and value < day_start(machine.records_start):
                    add(
                        column,
                        "outside_record_window",
                        f"{column} {value} is before records_start {machine.records_start}",
                    )
                if machine.records_end and value >= day_end_exclusive(machine.records_end):
                    add(
                        column,
                        "outside_record_window",
                        f"{column} {value} is after records_end {machine.records_end}",
                    )
        if as_of is not None:
            for column, value in times:
                if value > as_of:
                    add(column, "after_as_of", f"{column} {value} is after as_of {as_of}")

        # Warnings: plausible data that deserves a look but is not invalid.
        if repeat_counts[(ev.machine_id, ev.timestamp, ev.event_type)] > 1:
            add(
                "timestamp",
                "duplicate_event",
                f"another {ev.event_type.value!r} event exists for machine {ev.machine_id!r} at {ev.timestamp}",
                WARNING,
            )
        if ev.downtime_min is not None and ev.downtime_min > long_downtime_min:
            add(
                "downtime_min",
                "long_downtime",
                f"downtime_min {ev.downtime_min} exceeds {long_downtime_min} min",
                WARNING,
            )

    return ValidationReport(tuple(issues))


def validate_tables(
    machines: pd.DataFrame,
    events: pd.DataFrame,
    *,
    as_of: Optional[datetime] = None,
    downtime_tolerance_min: float = DEFAULT_DOWNTIME_TOLERANCE_MIN,
    long_downtime_min: float = DEFAULT_LONG_DOWNTIME_MIN,
) -> ValidationReport:
    """Validate both tables and return one combined report."""
    return validate_machines(machines) + validate_events(
        events,
        machines,
        as_of=as_of,
        downtime_tolerance_min=downtime_tolerance_min,
        long_downtime_min=long_downtime_min,
    )
