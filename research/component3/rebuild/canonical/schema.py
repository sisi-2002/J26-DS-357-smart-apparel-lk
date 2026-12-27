"""Canonical machines/events record models (Phase 1).

Row-level rules live here as pydantic models. Table-level rules (uniqueness,
references between tables, record windows, as_of) live in ``validate.py``.
See ``research/component3/rebuild/SCHEMA.md`` for the meaning of each field.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from enum import Enum
from typing import Annotated, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError


class EventType(str, Enum):
    BREAKDOWN = "breakdown"
    PM = "pm"
    MINOR_STOP = "minor_stop"


class DataSource(str, Enum):
    AZURE_PDM = "azure_pdm"
    SIMULATED = "simulated"
    FACTORY = "factory"


class Criticality(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


MACHINE_COLUMNS: tuple[str, ...] = (
    "machine_id",
    "machine_type",
    "line_id",
    "criticality",
    "install_date",
    "records_start",
    "records_end",
    "hours_per_day",
    "data_source",
)

EVENT_COLUMNS: tuple[str, ...] = (
    "event_id",
    "machine_id",
    "timestamp",
    "end_time",
    "event_type",
    "fault_code",
    "component",
    "downtime_min",
    "wait_min",
    "repair_min",
    "data_source",
)

DEFAULT_DOWNTIME_TOLERANCE_MIN = 1.0


def _not_blank(value: str) -> str:
    if not value.strip():
        raise PydanticCustomError("required", "value is blank")
    return value


RequiredStr = Annotated[str, AfterValidator(_not_blank)]


def _naive(value: Optional[datetime]) -> Optional[datetime]:
    if value is not None and value.tzinfo is not None:
        raise PydanticCustomError(
            "tz_aware", "timestamps must be timezone-naive (got tz {tz})", {"tz": str(value.tzinfo)}
        )
    return value


def day_start(value: date) -> datetime:
    return datetime.combine(value, time.min)


def day_end_exclusive(value: date) -> datetime:
    """First instant after the given date; date windows include the whole day."""
    return day_start(value) + timedelta(days=1)


class MachineRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    machine_id: RequiredStr
    machine_type: RequiredStr
    line_id: Optional[str] = None
    criticality: Optional[Criticality] = None
    install_date: Optional[date] = None
    records_start: Optional[date] = None
    records_end: Optional[date] = None
    hours_per_day: Optional[float] = Field(default=None, gt=0, le=24)
    data_source: DataSource

    @model_validator(mode="after")
    def _record_window(self) -> "MachineRecord":
        if self.records_start and self.records_end and self.records_end < self.records_start:
            raise PydanticCustomError(
                "records_end_before_start",
                "records_end {end} is before records_start {start}",
                {"column": "records_end", "end": str(self.records_end), "start": str(self.records_start)},
            )
        if self.records_start and self.install_date and self.records_start < self.install_date:
            raise PydanticCustomError(
                "records_before_install",
                "records_start {start} is before install_date {install}",
                {"column": "records_start", "start": str(self.records_start), "install": str(self.install_date)},
            )
        return self


class EventRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: RequiredStr
    machine_id: RequiredStr
    timestamp: datetime
    end_time: Optional[datetime] = None
    event_type: EventType
    fault_code: Optional[str] = None
    component: Optional[str] = None
    downtime_min: Optional[float] = Field(default=None, ge=0)
    wait_min: Optional[float] = Field(default=None, ge=0)
    repair_min: Optional[float] = Field(default=None, ge=0)
    data_source: DataSource

    _check_naive = field_validator("timestamp", "end_time")(_naive)

    @model_validator(mode="after")
    def _duration(self, info: ValidationInfo) -> "EventRecord":
        if self.end_time is None:
            return self
        if self.end_time < self.timestamp:
            raise PydanticCustomError(
                "end_before_start",
                "end_time {end} is before timestamp {start}",
                {"column": "end_time", "end": str(self.end_time), "start": str(self.timestamp)},
            )
        if self.downtime_min is not None:
            context = info.context or {}
            tolerance = context.get("downtime_tolerance_min", DEFAULT_DOWNTIME_TOLERANCE_MIN)
            elapsed = (self.end_time - self.timestamp).total_seconds() / 60.0
            if abs(self.downtime_min - elapsed) > tolerance:
                raise PydanticCustomError(
                    "downtime_mismatch",
                    "downtime_min {downtime} disagrees with end_time - timestamp = {elapsed} min "
                    "(tolerance {tolerance} min)",
                    {
                        "column": "downtime_min",
                        "downtime": self.downtime_min,
                        "elapsed": round(elapsed, 3),
                        "tolerance": tolerance,
                    },
                )
        return self

    @model_validator(mode="after")
    def _waiting(self, info: ValidationInfo) -> "EventRecord":
        if self.wait_min is None or self.downtime_min is None:
            return self
        if self.wait_min > self.downtime_min:
            raise PydanticCustomError(
                "wait_exceeds_downtime",
                "wait_min {wait} is greater than downtime_min {downtime}",
                {"column": "wait_min", "wait": self.wait_min, "downtime": self.downtime_min},
            )
        if self.event_type is EventType.BREAKDOWN and self.repair_min is not None:
            tolerance = (info.context or {}).get("downtime_tolerance_min", DEFAULT_DOWNTIME_TOLERANCE_MIN)
            total = self.wait_min + self.repair_min
            if abs(total - self.downtime_min) > tolerance:
                raise PydanticCustomError(
                    "wait_repair_mismatch",
                    "wait_min + repair_min = {total} min disagrees with downtime_min {downtime} "
                    "(tolerance {tolerance} min)",
                    {
                        "column": "wait_min",
                        "total": round(total, 3),
                        "downtime": self.downtime_min,
                        "tolerance": tolerance,
                    },
                )
        return self
