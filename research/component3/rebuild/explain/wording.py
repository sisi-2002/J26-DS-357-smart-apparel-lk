"""One or two plain sentences per forecast, from a fixed template. Standard library only, so the app can reuse it.

The sentences describe the forecast. They name a "risk driver" and never say why a machine breaks down.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

ABOUT = 0.02  # explanations_v1.yaml: part4_wording.about_average_within


@dataclass(frozen=True)
class Facts:
    """What one sentence may use. ``contributions``: type, record and calendar, as probabilities."""
    horizon: int
    risk: float
    comparison: float  # the comparison machine's risk
    contributions: Mapping[str, float]
    machine_type: str
    type_known: bool
    days_observed: int
    breakdowns: int
    average_breakdowns: float  # an average machine in the same days observed
    own_share: float  # days / (days + k)
    working_days: int
    normal_working_days: int


def level(f: Facts, about: float = ABOUT) -> str:
    difference = f.risk - f.comparison
    return "about" if abs(difference) <= about else "higher" if difference > 0 else "lower"


def driver(f: Facts, about: float = ABOUT) -> Optional[str]:
    """The group with the largest contribution in the direction of the difference."""
    which = level(f, about)
    if which == "about":
        return None
    sign = 1 if which == "higher" else -1
    return max(f.contributions, key=lambda g: sign * f.contributions[g])


def _count(n: int, one: str, many: str) -> str:
    return f"{'no' if n == 0 else n} {one if n == 1 else many}"


def _record(f: Facts) -> str:
    average = f.average_breakdowns
    if round(average) == f.breakdowns and level(f) != "about":
        usual = f"about {average:.1f}"  # "5, about 5 is average" would explain nothing
    else:
        usual = f"about {round(average)}" if average >= 1 else "less than 1"
    return (f"{_count(f.breakdowns, 'recorded breakdown', 'recorded breakdowns')} in "
            f"{_count(f.days_observed, 'day', 'days')} ({usual} is average)")


def _driver_text(f: Facts, group: str) -> str:
    if group == "record":
        return f"its own record, {_record(f)}"
    if group == "type":
        return f"its machine type ({f.machine_type}), with {'more' if f.risk > f.comparison else 'fewer'} breakdowns than average"
    only = "only " if 0 < f.working_days < f.normal_working_days else ""
    return (f"{only}{_count(f.working_days, 'planned working day', 'planned working days')} in the next {f.horizon} days "
            f"({f.normal_working_days} is normal)")


def _basis(f: Facts) -> Optional[str]:
    """Said when the forecast rests mostly on an average, not on this machine's own record."""
    average = "the average for its type" if f.type_known else "the average of all machines"
    if f.days_observed == 0:
        known = "" if f.type_known else " and its type is not known to the model"
        return f"There are no records yet{known}, so this is based on {average}."
    if f.own_share < 0.5:
        records = f"With {_count(f.days_observed, 'day', 'days')} of records, this is still mostly based on {average}"
        return f"{records}." if f.type_known else f"{records}, as its type is not known to the model."
    return None if f.type_known else "Its type is not known to the model, so the average of all machines is used for that part."


def explain(f: Facts) -> str:
    which = level(f)
    first = {"about": "About average", "higher": "Higher than average", "lower": "Lower than average"}[which] + f" for the next {f.horizon} days"
    if which != "about":
        first += f"; main risk driver: {_driver_text(f, driver(f))}"
    elif f.days_observed > 0:
        first += f", with {_record(f)}"
    return " ".join(s for s in (first + ".", _basis(f)) if s)
