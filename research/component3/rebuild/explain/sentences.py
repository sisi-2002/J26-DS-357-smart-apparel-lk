"""The facts behind every sentence, and a check of the sentence against them that does not use the template's own code."""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from comparison.hazard import HazardModel
from dataset.protocol import HORIZONS
import pandas as pd

from .plan import GROUPS
from .shapley import average_breakdowns, own_share
from .wording import Facts

SIGN_WORDS = {"Higher than average": 1, "Lower than average": -1, "About average": 0}


def facts(model: HazardModel, rows: pd.DataFrame, p: np.ndarray, base: np.ndarray, phi: np.ndarray, normal: dict) -> list[list[Facts]]:
    """Per row, the facts for 7, 14 and 30 days."""
    share, average = own_share(model, rows), average_breakdowns(model, rows)
    out = []
    for i, r in enumerate(rows.itertuples(index=False)):
        out.append([Facts(
            horizon=h, risk=float(p[i, j]), comparison=float(base[i, j]), contributions=dict(zip(GROUPS, map(float, phi[i, j]))),
            machine_type=r.machine_type, type_known=r.machine_type in model.model.type_rate, days_observed=int(r.days_observed),
            breakdowns=0 if np.isnan(r.bd_count_all) else int(r.bd_count_all), average_breakdowns=float(average[i]), own_share=float(share[i]),
            working_days=int(getattr(r, f"working_days_next_{h}")), normal_working_days=int(normal[h])) for j, h in enumerate(HORIZONS)])
    return out


def problems(text: str, f: Facts, rules: dict) -> list[str]:
    """What the sentence says, read back from its words, against the numbers."""
    bad = []
    said = [s for w, s in SIGN_WORDS.items() if text.startswith(w)]
    difference = f.risk - f.comparison
    true = 0 if abs(difference) <= rules["about_average_within"] else int(np.sign(difference))
    if said != [true]:
        bad.append("level")
    named = [g for g, words in (("record", "risk driver: its own record"), ("type", "risk driver: its machine type"),
                                ("calendar", "planned working day")) if words in text]
    if true == 0 and named or true != 0 and (len(named) != 1 or true * f.contributions[named[0]] < max(true * c for c in f.contributions.values())):
        bad.append("driver")
    if named == ["type"] and (" more breakdowns than average" in text) != (true > 0):
        bad.append("direction of the type")
    m = re.search(r"(no|\d+) recorded breakdowns? in (\d+) days? \((about ([\d.]+)|less than 1) is average\)", text)
    if m:
        count, usual = 0 if m[1] == "no" else int(m[1]), float(m[4]) if m[4] else 0.5
        if (count, int(m[2])) != (f.breakdowns, f.days_observed) or abs(usual - f.average_breakdowns) > 0.51:
            bad.append("numbers of the record")
        if named == ["record"] and np.sign(count - usual) != true:
            bad.append("direction of the record")
    elif named == ["record"]:
        bad.append("record without numbers")
    m = re.search(r"(no|\d+) planned working days? in the next (\d+) days \((\d+) is normal\)", text)
    if m and ((0 if m[1] == "no" else int(m[1])), int(m[2]), int(m[3])) != (f.working_days, f.horizon, f.normal_working_days):
        bad.append("numbers of the calendar")
    if f"for the next {f.horizon} days" not in text:
        bad.append("horizon")
    if (f.days_observed == 0) != ("There are no records yet" in text):
        bad.append("new machine")
    m = re.search(r"Only (\d+) days? of records( and its type is not known to the model)?, so the average (for its type|of all machines) "
                  r"still counts for more than its own record\.", text)
    if (0 < f.days_observed and f.own_share < 0.5) != bool(m) or bool(m) != ("counts for more" in text):
        bad.append("little history")
    if m and (int(m[1]) != f.days_observed or (m[3] == "for its type") != f.type_known):
        bad.append("numbers of the little history")
    if f.type_known == ("not known to the model" in text):
        bad.append("unknown type")
    if any(w in text.lower() for w in rules["banned"]):
        bad.append("banned word")
    if len(re.findall(r"\.(?:\s|$)", text)) > rules["max_sentences"]:
        bad.append("too long")
    return bad


def case_of(f: Facts) -> Sequence[str]:
    """Which declared cases a row belongs to."""
    return [n for n, yes in (("new machine", f.days_observed == 0), ("unknown type", not f.type_known),
                             ("closure week", f.working_days < f.normal_working_days),
                             ("little history", 0 < f.days_observed and f.own_share < 0.5)) if yes]
