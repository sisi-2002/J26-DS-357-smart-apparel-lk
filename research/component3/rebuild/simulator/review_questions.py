"""Questions for the expert review pack (SIMULATOR_SPEC §11).

Every value shown is read from the config, never typed here. Each ``assumption``
parameter must be claimed by a main question, an appendix question, or
``MODELLING_ONLY``; ``unassigned`` returns any that are not.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .config import SimConfig

TYPE_NAMES = {
    "lockstitch": "single-needle lockstitch",
    "overlock": "overlock",
    "flatlock": "flatlock / coverstitch",
    "other": "other (bartack, buttonhole, kansai)",
}
FAULT_NAMES = {
    "NEEDLE": "Needle breaking or bent, needle bar",
    "TIMING": "Skipped stitches, hook/looper timing out",
    "HOOK_TIMING": "Skipped stitches, hook timing out",
    "LOOPER_TIMING": "Skipped stitches, looper timing out",
    "TENSION": "Thread breaking, uneven tension",
    "FEED": "Feed problem, wrong stitch length",
    "LUBRICATION": "Oil leak or not enough oil",
    "KNIFE": "Knife / trimmer not cutting",
    "MOTOR_ELECTRICAL": "Motor, pedal, sensor or other electrical fault",
    "LOOPER_PLAY": "Looper loose, uneven cover stitch",
    "JAM": "Fabric or thread jam",
}
ROUNDING_TEXT = {"exact": "exact time", "hour": "nearest full hour before it", "day": "date only"}
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass(frozen=True)
class Row:
    label: str
    value: str
    unit: str = ""
    kind: str = "number"  # "number": realistic / too high / too low; "choice": right / wrong


@dataclass(frozen=True)
class Question:
    id: str
    section: str  # "main" or "appendix"
    text: str
    rows: tuple[Row, ...]
    paths: tuple[str, ...]  # config parameters this question covers
    help: str = ""


@dataclass(frozen=True)
class ModellingGroup:
    pattern: str  # regular expression matched against the whole path
    reason: str


MODELLING_ONLY: tuple[ModellingGroup, ...] = (
    ModellingGroup(r"calendar\.(emitted_start|emitted_years|burn_in_years|tail_days)",
                   "length and dates of the simulation, not a claim about factories"),
    ModellingGroup(r"fleet\.n_machines", "size of the simulated factory, chosen for sample size"),
    ModellingGroup(r"failure\.modes\.\w+\.eta_(hours|from)|minor_stops\.lambda0_per_hour",
                   "solved by calibration from main questions 1-3, or copied from another fault"),
    ModellingGroup(r"minor_stops\.(precursor_modes|fault_code_component)", "internal links between faults and parts"),
    ModellingGroup(r"(pm|minor_stops)\.duration_sigma|durations\.repair_(adjust|part)_sigma",
                   "statistical spread; the low and high estimates of the matching duration question inform it"),
    ModellingGroup(r"calibration_targets\.prevalence_7d", "follows from the breakdown rate"),
    ModellingGroup(r"recording\.presets\.(complete|typical|poor)\..+",
                   "test conditions for the record-quality study (N2), not claims about a factory"),
    ModellingGroup(r"recording\.presets\.factory_like\.(line_multiplier_sigma|minor_stop_logged_fraction|"
                   r"p_pm_unlogged|pm_logged|fields_not_kept)",
                   "copied from how the factory described its two documents; covered by the records questions"),
    ModellingGroup(r"recording\.day_rounding_time", "placeholder time when only a date is recorded"),
)

RECORD_QUESTIONS = (
    "When the book says how long a machine was down, does that time start when the machine stopped, "
    "or when the mechanic arrived?",
    "Which stops get written in the book? Are short ones left out, and are stops written that are not machine "
    "breakdowns (no work, power cut)?",
    "Is servicing (PM) done but not written anywhere? If so, how often is it done?",
)


def _n(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".rstrip("0").rstrip(".")


def _in_100(p: float) -> str:
    return _n(100 * p)


def build_questions(cfg: SimConfig, type_rates: dict[str, float]) -> list[Question]:
    """All questions, most important first. ``type_rates``: breakdowns per machine-month in a simulated run."""
    t, d, rec = cfg.targets, cfg.durations, cfg.recording
    fac = rec.presets["factory_like"]
    w_p90 = d.waiting_median_min * math.exp(1.2815515655446004 * d.waiting_sigma)
    shares = t["lockstitch_mode_shares"]
    ct = "calibration_targets"
    q: list[Question] = []

    def add(section: str, text: str, rows: list[Row], paths: list[str], help: str = "") -> None:
        prefix = "Q" if section == "main" else "A"
        number = sum(x.section == section for x in q) + 1
        q.append(Question(f"{prefix}{number}", section, text, tuple(rows), tuple(paths), help))

    # ------------------------------------------------------------ main part, most important first
    lo, hi = t["breakdowns_per_machine_month"]
    add("main", "How often does one machine break down and need a mechanic?",
        [Row(f"Breakdowns per machine per month (we use a range of {_n(lo)} to {_n(hi)})",
             _n(t["breakdowns_per_machine_month_point"]), "per month")],
        [f"{ct}.breakdowns_per_machine_month", f"{ct}.breakdowns_per_machine_month_point"],
        "Average over all sewing machines, old and new.")
    lo, hi = t["all_stops_per_machine_month"]
    add("main", "Counting short stops as well (thread break, jam, needle change), how often does one machine stop?",
        [Row(f"All stops per machine per month (we use a range of {_n(lo)} to {_n(hi)})",
             _n(t["all_stops_per_machine_month_point"]), "per month")],
        [f"{ct}.all_stops_per_machine_month", f"{ct}.all_stops_per_machine_month_point"])
    add("main", "Out of 100 breakdowns on single-needle lockstitch machines, how many are of each kind?",
        [Row(FAULT_NAMES.get(k, "Anything else"), _in_100(v), "out of 100") for k, v in shares.items()],
        [f"{ct}.lockstitch_mode_shares"], "The numbers should add up to about 100.")
    add("main", "How long does the machine wait before the mechanic starts?",
        [Row("Usual wait", _n(d.waiting_median_min), "minutes"),
         Row("On a bad day, 1 time in 10, the wait is longer than", _n(w_p90), "minutes")],
        ["durations.waiting_median_min", "durations.waiting_p90_min"])
    add("main", "Once the mechanic starts, how long does the repair take?",
        [Row("Adjustment only, no new part", _n(d.repair_adjust_median_min), "minutes"),
         Row("A part is replaced", _n(d.repair_part_median_min), "minutes")],
        ["durations.repair_adjust_median_min", "durations.repair_part_median_min"], "Do not count the waiting time.")
    add("main", "Out of 100 breakdowns, in how many is a part replaced?",
        [Row("Part replaced", _in_100(cfg.repair.p_part_replaced), "out of 100")], ["repair.p_part_replaced"])
    add("main", "Out of 100 repairs by adjustment, how many do not really fix the problem, so it soon comes back?",
        [Row("Repair did not hold", _in_100(cfg.repair.p_poor_repair), "out of 100")], ["repair.p_poor_repair"])
    add("main", "How often should a mechanic service each machine (planned maintenance)?",
        [Row("One service every", str(cfg.pm.interval_working_days), "working days")], ["pm.interval_working_days"])
    add("main", "Out of 100 planned services, how many are done on time, late, or not at all?",
        [Row("On time", _in_100(cfg.pm.p_on_time), "out of 100"), Row("Late", _in_100(cfg.pm.p_delayed), "out of 100"),
         Row("Not done", _in_100(cfg.pm.p_skipped), "out of 100")],
        ["pm.p_on_time", "pm.p_delayed", "pm.p_skipped"])
    add("main", "How much of a machine's wear does a good service take away?",
        [Row("0 = no difference, 100 = like new", _in_100(cfg.repair.rho_pm), "out of 100")], ["repair.rho_pm"])
    base = type_rates.get("lockstitch") or float("nan")
    add("main", "Compared with lockstitch machines, how often do the other types break down?",
        [Row(f"For every 10 lockstitch breakdowns, the same number of {TYPE_NAMES[k]} machines have",
             _n(10 * type_rates[k] / base), "breakdowns")
         for k in ("overlock", "flatlock", "other") if k in type_rates],
        ["failure.type_eta_multiplier"], "These numbers come out of our simulation; they are not typed in directly.")
    ten = cfg.failure.hazard_ratio_per_year**10
    add("main", "How much more likely is an old machine to break down?",
        [Row("In the same condition, a machine 10 years older is more likely to break down on any day by",
             _n(ten), "times")], ["failure.hazard_ratio_per_year_of_age"])
    add("main", "Do short stops (thread breaks, jams) become more frequent before a bigger breakdown?",
        [Row("A worn machine has short stops more often than a freshly repaired one, by",
             _n(1 + cfg.minor_stops.gamma), "times")], ["minor_stops.gamma"], "1 means no warning at all.")
    add("main", "How long does a short stop last?",
        [Row("Usual short stop", _n(cfg.minor_stops.duration_median_min), "minutes")],
        ["minor_stops.duration_median_min"])

    # ------------------------------------------------------------ appendix
    fl, cal = cfg.fleet, cfg.calendar
    add("appendix", "Out of 100 sewing machines, how many are of each type?",
        [Row(TYPE_NAMES[k].capitalize(), _in_100(v), "out of 100") for k, v in fl.type_mix.items()], ["fleet.type_mix"])
    add("appendix", "How many machines are on one line?",
        [Row("Machines per line", _n(fl.n_machines / fl.n_lines), "machines")], ["fleet.n_lines"])
    add("appendix", "How old are the machines?",
        [Row("Newest", _n(fl.age_years_min), "years"), Row("Oldest", _n(fl.age_years_max), "years")],
        ["fleet.age_years_min", "fleet.age_years_max"])
    add("appendix", "How many hours a day does a machine run?",
        [Row("Usual", _n(fl.hpd_mean), "hours"), Row("Least", _n(fl.hpd_min), "hours"),
         Row("Most", _n(fl.hpd_max), "hours")],
        ["fleet.hours_per_day.mean", "fleet.hours_per_day.sd", "fleet.hours_per_day.min", "fleet.hours_per_day.max"])
    shut = "; ".join(f"{a[1]:02d}/{a[0]:02d} to {b[1]:02d}/{b[0]:02d}" for a, b in cal.shutdowns)
    add("appendix", "When does the factory work?",
        [Row("Working days", ", ".join(WEEKDAYS[i] for i in cal.working_weekdays), kind="choice"),
         Row("Shift starts", cal.shift_start.strftime("%H:%M"), kind="choice"),
         Row("Normal shift length", _n(cal.base_shift_hours), "hours"),
         Row("Latest finish with overtime", cal.max_shift_end.strftime("%H:%M"), kind="choice"),
         Row("Closed every year (day/month)", shut or "never", kind="choice")],
        [f"calendar.{k}" for k in ("working_weekdays", "shift_start", "base_shift_hours", "max_shift_end", "shutdowns")])
    add("appendix", "Which machines hurt production most when they stop?",
        [Row("High", ", ".join(TYPE_NAMES[k] for k in fl.criticality_high_types)
             + "; also the only machine of its type on a line", kind="choice"),
         Row("Medium", ", ".join(TYPE_NAMES[k] for k in fl.criticality_medium_types), kind="choice")],
        ["fleet.criticality_high_types", "fleet.criticality_medium_types"])
    add("appendix", "How different are machines of the same type and age?",
        [Row("The worst 1 in 10 are more likely to break down than an average one by at least",
             _n(math.exp(1.2815515655446004 * fl.frailty_sigma)), "times")], ["fleet.frailty_sigma"])
    modes = cfg.failure.modes
    add("appendix", "Which faults happen on which machine type?",
        [Row(TYPE_NAMES[k].capitalize(), "; ".join(FAULT_NAMES.get(m, m) for m in ms), kind="choice")
         for k, ms in cfg.failure.type_modes.items()],
        ["failure.type_modes"] + [f"failure.modes.{m}.fault_code" for m in modes])
    add("appendix", "Which part does each fault belong to?",
        [Row(FAULT_NAMES.get(k, k), m.component.replace("_", " "), kind="choice") for k, m in modes.items()],
        [f"failure.modes.{m}.component" for m in modes])
    by_shape: dict[float, list[str]] = {}
    for k, m in modes.items():
        by_shape.setdefault(m.shape, []).append(FAULT_NAMES.get(k, k))
    add("appendix", "Do faults become more likely as a machine runs on after its last repair?",
        [Row("With 4 times the wear, more likely by (" + "; ".join(names) + ")", _n(4 ** (shape - 1)),
             "time (no change)" if shape == 1 else "times")
         for shape, names in by_shape.items()],
        [f"failure.modes.{m}.shape" for m in modes], "1 means it happens at random, whatever the wear.")
    add("appendix", "How much wear does a repair by adjustment take away?",
        [Row("Good adjustment (0 = none, 100 = like new)", _in_100(cfg.repair.rho_adjust), "out of 100"),
         Row("Adjustment that did not hold", _in_100(cfg.repair.rho_poor), "out of 100")],
        ["repair.rho_adjust", "repair.rho_poor"])
    add("appendix", "Do some faults take longer or shorter to repair than the usual time?",
        [Row(FAULT_NAMES.get(k, k), _n(v), "times the usual") for k, v in d.repair_mode_multiplier.items()],
        ["durations.repair_mode_multiplier"])
    add("appendix", "Planned service: how long does it take, and how late can it be?",
        [Row("One service takes", _n(cfg.pm.duration_median_min), "minutes"),
         Row("Shortest delay", str(cfg.pm.delay_min), "working day(s)"),
         Row("Longest delay", str(cfg.pm.delay_max), "working day(s)")],
        ["pm.duration_median_min", "pm.delay_working_days_min", "pm.delay_working_days_max"])
    add("appendix", "Out of 100 short stops, how many are of each kind?",
        [Row(FAULT_NAMES.get(k, k), _in_100(v), "out of 100") for k, v in cfg.minor_stops.fault_code_shares.items()],
        ["minor_stops.fault_code_shares"])
    b = "recording.presets.factory_like"
    add("appendix", "How complete is a production downtime book?",
        [Row("Breakdowns never written down", _in_100(fac.p_breakdown_unlogged), "out of 100"),
         Row("Problem not written", _in_100(fac.p_missing_fault_code), "out of 100"),
         Row("Part not written", _in_100(fac.p_missing_component), "out of 100"),
         Row("Wrong problem written", _in_100(fac.p_fault_misclassified), "out of 100"),
         Row("Down time not written", _in_100(fac.p_missing_downtime), "out of 100"),
         Row("Mechanic's delay not written", _in_100(fac.p_missing_wait), "out of 100"),
         Row("Time of the stop is written as", ROUNDING_TEXT[fac.timestamp_rounding], kind="choice")],
        [f"{b}.{k}" for k in ("p_breakdown_unlogged", "p_missing_fault_code", "p_missing_component",
                              "p_fault_misclassified", "p_missing_downtime", "p_missing_wait", "timestamp_rounding")])
    add("appendix", "How do rented machines come and go?",
        [Row("Already there when the records start", _in_100(fac.records_from_start_fraction), "out of 100"),
         Row("The rest arrive during the first", str(rec.records_start_stagger_days), "days"),
         Row("Sent back before the end", _in_100(fac.p_early_end), "out of 100"),
         Row("Shortest rent", str(rec.early_end_min_days), "days")],
        [f"{b}.records_from_start_fraction", f"{b}.p_early_end", "recording.records_start_stagger_days",
         "recording.early_end_min_days"])
    return q


def assumptions(cfg: SimConfig) -> list[str]:
    return [p for p, s in cfg.sources.items() if s == "assumption"]


def open_questions(cfg: SimConfig, questions: list[Question]) -> list[Question]:
    """Drop questions whose parameters no longer include any ``assumption``."""
    return [q for q in questions if any(cfg.sources.get(p) == "assumption" for p in q.paths)]


def modelling_reason(path: str) -> str | None:
    return next((g.reason for g in MODELLING_ONLY if re.fullmatch(g.pattern, path)), None)


def unassigned(cfg: SimConfig, questions: list[Question]) -> list[str]:
    asked = {p for q in questions for p in q.paths}
    return [p for p in assumptions(cfg) if p not in asked and modelling_reason(p) is None]
