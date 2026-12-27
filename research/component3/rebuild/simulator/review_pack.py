"""Export the expert review pack (run from research/component3/rebuild).

    python -m simulator.review_pack --config simulator/config/v1_calibrated.yaml --seed 42 --out simulator/runs

Writes one folder: a printable questionnaire, three simulated machine histories laid
out like a downtime book, a CSV for the answers, and notes for the interviewer.
Everything is SIMULATED; no page may be read as a factory record.
"""
from __future__ import annotations

import argparse
import csv
import io
import shutil
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from dataset.protocol import refuse_reserved_seed

from .config import ConfigError, SimConfig, load_config
from .engine import TrueHistory, simulate_truth
from .review_questions import (
    FAULT_NAMES,
    RECORD_QUESTIONS,
    TYPE_NAMES,
    Question,
    assumptions,
    build_questions,
    modelling_reason,
    open_questions,
    unassigned,
)

LABEL = "SIMULATED - made by a computer model for research. Not records from any factory."
HISTORY_RANKS = {"low": 0.10, "middle": 0.50, "high": 0.90}
ANSWER_COLUMNS = ("row_id", "part", "question", "item", "our_value", "unit", "value_origin", "answer",
                  "estimate_low", "estimate_usual", "estimate_high", "comment", "config_paths")

CSS = """
@page { size: A4 landscape; margin: 11mm 12mm; }
body { font: 10.5pt/1.3 "Segoe UI", Arial, sans-serif; color: #111; max-width: 270mm; margin: 0 auto; padding: 8mm; }
h1 { font-size: 18pt; margin: 0 0 2mm; } h2 { font-size: 13pt; margin: 8mm 0 2mm; }
.label { border: 2px solid #111; padding: 2mm 3mm; font-weight: 700; margin: 3mm 0; }
table { border-collapse: collapse; width: 100%; } thead { display: table-header-group; }
th, td { border: 1px solid #777; padding: 1mm 2mm; text-align: left; vertical-align: top; }
th { background: #eee; font-size: 9.5pt; } tr { break-inside: avoid; }
tr.q td { background: #f6f6f6; font-weight: 600; break-after: avoid; } tr.q small { font-weight: 400; }
td.num, td.tick { text-align: center; white-space: nowrap; } td.fill { min-width: 18mm; }
tr.sheet th { background: #fff; border: 0; padding: 0 0 1mm; }
.questions tbody { break-inside: avoid; } .questions { table-layout: fixed; } .page { break-before: page; } .line { border-bottom: 1px solid #777; height: 8mm; }
.sim { color: #555; font-size: 9pt; } .ask { break-inside: avoid; }
@media print { body { padding: 0; } }
"""


class CoverageError(RuntimeError):
    pass


def _page(title: str, body: str) -> str:
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>SIMULATED - {escape(title)}</title>'
            f"<style>{CSS}</style></head><body>\n<h1>{escape(title)}</h1>\n<p class=\"label\">{LABEL}</p>\n"
            f"{body}\n</body></html>\n")


def type_rates(history: TrueHistory) -> dict[str, float]:
    ev = history.events
    bd = ev.loc[ev.event_type == "breakdown", "machine_id"]
    kind = pd.Series(history.fleet.machine_type, index=history.fleet.machine_id)
    months = ((history.calendar.emitted_end - history.calendar.emitted_start).days + 1) / 30.4375
    counts = bd.map(kind).value_counts()
    return {t: counts.get(t, 0) / (n * months) for t, n in kind.value_counts().items()}


# --------------------------------------------------------------------------- questionnaire


def _question_table(questions: list[Question]) -> str:
    widths = (4, 29, 24, 8, 7, 7, 8, 6.5, 6.5)
    head = ('<table class="questions"><colgroup>' + "".join(f'<col style="width:{w}%">' for w in widths)
            + f'</colgroup><thead><tr class="sheet"><th colspan="9">{LABEL}</th></tr><tr><th>No.</th><th>Question</th><th>Our value</th><th>Realistic</th><th>Too high</th>'
            "<th>Too low</th><th>Your estimate</th><th>Low</th><th>High</th></tr></thead>")
    parts = [head]
    for q in questions:
        note = f" <small>{escape(q.help)}</small>" if q.help else ""
        parts.append(f'<tbody><tr class="q"><td>{q.id}</td><td colspan="8">{escape(q.text)}{note}</td></tr>')
        for r in q.rows:
            ticks = ('<td class="tick">&#9744;</td>' * 3 if r.kind == "number" else
                     '<td class="tick">&#9744; right</td><td class="tick" colspan="2">&#9744; wrong</td>')
            fills = '<td class="fill"></td>' * 3 if r.kind == "number" else '<td class="fill" colspan="3"></td>'
            value = f"{escape(r.value)} {escape(r.unit)}".strip()
            cls = ' class="num"' if r.kind == "number" else ""
            parts.append(f"<tr><td></td><td>{escape(r.label)}</td><td{cls}>{value}</td>{ticks}{fills}</tr>")
        parts.append("</tbody>")
    return "".join(parts) + "</table>"


def questionnaire_html(questions: list[Question]) -> str:
    main = [q for q in questions if q.section == "main"]
    appendix = [q for q in questions if q.section == "appendix"]
    body = [
        "<p>We are building a computer model of sewing machine breakdowns. We chose the values below ourselves and "
        "need someone with floor experience to correct them. There are no wrong answers. Skip anything you do not "
        "know. Rough numbers are fine.</p>",
        "<p>Interview ID: ____________ &nbsp; Date: ____________ &nbsp; Job: ______________________ &nbsp; "
        "Years with sewing machines: ______</p>",
        "<h2>Part 1. Main questions</h2>", _question_table(main),
        "<h2>Part 2. How stops are written down</h2><ol>",
        *(f'<li>{escape(t)}<div class="line"></div></li>' for t in RECORD_QUESTIONS),
        "</ol><p class=\"ask\"><b>Part 3. Three example machines:</b> please look at the separate sheet of machine "
        "histories.</p>",
    ]
    if appendix:
        body += ['<div class="page"></div><h2>Appendix. Only if there is time</h2>', _question_table(appendix)]
    return _page("Sewing machine breakdowns: questions for an expert", "\n".join(body))


def answers_csv(questions: list[Question]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(ANSWER_COLUMNS)
    origin = "SIMULATED model setting, not factory data"
    for q in questions:
        for i, r in enumerate(q.rows, 1):
            w.writerow([f"{q.id}.{i}", q.section, q.text, r.label, r.value, r.unit, origin, "", "", "", "", "",
                        " ".join(q.paths)])
    for i, text in enumerate(RECORD_QUESTIONS, 1):
        w.writerow([f"R{i}", "records", text, "", "", "", "", "", "", "", "", "", ""])
    return buf.getvalue()


# --------------------------------------------------------------------------- machine histories


def pick_histories(history: TrueHistory) -> tuple[pd.Timestamp, pd.Timestamp, dict[str, str]]:
    """One year and three machines, by a fixed rule so no history is hand-picked.

    The year is the second emitted year (the first if there is only one). Machines are
    sorted by true breakdowns in it, then machine_id, and taken at fixed ranks.
    """
    start = pd.Timestamp(history.calendar.emitted_start)
    if history.config.calendar.emitted_years > 1:
        start += pd.DateOffset(years=1)
    end = start + pd.DateOffset(years=1)
    ev = history.events
    rows = ev[(ev.event_type == "breakdown") & (ev.timestamp >= start) & (ev.timestamp < end)]
    counts = rows.machine_id.value_counts().reindex(history.fleet.machine_id, fill_value=0)
    order = sorted(counts.index, key=lambda m: (counts[m], m))
    if len(order) < len(HISTORY_RANKS):
        raise ValueError("need at least 3 machines for the sample histories")
    return start, end, {name: order[int(round(f * (len(order) - 1)))] for name, f in HISTORY_RANKS.items()}


def histories_html(history: TrueHistory) -> tuple[str, list[str]]:
    start, end, picks = pick_histories(history)
    fleet, ev = history.fleet, history.events
    first, last = f"{start:%d/%m/%Y}", f"{end - pd.Timedelta(days=1):%d/%m/%Y}"
    body = [f"<p>Each sheet shows every breakdown our model made for one machine from {first} to {last}. A real book "
            "often leaves out the problem; here it is always filled in so you can judge it. Services and short stops "
            "are not shown.</p>"]
    notes = []
    for k, machine in enumerate(sorted(picks.values())):
        i = int(np.flatnonzero(fleet.machine_id == machine)[0])
        rows = ev[(ev.machine_id == machine) & (ev.event_type == "breakdown") & (ev.timestamp >= start)
                  & (ev.timestamp < end)].sort_values("timestamp")
        rank = next(name for name, m in picks.items() if m == machine)
        notes.append(f"Machine {machine}: {rank} breakdown count ({len(rows)} in the year), "
                     f"{TYPE_NAMES[fleet.machine_type[i]]}.")
        age = (start.date() - fleet.install_date[i].astype(object)).days / 365.25
        if k:
            body.append('<div class="page"></div>')
        body.append(f"<h2>Machine {machine}: {escape(TYPE_NAMES[fleet.machine_type[i]])}, line {fleet.line_id[i]}, "
                    f"about {max(age, 0):.0f} years old</h2>")
        body.append(f'<table><thead><tr class="sheet"><th colspan="7">{LABEL}</th></tr>'
                    "<tr><th>Date</th><th>Time stopped</th><th>Machine no.</th><th>Problem</th>"
                    "<th>Machine down (min)</th><th>Mechanic late (min)</th><th>Signed</th></tr></thead><tbody>")
        for r in rows.itertuples():
            body.append(f"<tr><td>{r.timestamp:%d/%m/%Y}</td><td>{r.timestamp:%H:%M}</td><td>{machine}</td>"
                        f"<td>{escape(FAULT_NAMES.get(r.fault_code, r.fault_code))}</td>"
                        f'<td class="num">{r.downtime_min:.0f}</td><td class="num">{r.waiting_min:.0f}</td>'
                        '<td class="sim">SIMULATED</td></tr>')
        if rows.empty:
            body.append('<tr><td colspan="7">No breakdowns in this year.</td></tr>')
        body.append('</tbody></table><div class="ask"><p>Does this look like a real machine? &#9744; Yes &nbsp; &#9744; No</p>'
                    '<p>What looks wrong?</p><div class="line"></div></div>')
    return _page("Three example machines", "\n".join(body)), notes


# --------------------------------------------------------------------------- notes and writing


def interviewer_notes(cfg: SimConfig, seed: int, questions: list[Question], picks: list[str]) -> str:
    n_main = sum(q.section == "main" for q in questions)
    lines = [
        "# Interviewer notes (do not show the expert)", "", f"> {LABEL}", "",
        f"Config `{cfg.name}`, seed {seed}.", "",
        "## Running the interview (30-45 minutes)", "",
        f"- Part 1: {n_main} questions, about 2 minutes each. They are in order of importance, so stop anywhere.",
        "- Part 2: 3 questions about records, about 5 minutes. Part 3: 3 machine histories, about 3 minutes each.",
        "- Use the appendix only if time is left, or in a second meeting.",
        "- **Ask for the expert's own estimate before showing our value.** A number seen first pulls the answer "
        "towards it.",
        "- Give each interview an ID and write that on the sheet, not the person's name.",
        "- Type the answers into `SIMULATED_answers.csv`. Its `config_paths` column says which parameters each row "
        "informs. An accepted value goes into `v1.yaml` with `source: expert:<interview-id>`; then re-run calibration.",
        "- Questions 1-3 ask about real events. If the expert answers from a book, they describe recorded events "
        "(SIMULATOR_SPEC §12, target basis).",
        "", "## The three histories", "",
        "Picked by a fixed rule: machines ranked by breakdowns in the year, taken at the 10th, 50th and 90th "
        "percentile. They show true simulated breakdowns with faults filled in, not a recording preset.", "",
        *(f"- {p}" for p in picks),
        "", "## Assumptions not asked", "",
        "Modelling choices that an expert cannot judge directly:", "", "| Parameter | Why it is not asked |", "|---|---|",
    ]
    asked = {p for q in questions for p in q.paths}
    lines += [f"| `{p}` | {modelling_reason(p)} |" for p in assumptions(cfg) if p not in asked]
    return "\n".join(lines) + "\n"


def write_pack(cfg: SimConfig, seed: int, out: Path, *, overwrite: bool = False) -> Path:
    if not cfg.is_calibrated:
        raise ValueError(f"config {cfg.name!r} is not calibrated; the histories would not match our stated rates")
    refuse_reserved_seed(seed)
    if seed == cfg.calibration_seed:
        raise ValueError(f"seed {seed} is this config's calibration seed; use another")
    folder = Path(out) / f"simulated_review_pack_{cfg.name}_s{seed}"
    if folder.exists() and not overwrite:
        raise FileExistsError(f"{folder} exists; pass --overwrite to replace it")
    history = simulate_truth(cfg, seed)
    questions = build_questions(cfg, type_rates(history))
    missing = unassigned(cfg, questions)
    if missing:
        raise CoverageError("assumption parameters with no question and no modelling reason: " + ", ".join(missing))
    questions = open_questions(cfg, questions)
    histories, picks = histories_html(history)
    files = {
        "SIMULATED_questionnaire.html": questionnaire_html(questions),
        "SIMULATED_machine_histories.html": histories,
        "SIMULATED_answers.csv": answers_csv(questions),
        "SIMULATED_interviewer_notes.md": interviewer_notes(cfg, seed, questions, picks),
    }
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name, text in files.items():
        # BOM on the CSV so Excel reads it as UTF-8.
        (folder / name).write_text(text, encoding="utf-8-sig" if name.endswith(".csv") else "utf-8", newline="\n")
    return folder


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m simulator.review_pack",
                                 description="Expert review pack (SIMULATED DATA).")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing pack folder")
    args = ap.parse_args(argv)
    try:
        folder = write_pack(load_config(args.config), args.seed, args.out, overwrite=args.overwrite)
    except (ConfigError, CoverageError, FileExistsError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    print(f"Wrote review pack (SIMULATED) to {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
