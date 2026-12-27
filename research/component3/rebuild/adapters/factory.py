"""Factory rent list + production downtime book -> canonical tables.

    python -m adapters.factory --rent-list RENT.csv --downtime-book BOOK.csv
        --book-start 2024-01-01 --book-end 2024-12-31 --downtime-includes-wait yes --out factory_data/import_1

Nothing is guessed. A row that cannot be placed is held out, listed in held_rows.csv with
its row number and reasons, and counted in import_report.md. See adapters/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from canonical import EVENT_COLUMNS, MACHINE_COLUMNS, ValidationReport, validate_tables

RENT_COLUMNS = ("machine_no", "machine_type", "line", "date_brought_in", "rent_end_date")
BOOK_COLUMNS = ("date", "time_stopped", "line", "machine_no", "problem", "downtime_min", "mechanic_late_min")
OPTIONAL_COLUMNS = frozenset({"line"})
HELD_COLUMNS = ("file", "row", "reasons", "line", "machine_no", "machine_type", "date_brought_in", "rent_end_date",
                "date", "time_stopped", "problem", "downtime_min", "mechanic_late_min")
OUTPUT_FILES = ("machines.csv", "events.csv", "held_rows.csv", "import_report.md", "import_meta.json")
UNKNOWN_TYPE = "unknown"
MISSING_TIME = time(8, 0)  # same placeholder as the simulator's day rounding; never midnight (README)
NO_LINE = "(no line written)"

REASONS = {
    "no_machine_number": "the machine number is blank",
    "machine_not_in_rent_list": "the machine number is not in the rent list exactly as written",
    "machine_row_held": "the machine's own rent-list row is held, so it has no usable dates",
    "machine_listed_twice": "the machine number appears more than once in the rent list",
    "missing_arrival_date": "date_brought_in is blank, so the start of its records is unknown",
    "rent_end_before_arrival": "rent_end_date is before date_brought_in",
    "not_here_during_book": "the rent period does not overlap the book's dates",
    "missing_date": "the date is blank",
    "unreadable_date": "a date does not match the expected format",
    "unreadable_time": "time_stopped is not HH:MM",
    "unreadable_number": "a minutes value is not a number of 0 or more",
    "outside_book_dates": "the date is outside book-start to book-end",
    "outside_rent_period": "the machine was not in the factory on that date, according to the rent list",
    "wait_exceeds_downtime": "the mechanic's delay is longer than the down time",
}


class InputError(ValueError):
    """The input files or options cannot be used at all."""


@dataclass(frozen=True)
class Options:
    book_start: date
    book_end: date
    downtime_includes_wait: bool
    date_format: str = "%Y-%m-%d"

    def __post_init__(self) -> None:
        if self.book_end < self.book_start:
            raise InputError(f"book-end {self.book_end} is before book-start {self.book_start}")
        if self.book_end > date.today():
            raise InputError(f"book-end {self.book_end} is in the future; use the date of the last page")


@dataclass
class FactoryImport:
    options: Options
    machines: pd.DataFrame
    events: pd.DataFrame
    held: pd.DataFrame
    validation: ValidationReport
    n_rent_rows: int
    n_book_rows: int
    ignored_columns: dict[str, list[str]]
    unknown_type: list[str]
    open_rent_end: list[str]
    missing_time: int
    blank_downtime: int
    blank_wait: int
    downtime_dropped_no_wait: int  # book value unusable because it excludes an unwritten wait
    empty_weeks: list[tuple[date, date]]
    undated_book_rows: int
    by_month: pd.DataFrame  # month, book_rows, no_machine_number
    held_by_line: pd.DataFrame  # line, held_rows, no_machine_number
    likely_matches: pd.DataFrame  # written_as, book_rows, rows, rent_list_numbers
    similar_in_rent_list: list[list[str]]
    line_from_book: list[str]
    line_conflicts: list[tuple[str, str, str]]  # machine, rent-list line, book lines
    machines_without_events: int
    sources: dict[str, dict] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.validation.ok and not self.machines.empty

    def reason_counts(self, file: str) -> Counter:
        rows = self.held.loc[self.held["file"] == file, "reasons"]
        return Counter(r for reasons in rows for r in reasons.split(";"))


# --------------------------------------------------------------------------- reading


def read_table(path: Path, columns: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    """Read a CSV as text only. Returns the template columns (indexed by sheet row) and ignored ones."""
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", skip_blank_lines=False,
                         index_col=False)
    except UnicodeDecodeError as exc:
        raise InputError(f"{path.name}: not UTF-8. In Excel, save as 'CSV UTF-8 (Comma delimited)'.") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise InputError(f"{path.name}: cannot be read as CSV ({exc})") from exc
    return clean_table(df, columns, path.name)


def clean_table(df: pd.DataFrame, columns: tuple[str, ...], name: str) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise InputError(f"{name}: a column appears twice: {sorted(set(df.columns[df.columns.duplicated()]))}")
    missing = [c for c in columns if c not in df.columns and c not in OPTIONAL_COLUMNS]
    if missing:
        raise InputError(f"{name}: missing column(s) {missing}; found {list(df.columns)}. Use the template's header.")
    ignored = [c for c in df.columns if c not in columns]
    df = df.reindex(columns=list(columns)).fillna("").astype(str).apply(lambda s: s.str.strip())
    df.index = range(2, len(df) + 2)  # row number as shown in a spreadsheet
    return df[(df != "").any(axis=1)], ignored


def _parse_date(text: str, fmt: str) -> Optional[date]:
    try:
        return datetime.strptime(text, fmt).date()
    except ValueError:
        return None


def _parse_time(text: str) -> Optional[time]:
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).time()
        except ValueError:
            pass
    return None


def _parse_minutes(text: str) -> Optional[float]:
    if not re.fullmatch(r"\d+(\.\d+)?", text):
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def _loose(number: str) -> str:
    """Spelling without case, spaces and punctuation. For the report only, never for matching."""
    return re.sub(r"[\W_]+", "", number.casefold())


# --------------------------------------------------------------------------- conversion


def _read_rent_list(rent: pd.DataFrame, opt: Options):
    counts = Counter(n for n in rent["machine_no"] if n)
    good: dict[str, dict] = {}
    held: dict[int, list[str]] = {}
    for row, r in rent.iterrows():
        reasons = []
        no = r["machine_no"]
        if not no:
            reasons.append("no_machine_number")
        elif counts[no] > 1:
            reasons.append("machine_listed_twice")
        arrival = _parse_date(r["date_brought_in"], opt.date_format)
        rent_end = _parse_date(r["rent_end_date"], opt.date_format)
        if not r["date_brought_in"]:
            reasons.append("missing_arrival_date")
        if (r["date_brought_in"] and arrival is None) or (r["rent_end_date"] and rent_end is None):
            reasons.append("unreadable_date")
        elif arrival is not None:
            start, end = max(arrival, opt.book_start), min(rent_end or opt.book_end, opt.book_end)
            if rent_end is not None and rent_end < arrival:
                reasons.append("rent_end_before_arrival")
            elif end < start:
                reasons.append("not_here_during_book")
        if reasons:
            held[row] = reasons
        else:
            good[no] = {"type": r["machine_type"], "line": r["line"], "start": start, "end": end,
                        "open": not r["rent_end_date"]}
    return good, held


def _check_book_row(r: pd.Series, good: dict, listed: set[str], opt: Options):
    """Return (reasons, parsed values) for one book row, collecting every problem."""
    reasons = []
    no = r["machine_no"]
    if not no:
        reasons.append("no_machine_number")
    elif no not in listed:
        reasons.append("machine_not_in_rent_list")
    elif no not in good:
        reasons.append("machine_row_held")

    day = _parse_date(r["date"], opt.date_format)
    if not r["date"]:
        reasons.append("missing_date")
    elif day is None:
        reasons.append("unreadable_date")
    elif not opt.book_start <= day <= opt.book_end:
        reasons.append("outside_book_dates")
    elif no in good and not good[no]["start"] <= day <= good[no]["end"]:
        reasons.append("outside_rent_period")

    clock = _parse_time(r["time_stopped"]) if r["time_stopped"] else MISSING_TIME
    if clock is None:
        reasons.append("unreadable_time")

    down, wait = (_parse_minutes(r[c]) for c in ("downtime_min", "mechanic_late_min"))
    if (r["downtime_min"] and down is None) or (r["mechanic_late_min"] and wait is None):
        reasons.append("unreadable_number")
    elif down is not None and not opt.downtime_includes_wait:
        down = None if wait is None else round(down + wait, 6)
    elif down is not None and wait is not None and wait > down:
        reasons.append("wait_exceeds_downtime")
    return reasons, day, clock, down, wait


def _empty_weeks(days: set[date], start: date, end: date) -> list[tuple[date, date]]:
    """Calendar weeks (Monday to Sunday, cut at the book's dates) without any dated entry."""
    seen = {d - timedelta(days=d.weekday()) for d in days if start <= d <= end}
    weeks = []
    monday = start - timedelta(days=start.weekday())
    while monday <= end:
        if monday not in seen:
            weeks.append((max(monday, start), min(monday + timedelta(days=6), end)))
        monday += timedelta(days=7)
    return weeks


def convert(rent: pd.DataFrame, book: pd.DataFrame, opt: Options,
            ignored: Optional[dict[str, list[str]]] = None) -> FactoryImport:
    """Convert two cleaned text tables (see ``clean_table``)."""
    good, rent_held = _read_rent_list(rent, opt)
    listed = {n for n in rent["machine_no"] if n}

    rows, book_held, days = [], {}, {}
    missing_time = dropped = 0
    book_lines: dict[str, Counter] = defaultdict(Counter)
    for row, r in book.iterrows():
        reasons, day, clock, down, wait = _check_book_row(r, good, listed, opt)
        if day is not None:
            days[row] = day
        if reasons:
            book_held[row] = reasons
            continue
        missing_time += not r["time_stopped"]
        dropped += bool(r["downtime_min"]) and down is None
        if r["line"]:
            book_lines[r["machine_no"]][r["line"]] += 1
        rows.append({
            "event_id": f"FAC-R{row:06d}", "machine_id": r["machine_no"], "timestamp": datetime.combine(day, clock),
            "end_time": pd.NaT, "event_type": "breakdown", "fault_code": r["problem"] or None, "component": None,
            "downtime_min": down, "wait_min": wait, "repair_min": None, "data_source": "factory",
        })
    events = pd.DataFrame(rows, columns=list(EVENT_COLUMNS))
    events["timestamp"] = pd.to_datetime(events["timestamp"])
    events["end_time"] = pd.to_datetime(events["end_time"])
    for col in ("downtime_min", "wait_min", "repair_min"):
        events[col] = pd.to_numeric(events[col]).astype(float)

    # Lines: the rent list wins; the book fills a blank only when it names one single line.
    line_from_book, conflicts = [], []
    for no, m in good.items():
        seen = sorted(book_lines.get(no, ()))
        if not m["line"] and len(seen) == 1:
            m["line"] = seen[0]
            line_from_book.append(no)
        elif seen and seen != [m["line"]]:
            conflicts.append((no, m["line"], ", ".join(seen)))

    machines = pd.DataFrame([{
        "machine_id": no, "machine_type": m["type"] or UNKNOWN_TYPE, "line_id": m["line"] or None,
        "criticality": None, "install_date": pd.NaT, "records_start": m["start"], "records_end": m["end"],
        "hours_per_day": None, "data_source": "factory",
    } for no, m in good.items()], columns=list(MACHINE_COLUMNS))
    for col in ("install_date", "records_start", "records_end"):
        machines[col] = pd.to_datetime(machines[col])
    machines["hours_per_day"] = pd.to_numeric(machines["hours_per_day"]).astype(float)

    held = pd.DataFrame(
        [{"file": name, "row": row, "reasons": ";".join(reasons), **table.loc[row].to_dict()}
         for name, table, bad in (("rent_list", rent, rent_held), ("downtime_book", book, book_held))
         for row, reasons in bad.items()], columns=list(HELD_COLUMNS)).fillna("")

    no_number = book["machine_no"] == ""
    month = pd.Series({row: f"{d:%Y-%m}" for row, d in days.items()}, dtype=object).reindex(book.index)
    month = month.fillna("(no readable date)")
    by_month = pd.DataFrame({"month": month, "n": no_number}).groupby("month")["n"].agg(["size", "sum"]).reset_index()
    by_month.columns = ["month", "book_rows", "no_machine_number"]
    held_book = book.loc[list(book_held)]
    by_line = pd.DataFrame({"line": held_book["line"].replace("", NO_LINE), "n": held_book["machine_no"] == ""})
    by_line = by_line.groupby("line")["n"].agg(["size", "sum"]).reset_index()
    by_line.columns = ["line", "held_rows", "no_machine_number"]

    spellings: dict[str, list[str]] = defaultdict(list)
    for no in sorted(listed):
        if _loose(no):
            spellings[_loose(no)].append(no)
    likely = []
    for no in sorted({n for n in book["machine_no"] if n and n not in listed}):
        if spellings.get(_loose(no)):
            at = book.index[book["machine_no"] == no]
            likely.append({"written_as": no, "book_rows": len(at), "rows": ", ".join(map(str, at)),
                           "rent_list_numbers": ", ".join(spellings[_loose(no)])})

    return FactoryImport(
        options=opt, machines=machines, events=events, held=held, validation=validate_tables(machines, events),
        n_rent_rows=len(rent), n_book_rows=len(book), ignored_columns=ignored or {},
        unknown_type=[no for no, m in good.items() if not m["type"]],
        open_rent_end=[no for no, m in good.items() if m["open"]],
        missing_time=missing_time, blank_downtime=int(events["downtime_min"].isna().sum()),
        blank_wait=int(events["wait_min"].isna().sum()), downtime_dropped_no_wait=dropped,
        empty_weeks=_empty_weeks(set(days.values()), opt.book_start, opt.book_end),
        undated_book_rows=len(book) - len(days), by_month=by_month, held_by_line=by_line,
        likely_matches=pd.DataFrame(likely, columns=["written_as", "book_rows", "rows", "rent_list_numbers"]),
        similar_in_rent_list=[s for s in spellings.values() if len(s) > 1],
        line_from_book=line_from_book, line_conflicts=conflicts,
        machines_without_events=len(set(machines["machine_id"]) - set(events["machine_id"])),
    )


def convert_files(rent_path: Path, book_path: Path, opt: Options) -> FactoryImport:
    rent, rent_ignored = read_table(Path(rent_path), RENT_COLUMNS)
    book, book_ignored = read_table(Path(book_path), BOOK_COLUMNS)
    result = convert(rent, book, opt, {"rent_list": rent_ignored, "downtime_book": book_ignored})
    result.sources = {name: {"file": Path(p).name, "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
                      for name, p in (("rent_list", rent_path), ("downtime_book", book_path))}
    return result


# --------------------------------------------------------------------------- report


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: tuple[str, ...], rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(_cell(v) for v in row) + " |" for row in rows)]


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def render_report(imp: FactoryImport) -> str:
    opt = imp.options
    n_none = int((imp.by_month["no_machine_number"]).sum())
    n_book_held = int((imp.held["file"] == "downtime_book").sum())
    n_rent_held = len(imp.held) - n_book_held
    out = ["# Factory import report", ""]
    if not imp.usable:
        out += ["> **No tables were written.** " + ("No machine could be imported." if imp.machines.empty else
                                                     "The result fails the canonical validator (see the end)."), ""]
    out += [f"Book dates given: {opt.book_start} to {opt.book_end}. Down time includes waiting for the mechanic: "
            f"{'yes' if opt.downtime_includes_wait else 'no'}. Date format: `{opt.date_format}`.", "",
            *_table(("", "Rows read", "Imported", "Held out"),
                    [("Rent list (machines)", imp.n_rent_rows, len(imp.machines), n_rent_held),
                     ("Downtime book (breakdowns)", imp.n_book_rows, len(imp.events), n_book_held)]), "",
            "Held rows are in `held_rows.csv` with their row number. Correct the input file by hand and import again.",
            "", "## Rows with no machine number", "",
            f"**{n_none} of {imp.n_book_rows} book rows ({_pct(n_none, imp.n_book_rows)})** have no machine number. "
            "They are never assigned to a machine, so some machines will look healthier than they were.", "",
            *_table(("Month", "Book rows", "No machine number", "Share"),
                    [(r.month, r.book_rows, r.no_machine_number, _pct(r.no_machine_number, r.book_rows))
                     for r in imp.by_month.itertuples()]), "",
            "### Held book rows per line", ""]
    out += (_table(("Line", "Held rows", "Of these, no machine number"), imp.held_by_line.itertuples(index=False))
            if len(imp.held_by_line) else ["No book rows were held."])

    out += ["", "## Weeks with no entries", ""]
    if imp.empty_weeks:
        out += [f"**Warning: {len(imp.empty_weeks)} calendar week(s) have no entry for any machine.** Check for missing "
                "pages. If a week is missing, its breakdowns are unknown, but the tables will read as \"none\". "
                "Factory holidays also show up here.", "",
                *_table(("From", "To"), imp.empty_weeks)]
    else:
        out += ["Every calendar week between book-start and book-end has at least one entry."]
    if imp.undated_book_rows:
        out += ["", f"{imp.undated_book_rows} book row(s) have no readable date and are not counted in any week."]

    out += ["", "## Machine numbers that may be the same", "",
            "These differ only by case, spaces or punctuation. **Nothing was merged.** If they are the same machine, "
            "correct the input file.", ""]
    if len(imp.likely_matches):
        out += _table(("Written in the book", "Book rows", "Row numbers", "In the rent list"),
                      imp.likely_matches.itertuples(index=False))
    else:
        out += ["No likely matches for unlisted book numbers."]
    if imp.similar_in_rent_list:
        out += ["", "Similar numbers inside the rent list:", "",
                *(f"- {', '.join(_cell(n) for n in group)}" for group in imp.similar_in_rent_list)]

    out += ["", "## Why rows were held", ""]
    counts = [(name, reason, n) for name in ("rent_list", "downtime_book")
              for reason, n in sorted(imp.reason_counts(name).items())]
    out += (_table(("File", "Reason", "Rows", "Meaning"), [(f, r, n, REASONS[r]) for f, r, n in counts])
            + ["", "A row can have more than one reason."] if counts else ["No rows were held."])
    if imp.reason_counts("downtime_book")["wait_exceeds_downtime"]:
        out += ["", "A delay longer than the down time can mean that the book's down time does *not* include waiting. "
                "Check `--downtime-includes-wait` with the factory."]

    out += ["", "## Missing values and choices made", "",
            f"- Machines with no type, imported as `{UNKNOWN_TYPE}`: {len(imp.unknown_type)}"
            + (f" ({', '.join(_cell(n) for n in imp.unknown_type)})" if imp.unknown_type else ""),
            f"- Machines with no rent end date, treated as still in the factory at book-end: {len(imp.open_rent_end)}",
            f"- Machines with no breakdown in the book: {imp.machines_without_events} of {len(imp.machines)}",
            f"- Breakdowns with no time, placed at {MISSING_TIME:%H:%M}: {imp.missing_time}",
            f"- Breakdowns with no down time: {imp.blank_downtime}; with no waiting time: {imp.blank_wait}"]
    if imp.downtime_dropped_no_wait:
        out += [f"- Down time left blank because the book excludes waiting and the wait is not written: "
                f"{imp.downtime_dropped_no_wait}"]
    out += [f"- Lines taken from the book because the rent list has none: {len(imp.line_from_book)}"]
    if imp.line_conflicts:
        out += ["", "Machines whose lines disagree (the rent-list line is kept; blank stays blank):", "",
                *_table(("Machine", "Rent list", "Book"), imp.line_conflicts)]
    extra = {k: v for k, v in imp.ignored_columns.items() if v}
    for name, cols in extra.items():
        out += ["", f"Columns in `{name}` that are not in the template and were not copied: "
                + ", ".join(_cell(c) for c in cols)]
    out += ["", "## What these records do not contain", "",
            "Every book row was imported as a **breakdown**. Maintenance (PM) and minor stops are not recorded, so they "
            "are unknown, not zero. True machine age, repair time and end time are blank.", "",
            "## Canonical validator", "", "```", imp.validation.summary(), "```"]
    return "\n".join(out) + "\n"


def _meta(imp: FactoryImport) -> dict:
    opt = imp.options
    return {
        "data_source": "factory",
        "inputs": imp.sources,
        "options": {"book_start": str(opt.book_start), "book_end": str(opt.book_end),
                    "downtime_includes_wait": opt.downtime_includes_wait, "date_format": opt.date_format},
        "recording": {
            "event_types_recorded": ["breakdown"],
            "pm_logged": False,
            "minor_stops_logged": False,
            "fields_not_kept": ["install_date", "criticality", "hours_per_day", "end_time", "repair_min", "component"],
            "note": "Event types not in event_types_recorded are unknown, not zero (SCHEMA.md).",
        },
        "tables_written": imp.usable,
        "counts": {"rent_rows": imp.n_rent_rows, "machines": len(imp.machines), "book_rows": imp.n_book_rows,
                   "breakdowns": len(imp.events), "held_rows": len(imp.held),
                   "book_rows_without_machine_number": int(imp.by_month["no_machine_number"].sum()),
                   "unknown_machine_type": len(imp.unknown_type), "missing_time": imp.missing_time},
        "weeks_without_entries": [[str(a), str(b)] for a, b in imp.empty_weeks],
    }


def write_import(imp: FactoryImport, out: Path, *, overwrite: bool = False) -> None:
    """Write the import. The canonical tables are written only when they are usable."""
    out = Path(out)
    existing = [n for n in OUTPUT_FILES if (out / n).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out} already holds an import ({', '.join(existing)}); pass --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    for name in existing:
        (out / name).unlink()

    def save(df: pd.DataFrame, name: str, encoding: str = "utf-8") -> None:
        df.to_csv(out / name, index=False, lineterminator="\n", encoding=encoding)

    if imp.usable:
        machines, events = imp.machines.copy(), imp.events.copy()
        for col in ("install_date", "records_start", "records_end"):
            machines[col] = machines[col].dt.strftime("%Y-%m-%d")
        for col in ("timestamp", "end_time"):
            events[col] = events[col].dt.strftime("%Y-%m-%d %H:%M:%S")
        save(machines, "machines.csv")
        save(events, "events.csv")
    save(imp.held, "held_rows.csv", "utf-8-sig")  # opened in Excel by hand
    (out / "import_report.md").write_text(render_report(imp), encoding="utf-8", newline="\n")
    (out / "import_meta.json").write_text(json.dumps(_meta(imp), indent=2) + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adapters.factory",
                                 description="Import a factory rent list and downtime book into canonical tables.")
    ap.add_argument("--rent-list", required=True, type=Path)
    ap.add_argument("--downtime-book", required=True, type=Path)
    ap.add_argument("--book-start", required=True, type=date.fromisoformat, metavar="YYYY-MM-DD",
                    help="first day the book covers, confirmed with the factory")
    ap.add_argument("--book-end", required=True, type=date.fromisoformat, metavar="YYYY-MM-DD",
                    help="last day the book covers, confirmed with the factory")
    ap.add_argument("--downtime-includes-wait", required=True, choices=("yes", "no"),
                    help="does the book's down time include waiting for the mechanic? Ask the factory")
    ap.add_argument("--date-format", default="%Y-%m-%d",
                    help="how dates are written in the files, e.g. %%d/%%m/%%Y (default %%Y-%%m-%%d)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true", help="replace an earlier import in the same folder")
    args = ap.parse_args(argv)
    try:
        opt = Options(args.book_start, args.book_end, args.downtime_includes_wait == "yes", args.date_format)
        imp = convert_files(args.rent_list, args.downtime_book, opt)
        write_import(imp, args.out, overwrite=args.overwrite)
    except (InputError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    no_number = int(imp.by_month["no_machine_number"].sum())
    print(f"{len(imp.machines)} machines and {len(imp.events)} breakdowns imported; {len(imp.held)} rows held out.")
    print(f"  {no_number} of {imp.n_book_rows} book rows have no machine number.")
    if imp.empty_weeks:
        print(f"  warning: {len(imp.empty_weeks)} week(s) have no entries; check for missing pages.")
    if len(imp.likely_matches):
        print(f"  {len(imp.likely_matches)} unlisted machine number(s) look like one in the rent list.")
    print(f"  report: {args.out / 'import_report.md'}")
    if not imp.usable:
        print("No tables written; see the report.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
