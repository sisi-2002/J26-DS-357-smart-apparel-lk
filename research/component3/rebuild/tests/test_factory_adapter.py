"""Factory rent list + downtime book adapter, on made-up TEST data (tests/data/README.md)."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from adapters.factory import (
    BOOK_COLUMNS,
    RENT_COLUMNS,
    InputError,
    Options,
    clean_table,
    convert,
    convert_files,
    main,
    render_report,
    write_import,
)
from canonical import validate_tables

DATA = Path(__file__).parent / "data"
RENT, BOOK = DATA / "TEST_ONLY_rent_list.csv", DATA / "TEST_ONLY_downtime_book.csv"
START, END = date(2024, 1, 1), date(2024, 2, 29)


def options(**kw) -> Options:
    return Options(**{"book_start": START, "book_end": END, "downtime_includes_wait": True, **kw})


@pytest.fixture(scope="module")
def imp():
    return convert_files(RENT, BOOK, options())


def reasons(imp, file="downtime_book") -> dict[int, str]:
    rows = imp.held[imp.held.file == file]
    return dict(zip(rows.row, rows.reasons))


def small(rent_rows, book_rows, **kw):
    """Convert in-memory rows given as dicts; unnamed columns are blank."""
    rent, _ = clean_table(pd.DataFrame(rent_rows, columns=list(RENT_COLUMNS)), RENT_COLUMNS, "rent")
    book, _ = clean_table(pd.DataFrame(book_rows, columns=list(BOOK_COLUMNS)), BOOK_COLUMNS, "book")
    return convert(rent, book, options(**kw))


def machine(no="TEST-1", **kw):
    return {"machine_no": no, "machine_type": "overlock", "date_brought_in": "2024-01-01", **kw}


def stop(no="TEST-1", **kw):
    return {"machine_no": no, "date": "2024-01-10", "time_stopped": "09:00", **kw}


# ----------------------------------------------------------------- test data and templates


def test_example_files_are_marked_as_test_data():
    for path in (RENT, BOOK):
        assert path.name.startswith("TEST_ONLY_")
        rows = pd.read_csv(path, dtype=str)
        assert rows.machine_no.dropna().str.upper().str.startswith("TEST").all()


@pytest.mark.parametrize("name, columns", [("rent_list", RENT_COLUMNS), ("downtime_book", BOOK_COLUMNS)])
def test_templates_are_blank_and_match_the_adapter(name, columns):
    text = (Path(__file__).parents[1] / "adapters" / "templates" / f"{name}_template.csv").read_text(encoding="utf-8")
    assert text.splitlines() == [",".join(columns)]


# ----------------------------------------------------------------- canonical output


def test_output_is_valid_and_labelled_factory(imp):
    assert validate_tables(imp.machines, imp.events).errors == ()
    assert set(imp.machines.data_source) == set(imp.events.data_source) == {"factory"}
    assert set(imp.events.event_type) == {"breakdown"}
    assert list(imp.machines.machine_id) == ["TEST-001", "TEST-002", "TEST-003"]
    assert list(imp.events.event_id) == ["FAC-R000002", "FAC-R000003", "FAC-R000004", "FAC-R000010"]


def test_window_is_the_overlap_of_rent_and_book(imp):
    m = imp.machines.set_index("machine_id")
    window = lambda no: (m.records_start[no].date(), m.records_end[no].date())  # noqa: E731
    assert window("TEST-001") == (START, END)  # arrived before the book started, no rent end
    assert window("TEST-002") == (date(2024, 1, 10), date(2024, 2, 15))
    assert window("TEST-003") == (START, END)  # rent end is in the future
    assert m.install_date.isna().all()


def test_unknown_values_stay_blank(imp):
    assert imp.events[["end_time", "repair_min", "component"]].isna().all(axis=None)
    assert imp.machines[["install_date", "criticality", "hours_per_day"]].isna().all(axis=None)
    e = imp.events.set_index("event_id")
    assert pd.isna(e.wait_min["FAC-R000003"]) and pd.isna(e.fault_code["FAC-R000003"])
    assert pd.isna(e.downtime_min["FAC-R000004"]) and e.wait_min["FAC-R000004"] == 5
    assert e.fault_code["FAC-R000002"] == "TEST thread breaking"


def test_missing_time_is_placed_at_eight_and_counted(imp):
    assert imp.events.set_index("event_id").timestamp["FAC-R000003"] == pd.Timestamp("2024-01-09 08:00")
    assert imp.missing_time == 1
    assert "no time, placed at 08:00: 1" in render_report(imp)


def test_blank_type_is_imported_as_unknown_with_its_breakdowns(imp):
    assert imp.machines.set_index("machine_id").machine_type["TEST-002"] == "unknown"
    assert "TEST-002" in set(imp.events.machine_id)
    assert imp.unknown_type == ["TEST-002"]
    assert "imported as `unknown`: 1 (TEST-002)" in render_report(imp)


# ----------------------------------------------------------------- held rows


def test_held_rows_and_reasons(imp):
    assert reasons(imp, "rent_list") == {
        5: "no_machine_number",
        6: "machine_listed_twice", 7: "machine_listed_twice",
        8: "unreadable_date",
        9: "not_here_during_book",
    }
    assert reasons(imp) == {
        5: "no_machine_number", 6: "no_machine_number", 7: "no_machine_number",
        8: "machine_not_in_rent_list", 9: "machine_not_in_rent_list",
        12: "machine_row_held",
        13: "outside_rent_period",
        14: "wait_exceeds_downtime",
        15: "unreadable_date",
        16: "unreadable_time;unreadable_number",
        17: "outside_book_dates",
    }


def test_every_row_is_imported_or_held(imp):
    book_held = (imp.held.file == "downtime_book").sum()
    assert imp.n_book_rows == 15 == len(imp.events) + book_held  # the empty line is not a row
    assert imp.n_rent_rows == 8 == len(imp.machines) + (imp.held.file == "rent_list").sum()


def test_missing_machine_numbers_are_counted_and_never_assigned(imp):
    report = render_report(imp)
    assert "**3 of 15 book rows (20.0%)** have no machine number" in report
    assert not {"FAC-R000005", "FAC-R000006", "FAC-R000007"} & set(imp.events.event_id)
    assert (imp.events.machine_id != "").all()
    jan = imp.by_month.set_index("month").loc["2024-01"]
    assert (jan.book_rows, jan.no_machine_number) == (9, 3)


def test_held_rows_keep_their_line_and_are_counted_per_line(imp):
    held = imp.held[imp.held.file == "downtime_book"].set_index("row")
    assert held.line[5] == "LINE A" and held.line[6] == "LINE B" and held.line[7] == ""
    counts = {r.line: (r.held_rows, r.no_machine_number) for r in imp.held_by_line.itertuples()}
    assert counts == {"LINE A": (8, 1), "LINE B": (2, 1), "(no line written)": (1, 1)}
    assert "| LINE B | 2 | 1 |" in render_report(imp)


def test_missing_arrival_and_reversed_rent_dates():
    imp = small([machine("TEST-1", date_brought_in=""), machine("TEST-2", rent_end_date="2023-12-01")], [])
    assert reasons(imp, "rent_list") == {2: "missing_arrival_date", 3: "rent_end_before_arrival"}
    assert not imp.usable


# ----------------------------------------------------------------- machine numbers


def test_likely_matches_are_listed_and_not_merged(imp):
    [row] = imp.likely_matches.itertuples()
    assert (row.written_as, row.book_rows, row.rows, row.rent_list_numbers) == ("test 001", 1, "8", "TEST-001")
    assert "FAC-R000008" not in set(imp.events.event_id)
    assert "| test 001 | 1 | 8 | TEST-001 |" in render_report(imp)


@pytest.mark.parametrize("written, listed, similar", [
    ("sm 12", "SM-12", True), ("SM_12", "SM-12", True), ("S.M/12", "SM-12", True),
    ("SM-13", "SM-12", False), ("SM-012", "SM-12", False), ("SMI2", "SM-12", False), ("?", "-", False),
])
def test_likely_match_rule(written, listed, similar):
    imp = small([machine(listed)], [stop(written)])
    assert reasons(imp) == {2: "machine_not_in_rent_list"}
    assert (len(imp.likely_matches) == 1) is similar


def test_surrounding_spaces_are_trimmed_and_similar_rent_numbers_listed():
    imp = small([machine("SM-12"), machine("sm12")], [stop("  SM-12 ")])
    assert list(imp.events.machine_id) == ["SM-12"]
    assert imp.similar_in_rent_list == [["SM-12", "sm12"]]
    assert len(imp.machines) == 2


# ----------------------------------------------------------------- lines


def test_line_is_copied_and_filled_from_the_book_only_when_single():
    imp = small(
        [machine("T1", line="A"), machine("T2"), machine("T3"), machine("T4", line="A"), machine("T5")],
        [stop("T2", line="B"), stop("T2", line="B"), stop("T3", line="B"), stop("T3", line="C"), stop("T4", line="C")])
    m = imp.machines.set_index("machine_id").line_id
    assert (m["T1"], m["T2"], m["T4"]) == ("A", "B", "A")
    assert m[["T3", "T5"]].isna().all()
    assert imp.line_from_book == ["T2"]
    assert imp.line_conflicts == [("T3", "", "B, C"), ("T4", "A", "C")]


def test_line_column_may_be_absent(tmp_path):
    for src, name in ((RENT, "r.csv"), (BOOK, "b.csv")):
        pd.read_csv(src, dtype=str, skip_blank_lines=False).drop(columns="line").to_csv(tmp_path / name, index=False)
    imp = convert_files(tmp_path / "r.csv", tmp_path / "b.csv", options())
    assert imp.usable and imp.machines.line_id.isna().all()
    assert len(imp.events) == 4


# ----------------------------------------------------------------- gaps in the book


def test_weeks_with_no_entries(imp):
    # Held rows still show that a page exists, so 14 and 20-22 February count as entries.
    assert imp.empty_weeks == [(date(2024, 1, 29), date(2024, 2, 4)), (date(2024, 2, 5), date(2024, 2, 11)),
                               (date(2024, 2, 26), date(2024, 2, 29))]
    report = render_report(imp)
    assert "Warning: 3 calendar week(s)" in report and "| 2024-01-29 | 2024-02-04 |" in report
    assert "1 book row(s) have no readable date" in report


def test_partial_first_week_and_full_book():
    days = [START + timedelta(days=7 * k) for k in range(3)]
    imp = small([machine()], [stop(date=str(d)) for d in days], book_end=date(2024, 1, 21))
    assert imp.empty_weeks == []
    assert "Every calendar week" in render_report(imp)
    imp = small([machine()], [stop(date="2024-01-10")], book_start=date(2024, 1, 5), book_end=date(2024, 1, 14))
    assert imp.empty_weeks == [(date(2024, 1, 5), date(2024, 1, 7))]


# ----------------------------------------------------------------- waiting time


def test_downtime_that_excludes_waiting():
    rows = [stop(downtime_min="20", mechanic_late_min="30"), stop(downtime_min="20"), stop(mechanic_late_min="5")]
    imp = small([machine()], rows, downtime_includes_wait=False)
    assert imp.held.empty
    assert imp.events.downtime_min[0] == 50 and imp.events.downtime_min[1:].isna().all()
    assert imp.downtime_dropped_no_wait == 1 and imp.validation.ok


@pytest.mark.parametrize("value", ["-5", "1h", "nan", "inf", "1,200"])
def test_bad_minutes_are_held(value):
    assert reasons(small([machine()], [stop(downtime_min=value)])) == {2: "unreadable_number"}


# ----------------------------------------------------------------- options, files and command line


def test_dates_are_never_guessed():
    row = [stop(date="03/04/2024")]
    assert reasons(small([machine()], row)) == {2: "unreadable_date"}
    imp = small([machine(date_brought_in="01/01/2024")], row, date_format="%d/%m/%Y", book_end=date(2024, 6, 30))
    assert imp.events.timestamp[0].date() == date(2024, 4, 3)


def test_bad_options_and_headers():
    with pytest.raises(InputError, match="before book-start"):
        options(book_end=date(2023, 1, 1))
    with pytest.raises(InputError, match="future"):
        options(book_end=date.today() + timedelta(days=1))
    with pytest.raises(InputError, match="missing column.*machine_no"):
        clean_table(pd.DataFrame({"date": []}), BOOK_COLUMNS, "book.csv")


def run(out, *extra):
    return main(["--rent-list", str(RENT), "--downtime-book", str(BOOK), "--book-start", str(START),
                 "--book-end", str(END), "--downtime-includes-wait", "yes", "--out", str(out), *extra])


def test_command_writes_everything(tmp_path, capsys):
    assert run(tmp_path) == 0
    assert "3 of 15 book rows have no machine number" in capsys.readouterr().out
    machines = pd.read_csv(tmp_path / "machines.csv", parse_dates=["install_date", "records_start", "records_end"])
    events = pd.read_csv(tmp_path / "events.csv", parse_dates=["timestamp", "end_time"])
    assert validate_tables(machines, events).errors == ()
    meta = json.loads((tmp_path / "import_meta.json").read_text(encoding="utf-8"))
    assert meta["data_source"] == "factory" and meta["recording"]["event_types_recorded"] == ["breakdown"]
    assert len(meta["weeks_without_entries"]) == 3
    held = pd.read_csv(tmp_path / "held_rows.csv", dtype=str, keep_default_na=False)
    assert len(held) == 16
    assert run(tmp_path) == 2 and run(tmp_path, "--overwrite") == 0


def test_mechanic_names_are_never_copied(tmp_path):
    run(tmp_path)
    for f in tmp_path.iterdir():
        assert "TEST NAME" not in f.read_text(encoding="utf-8")
    assert "not copied: mechanic_name" in (tmp_path / "import_report.md").read_text(encoding="utf-8")


def test_no_tables_when_nothing_is_usable(tmp_path):
    imp = small([machine("")], [stop("")])
    write_import(imp, tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == {"held_rows.csv", "import_report.md", "import_meta.json"}
    assert "No tables were written" in (tmp_path / "import_report.md").read_text(encoding="utf-8")


def test_wait_option_is_required(tmp_path):
    with pytest.raises(SystemExit):
        main(["--rent-list", str(RENT), "--downtime-book", str(BOOK), "--book-start", str(START),
              "--book-end", str(END), "--out", str(tmp_path)])
