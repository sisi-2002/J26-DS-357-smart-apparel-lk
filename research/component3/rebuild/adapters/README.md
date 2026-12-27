# Factory import: rent list + downtime book

Converts two documents into the canonical tables (`../SCHEMA.md`) with
`data_source = "factory"`. Blank templates are in `templates/`.

Keep real factory files and imports in `research/component3/rebuild/factory_data/`,
which git ignores. Do not commit them.

## Filling in the templates

**`rent_list_template.csv`**: one row per machine.

| Column | Write | If blank |
|---|---|---|
| machine_no | the number exactly as on the machine | row held |
| machine_type | e.g. overlock | imported as `unknown` and counted |
| line | the machine's line (this column is optional) | taken from the book if the book gives one single line |
| date_brought_in | YYYY-MM-DD | row held |
| rent_end_date | YYYY-MM-DD | treated as still in the factory at book-end |

**`downtime_book_template.csv`**: one row per breakdown.

| Column | Write | If blank |
|---|---|---|
| date | YYYY-MM-DD | row held |
| time_stopped | HH:MM, 24-hour | placed at 08:00 and counted |
| line | the line in the book (this column is optional) | left blank |
| machine_no | exactly as in the rent list | row held, never guessed |
| problem | the words in the book | left blank |
| downtime_min | minutes the machine was down | left blank |
| mechanic_late_min | minutes until the mechanic came | left blank |

- Copy blanks as blanks. If a machine number is unreadable, leave it blank.
- Do not add mechanics' names or signatures. Extra columns are not copied.
- Excel often rewrites dates when saving. Format date columns as text, or pass
  `--date-format "%d/%m/%Y"`. The format is never guessed, because 03/04 can mean two dates.
- Excel removes leading zeros (`0012` becomes `12`). Format machine_no as text.

## Running it (from `research/component3/rebuild`)

```
python -m adapters.factory --rent-list factory_data/rent_list.csv --downtime-book factory_data/book.csv ^
  --book-start 2024-01-01 --book-end 2024-12-31 --downtime-includes-wait yes --out factory_data/import_1
```

Ask the factory for three things first. They have no defaults:
1. The first and last day the book covers (`--book-start`, `--book-end`).
2. Whether the down time includes waiting for the mechanic (`--downtime-includes-wait`).
   With `no`, `downtime_min` = book value + wait. If the wait is blank, `downtime_min` stays blank.
3. Whether the book also lists stops that are not machine breakdowns, such as power cuts or
   no work. Every row is imported as a breakdown, so leave those rows out.

## Output

- `machines.csv`, `events.csv`: written only if the canonical validator finds no errors.
- `held_rows.csv`: every row that was not imported, with its row number, reasons and line.
- `import_report.md`: **read this first.** Rows without a machine number, held rows per line,
  weeks with no entries, and machine numbers that may be the same.
- `import_meta.json`: options, input hashes, counts, and `event_types_recorded: [breakdown]`.

## Rules

- **Record window** = the overlap of the rent period and the book's dates. The rent dates
  alone would turn time before the book existed into "no breakdowns". The arrival date is
  not an install date: rented machines have an unknown age, so `install_date` stays blank.
- **Machine numbers** must match exactly, apart from spaces at either end. Numbers that differ
  only by case, spaces or punctuation are listed in the report and never merged.
- **08:00, not midnight,** for a missing time, as in the simulator's day rounding. Labels and
  features work on whole days, so only the date matters; 08:00 is a placeholder, not a guess
  about when the machine stopped.
- **Weeks with no entries** count every dated row, including held ones, because a held row
  still shows that the page exists.
