# Canonical maintenance-record format (Phase 1)

Every data source (Azure PdM benchmark, apparel simulator, factory logbooks)
is converted into the same two tables before features or labels are built.
The format is implemented in `canonical/schema.py` and checked by
`canonical/validate.py`.

## machines

| column | type | required | rule |
|---|---|---|---|
| machine_id | str | yes | non-blank, unique |
| machine_type | str | yes | non-blank |
| line_id | str | no | |
| criticality | str | no | one of `low`, `medium`, `high` |
| install_date | date | no | |
| records_start | date | no | ≥ install_date when both are present |
| records_end | date | no | ≥ records_start when both are present |
| hours_per_day | float | no | 0 < x ≤ 24 |
| data_source | str | yes | one of `azure_pdm`, `simulated`, `factory` |

## events

| column | type | required | rule |
|---|---|---|---|
| event_id | str | yes | non-blank, unique |
| machine_id | str | yes | must exist in machines |
| timestamp | naive datetime | yes | ≥ install_date; inside the record window; ≤ `as_of` when given |
| end_time | naive datetime | no | ≥ timestamp; inside the record window; ≤ `as_of` when given |
| event_type | str | yes | one of `breakdown`, `pm`, `minor_stop` (exact lowercase) |
| fault_code | str | no | |
| component | str | no | |
| downtime_min | float | no | ≥ 0; within tolerance (default 1 min) of `end_time − timestamp` when both are given |
| wait_min | float | no | ≥ 0; ≤ downtime_min when both are given |
| repair_min | float | no | ≥ 0; for a breakdown, wait_min + repair_min must be within tolerance of downtime_min when all three are given |
| data_source | str | yes | same set as machines; must equal its machine's data_source |

### Event types

- **breakdown**: an unplanned failure that needed a repair. The repair is not
  a separate event. Its completion is the breakdown's `end_time`, and the time
  spent on it goes in `downtime_min`, split into `wait_min` (waiting for the
  mechanic) and `repair_min` (the repair itself). `downtime_min` counts from
  when the machine stopped, so it includes the wait.
- **pm**: planned or preventive maintenance.
- **minor_stop**: a short stoppage or warning cleared without a full breakdown
  repair, such as a thread break or a jam fixed by the operator. It is
  **optional**: a source can contain no minor_stop rows at all, and many
  apparel logbooks will not record them. Features built from minor_stop must
  treat "this source records no minor stops" as missing, not as zero
  (Phase 4).

### Event types a source does not record

A source may not record some event types at all. The factory downtime book, for
example, holds breakdowns only: no PM and no minor stops. The tables have no
field for this, so each source states it beside them as
`recording.event_types_recorded`, in the simulator's `run_meta.json` and in the
factory import's `import_meta.json`. A type that is not listed is **unknown**
for that source, including inside the record window. Phase 4 must read this
list and must never turn an unlisted type into a zero count or a "never
serviced" feature.

## Record window: observation coverage and censoring

`records_start` and `records_end` give the period during which records were
kept for that machine. Both dates are inclusive of the whole day.

- **Inside the window**, the record is taken as complete for the event types the
  source records (see above). No events of such a type means *observed, none
  occurred*.
- **Outside the window**, nothing is known. Having no events there means
  *unknown*, not "no events". Labels and features must treat time outside the
  window as censored or missing (Phase 4).
- An event that falls outside its machine's window is an error
  (`outside_record_window`).
- The raw tables may leave the window blank, and the validator accepts that.
  The feature, label and survival pipelines must **refuse to run** until every
  machine has both `records_start` and `records_end`.

Each adapter sets the window:

| source | window |
|---|---|
| Simulator | the simulated period, known exactly |
| Factory logbook | first and last entry for that machine, or the book's date range, confirmed with the factory |
| Factory rent list + downtime book | the overlap of the rent period and the book's dates (`adapters/README.md`) |
| Azure PdM | undecided: in Phase 3, report the first and last date of each file first. Likely one window for all machines, starting when every stream is present. |

With the Azure option above, earlier maintenance is past history only, yet the
current rule rejects any event outside the window (`outside_record_window`).
Phase 3 has to settle how that history is carried.

## General rules

- IDs are strings, so `SM-012` works. Integers are rejected, not coerced, and
  adapters convert them.
- Timestamps are timezone-naive local time. Timezone-aware values are rejected.
- Missing or extra columns are errors. Row order is not enforced.
- The validator never mutates or imputes. Missing values stay missing in the
  raw tables.
- Simulated data always carries `data_source = simulated`.

## Validator rules

`ValidationReport.ok` is true when there are no errors. Warnings do not affect it.

| rule | severity | meaning |
|---|---|---|
| missing_column / unexpected_column | error | column set differs from the schema (row checks are skipped if a column is missing) |
| required | error | required value is missing or blank |
| bad_enum | error | value not in the allowed set |
| bad_value | error | wrong type or unparseable value |
| out_of_range | error | numeric bound violated |
| tz_aware | error | timezone-aware timestamp |
| duplicate_id | error | machine_id or event_id repeated (every copy is reported) |
| records_end_before_start / records_before_install | error | invalid record window on a machine |
| unknown_machine | error | event references a machine_id not in machines |
| source_mismatch | error | event data_source differs from its machine's |
| before_install | error | event timestamp is before install_date |
| outside_record_window | error | timestamp or end_time is outside [records_start, records_end] |
| after_as_of | error | timestamp or end_time is after `as_of` (only when `as_of` is passed) |
| end_before_start | error | end_time is before timestamp |
| downtime_mismatch | error | downtime_min disagrees with end_time − timestamp beyond the tolerance |
| wait_exceeds_downtime | error | wait_min is greater than downtime_min |
| wait_repair_mismatch | error | breakdown only: wait_min + repair_min disagrees with downtime_min beyond the tolerance |
| duplicate_event | warning | same machine_id + timestamp + event_type more than once (legitimate in Azure, where simultaneous component failures are separate rows) |
| long_downtime | warning | downtime_min above the threshold (default 1440 min = 24 h, configurable) |

The install, window and source checks need a valid machine row. If a
machine's row has errors, those checks are skipped for its events until the
machine row is fixed. `unknown_machine` is always checked.

```python
from canonical import validate_tables
report = validate_tables(machines, events, as_of=None,
                         downtime_tolerance_min=1.0, long_downtime_min=1440.0)
print(report.summary())     # count per rule, first examples with row/key/column
report.to_frame()           # one row per issue
report.raise_if_invalid()   # CanonicalValidationError if any error
```

## Source mappings (Azure is planned for Phase 3)

| source | machines | events |
|---|---|---|
| Azure PdM (`data_source=azure_pdm`) | `PdM_machines` → machine_id = str(machineID), machine_type = model | `PdM_failures` → breakdown (component = failure), `PdM_maint` → pm (component = comp), `PdM_errors` → minor_stop (fault_code = errorID). Azure has no install date (only age), downtime or end_time. |
| Simulator (`data_source=simulated`) | generated fleet, with record window = simulated period | generated events; hidden ground-truth probabilities are kept outside these tables |
| Factory logbook (`data_source=factory`) | machine register | logbook / recording-form rows; record window = period the logbook covers |
| Factory rent list + downtime book (`data_source=factory`, `adapters/factory.py`) | rent list; blank type → `unknown`; arrival date is **not** an install date | every book row → breakdown (fault_code = problem as written, wait_min = mechanic's delay); no PM or minor stops; end_time and repair_min blank |
