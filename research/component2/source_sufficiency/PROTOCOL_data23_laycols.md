# Protocol: 24 factory-confirmed pre-cut columns added to the Novelty 1 input (data 23) -- EXPLORATORY / POST-HOC

Status: written and hash-locked BEFORE any model is run (`runs/data23_laycols_lock.json`). After the lock nothing may change; a mistake is logged as an amendment with a new hash, stating whether any result had been seen. The analysis runs once.

## 1. Question
Do the columns that the factory has confirmed as known before cutting, but which are not among the 98 features, lower the prediction error when added to the 98-feature set, by complexity band?

## 2. Label
EXPLORATORY / POST-HOC. The columns were chosen after earlier results (feature audit, `runs/feature_audit/`). The factory statements are verbal (no written record): `runs/user_precut_attestations_2026-12-31.json` and `..._part2.json`. Data 23 is development data: not an independent hold-out and not factory data. A positive result here is therefore not confirmatory.

## 3. Data (data 23)
- The three Excel files in `runs/new_data_23_family/` (copies of "new data 23", content unchanged; SHA-256 in the lock file): 12,986 lays, 991 orders, 805 styles, 118 families, 116 family components.
- Data 23 is the researcher-corrected version of data 22: the target `OPS.actual_waste_pct` (and actual fabric consumed / waste kg) was deliberately corrected for 3,286 lays (25.3 %); the researcher confirmed the change was intentional. Data 22 results are therefore not directly comparable.
- Loader `newdata_inputs.py`: the data 22 loader with only a comment line changed. All rules, assertions and the 98-feature base are those of the locked Novelty 1 v2 pipeline (checked read-only: 12,986 eligible lays, audit errors 0, type nonconformances 0).

## 4. Base and CV (as in the locked Novelty 1 v2)
- Base = the 98-feature list (120 candidates minus the 21 fixed removals minus `OPS.approved_defect_allowance_pct`; allowance kept in ERP only).
- Folds grouped by family component (families linked through shared style_id), 5 outer folds, 5 repeats (repeat r uses seed SEED + 1000 r).
- Complexity bands LOW / MEDIUM / HIGH from the CAD complexity tertiles of the training markers (solidity-corrected 1 - concavity, as in the locked pipeline).
- Model: XGBoost, trees 200, learning rate 0.05, depth 5, min_child_weight 1, no tuning. Text columns are one-hot encoded and numeric columns median-imputed with a missing indicator (the pipeline's own preprocessing; no new transformation).

## 5. Added columns (fixed now)
The 26 columns of audit category 5 were confirmed by the factory. Two are unit duplicates and are not used (`OPS.lay_spread_length_yds` = `_m`; `OPS.gross_vs_net_gap_yds` = `_pct`). 24 columns are used:
- ERP (10): `ratio_code`, `fabric_component_count`, `component_summary`, `cut_plan_line_count`, `marker_count`, `lay_count`, `total_plies`, `total_fabric_received_yds`, `total_fabric_issued_yds`, `fabric_shortfall_yds`.
- CAD (5): `markers_sharing_cut_plan_line`, `ratio_sum_check`, `total_pcs_from_marker`, `plies_variance_vs_plan`, `cad_system`.
- OPS (9): `component_name`, `marker_category`, `lays_in_marker`, `ply_share_of_marker`, and the lay-structure five (`plies_in_lay`, `pcs_from_lay`, `lay_spread_length_m`, `lay_spread_area_m2`, `gross_vs_net_gap_pct`).
- Text columns: `ratio_code`, `component_summary`, `cad_system`, `component_name`, `marker_category`; the rest are numeric.
- Sparse columns (missing: received 69.9 %, issued 95.1 %, shortfall 74.6 %, `cad_system` 64.4 %). Because the missing pattern may itself carry information (for example whether fabric had been issued by the time of the record), an arm without these four is run.
- Each added column gets an audit entry like the original registry columns (`timing_evidence = USER_CONFIRMED_PRECUT_VERBAL`, `scientific_approval = NOT_APPROVED`, workflow EXPLORATORY). No outcome column (`actual_*`, `cpi_*`, `post_cut_*`, `reusable_remnant_*`) is used.

## 6. Arms (7 arms x 5 folds x 5 repeats = 175 XGBoost fits)
A0 S7 (98 features) | A1 S7 + all 24 (primary) | A2 S7 + 20 (without the 4 sparse columns) | A3 S7 + the 5 lay-structure columns | A4 S7 + 10 ERP | A5 S7 + 5 CAD | A6 S7 + 9 OPS.

## 7. Comparisons (pre-registered)
Primary (Holm over 4): gain = MAE(A0) - MAE(A1) in LOW, MEDIUM, HIGH and overall (positive = the added columns help). Interval: bootstrap over the 116 family components, B = 20,000, seed 2026, 95 % percentile CI; MAE averaged over the 5 repeats within each component before the bootstrap; two-sided bootstrap p. Rule: "helps" iff the CI lower bound > 0 and the Holm-adjusted p < 0.05; otherwise "not shown".
Exploratory (uncorrected, no confirmatory claim): the gain of A2 to A6 over A0 per scope; the effect of the 4 sparse columns (A2 vs A1); leave-one-component-out minimum and maximum of the primary gain (overall and HIGH). No threshold, setting or column list is changed after any result.

## 8. Reporting
All results are reported, in both directions: MAE and R2 per arm per scope, the median-baseline MAE, the missing share of each added column, every primary and exploratory gain with CI and p. Expected from the read-only check (data 21): rank correlations of the added columns with waste % are at most 0.2, so a small gain or none is the likely outcome.

## 9. Limitations to state with the result
Verbal factory confirmation (no written record); order-level totals (`total_fabric_*`, `fabric_shortfall_yds`, `total_plies`) may aggregate later events and their as-of date is unknown; the meaning of `gross_vs_net_gap_pct` is unconfirmed; 24 columns are tested together (the arms narrow it down only partly); columns chosen after seeing earlier results; high-cardinality text columns (`component_name`, `ratio_code`, `component_summary`) can act as style identifiers (the family-grouped folds limit this); data 23 is development data.

## 10. Outputs
`runs/new_data_23_family/artifacts/laycols/` (checkpoint per repeat, metrics, primary and exploratory csv, missing csv, report md, run log). Resumable per repeat. New files only; no locked file is written. Estimated run time about 30 to 60 minutes; the PC must stay awake and no other heavy job may run.

## 11. Amendment log
None.