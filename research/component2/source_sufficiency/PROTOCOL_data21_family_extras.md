# Protocol: data 21 (family-grouped run), extra-columns sensitivity "X8" -- POST-HOC / EXPLORATORY

Locked before any number of this analysis was computed. Written 2026-12-29.

## 0. Status
- Post-hoc sensitivity. The locked Novelty 1 feature list (the original 120) is not changed; nothing locked is changed (PROTOCOL_data21_family.md and its lock, results, research/). New files only. Run ONCE; every result reported; nothing changed after a result is seen (an error would be logged as an amendment with a new hash).
- Same simplified design as the A14 and feature-list sensitivities: XGBoost only, grid setting 1 (fixed), no inner selection, no Specialist, locked outer folds, all training lays (global), original code path (exploratory_runtime.fit_task), seed 20261019 + fold - 1.
- Purpose: 22 columns the registry marks NEEDS_VERIFICATION were left out of the 120 only because they were not on the historical list. Do the usable ones change C1-C3 or the accuracy? The answer informs which features a later training should use (the original list is not mandatory).
- IMPORTANT: the factory confirmation of pre-cut timing (user_precut_attestations_2026-12-29.json) covers the 120, not these extra columns. Their timing is therefore NOT confirmed. ERP.lay_count, ERP.marker_count and ERP.cut_plan_line_count may be realized counts; they are separated in variant Vx2.

## 1. Extra columns (fixed)
Considered: the 22 NEEDS_VERIFICATION columns of data 21 that are not among the 120. Dropped before running: the 9 OPS copies of CAD columns (OPS.component_name, marker_category, marker_type, pcs_per_ply, size_ratio_string, marker_length_m, fabric_width_cm, net_consumption_yds_per_pc; duplicates of CAD) and the 5 columns that are more than 50% missing (CAD.printed_marker_length_m 78.5%, ERP.total_fabric_received_yds 67%, ERP.total_fabric_issued_yds 96%, ERP.fabric_shortfall_yds 71%, ERP.pre_cut_panels_received_plies/pcs 95%/89%).
Kept (8): OPS.planned_net_consumption_yds, CAD.markers_sharing_cut_plan_line, ERP.ratio_code (text), ERP.fabric_component_count, ERP.component_summary (text), ERP.cut_plan_line_count, ERP.marker_count, ERP.lay_count.
Source arms: CAD column -> arms S2, S4, S6, S7; ERP columns -> S4, S7; the OPS column -> S6, S7.

## 2. Variants
- V0 baseline: the 120 (arms S2, S4, S6, S7).
- Vx1: the 120 + all 8 extras.
- Vx2: the 120 + the 5 extras that are not counts of lays/markers/plan lines (OPS.planned_net_consumption_yds, CAD.markers_sharing_cut_plan_line, ERP.ratio_code, ERP.fabric_component_count, ERP.component_summary).

## 3. Outputs and inference (fixed)
Same as the feature-list sensitivity: MAE and R^2 per variant, arm and scope (HIGH, MEDIUM, LOW, overall); C1 (MEDIUM, S2 - S6), C2 (HIGH, S2 - S6), C3 (HIGH, S2 - S4) per variant and their change vs V0; accuracy effect MAE(V0 arm) - MAE(variant arm) for S7, S6, S4, S2 (positive = variant better). 95% CI by family bootstrap, 4000 resamples, seed 2026, shared resample, mean over 5 repeats, percentile interval; descriptive, no multiplicity correction.

## 4. Reporting rule
Report everything. "Extras help" only if a CI excludes 0 favourably; a large gain from the count columns (Vx1 but not Vx2) is flagged as a possible sign of a realized quantity, not as a result. C1-C3 are called "stable" in a variant only if the gain is > 0 with CI excluding 0. Nothing is retuned or dropped.

## 5. Limitations
Timing of the extras unconfirmed; fixed setting 1 only; same data; 68 families; 5 repeats share lays; environment differs from the original run.

## 9. Amendment log
None.
