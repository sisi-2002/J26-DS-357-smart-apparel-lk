# Protocol: data 21 (family-grouped run), feature-list sensitivity (a)(b)(c) -- POST-HOC / EXPLORATORY

Locked before any number of this analysis was computed. Written 2026-12-29.

## 0. Status
- Post-hoc sensitivity. It does NOT replace the locked Novelty 1 feature list (the original 120). Nothing locked is changed (PROTOCOL_data21_family.md and its lock, results, research/). New files only. Run ONCE; every result reported; nothing changed after a result is seen (an error would be logged as an amendment with a new hash).
- Same simplified design as the A14 sensitivity: XGBoost only, one fixed grid setting (setting 1), no inner selection, no Specialist, locked outer folds, trained on all training lays (global), original code path (exploratory_runtime.fit_task, fixed options), seed 20261019 + fold - 1.
- Why: an audit of the 120 features (runs/new_data_21_family/artifacts/analysis/feature_quality_120.csv) found empty/constant columns, near-duplicate columns, identifier-like text columns, and one allowance value present in both ERP and OPS. Question: does the Novelty 1 result (C1-C3) or the accuracy depend on them?

## 1. Variants (removal rules fixed now; they use the feature table only, no outcome)
- V0 baseline: all 120 features (arms S2, S4, S6, S7).
- Va (cleaning): remove (1) features with >= 95% missing or one value in >= 99% of non-missing lays; (2) within the same source, a numeric feature with < 20% missing whose |Spearman| with an earlier-kept numeric feature of the same source is >= 0.98 (candidate-list order decides which one is kept). Removed (21 of 120): CAD.grain_rule, CAD.marker_mode, CAD.nap_rule, CAD.rotation_allowed, ERP.size_12_code, ERP.size_13_code, ERP.size_14_code, OPS.cutting_machine_class, OPS.cutting_table_id, OPS.operator_group, OPS.pre_cut_inspection_flag, OPS.shade_inspection_state, OPS.shift_plan, OPS.spreading_mode, CAD.marker_length_cm, CAD.marker_length_m, CAD.marker_piece_density_m2, CAD.net_consumption_yds_per_pc, CAD.total_piece_area_cm2, ERP.order_quantity_pcs, ERP.total_planned_consumption_yds . Arms S2, S4, S6, S7 with these removed.
- Vb (identifier-like text): remove text features with >= 50 distinct values of which >= 80% occur in only one style_family. Removed (6): CAD.component_name, CAD.fabric_description, CAD.size_ratio_string, ERP.colorway, ERP.garment_category, ERP.primary_fabric_description . Arms S2, S4, S6, S7.
- Vc1 (allowance duplicate, ERP side): remove ERP.unclaim_allowance_pct (equal to OPS.approved_defect_allowance_pct in 96.6% of lays); refit only the arms that contain it (S4, S7); other arms are V0.
- Vc2 (allowance duplicate, OPS side): remove OPS.approved_defect_allowance_pct; refit only S6 and S7; other arms are V0.
An arm contains a feature only if the locked source set S2/S4/S6/S7 contains it; removing a feature from an arm that does not contain it changes nothing.

## 2. Outputs (fixed)
MAE and R^2 (SST around the pooled held-out mean) per variant, arm and scope (HIGH, MEDIUM, LOW, overall), mean over the 5 repeats. Contrasts per variant: C1 (MEDIUM, S2 - S6), C2 (HIGH, S2 - S6), C3 (HIGH, S2 - S4) where an arm that was not refitted in a variant is taken from V0 (so Vc1 changes only C3, Vc2 only C1 and C2); change in gain (variant - V0). Variant effect on accuracy: MAE(V0 arm) - MAE(variant arm) for S7 and S6 in HIGH, MEDIUM, LOW and overall (positive = variant better). Inference: 95% CI by family bootstrap, 4000 resamples, seed 2026, one shared resample, mean over repeats, percentile interval; no multiplicity correction (descriptive).

## 3. Reporting rule
Report everything. "C stable" in a variant only if its gain is > 0 with CI excluding 0. "Accuracy changes" only if the CI of the MAE difference excludes 0. Otherwise "not established". Nothing is retuned or dropped. If C1-C3 hold in every variant, the source-wise conclusion is called insensitive to these feature-list issues; if one fails it is reported as dependent on them.

## 4. Limitations
Fixed setting 1 only; one removal rule per variant (other reasonable rules exist); same data that motivated the checks; 68 families; 5 repeats share lays; timing is factory-confirmed verbally (no written record); environment differs from the original run.

## 9. Amendment log
None.
