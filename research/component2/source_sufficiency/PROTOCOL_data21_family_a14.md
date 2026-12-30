# Protocol: data 21 (family-grouped run), light sensitivity "A14" -- POST-HOC / EXPLORATORY

Locked before any number of this analysis was computed. Written 2026-12-29.

## 0. Status
- Post-hoc and exploratory, user-attested timing. Nothing locked is changed (PROTOCOL_data21_family.md and its lock, the Novelty 1 results, the registry, research/). New files only. Run ONCE; every result reported; nothing changed after a result is seen (an error would be logged as an amendment with a new hash).
- This is NOT a re-run of the locked pipeline: it is XGBoost only, one FIXED grid setting (setting 1, max_depth 5), no inner selection, no Specialist, on the locked outer folds. It answers only: do 14 spreading-time columns change accuracy and the C1-C3 gains?
- The 14 columns are classified POSTCUT_PROHIBITED in the registry because they are "actual/realized" values. The user stated (2026-12-29) that the waste must be predicted BEFORE CUTTING (not before spreading), so values recorded during spreading are allowed. That is a user attestation (see runs/user_precut_attestations_2026-12-29.json), not an independent factory verification. In this script only, they are given the audit status USER_ATTESTED_PRECUT_SENSITIVITY with scientific_approval NOT_APPROVED; the research code and registry are not modified.

## 1. The 14 added columns (fixed)
CAD (3): CAD.total_plies, CAD.total_pcs_from_marker, CAD.plies_variance_vs_plan.
OPS (11): OPS.lays_in_marker, OPS.plies_in_lay, OPS.plies_in_marker, OPS.ply_share_of_marker, OPS.pcs_from_lay, OPS.lay_spread_length_m, OPS.lay_spread_length_yds, OPS.lay_spread_area_m2, OPS.gross_vs_net_gap_yds, OPS.gross_vs_net_gap_pct, OPS.actual_fabric_consumed_yds.
Not added (order-level realized totals, post-cut records, target-defining or mostly missing columns): all ERP.total_*/actual_*/post_cut_*, OPS.cpi_*, remnant, timestamps, and everything else listed as excluded.
Source arms: S2' = S2 + the 3 CAD columns; S4' = S4 + the 3 CAD columns; S6' = S6 + 3 CAD + 11 OPS; S7' = S7 + 3 CAD + 11 OPS. Columns enter as numeric features with the original preprocessing (median imputation with missing indicators).

## 2. Models and folds (fixed)
XGBoost, original code path (exploratory_runtime.fit_task, fixed options of the locked run), grid setting 1, seed 20261019 + fold - 1, phase OUTER_RESEARCH, trained on ALL training lays (global), forbidden indices = the fold's test lays. Outer folds: the locked family-grouped folds, repeats 0-4, folds 1-5 (test lays from outer_f.json, training = all others). Bands of held-out lays from outer_f.json. Control: the same 4 baseline arms (S2, S4, S6, S7) are refitted with the same code and setting; the max absolute difference to the stored locked predictions is reported for information.

## 3. Outputs (fixed)
MAE and R^2 (SST around the pooled held-out mean) per band (LOW, MEDIUM, HIGH) and overall for each of the 8 arm versions; contrasts C1 (MEDIUM, S2 - S6), C2 (HIGH, S2 - S6), C3 (HIGH, S2 - S4) for the baseline and for the A14 versions, and their difference (A14 gain - baseline gain); per-arm A14 effect = MAE(base arm) - MAE(A14 arm) (positive = A14 better) for S7 and S6 in HIGH, MEDIUM, LOW and overall, and S2 and S4 overall. Inference: 95% CI by family bootstrap, 4000 resamples, seed 2026, one shared resample, mean over the 5 repeats, percentile interval. No multiplicity correction (descriptive); the single primary question is HIGH-band S7 vs S7'.

## 4. Reporting rule
Report everything. "A14 improves accuracy" is stated only if the primary CI excludes 0 favourably; "C1-C3 stable" in the A14 version only if each estimate is > 0 with CI excluding 0. Otherwise "not established". Nothing is retuned or dropped.

## 5. Limitations
User-attested, not independently verified timing; fixed setting 1 only; same data that motivated the idea; 68 families (about 65 with HIGH lays); 5 repeats share lays; features not factory-certified; environment differs from the original run.

## 9. Amendment log
None.
