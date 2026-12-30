# Protocol: data 21 (family-grouped run), XGBoost setting sensitivity -- POST-HOC / EXPLORATORY

Locked before any number of this analysis was computed. Written 2026-12-29.

## 0. Status
- Post-hoc sensitivity. It does NOT replace the locked Novelty 1 result (XGBoost trees 100, depth {3,5}). Nothing locked is changed (PROTOCOL_data21_family.md and its lock, results, research/). New files only. Run ONCE; every result reported; nothing changed after a result is seen (an error would be logged as an amendment with a new hash).
- Why: the researcher asked that the next run use different XGBoost settings. The earlier full run with trees 200 (new_data_21_xgb200) was stopped before any result; the family-grouping protocol kept trees 100 by instruction. This is the light version: does the Novelty 1 conclusion (C1-C3) depend on the XGBoost setting?
- Simplified design (as the A14 and feature-list sensitivities): XGBoost only, global model trained on all training lays of each locked outer fold (same folds as the locked family run: 5 repeats x 5 folds), original code path (exploratory_runtime.fit_task, fixed options subsample 1, colsample_bytree 1), seed 20261019 + fold - 1, feature list = the locked 120 (source sets S2, S4, S6). No inner selection, no Specialist, no ElasticNet/RandomForest.

## 1. Settings (fixed now)
- Control T100d5: n_estimators 100, max_depth 5, learning_rate 0.05, hist (= locked setting 1; earlier checks showed this refit equals the stored predictions).
- Six new settings: n_estimators 200, learning_rate 0.05, hist, max_depth in {3, 5, 7} x min_child_weight in {1, 5}: T200d3m1, T200d3m5, T200d5m1, T200d5m5, T200d7m1, T200d7m5.
- ALL six are reported. No setting is chosen, tuned or dropped; no "best setting" is declared.

## 2. Outputs (fixed)
- Gains: C1 (MEDIUM, S2 - S6), C2 (HIGH, S2 - S6), C3 (HIGH, S2 - S4) as MAE(CAD arm) - MAE(CAD + source arm) in pp, per setting, mean over 5 repeats; change in gain vs control.
- Accuracy: MAE and R^2 (SST around the pooled held-out mean) per setting, arm (S2, S4, S6), scope (HIGH, MEDIUM, LOW, overall); MAE(control) - MAE(setting) with CI.
- Inference: 95% CI by family bootstrap (68 families), 4000 resamples, seed 2026, one shared resample, percentile interval; descriptive, no multiplicity correction.

## 3. Reporting rule
- A contrast is "stable" under a setting only if its gain is > 0 with the CI excluding 0. "all_three" = all of C1-C3 stable under that setting.
- The conclusion "C1-C3 do not depend on the XGBoost setting" is allowed only if all_three holds for the control and for all six new settings. If any setting fails, the dependence is reported as such, with its numbers.
- "Accuracy changes" only if the CI of the MAE difference excludes 0; otherwise "not established". Nothing is retuned.

## 4. Limitations
Post-hoc; fixed grid of six settings, not inner-CV-selected (so the numbers describe how sensitive the result is, not an optimised model); XGBoost only (Specialist and other models not refitted); same data that motivated the check; 68 families; 5 repeats share lays; timing factory-confirmed verbally (no written record); environment differs from the original run.

## 9. Amendment log
None.
