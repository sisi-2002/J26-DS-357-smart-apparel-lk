# Novelty 1, data 21, revised XGBoost settings ("xgb200")

Status: written and hashed BEFORE any model of this run is fitted. Run once. No change of any rule, threshold, grid (other than the one below), seed or tolerance after results are seen. Data files untouched. If an error is found it is logged in section 9 with a new hash, stating whether any result had been seen.

## 0. What this is
- The locked original Novelty 1 run on data 21 (PROTOCOL_data21.md, results in `new_data_21/artifacts/analysis/`) stays the primary result and is not modified.
- This is a second run of the SAME pipeline with ONE settings change, requested by the user after the Novelty 3 work: **XGBoost n_estimators 100 -> 200** in both XGBoost settings (max_depth 3 and 5, learning_rate 0.05, subsample 1, colsample_bytree 1, tree_method hist unchanged). ElasticNet (alpha 0.01 / 0.1, l1_ratio 0.5) and RandomForest (80 trees; depth 8 / none; leaf 3 / 5; max_features 0.7) are unchanged. This is the XGBoost part of the Novelty 3 "new grid" (200 trees, lr 0.05); the max_depth / min_child_weight grid of Novelty 3 is NOT used here.
- The settings change was decided before any result of this run exists. Whether it helps or hurts is unknown. Results are reported in either direction, the original and the revised run side by side.

## 1. Everything else is identical to the locked run
PROTOCOL_data18.md, PROTOCOL_data19.md, PROTOCOL_data21.md rules unchanged: C1 (MEDIUM, OPS), C2 (HIGH, OPS), C3 (HIGH, ERP) on the fixed GLOBAL XGBoost, Holm over these 3; D12 CI rule for source selection; D13 one fixed Global comparator chosen from the same grid (3 models x S2/S4/S6/S7 x 2 settings) by the same inner CV; repeated style-grouped CV 5 folds x 5 repeats, repeat r uses seed 20261019 + 1000 r; style bootstrap 4000 resamples, seed 2026; same band definition, features, cohort (7568 lays, 449 styles). The D13 choice of the fixed Global model is made by the same procedure and may change because XGBoost fits differ; that is part of the procedure, not a deviation.

## 2. Procedure
1. Run repeats rep0 .. rep4 with `FOLD_REPEAT = r`, run-id `rep{r}`, output under `runs/new_data_21_xgb200/artifacts/` (XGB_TREES unset, default 200).
2. Analysis: `confirmatory_holm_repeated.py runs/new_data_21_xgb200` (unchanged script).
3. Control run (after the five repeats): repeat 0 only, original settings (`XGB_TREES=100`), run-id `ctrl_rep0`. Purpose: the original run used a Python / package environment that is no longer available; the revised run uses Python 3.11.9, xgboost 3.2.0, scikit-learn 1.9.0. The control isolates the environment effect (control vs original rep0) from the settings effect (rep0 of xgb200 vs control). Reported descriptively (overall and per-band MAE of the Global and Specialist predictions, C1-C3 gain for repeat 0); no inference rule depends on it.

## 3. Report (side by side, both runs)
C1-C3: gain, 95% CI, Bonferroni CI, p Holm, confirmed yes/no, original vs revised. Specialist vs Global differences per band and overall (exploratory, as before). Which Global model D13 selected in each outer fold (original vs revised). Control comparison as in 2.3. Run time. Statement of the limitations below.

## 4. Interpretation fixed in advance
- Revised results are a sensitivity analysis of the locked result, not a replacement. If C1-C3 are confirmed in both, the Novelty 1 conclusion is robust to this change; if they differ, both are reported and the difference is described, nothing is retuned.
- Same limitations as data 21: partly overlapping with data 19, styles-only bootstrap, five repeats share the same lays, data/features not factory-certified.

## 9. Amendment log
None.

## 10. Status note (added after the lock; everything above this heading is unchanged)
Started, stopped by the researcher before any repeat completed and before any result was seen; superseded by the family-grouping protocol. Partial checkpoints are not results.
