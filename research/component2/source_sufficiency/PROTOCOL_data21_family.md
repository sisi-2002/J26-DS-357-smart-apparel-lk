# Novelty 1, data 21, family-grouped correction ("family")

Status: written and hashed BEFORE any model of this run is fitted. Run once. No change of any rule, threshold, grid, seed or tolerance after results are seen. Data files untouched. If an error is found it is logged in section 9 with a new hash, stating whether any result had been seen.

## 0. What this is and why
- The locked original Novelty 1 run on data 21 (PROTOCOL_data21.md; results in `new_data_21/artifacts/analysis/`) used folds grouped by `ERP.style_id` (D5) and a bootstrap that resamples styles. Styles of the same `style_family` are similar, so train and test folds could contain similar styles and the style bootstrap ignores that clustering.
- This correction was decided AFTER the original style-grouped results were seen. It makes the test STRICTER (no family is split between training and test; the bootstrap resamples 68 families instead of 449 styles, so the intervals can only widen in expectation). It is reported side by side with the original, whatever the outcome.
- It supersedes `PROTOCOL_data21_xgb200.md` (stopped by the researcher before any repeat completed and before any result was seen; its partial checkpoints are not results).

## 1. The only changes (everything else identical to the locked original run)
1. Grouping key of the outer folds and of the inner folds: `ERP.style_family` instead of `ERP.style_id`. Same ORIGINAL allocators (`balanced_folds`, `build_inner`), same seeds (20261019 + 1000 r), 5 outer folds x 5 repeats.
2. Bootstrap unit: families (68) instead of styles (449). Same 4000 resamples, seed 2026, one shared resample for all repeats and contrasts, two-sided bootstrap p, Holm over C1-C3, Bonferroni level 1 - 0.05/3.
Unchanged: XGBoost n_estimators 100 (max_depth 3 / 5, learning_rate 0.05), ElasticNet and RandomForest grids, cohort (7568 lays), 120 candidate features, source sets, band definition (D11), D12 CI rule, D13 fixed Global comparator, C1-C3 definitions, PROTOCOL_data18.md, PROTOCOL_data19.md, PROTOCOL_data21.md.
The exact code difference (checked before locking): one line in `new_data_21_family/newdata_inputs.py` (`groups = list(eligible['ERP.style_family'].astype(str))` instead of `ERP.style_id`), the docstring of that function and one added DEVIATIONS entry (D14); `run_primary.py` is byte-identical to the original; the analysis script `confirmatory_holm_repeated_family.py` differs from `confirmatory_holm_repeated.py` only in labels and one comment (its logic resamples `group_id`, which is now the family).

## 2. Known residual (stated before the run)
18 of the 449 styles belong to more than one family. With pure `style_family` grouping such a style can occur in a training fold and in a test fold (diagnostic computed before locking: 18 styles, the same in every repeat; the share of test lays involved is reported after the run in `residual_style_sharing.csv`). This is not corrected, because the correction was specified as grouping by `style_family`.

## 3. Procedure
1. Repeats rep0 .. rep4 with `FOLD_REPEAT = r`, run-id `rep{r}`, output under `runs/new_data_21_family/artifacts/`, XGB_TREES not used.
2. `python -B runs/new_data_21_family/confirmatory_holm_repeated_family.py runs/new_data_21_family`.
3. `python -B runs/new_data_21_family/compare_style_vs_family.py` (side by side with the original, plus the residual-sharing diagnostic).

## 4. Report content
C1-C3 original vs family-grouped: gain, 95% CI, Bonferroni CI, p Holm, confirmed yes/no, per-repeat range, % of CAD MAE. Exploratory Global minus Specialist per band, both runs. Residual style sharing. Run time. The statement that the correction was made after seeing the original results but makes the test stricter.

## 5. Interpretation fixed in advance
- If C1-C3 are confirmed under family grouping, the original conclusion survives the stricter test. If any is not confirmed, the original style-grouped result is reported as not robust to family grouping; nothing is re-run or retuned.
- p values have a floor of about 2/4001 with 4000 resamples and a Holm factor of 3; with 68 resampling units the intervals are expected to be wider than the style bootstrap.

## 6. Limitations
Partly overlapping with data 19 (73 style ids, 727 markers, 1105 lays); repeats share the same lays; data and features not factory-certified; the original run used an older Python/package environment that no longer exists, this run uses Python 3.11.9 / xgboost 3.2.0 / scikit-learn 1.9.0, so part of any difference can come from the environment (no control run was added because nothing else may change); the 18 multi-family styles (section 2); fewer resampling units (68).

## 9. Amendment log
None.
