# PROTOCOL Novelty 3 v4 (new_data_21): the v2 Method A judged by a success rule without SERA

Status: written and locked BEFORE any v4 computation.  Its SHA-256 and the SHA-256 of the script are recorded in `runs/novelty3_v4_lock.json`.
v1 (PROTOCOL_novelty3.md, 73239cb073cfc2d0c942b173147fef05aa6e0638a65aa7c6b63a51d8b580e273), v2 (PROTOCOL_novelty3_v2.md, a7ae2183e554dbec19cc68d9da4d1c39c494afe7bd6a131886e30f63688477a9) and v3 (PROTOCOL_novelty3_v3.md, 06533d56ef6e5694470fa76860f4ca50e292b5b9be9ced1032ea63923494dfd2) and all their scripts and outputs are NOT modified.

## 0. Scope and status of the evidence (read this first)

* Dataset: `new_data_21` only.  `new_data_19` and `new_data_20` are NOT run under this protocol yet.
* **The method of v4 is the v2 Method A, unchanged** (same gate, same delta rule, same folds and settings).  Its predictions on data 21 were already computed and seen under v2, so the v4 run on data 21 reproduces them (the report states the maximum absolute difference) and the v4 verdict on data 21 can be read off the v2 outputs.  **A pass on data 21 is therefore NOT independent evidence and NOT confirmatory.**  Its only purpose is to lock the rule and the script before the method is run on new data (data 19 and 20, and any later data), where it can be confirmatory.
* **v4 changes only the success rule.**  The change was chosen after seeing the v2 and v3 results on data 21 and after a power analysis (SERA has very low power at this data size; the rate, common-case and signed-bias criteria do not).  SERA is removed from the rule but is still reported.
* Exploratory; the data are not verified as factory data and the features are not factory-certified.
* No test-fold data may be used to choose any parameter.  Nothing in this file is changed after a result has been seen; an error found later is logged in section 9 with a new hash, stating whether any result had been seen.

## 1. Common setup (identical to v1, v2 and v3)

* Outer folds: Novelty 2 style-family-component-out folds (66), `family_groups.components` on `ERP.style_id` and `ERP.style_family`, sorted component order.
* Inner folds: the same 5 greedy balanced family-component-grouped folds inside each outer training set (v1 `inner_assignment`).
* Features: source set S7, `ExploratoryPreprocessor` fitted on the fitting rows only; predictions clipped to [0, 100].
* M0: standard squared-error XGBoost, n_estimators 200, learning_rate 0.05, subsample 1, colsample_bytree 1, tree_method hist, cpu, random_state 20262019, base_score = mean of the fitting targets; max_depth {3, 5, 7} x min_child_weight {1, 5} selected by inner-CV SERA (relevance function from the inner-training targets only, median to training 90th percentile).
* Tail: realised waste above the 90th percentile of waste in the OUTER TRAINING part of the fold (primary); 85th and 95th percentiles are sensitivity analyses.  Test outcomes never set a threshold.
* Inference: paired family-component-level bootstrap, B = 2000, seed 2026, 95 percent percentile CI; one shared resample matrix; one-sided 95 percent upper bound = 95th percentile of the bootstrap distribution.

## 2. Method A (identical to v2 Method A, anchor 90)

Inside each outer training set:

1. Inner out-of-fold M0 predictions of the selected M0 setting (family-component-grouped, 5 inner folds).
2. Gate g = 75th percentile of these inner out-of-fold predictions.
3. A(p) = clip(p + delta, 0, 100) if p >= g, else p.
4. delta = the smallest value on the grid {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0} pp for which the inner out-of-fold under-prediction rate of the TRAINING tail rows (tail = training waste above the training 90th percentile) is at most 0.8 times its value at delta = 0; if none reaches this, 2.0 is used and "target not reached" is recorded.
5. Test predictions of the outer fold: the final M0 predictions adjusted by the same g and delta.  The test fold is never used to choose delta or the gate.

The v2 variant A_p (delta per threshold) and Method B are not part of v4.  The same delta (selected with the 90th-percentile tail) is applied for the 85th and 95th percentile sensitivity analyses.

## 3. Success rule (new, pooled over folds, 90th-percentile tail, A versus M0, family-bootstrap)

All three must hold:

1. **Under-prediction rate:** the relative change of the tail under-prediction rate is at most -0.20 (point estimate) AND the upper end of its 95 percent CI is below 0.
2. **Common cases:** the one-sided 95 percent upper bound of the increase in common-case MAE (A - M0) is at most 0.25 pp.
3. **Tail bias:** the paired difference in the tail signed error (prediction minus truth, A - M0) has a 95 percent CI whose lower end is above 0 (the systematic under-prediction in the tail is reduced).  The pooled tail signed error of A is reported next to that of M0 so that over-correction (a mean tail error above 0) can be seen.

SERA and tail MAE are reported with CIs but are NOT part of the rule.  The same three conditions are also evaluated for the 85th and 95th percentile thresholds as a sensitivity analysis (descriptive, not the rule).

## 4. Metrics (per fold and pooled; M0 and A, thresholds 85/90/95)

Tail MAE, tail signed error, tail under-prediction rate, severe under-prediction (miss larger than 5 pp), SERA, upper-tail 90 percent interval coverage (the M0 cross-conformal half-width q around the prediction), common-case MAE, overall MAE, tail cases per fold, share of test rows shifted.

## 5. Required report content

The verdict at the 90th percentile and the sensitivity verdicts; pooled metrics; paired differences with CIs; chosen delta and gate per fold (with whether the 20 percent target was reached); the family breakdown (largest family `FAM|KNIT_BALLOON_COAT` versus others; point estimates); a side-by-side table with v1 (M0, M1, M2), v2 A, v3 A and v4 A; per-fold tail counts; all outcomes in either direction; the reproducibility check against the stored v1 M0 and v2 A predictions; and the statement that data 21 is the development dataset and that the v4 pass or fail on it carries no independent weight.  After writing the report the work stops; data 19 and 20 are not run.

## 6. Interpretation choices (fixed here, before any result)

1. "Relative change of the rate" = (rate of A minus rate of M0) divided by the rate of M0; its CI is the paired bootstrap percentile CI of that ratio.
2. The signed error is prediction minus truth (negative = under-prediction); "reduced bias" = a positive difference A - M0.
3. Predictions are clipped to [0, 100] after the shift.
4. Components with no tail rows give undefined per-fold ratios; pooled metrics use sums.

## 7. Power note (written before the run)

A simulation on the v2 results estimated, for the v2 effect size, a power of about 0.80 at 66 families and about 0.94 at 150 families (about 1,900 tail lays) for rules 1 and 2 together, near 1.00 for the rate CI and the signed-bias CI at 66 families, and 0.15 (66 families) to 0.51 (300 families) for the SERA criterion.  That analysis motivated dropping SERA from the rule.

## 8. Limitations

New_data_21 is the development dataset and the method was already seen under v2.  The data partly overlap with data 19, provenance is not verified, the tail is concentrated in a few families and many folds have no tail cases.  The rule was changed after seeing results.  Not factory-validated.

## 9. Amendment log

(none at the time of locking)
