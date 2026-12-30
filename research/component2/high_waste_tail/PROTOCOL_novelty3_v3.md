# PROTOCOL Novelty 3 v3 (new_data_21 only): Method A with a higher gate and a constrained delta rule

Status: written and locked BEFORE any v3 computation on real data.  Its SHA-256 and the SHA-256 of the script are recorded in `runs/novelty3_v3_lock.json`.
v1 (`runs/PROTOCOL_novelty3.md`, SHA-256 73239cb073cfc2d0c942b173147fef05aa6e0638a65aa7c6b63a51d8b580e273) and v2 (`runs/PROTOCOL_novelty3_v2.md`, SHA-256 a7ae2183e554dbec19cc68d9da4d1c39c494afe7bd6a131886e30f63688477a9) and all their scripts and outputs are NOT modified.

## 0. Scope and status of the evidence

* Dataset: `new_data_21` only.  `new_data_19` and `new_data_20` are NOT run under this protocol yet.
* **new_data_21 is the development dataset for v3.**  The two changes below were chosen after seeing the v2 results on this very dataset, so a pass here is NOT confirmatory.
* **v3 differs from v2 only in (1) the gate and (2) the delta selection rule.**  Everything else is identical to v2.
* Method B (the interval risk flag) is dropped: it is mathematically equal to the point-prediction flag, as shown in v2.
* Exploratory; the data are not verified as factory data and the features are not factory-certified.
* No test-fold data may be used to choose any parameter.  Nothing in this file is changed after a result has been seen; an error found later is logged in section 9 with a new hash, stating whether any result had been seen.

## 1. Common setup (identical to v1 and v2)

* Outer folds: Novelty 2 style-family-component-out folds (66), `family_groups.components` on `ERP.style_id` and `ERP.style_family`, sorted component order.
* Inner folds: the same 5 greedy balanced family-component-grouped folds inside each outer training set (v1 `inner_assignment`).
* Features: source set S7, `ExploratoryPreprocessor` fitted on the fitting rows only; predictions clipped to [0, 100].
* M0: standard squared-error XGBoost, n_estimators 200, learning_rate 0.05, subsample 1, colsample_bytree 1, tree_method hist, cpu, random_state 20262019, base_score = mean of the fitting targets; max_depth {3, 5, 7} x min_child_weight {1, 5} selected by inner-CV SERA (relevance function from the inner-training targets only, median to training 90th percentile), exactly as in v1 and v2.  The M0 predictions are therefore expected to reproduce v1/v2 M0; the report states the maximum absolute difference to the stored v1 M0 predictions.
* Tail: realised waste above the 90th percentile of waste in the OUTER TRAINING part of the fold (primary); 85th and 95th percentiles are sensitivity analyses.  Test outcomes never set a threshold.
* Inference: paired family-component-level bootstrap, B = 2000, seed 2026, 95 percent percentile CI; one shared resample matrix; one-sided 95 percent upper bound = 95th percentile of the bootstrap distribution.

## 2. Method A (v3)

Inside each outer training set:

1. Take the inner out-of-fold M0 predictions of the selected M0 setting (family-component-grouped, 5 inner folds).
2. **Gate g = 85th percentile of these inner out-of-fold predictions** (v2: 75th).
3. For a prediction p: A(p) = clip(p + delta, 0, 100) if p >= g, else p.
4. **delta** is chosen on the inner out-of-fold predictions of the TRAINING fold only, from the grid {0, 0.25, 0.5, ..., 4.0} pp (17 values), as the delta that **minimises the inner SERA**, with the relevance ramp from the training median to the training 90th percentile of waste (computed from the outer training targets), subject to the **inner common-case MAE increase versus delta = 0 being at most 0.20 pp**.  Inner common-case rows = training rows with waste at or below the training 90th percentile; inner common-case MAE is the mean absolute error of the adjusted inner out-of-fold prediction on those rows.  Ties in SERA: the smaller delta.  If no delta satisfies the constraint, use 0 (delta = 0 always satisfies it).
5. Test predictions of the outer fold: the final M0 predictions (fitted on the whole outer training set) adjusted by the same g and delta.  The test fold is never used to choose delta or the gate.

Interval for tail coverage: the M0 cross-conformal half-width q (the ceil((n+1)*0.9)-th smallest absolute inner out-of-fold residual of the selected setting, constant within a fold) around the adjusted prediction.

**Success rule (identical to v1 and v2, 90th-percentile tail, pooled over folds, M0 as comparator):**
(1) tail under-prediction rate falls by at least 20 percent relative to M0 (point estimate of the relative change <= -0.20), AND
(2) paired SERA difference A - M0 has a 95 percent CI whose upper end is below 0, AND
(3) the one-sided 95 percent upper bound of the increase in common-case MAE (A - M0) is at most 0.25 pp.

## 3. Metrics (per fold and pooled; M0 and v3 A, thresholds 85/90/95)

Tail MAE, tail signed error (prediction minus truth), tail under-prediction rate, severe under-prediction (miss larger than 5 pp), SERA (relevance from the training median to the threshold being evaluated), upper-tail 90 percent interval coverage, common-case MAE (non-tail rows), overall MAE, number of tail cases per fold.  Also the share of non-tail test rows (and of tail test rows) that were shifted.

## 4. Required report content

Pooled metrics at the 90th percentile plus 85/95 sensitivity; paired differences with CIs; chosen delta and gate per fold with the inner statistics; share of non-tail rows shifted; the family breakdown (largest family `FAM|KNIT_BALLOON_COAT` versus all other families; point estimates, no CI); a side-by-side table with v1 (M0, M1, M2), v2 A and v3 A; per-fold tail counts; all outcomes in either direction; the statement that data 21 is the development dataset and that v3 differs from v2 only in the gate and the delta selection rule.  After writing the report the work stops; data 19 and 20 are not run.

## 5. Interpretation choices (fixed here, before any result)

1. The delta rule is applied once per outer fold (anchor 90, as in v1 and v2) and the same delta is used for the 85th and 95th percentile sensitivity analyses (no per-threshold delta in v3).
2. The inner SERA uses all training rows' out-of-fold predictions with the training median and the training 90th percentile (not per-inner-fold ramps).
3. Predictions are clipped to [0, 100] after the shift.
4. "Largest family" = `FAM|KNIT_BALLOON_COAT` (as in v2).
5. Components with no tail rows give undefined per-fold ratios; pooled metrics use sums.

## 6. Files

Script `runs/novelty3_v3_tail.py` (SHA-256 in the lock file); outputs in `runs/new_data_21/artifacts/novelty3_v3/`.  v1 and v2 outputs are only read.

## 7. Power note (written before the run)

A simulation on the v2 results (not a promise) suggested that the SERA criterion has low power at data 21 size (about 18 percent if the effect equals the v2 estimate).  A fail of rule (2) on data 21 can therefore also reflect sample size.

## 8. Limitations

New_data_21 is the development dataset, the changes followed the v2 results on it.  The data partly overlap with data 19, provenance is not verified, the tail is concentrated in a few families and many folds have no tail cases, so intervals are wide.  The delta grid, the gate quantile and the 0.20 pp constraint were fixed by the author.  Not factory-validated.

## 9. Amendment log

(none at the time of locking)
