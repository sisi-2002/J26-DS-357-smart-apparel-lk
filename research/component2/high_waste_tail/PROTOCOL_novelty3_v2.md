# PROTOCOL Novelty 3 v2 (new_data_21 only): gated shift on M0 (Method A) and conformal risk flag (Method B)

Status: written and locked BEFORE any v2 computation on real data.  Its SHA-256 and the SHA-256 of the script are recorded in `runs/novelty3_v2_lock.json`.
v1 (`runs/PROTOCOL_novelty3.md`, SHA-256 73239cb073cfc2d0c942b173147fef05aa6e0638a65aa7c6b63a51d8b580e273, script `runs/novelty3_tail.py`) is NOT modified; its result stands as "not confirmed" (neither M1 nor M2 met the success rule).

## 0. Scope and status of the evidence

* Dataset: `new_data_21` only.  `new_data_19` and `new_data_20` are NOT run under this protocol yet.
* **new_data_21 is the development dataset for v2.**  The idea of v2 (a calibration of M0 instead of re-weighting or a different loss) came from inspecting v1 results on this very dataset.  A pass on data 21 is therefore NOT confirmatory.
* Exploratory; the data are not verified as factory data and the features are not factory-certified.
* No test-fold data may be used to choose any parameter.  Nothing in this file is changed after a result has been seen; an error found later is logged in section 9 with a new hash, stating whether any result had been seen.

## 1. Common setup (identical to v1)

* Outer folds: Novelty 2 style-family-component-out folds (66), computed with `family_groups.components` on `ERP.style_id` and `ERP.style_family`; sorted component order.
* Inner folds (selection of M0 settings and all calibration steps): the same 5 greedy balanced family-component-grouped folds inside each outer training set, built by the v1 `inner_assignment` rule.
* Features: source set S7, `ExploratoryPreprocessor` fitted on the fitting rows only; predictions clipped to [0, 100].
* M0: standard squared-error XGBoost, n_estimators 200, learning_rate 0.05, subsample 1, colsample_bytree 1, tree_method hist, cpu, random_state 20262019, base_score = mean of the fitting targets.
* M0 settings: max_depth {3, 5, 7} x min_child_weight {1, 5}, selected by the same criterion as v1: inner-CV SERA (relevance function from the inner-training targets only, median to training 90th percentile).  This selection is recomputed in v2 (31 fits per outer fold) and, being deterministic, is expected to reproduce the v1 M0 predictions; the report states the maximum absolute difference to the stored v1 M0 predictions.
* Tail: realised waste above the 90th percentile of waste in the OUTER TRAINING part of the fold (primary).  85th and 95th percentiles are sensitivity analyses.  Test outcomes never set a threshold.
* Inference: paired family-component-level bootstrap, B = 2000, seed 2026, 95 percent percentile CI; one resample matrix shared by all methods and thresholds.  One-sided 95 percent upper bound = 95th percentile of the bootstrap distribution.

## 2. Method A: gated shift on M0 (no retraining)

Inside each outer training set:

1. Take the inner out-of-fold M0 predictions of the selected M0 setting (family-component-grouped, 5 inner folds).
2. Gate g = 75th percentile of these inner out-of-fold predictions.
3. For a prediction p: A(p) = clip(p + delta, 0, 100) if p >= g, else p.
4. delta = the smallest value on the grid {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0} pp for which the inner out-of-fold tail under-prediction rate (share of TRAINING tail rows, tail = training waste above the training 90th percentile, whose adjusted out-of-fold prediction is below the truth) is at most 0.8 times its value at delta = 0 (a fall of at least 20 percent relative).  If no grid value reaches this, the largest grid value (2.0) is used and "target not reached" is recorded for that fold.
5. Test predictions of the outer fold: the final M0 (fitted on the whole outer training set) predictions, adjusted by the same g and delta.

Variants reported (all of them):
* **A** (primary): delta selected with the 90th-percentile tail, applied to every threshold (as v1 uses anchor 90 for selection).
* **A_p** (sensitivity): delta selected separately with the 85th-, 90th- and 95th-percentile tail respectively and evaluated at the same threshold.  At p = 90 A and A_p are identical.

Interval for coverage of A: the M0 interval half-width q (section 3) around the adjusted prediction.

**Success rule for A (identical to v1, 90th-percentile tail, pooled over folds, M0 as comparator):**
(1) tail under-prediction rate falls by at least 20 percent relative to M0 (point estimate of the relative change <= -0.20), AND
(2) paired SERA difference A - M0 has a 95 percent CI whose upper end is below 0, AND
(3) the one-sided 95 percent upper bound of the increase in common-case MAE (A - M0) is at most 0.25 pp.

## 3. Method B: risk flag from the Novelty 2 90 percent cross-conformal upper bound

* M0 interval: the Novelty 2 / v1 cross-conformal interval, half-width q = the ceil((n+1)*0.9)-th smallest absolute inner out-of-fold residual of the selected M0 setting (constant within an outer fold).
* Flag (interval): a test row is flagged if prediction + q >= the training percentile threshold (training 90th percentile of waste primary; 85th and 95th as sensitivity).
* Baseline flag: a test row is flagged if its M0 point prediction >= tau, where tau is chosen on the inner out-of-fold data only as the smallest cut-off whose false-alarm rate (share of non-tail training rows flagged) does not exceed that of the interval flag on the same inner out-of-fold data.
* Metrics: tail recall = share of true tail rows flagged; false-alarm rate = share of non-tail rows flagged; pooled and per fold, with the paired bootstrap difference (interval minus baseline) and its 95 percent CI.
* **B is "useful" only if tail recall of the interval flag is higher than that of the baseline with the paired family-bootstrap 95 percent CI excluding 0 (lower end > 0), at equal false-alarm rate.**  Judged separately at each threshold; the 90th percentile is primary.
* Note written before any result: for a constant half-width q the interval flag (prediction + q >= t) is a point-prediction flag with cut-off t - q, so a baseline matched on the inner false-alarm rate is expected to reproduce it almost exactly.  A recall difference near 0 is therefore the expected outcome; B is nevertheless run exactly as specified.

## 4. Metrics (per fold and pooled; every method and threshold)

Tail MAE, tail signed error (prediction minus truth), tail under-prediction rate (share of tail cases with prediction below truth), severe under-prediction (miss larger than 5 pp), SERA (relevance from training targets, 90th-percentile-style ramp to the threshold being evaluated), upper-tail 90 percent interval coverage, common-case MAE (non-tail rows), overall MAE, number of tail cases per fold; for B tail recall and false-alarm rate.

## 5. Required report content

Method A and B at the 90th percentile, plus the 85th/95th sensitivity; chosen M0 setting and chosen delta per fold (with whether the 20 percent target was reached); per-fold tail counts; the family breakdown (largest family `FAM|KNIT_BALLOON_COAT` versus all other families; point estimates, no CI); a side-by-side table of v1 (M0, M1, M2, read from the existing v1 results) and v2 (M0, A); all outcomes regardless of direction; the statement that data 21 is the development dataset.  After writing the report the work stops; data 19 and 20 are not run.

## 6. Interpretation choices (fixed here, before any result)

1. Selection anchor: delta is selected with the 90th-percentile tail for A; A_p repeats the selection per threshold.
2. The gate is computed on inner out-of-fold M0 predictions and applied to the final-model predictions on the test fold.
3. Predictions are clipped to [0, 100] after the shift.
4. "Largest family" = `FAM|KNIT_BALLOON_COAT`, the held-out component with the most 90th-percentile tail lays, identified in a diagnostic of the v1 outputs on this dataset.
5. SERA uses the same relevance ramp as v1 reporting (median of the training waste to the threshold being evaluated).
6. Per-fold results for components with no tail rows are reported as undefined; pooled metrics use sums.

## 7. Files

* Script: `runs/novelty3_v2_tail.py` (SHA-256 in the lock file); outputs in `runs/new_data_21/artifacts/novelty3_v2/`.
* v1 files are only read, never written.

## 8. Limitations

New_data_21 is the development dataset; the idea followed from looking at its v1 results.  The data are partly overlapping with data 19 and the provenance is not verified.  The tail is concentrated: one family holds a large share of the tail cases and many folds have no tail cases, so intervals are wide.  The shift grid and the gate quantile (0.75) were fixed by the author, not tuned on test data, but the choice of method followed v1 inspection.  The upper bound flag (B) cannot discriminate better than the point prediction by construction (section 3).  Not factory-validated.

## 9. Amendment log

(none at the time of locking)
