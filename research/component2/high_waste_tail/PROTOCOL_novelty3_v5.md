# Novelty 3 v5: gated hybrid (tail accuracy), data 21

Status: written and hashed BEFORE the script is run. No change after any result is seen. An error found later is logged as an amendment (section 9) with a new hash, stating whether any result had been seen. The script is run once.

## 0. Why v5, and what it is
- v1 (M0/M1/M2, SERA selection): M1 and M2 cut SERA a lot (-14863, -16345, CI excluding 0) but raised common-case MAE by 0.65 and 0.83 pp (upper bounds 0.94, 1.03 > 0.25), and barely moved the tail under-prediction rate (-4.8%, +4.1%).
- v2/v4 (method A, M0 + gated shift): cut the tail under-prediction rate by 23.1% at a common-MAE cost of 0.06 pp, but SERA and tail MAE CIs include 0.
- v5 combines the two ideas without refitting anything: above a gate use the tail-weighted model, below it keep M0, and add the fold's v4 delta above the gate. Gate and delta are the v4 training-only quantities of each fold (75th percentile of inner out-of-fold M0 predictions; delta chosen on inner out-of-fold predictions). No test row is used to set any of them.
- Honest status: the idea was formed after seeing the v1, v2 and v4 results on data 21. Data 21 is therefore the development dataset for v5 and a pass here is NOT confirmatory. Confirmation would need data 19 and 20 (not run).
- The primary arm (H3) was named before any hybrid result was computed. The reason for the choice: M1 had the larger tail effect than M2 in v1, and the delta targets the under-prediction rate that M1 alone barely moved.

## 1. Inputs (all locked, read only, nothing refitted)
- v4 lay-level file `new_data_21/artifacts/novelty3_v4/lay_level.csv`: idx, component, gate, delta, pred_M0, pred_A, thr85/90/95, q50, y.
- v1 fold files `new_data_21/artifacts/novelty3_newgrid/folds/fold_*.json`: per test row pred M0, M1, M2 (M1 = DenseWeight, M2 = asymmetric loss, settings chosen by the v1 inner grouped CV).
- Check: v1 M0 and v4 M0 predictions must agree (max abs difference reported).

## 2. Arms (all clipped to [0, 100]; a row is "gated" when its M0 prediction >= its fold gate)
- M0, A (v4), M1, M2 (v1 full predictions), for reference.
- H1: gated rows use M1, others M0.
- H2: gated rows use M2, others M0.
- **H3 (primary): gated rows use M1 + delta, others M0.**
- H4: gated rows use M2 + delta, others M0.

## 3. Metrics (pooled over the 66 folds, p90 primary, p85 and p95 sensitivity)
Tail = y > training percentile of that fold (thr values stored). Tail MAE, tail signed error (pred - y), under-prediction rate, severe under-prediction (miss > 5 pp), SERA (relevance ramp from training median q50 to threshold), common-case MAE, overall MAE, share of rows gated, share of tail and non-tail rows gated.

## 4. Inference
Paired family-component bootstrap, B = 2000, seed 2026, 95% percentile CI (same resampling counts as v4). Every arm is compared with M0 on the same rows.

## 5. Success rule (primary arm H3, p90 pooled, versus M0): the original Novelty 3 aim
1. Tail under-prediction rate falls by at least 20% relative, and the CI upper bound of the relative change is < 0.
2. Paired SERA improves: the CI of (SERA H3 - SERA M0) lies below 0.
3. One-sided 95% upper bound of the common-case MAE increase <= 0.25 pp.
MEETS = 1 and 2 and 3. Also reported, not part of the rule: the v4 rule 3 (tail signed-error change, CI lower > 0), tail MAE change. The other arms are exploratory; none is substituted for H3 if H3 fails. p85 and p95 are descriptive.

## 6. Report content
Pooled metrics for all arms and thresholds; paired differences with CIs; the verdict for H3 and the exploratory arms; share of rows gated; family breakdown (largest family versus the rest); side-by-side with M0, A, M1, M2; tail cases per fold (unchanged from v4); run time. Results reported in either direction.

## 7. Limitations (stated in the report)
66 families; 36% of p90 tail lays in one family; no independent data; the method was designed after seeing results on the same data; M1/M2 grids at an edge (M2 c = 4 in every fold); data source not factory-certified; the delta was chosen for M0 and is applied to M1/M2 without recalibration.

## 9. Amendment log
None.
