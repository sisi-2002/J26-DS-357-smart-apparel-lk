# Novelty 2 protocol: Style Novelty Conditioned Prediction Reliability (proposal 3.5.2), data 19

Locked 2026-12-21, BEFORE any Novelty-2 result was computed (only a smoke test that prints no performance numbers, and a synthetic-data
self-test of the analysis code, were run).  The Novelty-1 protocol (runs/PROTOCOL_data18.md, PROTOCOL_data19.md: C1-C3, Holm, D12/D13) is NOT changed.
File hashes are in `runs/novelty2_lock.json`; the main script refuses to start if any locked file differs.  Run exactly once.

## 0. Data and model (frozen)
- `new data 19`, unchanged (4000 lays, 257 styles, 2604 markers).  No data file is modified.  Waste (the outcome) is never used to build novelty.
- Model: the locked global XGBoost of Novelty 1 (original 06H code, `fit_task`): arm **S6 (CAD+OPS)**, hyper-parameter **setting 1** (n_estimators 100, max_depth 5, learning_rate 0.05), seed 20262019.
  Why S6/setting 1: they are the most frequent locked global choices in Novelty 1 on data 19 (XGBoost setting 1 in 25/25 folds; S6 in 17/25, S7 in 8/25).  Chosen from Novelty-1 selections, not from any Novelty-2 result.
- Target: `OPS.actual_waste_pct` (pp).  Predictions clipped to [0, 100] (original code).

## 1. Style vector
- Per style: mean over the style's markers (each distinct marker once) of the CAD descriptors; missing marker values are skipped.
- **Descriptors used (9)**: pattern_piece_count, total_piece_area_cm2, total_piece_perimeter_cm, largest_piece_area_cm2, smallest_piece_area_cm2, mean_piece_compactness, mean_piece_concavity, perimeter_to_area_ratio, fabric_width_cm.
- **Not usable (data-forced, deviation from the request's list of 11)**: `piece_spacing_mm` is missing for 100% of styles; `distinct_piece_types` is missing for 19% of styles.  Rule: a descriptor is used only if at least 90% of styles have a value.
- Within each training fold: missing style values are imputed with the training-style median, then standardised (training mean / sd).  `mean_piece_concavity` keeps the raw column (a sign flip does not change any distance).

## 2. Novelty distance
- **Primary**: PCA fitted on the training-fold standardised style vectors, keeping the fewest components with cumulative variance >= 90% (at least 2); distance of a held-out style to the training styles in that PCA space (Euclidean); novelty = **median of the 5 smallest distances**.
- **Sensitivity**: robust Mahalanobis distance (sklearn MinCovDet, random_state 0, fitted in the same PCA space on training styles; square root of the squared distance).
- Because leave-one-family-out removes few styles, training spaces are almost identical across folds, so the raw distance is comparable across folds (no further normalisation).

## 3. Validation
- **Leave-one-family-component-out**: groups = connected components of the style - style_family graph (`runs/family_groups.py`; `style_family` is stored per order and 12 styles carry more than one label, so components guarantee no style/family is ever split).  ERP file: 70 families; 68 occur in lays; 66 components.
- Every fold: one component (all its styles and lays) is the test set, the rest is training.  Novelty is computed against the training styles of that fold.

## 4. Prediction intervals
- Method: **90% cross-conformal (absolute residual)**.  Inside each training fold, a 5-fold family-component-grouped CV (deterministic greedy balanced assignment) gives out-of-fold residuals for all training lays; q = the ceil((n+1)*0.90)-th smallest |residual|; final model refit on the whole training fold; interval = prediction +/- q.
- Why: distribution-free, uses the locked point model unchanged (quantile regression would need a different model/settings), and the residuals are themselves family-novel, so coverage is calibrated for a *typical* new family; any drop with novelty is miscalibration, which is exactly the object of study.
- Consequence (stated up front): interval width is constant within a fold (q differs only a little between folds), so width does not adapt to novelty.

## 5. Bins and primary outputs
- 5 **quantile bins of held-out style novelty (quintiles over the 257 styles)**.  Per bin: styles, lays, MAE, signed error (prediction - actual; positive = over-prediction), empirical coverage, mean interval width, with style-grouped bootstrap 95% CI (stratified within bin, 4000 resamples, seed 2026).
- Sensitivity CI: bootstrap over family components (whole components resampled, bins fixed).

## 6. CONFIRMATORY part (fixed here)
- Primary novelty = kNN distance (section 2), primary interval = section 4, bins = section 5.
- **H1**: MAE(bin 5) - MAE(bin 1) > 0.   **H2**: coverage(bin 5) - coverage(bin 1) < 0.
- Two-sided bootstrap p-values (p = min(1, 2*(min(#<=0, #>=0)+1)/(B+1))), **Holm over these 2**, alpha 0.05.  "Confirmed" = Holm p < 0.05 and the sign as stated.
- Also reported (descriptive, confirmatory bins table): overall MAE, coverage vs the 0.90 target, mean width.

## 7. EXPLORATORY part (uncorrected)
- Mahalanobis bins; Spearman correlation novelty vs style MAE / coverage; the smoother; the warning-boundary search; family-component bootstrap CIs.
- **Smoother (GAM substitute; pygam/statsmodels are not installed)**: cubic B-spline basis (5 quantile knots) + ridge (|error|) / logistic (coverage) regression of lay-level outcomes on style novelty (style-level weighted fit, identical to the lay-level fit); penalty chosen by 5-fold style-grouped CV from {0.001..10} / C in {0.1..100}; 25-point grid between the 2nd and 98th percentile of style novelty; style-grouped bootstrap bands (1000 refits).  Shape checks: share of bootstrap curves that are monotone, linear fit inside the band, repeated 10-fold CV RMSE of linear vs spline.
- **Warning boundary (rule fixed before running)**: coverage target 0.90; error tolerance **3.0 pp** (about 1.5 x the Novelty-1 global MAE on data 19).  A stable boundary d* exists for coverage if the upper 95% band of the smoothed coverage is below 0.90 for every grid value >= d*; for error if the lower 95% band of the smoothed |error| is above 3.0 pp for every grid value >= d*; in both cases at least 10% of styles must lie beyond d*.  If no d* exists, **no threshold is created**: the continuous risk score (smoothed expected |error| and coverage at each style's novelty, `style_level.csv`) is reported instead.

## 8. POST-HOC SENSITIVITY (step 7)
- Novelty-1 C1-C3 rerun once with a style-family-grouped CV (groups = family components, one 5-fold run, seed 20261019, `runs/new_data_19_family`, locked D12/D13 and grid) and the locked `confirmatory_holm.py` (its bootstrap resamples the groups, i.e. family components); compared in `family_cv_sensitivity.md` with the locked style-grouped result (5x5 mean and rep0).  Labelled post-hoc sensitivity; the locked C1-C3 results and rules are unchanged.

## 9. Rules
- Run once; no re-run, no change of bins, interval method, thresholds, descriptors or tolerance after seeing results.
- Report: confirmatory (section 6) separate from exploratory/sensitivity (7, 8).

## 10. Limitations (to be repeated in the report)
- 257 styles, 66 family components; the novelty range is limited by the diversity of these styles; no independent data (the CAD file is byte-identical in data 15-19).
- 9 of the 11 requested descriptors; interval width does not adapt to novelty; CI from a bootstrap of a small number of styles/families (the family-component bootstrap is the more conservative one); data provenance unverified; features not factory-certified.
