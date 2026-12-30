# Novelty 2 ROBUSTNESS analyses (data 19): POST-HOC / SENSITIVITY

Requested by the user AFTER the locked Novelty-2 results and the first extra batch were seen: every analysis here is **post-hoc**.  The locked Novelty-2 files
(runs/PROTOCOL_novelty2.md, runs/novelty2_lock.json, runs/new_data_19/artifacts/novelty2/*) and the first extra batch (PROTOCOL_novelty2_extra.md, artifacts/novelty2_extra/*) are NOT modified;
they are only read.  New files only (artifacts/novelty2_robustness/, artifacts/novelty2_repro_env2/).  All methods are reported; nothing is selected.
**The main result stays XGBoost S6, setting 1.**  Other models/arms are robustness checks only (no "best" is chosen).  Written 2026-12-22 before any robustness fit was computed.

## 1. Novelty stability (no refit: errors/coverage of the locked XGBoost-S6 LOFO run are reused; only the novelty score changes)
Variants of the style novelty (always computed per leave-one-family-component-out fold against the training styles, as in the locked run):
- reference: k=5, PCA variance 90%, marker mean (must equal the locked `nov_knn`; checked);  k=3 and k=10 (PCA 90%);  PCA 80% and 95% (k=5);
- **aug_erp_ops**: 9 CAD descriptors + 8 numeric ERP/OPS style descriptors (style mean over its lays: ERP.order_quantity_pcs, ERP.primary_fabric_gsm, ERP.planned_consumption_yds_per_garment, ERP.size_count, ERP.primary_fabric_width_cm, OPS.end_allowance_cm, OPS.planned_splice_count, OPS.approved_defect_allowance_pct) + one-hot of the style's most frequent `ERP.primary_fabric_composition` (fabric type; 0/1, appended after the numeric columns are standardised); missing numeric values -> training-fold median; k=5, PCA 90%.  Columns with <90% style availability are not used.
- the locked robust-Mahalanobis novelty (reference).
For every variant and both weightings (style-level unweighted; lay-level weighted by lays): Spearman rank correlation of style novelty with style MAE and with style coverage (weighted Pearson on the ranks of the original data), family-component bootstrap 95% CI and two-sided bootstrap p (4000 resamples, seed 2026), style-bootstrap CI alongside.  Plus the matrix of Spearman correlations between the variants' style novelty rankings (257 styles).

## 2. Marker weighting (style vector construction; same outputs as item 1)
(a) mean over the style's distinct markers (reference), (b) median over markers, (c) mean weighted by the number of lays that use each marker ("marker usage").  k=5, PCA 90%.

## 3. Adaptive intervals (XGBoost S6, same fits/OOF residuals as the locked run, recomputed)
Novelty-normalised cross-conformal: inside each training fold the OOF absolute residuals r_i (5 family-component-grouped inner folds, as locked) are modelled as sigma(n) = max(0.25*mean(r), a + b*n) with (a,b) by OLS of r on the INNER novelty n (kNN k=5, PCA 90% of the lay's style against the styles of the other inner folds); scores s_i = r_i / sigma(n_i); q* = the ceil((n+1)*0.90)-th smallest score; test interval = prediction +/- q* * sigma(n_test), n_test = the locked held-out style novelty.  Coverage, mean width, MAE by the locked novelty quintiles (stratified style bootstrap CI, 4000), Spearman of novelty with width and with coverage; side by side with the standard (constant-width) interval.  Quantile-regression intervals are not run.

## 4. Other models / source sets (robustness only; fixed a priori, not tuned)
XGBoost S7 (setting 1), RandomForest S6 (setting 1: max_depth None, min_samples_leaf 5), ElasticNet S6 (setting 1: alpha 0.1, l1_ratio 0.5) plus the XGBoost S6 replica; same LOFO folds, same 90% cross-conformal recipe, same primary (kNN) novelty.  Per model: MAE, coverage, Spearman novelty vs MAE/coverage (CI, p, both weightings), quintile bins (MAE, coverage, CI) and bin 5 - bin 1.

## 5. Warning-threshold sensitivity (locked XGBoost-S6 results; smoother and rule exactly as locked)
Error limit 2.5, 3.0, 3.5 pp (boundary: lower 95% band of smoothed |error| above the limit for all novelty >= d*) and coverage limit 0.85, 0.90, 0.95 (upper 95% band of smoothed coverage below the limit for all novelty >= d*); at least 10% of styles beyond d*.  Report d* (or none), the point-curve first crossing and the share of styles beyond it.

## 6. Outliers
Novelty transformed by natural log, and winsorised at the 99th percentile of style novelty (plus the untransformed reference): linear MAE slope and logistic coverage slope (family CI, p; style CI), both weightings.

## 7. Multiplicity
Holm-adjusted p-values for every family-bootstrap p-value produced in this batch (items 1, 2, 4, 6) and, separately, over this batch together with the first extra batch (`novelty2_extra`): columns raw p, Holm within analysis group, Holm over this batch, Holm over both batches.

## 8. Reproducibility
- The locked Novelty-2 main script is executed once more, unmodified except that its output folder is `artifacts/novelty2_repro_env2` (runner `novelty2_repro_run.py`), in the CURRENT Python environment (Python 3.11.9 embeddable + site-packages); its lay-level output (prediction, q, novelty, errors), bins, H1/H2 and warning-boundary files are compared with the locked ones (maximum absolute differences).
- SHA-256 of the three original Excel files are written to `runs/DATA19_excel_sha256.json`, labelled as computed on 2026-12-22 AFTER the data-19 results (not a pre-lock).

## Rules and limits
All of this is post-hoc/exploratory: results are reported in full, Holm is shown, but no claim is promoted to confirmatory.  Limits as before: 257 styles, 66 family components, the same CAD file for data 15-19, unverified provenance, fixed (not tuned) RF/EN settings.
