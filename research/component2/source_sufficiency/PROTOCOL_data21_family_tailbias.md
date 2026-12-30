# Protocol: data 21 (family-grouped run), HIGH-band tail-bias correction -- POST-HOC / EXPLORATORY

Locked before any number of this analysis was computed. Written 2026-12-29.

## 0. Status
- Post-hoc and exploratory: the problem (under-prediction of high-waste lays) was seen in earlier results on data 21. A favourable result is optimistic, NOT confirmatory.
- Read-only: no model is refitted. It uses (a) the stored held-out predictions of the finished family-grouped run (runs/new_data_21_family/artifacts/rep{r}/outer_{f}.json) and (b) the stored INNER out-of-fold predictions of the same run (inner_oof_outer_{f}.json), which exist only for training lays of each outer fold. No locked file is changed; new files only. Run ONCE; everything reported; nothing changed after seeing a result (errors would be logged as an amendment with a new hash).

## 1. Base model and scope
Base = XGBoost, source set S7 (CAD+ERP+OPS), grid setting 1 (stored held-out key GLOBAL/XGBoost/S7; verified earlier to equal a refit with setting 1). Scope = HIGH band: held-out lays whose band (outer_f.json) is HIGH, evaluated per repeat (0-4) and outer fold (1-5). Calibration data for a fold = the inner OOF records with approach GLOBAL, model XGBoost, source_set S7, setting 1, band HIGH, scope_supported true (one prediction per HIGH training lay, true waste from the data). The held-out fold is never used to fit anything.

## 2. Correction methods (fixed; each fitted per outer fold on its calibration data only; outputs clipped to [0,100])
- B0: no correction (stored XGB S7).
- B1 linear stretch: y = a + b*p by ordinary least squares on calibration (p = inner OOF prediction).
- B2 isotonic: sklearn IsotonicRegression(increasing=True, out_of_bounds='clip') fitted on calibration (p, y).
- B3 gated shift: gate g = 75th percentile of calibration predictions; held-out lays with prediction >= g get + delta; delta in {0, 0.25, ..., 4.0} pp chosen on calibration only as the delta that minimises the calibration tail MAE (tail = calibration true waste above the 90th percentile of calibration true waste) subject to the calibration non-tail MAE rising by at most 0.20 pp relative to delta = 0 (delta = 0 always qualifies).

## 3. Tail and metrics
Tail (primary) = held-out HIGH lays whose true waste exceeds the 90th percentile of the calibration true waste of that fold (training HIGH lays); sensitivity: 75th percentile. Per method, pooled per repeat then averaged over the 5 repeats: tail MAE, tail mean signed error (prediction - truth), tail under-prediction rate (share with prediction < truth), non-tail MAE, HIGH MAE, HIGH mean signed error; tail lays per repeat.

## 4. Inference
Paired family bootstrap (4000 resamples, seed 2026, one shared resample, percentile CI; bootstrap value = mean over repeats) for Bk vs B0 (k = 1,2,3): tail MAE (B0 - Bk, positive = better), |tail signed error| (|B0| - |Bk|, positive = better), tail under-rate relative change, non-tail MAE increase (Bk - B0) with one-sided 95% upper bound (95th percentile), HIGH MAE (B0 - Bk).

## 5. Success rule (primary tail = 90th percentile; decided separately for B1, B2, B3)
(a) |tail signed error| decreases and its 95% CI excludes 0, AND (b) tail MAE improves and its 95% CI excludes 0, AND (c) the one-sided 95% upper bound of the non-tail MAE increase is at most 0.25 pp. Report results that do not meet the rule plainly; no retuning; no method dropped from the report.

## 6. Limitations
Same data that motivated the idea; about 65 families have HIGH lays; 5 repeats share lays; the inner OOF predictions come from the locked run's inner CV (family-grouped); features not factory-certified; environment differs from the original run.

## 9. Amendment log
None.
