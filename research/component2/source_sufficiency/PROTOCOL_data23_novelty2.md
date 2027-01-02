# Protocol: Novelty 2 (style novelty conditioned prediction reliability) on data 23 -- EXPLORATORY, new dataset variant

Label: exploratory, new dataset variant; not comparable to the Data 19/20/21 tables. Development evidence only (not an independent hold-out, not factory data).
Locked BEFORE any Novelty-2 result on data 23 was computed. Only a smoke test was run (3 folds with real fits; it printed no performance numbers; the analysis code was exercised on a synthetic table). Run exactly once.

## 1. What is identical to the locked Novelty 2 protocol (runs/PROTOCOL_novelty2.md, hash in the lock file)
Everything in sections 1-7 of PROTOCOL_novelty2.md: the 9 style descriptors and the availability rule (>= 90% of styles; the script asserts the same 9 descriptors are usable on data 23), style vector, imputation and standardisation inside each fold, novelty = median of the 5 smallest PCA-space distances (90% variance), robust-Mahalanobis sensitivity, leave-one-family-component-out, 90% cross-conformal interval (inner 5-fold family-component-grouped OOF residuals), 5 quantile bins of style novelty, confirmatory H1 (MAE bin 5 - bin 1 > 0) and H2 (coverage bin 5 - bin 1 < 0) with style-grouped bootstrap (4000, seed 2026) and Holm over these 2 at alpha 0.05, the exploratory smoother, warning-boundary rule (coverage target 0.90, error tolerance 3.0 pp, >= 10% of styles beyond d*) and continuous risk score. The post-hoc step of section 8 of that protocol (Novelty-1 family-CV rerun) is not part of this run.

## 2. What differs (only these points)
- Data: runs/new_data_23_family (hashes in the lock file); 116 family components, 805 styles. Components are computed by the locked function of the full v2 run (run_full_v2_data23.components).
- Model: the Global XGBoost of the locked Novelty 1 v2 full run on data 23, taken from its Global-selection frequencies (not from any Novelty-2 result): XGBoost in every fold; arm S6 (CAD+OPS) in 9/15 and S7 in 6/15 folds, so S6 (as in Novelty 2 on data 19-21); setting 1 in 15/15 folds. Setting 1 = second entry of the XGBoost grid of that run: n_estimators 200, max_depth 7, learning_rate 0.05. Features = the 98-feature set of the full v2 run restricted to S6 (CAD + OPS). The seed stays 20262019. Data 19-21 used 100 trees, depth 5; this difference is deliberate (data 23 has its own Novelty-1 selection).
- Target: OPS.actual_waste_pct (pp), predictions clipped to [0, 100] (original code). Novelty uses CAD descriptors only; the target is never used to build novelty.

## 3. Rules
Run once; no re-run, no change of bins, interval method, thresholds, descriptors, tolerance or settings after seeing results. All outcomes are reported in either direction, confirmatory (section 6 of the base protocol) separate from exploratory. If an error is found, it is logged as an amendment with a new hash and the statement whether any result had been seen. No data file, no locked file and no earlier result is modified. No git add/commit/push.

## 4. Limitations (repeated in the report)
- Single dataset variant: 805 styles, 116 components; the novelty range is limited by the diversity of these styles; the CAD file is identical to data 22 and data 21/22/23 come from one source, so there is no independent data.
- Data 23's HIGH-band waste values differ on purpose from data 22; 222 MEDIUM-band lays (band by the pipeline's definition) belong to the generator's HIGH band. Novelty (CAD only) is unaffected, MAE and coverage are not.
- 9 of the 11 requested descriptors; interval width does not adapt to novelty (one q per fold); CI from a bootstrap of styles (the family-component bootstrap is the more conservative one and is also reported).
- Data provenance unverified, features not factory-certified in writing (verbal factory confirmation only).