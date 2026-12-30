# Protocol: data 21 (family-grouped run), HIGH-band accuracy ideas -- POST-HOC / EXPLORATORY

Locked before any number of this analysis was computed. Written 2026-12-29.

## 0. Status
- Post-hoc and exploratory. The ideas were chosen after seeing results on data 21 (HIGH band has the largest error). A favourable result is optimistic and is NOT confirmatory evidence.
- Nothing locked is changed (PROTOCOL_data21_family.md, its lock, its results). New files only. The outer folds are the locked family-grouped folds (repeats 0-4, folds 1-5): test lays = test_indices stored in runs/new_data_21_family/artifacts/rep{r}/outer_{f}.json; training lays = all other lays.
- Run ONCE. All results reported whatever the direction. No setting, rule or comparison is changed after a result is seen (an error would be logged as an amendment with a new hash).

## 1. Scope
HIGH band only: held-out lays whose band (assigned in that repeat's outer training fold, stored in outer_f.json) is HIGH. All models below are trained on ALL training lays (global models, source set S7 = CAD+ERP+OPS), as the locked Global models are.

## 2. Candidates (fixed)
- GlobalFixed: stored locked comparator prediction (reference).
- XGB_S7: stored GLOBAL/XGBoost/S7 (idea 1: use all sources in HIGH).
- ENS3: mean of stored GLOBAL/XGBoost/S7, GLOBAL/RandomForest/S7, GLOBAL/ElasticNet/S7 (idea 4, ensemble); ENS2: mean of the XGBoost and RandomForest S7 predictions only.
- RAW_refit and LOG_refit (idea 5, target transform): XGBoost S7 refitted with the original code path (exploratory_runtime.fit_task, same preprocessing, same feature gate, same fixed XGBoost options), grid setting 1 (max_depth 5, the setting chosen most often for the locked Global XGBoost), seed 20261019 + fold - 1, phase OUTER_RESEARCH, forbidden indices = the fold's test lays. RAW_refit trains on the raw waste %; LOG_refit trains on log1p(waste %) and its predictions are back-transformed with expm1 and clipped to [0,100]. RAW_refit is the matched control that changes only the target transform. No tuning, no inner selection for these two.
- Context only: JointSpecialist and GLOBAL/XGBoost/S6 (stored).

## 3. Metrics
Per repeat on HIGH lays: MAE, R^2 = 1 - SSE/SST (SST around the pooled mean of held-out y), mean signed error (prediction - truth). Mean over the 5 repeats.

## 4. Comparisons and inference
MAE difference (first minus second; positive = the second model has lower MAE), mean over repeats; 95% CI by family bootstrap, 4000 resamples, seed 2026, one shared family resample (bootstrap value = mean over repeats), percentile interval.
Primary (one per idea; Holm over these 3): P1 GlobalFixed - XGB_S7; P2 XGB_S7 - ENS3; P4 RAW_refit - LOG_refit.
Descriptive (no correction): P3 XGB_S7 - ENS2; P5 GlobalFixed - ENS3; P6 GlobalFixed - LOG_refit; P7 JointSpecialist - XGB_S7; P8 JointSpecialist - ENS3; P9 XGB_S7 - RAW_refit (how close the refit is to the stored model).

## 5. Reporting rule
A difference is called "improvement" only if its 95% CI excludes 0 in the favourable direction; otherwise "not established". Results are labelled post-hoc. Positive lower-MAE findings are not combined or cherry-picked across candidates.

## 6. Limitations
Same data that motivated the ideas; 68 families (about 65 with HIGH lays); 5 repeats share lays; features not factory-certified (pre-cut timing unverified); the stored S7 models used the setting chosen by the locked inner CV, the refits use setting 1 fixed; environment differs from the original run; 14.4% of test lays share a style with training lays.

## 9. Amendment log
None.
