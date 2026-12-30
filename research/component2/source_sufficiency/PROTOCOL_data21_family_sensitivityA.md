# Protocol: data 21 (family-grouped run), set-A sensitivity checks -- POST-HOC / SENSITIVITY

Locked before any number of this analysis was computed. Written 2026-12-29.

## 0. Status
- Read-only: uses ONLY the stored held-out predictions of the finished family-grouped run (runs/new_data_21_family/artifacts/rep0..rep4/outer_*.json). No refit. No locked file (PROTOCOL_data21_family.md, its lock, the original or family results) is changed.
- Purpose: probe weaknesses of the locked Novelty 1 result (C1-C3). They do not replace the locked result. Run ONCE; all rows reported whatever the direction; nothing is changed after seeing a result (an error would be logged as an amendment with a new hash).

## 1. Contrasts re-evaluated
C1 = MEDIUM band, MAE(GLOBAL/XGBoost/S2) - MAE(GLOBAL/XGBoost/S6); C2 = HIGH band, same; C3 = HIGH band, MAE(S2) - MAE(GLOBAL/XGBoost/S4). Absolute error in pp. Per repeat the pooled MAE over the lays kept in that repeat; estimate = mean over the 5 repeats. Band of a lay = the band assigned in that repeat's outer training fold (as in the locked analysis). Positive = the extra source reduces MAE.

## 2. Checks (all fixed now)
- S0 reference: all lays (must reproduce the locked C1-C3 numbers).
- S1 baseline and R^2 (no contrast): for GlobalFixed, GLOBAL/XGBoost S2/S4/S6/S7 and JointSpecialist, overall and per band: MAE; R^2 = 1 - SSE/SST with SST around the pooled mean of the held-out y of that repeat; and a median baseline = predicting the median of y of the lays outside the test fold (training lays) for every test lay of that fold; skill = 1 - MAE/MAE_baseline. Mean over the 5 repeats.
- S2 shared-style exclusion: drop, per repeat and fold, the test lays whose style_id also occurs among the training lays of that fold (the 14.4% of lays reported in residual_style_sharing.csv); recompute C1-C3 on the remaining lays.
- S3 leave-one-family-out: for each of the 68 families, drop that family and recompute C1-C3 (point estimates only). Report the minimum and maximum over families, the family giving the minimum, and the number of families for which the estimate stays > 0.
- S4 outliers: drop lays with actual waste above the 99th percentile of all 7568 lays; and separately above the 95th percentile; recompute C1-C3. (Thresholds depend on the outcome; this is descriptive sensitivity, not a model-selection step.)
- S5 plot-file lays: keep only lays whose CAD.marker_file_ref is present (about 443 lays, independently reproducible geometry); recompute C1-C3.

## 3. Inference
For S0, S2, S4, S5: 95% CI by family bootstrap, 4000 resamples, seed 2026, one shared family resample for all repeats and contrasts (same as the locked analysis; bootstrap value = mean over repeats on that resample), percentile interval; no multiplicity correction (descriptive). S3 has no CI. A bootstrap draw with zero lays in the band is skipped for that contrast.

## 4. Reporting rule
Report every row. A contrast is called "stable" in a check only if its estimate is > 0 and its 95% CI excludes 0 (S0, S2, S4, S5); otherwise "not established in this subset". Small subsets (S5) are expected to have wide CIs; this is reported, not corrected.

## 5. Limitations
Same data as the locked run (68 families, 5 repeats share lays, partial overlap with data 19, not factory-certified); S4 thresholds use outcomes; S2 removes lays after the fact and changes the set of lays evaluated; no refit means the models still saw those lays in training.

## 9. Amendment log
None.
