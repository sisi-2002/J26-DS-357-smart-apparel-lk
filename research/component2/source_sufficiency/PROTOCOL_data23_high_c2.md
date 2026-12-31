# Protocol: Novelty 1 v2, band HIGH, contrast C2 only, on data 23 -- EXPLORATORY detection run

Status: written and hash-locked BEFORE any model is run (`runs/data23_high_c2_lock.json`, own lock file). The analysis is started only after the researcher says "run", once. After the lock nothing may change; a mistake is logged as an amendment with a new hash, stating whether any result had been seen.

## 1. Label
**Exploratory, new dataset variant, detection run; not comparable to the Data 21/22 tables.**
Data 23 is a separate exploratory dataset variant in which the realised waste values of the HIGH complexity band differ on purpose. It is NOT a corrected version of Data 22 (per the researcher). Development evidence only: not an independent hold-out and not factory data.

## 2. Question
Is the C2 gain of Novelty 1 v2 (band HIGH: adding the OPS source to CAD lowers the MAE) detectable on data 23?

## 3. Data
The three Excel files in `runs/new_data_23_family/` (SHA-256 in the lock file; 12,986 lays, 991 orders, 805 styles, 118 families, 116 family components). Loader `newdata_inputs.py` (data 22 loader, only a comment line changed): eligible lays 12,986, audit errors 0, type nonconformances 0.
Read-only fact check against data 22 (lay file with the four constant OPS columns): the target `actual_waste_pct` differs in 3,286 lays. Per band (CAD complexity tertiles of the pipeline, repeat 0): HIGH 3,064 of 4,363 lays (70.2 %), MEDIUM 222 of 4,317 (5.1 %), LOW 0.
**Fact kept as a limitation:** the 222 MEDIUM-band lays are lays that this pipeline's band definition assigns to MEDIUM, although the dataset change was applied to the generator's HIGH band. This is a limitation of the band definition (the band of a lay is computed from the training markers of each fold; lays near the HIGH/MEDIUM boundary can fall on either side), not an error. It is not corrected.

## 4. Exactly as in the locked Novelty 1 v2 (data 22 run)
- 98 features (120 candidates minus the 21 fixed removals minus `OPS.approved_defect_allowance_pct`; allowance kept in ERP only). No extra column.
- Source sets: S2 = CAD (43 features), S6 = CAD + OPS (48 features).
- Model XGBoost, trees 200, learning rate 0.05, depth 5, min_child_weight 1 (setting T200d5m1); no tuning.
- Folds grouped by family component (families linked through shared style_id), 5 outer folds, 5 repeats (repeat r uses seed SEED + 1000 r).
- HIGH band = HIGH complexity tertile of the training markers (solidity-corrected 1 - concavity, as in the locked pipeline); the models are global (trained on all lays) and evaluated on the HIGH lays of the test fold.
- Interval: bootstrap over the 116 family components, B = 20,000, seed 2026, 95 % percentile CI; MAE averaged over the 5 repeats within each component before the bootstrap; two-sided bootstrap p.

## 5. The single contrast and the decision rule
C2: gain = MAE(S2, CAD) - MAE(S6, CAD + OPS), band HIGH. Positive = OPS helps. Only this contrast is fitted and tested (S2 and S6, 2 arms x 5 folds x 5 repeats = 50 XGBoost fits).
**Holm family size m = 3 (as for Data 21/22).** Adjusted p = raw p x 3, capped at 1. The raw p is also reported.
**Decision rule: "detected" iff the 95 % CI lower bound > 0 and the Holm-adjusted p (raw p x 3, capped at 1) < 0.05; otherwise "not detected".** It is a detection run and carries no confirmatory claim.

## 6. Reporting
Everything is reported, in either direction. **The gain is reported in percentage points (pp) together with its 95 % CI (lower and upper bound in pp).** Also reported: raw p, Holm-adjusted p, the number of HIGH lays, MAE and R2 of S2 and S6 in the HIGH band, and the median-baseline MAE. The results must not be placed in one table with the Data 21/22 results as if comparable.

## 7. Limitations
Development data variant; the target was changed on purpose for the generator's HIGH band, so a gain here says nothing about factory data; one contrast, one setting; the 222 MEDIUM-band lays that differ (section 3) are a limitation of the band definition.

## 8. Outputs and run time
Own folder `runs/new_data_23_family/artifacts/high_c2_detection/` (checkpoint per repeat, `high_c2_result.csv`, `high_c2_metrics.csv`, `high_c2_report.md`, log). The earlier `artifacts/laycols/` folder is not touched. New files only; no locked file is written.
Estimated run time: about 5 to 10 minutes (50 fits at roughly 3 to 7 s, loader about 1 to 2 minutes, bootstrap seconds). The PC must stay awake.

## 9. Amendment log
Note on earlier wording: the locked `PROTOCOL_data23_laycols.md` and `data23_laycols_lock.json` call data 23 "the researcher-corrected version of data 22" (written after the researcher's earlier reply that the change was intentional). The researcher now states that data 23 is a separate exploratory variant and not a correction of data 22. Those two locked files are not edited; this note supersedes that wording for all later use of data 23. No result of the present run had been seen when this note was written.
Decision recorded before locking: Holm family size m = 3 and gain-in-pp reporting (researcher's instruction); the draft had Holm m = 1 with p x 3 shown for information only.