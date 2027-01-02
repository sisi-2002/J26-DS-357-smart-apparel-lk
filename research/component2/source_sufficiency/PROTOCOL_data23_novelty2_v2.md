# Protocol: Novelty 2 "v2" on data 23 -- EXPLORATORY, new dataset variant

Label: Exploratory, new dataset variant; not comparable to the Data 19/20/21 tables. Development evidence only (not an independent hold-out, not factory data).
Status: LOCKED by SHA-256 (lock file runs/novelty2_d23_v2_lock.json) before the run; nothing has been run yet. Pre-lock checks done: syntax check, 3-fold smoke test (no performance numbers printed), band-assignment check (held-out band labels identical to the stored full v2 labels). Output folder of the run: runs/new_data_23_family/artifacts/novelty2_v2/.

## 0. Origin (post-hoc disclosure)
- This protocol is a Data 23 analysis built on the Data 23 Novelty 1 results. It makes no comparison with the Data 19-21 tables.
- This v2 was decided after seeing the Data 19-21 results of the locked Novelty 2 (post-hoc).
- The Specialist was made the primary model by the researcher's decision, after seeing the Data 23 Novelty 1 results (which also chose its arms), so this choice is post-hoc. A Specialist advantage over a Global comparator was seen in the Data 23 Novelty 1 results (no numbers are given in this protocol), and the XGBoost-only version of the Specialist is itself post-hoc, formed after seeing those results.
- A first Data 23 attempt (PROTOCOL_data23_novelty2.md, lock novelty2_d23_lock.json) was stopped by the researcher at fold 8/116 before any result was computed or seen; its partial checkpoints are not results; it is superseded by this protocol (see NOTE_data23_novelty2_first_attempt_stopped.md).

## 1. Data, groups, model grid (frozen)
- Data: runs/new_data_23_family (hashes in the lock file): 116 family components (locked function of the full v2 run), 805 styles, 98-feature set of the locked full v2 run. Target OPS.actual_waste_pct (pp), predictions clipped to [0, 100].
- Validation: leave-one-family-component-out (116 folds). Style vector, imputation, standardisation, novelty (median of the 5 smallest PCA-space distances to the training styles, PCA 90% variance, robust-Mahalanobis sensitivity), 9 CAD descriptors with the >= 90% availability rule: exactly as in sections 1-3 of PROTOCOL_novelty2.md. The waste target is never used to build novelty.
- Model grid (locked full v2): XGBoost n_estimators 200, learning_rate 0.05, max_depth 5 (setting 0) / 7 (setting 1); seed 20262019.

## 2. PRIMARY test
- Model under test: the band-routing XGBoost-only Specialist, everything inside each fold:
  (a) band thresholds: the CAD complexity model of the original 06H code is fitted on the training markers of the fold and assigns LOW/MEDIUM/HIGH to the training and test lays (as in the locked full v2 run);
  (b) one XGBoost model per band, trained on that band's training lays; arms fixed LOW S2 / MEDIUM S6 / HIGH S7, all setting 0 (the most frequent choices of the Novelty 1 XGBoost-only analysis on data 23; see the limitation on their origin);
  (c) one 90% cross-conformal q per band (inner 5-fold family-component-grouped OOF residuals of that band's training lays); interval = prediction +/- q;
  (d) test lays whose band is UNKNOWN use the Global comparison model (below) and its interval; they are counted, not dropped.
- 5 quantile bins of style novelty (805 styles, about 161 per bin).
- H1: MAE(bin 5) - MAE(bin 1) > 0.  H2: coverage(bin 5) - coverage(bin 1) < 0.
- The 95% CI and the two-sided p-value come from a bootstrap over the 116 family components (whole components resampled, bins fixed, B = 4000, seed 2026; p = min(1, 2*(min(#<=0, #>=0)+1)/(B+1))). Holm over H1 and H2, alpha 0.05. "Confirmed" = Holm p < 0.05 and the sign as stated. The style-bootstrap CI is reported for information only and is not used for the decision.
- Also reported: overall MAE, coverage vs 0.90, mean width, per-bin table with component-bootstrap CIs.
- Within-Data-23 comparison (not a test): ONE fixed Global XGBoost model, S6 (CAD+OPS), setting 1, used for all lays in every fold. It is NOT the band-wise Global of the Data 23 Novelty 1 full v2 run (which chose S2/S6/S7 per band) and it is not selected inside the folds. Its interval is a 90% cross-conformal interval with one q per fold from inner 5-fold family-component-grouped OOF residuals. It is evaluated with the same bins and the same component bootstrap, reported next to the primary (per-bin table and the two contrasts with CI and raw p). No Holm and no "confirmed" wording for it.

## 3. SECONDARY analyses (EXPLORATORY; no Holm, no "confirmed" wording; reported as estimates with CIs)
S1 Continuous novelty vs error. For the Specialist and for the Global comparison model: style-level Spearman rho of novelty with style MAE and with style coverage, and the lay-weighted least-squares slope of style MAE on novelty. CI from the component-cluster bootstrap (B = 4000, seed 2026).
S2 Novelty-adaptive interval (for the Specialist): inside each band, the inner-OOF lays are split into 3 novelty strata (tertiles of the OOF novelty, each OOF style's novelty computed against the inner-training styles); q = the 90% conformal quantile inside each stratum; a test style uses the stratum its novelty falls in. Report coverage and width per novelty quintile for the standard and the adaptive interval, and the bin 5 - bin 1 coverage gap of each (component-bootstrap CI). Known limit: inner-OOF novelty is measured against 80% of the training styles, test novelty against all of them.
S3 Sensitivity: novelty defined from CAD + ERP + OPS descriptors (the 8 numeric ERP/OPS columns with >= 90% style availability and the style-mode fabric composition one-hot, exactly as the aug_erp_ops definition in runs/novelty2_robustness_analysis.py). Repeat the bin contrasts (as in section 2) and S1 for both models with this novelty; no new model fits.

## 4. Number of fits and expected run time
- Specialist (primary): 116 folds x 3 bands x (5 inner + 1 outer) = 2,088 fits on about one third of the data each. Not measured; estimate 1-1.5 h.
- Global comparison (also used for UNKNOWN-band lays): 116 folds x (5 inner + 1 outer) = 696 fits. Measured in the stopped attempt: about 26 s per fold, so about 50 min.
- S1, S2 (strata), S3 need no further fits. Total about 2-2.5 h, one process, checkpoints per fold so it can resume if interrupted (resuming is not a re-run). The PC must stay awake and plugged in; no other heavy job at the same time.

## 5. Pre-lock checks, lock, run
- Allowed before locking: syntax check; a smoke test on 3 folds that prints no performance numbers (real fits, finite outputs); an outcome-free check that the band assignment reproduces the stored band labels of one outer fold of the full v2 run.
- Lock: SHA-256 of this protocol, the v2 script, the locked files it reuses (PROTOCOL_novelty2.md, ci_rule_select.py, run_full_v2_data23.py, newdata_inputs.py, PROTOCOL_data23_full_global_vs_specialist_v2.md) and the three data files in one lock file. The script refuses to start if any hash differs. The run starts only after the researcher says "run"; it runs once.

## 6. Nothing changes after results
No bin, threshold, tolerance, descriptor, model setting, arm, stratum rule, seed, B or decision rule is changed after any result is seen. If an error is found it is logged as an amendment with a new hash and the statement whether a result had been seen. All outcomes are reported in either direction; the primary test (section 2) stays separate from the exploratory analyses (section 3).

## 7. Limitations
- One dataset variant (805 styles, 116 components), no independent data; Data 21/22/23 share one source; the CAD file equals Data 22.
- The Specialist was made the primary model by the researcher's decision, after seeing the Data 23 Novelty 1 results (which also chose its arms), so this choice is post-hoc; the XGBoost-only version of the Specialist is itself post-hoc.
- The arm/setting of each band model (section 2b) come from the Novelty 1 selections on the same data 23 (computed with outer folds that overlap the Novelty 2 test components), so they carry a small optimistic bias for the Specialist; the Global comparison model is one fixed model (S6, setting 1) that the researcher fixed with reference to the Data 23 Novelty 1 selections and the S6 convention of the locked Novelty 2; it is not selected inside the folds.
- 9 of 11 requested descriptors; CI from a bootstrap of 116 components; the design was changed after seeing Data 19-21 results; verbal factory confirmation only.