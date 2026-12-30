# Novelty 3 v4: robustness battery (data 21)

Status: written and hashed BEFORE the script is run. Nothing here is changed after any result is seen. If an error is found it is logged as an amendment (section 9) with a new hash, stating whether any result had been seen.

## 0. Scope
- Data: new_data_21 only. Input = the locked v4 outputs `new_data_21/artifacts/novelty3_v4/lay_level.csv` (7568 lays, predictions pred_M0 and pred_A, per-fold thresholds thr85/thr90/thr95). No model is refitted, no prediction is changed.
- Locked and untouched: v1, v2, v3, v4 protocols, scripts, locks and outputs. New files only, in `new_data_21/artifacts/novelty3_v4_robustness/`.
- Purpose: to measure how stable the v4 result (method A = gated shift on M0, rule 1 to 3) is. It cannot turn a development-data result into a confirmatory one. Data 21 stays the development dataset.
- The three v4 rules are reused exactly (rule 1: relative under-rate change <= -20% and CI upper < 0; rule 2: one-sided 95% upper bound of common-case MAE increase <= 0.25 pp; rule 3: CI lower of tail signed-error change > 0). No threshold or rule is changed.

## 1. Definitions (same as v4)
tail = y > training percentile of that fold (thr85/thr90/thr95 stored in lay_level.csv). Under-prediction = pred < y inside the tail. Signed error = pred - y. Common-case = non-tail rows. Family = the `component` column (66 style-family components = the 66 outer folds). Primary bootstrap: family-component bootstrap, B=2000, seed 2026 (identical resampling counts to v4).

## 2. Analyses (all reported, none dropped)
R0 Reproduction: recompute pooled metrics and the three rule quantities from lay_level.csv and compare with v4 `paired_differences.csv` (tolerance 1e-9).
R1 Influence: drop the family with the most p90 tail lays; drop the top 3; drop the top 5 (ranking by tail-lay count, ties by name); recompute the three rules with a fresh family bootstrap (B=2000, seed 2026) over the remaining families.
R2 Jackknife: drop each family one at a time (66 times); report the range of the pooled relative under-rate change, signed-error change and common-MAE change, and the most influential family.
R3 Consistency across families: among families with >= 5 p90 tail lays, count those where A lowers the tail under-rate, those where A moves the tail signed error upward, and those where the common-MAE increase is <= 0.25 pp; exact one-sided binomial sign test (ties excluded) against 0.5. Also family-equal-weighted (macro) averages with a family bootstrap CI.
R4 Sign-flip randomisation (family level, 20000 flips, seed 2026): per-family change in tail signed-error sum and in under-prediction count, signs flipped at random; one-sided p.
R5 Placebos at p90 (1000 random draws, seed 2026): (P1) in each fold shift the same number of randomly chosen rows by that fold's delta instead of the gated rows; (P2, deterministic) shift ALL rows of each fold by that fold's delta (no gate). Report A against the P1 distribution (share of draws with an effect at least as large) and the common-MAE cost of P2 against A.
R6 Bootstrap variants: lay-level naive bootstrap (B=2000, seed 2026), and family bootstraps with seeds 2027, 2028, 3000 (B=5000). Rules re-evaluated each time.
R7 Absolute tail definitions (fixed constants, not data-derived): tail = y >= 30, 35, 40 pp. Descriptive.
R8 Multiplicity: one-sided bootstrap p-values (add-one rule, (count+1)/(B+1)) for H1: relative under-rate change >= 0; H2: common-MAE increase >= 0.25 pp; H3: tail signed-error change <= 0. Holm correction over the 3 tests at p90 (primary), and over all 9 (3 thresholds x 3) as a sensitivity.
R9 Effect sizes: absolute changes in percentage points (under-rate in pp of tail lays, signed error, common MAE) with the family-bootstrap 95% CI, for p85/p90/p95.

## 3. Descriptive stability checklist (no new pass/fail rule; reported as met / not met)
S1 all three rules still pass after dropping the largest family (R1).
S2 all three rules still pass after dropping the top 3 families (R1).
S3 all three rules still pass after dropping the top 5 families (R1).
S4 the jackknife keeps relative under-rate change <= -20%, signed-error change > 0 and common-MAE change <= 0.25 in all 66 drops (R2, point estimates).
S5 the sign tests give p < 0.05 for both under-rate reduction and signed-error increase (R3).
S6 the actual relative under-rate change and the signed-error change are both beyond 95% of the P1 placebo draws (R5).
S7 all three Holm-adjusted p-values at p90 are < 0.05 (R8).
S8 MEETS_RULE stays true in the lay-level bootstrap and in all three seed variants (R6).
The number of criteria met is reported; no claim of confirmation is made.

## 4. Interpretation choices fixed in advance
- The shift in A adds a positive constant to predictions, so a lower tail under-rate and a higher tail signed error are partly mechanical. Rules 1 and 3 therefore show direction, not skill; the content is in the common-MAE cost (rule 2), the comparison with the ungated shift (P2) and with the random placebo (P1).
- Tail MAE and SERA were not in the v4 rule (their v4 CIs include 0); they are not re-tested here and no claim about tail accuracy is made.

## 5. Output files
ROBUSTNESS_REPORT.md, summary.json, reproduce.csv, influence_drop_families.csv, jackknife.csv, family_consistency.csv, signflip.csv, placebo.csv, bootstrap_variants.csv, absolute_thresholds.csv, holm.csv, effect_sizes.csv.

## 6. Limitations (to be stated in the report)
66 families only; 36% of p90 tail lays are in one family; no independent data; all inputs come from the development dataset and the rule itself was chosen after seeing v2/v3 results; data source not factory-certified; the battery re-uses the same predictions, so it measures stability of this result, not new evidence.

## 9. Amendment log
None.
