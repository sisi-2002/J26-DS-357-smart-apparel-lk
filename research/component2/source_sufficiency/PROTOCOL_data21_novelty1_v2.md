# Protocol (READY TO LOCK): Novelty 1, data 21, corrected re-run ("v2")

STATUS: ready to lock, NOT yet locked: no hash, nothing run. It changes no locked file (PROTOCOL_data21_family.md and its lock, results, the sensitivity protocols, research/). At lock time this exact text is saved as runs/PROTOCOL_data21_novelty1_v2.md together with runs/new_data_21_family/novelty1_v2.py, the SHA-256 of both is written to runs/data21_novelty1_v2_lock.json BEFORE any run, and the analysis is run ONCE. Nothing is changed after a result is seen; an error is logged as an amendment with a new hash and a statement of whether any result had been seen.

Written 2026-12-29. Technical checks done before locking (no model fit, no outcome): 66 components; every component in exactly one test fold in each of the 5 repeats; 0 test lays share a style with training; fold sizes 1513-1515; inner plans build; 98 features all exist in the table.

## 1. Question
Does adding ERP or OPS information to the CAD features reduce waste-prediction error, and does this depend on the CAD complexity band (LOW / MEDIUM / HIGH)?

## 2. What stays the same as the locked family run
- Data: the three Excel files of data 21 (ERP, CAD, OPS), unchanged (SHA-256 of the three files recorded in the lock file). One row per lay (7568 eligible lays), joined lay -> marker -> order; target OPS.actual_waste_pct (pp). No row removal, clipping, imputation or scaling at table level.
- Original 06H code path (exploratory_runtime.fit_task), preprocessing (strict source normalizer, median imputation + missing indicator, constant fill for text, one-hot with handle_unknown=ignore, train-only constant/duplicate column pruning), prefix block (actual_, cpi_, post_cut_, reusable_remnant_), predictions clipped to [0, 100], seed 20261019 + fold - 1 for the model.
- Bands: complexity score tertiles computed from TRAINING markers of each fold (geometry with the D11 solidity -> concavity correction as in the locked run).
- 5 repeats x 5 outer folds; fold allocation by the original balanced_folds with seed 20261019 + 1000 x repeat (same as the locked run, only the grouping key differs).
- Timing of the 120 pre-cut features: factory-confirmed verbally (no written record).

## 3. What changes (and why)
| # | Change | Reason |
|---|---|---|
| 1 | Outer CV groups = family COMPONENTS (66), not families (68) | 18 styles belong to 2+ families (1089 lays = 14.4%), so with family grouping those lays shared a style between train and test. Components = families linked through shared style_id (union-find). Novelty 2 already used components. |
| 2 | Feature list: locked 120 minus 21 empty/constant/within-source-duplicate features minus OPS.approved_defect_allowance_pct = 98 (S2 43, S4 93, S6 48, S7 98 features; sources CAD 46, ERP 47, OPS 5) | Empty/duplicate columns carry no information. The allowance value is in ERP (unclaim_allowance_pct) and OPS (approved_defect_allowance_pct), equal in 96.6% of lays; it is kept in ERP only (researcher's decision) so that the OPS source gain is not contaminated. The 21 are the fixed list of variant Va in PROTOCOL_data21_family_featuresens.md (also written in novelty1_v2.py). No extra feature is added. |
| 3 | Confirmatory XGBoost setting fixed: n_estimators 200, learning_rate 0.05, max_depth 5, min_child_weight 1, subsample 1, colsample_bytree 1, hist | The locked grid (trees 100, depth {3,5}) was inherited, not checked on data 21; depth 3 cannot use the ERP x CAD structure. Fixed in advance so that no setting is chosen from test results. It was chosen after earlier sensitivity looks at the same data (disclosed). |
| 4 | Bootstrap B = 20000 (was 4000), seed 2026 | p-values were at the resolution floor (0.0015). |

## 4. Confirmatory analysis (C1-C3), XGBoost global model only
- Global model trained on all training lays of each outer fold, arms S2 = CAD, S4 = CAD+ERP, S6 = CAD+OPS (after the removals in 3.2). Predictions pooled over outer test folds; MAE per band.
- Gain = MAE(CAD arm) - MAE(CAD + source arm), pp, mean over the 5 repeats:
  - C1: MEDIUM, OPS added (S2 - S6)
  - C2: HIGH, OPS added (S2 - S6)
  - C3: HIGH, ERP added (S2 - S4)
- Inference: resample the 66 components with replacement (B = 20000, seed 2026, one shared resample for all contrasts, repeats averaged), percentile 95% CI. Two-sided p = 2 * min(P(boot <= 0), P(boot >= 0)) with +1 correction ((count + 1) / (B + 1)). Holm adjustment over the 3 contrasts.
- A contrast is CONFIRMED only if Holm-adjusted p < 0.05 AND the 95% CI excludes 0 with gain > 0. Otherwise "not established". Fixed now.

## 5. Exploratory / sensitivity (reported separately, no confirmatory claim)
1. XGBoost setting sensitivity: depth {3, 5, 7} x min_child_weight {1, 5}, trees 200 (six settings, the main one included); all reported, none selected.
2. Feature-list sensitivity: the original 120 (allowance in both sources) and the 98-style list with the allowance kept in OPS instead of ERP (arms S4 and S6 refitted); gains and change versus main.
3. Evaluation-only subsets (no refit): drop lays with waste above the p99 / p95 of all eligible lays; lays with a plot file only (CAD.marker_file_ref present); drop lays flagged in 5.5; leave-one-component-out (min and max gain over the 66).
4. Accuracy: MAE and R^2 per arm, band and overall; median-prediction baseline (training median per fold).
5. waste_kg consistency: lays where actual_waste_kg differs from lay_spread_area_m2 * primary_fabric_gsm / 1000 * waste% / 100 by more than 1% relative (or cannot be computed) are listed in novelty1_v2_waste_kg_mismatch.csv; the cause is not resolved by this protocol. Subset in 5.3.
6. NOT in this protocol: the full Global-vs-Specialist comparison (ElasticNet / RandomForest / XGBoost x S2 / S4 / S6 / S7 x 2 settings with inner CV, about 12-15 hours). It would need its own protocol (settings pair to be decided) and is expected to stay "not established" for HIGH (power about 27% at 68 families).

## 6. Reporting rule
- Report every result, in either direction. Confirmatory (section 4) and exploratory (section 5) in separate sections; the locked results (style-grouped and family-grouped, trees 100) side by side as history.
- Limitations stated in the report: one dataset (no independent confirmation); 66 components; effective OPS source = 5 columns (7 features empty in data 21, allowance moved to ERP); timing factory-confirmed verbally (no written record); target noise (about 3 pp within-marker standard deviation; waste_kg mismatch in 5.5); 5 repeats share lays; the fixed XGBoost setting was chosen from earlier looks at the same data, not tuned on these test folds.
- No rule, grid, threshold or tolerance is changed after any result is seen.

## 7. Runtime
About 575 XGBoost refits (main 75; settings 300; list variants 125; plus bootstrap B = 20000): about 30-45 minutes.

## 8. Researcher's decisions recorded
D1 confirmatory + sensitivities first, full Specialist run later under its own protocol; D3 allowance kept in ERP, removed from OPS; D4 component grouping (66) is the primary grouping. (D2 not needed because the full run is not in this protocol.)

## 9. Amendment log
None.
