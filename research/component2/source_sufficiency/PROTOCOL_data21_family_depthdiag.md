# Protocol: data 21 (family-grouped run), C3 depth/trees diagnostic -- POST-HOC / EXPLORATORY

Locked before any number of this analysis was computed. Written 2026-12-29.

## 0. Status
- Post-hoc diagnostic. It does NOT replace the locked Novelty 1 result. Nothing locked is changed (PROTOCOL_data21_family.md and its lock, results, PROTOCOL_data21_family_settingsens.md and its results, research/). New files only. Run ONCE; every result reported; nothing changed after a result is seen (an error would be logged as an amendment with a new hash).
- Why: the setting sensitivity (settingsens) found C3 (HIGH band, CAD+ERP vs CAD) weaker with depth-3 trees (gain 0.21-0.26 pp) than with depth 5 or 7 (0.49-0.56 pp). The CAD+ERP model (S4) got worse at depth 3 in HIGH; the CAD-only model (S2) barely changed. Hypothesis (untested): depth 3 cannot use ERP x CAD interactions. Question: is it tree depth or tree count (underfitting at lr 0.05), and does the ERP share of the model's gain differ?
- Design as the earlier sensitivities: XGBoost only, global model trained on all training lays of each locked outer fold (5 repeats x 5 folds), original code path (exploratory_runtime.fit_task, fixed options subsample 1, colsample_bytree 1), seed 20261019 + fold - 1, locked 120 features (arms S2 and S4), learning_rate 0.05, min_child_weight 1, hist.

## 1. Settings (fixed now; all reported, none selected)
D3T200 (depth 3, 200 trees), D3T400, D3T600, D5T200 (depth 5, 200 trees).

## 2. Outputs (fixed)
- C3 gain = MAE(S2) - MAE(S4) in HIGH (pp), mean over 5 repeats, with 95% family-bootstrap CI (68 families, 4000 resamples, seed 2026, one shared resample); change in gain: D3T400, D3T600, D5T200 vs D3T200, and D5T200 vs each depth-3 setting.
- MAE of S2 and S4 in HIGH and overall per setting.
- Importance: for every S4 model (25 folds x 4 settings, XGBoost total_gain on the fitted booster), share of total gain by source (CAD, ERP, OPS) and top 10 features, mean over the 25 models.
- Control check: D3T200 and D5T200 are refits of the earlier T200d3m1 and T200d5m1; their C3 gains are printed next to the earlier values (same code path and seeds, expected equal).

## 3. Reporting rule (fixed now)
- "Tree count explains the weak depth-3 C3" only if for D3T600 (a) the C3 gain CI excludes 0 with a positive estimate, (b) the change vs D3T200 has a CI excluding 0 in the positive direction, and (c) its estimate is within 0.10 pp of D5T200. Otherwise reported as "not established as a tree-count effect; consistent with depth".
- "ERP share differs by depth" is descriptive only (no test): both shares are shown.
- Nothing is retuned or dropped; the locked depth-5 result is not changed by this diagnostic.

## 4. Limitations
Post-hoc; four settings; XGBoost total-gain importance is model-specific and not a causal measure; same data that motivated the check; 68 families; 5 repeats share lays; timing factory-confirmed verbally (no written record); environment differs from the original run.

## 9. Amendment log
None.
