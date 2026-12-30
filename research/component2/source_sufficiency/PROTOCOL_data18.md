# Protocol for new data 18 and later (locked before any data 18 result is seen)

Locked: 2026-12-19 18:38 (local time). new data 18 did not exist in the repository at this time.

## 1. Confirmatory contrasts (3) - fixed GLOBAL XGBoost only
| ID | Band | Gain | Definition |
|---|---|---|---|
| C1 | MEDIUM | OPS | MAE(S2) - MAE(S6) |
| C2 | HIGH | OPS | MAE(S2) - MAE(S6) |
| C3 | HIGH | ERP | MAE(S2) - MAE(S4) |

Inference: style-grouped bootstrap (4000, seed 2026), two-sided bootstrap p, Holm step-down over these three p-values, family alpha 0.05. "Confirmed" = Holm p < 0.05 and gain > 0.
Script: runs/confirmatory_holm.py -> artifacts/analysis/confirmatory_holm.{csv,md}.
All other models (RandomForest, ElasticNet), all other bands/sources, band-vs-band differences, specialist-vs-global, XGBoost-vs-RandomForest are EXPLORATORY and reported without correction, labelled as such.

## 2. Global vs Specialist: same grid, same inner CV (deviation D13)
- Grid for both: 3 models (ElasticNet, RandomForest, XGBoost) x source sets S2/S4/S6/S7 x 2 settings.
- Same inner CV (original 3 inner folds, style-grouped) and same CI rule (D12) to pick the source arm.
- Specialist: one choice PER BAND, from that band's inner predictions. Global (GlobalFixed comparator): ONE choice for all three bands, pooled over all training lays.
- Implemented in runs/ci_rule_select.py (GLOBAL branch, rule tag ONE_CHOICE_SAME_GRID_AND_CI_RULE_V2); the original research code is untouched.
- Not comparable with data 3-17 GlobalFixed (original best-of-21 incl. S1/S3/S5, no CI rule). JointGlobal (per-band global tuning) is unchanged.

## 3. waste_kg consistency list
runs/waste_kg_mismatch.py (identity area*gsm/1000*pct/100, tolerance 1 %); report the CSV and the share explained by 0.01 kg rounding.

## Not allowed after data 18 arrives
No change of contrasts, alpha, tolerance, grid or seeds after seeing data 18 results.  Data 17 results shown by the dry run are NOT confirmatory (already seen).

## File hashes (SHA-256) at lock time
- band_gain_comparison.py : 2385abffa3c68b2229ef866bac4fb718fb32fccfa14ee2cc7f37b5633fce86e0
- ci_rule_select.py : 092cceea7952f0d1a48706c5d43bf6748095100555f3a938b15d8b91d4569c8c
- confirmatory_holm.py : 4357ad983f57a57145ee0b005f19973f5dc0b91984dbf22b6d566dc3eec64669
- run_primary_template_ci_rule.py : 877e9b1a63107e936f184e74e0538eb56bd8c65a10568ab3026ec94eaa805589
- waste_kg_mismatch.py : 6bbfe2257e612f8454f34ffcd5839c33cd2ac40ab4390900ea48ec685aa29a00