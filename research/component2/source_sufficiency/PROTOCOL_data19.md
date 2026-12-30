# Protocol addendum for new data 19 (locked before any data 19 result exists)

Locked: 2026-12-21 10:24 (local time).  new data 19 files exist but NO model has been run on them.

## Unchanged from PROTOCOL_data18.md
- Confirmatory contrasts C1 (MEDIUM OPS), C2 (HIGH OPS), C3 (HIGH ERP): fixed GLOBAL XGBoost, Holm over these three only; everything else exploratory.
- Global and Specialist use the same grid (3 models x S2/S4/S6/S7 x 2 settings), same inner CV and same CI rule; Global = one choice for all bands, Specialist = one per band (D12 + D13, runs/ci_rule_select.py and run_primary_template_ci_rule.py byte-identical to the 18 lock).

## New for data 19 (user decision): repeated grouped CV, 5 folds x 5 repeats
- Repeat r (r = 0..4) = the original style-grouped balanced allocator with seed 20261019 + 1000*r (env FOLD_REPEAT=r in runs/new_data_19/newdata_inputs.py; r = 0 is the original seed).  Five complete runs: artifacts/rep0 .. rep4.
- Estimate = mean over repeats; inference = ONE style bootstrap (4000, seed 2026) shared by repeats and contrasts, bootstrap gain = mean over repeats; two-sided bootstrap p, Holm over C1-C3, Bonferroni CIs.  Script: runs/confirmatory_holm_repeated.py.
- The 5 repeats share the same lays and styles: they stabilise the fold-split noise, they are NOT 5 independent datasets.
- Executed exactly once.  No re-run, no change of contrasts, alpha, grid, seeds, tolerance or rule after results are seen.

## Within-marker spread
- runs/within_marker_std.py documents formula and counts (markers with >= 2 lays; sd with ddof=1 over residuals and pooled df-corrected sd (n - m); between-marker share).

## File hashes (SHA-256) at lock time
- band_gain_comparison.py : 2385abffa3c68b2229ef866bac4fb718fb32fccfa14ee2cc7f37b5633fce86e0
- ci_rule_select.py : 092cceea7952f0d1a48706c5d43bf6748095100555f3a938b15d8b91d4569c8c
- confirmatory_holm.py : 4357ad983f57a57145ee0b005f19973f5dc0b91984dbf22b6d566dc3eec64669
- confirmatory_holm_repeated.py : 5f26192ebb521f0f626c3d7473e5fddf194ac4654b9d065a41c1d6bc0d8442b4
- run_primary_template_ci_rule.py : 877e9b1a63107e936f184e74e0538eb56bd8c65a10568ab3026ec94eaa805589
- waste_kg_mismatch.py : 6bbfe2257e612f8454f34ffcd5839c33cd2ac40ab4390900ea48ec685aa29a00
- within_marker_std.py : 0e20d397d99227818f4f6fb228d0b139c7860dd38eda9fcbed9deeeb264794c1
- new_data_19/newdata_inputs.py : 1942b899a37636ec379f42c94664a7655fa7c418c6b9ee0a6a3ad5f870fb2462