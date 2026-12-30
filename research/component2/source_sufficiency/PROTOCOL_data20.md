# Protocol addendum for new data 20 (locked before any data 20 result exists)

Locked: 2026-12-22 15:49 (local time).  new data 20 files exist but NO model has been run on them.

## Rule: identical to data 19, nothing changed
- Novelty 1: PROTOCOL_data18.md + PROTOCOL_data19.md unchanged (C1-C3 Holm, XGBoost global, D12/D13 same grid, repeated grouped CV 5 folds x 5 repeats, seed 20261019 + 1000*r, one run, no re-run).
- Novelty 2: PROTOCOL_novelty2.md unchanged (XGBoost S6 setting 1, leave-one-family-component-out, kNN k=5 / PCA 90%, 5 quintile bins, 90% cross-conformal intervals, style bootstrap 4000 seed 2026, H1/H2 Holm, warning-boundary rule).  Script = byte copy of the data 19 script with only the data folder, lock file and a text label changed (runs/novelty2_style_novelty_d20.py).
- Both are executed exactly once.  No change of any rule, threshold, grid, seed or tolerance after results are seen.  Data files untouched.
- Comparison with data 19 is descriptive only (no new tests).  CAD file is byte-identical to data 15-19, so data 20 is NOT independent evidence for either novelty.

## File hashes (SHA-256) at lock time
- PROTOCOL_data18.md : 4dfda74db5a1d6ffa05f0c66bd666208b4829c44f5dccf44c27321b7ac79b888
- PROTOCOL_data19.md : ec22862cbf54f8dc847a5b7ebdf6afc37aec0196db8da12168b67b9323e68585
- PROTOCOL_novelty2.md : cfa491a35b2f92a9f4bb4e032471b8c38670d2388e34238d84683a3a607bda59
- band_gain_comparison.py : 2385abffa3c68b2229ef866bac4fb718fb32fccfa14ee2cc7f37b5633fce86e0
- ci_rule_select.py : 092cceea7952f0d1a48706c5d43bf6748095100555f3a938b15d8b91d4569c8c
- confirmatory_holm.py : 4357ad983f57a57145ee0b005f19973f5dc0b91984dbf22b6d566dc3eec64669
- confirmatory_holm_repeated.py : 5f26192ebb521f0f626c3d7473e5fddf194ac4654b9d065a41c1d6bc0d8442b4
- run_primary_template_ci_rule.py : 877e9b1a63107e936f184e74e0538eb56bd8c65a10568ab3026ec94eaa805589
- waste_kg_mismatch.py : 6bbfe2257e612f8454f34ffcd5839c33cd2ac40ab4390900ea48ec685aa29a00
- within_marker_std.py : 0e20d397d99227818f4f6fb228d0b139c7860dd38eda9fcbed9deeeb264794c1
- family_groups.py : 33610d302b8e50a17c92f0621f53a74d8d66ceeef9af349838d08b27b6dc62a4
- novelty2_style_novelty_d20.py : f111c825f92147a4cbb76d7cf0ce9f07db8f49527abff5b7015c7a16396710fe
- new_data_20/newdata_inputs.py : 64b83022e97c67f0abfeac4b153a2ed2eaada0f36e5621784e280f00f2a56629
- new_data_20/run_primary.py : 877e9b1a63107e936f184e74e0538eb56bd8c65a10568ab3026ec94eaa805589