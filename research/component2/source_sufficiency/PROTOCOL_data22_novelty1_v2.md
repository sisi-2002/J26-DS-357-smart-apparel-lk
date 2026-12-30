# Protocol: Novelty 1 v2 on data 22 (C1, C2, C3)

**All rules identical to the v2 protocol; only the input data differs.**

Reference protocol: `runs/PROTOCOL_data21_novelty1_v2.md` (SHA-256 63acdf6f79f091d3518748c518a16777846eb7eafcdeaa05e8e254bd5159f3a0) and script `runs/new_data_21_family/novelty1_v2.py` (SHA-256 0bd1f8a0e2111e54b439e7f4d625647b739b8ddc1e0749e651fe9cc92216df07), both unchanged and identical to the values in `runs/data21_novelty1_v2_lock.json`.

Everything else is exactly as in the reference: the 98 features (the same fixed list of 21 removed columns plus OPS.approved_defect_allowance_pct), the original 06H pipeline code, the grouping rule (family components: families linked through shared style_id, applied to this data's own style_family / style_id labels), the 5 repeats x 5 outer folds with the same fold and fit seeds, XGBoost trees 200 / depth 5 as main setting and the same 6 sensitivity settings, bootstrap B = 20000 (seed 2026) over components, the CI rule, Holm over C1-C3 (confirmed = Holm p < 0.05 and CI lower bound > 0), and the same exploratory sections. Nothing is tuned or changed after any result is seen. Run once; every result is reported.

## Data
- `runs/new_data_22_family/`: ERP 997 rows, CAD 8,225 rows, lay 12,986 rows. SHA-256 and shapes are recorded in `data22_lock.json`.
- The lay file is the corrected copy: 14 lay IDs for lay number 12 carried a wrong suffix, which made the (order_id, lay_id) key non-unique; it was fixed in the data file by the data supplier and nothing else was changed (supplier statement, not independently verified). The earlier lay file (SHA-256 3c4e2cce...c896) is superseded and was never used for any model run.
- Loader check before the run (no models): all 12,986 lays eligible, 0 excluded, 0 orphans, 0 audit errors, target 0.73-59.06 (median 21.74), 805 styles, 118 families, **116 family components** (18 styles belong to more than one family). The group count is also printed by the script before CV starts.

## Edits in the copied files (the only differences from the data 21 files)
`runs/new_data_22_family/novelty1_v2_data22.py` (7 changed lines):
1. line 1: docstring text.
2. line 41: `assert F == 66, F` replaced by `assert F >= 2, F` (the number of components is data-dependent; it is printed before CV starts).
3. line 43: the print shows the group count (components, families, styles, lays) before CV starts.
4. lines 100 and 118: output folder `artifacts/analysis` replaced by `artifacts/novelty1_v2` (text of the path only).
5. lines 124 and 125: report title and the header sentence (text labels only).

`runs/new_data_22_family/newdata_inputs.py` (2 changed lines):
6. line 31: data path `new data 21` replaced by the hash-verified copies in the data 22 folder.
7. line 257: provenance label text.

No line concerning features, CV, repeats, seeds, bootstrap, CI rule, Holm or model settings changed.

## Output and reporting
- Output folder (new): `runs/new_data_22_family/artifacts/novelty1_v2/`.
- Report gain (MAE CAD - MAE CAD+source), 95% CI, Holm p and confirmed / not confirmed for C1 (MEDIUM, OPS), C2 (HIGH, OPS), C3 (HIGH, ERP), next to data 21 (C1 0.884, C2 0.519, C3 0.545 pp). Report every outcome, including non-confirmed ones.
- **Status: development evidence only.** Data 22 is not an independent hold-out and is not factory data.