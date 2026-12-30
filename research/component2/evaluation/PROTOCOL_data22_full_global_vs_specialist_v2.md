# Protocol: Novelty 1 full run (model selection, Global vs Specialist) on data 22 ("full v2", data 22)

**All rules identical to the data 21 full v2 protocol; only the input data differs.**

Reference: `runs/PROTOCOL_data21_full_global_vs_specialist_v2.md` (SHA-256 8bc717ce470de23612461fff9402880cde3b4d65ec7eb5d1e36528dd1e688a99), `runs/new_data_21_family/run_full_v2.py` (6171532f197a07a15818c21c10611d29c5c234377bd4e0126f605474226a13a0), `runs/new_data_21_family/full_v2_analysis.py` (84f98d8027d88233708121e440283494cac95bab2b0aea7afacceafedeadec25) and `runs/ci_rule_select.py` (092cceea7952f0d1a48706c5d43bf6748095100555f3a938b15d8b91d4569c8c); all four were re-verified against `runs/data21_full_v2_lock.json` and are unchanged. `ci_rule_select.py` is used from its original place, not copied.

Sections 1-5 and the decisions D1-D5 of the reference protocol apply unchanged: the original PrimaryEngine with the inherited D12 CI source rule and D13 one-choice global comparator; 42 candidates per scope (3 models x 7 arms x 2 settings); family-COMPONENT groups for outer and inner folds (grouping A: style -> family -> component, built from this data's own style_id / style_family labels); 98 features (the same fixed list: the locked 120 minus the same 21 columns minus OPS.approved_defect_allowance_pct, allowance kept in ERP only); XGBoost trees 200, lr 0.05, depth 5 or 7; RandomForest trees 300 (max_depth 8 / none, min_samples_leaf 3 / 5); ElasticNet unchanged; 3 repeats (0, 1, 2) x 5 outer folds, fold seed 20261019 + 1000 x repeat, model seed 20261019 + fold - 1; clipping to [0, 100]; bands from training markers (D11 geometry correction); bootstrap B = 20000 (seed 2026) over components; primary contrasts = Specialist vs Global in LOW, MEDIUM, HIGH and overall (Holm over 4; ESTABLISHED only if Holm p < 0.05 and CI lower bound > 0); exploratory model-family contrasts at S7; the smallest-source-set report with tolerance 0.10 pp (0.05 and 0.20 sensitivity only). The inherited CI rule and the 3-repeat reduction remain limitations A and B. No setting, rule or threshold is changed; nothing is tuned or changed after any result is seen; the run is done once and every outcome is reported, including non-established ones.

## Status of the results
Data 22 is development evidence only: it is not an independent hold-out and not factory data. No confirmatory claim is made.

## Data
- `runs/new_data_22_family/`: ERP 997, CAD 8,225, lay 12,986 rows; SHA-256 values are in `runs/new_data_22_family/data22_full_v2_lock.json`. The lay file is the corrected copy (SHA-256 8078002d...e513) described in `PROTOCOL_data22_novelty1_v2.md`.
- Checked before the run (no model): 12,986 eligible lays, 0 excluded, 805 styles, 118 families, **116 family components**, target 0.73-59.06 pp (median 21.74).
- The 21 removed columns were chosen from the data 21 audit (empty / constant / duplicate in data 21) and are applied unchanged to data 22; columns that happen to be non-empty in data 22 are therefore not used, and columns constant in data 22 are removed by the training-fold pruner as usual.

## Edits in the copied files (the only differences from the data 21 files)
`runs/new_data_22_family/run_full_v2_data22.py` (7 changed lines): docstring text (lines 1, 5, 8); `assert len(set(group_id)) == 66` replaced by `== 116` (the real component count of data 22; line 86); protocol name and data provenance label inside the checkpoint contract (lines 93, 94); the component count in the deviations text (line 96). The data path comes from the data 22 loader `newdata_inputs.py` (already locked with the Novelty 1 run); the checkpoint folder is `runs/new_data_22_family/artifacts/full_v2_rep{R}/`.
`runs/new_data_22_family/full_v2_analysis_data22.py` (8 changed lines): docstring text (lines 1-3); import of `run_full_v2_data22` (line 13); `assert F == 66` replaced by `== 116` (line 16); output folder `artifacts/analysis` replaced by `artifacts/full_v2_analysis` (line 77); report title and header sentence (lines 84, 85).
No line concerning features, grids, CV, repeats, seeds, bootstrap, CI rule, Holm, tolerance or model settings changed.

## Run order
`python -B runs\new_data_22_family\run_full_v2_data22.py --repeat R` for R = 0, 1, 2 (one process at a time, resumable from the checkpoints), then `python -B runs\new_data_22_family\full_v2_analysis_data22.py 3`. The expected run time is measured separately before the run and is not a rule.

## Amendment log
None.