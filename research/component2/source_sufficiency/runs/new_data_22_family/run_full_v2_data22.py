"""Novelty 1 FULL run v2 (model selection, Global vs Specialist) -- on data 22; all rules identical to runs/PROTOCOL_data21_full_global_vs_specialist_v2.md; see runs/PROTOCOL_data22_full_global_vs_specialist_v2.md.

Runs the ORIGINAL PrimaryEngine (stages/11_model_training/primary_evaluation.py) with the D12 CI source rule and the D13 one-choice global comparator
exactly as in run_primary.py (runs/ci_rule_select.py), with ONLY these changes (set in this wrapper, nothing under research/ is modified):
  V1  groups = family COMPONENTS (116 in data 22), outer AND inner folds (original balanced_folds / build_inner allocators)
  V2  source sets restricted to the 98 features (locked 120 minus 21 empty/constant/duplicate minus OPS.approved_defect_allowance_pct)
  V3  XGBoost settings: trees 200, depth {5, 7}, lr 0.05;  RandomForest trees 300 (depth 8 / None, min_samples_leaf 3 / 5 as locked);  ElasticNet unchanged
usage: python -B run_full_v2_data22.py --repeat R [--max-new-fits N] [--artifacts-dir DIR]     (R = 0..4; fold seed 20261019 + 1000*R)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import newdata_inputs as ni

ni.setup_paths()
import training_core as core
import exploratory_runtime as transforms
import primary_evaluation as pe
import historical06h as h06
sys.path.insert(0, str(HERE.parent))
import ci_rule_select
ci_rule_select.install(h06)

REM21 = {'CAD.grain_rule', 'CAD.marker_mode', 'CAD.nap_rule', 'CAD.rotation_allowed', 'ERP.size_12_code', 'ERP.size_13_code', 'ERP.size_14_code',
         'OPS.cutting_machine_class', 'OPS.cutting_table_id', 'OPS.operator_group', 'OPS.pre_cut_inspection_flag', 'OPS.shade_inspection_state', 'OPS.shift_plan',
         'OPS.spreading_mode', 'CAD.marker_length_cm', 'CAD.marker_length_m', 'CAD.marker_piece_density_m2', 'CAD.net_consumption_yds_per_pc',
         'CAD.total_piece_area_cm2', 'ERP.order_quantity_pcs', 'ERP.total_planned_consumption_yds'}
REM98 = REM21 | {'OPS.approved_defect_allowance_pct'}
assert len(REM21) == 21
XGB = [{'n_estimators': 200, 'max_depth': d, 'learning_rate': 0.05, 'tree_method': 'hist', 'device': 'cpu'} for d in (5, 7)]
RF = [{'n_estimators': 300, 'max_depth': 8, 'min_samples_leaf': 3}, {'n_estimators': 300, 'max_depth': None, 'min_samples_leaf': 5}]


def components(eligible):
    st = eligible['ERP.style_id'].astype(str).to_numpy(); fm = eligible['ERP.style_family'].astype(str)
    par = {}

    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for _, g in pd.DataFrame({'s': st, 'f': fm.to_numpy()}).drop_duplicates().groupby('s'):
        fs = list(g.f)
        for q in fs[1:]:
            par[find(q)] = find(fs[0])
    return fm.map(find).astype(str).to_numpy()


def build_folds_v2(eligible):
    """V1: same as newdata_inputs.build_folds but groups = family components."""
    stage08 = ni._load(ni.WORK / 'stages/08_outer_grouped_cv/run.py', 'orig_stage08')
    stage09 = ni._load(ni.WORK / 'stages/09_inner_cv_design/run.py', 'orig_stage09')
    groups = list(components(eligible))
    repeat = int(os.environ.get('FOLD_REPEAT', '0'))
    folds = stage08.balanced_folds(groups, stage08.SEED + 1000 * repeat)
    rows = [{'row_index': i, 'lay_id': u, 'order_id': o, 'group_id': g, 'test_fold': f, 'grouping_status': stage09.STATUS, 'factory_verified': False}
            for i, (u, o, g, f) in enumerate(zip(eligible['OPS.lay_uid'], eligible['OPS.order_id'], groups, folds))]
    partitions = [{'fold': f, 'train_indices': [r['row_index'] for r in rows if r['test_fold'] != f],
                   'test_indices': [r['row_index'] for r in rows if r['test_fold'] == f]} for f in range(1, 6)]
    plans = stage09.build_inner(rows, partitions)
    return rows, groups, folds, partitions, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat', type=int, required=True)
    parser.add_argument('--max-new-fits', type=int, default=0)
    parser.add_argument('--artifacts-dir', default=str(HERE / 'artifacts'))
    args = parser.parse_args()
    os.environ['FOLD_REPEAT'] = str(args.repeat)
    ni.build_folds = build_folds_v2                       # V1 (build_all resolves build_folds from the module globals)
    inp = ni.build_all()
    if inp['errors'] or inp['report']['type_nonconformance_count']:
        print(json.dumps({'BLOCKED': inp['errors'], 'types': inp['report']['type_nonconformances']}, indent=2)); return 2
    meta, rows = inp['meta'], inp['rows']
    assert len(set(r['group_id'] for r in rows)) == 116
    meta['source_sets'] = {a: [k for k in v if k not in REM98] for a, v in meta['source_sets'].items()}          # V2
    assert len(meta['source_sets']['S7']) == 98
    meta['history']['inherited06c']['models']['XGBoost'] = XGB                                                  # V3
    meta['history']['inherited06c']['models']['RandomForest'] = RF
    root = Path(args.artifacts_dir) / f'full_v2_rep{args.repeat}'
    Path(args.artifacts_dir).mkdir(parents=True, exist_ok=True)
    contract = {'workflow': 'NEW_DATA_FULL_V2_OF_ORIGINAL_06H', 'protocol': 'PROTOCOL_data22_full_global_vs_specialist_v2.md',
                'data_provenance': 'new data 22 workbooks; development evidence only (not an independent hold-out, not factory data); feature definitions and prediction-time assumption as in the data 21 protocol; the code constant factory_verified=False is a legacy field only',
                'deviations': ['D12 CI rule and D13 one-choice global comparator exactly as in the locked family run (runs/ci_rule_select.py)',
                               'V1 groups = family components (116), outer and inner folds', 'V2 98 features (21 empty/constant/duplicate and OPS.approved_defect_allowance_pct removed)',
                               'V3 XGBoost trees 200 depth {5,7} lr 0.05; RandomForest trees 300; ElasticNet unchanged'],
                'repeat': args.repeat, 'lays': len(rows), 'threads': 2, 'candidate_count': len(meta['candidates']), 'xgboost': XGB, 'randomforest': RF}
    store = core.Checkpoints(root, contract)
    feature_types = {k: meta['types'][k] for k in meta['candidates']}
    groups = {r['row_index']: r['group_id'] for r in rows}; orders = {r['row_index']: r['order_id'] for r in rows}
    started, counter = time.time(), {'n': 0}

    def counting_fit(*a, **k):
        counter['n'] += 1
        if counter['n'] % 50 == 0:
            print(f"[{time.time() - started:8.0f}s] new fits this session: {counter['n']}", flush=True)
        return transforms.fit_task(*a, **k)
    engine = pe.PrimaryEngine(inp['plans'], inp['partitions'], groups, orders, inp['X'], inp['G'], inp['y'], meta['source_sets'], inp['audit_view'],
                              feature_types, meta['history'], transforms, store, core.fingerprint(contract), args.max_new_fits, 512, task_fit=counting_fit)
    try:
        with store.lock():
            engine.run()
    except core.Paused:
        print(json.dumps({'status': 'PAUSED', 'new_fits': counter['n']})); return 3
    print(json.dumps({'status': 'COMPLETE', 'new_fits': counter['n'], 'seconds': round(time.time() - started)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
