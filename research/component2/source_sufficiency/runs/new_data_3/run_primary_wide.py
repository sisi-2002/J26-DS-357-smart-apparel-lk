"""Original PrimaryEngine on new data 3 with a WIDER hyper-parameter grid (6 settings per algorithm).

The original code hard-codes settings (0, 1) in historical06h.py (select, select_records).  Nothing under research/
is edited: that module is loaded from source with (0, 1) -> range(N) and registered before the engine imports it.
The first two settings of ElasticNet/XGBoost/RandomForest are NOT the originals for EN (see GRIDS); XGBoost/RF keep
the two original settings at positions 0 and 1.

  python -B run_primary_wide.py --run-id primary_wide [--max-new-fits N]
"""
import argparse, copy, json, sys, time, types
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import newdata_inputs as ni
ni.setup_paths()
N = 6
GRIDS = {
 'ElasticNet': [{'alpha': 0.01, 'l1_ratio': 0.5}, {'alpha': 0.1, 'l1_ratio': 0.5}, {'alpha': 0.03, 'l1_ratio': 0.5},
                {'alpha': 0.01, 'l1_ratio': 0.9}, {'alpha': 0.1, 'l1_ratio': 0.9}, {'alpha': 0.3, 'l1_ratio': 0.5}],
 'RandomForest': [{'n_estimators': 80, 'max_depth': 8, 'min_samples_leaf': 3}, {'n_estimators': 80, 'max_depth': None, 'min_samples_leaf': 5},
                  {'n_estimators': 300, 'max_depth': 8, 'min_samples_leaf': 3}, {'n_estimators': 300, 'max_depth': None, 'min_samples_leaf': 5},
                  {'n_estimators': 300, 'max_depth': 12, 'min_samples_leaf': 2}, {'n_estimators': 300, 'max_depth': 6, 'min_samples_leaf': 5}],
 'XGBoost': [{'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.05, 'tree_method': 'hist', 'device': 'cpu'},
             {'n_estimators': 100, 'max_depth': 5, 'learning_rate': 0.05, 'tree_method': 'hist', 'device': 'cpu'},
             {'n_estimators': 600, 'max_depth': 3, 'learning_rate': 0.05, 'tree_method': 'hist', 'device': 'cpu'},
             {'n_estimators': 600, 'max_depth': 4, 'learning_rate': 0.05, 'tree_method': 'hist', 'device': 'cpu'},
             {'n_estimators': 1000, 'max_depth': 3, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'tree_method': 'hist', 'device': 'cpu'},
             {'n_estimators': 1000, 'max_depth': 4, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_lambda': 5, 'tree_method': 'hist', 'device': 'cpu'}],
}
assert all(len(v) == N for v in GRIDS.values())
# ---- load historical06h with the hard-coded two-setting range widened (source patched in memory only) ----
src_path = ni.WORK / 'stages/11_model_training/historical06h.py'
src = src_path.read_text(encoding='utf-8')
assert src.count('(0, 1)') == 2, src.count('(0, 1)')
src = src.replace('(0, 1)', f'tuple(range({N}))')
mod = types.ModuleType('historical06h'); mod.__file__ = str(src_path)
sys.modules['historical06h'] = mod
exec(compile(src, str(src_path), 'exec'), mod.__dict__)
import training_core as core
import exploratory_runtime as transforms
import primary_evaluation as pe


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-id', default='primary_wide'); ap.add_argument('--max-new-fits', type=int, default=0)
    args = ap.parse_args()
    inp = ni.build_all()
    if inp['errors'] or inp['report']['type_nonconformance_count']:
        print(json.dumps({'BLOCKED': inp['errors']}, indent=2)); return 2
    meta, rows = inp['meta'], inp['rows']
    history = copy.deepcopy(meta['history']); history['inherited06c']['models'] = GRIDS
    fx = history['inherited06c']['models_fixed_options']
    history['inherited06c']['models_fixed_options'] = {**fx, 'ElasticNet': {**fx['ElasticNet'], 'max_iter': 50000}}
    root = HERE / 'artifacts' / args.run_id
    contract = {'workflow': 'NEW_DATA_3_WIDE_GRID_RERUN_OF_ORIGINAL_06H', 'data_provenance': inp['report']['provenance'],
                'deviations': ni.DEVIATIONS + ['D11 wider grid: 6 settings per algorithm (run_primary_wide.GRIDS); historical06h (0,1) widened in memory',
                'D12 ElasticNet max_iter 50000 (original 10000) so the wider alpha/l1 grid converges'],
                'lays': len(rows), 'target_multiplier': ni.TARGET_MULTIPLIER, 'threads': 2, 'candidate_count': len(meta['candidates']), 'grids': GRIDS}
    store = core.Checkpoints(root, contract)
    ftypes = {k: meta['types'][k] for k in meta['candidates']}
    groups = {r['row_index']: r['group_id'] for r in rows}; orders = {r['row_index']: r['order_id'] for r in rows}
    started, counter = time.time(), {'n': 0}
    def counting_fit(*a, **k):
        counter['n'] += 1
        if counter['n'] % 50 == 0: print(f"[{time.time() - started:8.0f}s] new fits this session: {counter['n']}", flush=True)
        return transforms.fit_task(*a, **k)
    engine = pe.PrimaryEngine(inp['plans'], inp['partitions'], groups, orders, inp['X'], inp['G'], inp['y'], meta['source_sets'],
                              inp['audit_view'], ftypes, history, transforms, store, core.fingerprint(contract), args.max_new_fits, 512, task_fit=counting_fit)
    try:
        with store.lock(): engine.run()
    except core.Paused:
        print(json.dumps({'status': 'PAUSED', 'new_fits': counter['n']})); return 3
    print(json.dumps({'status': 'COMPLETE', 'new_fits': counter['n'], 'seconds': round(time.time() - started)})); return 0

if __name__ == '__main__':
    raise SystemExit(main())
