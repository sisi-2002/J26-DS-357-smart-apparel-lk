"""Robustness fits for Novelty 2 (post-hoc; protocol: runs/PROTOCOL_novelty2_robustness.md).  Same leave-one-family-component-out folds, the same inner family-grouped
5-fold OOF residuals and the same 90% cross-conformal recipe as the locked run; only the model / source set differs.  Writes only to artifacts/novelty2_robustness/fits_<CONFIG>/.

usage: python -B runs\\novelty2_robustness_fits.py --config XGB_S6|XGB_S7|RF_S6|EN_S6 [--smoke]
Per fold file: component, q (standard conformal), test indices+predictions, training indices + OOF |residual| + inner fold id (needed for the adaptive intervals).
"""
import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
RUNS = Path(__file__).resolve().parent
HERE = RUNS / 'new_data_19'
sys.path.insert(0, str(RUNS)); sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--smoke', action='store_true')
ARGS = ap.parse_args()
CONFIGS = {'XGB_S6': ('XGBoost', 'S6', 1), 'XGB_S7': ('XGBoost', 'S7', 1), 'RF_S6': ('RandomForest', 'S6', 1), 'EN_S6': ('ElasticNet', 'S6', 1)}
MODEL, ARM, SETTING = CONFIGS[ARGS.config]
SEED, ALPHA_PI, INNER_K = 20262019, 0.10, 5
OUT = HERE / 'artifacts' / 'novelty2_robustness' / (('smoke_' if ARGS.smoke else '') + 'fits_' + ARGS.config)
OUT.mkdir(parents=True, exist_ok=True)
lock = json.loads((RUNS / 'novelty2_robustness_lock.json').read_text()) if not ARGS.smoke else None
if lock:
    for rel, h in lock['sha256'].items():
        if hashlib.sha256((RUNS / rel).read_bytes()).hexdigest() != h:
            raise SystemExit(f'LOCK VIOLATION: {rel}')

import newdata_inputs as ni
import family_groups as fg
inp = ni.build_all(); import exploratory_runtime as transforms
meta, X, Y, el = inp['meta'], inp['X'], inp['y'], inp['eligible']
style = el['ERP.style_id'].astype(str).to_numpy()
comp_of = fg.components(style, el['ERP.style_family'].astype(str).to_numpy()); comp = np.array([comp_of[s] for s in style])
grids, fixed = meta['history']['inherited06c']['models'], meta['history']['inherited06c']['models_fixed_options']
ftypes = {k: meta['types'][k] for k in meta['candidates']}; FEATURES = meta['source_sets'][ARM]


def fit_predict(train, ev):
    task = {'model': MODEL, 'setting': SETTING, 'seed': SEED, 'features': FEATURES, 'train_indices': list(map(int, train)),
            'validation_indices': list(map(int, ev)), 'forbidden_indices': list(map(int, ev))}
    r, _ = transforms.fit_task(task, X, Y.loc[list(map(int, train))], inp['audit_view'], ftypes, grids, fixed, transforms, 512)
    return np.asarray(r['predictions'], float)


def inner_assignment(train_idx):
    counts = pd.Series(comp[train_idx]).value_counts(); order = sorted(counts.index, key=lambda g: (-counts[g], g)); loads, assign = [0] * INNER_K, {}
    for g in order:
        f = min(range(INNER_K), key=lambda k: (loads[k], k)); assign[g] = f; loads[f] += counts[g]
    return np.array([assign[g] for g in comp[train_idx]])


todo = sorted(set(comp)); todo = todo[:2] if ARGS.smoke else todo; t0 = time.time()
for n, c in enumerate(todo, 1):
    fp = OUT / f"fold_{hashlib.md5(c.encode()).hexdigest()[:10]}.json"
    if fp.exists():
        continue
    test = np.where(comp == c)[0]; train = np.where(comp != c)[0]; inner = inner_assignment(train); oof = np.zeros(len(train))
    for k in range(INNER_K):
        oof[inner == k] = fit_predict(train[inner != k], train[inner == k])
    res = np.abs(oof - Y.loc[train].to_numpy()); srt = np.sort(res)
    q = float(srt[min(len(srt), math.ceil((len(srt) + 1) * (1 - ALPHA_PI))) - 1])
    pred = fit_predict(train, test)
    fp.write_text(json.dumps({'component': c, 'q': q, 'test_idx': test.tolist(), 'pred': pred.tolist(), 'train_idx': train.tolist(),
                              'oof_abs_res': res.tolist(), 'inner_fold': inner.tolist()}))
    print(f'{ARGS.config} fold {n}/{len(todo)} ({time.time() - t0:.0f}s)', flush=True)
if ARGS.smoke:
    ok = all(np.isfinite(json.loads(p.read_text())['pred']).all() for p in OUT.glob('fold_*.json'))
    print('SMOKE OK finite:', ok, '(no performance numbers printed)')
else:
    (OUT / 'COMPLETE').write_text('complete'); print('complete')
