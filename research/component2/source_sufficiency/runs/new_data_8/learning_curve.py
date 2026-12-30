"""Learning curve: global XGBoost S6 (setting 1 = the model selected for new data 8) held-out MAE vs number of
TRAINING STYLES, same outer folds, reported per complexity band.  Adapted from runs/new_data_3/learning_curve.py
(ElasticNet) - only the model, the style counts and the output names differ."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as rt
inp = ni.build_all()
meta, X, G, y, parts, audit, rows = inp['meta'], inp['X'], inp['G'], inp['y'], inp['partitions'], inp['audit_view'], inp['rows']
S6 = meta['source_sets']['S6']; ft = {k: meta['types'][k] for k in meta['candidates']}
grids = meta['history']['inherited06c']['models']; fixed = meta['history']['inherited06c']['models_fixed_options']
style = {r['row_index']: r['group_id'] for r in rows}
KS = (10, 20, 40, 80, 120)
SETTING = 1
rng = np.random.default_rng(11); REPS = 3; out = []
for f in range(1, 6):
    p = parts[f - 1]; tr, te = p['train_indices'], p['test_indices']
    cm = rt.MarkerComplexity(tuple(tr), tuple(te), audit).fit(G.loc[tr]); eb = cm.transform(G.loc[te]).complexity_band.to_numpy()
    st = np.array(sorted({style[i] for i in tr})); yt = y.loc[te].to_numpy()
    for k in KS + (len(st),):
        for r in range(1 if k == len(st) else REPS):
            keep = set(rng.choice(st, k, replace=False)) if k < len(st) else set(st)
            sub = [i for i in tr if style[i] in keep]
            task = {'model': 'XGBoost', 'setting': SETTING, 'seed': 20261019 + f - 1, 'features': S6, 'train_indices': sub,
                    'validation_indices': te, 'forbidden_indices': te}
            pr = np.asarray(rt.fit_task(task, X, y.loc[sub], audit, ft, grids, fixed, rt, 512)[0]['predictions'])
            for b in ('LOW', 'MEDIUM', 'HIGH', 'UNKNOWN', 'ALL'):
                m = np.ones(len(te), bool) if b == 'ALL' else eb == b
                out.append(dict(fold=f, k=k if k < len(st) else 'full', band=b, err=float(np.abs(yt[m] - pr[m]).sum()), n=int(m.sum()), train_lays=len(sub)))
    print('fold', f, flush=True)
d = pd.DataFrame(out); (HERE / 'artifacts').mkdir(exist_ok=True)
d.to_csv(HERE / 'artifacts' / 'learning_curve_xgb_raw.csv', index=False)
g = d.groupby(['band', 'k']).agg(e=('err', 'sum'), n=('n', 'sum'), lays=('train_lays', 'mean')); g['mae'] = g.e / g.n
t = g.mae.unstack('band')[['LOW', 'MEDIUM', 'HIGH', 'UNKNOWN', 'ALL']]; t['mean_train_lays'] = g.lays.groupby('k').mean()
t = t.reindex(list(KS) + ['full']); t.to_csv(HERE / 'artifacts' / 'learning_curve_xgb_summary.csv'); print(t.round(3).to_string())
