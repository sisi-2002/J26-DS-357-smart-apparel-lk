"""Diagnostic: is XGBoost just under-tuned? Global scope, S6, outer folds; several configs vs ElasticNet.
All configs are reported (nothing chosen on held-out here); this is a probe, not a selection."""
import sys, copy
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as rt
inp = ni.build_all()
meta, X, G, y, parts, audit = inp['meta'], inp['X'], inp['G'], inp['y'], inp['partitions'], inp['audit_view']
S6 = meta['source_sets']['S6']; ft = {k: meta['types'][k] for k in meta['candidates']}
grids = copy.deepcopy(meta['history']['inherited06c']['models']); fixed = meta['history']['inherited06c']['models_fixed_options']
base = {'tree_method': 'hist', 'device': 'cpu'}
CFG = {
 'orig d3 n100':            {**base, 'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.05},
 'orig d5 n100':            {**base, 'n_estimators': 100, 'max_depth': 5, 'learning_rate': 0.05},
 'd3 n600 lr.05':           {**base, 'n_estimators': 600, 'max_depth': 3, 'learning_rate': 0.05},
 'd4 n600 lr.05':           {**base, 'n_estimators': 600, 'max_depth': 4, 'learning_rate': 0.05},
 'd3 n1500 lr.03 sub.8 col.8': {**base, 'n_estimators': 1500, 'max_depth': 3, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8},
 'd4 n1500 lr.03 sub.8 col.8 l2=5': {**base, 'n_estimators': 1500, 'max_depth': 4, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_lambda': 5},
 'gblinear n500 (linear booster)': {'booster': 'gblinear', 'n_estimators': 500, 'learning_rate': 0.5},
}
rows = []
for f in range(1, 6):
    p = parts[f - 1]; tr, te = p['train_indices'], p['test_indices']
    cm = rt.MarkerComplexity(tuple(tr), tuple(te), audit).fit(G.loc[tr]); eb = cm.transform(G.loc[te]).complexity_band.to_numpy()
    yt = y.loc[te].to_numpy(); seed = 20261019 + f - 1
    runs = [('ElasticNet a=.01', 'ElasticNet', {'alpha': 0.01, 'l1_ratio': 0.5}), ('ElasticNet a=.1', 'ElasticNet', {'alpha': 0.1, 'l1_ratio': 0.5})] + [(k, 'XGBoost', v) for k, v in CFG.items()]
    for name, model, params in runs:
        grids[model] = [params]
        task = {'model': model, 'setting': 0, 'seed': seed, 'features': S6, 'train_indices': tr, 'validation_indices': te, 'forbidden_indices': te}
        pr = np.asarray(rt.fit_task(task, X, y.loc[tr], audit, ft, grids, fixed, rt, 512)[0]['predictions'])
        for b in ('LOW', 'MEDIUM', 'HIGH', 'ALL'):
            m = np.ones(len(te), bool) if b == 'ALL' else eb == b
            rows.append(dict(cfg=name, band=b, err=float(np.abs(yt[m] - pr[m]).sum()), n=int(m.sum())))
    print('fold', f, flush=True)
d = pd.DataFrame(rows); g = d.groupby(['cfg', 'band']).agg(e=('err', 'sum'), n=('n', 'sum')); g['mae'] = g.e / g.n
t = g.mae.unstack('band')[['LOW', 'MEDIUM', 'HIGH', 'ALL']]
order = [r[0] for r in runs]; t = t.loc[order]; t.to_csv(HERE / 'artifacts' / 'xgb_tuning_probe.csv'); print(t.round(3).to_string())
