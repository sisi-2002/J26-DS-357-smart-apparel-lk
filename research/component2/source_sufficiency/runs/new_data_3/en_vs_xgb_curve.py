"""Does more data let XGBoost catch ElasticNet?  Global, S6; training styles k varied; same outer folds.
ElasticNet (alpha .1,l1 .9 and .03/.5 averaged) vs XGBoost (600 trees, depth 3/4 averaged)."""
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
fixed = {**meta['history']['inherited06c']['models_fixed_options']}; fixed['ElasticNet'] = {**fixed['ElasticNet'], 'max_iter': 50000}
style = {r['row_index']: r['group_id'] for r in rows}
base = {'tree_method': 'hist', 'device': 'cpu'}
MODELS = {'ElasticNet': [('ElasticNet', {'alpha': 0.1, 'l1_ratio': 0.9}), ('ElasticNet', {'alpha': 0.03, 'l1_ratio': 0.5})],
          'XGBoost': [('XGBoost', {**base, 'n_estimators': 600, 'max_depth': 3, 'learning_rate': 0.05}), ('XGBoost', {**base, 'n_estimators': 600, 'max_depth': 4, 'learning_rate': 0.05})]}
rng = np.random.default_rng(5); out = []
for f in range(1, 6):
    p = parts[f - 1]; tr, te = p['train_indices'], p['test_indices']; yt = y.loc[te].to_numpy()
    st = np.array(sorted({style[i] for i in tr}))
    for k in (20, 40, 80, 120, len(st)):
        for r in range(1 if k == len(st) else 2):
            keep = set(rng.choice(st, k, replace=False)) if k < len(st) else set(st)
            sub = [i for i in tr if style[i] in keep]
            for name, cfgs in MODELS.items():
                for model, params in cfgs:
                    task = {'model': model, 'setting': 0, 'seed': 20261019 + f - 1, 'features': S6, 'train_indices': sub, 'validation_indices': te, 'forbidden_indices': te}
                    pr = np.asarray(rt.fit_task(task, X, y.loc[sub], audit, ft, {model: [params]}, fixed, rt, 512)[0]['predictions'])
                    out.append(dict(model=name, k=k if k < len(st) else len(st), err=float(np.abs(yt - pr).sum()), n=len(te)))
    print('fold', f, flush=True)
d = pd.DataFrame(out); g = d.groupby(['model', 'k']).agg(e=('err', 'sum'), n=('n', 'sum')); g['mae'] = g.e / g.n
t = g.mae.unstack('model'); t['gap_XGB_minus_EN'] = t.XGBoost - t.ElasticNet
t.to_csv(HERE / 'artifacts' / 'en_vs_xgb_curve.csv'); print(t.round(3).to_string())
