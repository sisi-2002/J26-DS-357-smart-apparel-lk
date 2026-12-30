"""Does XGBoost close the gap to ElasticNet when given the linear part?  Global scope, S6, no tuning on held-out
(mean over the grid settings).  Conditions: EN, XGB, EN+XGB(residual).  Residuals use EN in-sample train predictions."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as rt
inp = ni.build_all()
meta, X, G, y, parts, audit = inp['meta'], inp['X'], inp['G'], inp['y'], inp['partitions'], inp['audit_view']
S6 = meta['source_sets']['S6']; ftypes = {k: meta['types'][k] for k in meta['candidates']}
grids = meta['history']['inherited06c']['models']; fixed = meta['history']['inherited06c']['models_fixed_options']
def fit(model, s, train, pred_idx, yv, test, seed):
    task = {'model': model, 'setting': s, 'seed': seed, 'features': S6, 'train_indices': list(train),
            'validation_indices': list(pred_idx), 'forbidden_indices': list(test)}
    r, _ = rt.fit_task(task, X, yv.loc[list(train)], audit, ftypes, grids, fixed, rt, 512)
    return np.asarray(r['predictions'])
rows = []
for f in range(1, 6):
    p = parts[f - 1]; tr, te = p['train_indices'], p['test_indices']
    cm = rt.MarkerComplexity(tuple(tr), tuple(te), audit).fit(G.loc[tr]); eb = cm.transform(G.loc[te]).complexity_band.to_numpy()
    yt = y.loc[te].to_numpy(); seed = 20261019 + f - 1
    for se in range(len(grids['ElasticNet'])):
        en_te = fit('ElasticNet', se, tr, te, y, te, seed); en_tr = fit('ElasticNet', se, tr, tr, y, te, seed)
        resid = y.loc[tr] - pd.Series(en_tr, index=tr)
        for sx in range(len(grids['XGBoost'])):
            xg = fit('XGBoost', sx, tr, te, y, te, seed)
            st = np.clip(en_te + fit('XGBoost', sx, tr, te, resid, te, seed), 0, 100)
            for name, pr in (('ElasticNet', en_te), ('XGBoost', xg), ('EN+XGB residual', st)):
                for b in ('LOW', 'MEDIUM', 'HIGH', 'ALL'):
                    m = np.ones(len(te), bool) if b == 'ALL' else eb == b
                    rows.append(dict(fold=f, se=se, sx=sx, cond=name, band=b, err=float(np.abs(yt[m] - pr[m]).sum()), n=int(m.sum())))
    print('fold', f, flush=True)
d = pd.DataFrame(rows); d.to_csv(HERE / 'artifacts' / 'residual_stack_raw.csv', index=False)
# EN predictions do not depend on sx; every combo is weighted equally -> mean over settings
g = d.groupby(['band', 'cond']).agg(e=('err', 'sum'), n=('n', 'sum')); g['mae'] = g.e / g.n
t = g.mae.unstack('cond')[['ElasticNet', 'XGBoost', 'EN+XGB residual']].loc[['LOW', 'MEDIUM', 'HIGH', 'ALL']]
t.to_csv(HERE / 'artifacts' / 'residual_stack_summary.csv'); print(t.round(3).to_string())
