"""Training-size control: is the specialist disadvantage just fewer training lays?
Per outer fold & band: SPECIALIST (band train rows, n_b), GLOBAL_MATCHED (n_b rows drawn at random
from the whole outer-training set, 5 repeats), GLOBAL_FULL.  All evaluated on the band's held-out rows.
Same S6 features, same fit_task, same two grid settings (mean over settings, no tuning on held-out).
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as rt

BANDS = ('LOW', 'MEDIUM', 'HIGH'); REPS = 5
inp = ni.build_all()
meta, X, G, y, parts, audit = inp['meta'], inp['X'], inp['G'], inp['y'], inp['partitions'], inp['audit_view']
S6 = meta['source_sets']['S6']
ftypes = {k: meta['types'][k] for k in meta['candidates']}
grids = meta['history']['inherited06c']['models']; fixed = meta['history']['inherited06c']['models_fixed_options']

def fit(model, setting, f, train, test, seed):
    task = {'model': model, 'setting': setting, 'seed': seed, 'features': S6,
            'train_indices': list(train), 'validation_indices': list(test), 'forbidden_indices': list(test)}
    r, _ = rt.fit_task(task, X, y.loc[list(train)], audit, ftypes, grids, fixed, rt, 512)
    return np.asarray(r['predictions'])

rng = np.random.default_rng(20261019)
rows = []
for f in range(1, 6):
    p = parts[f - 1]; tr, te = p['train_indices'], p['test_indices']
    cm = rt.MarkerComplexity(tuple(tr), tuple(te), audit).fit(G.loc[tr])
    tb = cm.transform(G.loc[tr]).complexity_band.to_numpy(); eb = cm.transform(G.loc[te]).complexity_band.to_numpy()
    for model in ('ElasticNet', 'XGBoost'):
        for s in range(len(grids[model])):
            full_pred = None
            for b in BANDS:
                bt = [i for i, k in zip(tr, tb == b) if k]; ev = [i for i, k in zip(te, eb == b) if k]
                yt = y.loc[ev].to_numpy()
                def rec(cond, pred, n):
                    rows.append(dict(fold=f, model=model, setting=s, band=b, cond=cond, n_train=n, n_test=len(ev),
                                     abs_err_sum=float(np.abs(yt - pred).sum())))
                rec('SPECIALIST', fit(model, s, f, bt, ev, 20261019 + f - 1), len(bt))
                for r in range(REPS):
                    sub = list(rng.choice(tr, size=len(bt), replace=False))
                    rec('GLOBAL_MATCHED', fit(model, s, f, sub, ev, 20261019 + f - 1), len(bt))
                rec('GLOBAL_FULL', fit(model, s, f, tr, ev, 20261019 + f - 1), len(tr))
    print('fold', f, 'done', flush=True)
d = pd.DataFrame(rows)
d.to_csv(HERE / 'artifacts' / 'size_control_raw.csv', index=False)
g = d.groupby(['model', 'band', 'cond']).agg(err=('abs_err_sum', 'sum'), n=('n_test', 'sum'), ntrain=('n_train', 'mean')).reset_index()
g['mae'] = g.err / g.n
# err/n double counts across repeats & settings equally -> mean MAE; fine for comparison
out = g.pivot_table(index=['model', 'band'], columns='cond', values='mae')[['SPECIALIST', 'GLOBAL_MATCHED', 'GLOBAL_FULL']]
out['train_n_spec'] = g[g.cond == 'SPECIALIST'].set_index(['model', 'band']).ntrain
out['train_n_full'] = g[g.cond == 'GLOBAL_FULL'].set_index(['model', 'band']).ntrain
out.to_csv(HERE / 'artifacts' / 'size_control_summary.csv')
print(out.round(3).to_string())
