"""Post-hoc XGBoost setting sensitivity -- see runs/PROTOCOL_data21_family_settingsens.md.  Family-grouped locked outer folds, XGBoost only."""
import json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as transforms
inp = ni.build_all(); meta, rows = inp['meta'], inp['rows']; X, y, audit = inp['X'], inp['y'], inp['audit_view']
c = list(meta['candidates']); T = meta['types']; S = meta['source_sets']
ft = {k: T[k] for k in c}; fixed = meta['history']['inherited06c']['models_fixed_options']
BASE = {'learning_rate': 0.05, 'tree_method': 'hist', 'device': 'cpu'}
SETTINGS = {'T100d5': dict(n_estimators=100, max_depth=5)}   # control = locked setting 1
for d in (3, 5, 7):
    for m in (1, 5): SETTINGS[f'T200d{d}m{m}'] = dict(n_estimators=200, max_depth=d, min_child_weight=m)
grids = {'XGBoost': {k: {**BASE, **v} for k, v in SETTINGS.items()}}
ARMS = ('S2', 'S4', 'S6')
fam = pd.Series({r['row_index']: r['group_id'] for r in rows}); N = len(rows); all_idx = sorted(fam.index); yv = y.to_numpy(float)
t0 = time.time(); reps = []
for r in range(5):
    P = {(s, a): np.full(N, np.nan) for s in SETTINGS for a in ARMS}; band = np.empty(N, dtype=object)
    for f in range(1, 6):
        d = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'outer_{f}.json')); test = [int(i) for i in d['test_indices']]; ts = set(test)
        train = [i for i in all_idx if i not in ts]; band[test] = d['bands']
        for s in SETTINGS:
            for a in ARMS:
                task = {'contract_sha': 'settingsens_posthoc', 'phase': 'OUTER_RESEARCH', 'outer_fold': f, 'scope': 'GLOBAL', 'model': 'XGBoost', 'source_set': a, 'setting': s,
                        'seed': 20261019 + f - 1, 'features': list(S[a]), 'train_indices': train, 'validation_indices': test, 'forbidden_indices': test, 'locked_selection_sha256': 'none'}
                res, _ = transforms.fit_task(task, X, y.loc[train], audit, ft, grids, fixed, transforms, 512); P[(s, a)][test] = res['predictions']
        print(f'[{time.time()-t0:6.0f}s] repeat {r} fold {f} done', flush=True)
    reps.append(dict(P=P, band=band))
fams = np.sort(fam.unique()); fi = {f: j for j, f in enumerate(fams)}; F = len(fams); fidx = fam.map(fi).to_numpy()
B = 4000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
def bm(R, scope): return np.ones(N, bool) if scope == 'overall' else (R['band'] == scope)
def diff_boot(scope, A, Bk):
    pts, boots = [], []
    for R in reps:
        m = bm(R, scope); n = np.zeros(F); s_ = np.zeros(F); np.add.at(n, fidx[m], 1)
        e = np.abs(R['P'][A] - yv) - np.abs(R['P'][Bk] - yv); np.add.at(s_, fidx[m], e[m]); nb = n[draws].sum(1); pts.append(s_.sum() / n.sum()); boots.append(s_[draws].sum(1) / np.where(nb > 0, nb, 1))
    return float(np.mean(pts)), np.mean(boots, axis=0)
def row(label, pt, bt): lo, hi = np.percentile(bt, [2.5, 97.5]); return dict(item=label, estimate_pp=pt, ci_lo=lo, ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0))
CON = [('C1', 'MEDIUM', 'S2', 'S6'), ('C2', 'HIGH', 'S2', 'S6'), ('C3', 'HIGH', 'S2', 'S4')]
out = []; gains = {}
for cid, scope, a, b in CON:
    g0, b0 = diff_boot(scope, ('T100d5', a), ('T100d5', b)); gains[(cid, 'T100d5')] = (g0, b0); out.append(row(f'{cid} T100d5 gain ({a}-{b}, {scope}) [control]', g0, b0))
    for s in SETTINGS:
        if s == 'T100d5': continue
        g, bb = diff_boot(scope, (s, a), (s, b)); gains[(cid, s)] = (g, bb)
        out.append(row(f'{cid} {s} gain', g, bb)); out.append(row(f'{cid} {s} change in gain (setting - control)', g - g0, bb - b0))
for s in SETTINGS:
    if s == 'T100d5': continue
    for arm in ARMS:
        for scope in ('HIGH', 'MEDIUM', 'LOW', 'overall'):
            pt, bt = diff_boot(scope, ('T100d5', arm), (s, arm)); out.append(row(f'{s} accuracy effect {arm} in {scope}: MAE(control)-MAE({s}) (positive = setting better)', pt, bt))
res = pd.DataFrame(out); met = []
for (s, a) in reps[0]['P']:
    for scope in ('HIGH', 'MEDIUM', 'LOW', 'overall'):
        mae, r2 = [], []
        for R in reps:
            m = bm(R, scope); e = R['P'][(s, a)][m] - yv[m]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m] - yv[m].mean()) ** 2).sum())
        met.append(dict(setting=s, arm=a, scope=scope, MAE=np.mean(mae), R2=np.mean(r2)))
met = pd.DataFrame(met)
summ = []
for s in SETTINGS:
    ok = []
    for cid, _, _, _ in CON:
        g, bb = gains[(cid, s)]; lo = np.percentile(bb, 2.5); ok.append(bool(lo > 0))
    summ.append(dict(setting=s, **{cid + '_gain': gains[(cid, s)][0] for cid, *_ in CON}, **{cid + '_ci_excludes_0_positive': o for (cid, *_), o in zip(CON, ok)}, all_three=bool(all(ok))))
summ = pd.DataFrame(summ)
adir = HERE / 'artifacts' / 'analysis'; res.to_csv(adir / 'settingsens_comparisons.csv', index=False); met.to_csv(adir / 'settingsens_metrics.csv', index=False); summ.to_csv(adir / 'settingsens_summary.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r_ in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.3f}' if isinstance(v, (float, np.floating)) else str(v) for v in r_) + ' |')
    return '\n'.join(L)
txt = ['# POST-HOC XGBoost setting sensitivity (data 21, family-grouped folds)', '',
       'Control T100d5 = locked setting 1 (trees 100, depth 5, lr 0.05). Other settings: trees 200, lr 0.05, depth {3,5,7} x min_child_weight {1,5}.',
       'ALL six settings are reported; none is selected. Positive estimate = larger gain / setting has lower MAE. 95% CI = family bootstrap (4000, seed 2026), descriptive, no multiplicity correction.', '',
       '## Summary: do C1-C3 hold under each setting?', '', md(summ), '', '## Metrics (mean over 5 repeats)', '', md(met), '', '## Comparisons', '', md(res)]
(adir / 'settingsens.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt)); print('total seconds', round(time.time() - t0))
