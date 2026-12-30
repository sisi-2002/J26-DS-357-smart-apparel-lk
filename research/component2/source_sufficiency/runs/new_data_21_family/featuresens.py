"""Post-hoc feature-list sensitivity (a)(b)(c) -- see runs/PROTOCOL_data21_family_featuresens.md.  XGBoost setting 1."""
import json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as transforms
inp = ni.build_all(); meta, rows = inp['meta'], inp['rows']; X, y, audit = inp['X'], inp['y'], inp['audit_view']; E = inp['eligible']
c = list(meta['candidates']); T = meta['types']; S = meta['source_sets']; src = lambda k: k.split('.')[0]
fam_s = E['ERP.style_family'].astype(str)
empty = []
for k in c:
    s = X[k]; vc = s.value_counts(dropna=True); top = (vc.iloc[0] / s.notna().sum()) if len(vc) else 1.0
    if s.isna().mean() >= 0.95 or top >= 0.99: empty.append(k)
num = [k for k in c if T[k] in ('number', 'integer') and k not in empty and X[k].isna().mean() < 0.20]
M = pd.DataFrame({k: pd.to_numeric(X[k], errors='coerce') for k in num}); cm = M.corr(method='spearman').abs(); kept = []; dup = []
for k in num:
    hit = [q for q in kept if src(q) == src(k) and cm.loc[k, q] >= 0.98]
    (dup.append(k) if hit else kept.append(k))
A_REMOVE = set(empty + dup); B_REMOVE = set()
for k in c:
    if T[k] == 'text':
        s = X[k]; nf = pd.DataFrame({'v': s, 'f': fam_s}).dropna().groupby('v').f.nunique()
        if s.nunique(dropna=True) >= 50 and float((nf == 1).mean()) >= 0.80: B_REMOVE.add(k)
VARIANTS = {'V0': (set(), ('S2', 'S4', 'S6', 'S7')), 'Va': (A_REMOVE, ('S2', 'S4', 'S6', 'S7')), 'Vb': (B_REMOVE, ('S2', 'S4', 'S6', 'S7')),
            'Vc1': ({'ERP.unclaim_allowance_pct'}, ('S4', 'S7')), 'Vc2': ({'OPS.approved_defect_allowance_pct'}, ('S6', 'S7'))}
print('Va removed', len(A_REMOVE), '| Vb removed', len(B_REMOVE), flush=True)
ft = {k: T[k] for k in c}; grids, fixed = meta['history']['inherited06c']['models'], meta['history']['inherited06c']['models_fixed_options']
fam = pd.Series({r['row_index']: r['group_id'] for r in rows}); N = len(rows); all_idx = sorted(fam.index); yv = y.to_numpy(float)
t0 = time.time(); reps = []
for r in range(5):
    P = {(v, a): np.full(N, np.nan) for v, (_, arms) in VARIANTS.items() for a in arms}; band = np.empty(N, dtype=object)
    for f in range(1, 6):
        d = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'outer_{f}.json')); test = [int(i) for i in d['test_indices']]; ts = set(test); train = [i for i in all_idx if i not in ts]; band[test] = d['bands']
        for v, (rem, arms) in VARIANTS.items():
            for a in arms:
                feats = [k for k in S[a] if k not in rem]
                task = {'contract_sha': 'featuresens_posthoc', 'phase': 'OUTER_RESEARCH', 'outer_fold': f, 'scope': 'GLOBAL', 'model': 'XGBoost', 'source_set': a, 'setting': 1, 'seed': 20261019 + f - 1,
                        'features': feats, 'train_indices': train, 'validation_indices': test, 'forbidden_indices': test, 'locked_selection_sha256': 'none'}
                res, _ = transforms.fit_task(task, X, y.loc[train], audit, ft, grids, fixed, transforms, 512); P[(v, a)][test] = res['predictions']
        print(f'[{time.time()-t0:6.0f}s] repeat {r} fold {f} done', flush=True)
    reps.append(dict(P=P, band=band))
fams = np.sort(fam.unique()); fi = {f: j for j, f in enumerate(fams)}; F = len(fams); fidx = fam.map(fi).to_numpy()
B = 4000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
def key(v, a): return (v, a) if (v, a) in reps[0]['P'] else ('V0', a)
def bm(R, scope): return np.ones(N, bool) if scope == 'overall' else (R['band'] == scope)
def diff_boot(scope, A, Bk):
    pts, boots = [], []
    for R in reps:
        m = bm(R, scope); n = np.zeros(F); s = np.zeros(F); np.add.at(n, fidx[m], 1)
        e = np.abs(R['P'][A] - yv) - np.abs(R['P'][Bk] - yv); np.add.at(s, fidx[m], e[m]); nb = n[draws].sum(1); pts.append(s.sum() / n.sum()); boots.append(s[draws].sum(1) / np.where(nb > 0, nb, 1))
    return float(np.mean(pts)), np.mean(boots, axis=0)
def row(label, pt, bt): lo, hi = np.percentile(bt, [2.5, 97.5]); return dict(item=label, estimate_pp=pt, ci_lo=lo, ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0))
out = []
CON = [('C1', 'MEDIUM', 'S2', 'S6'), ('C2', 'HIGH', 'S2', 'S6'), ('C3', 'HIGH', 'S2', 'S4')]
for cid, scope, a, b in CON:
    g0, b0 = diff_boot(scope, ('V0', a), ('V0', b)); out.append(row(f'{cid} V0 gain ({a}-{b}, {scope})', g0, b0))
    for v in ('Va', 'Vb', 'Vc1', 'Vc2'):
        ka, kb = key(v, a), key(v, b)
        if ka == ('V0', a) and kb == ('V0', b): continue
        g, bb = diff_boot(scope, ka, kb); out.append(row(f'{cid} {v} gain', g, bb)); out.append(row(f'{cid} {v} change in gain (variant - V0)', g - g0, bb - b0))
for v in ('Va', 'Vb', 'Vc1', 'Vc2'):
    for arm in ('S7', 'S6', 'S4', 'S2'):
        if (v, arm) not in reps[0]['P']: continue
        for scope in (('HIGH', 'MEDIUM', 'LOW', 'overall') if arm in ('S7', 'S6') else ('overall',)):
            pt, bt = diff_boot(scope, ('V0', arm), (v, arm)); out.append(row(f'{v} accuracy effect {arm} in {scope}: MAE(V0)-MAE({v}) (positive = variant better)', pt, bt))
res = pd.DataFrame(out); met = []
for (v, a) in reps[0]['P']:
    for scope in ('HIGH', 'MEDIUM', 'LOW', 'overall'):
        mae, r2 = [], []
        for R in reps:
            m = bm(R, scope); e = R['P'][(v, a)][m] - yv[m]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m] - yv[m].mean()) ** 2).sum())
        met.append(dict(variant=v, arm=a, scope=scope, MAE=np.mean(mae), R2=np.mean(r2)))
met = pd.DataFrame(met); adir = HERE / 'artifacts' / 'analysis'; res.to_csv(adir / 'featuresens_comparisons.csv', index=False); met.to_csv(adir / 'featuresens_metrics.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r_ in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.3f}' if isinstance(v, (float, np.floating)) else str(v) for v in r_) + ' |')
    return '\n'.join(L)
txt = ['# POST-HOC feature-list sensitivity (data 21, family-grouped folds; XGBoost setting 1)', '', f'Va removed {len(A_REMOVE)}: ' + ', '.join(sorted(A_REMOVE)), '', f'Vb removed {len(B_REMOVE)}: ' + ', '.join(sorted(B_REMOVE)), '',
       'Positive estimate = larger gain / variant has lower MAE. 95% CI = family bootstrap (4000, seed 2026).', '', '## Metrics (mean over 5 repeats)', '', md(met), '', '## Comparisons', '', md(res)]
(adir / 'featuresens.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt)); print('total seconds', round(time.time() - t0))
