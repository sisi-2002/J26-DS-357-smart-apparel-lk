"""Post-hoc extra-columns sensitivity X8 -- see runs/PROTOCOL_data21_family_extras.md.  XGBoost setting 1."""
import json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as transforms
import exploratory_safety as safety
inp = ni.build_all(); meta, rows = inp['meta'], inp['rows']; X, y, audit, E = inp['X'], inp['y'], inp['audit_view'], inp['eligible']
S = meta['source_sets']; T = meta['types']
EX_CAD = ['CAD.markers_sharing_cut_plan_line']; EX_OPS = ['OPS.planned_net_consumption_yds']
EX_ERP_A = ['ERP.ratio_code', 'ERP.fabric_component_count', 'ERP.component_summary']; EX_ERP_CNT = ['ERP.cut_plan_line_count', 'ERP.marker_count', 'ERP.lay_count']
EXTRA_TEXT = {'ERP.ratio_code', 'ERP.component_summary'}; ALLX = EX_CAD + EX_OPS + EX_ERP_A + EX_ERP_CNT
assert all(c in E.columns for c in ALLX) and not (set(ALLX) & set(meta['candidates']))
X2 = X.copy()
for c in ALLX: X2[c] = E[c] if c in EXTRA_TEXT else pd.to_numeric(E[c], errors='coerce')
ft = {k: T[k] for k in meta['candidates']}; ft2 = dict(ft)
for c in ALLX: ft2[c] = 'text' if c in EXTRA_TEXT else 'number'
aud2 = dict(audit)
for c in ALLX: aud2[c] = {'classification': 'EXTRA_SENSITIVITY_TIMING_NOT_CONFIRMED', 'scientific_approval': 'NOT_APPROVED', 'mechanical_status': 'PASS', 'workflow': safety.MODE, 'timing_evidence': 'NOT_CONFIRMED', 'dependencies': [c]}
def arm_feats(arm, extras_cad, extras_ops, extras_erp):
    f = list(S[arm])
    if arm in ('S2', 'S4', 'S6', 'S7'): f += extras_cad
    if arm in ('S6', 'S7'): f += extras_ops
    if arm in ('S4', 'S7'): f += extras_erp
    return f
ARMS = ('S2', 'S4', 'S6', 'S7')
VARIANTS = {'V0': ([], [], []), 'Vx1': (EX_CAD, EX_OPS, EX_ERP_A + EX_ERP_CNT), 'Vx2': (EX_CAD, EX_OPS, EX_ERP_A)}
grids, fixed = meta['history']['inherited06c']['models'], meta['history']['inherited06c']['models_fixed_options']
fam = pd.Series({r['row_index']: r['group_id'] for r in rows}); N = len(rows); all_idx = sorted(fam.index); yv = y.to_numpy(float)
t0 = time.time(); reps = []
for r in range(5):
    P = {(v, a): np.full(N, np.nan) for v in VARIANTS for a in ARMS}; band = np.empty(N, dtype=object)
    for f in range(1, 6):
        d = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'outer_{f}.json')); test = [int(i) for i in d['test_indices']]; ts = set(test); train = [i for i in all_idx if i not in ts]; band[test] = d['bands']
        for v, (ec, eo, ee) in VARIANTS.items():
            for a in ARMS:
                feats = arm_feats(a, ec, eo, ee); XX, ftt, au = (X, ft, audit) if v == 'V0' else (X2, ft2, aud2)
                task = {'contract_sha': 'extras_posthoc', 'phase': 'OUTER_RESEARCH', 'outer_fold': f, 'scope': 'GLOBAL', 'model': 'XGBoost', 'source_set': a, 'setting': 1, 'seed': 20261019 + f - 1,
                        'features': feats, 'train_indices': train, 'validation_indices': test, 'forbidden_indices': test, 'locked_selection_sha256': 'none'}
                res, _ = transforms.fit_task(task, XX, y.loc[train], au, ftt, grids, fixed, transforms, 512); P[(v, a)][test] = res['predictions']
        print(f'[{time.time()-t0:6.0f}s] repeat {r} fold {f} done', flush=True)
    reps.append(dict(P=P, band=band))
fams = np.sort(fam.unique()); fi = {f: j for j, f in enumerate(fams)}; F = len(fams); fidx = fam.map(fi).to_numpy()
B = 4000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
def bm(R, scope): return np.ones(N, bool) if scope == 'overall' else (R['band'] == scope)
def diff_boot(scope, A, Bk):
    pts, boots = [], []
    for R in reps:
        m = bm(R, scope); n = np.zeros(F); s = np.zeros(F); np.add.at(n, fidx[m], 1)
        e = np.abs(R['P'][A] - yv) - np.abs(R['P'][Bk] - yv); np.add.at(s, fidx[m], e[m]); nb = n[draws].sum(1); pts.append(s.sum() / n.sum()); boots.append(s[draws].sum(1) / np.where(nb > 0, nb, 1))
    return float(np.mean(pts)), np.mean(boots, axis=0)
def row(label, pt, bt): lo, hi = np.percentile(bt, [2.5, 97.5]); return dict(item=label, estimate_pp=pt, ci_lo=lo, ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0))
out = []
for cid, scope, a, b in (('C1', 'MEDIUM', 'S2', 'S6'), ('C2', 'HIGH', 'S2', 'S6'), ('C3', 'HIGH', 'S2', 'S4')):
    g0, b0 = diff_boot(scope, ('V0', a), ('V0', b)); out.append(row(f'{cid} V0 gain ({a}-{b}, {scope})', g0, b0))
    for v in ('Vx1', 'Vx2'):
        g, bb = diff_boot(scope, (v, a), (v, b)); out.append(row(f'{cid} {v} gain', g, bb)); out.append(row(f'{cid} {v} change in gain (variant - V0)', g - g0, bb - b0))
for v in ('Vx1', 'Vx2'):
    for arm in ARMS:
        for scope in (('HIGH', 'MEDIUM', 'LOW', 'overall') if arm in ('S7', 'S6') else ('overall',)):
            pt, bt = diff_boot(scope, ('V0', arm), (v, arm)); out.append(row(f'{v} accuracy effect {arm} in {scope}: MAE(V0)-MAE({v}) (positive = variant better)', pt, bt))
res = pd.DataFrame(out); met = []
for (v, a) in reps[0]['P']:
    for scope in ('HIGH', 'MEDIUM', 'LOW', 'overall'):
        mae, r2 = [], []
        for R in reps:
            m = bm(R, scope); e = R['P'][(v, a)][m] - yv[m]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m] - yv[m].mean()) ** 2).sum())
        met.append(dict(variant=v, arm=a, scope=scope, MAE=np.mean(mae), R2=np.mean(r2)))
met = pd.DataFrame(met); adir = HERE / 'artifacts' / 'analysis'; res.to_csv(adir / 'extras_comparisons.csv', index=False); met.to_csv(adir / 'extras_metrics.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r_ in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.3f}' if isinstance(v, (float, np.floating)) else str(v) for v in r_) + ' |')
    return '\n'.join(L)
txt = ['# POST-HOC extra-columns sensitivity X8 (data 21, family-grouped folds; XGBoost setting 1; extras timing NOT confirmed)', '', 'Extras (8): ' + ', '.join(ALLX), '', 'Positive = larger gain / variant has lower MAE. 95% CI = family bootstrap (4000, seed 2026).', '', '## Metrics', '', md(met), '', '## Comparisons', '', md(res)]
(adir / 'extras.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt)); print('total seconds', round(time.time() - t0))
