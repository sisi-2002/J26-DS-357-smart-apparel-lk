"""Novelty 1 v2 on data 22 -- all rules identical to runs/PROTOCOL_data21_novelty1_v2.md (family-COMPONENT grouped, 98 features, XGBoost trees 200 depth 5); only the input data differs. See runs/PROTOCOL_data22_novelty1_v2.md."""
import json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as transforms

REM21 = {'CAD.grain_rule', 'CAD.marker_mode', 'CAD.nap_rule', 'CAD.rotation_allowed', 'ERP.size_12_code', 'ERP.size_13_code', 'ERP.size_14_code',
         'OPS.cutting_machine_class', 'OPS.cutting_table_id', 'OPS.operator_group', 'OPS.pre_cut_inspection_flag', 'OPS.shade_inspection_state', 'OPS.shift_plan',
         'OPS.spreading_mode', 'CAD.marker_length_cm', 'CAD.marker_length_m', 'CAD.marker_piece_density_m2', 'CAD.net_consumption_yds_per_pc',
         'CAD.total_piece_area_cm2', 'ERP.order_quantity_pcs', 'ERP.total_planned_consumption_yds'}
assert len(REM21) == 21
LISTS = {'L98': REM21 | {'OPS.approved_defect_allowance_pct'},            # main: allowance kept in ERP only
         'L120': set(),                                                     # original list (allowance in both sources)
         'L98ops': REM21 | {'ERP.unclaim_allowance_pct'}}                   # allowance kept in OPS only
BASE = {'learning_rate': 0.05, 'tree_method': 'hist', 'device': 'cpu'}
SETTINGS = {f'T200d{d}m{m}': dict(n_estimators=200, max_depth=d, min_child_weight=m) for d in (3, 5, 7) for m in (1, 5)}
MAIN = 'T200d5m1'
grids = {'XGBoost': {k: {**BASE, **v} for k, v in SETTINGS.items()}}
ARMS = ('S2', 'S4', 'S6')
CON = [('C1', 'MEDIUM', 'S2', 'S6'), ('C2', 'HIGH', 'S2', 'S6'), ('C3', 'HIGH', 'S2', 'S4')]

inp = ni.build_all(); meta = inp['meta']; E = inp['eligible']; X = inp['X']; G = inp['G']; y = inp['y']; audit = inp['audit_view']
S = meta['source_sets']; cand = list(meta['candidates']); T = meta['types']; ft = {k: T[k] for k in cand}
fixed = meta['history']['inherited06c']['models_fixed_options']; N = len(E); yv = y.to_numpy(float)
assert all(k in cand for k in REM21 | {'OPS.approved_defect_allowance_pct', 'ERP.unclaim_allowance_pct'})
# ---- groups = family components (families linked through shared style_id) ----
st = E['ERP.style_id'].astype(str).to_numpy(); fm = E['ERP.style_family'].astype(str)
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for s_, g_ in pd.DataFrame({'s': st, 'f': fm.to_numpy()}).drop_duplicates().groupby('s'):
    fs = list(g_.f)
    for q in fs[1:]: par[find(q)] = find(fs[0])
comp = fm.map(find).astype(str).to_numpy(); comps = np.sort(np.unique(comp)); F = len(comps); cidx = pd.Series(comp).map({c: j for j, c in enumerate(comps)}).to_numpy()
assert F >= 2, F   # data 21 had 66 components; the count is data-dependent and is printed below before CV starts
stage08 = ni._load(ni.WORK / 'stages/08_outer_grouped_cv/run.py', 'orig_stage08')
print('GROUPS (family components):', F, '| families:', fm.nunique(), '| styles:', len(set(st)), '| lays', N, flush=True)

def fit(variant, setting, arm, train, test, f):
    feats = [k for k in S[arm] if k not in LISTS[variant]]
    task = {'contract_sha': 'novelty1_v2', 'phase': 'OUTER_RESEARCH', 'outer_fold': f, 'scope': 'GLOBAL', 'model': 'XGBoost', 'source_set': arm, 'setting': setting,
            'seed': 20261019 + f - 1, 'features': feats, 'train_indices': train, 'validation_indices': test, 'forbidden_indices': test, 'locked_selection_sha256': 'none'}
    res, _ = transforms.fit_task(task, X, y.loc[train], audit, ft, grids, fixed, transforms, 512)
    return np.clip(np.asarray(res['predictions'], float), 0, 100)

JOBS = [('L98', s, a) for s in SETTINGS for a in ARMS] + [('L120', MAIN, a) for a in ARMS] + [('L98ops', MAIN, a) for a in ('S4', 'S6')]
t0 = time.time(); reps = []
for r in range(5):
    folds = np.asarray(stage08.balanced_folds(list(comp), stage08.SEED + 1000 * r))
    P = {j: np.full(N, np.nan) for j in JOBS}; band = np.empty(N, dtype=object); base = np.full(N, np.nan)
    for f in range(1, 6):
        test = [int(i) for i in np.where(folds == f)[0]]; ts = set(test); train = [i for i in range(N) if i not in ts]
        assert not (set(st[test]) & set(st[train])) and not (set(comp[test]) & set(comp[train]))
        cm = transforms.MarkerComplexity(tuple(train), tuple(test), audit).fit(G.loc[train])
        band[test] = cm.transform(G.loc[test]).complexity_band.to_numpy(); base[test] = float(np.median(yv[train]))
        for (v, s, a) in JOBS: P[(v, s, a)][test] = fit(v, s, a, train, test, f)
        print(f'[{time.time()-t0:6.0f}s] repeat {r} fold {f} done', flush=True)
    reps.append(dict(P=P, band=band, base=base))

B = 20000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
def bm(R, scope): return np.ones(N, bool) if scope == 'overall' else (R['band'] == scope)
def gain(scope, A, Bk, keep=None, boot=True):
    pts, boots = [], []
    for R in reps:
        m = bm(R, scope) & (np.ones(N, bool) if keep is None else keep); n = np.zeros(F); s_ = np.zeros(F); np.add.at(n, cidx[m], 1)
        e = np.abs(R['P'][A] - yv) - np.abs(R['P'][Bk] - yv); np.add.at(s_, cidx[m], e[m]); pts.append(s_.sum() / n.sum())
        if boot: nb = n[draws].sum(1); boots.append(s_[draws].sum(1) / np.where(nb > 0, nb, 1))
    return float(np.mean(pts)), (np.mean(boots, axis=0) if boot else None)
def pval(bt): return float(min(1.0, 2 * min((np.sum(bt <= 0) + 1) / (B + 1), (np.sum(bt >= 0) + 1) / (B + 1))))
def row(label, pt, bt):
    lo, hi = np.percentile(bt, [2.5, 97.5]); return dict(item=label, estimate_pp=pt, ci_lo=lo, ci_hi=hi, p_two_sided=pval(bt), ci_excludes_0=bool(lo > 0 or hi < 0))

# ---- confirmatory ----
conf = []; g0 = {}
for cid, scope, a, b in CON:
    pt, bt = gain(scope, ('L98', MAIN, a), ('L98', MAIN, b)); g0[cid] = (pt, bt); conf.append(dict(contrast=cid, band=scope, comparison=f'{a}-{b}', **row(cid, pt, bt)))
conf = pd.DataFrame(conf).drop(columns='item'); order = np.argsort(conf.p_two_sided.to_numpy()); adj = np.empty(3); run_max = 0.0
for rank, k in enumerate(order): run_max = max(run_max, (3 - rank) * conf.p_two_sided.iloc[k]); adj[k] = min(1.0, run_max)
conf['p_holm'] = adj; conf['CONFIRMED'] = (conf.p_holm < 0.05) & (conf.ci_lo > 0)
# ---- exploratory ----
ex = []
for s in SETTINGS:                                                           # 5.1 settings sensitivity (all six reported)
    for cid, scope, a, b in CON:
        pt, bt = gain(scope, ('L98', s, a), ('L98', s, b)); ex.append(row(f'[5.1 setting {s}] {cid} gain', pt, bt))
for v in ('L120', 'L98ops'):                                                 # 5.2 feature-list sensitivity
    for cid, scope, a, b in CON:
        ka, kb = (v, MAIN, a), (v, MAIN, b)
        ka = ka if ka in reps[0]['P'] else ('L98', MAIN, a); kb = kb if kb in reps[0]['P'] else ('L98', MAIN, b)   # arms not refitted in a variant are identical to main
        if ka[0] == 'L98' and kb[0] == 'L98': continue
        pt, bt = gain(scope, ka, kb); ex.append(row(f'[5.2 list {v}] {cid} gain', pt, bt)); ex.append(row(f'[5.2 list {v}] {cid} change vs main', pt - g0[cid][0], bt - g0[cid][1]))
q99, q95 = np.percentile(yv, [99, 95]); area = pd.to_numeric(E['OPS.lay_spread_area_m2'], errors='coerce').to_numpy(); gsm = pd.to_numeric(E['ERP.primary_fabric_gsm'], errors='coerce').to_numpy()
kg = pd.to_numeric(E['OPS.actual_waste_kg'], errors='coerce').to_numpy(); implied = area * gsm / 1000 * yv / 100; rel = np.abs(kg - implied) / np.where(kg > 0, kg, np.nan)
flag = np.where(np.isnan(rel), False, rel > 0.01); plot = E['CAD.marker_file_ref'].notna().to_numpy()
pd.DataFrame({'lay_uid': E['OPS.lay_uid'].to_numpy(), 'waste_pct': yv, 'actual_waste_kg': kg, 'implied_kg': implied, 'rel_diff': rel, 'flag_gt_1pct': flag})[flag | np.isnan(rel)].to_csv(HERE / 'artifacts' / 'novelty1_v2' / 'novelty1_v2_waste_kg_mismatch.csv', index=False)
for label, keep in (('drop waste > p99', yv <= q99), ('drop waste > p95', yv <= q95), ('only lays with a plot file', plot), ('drop waste_kg-mismatch lays', ~flag)):   # 5.3 / 5.5
    for cid, scope, a, b in CON:
        pt, bt = gain(scope, ('L98', MAIN, a), ('L98', MAIN, b), keep=keep); ex.append(row(f'[5.3 {label}] {cid} gain', pt, bt))
loco = {cid: [] for cid, *_ in CON}
for j in range(F):
    keep = cidx != j
    for cid, scope, a, b in CON: loco[cid].append(gain(scope, ('L98', MAIN, a), ('L98', MAIN, b), keep=keep, boot=False)[0])
for cid in loco: ex.append(dict(item=f'[5.3 leave-one-component-out] {cid} gain min / max over 66 components', estimate_pp=min(loco[cid]), ci_lo=min(loco[cid]), ci_hi=max(loco[cid]), p_two_sided=np.nan, ci_excludes_0=bool(min(loco[cid]) > 0)))
ex = pd.DataFrame(ex)
met = []
for (v, s, a) in reps[0]['P']:
    for scope in ('HIGH', 'MEDIUM', 'LOW', 'overall'):
        mae, r2 = [], []
        for R in reps:
            m = bm(R, scope); e = R['P'][(v, s, a)][m] - yv[m]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m] - yv[m].mean()) ** 2).sum())
        met.append(dict(list=v, setting=s, arm=a, scope=scope, MAE=np.mean(mae), R2=np.mean(r2)))
for scope in ('HIGH', 'MEDIUM', 'LOW', 'overall'): met.append(dict(list='-', setting='median baseline', arm='-', scope=scope, MAE=np.mean([np.abs(R['base'][bm(R, scope)] - yv[bm(R, scope)]).mean() for R in reps]), R2=np.nan))
met = pd.DataFrame(met); adir = HERE / 'artifacts' / 'novelty1_v2'
conf.to_csv(adir / 'novelty1_v2_confirmatory.csv', index=False); ex.to_csv(adir / 'novelty1_v2_exploratory.csv', index=False); met.to_csv(adir / 'novelty1_v2_metrics.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r_ in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v) for v in r_) + ' |')
    return '\n'.join(L)
txt = ['# Novelty 1 v2 (data 22): family-component grouped, 98 features, XGBoost trees 200 depth 5', '',
       f'Data 22: development evidence only (not an independent hold-out, not factory data). Single dataset; allowance kept in ERP only (98 features); {F} family components.', '',
       '## CONFIRMATORY (C1-C3, Holm over 3, B = 20000)', '', md(conf), '', '## EXPLORATORY / SENSITIVITY (no confirmatory claim)', '', md(ex), '', '## Metrics (mean over 5 repeats)', '', md(met)]
(adir / 'novelty1_v2.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt)); print('total seconds', round(time.time() - t0))
