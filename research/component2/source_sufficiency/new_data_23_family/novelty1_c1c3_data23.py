"""Novelty 1 v2 contrasts C1, C2, C3 on data 23, main setting only -- EXPLORATORY, new dataset variant.
Every rule is that of runs/PROTOCOL_data21_novelty1_v2.md / novelty1_v2_data22.py (98 features, family-component grouped CV, 5 folds x 5 repeats,
XGBoost trees 200 depth 5 min_child_weight 1, bootstrap B=20000 seed 2026 over components, Holm over the 3 contrasts, CONFIRMED = CI lower > 0 and Holm p < 0.05).
Only the data (data 23) differs; the sensitivity analyses of the data 22 script are NOT run here.  See runs/PROTOCOL_data23_novelty1_c1c3.md.
Not comparable to the Data 21/22 tables."""
import sys, time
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
L98_REMOVED = REM21 | {'OPS.approved_defect_allowance_pct'}
MAIN = 'T200d5m1'
BASE = {'learning_rate': 0.05, 'tree_method': 'hist', 'device': 'cpu'}
grids = {'XGBoost': {MAIN: {**BASE, 'n_estimators': 200, 'max_depth': 5, 'min_child_weight': 1}}}
ARMS = ('S2', 'S4', 'S6')      # S2 CAD, S4 CAD+ERP, S6 CAD+OPS
CON = [('C1', 'MEDIUM', 'S2', 'S6'), ('C2', 'HIGH', 'S2', 'S6'), ('C3', 'HIGH', 'S2', 'S4')]
REPEATS = 5
OUT = HERE / 'artifacts' / 'novelty1_c1c3'

inp = ni.build_all(); meta = inp['meta']; E = inp['eligible']; X = inp['X']; G = inp['G']; y = inp['y']; audit = inp['audit_view']
S = meta['source_sets']; cand = list(meta['candidates']); T = meta['types']; ft = {k: T[k] for k in cand}
fixed = meta['history']['inherited06c']['models_fixed_options']; N = len(E); yv = y.to_numpy(float)
assert inp['errors'] == [] and len(cand) == 120 and N == 12986
feats = {a: [k for k in S[a] if k not in L98_REMOVED] for a in ARMS}
assert (len(feats['S2']), len(feats['S4']), len(feats['S6'])) == (43, 93, 48), {a: len(f) for a, f in feats.items()}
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
assert F >= 2
stage08 = ni._load(ni.WORK / 'stages/08_outer_grouped_cv/run.py', 'orig_stage08')
print('GROUPS (family components):', F, '| families:', fm.nunique(), '| styles:', len(set(st)), '| lays', N, '| features S2/S4/S6:', len(feats['S2']), len(feats['S4']), len(feats['S6']), flush=True)
OUT.mkdir(parents=True, exist_ok=True)

def fit(arm, train, test, f):
    task = {'contract_sha': 'novelty1_c1c3_data23', 'phase': 'OUTER_RESEARCH', 'outer_fold': f, 'scope': 'GLOBAL', 'model': 'XGBoost', 'source_set': arm, 'setting': MAIN,
            'seed': 20261019 + f - 1, 'features': feats[arm], 'train_indices': train, 'validation_indices': test, 'forbidden_indices': test, 'locked_selection_sha256': 'none'}
    res, _ = transforms.fit_task(task, X, y.loc[train], audit, ft, grids, fixed, transforms, 512)
    return np.clip(np.asarray(res['predictions'], float), 0, 100)

t0 = time.time(); reps = []
for r in range(REPEATS):
    ck = OUT / f'checkpoint_rep{r}.npz'
    if ck.exists():
        z = np.load(ck, allow_pickle=True); reps.append(dict(P={a: z[a] for a in ARMS}, band=z['band'], base=z['base'])); print(f'repeat {r} loaded from checkpoint', flush=True); continue
    folds = np.asarray(stage08.balanced_folds(list(comp), stage08.SEED + 1000 * r))
    P = {a: np.full(N, np.nan) for a in ARMS}; band = np.empty(N, dtype=object); base = np.full(N, np.nan)
    for f in range(1, 6):
        test = [int(i) for i in np.where(folds == f)[0]]; ts = set(test); train = [i for i in range(N) if i not in ts]
        assert not (set(st[test]) & set(st[train])) and not (set(comp[test]) & set(comp[train]))
        cm = transforms.MarkerComplexity(tuple(train), tuple(test), audit).fit(G.loc[train])
        band[test] = cm.transform(G.loc[test]).complexity_band.to_numpy(); base[test] = float(np.median(yv[train]))
        for a in ARMS: P[a][test] = fit(a, train, test, f)
        print(f'[{time.time()-t0:6.0f}s] repeat {r} fold {f} done', flush=True)
    np.savez(ck, band=band, base=base, **P); reps.append(dict(P=P, band=band, base=base))

B = 20000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
rows = []
for cid, scope, a, b in CON:
    pts, boots, nn = [], [], []
    for R in reps:
        m = R['band'] == scope; n = np.zeros(F); s_ = np.zeros(F); np.add.at(n, cidx[m], 1)
        e = np.abs(R['P'][a] - yv) - np.abs(R['P'][b] - yv); np.add.at(s_, cidx[m], e[m]); pts.append(s_.sum() / n.sum())
        nb = n[draws].sum(1); boots.append(s_[draws].sum(1) / np.where(nb > 0, nb, 1)); nn.append(int(m.sum()))
    pt = float(np.mean(pts)); bt = np.mean(boots, axis=0); lo, up = np.percentile(bt, [2.5, 97.5])
    p = float(min(1.0, 2 * min((np.sum(bt <= 0) + 1) / (B + 1), (np.sum(bt >= 0) + 1) / (B + 1))))
    rows.append(dict(contrast=cid, band=scope, comparison=f'MAE({a}) - MAE({b})', gain_pp=pt, ci_lo_pp=lo, ci_hi_pp=up, p_raw=p, lays_mean=float(np.mean(nn))))
res = pd.DataFrame(rows); order = np.argsort(res.p_raw.to_numpy()); adj = np.empty(3); run_max = 0.0
for rank, k in enumerate(order): run_max = max(run_max, (3 - rank) * res.p_raw.iloc[k]); adj[k] = min(1.0, run_max)
res['p_holm'] = adj; res['CONFIRMED'] = (res.p_holm < 0.05) & (res.ci_lo_pp > 0)
met = []
for sc in ('HIGH', 'MEDIUM', 'LOW', 'overall'):
    for a in ARMS:
        mae, r2 = [], []
        for R in reps:
            m = np.ones(N, bool) if sc == 'overall' else (R['band'] == sc); e = R['P'][a][m] - yv[m]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m] - yv[m].mean()) ** 2).sum())
        met.append(dict(scope=sc, arm=a, n_features=len(feats[a]), MAE=np.mean(mae), R2=np.mean(r2)))
    met.append(dict(scope=sc, arm='median baseline', n_features=0, MAE=np.mean([np.abs(R['base'][(np.ones(N, bool) if sc == 'overall' else R['band'] == sc)] - yv[(np.ones(N, bool) if sc == 'overall' else R['band'] == sc)]).mean() for R in reps]), R2=np.nan))
met = pd.DataFrame(met); res.to_csv(OUT / 'novelty1_c1c3_result.csv', index=False); met.to_csv(OUT / 'novelty1_c1c3_metrics.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r_ in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v) for v in r_) + ' |')
    return '\n'.join(L)
txt = ['# Novelty 1 v2 contrasts C1-C3 on data 23 (main setting) -- exploratory, new dataset variant', '',
       'Not comparable to the Data 21/22 tables. Development evidence only (not an independent hold-out, not factory data).',
       f'{F} family components, {N} lays, {REPEATS} repeats x 5 folds, XGBoost trees 200 depth 5, 98 features (S2 = 43, S4 = 93, S6 = 48). Holm over the 3 contrasts; gains in pp with 95 % CI.', '',
       md(res), '', '## Metrics (mean over repeats)', '', md(met)]
(OUT / 'novelty1_c1c3_report.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt)); print('total seconds', round(time.time() - t0))
