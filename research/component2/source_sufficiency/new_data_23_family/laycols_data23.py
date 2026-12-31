"""Novelty 1 v2 base (data 23) + 24 factory-confirmed pre-cut columns -- EXPLORATORY / POST-HOC.
See runs/PROTOCOL_data23_laycols.md.  Base rules are those of runs/PROTOCOL_data21_novelty1_v2.md (family-component grouped CV,
98-feature list, XGBoost trees 200 depth 5 min_child_weight 1, bootstrap over components); only the input data (data 23) and the added
columns differ.  Nothing under research/ is modified."""
import json, os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as transforms
from exploratory_safety import MODE, TARGETS

REM21 = {'CAD.grain_rule', 'CAD.marker_mode', 'CAD.nap_rule', 'CAD.rotation_allowed', 'ERP.size_12_code', 'ERP.size_13_code', 'ERP.size_14_code',
         'OPS.cutting_machine_class', 'OPS.cutting_table_id', 'OPS.operator_group', 'OPS.pre_cut_inspection_flag', 'OPS.shade_inspection_state', 'OPS.shift_plan',
         'OPS.spreading_mode', 'CAD.marker_length_cm', 'CAD.marker_length_m', 'CAD.marker_piece_density_m2', 'CAD.net_consumption_yds_per_pc',
         'CAD.total_piece_area_cm2', 'ERP.order_quantity_pcs', 'ERP.total_planned_consumption_yds'}
assert len(REM21) == 21
L98_REMOVED = REM21 | {'OPS.approved_defect_allowance_pct'}          # allowance kept in ERP only -> 98 features
MAIN = 'T200d5m1'
BASE = {'learning_rate': 0.05, 'tree_method': 'hist', 'device': 'cpu'}
grids = {'XGBoost': {MAIN: {**BASE, 'n_estimators': 200, 'max_depth': 5, 'min_child_weight': 1}}}

# ---- the added columns (fixed in the protocol; 24 of the 26 confirmed columns; the 2 unit-duplicates are not used) ----
G_ERP = ['ERP.ratio_code', 'ERP.fabric_component_count', 'ERP.component_summary', 'ERP.cut_plan_line_count', 'ERP.marker_count', 'ERP.lay_count',
         'ERP.total_plies', 'ERP.total_fabric_received_yds', 'ERP.total_fabric_issued_yds', 'ERP.fabric_shortfall_yds']
G_CAD = ['CAD.markers_sharing_cut_plan_line', 'CAD.ratio_sum_check', 'CAD.total_pcs_from_marker', 'CAD.plies_variance_vs_plan', 'CAD.cad_system']
G_LAY = ['OPS.plies_in_lay', 'OPS.pcs_from_lay', 'OPS.lay_spread_length_m', 'OPS.lay_spread_area_m2', 'OPS.gross_vs_net_gap_pct']
G_OPS = ['OPS.component_name', 'OPS.marker_category', 'OPS.lays_in_marker', 'OPS.ply_share_of_marker'] + G_LAY
SPARSE = ['ERP.total_fabric_received_yds', 'ERP.total_fabric_issued_yds', 'ERP.fabric_shortfall_yds', 'CAD.cad_system']
G_ALL = G_ERP + G_CAD + G_OPS
G_NOSP = [c for c in G_ALL if c not in SPARSE]
assert len(G_ALL) == 24 and len(set(G_ALL)) == 24 and len(G_NOSP) == 20
TEXT_COLS = {'ERP.ratio_code', 'ERP.component_summary', 'CAD.cad_system', 'OPS.component_name', 'OPS.marker_category'}
ARMS = {'A0_S7': [], 'A1_S7+ALL24': G_ALL, 'A2_S7+NOSPARSE20': G_NOSP, 'A3_S7+LAY5': G_LAY, 'A4_S7+ERP10': G_ERP, 'A5_S7+CAD5': G_CAD, 'A6_S7+OPS9': G_OPS}
PRIMARY = 'A1_S7+ALL24'
SCOPES = ('LOW', 'MEDIUM', 'HIGH', 'overall')
REPEATS = 5
OUT = HERE / 'artifacts' / 'laycols'; OUT.mkdir(parents=True, exist_ok=True)

inp = ni.build_all(); meta = inp['meta']; E = inp['eligible']; X = inp['X'].copy(); G = inp['G']; y = inp['y']; audit = dict(inp['audit_view'])
S = meta['source_sets']; cand = list(meta['candidates']); ft = {k: meta['types'][k] for k in cand}
fixed = meta['history']['inherited06c']['models_fixed_options']; N = len(E); yv = y.to_numpy(float)
assert inp['errors'] == [] and len(cand) == 120 and N == len(X)
# ---- add the new columns: type, audit entry (attestations 2026-12-31 and 2026-12-31 part 2), guards ----
for c in G_ALL:
    assert c in E.columns and c not in cand and c not in TARGETS and not c.split('.', 1)[1].startswith(ni.POST_CUT_PREFIXES), c
    X[c] = list(E[c]); ft[c] = 'text' if c in TEXT_COLS else 'number'
    audit[c] = {'classification': 'NEEDS_VERIFICATION', 'scientific_approval': 'NOT_APPROVED', 'mechanical_status': 'PASS', 'workflow': MODE,
                'timing_evidence': 'USER_CONFIRMED_PRECUT_VERBAL', 'dependencies': [c]}
bad = ni.type_conformance(X[G_ALL], ft)
assert not bad, bad[:10]
miss = {c: round(float(X[c].isna().mean() * 100 + 0.0), 1) if hasattr(X[c], 'isna') else None for c in G_ALL}
base_feats = [k for k in S['S7'] if k not in L98_REMOVED]
assert len(base_feats) == 98
arm_feats = {a: base_feats + cols for a, cols in ARMS.items()}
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
assert F >= 2
stage08 = ni._load(ni.WORK / 'stages/08_outer_grouped_cv/run.py', 'orig_stage08')
print('GROUPS (family components):', F, '| families:', fm.nunique(), '| styles:', len(set(st)), '| lays', N, '| missing % of added columns:', miss, flush=True)
if os.environ.get('DRYRUN') == '1':      # technical check only: no model is fitted, nothing is written
    for a, fl in arm_feats.items(): transforms.require_audited(tuple(fl), audit)
    print('DRYRUN ok; arm sizes:', {a: len(f) for a, f in arm_feats.items()}); sys.exit(0)

def fit(arm, train, test, f):
    task = {'contract_sha': 'laycols_data23', 'phase': 'OUTER_RESEARCH', 'outer_fold': f, 'scope': 'GLOBAL', 'model': 'XGBoost', 'source_set': arm, 'setting': MAIN,
            'seed': 20261019 + f - 1, 'features': arm_feats[arm], 'train_indices': train, 'validation_indices': test, 'forbidden_indices': test, 'locked_selection_sha256': 'none'}
    res, _ = transforms.fit_task(task, X, y.loc[train], audit, ft, grids, fixed, transforms, 1024)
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
# ---- primary: gain = MAE(A0) - MAE(A1), 4 scopes, Holm over 4 ----
prim = []
for sc in SCOPES:
    pt, bt = gain(sc, 'A0_S7', PRIMARY); prim.append(dict(scope=sc, **{k: v for k, v in row('gain', pt, bt).items() if k != 'item'}))
prim = pd.DataFrame(prim); order = np.argsort(prim.p_two_sided.to_numpy()); adj = np.empty(4); run_max = 0.0
for rank, k in enumerate(order): run_max = max(run_max, (4 - rank) * prim.p_two_sided.iloc[k]); adj[k] = min(1.0, run_max)
prim['p_holm'] = adj; prim['HELPS'] = (prim.p_holm < 0.05) & (prim.ci_lo > 0)
# ---- exploratory ----
ex = []
for a in list(ARMS)[2:]:
    for sc in SCOPES: pt, bt = gain(sc, 'A0_S7', a); ex.append(row(f'[arm {a}] gain over S7 | {sc}', pt, bt))
for sc in SCOPES:
    pt, bt = gain(sc, 'A2_S7+NOSPARSE20', PRIMARY); ex.append(row(f'[A1 vs A2: effect of the 4 sparse columns] A2 - A1 | {sc}', -pt, -bt))
for sc in ('overall', 'HIGH'):
    loco = [gain(sc, 'A0_S7', PRIMARY, keep=(cidx != j), boot=False)[0] for j in range(F)]
    ex.append(dict(item=f'[leave-one-component-out] primary gain | {sc} | min / max over {F} components', estimate_pp=min(loco), ci_lo=min(loco), ci_hi=max(loco), p_two_sided=np.nan, ci_excludes_0=bool(min(loco) > 0)))
ex = pd.DataFrame(ex)
met = []
for a in ARMS:
    for sc in ('HIGH', 'MEDIUM', 'LOW', 'overall'):
        mae, r2 = [], []
        for R in reps:
            m = bm(R, sc); e = R['P'][a][m] - yv[m]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m] - yv[m].mean()) ** 2).sum())
        met.append(dict(arm=a, scope=sc, n_features=len(arm_feats[a]), MAE=np.mean(mae), R2=np.mean(r2)))
for sc in ('HIGH', 'MEDIUM', 'LOW', 'overall'): met.append(dict(arm='median baseline', scope=sc, n_features=0, MAE=np.mean([np.abs(R['base'][bm(R, sc)] - yv[bm(R, sc)]).mean() for R in reps]), R2=np.nan))
met = pd.DataFrame(met)
prim.to_csv(OUT / 'laycols_primary.csv', index=False); ex.to_csv(OUT / 'laycols_exploratory.csv', index=False); met.to_csv(OUT / 'laycols_metrics.csv', index=False)
pd.DataFrame({'column': G_ALL, 'missing_pct': [miss[c] for c in G_ALL]}).to_csv(OUT / 'laycols_missing.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r_ in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v) for v in r_) + ' |')
    return '\n'.join(L)
txt = ['# 24 factory-confirmed pre-cut columns added to the 98-feature base (data 23) -- EXPLORATORY / POST-HOC', '',
       f'Data 23: development evidence only (not an independent hold-out, not factory data). {F} family components, {N} lays, {REPEATS} repeats x 5 folds, XGBoost trees 200 depth 5.',
       'Columns were chosen after earlier results; the factory statement is verbal (no written record).', '',
       '## PRIMARY: gain = MAE(S7) - MAE(S7+ALL24); Holm over 4 scopes; HELPS iff CI lower > 0 and Holm p < 0.05', '', md(prim), '',
       '## EXPLORATORY (uncorrected; no confirmatory claim)', '', md(ex), '', '## Metrics (mean over repeats)', '', md(met), '',
       '## Missing % of the added columns', '', md(pd.DataFrame({'column': G_ALL, 'missing_pct': [miss[c] for c in G_ALL]}))]
(OUT / 'laycols_report.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt)); print('total seconds', round(time.time() - t0))
