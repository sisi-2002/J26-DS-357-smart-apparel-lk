"""Post-hoc light sensitivity A14 (see runs/PROTOCOL_data21_family_a14.md). XGBoost setting 1 only; 8 arm versions x 25 outer folds."""
import json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as transforms
import exploratory_safety as safety
inp = ni.build_all(); meta, rows = inp['meta'], inp['rows']; X, y, E = inp['X'], inp['y'], inp['eligible']; audit = inp['audit_view']
CAD3 = ['CAD.total_plies', 'CAD.total_pcs_from_marker', 'CAD.plies_variance_vs_plan']
OPS11 = ['OPS.lays_in_marker', 'OPS.plies_in_lay', 'OPS.plies_in_marker', 'OPS.ply_share_of_marker', 'OPS.pcs_from_lay', 'OPS.lay_spread_length_m', 'OPS.lay_spread_length_yds',
         'OPS.lay_spread_area_m2', 'OPS.gross_vs_net_gap_yds', 'OPS.gross_vs_net_gap_pct', 'OPS.actual_fabric_consumed_yds']
A14 = CAD3 + OPS11; assert all(c in E.columns for c in A14) and not (set(A14) & set(meta['candidates']))
X2 = X.copy()
for c in A14: X2[c] = pd.to_numeric(E[c], errors='coerce')
ft = {k: meta['types'][k] for k in meta['candidates']}; ft2 = dict(ft)
for c in A14: ft2[c] = 'number'
audit2 = dict(audit)
for c in A14: audit2[c] = {'classification': 'USER_ATTESTED_PRECUT_SENSITIVITY', 'scientific_approval': 'NOT_APPROVED', 'mechanical_status': 'PASS', 'workflow': safety.MODE,
                           'timing_evidence': 'USER_ATTESTED_AFTER_SPREADING_BEFORE_CUT', 'dependencies': [c]}
S = meta['source_sets']
ARMS = {'S2': (S['S2'], ft, audit, X), 'S4': (S['S4'], ft, audit, X), 'S6': (S['S6'], ft, audit, X), 'S7': (S['S7'], ft, audit, X),
        "S2'": (S['S2'] + CAD3, ft2, audit2, X2), "S4'": (S['S4'] + CAD3, ft2, audit2, X2), "S6'": (S['S6'] + CAD3 + OPS11, ft2, audit2, X2), "S7'": (S['S7'] + CAD3 + OPS11, ft2, audit2, X2)}
grids, fixed = meta['history']['inherited06c']['models'], meta['history']['inherited06c']['models_fixed_options']
fam = pd.Series({r['row_index']: r['group_id'] for r in rows}); N = len(rows); all_idx = sorted(fam.index); yv = y.to_numpy(float)
t0 = time.time(); reps = []; ctrl = {a: 0.0 for a in ('S2', 'S4', 'S6', 'S7')}
for r in range(5):
    P = {a: np.full(N, np.nan) for a in ARMS}; band = np.empty(N, dtype=object)
    for f in range(1, 6):
        d = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'outer_{f}.json')); test = [int(i) for i in d['test_indices']]; ts = set(test); train = [i for i in all_idx if i not in ts]
        band[test] = d['bands']
        for a, (feats, ftypes, aud, XX) in ARMS.items():
            task = {'contract_sha': 'a14_posthoc', 'phase': 'OUTER_RESEARCH', 'outer_fold': f, 'scope': 'GLOBAL', 'model': 'XGBoost', 'source_set': a, 'setting': 1, 'seed': 20261019 + f - 1,
                    'features': list(feats), 'train_indices': train, 'validation_indices': test, 'forbidden_indices': test, 'locked_selection_sha256': 'none'}
            res, _ = transforms.fit_task(task, XX, y.loc[train], aud, ftypes, grids, fixed, transforms, 512)
            P[a][test] = res['predictions']
            if a in ctrl: ctrl[a] = max(ctrl[a], float(np.max(np.abs(np.array(res['predictions']) - np.array(d['predictions'][f'GLOBAL/XGBoost/{a}'])))))
        print(f'[{time.time()-t0:6.0f}s] repeat {r} fold {f} done', flush=True)
    reps.append(dict(P=P, band=band))
fams = np.sort(fam.unique()); fi = {f: j for j, f in enumerate(fams)}; F = len(fams); fidx = fam.map(fi).to_numpy()
B = 4000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
def band_mask(R, scope): return np.ones(N, bool) if scope == 'overall' else (R['band'] == scope)
def mae_boot(arm, scope, other=None):
    pts, boots = [], []
    for R in reps:
        m = band_mask(R, scope); n = np.zeros(F); s = np.zeros(F); np.add.at(n, fidx[m], 1)
        e = np.abs(R['P'][arm] - yv) if other is None else (np.abs(R['P'][arm] - yv) - np.abs(R['P'][other] - yv))
        np.add.at(s, fidx[m], e[m]); nb = n[draws].sum(1); pts.append(s.sum() / n.sum()); boots.append(s[draws].sum(1) / np.where(nb > 0, nb, 1))
    return float(np.mean(pts)), np.mean(boots, axis=0)
def row(label, pt, boot, extra=None):
    lo, hi = np.percentile(boot, [2.5, 97.5]); d = dict(item=label, estimate_pp=pt, ci_lo=lo, ci_hi=hi); d.update(extra or {}); return d
out = []
for arm in ('S7', 'S6'):
    for scope in ('HIGH', 'MEDIUM', 'LOW', 'overall'):
        pt, bt = mae_boot(arm, scope, other=arm + "'"); out.append(row(f'A14 effect {arm}: MAE({arm}) - MAE({arm}\') in {scope} (positive = A14 better)', pt, bt, {'primary': arm == 'S7' and scope == 'HIGH'}))
for arm in ('S2', 'S4'):
    pt, bt = mae_boot(arm, 'overall', other=arm + "'"); out.append(row(f'A14 effect {arm}: MAE({arm}) - MAE({arm}\') overall (positive = A14 better)', pt, bt))
CON = [('C1', 'MEDIUM', 'S2', 'S6'), ('C2', 'HIGH', 'S2', 'S6'), ('C3', 'HIGH', 'S2', 'S4')]
for cid, scope, a, b in CON:
    pb, bb = mae_boot(a, scope, other=b); pa, ba = mae_boot(a + "'", scope, other=b + "'")
    out.append(row(f'{cid} baseline gain ({a}-{b}, {scope})', pb, bb)); out.append(row(f"{cid} A14 gain ({a}'-{b}', {scope})", pa, ba)); out.append(row(f'{cid} change in gain (A14 - baseline)', pa - pb, ba - bb))
res = pd.DataFrame(out)
met = []
for arm in ARMS:
    for scope in ('HIGH', 'MEDIUM', 'LOW', 'overall'):
        mae, r2 = [], []
        for R in reps:
            m = band_mask(R, scope); e = R['P'][arm][m] - yv[m]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m] - yv[m].mean()) ** 2).sum())
        met.append(dict(arm=arm, scope=scope, MAE=np.mean(mae), R2=np.mean(r2)))
met = pd.DataFrame(met); adir = HERE / 'artifacts' / 'analysis'
res.to_csv(adir / 'a14_comparisons.csv', index=False); met.to_csv(adir / 'a14_metrics.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r_ in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.3f}' if isinstance(v, (float, np.floating)) else str(v) for v in r_) + ' |')
    return '\n'.join(L)
txt = ['# POST-HOC light sensitivity A14 (data 21, family-grouped folds; XGBoost setting 1; user-attested timing)', '', 'Positive estimate = A14 version lower MAE / larger gain. 95% CI = family bootstrap (4000, seed 2026). Control: max |refit - stored locked prediction| per baseline arm: ' + json.dumps({k: round(v, 6) for k, v in ctrl.items()}), '',
       '## Metrics (mean over 5 repeats)', '', md(met), '', '## Comparisons', '', md(res)]
(adir / 'a14.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt)); print('total seconds', round(time.time() - t0))
