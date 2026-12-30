"""Post-hoc HIGH-band accuracy ideas (see runs/PROTOCOL_data21_family_highband.md).  Refits only RAW_refit and LOG_refit (XGBoost S7, setting 1)."""
import json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as transforms
inp = ni.build_all(); meta, rows = inp['meta'], inp['rows']; X, y, audit = inp['X'], inp['y'], inp['audit_view']
feature_types = {k: meta['types'][k] for k in meta['candidates']}
grids, fixed = meta['history']['inherited06c']['models'], meta['history']['inherited06c']['models_fixed_options']
fam = pd.Series({r['row_index']: r['group_id'] for r in rows}); N = len(rows); all_idx = sorted(fam.index)
ylog = np.log1p(y)
t0 = time.time(); reps = []
for r in range(5):
    P = {k: np.full(N, np.nan) for k in ('GlobalFixed', 'XGB_S7', 'XGB_S6', 'RF_S7', 'EN_S7', 'JointSpecialist', 'RAW_refit', 'LOG_refit')}; band = np.empty(N, dtype=object)
    for f in range(1, 6):
        d = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'outer_{f}.json')); test = [int(i) for i in d['test_indices']]; ts = set(test)
        train = [i for i in all_idx if i not in ts]; pr = d['predictions']
        for k, key in (('GlobalFixed', 'GlobalFixed'), ('XGB_S7', 'GLOBAL/XGBoost/S7'), ('XGB_S6', 'GLOBAL/XGBoost/S6'), ('RF_S7', 'GLOBAL/RandomForest/S7'), ('EN_S7', 'GLOBAL/ElasticNet/S7'), ('JointSpecialist', 'JointSpecialist')):
            P[k][test] = pr[key]
        band[test] = d['bands']
        for tag, target in (('RAW_refit', y), ('LOG_refit', ylog)):
            task = {'contract_sha': 'highband_posthoc', 'phase': 'OUTER_RESEARCH', 'outer_fold': f, 'scope': 'GLOBAL', 'model': 'XGBoost', 'source_set': 'S7', 'setting': 1,
                    'seed': 20261019 + f - 1, 'features': meta['source_sets']['S7'], 'train_indices': train, 'validation_indices': test, 'forbidden_indices': test, 'locked_selection_sha256': 'none'}
            res, _ = transforms.fit_task(task, X, target.loc[train], audit, feature_types, grids, fixed, transforms, 512)
            p = np.asarray(res['predictions'], float); p = np.clip(np.expm1(p), 0, 100) if tag == 'LOG_refit' else p
            P[tag][test] = p
        print(f'[{time.time()-t0:6.0f}s] repeat {r} fold {f} done', flush=True)
    P['ENS3'] = (P['XGB_S7'] + P['RF_S7'] + P['EN_S7']) / 3; P['ENS2'] = (P['XGB_S7'] + P['RF_S7']) / 2
    reps.append(dict(P=P, band=band))
yv = y.to_numpy(float); fams = np.sort(fam.unique()); fi = {f: j for j, f in enumerate(fams)}; F = len(fams); fidx = fam.map(fi).to_numpy()
B = 4000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
def contrast(a, b):
    pts, boots = [], []
    for R in reps:
        m = R['band'] == 'HIGH'; n = np.zeros(F); sa = np.zeros(F); sb = np.zeros(F)
        np.add.at(n, fidx[m], 1); np.add.at(sa, fidx[m], np.abs(R['P'][a][m] - yv[m])); np.add.at(sb, fidx[m], np.abs(R['P'][b][m] - yv[m]))
        pts.append((sa.sum() - sb.sum()) / n.sum()); nb = n[draws].sum(1); boots.append((sa[draws].sum(1) - sb[draws].sum(1)) / np.where(nb > 0, nb, 1))
    return float(np.mean(pts)), np.mean(boots, axis=0), pts
COMP = [('P1', 'GlobalFixed', 'XGB_S7', True), ('P2', 'XGB_S7', 'ENS3', True), ('P4', 'RAW_refit', 'LOG_refit', True), ('P3', 'XGB_S7', 'ENS2', False), ('P5', 'GlobalFixed', 'ENS3', False),
        ('P6', 'GlobalFixed', 'LOG_refit', False), ('P7', 'JointSpecialist', 'XGB_S7', False), ('P8', 'JointSpecialist', 'ENS3', False), ('P9', 'XGB_S7', 'RAW_refit', False)]
out = []
for cid, a, b, prim in COMP:
    pt, boot, pts = contrast(a, b); lo, hi = np.percentile(boot, [2.5, 97.5]); p = min(1.0, 2 * (min(int((boot <= 0).sum()), int((boot >= 0).sum())) + 1) / (B + 1))
    out.append(dict(id=cid, first=a, second=b, primary=prim, first_minus_second_MAE_pp=pt, ci_lo=lo, ci_hi=hi, p_raw=p, repeat_min=min(pts), repeat_max=max(pts)))
res = pd.DataFrame(out); m = res.primary.to_numpy(); ps = res.loc[m, 'p_raw'].to_numpy(); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
for rk, j in enumerate(o): run = max(run, (len(ps) - rk) * ps[j]); adj[j] = min(1.0, run)
res['p_holm_primary3'] = np.nan; res.loc[m, 'p_holm_primary3'] = adj
res['verdict'] = np.where(res.ci_lo > 0, 'improvement (second better)', np.where(res.ci_hi < 0, 'second worse', 'not established'))
met = []
for k in ('GlobalFixed', 'XGB_S6', 'XGB_S7', 'ENS2', 'ENS3', 'RAW_refit', 'LOG_refit', 'JointSpecialist'):
    mae, r2, bias = [], [], []
    for R in reps:
        m_ = R['band'] == 'HIGH'; e = R['P'][k][m_] - yv[m_]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m_] - yv[m_].mean()) ** 2).sum()); bias.append(e.mean())
    met.append(dict(model=k, MAE=np.mean(mae), R2=np.mean(r2), mean_signed_error=np.mean(bias)))
met = pd.DataFrame(met); adir = HERE / 'artifacts' / 'analysis'
res.to_csv(adir / 'highband_comparisons.csv', index=False); met.to_csv(adir / 'highband_metrics.csv', index=False)
pd.DataFrame({'row_index': all_idx, **{f'rep{r}_{k}': R['P'][k] for r, R in enumerate(reps) for k in ('RAW_refit', 'LOG_refit')}}).to_csv(adir / 'highband_refit_predictions.csv', index=False)
def md(df): 
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.3f}' if isinstance(v, (float, np.floating)) else str(v) for v in r) + ' |')
    return '\n'.join(L)
txt = ['# POST-HOC HIGH-band accuracy ideas (data 21, family-grouped folds)', '', 'Differences = MAE(first) - MAE(second) in pp; positive = second model better. 95% CI = family bootstrap (4000, seed 2026). Post-hoc, optimistic, not confirmatory.', '',
       '## HIGH-band metrics (mean over 5 repeats)', '', md(met), '', '## Comparisons', '', md(res)]
(adir / 'highband.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt)); print('total seconds', round(time.time() - t0))
