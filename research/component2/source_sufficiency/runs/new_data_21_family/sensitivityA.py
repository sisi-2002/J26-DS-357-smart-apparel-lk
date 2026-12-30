"""Post-hoc set-A sensitivity (read-only).  See runs/PROTOCOL_data21_family_sensitivityA.md"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths(); inp = ni.build_all(); y = inp['y']; E = inp['eligible']; rows = inp['rows']
fam = E['ERP.style_family'].astype(str); sty = E['ERP.style_id'].astype(str); plot = E['CAD.marker_file_ref'].notna()
yv = y.to_numpy(dtype=float)
KEYS = {'GlobalFixed': 'GlobalFixed', 'XGB_S2': 'GLOBAL/XGBoost/S2', 'XGB_S4': 'GLOBAL/XGBoost/S4', 'XGB_S6': 'GLOBAL/XGBoost/S6', 'XGB_S7': 'GLOBAL/XGBoost/S7', 'JointSpecialist': 'JointSpecialist'}
N = len(E); reps = []
for r in range(5):
    pred = {k: np.full(N, np.nan) for k in KEYS}; band = np.empty(N, dtype=object); shared = np.zeros(N, bool); med = np.full(N, np.nan)
    for f in range(1, 6):
        d = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'outer_{f}.json')); ti = np.array(d['test_indices'])
        train = np.ones(N, bool); train[ti] = False
        train_styles = set(sty[train]); med_f = float(np.median(yv[train]))
        for k, key in KEYS.items(): pred[k][ti] = d['predictions'][key]
        band[ti] = d['bands']; shared[ti] = [sty.iloc[i] in train_styles for i in ti]; med[ti] = med_f
    assert not np.isnan(pred['GlobalFixed']).any()
    reps.append(dict(pred=pred, band=band, shared=shared, med=med))
fams = np.sort(fam.unique()); fi = {f: j for j, f in enumerate(fams)}; F = len(fams); fidx = fam.map(fi).to_numpy()
B = 4000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
CON = [('C1', 'MEDIUM', 'XGB_S6'), ('C2', 'HIGH', 'XGB_S6'), ('C3', 'HIGH', 'XGB_S4')]
def gains(keep_fn, with_boot=True):
    out = {}
    for cid, b, src in CON:
        pts, boots = [], []
        for r, R in enumerate(reps):
            m = (R['band'] == b) & keep_fn(r, R)
            n = np.zeros(F); a = np.zeros(F); s = np.zeros(F)
            np.add.at(n, fidx[m], 1); np.add.at(a, fidx[m], np.abs(R['pred']['XGB_S2'][m] - yv[m])); np.add.at(s, fidx[m], np.abs(R['pred'][src][m] - yv[m]))
            pts.append((a.sum() - s.sum()) / n.sum())
            if with_boot:
                nb = n[draws].sum(1); boots.append(np.where(nb > 0, (a[draws].sum(1) - s[draws].sum(1)) / np.where(nb > 0, nb, 1), np.nan))
        res = {'estimate': float(np.mean(pts)), 'lays_per_repeat': float(np.mean([((R['band'] == b) & keep_fn(r, R)).sum() for r, R in enumerate(reps)]))}
        if with_boot:
            bb = np.nanmean(np.array(boots), axis=0); lo, hi = np.nanpercentile(bb, [2.5, 97.5]); res.update(ci_lo=float(lo), ci_hi=float(hi))
        out[cid] = res
    return out
allk = lambda r, R: np.ones(N, bool)
checks = {}
checks['S0 all lays (reference)'] = gains(allk)
checks['S2 drop test lays whose style is also in training'] = gains(lambda r, R: ~R['shared'])
q99, q95 = np.percentile(yv, 99), np.percentile(yv, 95)
checks[f'S4a drop waste > p99 ({q99:.1f}%)'] = gains(lambda r, R: yv <= q99)
checks[f'S4b drop waste > p95 ({q95:.1f}%)'] = gains(lambda r, R: yv <= q95)
pl = plot.to_numpy(); checks['S5 only lays with a plot file'] = gains(lambda r, R: pl)
rowsout = []
for chk, d in checks.items():
    for cid, v in d.items():
        stable = (v['estimate'] > 0) and (v['ci_lo'] > 0)
        rowsout.append(dict(check=chk, contrast=cid, lays_per_repeat=round(v['lays_per_repeat']), estimate_pp=v['estimate'], ci_lo=v['ci_lo'], ci_hi=v['ci_hi'], stable=stable))
tab = pd.DataFrame(rowsout)
loo = []
for f in fams:
    g = gains(lambda r, R, f=f: (fam.to_numpy() != f), with_boot=False)
    loo.append(dict(family=f, **{k: g[k]['estimate'] for k in g}))
loo = pd.DataFrame(loo)
loo_sum = []
for cid in ('C1', 'C2', 'C3'):
    j = loo[cid].idxmin(); loo_sum.append(dict(contrast=cid, min_estimate=loo[cid].min(), family_at_min=loo.family[j], max_estimate=loo[cid].max(), families_with_estimate_gt0=int((loo[cid] > 0).sum()), of=F))
loo_sum = pd.DataFrame(loo_sum)
# S1 baseline and R2
base = []
for scope in ('overall', 'LOW', 'MEDIUM', 'HIGH'):
    for k in KEYS:
        mae, r2, mb, sk = [], [], [], []
        for R in reps:
            m = np.ones(N, bool) if scope == 'overall' else (R['band'] == scope)
            e = R['pred'][k][m] - yv[m]; sse = (e ** 2).sum(); sst = ((yv[m] - yv[m].mean()) ** 2).sum()
            mae.append(np.abs(e).mean()); r2.append(1 - sse / sst); mb.append(np.abs(yv[m] - R['med'][m]).mean()); sk.append(1 - mae[-1] / mb[-1])
        base.append(dict(scope=scope, model=k, MAE=np.mean(mae), R2=np.mean(r2), median_baseline_MAE=np.mean(mb), skill_vs_median=np.mean(sk)))
base = pd.DataFrame(base)
adir = HERE / 'artifacts' / 'analysis'
tab.to_csv(adir / 'sensitivityA_contrasts.csv', index=False); loo.to_csv(adir / 'sensitivityA_leave_one_family_out.csv', index=False)
loo_sum.to_csv(adir / 'sensitivityA_leave_one_family_out_summary.csv', index=False); base.to_csv(adir / 'sensitivityA_baseline_r2.csv', index=False)
def md(df, fmt):
    h = '| ' + ' | '.join(df.columns) + ' |'; s = '|' + '---|' * len(df.columns); L = [h, s]
    for _, r in df.iterrows(): L.append('| ' + ' | '.join(fmt(c, r[c]) for c in df.columns) + ' |')
    return '\n'.join(L)
f3 = lambda c, v: (f'{v:.3f}' if isinstance(v, (float, np.floating)) else str(v))
txt = ['# POST-HOC sensitivity, set A (data 21, family-grouped run; read-only, no refit)', '',
       'Positive estimate = the extra source lowers MAE (pp). 95% CI = family bootstrap (4000, seed 2026). stable = estimate > 0 and CI excludes 0. Descriptive; nothing here replaces the locked C1-C3.', '',
       '## S0, S2, S4, S5: C1-C3 in subsets', '', md(tab, f3), '', '## S3 leave-one-family-out (point estimates, 68 families)', '', md(loo_sum, f3), '',
       '## S1 baseline and R^2 (mean over 5 repeats)', '', md(base, f3)]
(adir / 'sensitivityA.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt))
