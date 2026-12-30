"""Analysis of the FULL v2 run (read-only, no refits) -- on data 22; all rules identical to runs/PROTOCOL_data21_full_global_vs_specialist_v2.md; see runs/PROTOCOL_data22_full_global_vs_specialist_v2.md.
usage: python -B runs\\new_data_22_family\\full_v2_analysis_data22.py       (needs artifacts/full_v2_rep0 .. full_v2_rep4, each a complete run)
Outputs (runs/new_data_22_family/artifacts/full_v2_analysis/): full_v2_accuracy.csv, full_v2_selection.csv, full_v2_specialist_vs_global.csv, full_v2_model_family.csv, full_v2.md"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import run_full_v2_data22 as rf          # imports only; main() is not run
ni = rf.ni
inp = ni.build_all(); y = inp['y']; E = inp['eligible']; yv = y.to_numpy(float); N = len(yv)
comp = rf.components(E); comps = np.sort(np.unique(comp)); F = len(comps); cidx = pd.Series(comp).map({c: j for j, c in enumerate(comps)}).to_numpy(); assert F == 116
NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 5      # number of completed repeats (fixed by decision D3 in the protocol)
BANDS = ('LOW', 'MEDIUM', 'HIGH'); MODELS = ('ElasticNet', 'RandomForest', 'XGBoost'); ARMS = tuple(f'S{i}' for i in range(1, 8))
POLICIES = ['Median', 'GlobalFixed', 'JointGlobal', 'JointSpecialist'] + [f'GLOBAL/{m}/{a}' for m in MODELS for a in ARMS]
reps, sel = [], []
for r in range(NREP):
    root = HERE / 'artifacts' / f'full_v2_rep{r}'
    P = {k: np.full(N, np.nan) for k in POLICIES}; band = np.empty(N, dtype=object)
    for f in range(1, 6):
        d = json.load(open(root / f'outer_{f}.json')); idx = np.asarray(d['test_indices'], int); band[idx] = d['bands']
        for k in POLICIES: P[k][idx] = np.asarray(d['predictions'][k], float)
        s = d['selection']; fg = s['fixed_global']; sel.append(dict(repeat=r, fold=f, scope='GlobalFixed', model=fg['model'], arm=fg['arm'], setting=''))
        for nm, blk in (('Global', s['global']['decisions']), ('Specialist', s['specialist']['decisions'])):
            for b in ('overall',) + BANDS:
                c = blk[b].get('choice'); sel.append(dict(repeat=r, fold=f, scope=f'{nm} {b}', model=c['model'] if c else 'none', arm=c['arm'] if c else '', setting=c['setting'] if c else ''))
    assert not np.isnan(P['GlobalFixed']).any(), f'repeat {r}: every lay must be held out exactly once'
    reps.append(dict(P=P, band=band))
def bm(R, scope): return np.ones(N, bool) if scope == 'overall' else (R['band'] == scope)
SCOPES = ('LOW', 'MEDIUM', 'HIGH', 'overall')
acc = []
for k in POLICIES:
    for scope in SCOPES:
        mae, r2 = [], []
        for R in reps:
            m = bm(R, scope); e = R['P'][k][m] - yv[m]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m] - yv[m].mean()) ** 2).sum())
        acc.append(dict(policy=k, scope=scope, MAE=np.mean(mae), R2=np.mean(r2)))
acc = pd.DataFrame(acc)
B = 20000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
def diff(scope, A, Bk):
    pts, boots = [], []
    for R in reps:
        m = bm(R, scope); n = np.zeros(F); s_ = np.zeros(F); np.add.at(n, cidx[m], 1)
        e = np.abs(R['P'][A] - yv) - np.abs(R['P'][Bk] - yv); np.add.at(s_, cidx[m], e[m]); nb = n[draws].sum(1); pts.append(s_.sum() / n.sum()); boots.append(s_[draws].sum(1) / np.where(nb > 0, nb, 1))
    return float(np.mean(pts)), np.mean(boots, axis=0)
def pval(bt): return float(min(1.0, 2 * min((np.sum(bt <= 0) + 1) / (B + 1), (np.sum(bt >= 0) + 1) / (B + 1))))
def row(label, pt, bt):
    lo, hi = np.percentile(bt, [2.5, 97.5]); return dict(item=label, estimate_pp=pt, ci_lo=lo, ci_hi=hi, p_two_sided=pval(bt), ci_excludes_0=bool(lo > 0 or hi < 0))
# primary: Specialist vs Global (positive = Specialist lower MAE), Holm over 4
sg = pd.DataFrame([dict(scope=s, **row(f'MAE(GlobalFixed) - MAE(JointSpecialist) {s}', *diff(s, 'GlobalFixed', 'JointSpecialist'))) for s in SCOPES]).drop(columns='item')
order = np.argsort(sg.p_two_sided.to_numpy()); adj = np.empty(len(sg)); run_max = 0.0
for rank, k in enumerate(order): run_max = max(run_max, (len(sg) - rank) * sg.p_two_sided.iloc[k]); adj[k] = min(1.0, run_max)
sg['p_holm'] = adj; sg['ESTABLISHED'] = (sg.p_holm < 0.05) & (sg.ci_lo > 0)
# exploratory: model family at arm S7, Global scope (positive = XGBoost lower MAE)
mf = []
for other in ('RandomForest', 'ElasticNet'):
    for s in SCOPES: mf.append(row(f'MAE({other} S7) - MAE(XGBoost S7) {s}', *diff(s, f'GLOBAL/{other}/S7', 'GLOBAL/XGBoost/S7')))
mf = pd.DataFrame(mf)
# smallest source set within a pre-locked tolerance of the best held-out MAE, per band and model family (separate from the inherited CI rule; descriptive)
TOL_PRIMARY, TOL_SENS = 0.10, (0.05, 0.20); NSRC = {'S2': 1, 'S4': 2, 'S6': 2, 'S7': 3}      # arms that contain CAD; fewer acquired sources = smaller; ties by lower MAE
ss = []
for m in MODELS:
    for scope in BANDS:
        mae_ = {a: float(acc.loc[(acc.policy == f'GLOBAL/{m}/{a}') & (acc.scope == scope), 'MAE'].iloc[0]) for a in NSRC}; best = min(mae_, key=lambda a: (mae_[a], a))
        for tol in (TOL_PRIMARY,) + TOL_SENS:
            ok = [a for a in NSRC if mae_[a] - mae_[best] <= tol + 1e-12]; small = min(ok, key=lambda a: (NSRC[a], mae_[a], a))
            rec = dict(model=m, band=scope, tolerance_pp=tol, best_arm=best, best_MAE=mae_[best], smallest_arm_within_tolerance=small, its_MAE=mae_[small], gap_to_best_pp=mae_[small] - mae_[best], arms_within_tolerance=','.join(sorted(ok)), gap_ci_lo=np.nan, gap_ci_hi=np.nan)
            if tol == TOL_PRIMARY and small != best:
                _, bt = diff(scope, f'GLOBAL/{m}/{small}', f'GLOBAL/{m}/{best}'); rec['gap_ci_lo'], rec['gap_ci_hi'] = np.percentile(bt, [2.5, 97.5])
            ss.append(rec)
ss = pd.DataFrame(ss)
selt = pd.DataFrame(sel).groupby(['scope', 'model', 'arm', 'setting']).size().rename('folds_of_25').reset_index().sort_values(['scope', 'folds_of_25'], ascending=[True, False])
adir = HERE / 'artifacts' / 'full_v2_analysis'
acc.to_csv(adir / 'full_v2_accuracy.csv', index=False); selt.to_csv(adir / 'full_v2_selection.csv', index=False); sg.to_csv(adir / 'full_v2_specialist_vs_global.csv', index=False); mf.to_csv(adir / 'full_v2_model_family.csv', index=False); ss.to_csv(adir / 'full_v2_smallest_source.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r_ in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v) for v in r_) + ' |')
    return '\n'.join(L)
show = acc[acc.policy.isin(['Median', 'GlobalFixed', 'JointGlobal', 'JointSpecialist'])]
txt = ['# Novelty 1 FULL v2 (data 22): selection by inner CV, family-component grouped, 98 features, XGBoost trees 200 depth {5,7}, RandomForest trees 300', '',
       f'Data 22: development evidence only (not an independent hold-out, not factory data). Single dataset; {F} components; 98 features; HIGH-band Specialist-vs-Global power may be limited, so "not established" is not "no effect".', '',
       '## Accuracy (mean over 5 repeats; R^2 with SST around the pooled held-out mean)', '', md(show), '',
       '## Primary: Specialist vs Global (MAE(GlobalFixed) - MAE(JointSpecialist); positive = Specialist better; B = 20000, Holm over 4)', '', md(sg), '',
       '## Smallest source set within a pre-locked tolerance of the best held-out MAE, per band and model family (tolerance 0.10 pp primary; 0.05 and 0.20 sensitivity; descriptive, separate from the inherited CI rule)', '', md(ss), '',
       f'## Selection frequencies ({NREP * 5} outer folds)', '', md(selt), '', '## Exploratory: model family at arm S7, Global scope (positive = XGBoost lower MAE)', '', md(mf), '',
       '## All Global candidates (model x arm), held-out MAE/R^2 (descriptive; the best model is NAMED from selection frequency, not from this table)', '', md(acc[acc.policy.str.startswith('GLOBAL/')])]
(adir / 'full_v2.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt))
