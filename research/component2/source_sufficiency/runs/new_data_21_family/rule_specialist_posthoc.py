"""Post-hoc: RuleSpecialist vs Global (read-only; no refits).  usage: python -B rule_specialist_posthoc.py   (see runs/PROTOCOL_data21_family_rulespecialist.md)"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths(); inp = ni.build_all(); y = inp['y']; rows = inp['rows']
fam = {r['row_index']: r['group_id'] for r in rows}
RULE = {'LOW': 'GLOBAL/XGBoost/S2', 'MEDIUM': 'GLOBAL/XGBoost/S6', 'HIGH': 'GLOBAL/XGBoost/S7'}
reps = []
for r in range(5):
    recs = []
    for f in range(1, 6):
        d = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'outer_{f}.json')); P = d['predictions']
        for k, i in enumerate(d['test_indices']):
            b = d['bands'][k]; yt = float(y.loc[i])
            recs.append(dict(idx=i, band=b, fam=fam[i], e_rule=abs(P[RULE.get(b, 'GlobalFixed')][k] - yt), e_gf=abs(P['GlobalFixed'][k] - yt),
                             e_s6=abs(P['GLOBAL/XGBoost/S6'][k] - yt), e_js=abs(P['JointSpecialist'][k] - yt)))
    df = pd.DataFrame(recs); assert df['idx'].is_unique and len(df) == len(rows); reps.append(df)
fams = np.sort(reps[0]['fam'].unique()); fi = {f: j for j, f in enumerate(fams)}; F = len(fams)
B = 4000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
def contrast(band, ea, eb):
    pts, boots = [], []
    for df in reps:
        s = df if band == 'overall' else df[df.band == band]; j = s['fam'].map(fi).to_numpy()
        n = np.zeros(F); a = np.zeros(F); b = np.zeros(F)
        np.add.at(n, j, 1); np.add.at(a, j, s[ea].to_numpy()); np.add.at(b, j, s[eb].to_numpy())
        pts.append((a.sum() - b.sum()) / n.sum()); boots.append((a[draws].sum(1) - b[draws].sum(1)) / n[draws].sum(1))
    return float(np.mean(pts)), np.mean(boots, axis=0), pts
out = []
for name, ea in (('GlobalFixed (primary)', 'e_gf'), ('GLOBAL/XGBoost/S6 (secondary)', 'e_s6'), ('JointSpecialist (secondary)', 'e_js')):
    for band in ('overall', 'LOW', 'MEDIUM', 'HIGH'):
        pt, boot, pts = contrast(band, ea, 'e_rule'); lo, hi = np.percentile(boot, [2.5, 97.5])
        p = min(1.0, 2 * (min(int((boot <= 0).sum()), int((boot >= 0).sum())) + 1) / (B + 1))
        out.append(dict(comparator=name, band=band, comparator_minus_rule_pp=pt, ci95_lo=lo, ci95_hi=hi, p_raw=p, repeat_min=min(pts), repeat_max=max(pts)))
res = pd.DataFrame(out)
m = res.comparator.str.startswith('GlobalFixed'); ps = res.loc[m, 'p_raw'].to_numpy(); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
for rk, j in enumerate(o): run = max(run, (len(ps) - rk) * ps[j]); adj[j] = min(1.0, run)
res['p_holm_primary4'] = np.nan; res.loc[m, 'p_holm_primary4'] = adj
adir = HERE / 'artifacts' / 'analysis'
res.to_csv(adir / 'posthoc_rule_specialist.csv', index=False)
L = ['# POST-HOC / EXPLORATORY: RuleSpecialist (LOW=S2, MEDIUM=S6, HIGH=S7, global XGBoost) vs comparators, data 21 family-grouped run', '',
     'Rule derived from the C1-C3 results of the same data -> optimistic, not confirmatory. No refits. Positive = RuleSpecialist has lower MAE. Family bootstrap 4000, seed 2026.', '',
     '| comparator | band | comparator MAE - rule MAE (pp) | 95% CI | per-repeat range | p raw | p Holm (primary 4) |', '|---|---|---:|---|---|---:|---:|']
for _, r in res.iterrows():
    h = '' if np.isnan(r.p_holm_primary4) else f'{r.p_holm_primary4:.4f}'
    L.append(f'| {r.comparator} | {r.band} | {r.comparator_minus_rule_pp:.3f} | [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}] | {r.repeat_min:.3f} .. {r.repeat_max:.3f} | {r.p_raw:.4f} | {h} |')
(adir / 'posthoc_rule_specialist.md').write_text('\n'.join(L), encoding='utf-8'); print('\n'.join(L))
