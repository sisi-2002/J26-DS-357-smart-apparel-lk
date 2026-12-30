"""POST-HOC / SENSITIVITY additions for data 20.  Added AFTER the locked C1-C3 results were seen.
Nothing in the locked protocol, scripts, grid, seeds or results is changed; nothing is refitted; no data file is changed.

usage: python -B runs\\new_data_20\\posthoc_sensitivity_data19.py

(1) Specialist vs Global, 4 comparisons (LOW, MEDIUM, HIGH, overall): GlobalFixed MAE minus JointSpecialist MAE (positive = Specialist lower),
    repeated grouped CV 5x5 (same 5 repeats, same style resample: 4000, seed 2026, as confirmatory_holm_repeated.py),
    two-sided bootstrap p, Holm over these 4 p-values only (alpha 0.05).
(2) waste_kg mismatches (|kg/implied - 1| >= 1 %): largest absolute difference in kg and how many are explained by rounding of
    actual_waste_kg to 0.01 kg, i.e. |actual_kg - implied_kg| <= 0.005 kg.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import newdata_inputs as ni
ni.setup_paths()
inp = ni.build_all(); y = inp['y']; rows = inp['rows']; E = inp['eligible']
adir = HERE / 'artifacts' / 'analysis'; adir.mkdir(parents=True, exist_ok=True)

# ---------------- (1) Specialist vs Global, Holm over 4 ----------------
style_of = {r['row_index']: r['group_id'] for r in rows}
reps = []
for r in range(5):
    recs = []
    for f in range(1, 6):
        d = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'outer_{f}.json'))
        for k, i in enumerate(d['test_indices']):
            recs.append({'idx': i, 'band': d['bands'][k], 'style': style_of[i], 'y': float(y.loc[i]),
                         'G': d['predictions']['GlobalFixed'][k], 'S': d['predictions']['JointSpecialist'][k]})
    df = pd.DataFrame(recs); assert df['idx'].is_unique and len(df) == len(rows); reps.append(df)
styles = np.sort(reps[0]['style'].unique()); sidx = {s: j for j, s in enumerate(styles)}; S = len(styles)
B = 4000; draws = np.random.default_rng(2026).integers(0, S, size=(B, S))


def per_style(df, band, col):
    sub = df if band == 'overall' else df[df['band'] == band]
    si = sub['style'].map(sidx).to_numpy(); n = np.zeros(S); a = np.zeros(S)
    np.add.at(n, si, 1); np.add.at(a, si, (sub[col] - sub['y']).abs().to_numpy()); return n, a


out = []
for band in ('LOW', 'MEDIUM', 'HIGH', 'overall'):
    pts, boots = [], []
    for df in reps:
        n, g = per_style(df, band, 'G'); _, s = per_style(df, band, 'S')
        pts.append((g.sum() - s.sum()) / n.sum())
        boots.append((g[draws].sum(axis=1) - s[draws].sum(axis=1)) / n[draws].sum(axis=1))
    boot = np.mean(boots, axis=0); pt = float(np.mean(pts))
    p = min(1.0, 2 * (min(int((boot <= 0).sum()), int((boot >= 0).sum())) + 1) / (B + 1))
    lo, hi = np.percentile(boot, [2.5, 97.5]); a = 0.05 / 4; lb, hb = np.percentile(boot, [100 * a / 2, 100 * (1 - a / 2)])
    out.append(dict(band=band, global_minus_specialist_pp=pt, ci95_lo=lo, ci95_hi=hi, bonf4_lo=lb, bonf4_hi=hb, p_raw=p,
                    repeat_min=min(pts), repeat_max=max(pts)))
res = pd.DataFrame(out)
order = np.argsort(res['p_raw'].to_numpy()); m = len(res); adj = np.empty(m); run = 0.0
for rank, j in enumerate(order):
    run = max(run, (m - rank) * res['p_raw'].iloc[j]); adj[j] = min(1.0, run)
res['p_holm4'] = adj; res['holm_significant'] = (res['p_holm4'] < 0.05) & (res['global_minus_specialist_pp'] > 0)
res.to_csv(adir / 'posthoc_specialist_vs_global_holm4.csv', index=False)

# ---------------- (2) waste_kg rounding ----------------
num = lambda s: pd.to_numeric(pd.Series(s), errors='coerce').to_numpy(dtype=float)
area, gsm, kg, pct = num(E['OPS.lay_spread_area_m2']), num(E['ERP.primary_fabric_gsm']), num(E['OPS.actual_waste_kg']), num(E['OPS.actual_waste_pct'])
implied = area * gsm / 1000 * pct / 100
testable = np.isfinite(implied) & np.isfinite(kg) & (implied > 0)
ratio = np.full(len(E), np.nan); ratio[testable] = kg[testable] / implied[testable]
bad = testable & (np.abs(ratio - 1) >= 0.01)
diff = np.abs(kg - implied)
EPS = 1e-9
rounded = bad & (diff <= 0.005 + EPS)
unexpl = bad & ~rounded
k = {'tolerance_ratio': 0.01, 'testable': int(testable.sum()), 'mismatch': int(bad.sum()),
     'max_abs_diff_kg_among_mismatch': float(diff[bad].max()),
     'median_abs_diff_kg_among_mismatch': float(np.median(diff[bad])),
     'explained_by_0.005kg_rounding': int(rounded.sum()), 'not_explained': int(unexpl.sum()),
     'explained_share': float(rounded.sum() / bad.sum()),
     'max_abs_diff_kg_not_explained': float(diff[unexpl].max()) if unexpl.any() else None,
     'not_explained_kg_small_lt_0.05': int((unexpl & (kg < 0.05)).sum())}
if unexpl.any():
    ux = pd.DataFrame({'lay_id': E['OPS.lay_id'].to_numpy()[unexpl] if 'OPS.lay_id' in E else np.where(unexpl)[0],
                       'area_m2': area[unexpl], 'gsm': gsm[unexpl], 'waste_pct': pct[unexpl], 'actual_kg': kg[unexpl],
                       'implied_kg': implied[unexpl], 'abs_diff_kg': diff[unexpl], 'ratio': ratio[unexpl]}).sort_values('abs_diff_kg', ascending=False)
    ux.to_csv(adir / 'waste_kg_mismatch_not_explained_by_rounding.csv', index=False); k['top5_not_explained'] = ux.head(5).round(4).to_dict('records')
(adir / 'posthoc_waste_kg_rounding.json').write_text(json.dumps(k, indent=1), encoding='utf-8')

L = ['# POST-HOC / SENSITIVITY additions, data 20 (added after the locked C1-C3 results were seen; locked results/rules unchanged)', '',
     '## (1) Specialist vs Global, 4 comparisons, Holm over these 4 (post-hoc)', '',
     'GlobalFixed MAE minus JointSpecialist MAE (positive = Specialist lower), repeated CV 5x5, same style bootstrap (4000, seed 2026), two-sided p, Holm over 4.', '',
     '| Band | diff (pp) | 95% CI | Bonferroni(4) CI | per-repeat range | p raw | p Holm(4) | Holm-significant |', '|---|---:|---|---|---|---:|---:|:-:|']
for _, r in res.iterrows():
    L.append(f"| {r.band} | {r.global_minus_specialist_pp:.3f} | [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}] | [{r.bonf4_lo:.3f}, {r.bonf4_hi:.3f}] | {r.repeat_min:.3f} .. {r.repeat_max:.3f} | {r.p_raw:.4f} | {r.p_holm4:.4f} | {'YES' if r.holm_significant else 'no'} |")
L += ['', 'Caveats: post-hoc; Specialist had more selection freedom than Global (D13 equalised the grid, not the number of choices); repeats share the same lays; same CAD file as data 15-18.', '',
      '## (2) waste_kg mismatches and 0.005 kg rounding (sensitivity)', '', '```', json.dumps(k, indent=1), '```']
(adir / 'posthoc_sensitivity_data19.md').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L))
