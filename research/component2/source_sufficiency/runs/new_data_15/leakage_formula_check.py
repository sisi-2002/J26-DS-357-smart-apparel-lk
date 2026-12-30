"""Part 3: are the top inputs pre-cut, are they derived from waste/post-cut data, and does any near-exact
formula rebuild actual_waste_pct from inputs?  Read-only diagnostics on the new data; no model fitting
beyond closed-form least squares."""
import itertools
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import newdata_inputs as ni

inp = ni.build_all()
E, X, y, audit, meta = inp['eligible'], inp['X'], inp['y'].to_numpy(), inp['audit_view'], inp['meta']
OUT = HERE / 'artifacts' / 'analysis'
res = {}
num = lambda s: pd.to_numeric(pd.Series(s), errors='coerce').to_numpy(dtype=float)

# ---------- A. timing / ancestry of the top inputs ----------
reg = {r['master_column']: r for r in meta['registry']}
eng = {r['feature']: r for r in meta['engineered']}
top = ['CAD.marker_efficiency_pct', 'OPS.end_allowance_to_marker_length', 'OPS.end_allowance_cm', 'CAD.marker_length_m',
       'OPS.planned_splice_count', 'OPS.shade_split_flag', 'OPS.pre_cut_inspection_flag', 'OPS.approved_defect_allowance_pct',
       'CAD.size_ratio_string', 'CAD.fabric_description', 'CAD.component_name', 'CAD.nap_rule', 'CAD.rotation_allowed']
rows = []
for n in top:
    r = reg.get(n) or eng.get(n) or {}
    src = n.split('.')[0]
    avail = E[f'{src}.prediction_time_availability'].iloc[0] if f'{src}.prediction_time_availability' in E else E['ERP.prediction_time_gate'].iloc[0]
    deps = audit[n]['dependencies']
    rows.append({'input': n, 'registry_classification': r.get('classification', 'ENGINEERED'),
                 'dataset_time_flag': avail, 'ancestry_has_postcut_or_target': any(d.split('.', 1)[1].startswith(ni.POST_CUT_PREFIXES) or d.endswith('actual_waste_pct') for d in deps),
                 'dependencies': ';'.join(d for d in deps if d != n)})
timing = pd.DataFrame(rows)
timing.to_csv(OUT / 'top_input_timing_ancestry.csv', index=False)
print(timing.to_string(index=False, max_colwidth=60))
print('\nunique values of the dataset time flags:', {c: sorted(set(E[c].dropna())) for c in ('CAD.prediction_time_availability', 'OPS.prediction_time_availability', 'ERP.prediction_time_gate')})

# ---------- B. is efficiency derived from waste?  independent-measurement split ----------
eff = num(E['CAD.marker_efficiency_pct']); ineff = 100 - eff
has_plot = E['CAD.marker_file_ref'].notna().to_numpy()
def lin(x, t, mask=None):
    mask = np.ones(len(t), bool) if mask is None else mask
    mask = mask & np.isfinite(x) & np.isfinite(t)  # new data 11: rows with a missing efficiency are skipped
    A = np.c_[x[mask], np.ones(mask.sum())]
    coef, *_ = np.linalg.lstsq(A, t[mask], rcond=None)
    r = t[mask] - A @ coef
    return {'slope': coef[0], 'intercept': coef[1], 'R2': 1 - (r ** 2).sum() / ((t[mask] - t[mask].mean()) ** 2).sum(),
            'MAE': np.abs(r).mean(), 'max_abs_resid': np.abs(r).max(), 'n': int(mask.sum())}
res['waste_vs_inefficiency'] = {'all': lin(ineff, y), 'rows_with_plot_file(independently reproducible geometry)': lin(ineff, y, has_plot),
                                'rows_without_plot_file': lin(ineff, y, ~has_plot)}
print('\nwaste ~ (100-eff):'); print(json.dumps(res['waste_vs_inefficiency'], indent=1, default=float))

# ---------- C. waste_kg vs waste_pct: is one built from the other? ----------
area = num(E['OPS.lay_spread_area_m2']); gsm = num(E['ERP.primary_fabric_gsm']); kg = num(E['OPS.actual_waste_kg'])
implied_kg = area * gsm / 1000 * y / 100
ok = np.isfinite(implied_kg) & np.isfinite(kg) & (implied_kg > 0)
ratio = kg[ok] / implied_kg[ok]
res['waste_kg_vs_pct'] = {'n': int(ok.sum()), 'ratio_kg_over_(lay_area*gsm*pct)_quantiles[1,25,50,75,99]': np.percentile(ratio, [1, 25, 50, 75, 99]).round(4).tolist(),
                          'share_within_1pct_of_identity': float((np.abs(ratio - 1) < 0.01).mean()), 'corr': float(np.corrcoef(kg[ok], implied_kg[ok])[0, 1])}
print('\nwaste_kg vs area*gsm*waste_pct:', json.dumps(res['waste_kg_vs_pct'], default=float))

# ---------- D. variance structure: how much of waste is a function of the marker alone? ----------
df = pd.DataFrame({'m': E['CAD.marker_run_uid'], 'y': y, 'eff': eff})
size = df.groupby('m').y.transform('size')
multi = df[size >= 2]
mm = multi.groupby('m').y.transform('mean')
res['marker_fixed_effect'] = {'markers_with_2plus_lays': int(multi.m.nunique()), 'lays_in_them': len(multi),
                              'within_marker_std_pp': float((multi.y - mm).std()), 'total_std_pp_same_lays': float(multi.y.std()),
                              'share_of_variance_between_markers': float(1 - ((multi.y - mm) ** 2).sum() / ((multi.y - multi.y.mean()) ** 2).sum())}
print('markers with >=2 lays only:', json.dumps(res['marker_fixed_effect'], default=float))

# ---------- E. numeric closed-form formulas ----------
s6all = [n for n in meta['source_sets']['S6'] if meta['types'][n] in ('number', 'integer')]
M = pd.DataFrame({n: num(X[n]) for n in s6all})
s6num = [n for n in s6all if M[n].isna().mean() < 0.05]
M = M[s6num]
print('numeric S6 columns:', len(s6all), 'kept (<5% missing):', len(s6num), 'dropped:', sorted(set(s6all) - set(s6num)))
valid = M.notna().all(axis=1).to_numpy() & np.isfinite(y)
print('\nnumeric S6 inputs:', len(s6num), 'rows complete:', int(valid.sum()))
def fit_cols(cols):
    A = np.c_[[M[c].to_numpy()[valid] for c in cols]].T if cols else np.empty((valid.sum(), 0))
    A = np.c_[A, np.ones(valid.sum())]
    coef, *_ = np.linalg.lstsq(A, y[valid], rcond=None)
    r = y[valid] - A @ coef
    return {'cols': cols, 'R2': 1 - (r ** 2).sum() / ((y[valid] - y[valid].mean()) ** 2).sum(), 'MAE': np.abs(r).mean(),
            'max_abs': np.abs(r).max(), 'within_0.05pp': float((np.abs(r) < .05).mean()), 'within_0.5pp': float((np.abs(r) < .5).mean())}
tests = {'eff': ['CAD.marker_efficiency_pct'],
         'eff+end_allow_ratio': ['CAD.marker_efficiency_pct', 'OPS.end_allowance_to_marker_length'],
         'eff+end_allow_ratio+splice+defect': ['CAD.marker_efficiency_pct', 'OPS.end_allowance_to_marker_length', 'OPS.planned_splice_count', 'OPS.approved_defect_allowance_pct'],
         'ALL numeric S6 inputs (in-sample OLS)': s6num}
res['linear_formulas_in_sample'] = {k: fit_cols(v) for k, v in tests.items()}
for k, v in res['linear_formulas_in_sample'].items():
    print(f"{k:42s} R2={v['R2']:.4f} MAE={v['MAE']:.3f} max|r|={v['max_abs']:.2f} within0.05={v['within_0.05pp']:.3f} within0.5={v['within_0.5pp']:.3f}")

# pairwise expression search (one expression = a*f(xi,xj)+b), rank by MAE
cands = {}
cols = [c for c in s6num if M[c].std() > 0]
vals = {c: M[c].to_numpy() for c in cols}
for c in cols:
    cands[c] = vals[c]
for a, b in itertools.permutations(cols, 2):
    with np.errstate(all='ignore'):
        cands[f'({a})/({b})'] = vals[a] / vals[b]
for a, b in itertools.combinations(cols, 2):
    cands[f'({a})-({b})'] = vals[a] - vals[b]
    cands[f'({a})*({b})'] = vals[a] * vals[b]
    cands[f'1-({a})/({b})'] = 1 - vals[a] / vals[b]
    cands[f'1-({b})/({a})'] = 1 - vals[b] / vals[a]
best = []
yv = y[valid]
for name, v in cands.items():
    f = v[valid]
    if not np.isfinite(f).all() or f.std() == 0:
        continue
    A = np.c_[f, np.ones(len(f))]
    coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
    r = yv - A @ coef
    best.append((np.abs(r).mean(), np.abs(r).max(), float((np.abs(r) < .05).mean()), name, coef[0], coef[1]))
best.sort()
pd.DataFrame(best[:25], columns=['MAE', 'max_abs', 'within0.05pp', 'expression', 'slope', 'intercept']).to_csv(OUT / 'single_expression_search_top25.csv', index=False)
print(f'\nsingle-expression search over {len(best)} expressions: top 8 by MAE')
for r in best[:8]:
    print(f'  MAE={r[0]:.3f} max={r[1]:.2f} within0.05={r[2]:.3f}  {r[3]}  (slope {r[4]:.4g}, icpt {r[5]:.4g})')
res['best_single_expression'] = {'MAE': best[0][0], 'max_abs': best[0][1], 'within_0.05pp': best[0][2], 'expression': best[0][3]}
(OUT / 'leakage_formula_summary.json').write_text(json.dumps(res, indent=2, default=float))
