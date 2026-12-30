"""Confirmatory analysis fixed BEFORE new data 18 (see runs/PROTOCOL_data18.md).  Read-only, no refits.

usage: python -B runs\\confirmatory_holm.py runs\\new_data_N

Exactly three pre-registered contrasts, all for the fixed GLOBAL XGBoost model, held-out predictions:
  C1  MEDIUM band: gain from adding OPS to CAD   = MAE(S2) - MAE(S6)
  C2  HIGH   band: gain from adding OPS to CAD   = MAE(S2) - MAE(S6)
  C3  HIGH   band: gain from adding ERP to CAD   = MAE(S2) - MAE(S4)
Inference: style-grouped bootstrap (4000 resamples, seed 2026, one shared resample), two-sided bootstrap p-value
p = min(1, 2 * (min(#boot<=0, #boot>=0) + 1) / (B + 1)), Holm step-down adjustment over the 3 p-values (family alpha 0.05),
plus Bonferroni-adjusted intervals (level 1 - 0.05/3).  A contrast is "confirmed" only if its Holm-adjusted p < 0.05 AND the gain is positive.
Everything else (other bands, ERP in MEDIUM, RandomForest, ElasticNet, band differences, specialist-vs-global...) is EXPLORATORY.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import newdata_inputs as ni
ni.setup_paths()
inp = ni.build_all(); y = inp['y']; rows = inp['rows']
style_of = {r['row_index']: r['group_id'] for r in rows}
R = HERE / 'artifacts' / 'primary_v1'
recs = []
for f in range(1, 6):
    d = json.load(open(R / f'outer_{f}.json'))
    for k, i in enumerate(d['test_indices']):
        row = {'band': d['bands'][k], 'style': style_of[i], 'y': float(y.loc[i])}
        for key, v in d['predictions'].items():
            if key.startswith('GLOBAL/XGBoost/'): row[key[7:]] = v[k]
        recs.append(row)
df = pd.DataFrame(recs)
CONTRASTS = [('C1', 'MEDIUM', 'OPS', 'S6'), ('C2', 'HIGH', 'OPS', 'S6'), ('C3', 'HIGH', 'ERP', 'S4')]
styles = np.sort(df['style'].unique()); sidx = {s: j for j, s in enumerate(styles)}; S = len(styles)
B = 4000; rng = np.random.default_rng(2026)
draws = rng.integers(0, S, size=(B, S))          # identical resamples to band_gain_comparison.py
out = []
for cid, band, src, arm in CONTRASTS:
    sub = df[df['band'] == band]
    si = sub['style'].map(sidx).to_numpy()
    e2 = (sub['XGBoost/S2'] - sub['y']).abs().to_numpy(); ex = (sub[f'XGBoost/{arm}'] - sub['y']).abs().to_numpy()
    n = np.zeros(S); a2 = np.zeros(S); ax = np.zeros(S)
    np.add.at(n, si, 1); np.add.at(a2, si, e2); np.add.at(ax, si, ex)
    boot = (a2[draws].sum(axis=1) - ax[draws].sum(axis=1)) / n[draws].sum(axis=1)
    point = (a2.sum() - ax.sum()) / n.sum()
    p = min(1.0, 2 * (min(int((boot <= 0).sum()), int((boot >= 0).sum())) + 1) / (B + 1))
    lo95, hi95 = np.percentile(boot, [2.5, 97.5]); a = 0.05 / 3
    lob, hib = np.percentile(boot, [100 * a / 2, 100 * (1 - a / 2)])
    out.append(dict(id=cid, band=band, source=src, gain_pp=point, ci95_lo=lo95, ci95_hi=hi95, bonf_ci_lo=lob, bonf_ci_hi=hib,
                    p_raw=p, pct_of_CAD_MAE=100 * point / (a2.sum() / n.sum()), n_lays=int(n.sum())))
res = pd.DataFrame(out)
order = np.argsort(res['p_raw'].to_numpy()); m = len(res); adj = np.empty(m); running = 0.0
for rank, j in enumerate(order):                      # Holm step-down
    running = max(running, (m - rank) * res['p_raw'].iloc[j]); adj[j] = min(1.0, running)
res['p_holm'] = adj
res['confirmed'] = (res['p_holm'] < 0.05) & (res['gain_pp'] > 0)
adir = HERE / 'artifacts' / 'analysis'; adir.mkdir(parents=True, exist_ok=True)
res.to_csv(adir / 'confirmatory_holm.csv', index=False)
L = [f'# Confirmatory contrasts (pre-registered, Holm): {HERE.name}', '',
     'Fixed GLOBAL XGBoost, held-out predictions, style-grouped bootstrap (4000, seed 2026). gain = MAE(CAD) - MAE(CAD + source), pp, positive = source helps. '
     'p = two-sided bootstrap p; Holm over these 3 only. Bonferroni CI = level 1 - 0.05/3.', '',
     '| ID | Band | Source | gain (pp) | 95% CI | Bonferroni CI | % of CAD MAE | p raw | p Holm | Confirmed |', '|---|---|---|---:|---|---|---:|---:|---:|:-:|']
for _, r in res.iterrows():
    L.append(f"| {r['id']} | {r.band} | {r.source} | {r.gain_pp:.3f} | [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}] | [{r.bonf_ci_lo:.3f}, {r.bonf_ci_hi:.3f}] | "
             f"{r.pct_of_CAD_MAE:.1f}% | {r.p_raw:.4f} | {r.p_holm:.4f} | {'YES' if r.confirmed else 'no'} |")
L += ['', 'All other comparisons in this run (band_gain_comparison.md, source_gap_bootstrap.csv, xgb_vs_rf_bootstrap.csv, the 63 comparisons, '
      'specialist-vs-global) are EXPLORATORY: uncorrected for multiplicity.']
(adir / 'confirmatory_holm.md').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L))
