"""Repeated-CV (5 folds x 5 repeats) version of the locked confirmatory analysis.  Read-only, no refits.

usage: python -B runs\\confirmatory_holm_repeated.py runs\\new_data_N      (needs artifacts/rep0 .. rep4, each a complete run)

FAMILY-GROUPING VARIANT (runs/PROTOCOL_data21_family.md): identical logic; group_id is ERP.style_family, so every "style" below is a family.
Fold repeat r uses the family-grouped balanced allocator with seed 20261019 + 1000*r (FOLD_REPEAT=r); all selections, grids,
the CI rule (D12) and the one-choice Global comparator (D13) are exactly the locked ones.  Each lay has one held-out prediction per repeat.

Confirmatory (fixed before data 19; fixed GLOBAL XGBoost only), per repeat r:
  C1 MEDIUM OPS = MAE(S2)-MAE(S6)   C2 HIGH OPS = MAE(S2)-MAE(S6)   C3 HIGH ERP = MAE(S2)-MAE(S4)
Estimate = mean over the 5 repeats of the per-repeat gain.  Band of a lay is the one assigned in that repeat's outer training fold.
Inference: ONE family resample (4000, seed 2026) shared by all repeats/contrasts; bootstrap gain = mean over repeats of the per-repeat gain
on that resample.  Two-sided bootstrap p, Holm over the 3 p-values (alpha 0.05), Bonferroni CIs (level 1-0.05/3).
Exploratory (no correction): Specialist (JointSpecialist) minus GlobalFixed MAE per band/overall, same bootstrap.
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
style_of = {r['row_index']: r['group_id'] for r in rows}   # group_id = style_family in this folder (D14): the bootstrap resamples families
NREP = 5
BANDS = ('LOW', 'MEDIUM', 'HIGH')
reps = []
for r in range(NREP):
    root = HERE / 'artifacts' / f'rep{r}'
    recs = []
    for f in range(1, 6):
        d = json.load(open(root / f'outer_{f}.json'))
        for k, i in enumerate(d['test_indices']):
            row = {'idx': i, 'band': d['bands'][k], 'style': style_of[i], 'y': float(y.loc[i])}
            for key in ('GLOBAL/XGBoost/S2', 'GLOBAL/XGBoost/S4', 'GLOBAL/XGBoost/S6', 'JointSpecialist', 'GlobalFixed'):
                row[key] = d['predictions'][key][k]
            recs.append(row)
    df = pd.DataFrame(recs)
    assert df['idx'].is_unique and len(df) == len(rows), f'repeat {r}: every lay must be held out exactly once'
    reps.append(df)
styles = np.sort(reps[0]['style'].unique()); sidx = {s: j for j, s in enumerate(styles)}; S = len(styles)
B = 4000; rng = np.random.default_rng(2026)
draws = rng.integers(0, S, size=(B, S))


def per_style(df, band, err):
    sub = df if band == 'overall' else df[df['band'] == band]
    si = sub['style'].map(sidx).to_numpy(); n = np.zeros(S); a = np.zeros(S)
    np.add.at(n, si, 1); np.add.at(a, si, err(sub)); return n, a


def contrast(band, e_a, e_b):
    """mean over repeats of MAE_a - MAE_b inside `band`; returns point, bootstrap vector, per-repeat points, CAD-style baseline."""
    pts, boots, base = [], [], []
    for df in reps:
        n, a = per_style(df, band, e_a); _, b = per_style(df, band, e_b)
        pts.append((a.sum() - b.sum()) / n.sum()); base.append(a.sum() / n.sum())
        boots.append((a[draws].sum(axis=1) - b[draws].sum(axis=1)) / n[draws].sum(axis=1))
    return float(np.mean(pts)), np.mean(boots, axis=0), pts, float(np.mean(base))


absx = lambda col: (lambda s: (s[col] - s['y']).abs().to_numpy())
CONTRASTS = [('C1', 'MEDIUM', 'OPS', 'GLOBAL/XGBoost/S6'), ('C2', 'HIGH', 'OPS', 'GLOBAL/XGBoost/S6'), ('C3', 'HIGH', 'ERP', 'GLOBAL/XGBoost/S4')]
out = []
for cid, band, src, col in CONTRASTS:
    pt, boot, pts, base = contrast(band, absx('GLOBAL/XGBoost/S2'), absx(col))
    p = min(1.0, 2 * (min(int((boot <= 0).sum()), int((boot >= 0).sum())) + 1) / (B + 1))
    lo, hi = np.percentile(boot, [2.5, 97.5]); a = 0.05 / 3; lb, hb = np.percentile(boot, [100 * a / 2, 100 * (1 - a / 2)])
    out.append(dict(id=cid, band=band, source=src, gain_pp=pt, ci95_lo=lo, ci95_hi=hi, bonf_lo=lb, bonf_hi=hb, p_raw=p,
                    pct_of_CAD_MAE=100 * pt / base, repeat_min=min(pts), repeat_max=max(pts), repeats=';'.join(f'{v:.3f}' for v in pts)))
res = pd.DataFrame(out)
order = np.argsort(res['p_raw'].to_numpy()); m = len(res); adj = np.empty(m); run = 0.0
for rank, j in enumerate(order):
    run = max(run, (m - rank) * res['p_raw'].iloc[j]); adj[j] = min(1.0, run)
res['p_holm'] = adj; res['confirmed'] = (res['p_holm'] < 0.05) & (res['gain_pp'] > 0)
exp = []
for band in ('overall',) + BANDS:
    pt, boot, pts, base = contrast(band, absx('GlobalFixed'), absx('JointSpecialist'))   # positive = Specialist lower MAE
    lo, hi = np.percentile(boot, [2.5, 97.5])
    exp.append(dict(band=band, global_minus_specialist_pp=pt, ci95_lo=lo, ci95_hi=hi, repeat_min=min(pts), repeat_max=max(pts)))
exp = pd.DataFrame(exp)
adir = HERE / 'artifacts' / 'analysis'; adir.mkdir(parents=True, exist_ok=True)
res.to_csv(adir / 'confirmatory_holm_repeated.csv', index=False); exp.to_csv(adir / 'exploratory_specialist_vs_global_repeated.csv', index=False)
L = [f'# Confirmatory contrasts, repeated grouped CV 5x5, Holm: {HERE.name}', '',
     'Fixed GLOBAL XGBoost; estimate = mean over 5 repeats; family-grouped bootstrap (4000, seed 2026, one shared resample); two-sided bootstrap p; Holm over these 3 only; Bonferroni level 1-0.05/3.', '',
     '| ID | Band | Source | gain (pp) | 95% CI | Bonferroni CI | % of CAD MAE | per-repeat range | p raw | p Holm | Confirmed |', '|---|---|---|---:|---|---|---:|---|---:|---:|:-:|']
for _, r in res.iterrows():
    L.append(f"| {r['id']} | {r.band} | {r.source} | {r.gain_pp:.3f} | [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}] | [{r.bonf_lo:.3f}, {r.bonf_hi:.3f}] | {r.pct_of_CAD_MAE:.1f}% | "
             f"{r.repeat_min:.3f} .. {r.repeat_max:.3f} | {r.p_raw:.4f} | {r.p_holm:.4f} | {'YES' if r.confirmed else 'no'} |")
L += ['', '## Exploratory (uncorrected): GlobalFixed MAE minus JointSpecialist MAE (positive = Specialist lower)', '',
      '| Band | diff (pp) | 95% CI | per-repeat range |', '|---|---:|---|---|']
for _, r in exp.iterrows():
    L.append(f"| {r.band} | {r.global_minus_specialist_pp:.3f} | [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}] | {r.repeat_min:.3f} .. {r.repeat_max:.3f} |")
L += ['', 'Everything other than C1-C3 is exploratory.  The bootstrap resamples families; the 5 repeats share the same lays, so they are not independent evidence.']
(adir / 'confirmatory_holm_repeated.md').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L))
