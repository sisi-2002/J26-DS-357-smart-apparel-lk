"""Band-vs-band comparison of the gain from adding a source to CAD (no refits, held-out predictions only).

usage: python -B band_gain_comparison.py runs\\new_data_N

For each global model family and each source X in {OPS, ERP}:
    gain_band = MAE(CAD) - MAE(CAD + X)         (S2 - S6 for OPS, S2 - S4 for ERP; positive = X helps)
ONE style-grouped bootstrap (styles resampled once; every band is computed from the SAME resample) gives
95% CIs for every gain and for gain_HIGH-gain_LOW, gain_MEDIUM-gain_LOW, gain_HIGH-gain_MEDIUM.
"Sources differ by band" is claimed only if at least one of the three differences has a CI excluding 0.
No thresholds; nothing here changes data or selections.  Writes artifacts/analysis/band_gain_comparison.{csv,md}.
"""
import sys, json
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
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
            if key.startswith('GLOBAL/'): row[key[7:]] = v[k]
        recs.append(row)
df = pd.DataFrame(recs)
BANDS = ('LOW', 'MEDIUM', 'HIGH')
styles = np.sort(df['style'].unique()); sidx = {s: j for j, s in enumerate(styles)}
si = df['style'].map(sidx).to_numpy(); bi = df['band'].map({b: j for j, b in enumerate(BANDS)}).to_numpy(dtype=float)
valid = ~np.isnan(bi); si, bi_, dfv = si[valid], bi[valid].astype(int), df[valid]
S = len(styles)
cnt = np.zeros((S, 3)); np.add.at(cnt, (si, bi_), 1)
B = 4000; rng = np.random.default_rng(2026)
draws = rng.integers(0, S, size=(B, S))                  # the SAME resamples for every band / model / source
cnt_b = np.stack([cnt[draws, b].sum(axis=1) for b in range(3)], axis=1)       # (B, 3)
def band_sums(arm_col):
    e = (dfv[arm_col] - dfv['y']).abs().to_numpy(); s = np.zeros((S, 3)); np.add.at(s, (si, bi_), e); return s
def ci(a): return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
out = []
for model in ('XGBoost', 'RandomForest', 'ElasticNet'):
    s2 = band_sums(f'{model}/S2'); mae2 = s2.sum(0) / cnt.sum(0)
    for src, arm in (('OPS', 'S6'), ('ERP', 'S4')):
        sx = band_sums(f'{model}/{arm}')
        pt_gain = (s2.sum(0) - sx.sum(0)) / cnt.sum(0)
        boot = np.stack([(s2[draws, b].sum(axis=1) - sx[draws, b].sum(axis=1)) / cnt_b[:, b] for b in range(3)], axis=1)
        for j, b in enumerate(BANDS):
            lo, hi = ci(boot[:, j])
            out.append(dict(model=model, source=src, kind='gain', item=b, pp=round(float(pt_gain[j]), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                            pct_of_CAD_MAE=round(100 * float(pt_gain[j]) / float(mae2[j]), 2), ci_excludes_0=bool(lo > 0 or hi < 0), n_lays=int(cnt[:, j].sum())))
        for a, b in (('HIGH', 'LOW'), ('MEDIUM', 'LOW'), ('HIGH', 'MEDIUM')):
            ja, jb = BANDS.index(a), BANDS.index(b)
            d = boot[:, ja] - boot[:, jb]; lo, hi = ci(d)
            out.append(dict(model=model, source=src, kind='band_difference', item=f'gain_{a} - gain_{b}', pp=round(float(pt_gain[ja] - pt_gain[jb]), 4),
                            ci_lo=round(lo, 4), ci_hi=round(hi, 4), pct_of_CAD_MAE=np.nan, ci_excludes_0=bool(lo > 0 or hi < 0), n_lays=np.nan))
res = pd.DataFrame(out)
adir = HERE / 'artifacts' / 'analysis'; adir.mkdir(parents=True, exist_ok=True)
res.to_csv(adir / 'band_gain_comparison.csv', index=False)
lines = [f'# Band-vs-band gain from adding a source to CAD: {HERE.name}', '',
         'Held-out predictions of the global models, style-grouped bootstrap (4000 resamples, seed 2026, one resample shared by all bands). '
         'gain = MAE(CAD) - MAE(CAD + source), pp, positive = the source helps. No thresholds. Exploratory, not factory-validated.', '']
for model in ('XGBoost', 'RandomForest', 'ElasticNet'):
    lines += [f'## {model}', '', '| Source | Band | gain (pp) [95% CI] | % of CAD-only MAE | CI excludes 0 |', '|---|---|---|---:|:-:|']
    for src in ('OPS', 'ERP'):
        for b in BANDS:
            r = res[(res.model == model) & (res.source == src) & (res.item == b)].iloc[0]
            lines.append(f"| {src} | {b} | {r.pp:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {r.pct_of_CAD_MAE:.1f}% | {'yes' if r.ci_excludes_0 else 'no'} |")
    lines += ['', '| Source | Band difference | difference (pp) [95% CI] | CI excludes 0 |', '|---|---|---|:-:|']
    for src in ('OPS', 'ERP'):
        sub = res[(res.model == model) & (res.source == src) & (res.kind == 'band_difference')]
        for _, r in sub.iterrows():
            lines.append(f"| {src} | {r['item']} | {r.pp:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {'yes' if r.ci_excludes_0 else 'no'} |")
        verdict = 'bands differ (at least one difference CI excludes 0)' if sub.ci_excludes_0.any() else 'cannot be confirmed (all difference CIs include 0)'
        lines.append(f'| **{src}** | **verdict** | **{verdict}** | |')
    lines.append('')
lines += ['Note: 3 band differences x 2 sources x 3 models = 18 intervals per run; a single CI excluding 0 may be chance (no multiplicity correction).']
(adir / 'band_gain_comparison.md').write_text('\n'.join(lines), encoding='utf-8')
print(HERE.name)
x = res[(res.model == 'XGBoost')]
print(x[['source', 'kind', 'item', 'pp', 'ci_lo', 'ci_hi', 'pct_of_CAD_MAE', 'ci_excludes_0']].to_string(index=False))
