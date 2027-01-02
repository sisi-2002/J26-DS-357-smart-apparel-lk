"""POST-HOC / EXPLORATORY confounding check for Novelty 2 v2 on data 23.  No model fits; reads stored lay_level.csv and style_level.csv only.
Writes only to artifacts/novelty2_v2_confounding/.  Locked files and the run outputs are not changed."""
import sys; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, hashlib, json
from pathlib import Path
A = Path(__file__).resolve().parent / 'artifacts'
S = A / 'novelty2_v2'; O = A / 'novelty2_v2_confounding'; O.mkdir(exist_ok=True)
B, SEED = 4000, 2026
lay = pd.read_csv(S / 'lay_level.csv'); sty = pd.read_csv(S / 'style_level.csv')
lay = lay[lay.band.isin(['LOW', 'MEDIUM', 'HIGH'])].copy()      # the single UNKNOWN-band lay is left out of band analyses
sty = sty.sort_values('nov_knn').reset_index(drop=True)
sty['bin'] = pd.qcut(sty.nov_knn.rank(method='first'), 5, labels=False) + 1
lay = lay.merge(sty[['style', 'bin']], on='style')
bands = ['LOW', 'MEDIUM', 'HIGH']; comps = np.array(sorted(lay.component.unique())); C = len(comps); ci = {c: i for i, c in enumerate(comps)}
lay['ci'] = lay.component.map(ci); lay['bi'] = lay.band.map({b: i for i, b in enumerate(bands)}); lay['b'] = lay['bin'] - 1
# per-component cells: sum |err|, count, sum y   [C, bin, band]
sa = np.zeros((C, 5, 3)); n = np.zeros((C, 5, 3)); sy = np.zeros((C, 5, 3))
np.add.at(sa, (lay.ci, lay.b, lay.bi), lay.abs_s); np.add.at(n, (lay.ci, lay.b, lay.bi), 1); np.add.at(sy, (lay.ci, lay.b, lay.bi), lay.y)
rng = np.random.default_rng(SEED); W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(B)]).astype(float)   # B x C
def cell(w):                       # weighted totals -> [bin, band]
    return np.einsum('c,cbk->bk', w, sa), np.einsum('c,cbk->bk', w, n), np.einsum('c,cbk->bk', w, sy)
def stat(w):
    a, m, y = cell(w)
    with np.errstate(all='ignore'):
        mae_bin = a.sum(1) / m.sum(1); mae_cell = a / m
        share = m / m.sum(1, keepdims=True)
        raw = mae_bin[4] - mae_bin[0]
        std = (share[4] * (mae_cell[4] - mae_cell[0])).sum()                      # bin-1 cells re-weighted to bin-5 band mix
        std_b = (share[0] * (mae_cell[4] - mae_cell[0])).sum()                    # ... or to bin-1 band mix
        within = mae_cell[4] - mae_cell[0]
    return raw, std, std_b, within, mae_bin, share, y.sum(1) / m.sum(1)
obs = stat(np.ones(C)); boot = [stat(w) for w in W]
def ci95(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return (np.percentile(v, 2.5), np.percentile(v, 97.5), len(v)) if len(v) else (np.nan, np.nan, 0)
def pval(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return min(1, 2 * (min((v <= 0).sum(), (v >= 0).sum()) + 1) / (len(v) + 1))
rows = []
# integrity: bins re-built here must give the reported MAE
report = pd.read_csv(S / 'bins_primary_specialist.csv'); mcol = [c for c in report.columns if 'mae' in c.lower()][0]
integ = float(np.max(np.abs(obs[4] - report[mcol].to_numpy(float)[:5])))
# 1 composition
comp = pd.DataFrame({'bin': range(1, 6), 'lays': n.sum((0, 2)).astype(int)})
for k, b in enumerate(bands): comp['share_' + b] = obs[5][:, k]
comp['mean_waste_pct'] = obs[6]; comp['MAE_specialist'] = obs[4]
comp.to_csv(O / 'C1_composition_by_bin.csv', index=False)
# 2/3 standardised and within-band H1
for name, k in [('H1 raw (bin5-bin1)', 0), ('H1 standardised to bin-5 band mix', 1), ('H1 standardised to bin-1 band mix', 2)]:
    v = [b[k] for b in boot]; lo, hi, _ = ci95(v); rows.append([name, obs[k], lo, hi, pval(v)])
for j, b in enumerate(bands):
    v = [x[3][j] for x in boot]; lo, hi, nv = ci95(v); rows.append([f'H1 within band {b} (valid draws {nv}/{B})', obs[3][j], lo, hi, pval(v)])
pd.DataFrame(rows, columns=['analysis', 'estimate_pp', 'ci_lo', 'ci_hi', 'raw_p']).to_csv(O / 'C2_C3_H1_adjusted.csv', index=False)
# 4 style-level WLS, component bootstrap
g = lay.groupby('style'); st = sty.merge(pd.DataFrame({'mean_waste': g.y.mean(), 'sh_LOW': g.band.apply(lambda s: (s == 'LOW').mean()), 'sh_MED': g.band.apply(lambda s: (s == 'MEDIUM').mean())}).reset_index(), on='style')
st['ci'] = st.component.map(ci); st = st.dropna(subset=['ci']); st['ci'] = st.ci.astype(int)
idx = [np.where(st.ci.values == c)[0] for c in range(C)]
def wls(rows_, cols):
    X = np.column_stack([np.ones(len(rows_))] + [st[c].values[rows_] for c in cols]); y = st.mae_s.values[rows_]; w = np.sqrt(st.lays.values[rows_])
    return np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
specs = {'M0 MAE ~ novelty': ['nov_knn'], 'M1 + style mean waste': ['nov_knn', 'mean_waste'], 'M2 + band shares': ['nov_knn', 'sh_LOW', 'sh_MED'], 'M3 + mean waste + band shares': ['nov_knn', 'mean_waste', 'sh_LOW', 'sh_MED']}
out = []
for name, cols in specs.items():
    est = wls(np.arange(len(st)), cols)[1]; bs = []
    for w in W[:2000]:
        r = np.concatenate([np.tile(idx[c], int(w[c])) for c in range(C) if w[c] > 0]); bs.append(wls(r, cols)[1])
    lo, hi, _ = ci95(bs); out.append([name, est, lo, hi, pval(bs)])
pd.DataFrame(out, columns=['model', 'novelty_coef_pp_per_unit', 'ci_lo', 'ci_hi', 'raw_p']).to_csv(O / 'C4_regression_novelty_coef.csv', index=False)
(O / 'run_note.json').write_text(json.dumps({'label': 'post-hoc, exploratory; no model fits; B=4000 (regression 2000 draws), seed 2026', 'integrity_max_abs_diff_MAE_vs_report': integ, 'input_sha256': {f: hashlib.sha256((S / f).read_bytes()).hexdigest() for f in ['lay_level.csv', 'style_level.csv']}}, indent=1))
print('integrity max |MAE diff| vs report:', round(integ, 6))
