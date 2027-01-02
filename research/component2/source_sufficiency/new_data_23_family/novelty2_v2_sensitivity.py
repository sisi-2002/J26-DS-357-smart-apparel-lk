"""POST-HOC / EXPLORATORY sensitivity checks B1-B2 for Novelty 2 v2 on data 23.  No model fits; reads stored lay_level.csv / style_level.csv only.
Writes only to artifacts/novelty2_v2_sensitivity/.  Locked files and run outputs are not changed."""
import sys; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, hashlib, json
from pathlib import Path
A = Path(__file__).resolve().parent / 'artifacts'; S = A / 'novelty2_v2'; O = A / 'novelty2_v2_sensitivity'; O.mkdir(exist_ok=True)
B, SEED = 4000, 2026
lay = pd.read_csv(S / 'lay_level.csv'); sty = pd.read_csv(S / 'style_level.csv').sort_values('nov_knn').reset_index(drop=True)
sty['rank'] = sty.nov_knn.rank(method='first'); comps = np.array(sorted(lay.component.unique())); C = len(comps); ci = {c: i for i, c in enumerate(comps)}
lay['ci'] = lay.component.map(ci); rng = np.random.default_rng(SEED)
W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(B)]).astype(float)
def pct(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)
def pv(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return min(1, 2 * (min((v <= 0).sum(), (v >= 0).sum()) + 1) / (len(v) + 1))
def binned(nb, lo_q=None, hi_q=None):
    """bin label per style: equal-count groups; extremes option keeps only bottom/top share"""
    r = sty['rank'].values; n = len(sty)
    if lo_q is not None: lab = np.where(r <= lo_q * n, 0, np.where(r > (1 - lo_q) * n, 1, -1)); return pd.Series(lab, index=sty['style']), 2
    return pd.Series(np.minimum((r - 1) * nb // n, nb - 1).astype(int), index=sty['style']), nb
def contrast(labels, nb, mask=None):
    L = lay.assign(b=lay['style'].map(labels)); L = L[L.b >= 0]
    if mask is not None: L = L[mask(L)]
    sa = np.zeros((C, nb)); sc = np.zeros((C, nb)); n = np.zeros((C, nb))
    np.add.at(sa, (L.ci, L.b), L.abs_s); np.add.at(sc, (L.ci, L.b), L.cov_s); np.add.at(n, (L.ci, L.b), 1)
    def f(w):
        m = w @ n; 
        with np.errstate(all='ignore'): mae = (w @ sa) / m; cv = (w @ sc) / m
        return mae[-1] - mae[0], cv[-1] - cv[0], mae, cv
    return f, n
rows = []
for name, spec in [('3 groups (tertiles)', (3, None)), ('4 groups (quartiles)', (4, None)), ('5 groups (quintiles, as reported)', (5, None)), ('10 groups (deciles)', (10, None)), ('top vs bottom 20% only', (2, 0.20))]:
    labels, nb = binned(spec[0], spec[1]); f, n = contrast(labels, nb); o = f(np.ones(C)); bt = [f(w) for w in W]
    h1 = [x[0] for x in bt]; h2 = [x[1] for x in bt]
    mono_mae = float(np.all(np.diff(o[2]) >= 0)); 
    rows.append([name, nb, int(n[:, 0].sum()), int(n[:, -1].sum()), o[0], *pct(h1), pv(h1), o[1], *pct(h2), pv(h2), ' '.join(f'{x:.2f}' for x in o[2]), mono_mae])
pd.DataFrame(rows, columns=['binning', 'groups', 'lays_low_end', 'lays_high_end', 'H1_MAE_diff_pp', 'H1_ci_lo', 'H1_ci_hi', 'H1_raw_p', 'H2_cov_diff', 'H2_ci_lo', 'H2_ci_hi', 'H2_raw_p', 'MAE_by_group', 'MAE_nondecreasing']).to_csv(O / 'B1_alternative_binning.csv', index=False)
# B2 MEDIUM band
labels5, _ = binned(5); L = lay.assign(b=lay['style'].map(labels5)); rows2 = []
for band in ['LOW', 'MEDIUM', 'HIGH']:
    X = L[L.band == band]
    for b in range(5):
        Y = X[X.b == b]; rows2.append([band, b + 1, len(Y), Y['style'].nunique(), Y.component.nunique(), Y.nov_knn.min() if len(Y) else np.nan, Y.nov_knn.max() if len(Y) else np.nan, Y.abs_s.mean() if len(Y) else np.nan, Y.cov_s.mean() if len(Y) else np.nan])
pd.DataFrame(rows2, columns=['band', 'bin', 'lays', 'styles', 'components', 'nov_min', 'nov_max', 'MAE_pp', 'coverage']).to_csv(O / 'B2_cells_by_band_and_bin.csv', index=False)
rows3 = []
for band in ['LOW', 'MEDIUM', 'HIGH']:
    X = lay[lay.band == band].copy(); X['b'] = pd.qcut(X.nov_knn.rank(method='first'), 3, labels=False)         # novelty tertiles INSIDE the band (lay level)
    n = np.zeros((C, 3)); sa = np.zeros((C, 3)); sc = np.zeros((C, 3)); np.add.at(n, (X.ci, X.b), 1); np.add.at(sa, (X.ci, X.b), X.abs_s); np.add.at(sc, (X.ci, X.b), X.cov_s)
    def g(w):
        m = w @ n
        with np.errstate(all='ignore'): return ((w @ sa) / m)[2] - ((w @ sa) / m)[0], ((w @ sc) / m)[2] - ((w @ sc) / m)[0]
    o = g(np.ones(C)); bt = np.array([g(w) for w in W])
    # lay-weighted slope of |err| on novelty inside the band
    x = X.nov_knn.values; y = X.abs_s.values; c_ = X.ci.values
    s = {k: np.bincount(c_, weights=v, minlength=C) for k, v in {'n': np.ones(len(X)), 'x': x, 'y': y, 'xx': x * x, 'xy': x * y}.items()}
    def slope(w):
        n_, sx, sy, sxx, sxy = (w @ s[k] for k in ['n', 'x', 'y', 'xx', 'xy']); return (sxy - sx * sy / n_) / (sxx - sx * sx / n_)
    sl = slope(np.ones(C)); sb = [slope(w) for w in W]
    rows3.append([band, len(X), X['style'].nunique(), X.component.nunique(), o[0], *pct(bt[:, 0]), pv(bt[:, 0]), o[1], *pct(bt[:, 1]), pv(bt[:, 1]), sl, *pct(sb), pv(sb)])
pd.DataFrame(rows3, columns=['band', 'lays', 'styles', 'components', 'top_vs_bottom_tertile_MAE_pp', 'ci_lo', 'ci_hi', 'raw_p', 'top_vs_bottom_tertile_cov', 'cov_ci_lo', 'cov_ci_hi', 'cov_raw_p', 'lay_weighted_slope_MAE_per_novelty_unit', 'slope_ci_lo', 'slope_ci_hi', 'slope_raw_p']).to_csv(O / 'B2_within_band_novelty_effect.csv', index=False)
(O / 'run_note.json').write_text(json.dumps({'label': 'post-hoc, exploratory; no model fits; B=4000, seed 2026; component bootstrap', 'input_sha256': {f: hashlib.sha256((S / f).read_bytes()).hexdigest() for f in ['lay_level.csv', 'style_level.csv']}}, indent=1))
print('done')
