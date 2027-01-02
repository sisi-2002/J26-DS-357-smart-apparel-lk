"""POST-HOC / EXPLORATORY: does novelty predict error INSIDE a product-type component?  No model fits; reads stored style_level.csv only.
Writes only to artifacts/novelty2_v2_within_component/.  Locked files and run outputs are not changed."""
import sys; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, hashlib, json
from pathlib import Path
from scipy.stats import spearmanr
A = Path(__file__).resolve().parent / 'artifacts'; S = A / 'novelty2_v2'; O = A / 'novelty2_v2_within_component'; O.mkdir(exist_ok=True)
B, SEED = 4000, 2026
sty = pd.read_csv(S / 'style_level.csv'); comps = sorted(sty['component'].unique()); C = len(comps); ci = {c: i for i, c in enumerate(comps)}
sty['ci'] = sty['component'].map(ci); rng = np.random.default_rng(SEED)
W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(B)]).astype(float)
def pct(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return (np.percentile(v, 2.5), np.percentile(v, 97.5))
def pv(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return min(1, 2 * (min((v <= 0).sum(), (v >= 0).sum()) + 1) / (len(v) + 1))
out = []
# W1: component fixed-effects slope (lay-weighted).  slope = sum_c Sxy_c / sum_c Sxx_c  -> bootstrap by component weights
for y, lab in [('mae_s', 'MAE (pp per novelty unit)'), ('cov_s', 'coverage (per novelty unit)')]:
    sxx = np.zeros(C); sxy = np.zeros(C)
    for c, g in sty.groupby('ci'):
        w = g.lays.values.astype(float); x = g.nov_knn.values; v = g[y].values
        if len(g) < 2: continue
        xb = (w * x).sum() / w.sum(); vb = (w * v).sum() / w.sum(); sxx[c] = (w * (x - xb) ** 2).sum(); sxy[c] = (w * (x - xb) * (v - vb)).sum()
    est = sxy.sum() / sxx.sum(); bs = (W @ sxy) / (W @ sxx); lo, hi = pct(bs)
    out.append([f'W1 within-component slope, {lab}', est, lo, hi, pv(bs), f'{int((sxx > 0).sum())} components with >=2 styles'])
# W2: per-component Spearman (components with >=4 styles)
rows = []
for c, g in sty.groupby('ci'):
    if len(g) >= 4 and g.nov_knn.nunique() > 1 and g.mae_s.nunique() > 1: rows.append((c, spearmanr(g.nov_knn, g.mae_s)[0], len(g)))
sp = pd.DataFrame(rows, columns=['ci', 'rho', 'styles']); rho = np.zeros(C); has = np.zeros(C); rho[sp.ci] = sp.rho; has[sp.ci] = 1
est = (rho * has).sum() / has.sum(); bs = (W @ rho) / (W @ has)
out.append(['W2 mean within-component Spearman (novelty vs style MAE), components with >=4 styles', est, *pct(bs), pv(bs), f'{len(sp)} components; positive in {(sp.rho > 0).sum()}, negative in {(sp.rho < 0).sum()}'])
sp.to_csv(O / 'W2_per_component_spearman.csv', index=False)
# W3: within-component novelty tertiles (components with >=6 styles): top vs bottom tertile
rows = []
for c, g in sty.groupby('ci'):
    if len(g) < 6: continue
    t = pd.qcut(g.nov_knn.rank(method='first'), 3, labels=False)
    for k in (0, 2):
        h = g[t == k]; rows.append((c, k, (h.mae_s * h.lays).sum(), (h.cov_s * h.lays).sum(), h.lays.sum()))
d = pd.DataFrame(rows, columns=['ci', 'k', 'sa', 'sc', 'n'])
for meas, col in [('MAE (pp)', 'sa'), ('coverage', 'sc')]:
    A_ = np.zeros((C, 2)); N_ = np.zeros((C, 2))
    for r in d.itertuples(): A_[r.ci, 0 if r.k == 0 else 1] = getattr(r, col); N_[r.ci, 0 if r.k == 0 else 1] = r.n
    def f(w): a = w @ A_; n = w @ N_; return a[1] / n[1] - a[0] / n[0]
    est = f(np.ones(C)); bs = [f(w) for w in W]; out.append([f'W3 top minus bottom within-component novelty tertile, {meas}', est, *pct(bs), pv(bs), f'{d.ci.nunique()} components with >=6 styles'])
# W4: between components (component mean novelty vs component MAE)
cm = sty.groupby('ci').apply(lambda g: pd.Series({'nov': np.average(g.nov_knn, weights=g.lays), 'mae': np.average(g.mae_s, weights=g.lays), 'n': len(g)}), include_groups=False)
rb = []
for w in W[:2000]:
    idx = np.repeat(np.arange(C), w.astype(int)); rb.append(spearmanr(cm.nov.values[idx] if len(cm) == C else cm.nov.reindex(range(C)).values[idx], cm.mae.reindex(range(C)).values[idx], nan_policy='omit')[0])
out.append(['W4 between-component Spearman (component mean novelty vs component MAE)', spearmanr(cm.nov, cm.mae)[0], *pct(rb), pv(rb), f'{len(cm)} components'])
pd.DataFrame(out, columns=['analysis', 'estimate', 'ci_lo', 'ci_hi', 'raw_p', 'note']).to_csv(O / 'within_component_results.csv', index=False)
(O / 'run_note.json').write_text(json.dumps({'label': 'post-hoc, exploratory; no model fits; B=4000 (W4: 2000), seed 2026; component bootstrap', 'input_sha256': {'style_level.csv': hashlib.sha256((S / 'style_level.csv').read_bytes()).hexdigest()}}, indent=1))
print('done')
