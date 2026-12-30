"""How wide is the held-out source-gap confidence interval when only N styles are available? (new data 10, solidity-corrected)
Uses the EXISTING outer-fold predictions of new data 10 (solidity-corrected) (global XGBoost, no refits).  For each N the held-out styles are
randomly subsampled (50 draws), then the paired style-grouped bootstrap of  MAE(CAD only) - MAE(S7)  and
MAE(CAD only) - MAE(CAD+OPS)  is recomputed.  Only the EVALUATION sample shrinks; training data stays complete,
so this measures how much evidence N held-out styles can give, not how much a smaller training set would hurt."""
import sys, json
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
inp = ni.build_all(); y = inp['y']; rows = inp['rows']
style = {r['row_index']: r['group_id'] for r in rows}
R = HERE / 'artifacts' / 'primary_v1'
recs = []
for f in range(1, 6):
    d = json.load(open(R / f'outer_{f}.json'))
    for k, i in enumerate(d['test_indices']):
        row = {'band': d['bands'][k], 'style': style[i], 'y': float(y.loc[i])}
        for a in ('S2', 'S6', 'S7'):
            row[a] = d['predictions'][f'GLOBAL/XGBoost/{a}'][k]
        recs.append(row)
df = pd.DataFrame(recs)
all_styles = np.array(sorted(df['style'].unique()))
rng = np.random.default_rng(2026)
B, DRAWS, MARGIN = 1000, 50, 0.5

def per_style(sub, a, b):
    ea = (sub[a] - sub.y).abs().groupby(sub['style']).agg(['sum', 'count'])
    eb = (sub[b] - sub.y).abs().groupby(sub['style']).sum()
    return ea['sum'].to_numpy(), eb.to_numpy(), ea['count'].to_numpy()

def boot(sa, sb, c):
    n = len(sa); idx = rng.integers(0, n, (B, n))
    g = (sa[idx].sum(1) - sb[idx].sum(1)) / c[idx].sum(1)
    return (sa.sum() - sb.sum()) / c.sum(), np.percentile(g, 2.5), np.percentile(g, 97.5), np.percentile(g, 95)

out = []
for band in ('LOW', 'MEDIUM', 'HIGH'):
    bdf = df[df.band == band]
    for cmp_, (a, b) in {'CAD vs all(S7)': ('S2', 'S7'), 'CAD vs CAD+OPS(S6)': ('S2', 'S6')}.items():
        for n in (20, 35, 50, len(all_styles)):
            w, dec, pts = [], [], []
            for _ in range(1 if n == len(all_styles) else DRAWS):
                keep = set(rng.choice(all_styles, n, replace=False)) if n < len(all_styles) else set(all_styles)
                sub = bdf[bdf['style'].isin(keep)]
                pt, lo, hi, one = boot(*per_style(sub, a, b))
                w.append(hi - lo); dec.append(one <= MARGIN); pts.append(pt)
            out.append(dict(band=band, comparison=cmp_, styles_sampled=n, band_styles_in_sample=int(round(sub['style'].nunique())),
                            mean_gap=round(float(np.mean(pts)), 3), mean_ci_width=round(float(np.mean(w)), 3),
                            share_CAD_only_declared_sufficient=round(float(np.mean(dec)), 2)))
r = pd.DataFrame(out); r.to_csv(HERE / 'artifacts' / 'ci_width_vs_styles.csv', index=False)
print(r.to_string(index=False))
