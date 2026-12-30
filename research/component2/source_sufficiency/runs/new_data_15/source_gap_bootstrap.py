"""Paired style-grouped bootstrap of the GLOBAL-model MAE gap between source sets, per band (no refits)."""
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
        row = {'i': i, 'band': d['bands'][k], 'style': style[i], 'y': float(y.loc[i])}
        for key, v in d['predictions'].items():
            if key.startswith('GLOBAL/'): row[key[7:]] = v[k]
        recs.append(row)
df = pd.DataFrame(recs); rng = np.random.default_rng(1)
def gap(sub, a, b):  # mean |err| (a) - mean |err| (b) per style-bootstrap
    ea = (sub[a] - sub.y).abs().groupby(sub['style']).agg(['sum', 'count']); eb = (sub[b] - sub.y).abs().groupby(sub['style']).sum()
    s = ea.index.to_numpy(); sa, sb, c = ea['sum'].to_numpy(), eb.to_numpy(), ea['count'].to_numpy()
    out = []
    for _ in range(4000):
        j = rng.integers(0, len(s), len(s)); out.append((sa[j].sum() - sb[j].sum()) / c[j].sum())
    pt = (sa.sum() - sb.sum()) / c.sum()
    return pt, np.percentile(out, 2.5), np.percentile(out, 97.5), np.percentile(out, 95)
res = []
for model in ('ElasticNet', 'RandomForest', 'XGBoost'):
    for band in ('LOW', 'MEDIUM', 'HIGH'):
        sub = df[df.band == band]
        for a, b in (('S2', 'S6'), ('S2', 'S7'), ('S6', 'S7'), ('S4', 'S2')):
            pt, lo, hi, one = gap(sub, f'{model}/{a}', f'{model}/{b}')
            res.append(dict(model=model, band=band, comparison=f'MAE({a}) - MAE({b})', gap=round(pt, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3), upper95_onesided=round(one, 3), styles=sub['style'].nunique()))
r = pd.DataFrame(res); r.to_csv(R.parent / 'source_gap_bootstrap.csv', index=False)
print(r[r.comparison.isin(['MAE(S2) - MAE(S6)', 'MAE(S2) - MAE(S7)'])].to_string(index=False))
