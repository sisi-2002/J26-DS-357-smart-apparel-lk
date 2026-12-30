import sys, json
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
inp = ni.build_all(); y = inp['y']; style = {r['row_index']: r['group_id'] for r in inp['rows']}
R = HERE / 'artifacts' / 'primary_wide'; recs = []
for f in range(1, 6):
    d = json.load(open(R / f'outer_{f}.json'))
    for k, i in enumerate(d['test_indices']):
        row = {'band': d['bands'][k], 'style': style[i], 'y': float(y.loc[i])}
        for key, v in d['predictions'].items():
            if key.startswith('GLOBAL/ElasticNet/'): row[key.split('/')[-1]] = v[k]
        recs.append(row)
df = pd.DataFrame(recs); arms = [f'S{i}' for i in range(1, 8)]
rng = np.random.default_rng(7)
out = []
for b in ('LOW', 'MEDIUM', 'HIGH'):
    s = df[df.band == b]; err = {a: (s[a] - s.y).abs() for a in arms}
    mae = {a: err[a].mean() for a in arms}
    st = s['style'].unique(); idx = {t: np.where(s['style'].to_numpy() == t)[0] for t in st}
    bs = {a: [] for a in arms}
    for _ in range(2000):
        j = np.concatenate([idx[t] for t in rng.choice(st, len(st))])
        for a in arms: bs[a].append(err[a].to_numpy()[j].mean())
    best = min(mae, key=mae.get)
    for a in arms:
        gap = mae[a] - mae[best]
        d = np.array(bs[a]) - np.array(bs[best])
        out.append(dict(band=b, source=a, mae=round(mae[a], 3), gap_vs_best=round(gap, 3), ci=f'{np.percentile(d,2.5):.2f}..{np.percentile(d,97.5):.2f}', best=a == best))
r = pd.DataFrame(out); r.to_csv(R.parent / 'wide_elasticnet_global_sources.csv', index=False)
print(r.pivot(index='source', columns='band', values='mae')[['LOW', 'MEDIUM', 'HIGH']].to_string())
print(r[r.source.isin(['S2','S4','S6','S7'])].to_string(index=False))
print(r[r.best])
