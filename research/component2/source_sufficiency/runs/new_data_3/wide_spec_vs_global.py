import sys, json
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
inp = ni.build_all(); y = inp['y']; style = {r['row_index']: r['group_id'] for r in inp['rows']}
R = HERE / 'artifacts' / 'primary_wide'; rec = []
for f in range(1, 6):
    d = json.load(open(R / f'outer_{f}.json'))
    for k, i in enumerate(d['test_indices']):
        rec.append(dict(band=d['bands'][k], style=style[i], y=float(y.loc[i]), G=d['predictions']['GlobalFixed'][k],
                        S=d['predictions']['JointSpecialist'][k], B=d['predictions']['BestS7'][k]))
df = pd.DataFrame(rec); df = df[df.band != 'UNKNOWN']; rng = np.random.default_rng(3)
def cmp(s, a, b):
    ea = (s[a] - s.y).abs().groupby(s['style']).sum(); eb = (s[b] - s.y).abs().groupby(s['style']).sum(); c = s.groupby('style').size().reindex(ea.index)
    A, B, C = ea.to_numpy(), eb.to_numpy(), c.to_numpy(); bs = []
    for _ in range(4000):
        j = rng.integers(0, len(A), len(A)); bs.append((A[j].sum() - B[j].sum()) / C[j].sum())
    return round(float((A.sum() - B.sum()) / C.sum()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)
for name, a in (('JointSpecialist - GlobalFixed', 'S'), ('BestS7 - GlobalFixed', 'B')):
    print(name, '(positive = Global better)')
    for band in ('LOW', 'MEDIUM', 'HIGH'): print(' ', band, cmp(df[df.band == band], a, 'G'))
