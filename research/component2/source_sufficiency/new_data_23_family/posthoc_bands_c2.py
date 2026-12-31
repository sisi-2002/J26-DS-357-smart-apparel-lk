"""POST-HOC extension of the locked data 23 HIGH-band C2 run (runs/PROTOCOL_data23_high_c2.md): the same stored predictions (S2 = CAD, S6 = CAD+OPS;
checkpoint_rep0-4.npz of artifacts/high_c2_detection/) are evaluated in the MEDIUM and LOW bands too.  No model is fitted; no locked file is written.
Same bootstrap (components, B = 20000, seed 2026, MAE averaged over the 5 repeats within component).  Holm over the 3 bands.
Label: post-hoc, exploratory, new dataset variant; not comparable to the Data 21/22 tables."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()

SRC = HERE / 'artifacts' / 'high_c2_detection'
OUT = HERE / 'artifacts' / 'high_c2_detection_posthoc'; OUT.mkdir(parents=True, exist_ok=True)
inp = ni.build_all(); E = inp['eligible']; y = inp['y']; N = len(E); yv = y.to_numpy(float); assert N == 12986
st = E['ERP.style_id'].astype(str).to_numpy(); fm = E['ERP.style_family'].astype(str)
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for s_, g_ in pd.DataFrame({'s': st, 'f': fm.to_numpy()}).drop_duplicates().groupby('s'):
    fs = list(g_.f)
    for q in fs[1:]: par[find(q)] = find(fs[0])
comp = fm.map(find).astype(str).to_numpy(); comps = np.sort(np.unique(comp)); F = len(comps); cidx = pd.Series(comp).map({c: j for j, c in enumerate(comps)}).to_numpy()
reps = []
for r in range(5):
    z = np.load(SRC / f'checkpoint_rep{r}.npz', allow_pickle=True); reps.append(dict(S2=z['S2'], S6=z['S6'], band=z['band'], base=z['base']))
B = 20000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
rows, met = [], []
for sc in ('HIGH', 'MEDIUM', 'LOW'):
    pts, boots, nn = [], [], []
    for R in reps:
        m = R['band'] == sc; n = np.zeros(F); s_ = np.zeros(F); np.add.at(n, cidx[m], 1)
        e = np.abs(R['S2'] - yv) - np.abs(R['S6'] - yv); np.add.at(s_, cidx[m], e[m]); pts.append(s_.sum() / n.sum())
        nb = n[draws].sum(1); boots.append(s_[draws].sum(1) / np.where(nb > 0, nb, 1)); nn.append(int(m.sum()))
    pt = float(np.mean(pts)); bt = np.mean(boots, axis=0); lo, up = np.percentile(bt, [2.5, 97.5])
    p = float(min(1.0, 2 * min((np.sum(bt <= 0) + 1) / (B + 1), (np.sum(bt >= 0) + 1) / (B + 1))))
    rows.append(dict(band=sc, gain_pp=pt, ci_lo_pp=lo, ci_hi_pp=up, p_raw=p, lays_mean=float(np.mean(nn))))
    for a in ('S2', 'S6'):
        mae, r2 = [], []
        for R in reps:
            m = R['band'] == sc; e = R[a][m] - yv[m]; mae.append(np.abs(e).mean()); r2.append(1 - (e ** 2).sum() / ((yv[m] - yv[m].mean()) ** 2).sum())
        met.append(dict(band=sc, arm=a, MAE=np.mean(mae), R2=np.mean(r2)))
    met.append(dict(band=sc, arm='median baseline', MAE=np.mean([np.abs(R['base'][R['band'] == sc] - yv[R['band'] == sc]).mean() for R in reps]), R2=np.nan))
res = pd.DataFrame(rows); order = np.argsort(res.p_raw.to_numpy()); adj = np.empty(3); run_max = 0.0
for rank, k in enumerate(order): run_max = max(run_max, (3 - rank) * res.p_raw.iloc[k]); adj[k] = min(1.0, run_max)
res['p_holm_3bands'] = adj; res['CI_excludes_0_and_holm_lt_0.05'] = (res.p_holm_3bands < 0.05) & (res.ci_lo_pp > 0)
met = pd.DataFrame(met); res.to_csv(OUT / 'posthoc_bands_result.csv', index=False); met.to_csv(OUT / 'posthoc_bands_metrics.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r_ in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v) for v in r_) + ' |')
    return '\n'.join(L)
txt = ['# Data 23: C2 gain (S2 CAD - S6 CAD+OPS) in all three bands -- POST-HOC, exploratory, new dataset variant', '',
       'Same stored predictions as the locked HIGH-band run; no model fitted. Not comparable to the Data 21/22 tables. Holm over the 3 bands.', '',
       md(res), '', '## Metrics (mean over repeats)', '', md(met)]
(OUT / 'posthoc_bands_report.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt))
