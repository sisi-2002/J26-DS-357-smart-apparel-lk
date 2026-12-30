"""Post-hoc HIGH-band tail-bias correction (read-only).  See runs/PROTOCOL_data21_family_tailbias.md"""
import json, sys, gc, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
import newdata_inputs as ni
ni.setup_paths(); inp = ni.build_all(); y = inp['y']; rows = inp['rows']; yv = y.to_numpy(float)
fam = pd.Series({r['row_index']: r['group_id'] for r in rows}); N = len(rows)
fams = np.sort(fam.unique()); fi = {f: j for j, f in enumerate(fams)}; F = len(fams); fidx = fam.map(fi).to_numpy()
GRID = np.arange(0, 4.0001, 0.25); t0 = time.time(); METHODS = ('B0', 'B1', 'B2', 'B3'); Q = (90, 75)
reps = []; info = []
for r in range(5):
    P = {m: np.full(N, np.nan) for m in METHODS}; inh = np.zeros(N, bool); thr = {q: np.full(N, np.nan) for q in Q}
    for f in range(1, 6):
        d = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'outer_{f}.json')); test = np.array(d['test_indices'], int); band = np.array(d['bands'])
        doc = json.load(open(HERE / 'artifacts' / f'rep{r}' / f'inner_oof_outer_{f}.json'))
        cal = [(x['row_index'], x['prediction']) for x in doc['records'] if x['approach'] == 'GLOBAL' and x['model'] == 'XGBoost' and x['source_set'] == 'S7'
               and x['setting'] == 1 and x['band'] == 'HIGH' and x['scope_supported']]
        del doc; gc.collect()
        ci = np.array([c[0] for c in cal]); cp = np.array([c[1] for c in cal], float); assert len(set(ci)) == len(ci), 'duplicate calibration rows'
        cy = yv[ci]; hi = test[band == 'HIGH']; ph = np.array(d['predictions']['GLOBAL/XGBoost/S7'], float)[band == 'HIGH']
        b, a = np.polyfit(cp, cy, 1)
        iso = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(cp, cy)
        g = np.percentile(cp, 75); t90 = np.percentile(cy, 90); tailc = cy > t90
        def calib_stats(delta):
            q = np.where(cp >= g, cp + delta, cp); q = np.clip(q, 0, 100); e = np.abs(q - cy)
            return e[tailc].mean(), e[~tailc].mean()
        base_tail, base_non = calib_stats(0.0); best = (base_tail, 0.0)
        for dl in GRID:
            tm, nm = calib_stats(dl)
            if nm - base_non <= 0.20 and tm < best[0] - 1e-12: best = (tm, float(dl))
        delta = best[1]; info.append(dict(repeat=r, fold=f, cal_lays=len(ci), a=a, b=b, delta=delta, gate=g, tail_threshold_p90=t90))
        P['B0'][hi] = ph; P['B1'][hi] = np.clip(a + b * ph, 0, 100); P['B2'][hi] = np.clip(iso.predict(ph), 0, 100); P['B3'][hi] = np.clip(np.where(ph >= g, ph + delta, ph), 0, 100)
        inh[hi] = True
        for q in Q: thr[q][hi] = np.percentile(cy, q)
        print(f'[{time.time()-t0:5.0f}s] rep {r} fold {f}: cal lays {len(ci)}, HIGH test lays {len(hi)}, a={a:.2f} b={b:.3f} delta={delta}', flush=True)
    reps.append(dict(P=P, inh=inh, thr=thr))
B = 4000; rng = np.random.default_rng(2026); draws = rng.integers(0, F, size=(B, F))
def accum(mask, vals):
    n = np.zeros(F); s = np.zeros(F); np.add.at(n, fidx[mask], 1); np.add.at(s, fidx[mask], vals[mask]); return n, s
def metric_boot(q, method, which):
    pts, boots = [], []
    for R in reps:
        p = R['P'][method]; h = R['inh']; tail = h & (yv > R['thr'][q]); non = h & ~tail
        if which == 'tail_mae': n, s = accum(tail, np.abs(p - yv)); 
        elif which == 'tail_bias': n, s = accum(tail, p - yv)
        elif which == 'tail_under': n, s = accum(tail, (p < yv).astype(float))
        elif which == 'non_mae': n, s = accum(non, np.abs(p - yv))
        elif which == 'high_mae': n, s = accum(h, np.abs(p - yv))
        elif which == 'high_bias': n, s = accum(h, p - yv)
        elif which == 'tail_n': n, s = accum(tail, np.ones(N)); s = n
        pts.append(s.sum() / n.sum() if which != 'tail_n' else n.sum())
        nb = n[draws].sum(1); boots.append(s[draws].sum(1) / np.where(nb > 0, nb, 1) if which != 'tail_n' else nb)
    return float(np.mean(pts)), np.mean(boots, axis=0)
out = []; summ = []
for q in Q:
    cache = {(m, w): metric_boot(q, m, w) for m in METHODS for w in ('tail_mae', 'tail_bias', 'tail_under', 'non_mae', 'high_mae', 'high_bias', 'tail_n')}
    for m in METHODS:
        summ.append(dict(tail_pct=q, method=m, tail_lays_per_repeat=cache[(m, 'tail_n')][0], tail_MAE=cache[(m, 'tail_mae')][0], tail_signed_error=cache[(m, 'tail_bias')][0], tail_under_rate=cache[(m, 'tail_under')][0],
                         nontail_MAE=cache[(m, 'non_mae')][0], HIGH_MAE=cache[(m, 'high_mae')][0], HIGH_signed_error=cache[(m, 'high_bias')][0]))
    for m in ('B1', 'B2', 'B3'):
        ci_ = lambda v: np.percentile(v, [2.5, 97.5])
        tm = cache[('B0', 'tail_mae')][1] - cache[(m, 'tail_mae')][1]; pt_tm = cache[('B0', 'tail_mae')][0] - cache[(m, 'tail_mae')][0]
        ab0, abk = np.abs(cache[('B0', 'tail_bias')][1]), np.abs(cache[(m, 'tail_bias')][1]); tb = ab0 - abk; pt_tb = abs(cache[('B0', 'tail_bias')][0]) - abs(cache[(m, 'tail_bias')][0])
        ur0, urk = cache[('B0', 'tail_under')][1], cache[(m, 'tail_under')][1]; ur_rel = (urk - ur0) / np.where(ur0 > 0, ur0, np.nan); pt_ur = (cache[(m, 'tail_under')][0] - cache[('B0', 'tail_under')][0]) / cache[('B0', 'tail_under')][0]
        nt = cache[(m, 'non_mae')][1] - cache[('B0', 'non_mae')][1]; pt_nt = cache[(m, 'non_mae')][0] - cache[('B0', 'non_mae')][0]
        hm = cache[('B0', 'high_mae')][1] - cache[(m, 'high_mae')][1]; pt_hm = cache[('B0', 'high_mae')][0] - cache[(m, 'high_mae')][0]
        rec = dict(tail_pct=q, method=m,
                   tail_MAE_gain=pt_tm, tail_MAE_gain_lo=ci_(tm)[0], tail_MAE_gain_hi=ci_(tm)[1],
                   abs_tail_bias_reduction=pt_tb, abs_tail_bias_reduction_lo=ci_(tb)[0], abs_tail_bias_reduction_hi=ci_(tb)[1],
                   tail_under_rate_rel_change=pt_ur, tail_under_rate_rel_change_lo=np.nanpercentile(ur_rel, 2.5), tail_under_rate_rel_change_hi=np.nanpercentile(ur_rel, 97.5),
                   nontail_MAE_increase=pt_nt, nontail_MAE_increase_upper95_onesided=np.percentile(nt, 95),
                   HIGH_MAE_gain=pt_hm, HIGH_MAE_gain_lo=ci_(hm)[0], HIGH_MAE_gain_hi=ci_(hm)[1])
        rec['rule_a'] = bool(rec['abs_tail_bias_reduction'] > 0 and rec['abs_tail_bias_reduction_lo'] > 0); rec['rule_b'] = bool(rec['tail_MAE_gain'] > 0 and rec['tail_MAE_gain_lo'] > 0)
        rec['rule_c'] = bool(rec['nontail_MAE_increase_upper95_onesided'] <= 0.25); rec['rule_met'] = rec['rule_a'] and rec['rule_b'] and rec['rule_c'] if q == 90 else None
        out.append(rec)
summ = pd.DataFrame(summ); out = pd.DataFrame(out); info = pd.DataFrame(info); adir = HERE / 'artifacts' / 'analysis'
summ.to_csv(adir / 'tailbias_metrics.csv', index=False); out.to_csv(adir / 'tailbias_comparisons.csv', index=False); info.to_csv(adir / 'tailbias_fold_calibration.csv', index=False)
def md(df):
    L = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    for _, r in df.iterrows(): L.append('| ' + ' | '.join(f'{v:.3f}' if isinstance(v, (float, np.floating)) else str(v) for v in r) + ' |')
    return '\n'.join(L)
txt = ['# POST-HOC HIGH-band tail-bias correction (data 21, family-grouped folds; read-only)', '', 'Tail = held-out HIGH lays above the p-th percentile of the fold calibration waste. Gains: positive = correction better than B0 (no correction). 95% CI = family bootstrap (4000, seed 2026). Rule (p90 only): (a) |tail bias| falls with CI excluding 0, (b) tail MAE improves with CI excluding 0, (c) one-sided 95% upper bound of non-tail MAE increase <= 0.25 pp. Post-hoc, optimistic.', '',
       '## Metrics', '', md(summ), '', '## Comparisons vs B0', '', md(out), '', '## Per-fold calibration (a, b, delta)', '', md(info)]
(adir / 'tailbias.md').write_text('\n'.join(txt), encoding='utf-8'); print('\n'.join(txt[:9])); print(md(summ)); print(md(out)); print('seconds', round(time.time() - t0))
