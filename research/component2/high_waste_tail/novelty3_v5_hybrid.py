#!/usr/bin/env python
"""Novelty 3 v5: gated hybrid on data 21. Reads locked v1 and v4 predictions only; refits nothing.
Usage: python -B novelty3_v5_hybrid.py [--selftest]"""
import sys, json, hashlib, time, glob
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd

RUNS = Path(__file__).resolve().parent
A21 = RUNS / 'new_data_21' / 'artifacts'
V4 = A21 / 'novelty3_v4'
V1 = A21 / 'novelty3_newgrid'
OUT = A21 / 'novelty3_v5'
LOCK = RUNS / 'novelty3_v5_lock.json'
B, SEED = 2000, 2026
PCTS = (85, 90, 95)
SEVERE_PP = 5.0
REL_FALL, COMMON_UB = 0.20, 0.25
ARMS = ['M0', 'A', 'M1', 'M2', 'H1', 'H2', 'H3', 'H4']
COLS = ['nt', 'sat', 'sst', 'nu', 'nsv', 'sera', 'nc', 'sac', 'naa', 'saa']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify():
    lk = json.loads(LOCK.read_text(encoding='utf-8-sig'))
    for rel, h in lk['files'].items():
        if sha(RUNS / rel) != h:
            raise SystemExit(f'LOCK MISMATCH {rel}')
    return lk


def md(df):
    cols = list(df.columns)
    out = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(f'{v:.4g}' if isinstance(v, (float, np.floating)) else str(v) for v in r) + ' |')
    return '\n'.join(out)


def relevance_vec(y, q50, qa):
    return np.clip((y - q50) / np.maximum(qa - q50, 1e-9), 0.0, 1.0)


def mat(y, p, thr, q50):
    e = p - y; tail = y > thr; phi = relevance_vec(y, q50, thr)
    return np.column_stack([tail * 1.0, np.abs(e) * tail, e * tail, ((p < y) & tail) * 1.0, (((y - p) > SEVERE_PP) & tail) * 1.0, phi * e * e,
                            (~tail) * 1.0, np.abs(e) * (~tail), np.ones(len(y)), np.abs(e)])


def comp_sums(lay, pcol, p, comps):
    m = mat(lay['y'].to_numpy(float), lay[pcol].to_numpy(float), lay[f'thr{p}'].to_numpy(float), lay['q50'].to_numpy(float))
    g = pd.DataFrame(m, columns=COLS); g['c'] = lay['component'].to_numpy()
    return g.groupby('c', sort=True).sum().reindex(comps).fillna(0.0).to_numpy(float)


def metr(s):
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'tail_mae': s[..., 1] / s[..., 0], 'tail_signed': s[..., 2] / s[..., 0], 'under_rate': s[..., 3] / s[..., 0], 'severe_under': s[..., 4] / s[..., 0],
                'sera': s[..., 5], 'common_mae': s[..., 7] / s[..., 6], 'overall_mae': s[..., 9] / s[..., 8], 'tail_n': s[..., 0]}


def load(selftest=None):
    if selftest is not None:
        return selftest
    lay = pd.read_csv(V4 / 'lay_level.csv')
    recs = []
    for fp in sorted(glob.glob(str(V1 / 'folds' / 'fold_*.json'))):
        d = json.loads(Path(fp).read_text())
        for k, i in enumerate(d['test_idx']):
            recs.append({'idx': i, 'pred_M0_v1': d['pred']['M0'][k], 'pred_M1': d['pred']['M1'][k], 'pred_M2': d['pred']['M2'][k]})
    v1 = pd.DataFrame(recs); lay = lay.merge(v1, on='idx', how='inner'); assert len(lay) == len(v1) == 7568
    return lay


def build(lay):
    g = lay['pred_M0'].to_numpy() >= lay['gate'].to_numpy(); d = lay['delta'].to_numpy(float)
    lay['pred_H1'] = np.where(g, lay['pred_M1'], lay['pred_M0']); lay['pred_H2'] = np.where(g, lay['pred_M2'], lay['pred_M0'])
    lay['pred_H3'] = np.clip(np.where(g, lay['pred_M1'] + d, lay['pred_M0']), 0.0, 100.0)
    lay['pred_H4'] = np.clip(np.where(g, lay['pred_M2'] + d, lay['pred_M0']), 0.0, 100.0)
    lay['gated'] = g
    for c in ('pred_H1', 'pred_H2'):
        lay[c] = np.clip(lay[c], 0.0, 100.0)
    return lay


def run(lay, label):
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); lay = build(lay)
    comps = sorted(lay['component'].unique()); C = len(comps)
    counts = np.random.default_rng(SEED).multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)
    cols = {'M0': 'pred_M0', 'A': 'pred_A', 'M1': 'pred_M1', 'M2': 'pred_M2', 'H1': 'pred_H1', 'H2': 'pred_H2', 'H3': 'pred_H3', 'H4': 'pred_H4'}
    pooled, boots, pr = {}, {}, []
    for p in PCTS:
        for a, c in cols.items():
            arr = comp_sums(lay, c, p, comps); pooled[(a, p)] = metr(arr.sum(0)); boots[(a, p)] = metr(counts @ arr)
            pr.append({'tail_pct': p, 'method': a, **{k: float(v) for k, v in pooled[(a, p)].items()}})
    pd.DataFrame(pr).to_csv(OUT / 'pooled_metrics.csv', index=False)
    dr = []
    for p in PCTS:
        for a in ARMS[1:]:
            for k in ('tail_mae', 'tail_signed', 'under_rate', 'severe_under', 'sera', 'common_mae', 'overall_mae', 'under_rate_rel'):
                if k == 'under_rate_rel':
                    pt = (pooled[(a, p)]['under_rate'] - pooled[('M0', p)]['under_rate']) / pooled[('M0', p)]['under_rate']
                    bd = (boots[(a, p)]['under_rate'] - boots[('M0', p)]['under_rate']) / boots[('M0', p)]['under_rate']
                else:
                    pt = pooled[(a, p)][k] - pooled[('M0', p)][k]; bd = boots[(a, p)][k] - boots[('M0', p)][k]
                lo, hi, ub = np.nanpercentile(bd, [2.5, 97.5, 95])
                dr.append({'tail_pct': p, 'arm': a, 'metric': k, 'difference_vs_M0': float(pt), 'ci95_lo': float(lo), 'ci95_hi': float(hi), 'one_sided_95_upper': float(ub)})
    dd = pd.DataFrame(dr); dd.to_csv(OUT / 'paired_differences.csv', index=False)

    def rule(a, p):
        g = lambda k: dd[(dd.tail_pct == p) & (dd.arm == a) & (dd.metric == k)].iloc[0]
        rel, sera, com, sgn, tmae = g('under_rate_rel'), g('sera'), g('common_mae'), g('tail_signed'), g('tail_mae')
        r1 = bool(rel.difference_vs_M0 <= -REL_FALL and rel.ci95_hi < 0); r2 = bool(sera.ci95_hi < 0); r3 = bool(com.one_sided_95_upper <= COMMON_UB)
        return {'1_under_rate_rel_change': float(rel.difference_vs_M0), '1_ci95': [float(rel.ci95_lo), float(rel.ci95_hi)], '1_pass': r1,
                '2_sera_change': float(sera.difference_vs_M0), '2_ci95': [float(sera.ci95_lo), float(sera.ci95_hi)], '2_pass': r2,
                '3_common_mae_increase_ub95': float(com.one_sided_95_upper), '3_pass': r3,
                'info_tail_signed_change': float(sgn.difference_vs_M0), 'info_tail_signed_ci95': [float(sgn.ci95_lo), float(sgn.ci95_hi)],
                'info_tail_mae_change': float(tmae.difference_vs_M0), 'info_tail_mae_ci95': [float(tmae.ci95_lo), float(tmae.ci95_hi)], 'MEETS_RULE': bool(r1 and r2 and r3)}

    verdict = {'label': label, 'primary_arm': 'H3', 'primary': {str(p): rule('H3', p) for p in PCTS}, 'exploratory': {a: {str(p): rule(a, p) for p in PCTS} for a in ('H1', 'H2', 'H4', 'A', 'M1', 'M2')}}
    t90 = lay['y'].to_numpy() > lay['thr90'].to_numpy(); g = lay['gated'].to_numpy()
    verdict['gated_share'] = {'all': float(g.mean()), 'tail_p90': float(g[t90].mean()), 'non_tail_p90': float(g[~t90].mean())}
    verdict['v1_vs_v4_M0_max_abs_diff'] = float(np.abs(lay['pred_M0'] - lay['pred_M0_v1']).max()) if 'pred_M0_v1' in lay else None
    verdict['seconds'] = round(time.time() - t0, 1)
    (OUT / 'verdict_v5.json').write_text(json.dumps(verdict, indent=1, default=float), encoding='utf-8')

    fam = []; top = lay[t90].groupby('component').size().sort_values(ascending=False).index[0]
    for grp, m in (('largest tail family: ' + str(top), lay['component'] == top), ('all other families', lay['component'] != top)):
        sub = lay[m]
        for a, c in cols.items():
            s = mat(sub['y'].to_numpy(float), sub[c].to_numpy(float), sub['thr90'].to_numpy(float), sub['q50'].to_numpy(float)).sum(0); mm = metr(s)
            fam.append({'group': grp, 'method': a, 'lays': len(sub), **{k: float(mm[k]) for k in ('tail_n', 'tail_mae', 'tail_signed', 'under_rate', 'sera', 'common_mae', 'overall_mae')}})
    pd.DataFrame(fam).to_csv(OUT / 'family_breakdown.csv', index=False)
    p90 = pd.DataFrame([r for r in pr if r['tail_pct'] == 90]); p90.to_csv(OUT / 'side_by_side_p90.csv', index=False)

    vt = verdict['primary']['90']
    rep = [f'# Novelty 3 v5 gated hybrid ({label})', '', 'Exploratory. Data 21 = development dataset; the method was designed after seeing v1, v2 and v4 results on this data. Nothing refitted.', '',
           f"Primary arm H3 (gated rows use M1 + delta, others M0). Verdict at p90: **MEETS_RULE = {vt['MEETS_RULE']}**", '', '## Primary rule (H3 vs M0, p90)', '',
           f"1. Under-rate relative change {vt['1_under_rate_rel_change']:.4f}, CI {vt['1_ci95']} -> pass: {vt['1_pass']}", f"2. SERA change {vt['2_sera_change']:.1f}, CI {vt['2_ci95']} -> pass: {vt['2_pass']}",
           f"3. Common-MAE increase one-sided 95% upper bound {vt['3_common_mae_increase_ub95']:.4f} (<= 0.25) -> pass: {vt['3_pass']}", '',
           f"Info (not in rule): tail signed-error change {vt['info_tail_signed_change']:.4f} CI {vt['info_tail_signed_ci95']}; tail MAE change {vt['info_tail_mae_change']:.4f} CI {vt['info_tail_mae_ci95']}", '',
           f"Rows gated: {verdict['gated_share']}", f"v1 M0 vs v4 M0 max abs diff: {verdict['v1_vs_v4_M0_max_abs_diff']}", '', '## Pooled metrics p90', md(p90), '', '## Paired differences vs M0 (p90)', md(dd[dd.tail_pct == 90]), '',
           '## All arms: rule outcome (p90)', md(pd.DataFrame([{'arm': a, 'rule1': verdict['exploratory'][a]['90']['1_pass'], 'rule2_SERA': verdict['exploratory'][a]['90']['2_pass'], 'rule3': verdict['exploratory'][a]['90']['3_pass'],
                                                               'MEETS': verdict['exploratory'][a]['90']['MEETS_RULE']} for a in ('A', 'M1', 'M2', 'H1', 'H2', 'H4')] + [{'arm': 'H3 (primary)', 'rule1': vt['1_pass'], 'rule2_SERA': vt['2_pass'], 'rule3': vt['3_pass'], 'MEETS': vt['MEETS_RULE']}])), '',
           '## Family breakdown (p90)', md(pd.read_csv(OUT / 'family_breakdown.csv')), '',
           '## Limitations', '66 families; 36% of p90 tail lays in one family; no independent data; designed after seeing results on this data; delta chosen for M0 and applied to M1; M2 c=4 at the grid edge in every v1 fold; data source not factory-certified. A pass here is not confirmatory.']
    (OUT / 'NOVELTY3_V5_REPORT.md').write_text('\n'.join(rep), encoding='utf-8')
    return verdict


def selftest():
    global OUT
    rng = np.random.default_rng(1); n = 600; comp = np.repeat([f'F{i}' for i in range(20)], 30)
    y = rng.uniform(1, 50, n); p0 = y * 0.7 + 5 + rng.normal(0, 2, n)
    lay = pd.DataFrame({'idx': np.arange(n), 'component': comp, 'y': y, 'q50': 20.0, 'gate': 25.0, 'delta': 0.75, 'pred_M0': p0, 'pred_A': np.clip(np.where(p0 >= 25, p0 + 0.75, p0), 0, 100),
                        'pred_M1': y * 0.8 + 4 + rng.normal(0, 2.5, n), 'pred_M2': y * 0.85 + 3 + rng.normal(0, 3, n), 'pred_M0_v1': p0, 'thr85': 30.0, 'thr90': 35.0, 'thr95': 40.0})
    OUT = Path(__import__('tempfile').mkdtemp()); v = run(lay, 'selftest'); print('selftest ok', v['primary']['90']['MEETS_RULE'], OUT)


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        verify(); v = run(load(), 'new_data_21')
        print(json.dumps({'H3_p90': v['primary']['90'], 'gated': v['gated_share'], 'v1v4_M0_diff': v['v1_vs_v4_M0_max_abs_diff'], 'seconds': v['seconds']}, default=float)[:1500])
