#!/usr/bin/env python
"""Novelty 3 v4 robustness battery (data 21). Reads the locked v4 lay_level.csv only; refits nothing.
Usage: python -B novelty3_v4_robust.py          (verifies lock, runs everything, writes outputs)
       python -B novelty3_v4_robust.py --selftest  (synthetic numbers only)"""
import sys, json, hashlib, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest

RUNS = Path(__file__).resolve().parent
SRC = RUNS / 'new_data_21' / 'artifacts' / 'novelty3_v4'
OUT = RUNS / 'new_data_21' / 'artifacts' / 'novelty3_v4_robustness'
LOCK = RUNS / 'novelty3_v4_robustness_lock.json'
B, SEED = 2000, 2026
REL_FALL, COMMON_UB = 0.20, 0.25
PCTS = (85, 90, 95)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify():
    lk = json.loads(LOCK.read_text(encoding='utf-8-sig'))
    for rel, h in lk['files'].items():
        got = sha(RUNS / rel)
        if got != h:
            raise SystemExit(f'LOCK MISMATCH {rel}: {got} != {h}')
    return lk


def md(df):
    cols = list(df.columns)
    out = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(f'{v:.4g}' if isinstance(v, (float, np.floating)) else str(v) for v in r) + ' |')
    return '\n'.join(out)


def lay_mat(y, p, thr):
    e = p - y; tail = y > thr
    return np.column_stack([tail * 1.0, e * tail, ((p < y) & tail) * 1.0, (~tail) * 1.0, np.abs(e) * (~tail)])


def comp_arr(df, p, thr, comps):
    m = lay_mat(df['y'].to_numpy(float), p, thr)
    g = pd.DataFrame(m, columns=['nt', 'sst', 'nu', 'nc', 'sac']); g['c'] = df['component'].to_numpy()
    return g.groupby('c', sort=True).sum().reindex(comps).fillna(0.0).to_numpy(float)


def quant(s0, s1):
    with np.errstate(divide='ignore', invalid='ignore'):
        u0 = s0[..., 2] / s0[..., 0]; u1 = s1[..., 2] / s1[..., 0]
        rel = (u1 - u0) / u0
        com = s1[..., 4] / s1[..., 3] - s0[..., 4] / s0[..., 3]
        sgn = s1[..., 1] / s1[..., 0] - s0[..., 1] / s0[..., 0]
        dur = u1 - u0
    return {'rel': rel, 'com': com, 'sgn': sgn, 'dur': dur}


def mk(C, nb, seed):
    return np.random.default_rng(seed).multinomial(C, np.full(C, 1.0 / C), size=nb).astype(float)


def rule_eval(a0, a1, counts):
    pt = quant(a0.sum(0), a1.sum(0)); bt = quant(counts @ a0, counts @ a1)
    rlo, rhi = np.nanpercentile(bt['rel'], [2.5, 97.5]); slo, shi = np.nanpercentile(bt['sgn'], [2.5, 97.5])
    cub = np.nanpercentile(bt['com'], 95)
    r1 = bool(pt['rel'] <= -REL_FALL and rhi < 0); r2 = bool(cub <= COMMON_UB); r3 = bool(slo > 0)
    return {'rel': float(pt['rel']), 'rel_lo': float(rlo), 'rel_hi': float(rhi), 'com': float(pt['com']), 'com_ub95': float(cub),
            'sgn': float(pt['sgn']), 'sgn_lo': float(slo), 'sgn_hi': float(shi), 'r1': r1, 'r2': r2, 'r3': r3, 'MEETS': bool(r1 and r2 and r3)}, bt


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def run(lay, label):
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    comps = sorted(lay['component'].unique()); C = len(comps); y = lay['y'].to_numpy(float)
    P0 = lay['pred_M0'].to_numpy(float); PA = lay['pred_A'].to_numpy(float)
    thr = {p: lay[f'thr{p}'].to_numpy(float) for p in PCTS}
    arr0 = {p: comp_arr(lay, P0, thr[p], comps) for p in PCTS}; arr1 = {p: comp_arr(lay, PA, thr[p], comps) for p in PCTS}
    cnt = mk(C, B, SEED)
    res = {}; summary = {'label': label, 'families': C, 'lays': int(len(lay))}

    # R0 reproduction
    prim = {}; rows = []
    for p in PCTS:
        r, bt = rule_eval(arr0[p], arr1[p], cnt); prim[p] = (r, bt)
    if (SRC / 'paired_differences.csv').exists():
        pdv = pd.read_csv(SRC / 'paired_differences.csv'); mx = 0.0
        for p in PCTS:
            for k, m in (('rel', 'under_rate_rel'), ('com', 'common_mae'), ('sgn', 'tail_signed')):
                v = float(pdv[(pdv.tail_pct == p) & (pdv.metric == m)].iloc[0]['difference'])
                d = abs(v - prim[p][0][k]); mx = max(mx, d); rows.append({'tail_pct': p, 'metric': m, 'v4_value': v, 'recomputed': prim[p][0][k], 'abs_diff': d})
        pd.DataFrame(rows).to_csv(OUT / 'reproduce.csv', index=False); summary['reproduce_max_abs_diff'] = mx

    # R9 effect sizes
    es = []
    for p in PCTS:
        r, bt = prim[p]
        lo, hi = np.nanpercentile(bt['dur'] * 100, [2.5, 97.5])
        es.append({'tail_pct': p, 'under_rate_change_pp': r['rel'] and float(quant(arr0[p].sum(0), arr1[p].sum(0))['dur'] * 100), 'ci_lo': lo, 'ci_hi': hi,
                   'signed_change_pp': r['sgn'], 'signed_lo': r['sgn_lo'], 'signed_hi': r['sgn_hi'], 'common_mae_change_pp': r['com'], 'common_ub95': r['com_ub95']})
    pd.DataFrame(es).to_csv(OUT / 'effect_sizes.csv', index=False)

    # R1 influence
    p = 90; nt = arr0[p][:, 0]; order = sorted(range(C), key=lambda i: (-nt[i], comps[i])); inf = []
    base = prim[p][0]; inf.append({'dropped': 'none', 'k': 0, **{k: base[k] for k in ('rel', 'rel_lo', 'rel_hi', 'com_ub95', 'sgn', 'sgn_lo', 'sgn_hi', 'r1', 'r2', 'r3', 'MEETS')}})
    for k in (1, 3, 5):
        keep = np.array([i for i in range(C) if i not in order[:k]])
        r, _ = rule_eval(arr0[p][keep], arr1[p][keep], mk(len(keep), B, SEED))
        inf.append({'dropped': ';'.join(f'{comps[i]}({int(nt[i])})' for i in order[:k]), 'k': k, **{kk: r[kk] for kk in ('rel', 'rel_lo', 'rel_hi', 'com_ub95', 'sgn', 'sgn_lo', 'sgn_hi', 'r1', 'r2', 'r3', 'MEETS')}})
    inf = pd.DataFrame(inf); inf.to_csv(OUT / 'influence_drop_families.csv', index=False)
    summary['S1'] = bool(inf[inf.k == 1].MEETS.iloc[0]); summary['S2'] = bool(inf[inf.k == 3].MEETS.iloc[0]); summary['S3'] = bool(inf[inf.k == 5].MEETS.iloc[0])
    summary['largest_family'] = comps[order[0]]; summary['largest_family_tail_share'] = float(nt[order[0]] / nt.sum())

    # R2 jackknife
    jk = []
    for i in range(C):
        keep = [j for j in range(C) if j != i]; q = quant(arr0[p][keep].sum(0), arr1[p][keep].sum(0))
        jk.append({'dropped': comps[i], 'rel': float(q['rel']), 'com': float(q['com']), 'sgn': float(q['sgn'])})
    jk = pd.DataFrame(jk); jk.to_csv(OUT / 'jackknife.csv', index=False)
    summary['S4'] = bool(((jk.rel <= -REL_FALL) & (jk.sgn > 0) & (jk.com <= COMMON_UB)).all())
    summary['jackknife_range'] = {k: [float(jk[k].min()), float(jk[k].max())] for k in ('rel', 'com', 'sgn')}
    summary['jackknife_most_influential_rel'] = jk.loc[(jk.rel - float(quant(arr0[p].sum(0), arr1[p].sum(0))['rel'])).abs().idxmax(), 'dropped']

    # R3 consistency
    a0, a1 = arr0[p], arr1[p]; ok = a0[:, 0] >= 5
    with np.errstate(divide='ignore', invalid='ignore'):
        ur0 = a0[:, 2] / a0[:, 0]; ur1 = a1[:, 2] / a1[:, 0]; sg0 = a0[:, 1] / a0[:, 0]; sg1 = a1[:, 1] / a1[:, 0]
        cm0 = a0[:, 4] / a0[:, 3]; cm1 = a1[:, 4] / a1[:, 3]
    fc = pd.DataFrame({'component': comps, 'tail_n': a0[:, 0], 'under_rate_M0': ur0, 'under_rate_A': ur1, 'signed_M0': sg0, 'signed_A': sg1, 'common_M0': cm0, 'common_A': cm1})
    fc['eligible_ge5_tail'] = ok; fc.to_csv(OUT / 'family_consistency.csv', index=False)
    e = fc[ok]; imp_u = int((e.under_rate_A < e.under_rate_M0).sum()); wor_u = int((e.under_rate_A > e.under_rate_M0).sum())
    imp_s = int((e.signed_A > e.signed_M0).sum()); wor_s = int((e.signed_A < e.signed_M0).sum()); cm_ok = int(((e.common_A - e.common_M0) <= COMMON_UB).sum())
    pu = binomtest(imp_u, imp_u + wor_u, 0.5, alternative='greater').pvalue if imp_u + wor_u else np.nan
    ps = binomtest(imp_s, imp_s + wor_s, 0.5, alternative='greater').pvalue if imp_s + wor_s else np.nan
    macro = {'eligible_families': int(ok.sum()), 'under_rate_lower': imp_u, 'under_rate_higher': wor_u, 'under_rate_sign_p': float(pu),
             'signed_higher': imp_s, 'signed_lower': wor_s, 'signed_sign_p': float(ps), 'common_increase_le_0.25': cm_ok}
    idx = np.where(ok)[0]; mc = mk(len(idx), B, SEED); mu = (ur1[idx] - ur0[idx]); ms = (sg1[idx] - sg0[idx])
    macro['macro_under_rate_change'] = float(mu.mean()); macro['macro_under_rate_ci'] = [float(x) for x in np.percentile(mc @ mu / len(idx), [2.5, 97.5])]
    macro['macro_signed_change'] = float(ms.mean()); macro['macro_signed_ci'] = [float(x) for x in np.percentile(mc @ ms / len(idx), [2.5, 97.5])]
    summary['R3'] = macro; summary['S5'] = bool(pu < 0.05 and ps < 0.05)

    # R4 sign-flip
    rng = np.random.default_rng(SEED); nflip = 20000
    ds = (a1[:, 1] - a0[:, 1]); du = (a0[:, 2] - a1[:, 2]); T = a0[:, 0].sum()
    sg = rng.choice([-1.0, 1.0], size=(nflip, C))
    obs_s = ds.sum() / T; obs_u = du.sum() / T
    p_s = float(((sg @ ds / T) >= obs_s).mean()); p_u = float(((sg @ du / T) >= obs_u).mean())
    pd.DataFrame([{'quantity': 'tail signed-error sum change / tail lays', 'observed': obs_s, 'p_one_sided': p_s},
                  {'quantity': 'under-prediction count reduction / tail lays', 'observed': obs_u, 'p_one_sided': p_u}]).to_csv(OUT / 'signflip.csv', index=False)
    summary['signflip_p'] = {'signed': p_s, 'under': p_u}

    # R5 placebos
    comp_of = lay['component'].to_numpy(); delta = lay['delta'].to_numpy(float); shifted = (P0 >= lay['gate'].to_numpy(float))
    idxs = [np.where(comp_of == c)[0] for c in comps]; kc = [int(shifted[ix].sum()) for ix in idxs]; dc = [float(delta[ix[0]]) if len(ix) else 0.0 for ix in idxs]
    th = thr[90]; M0s = lay_mat(y, P0, th).sum(0); obsA = quant(M0s, lay_mat(y, PA, th).sum(0))
    prng = np.random.default_rng(SEED); pl = []
    for _ in range(1000):
        pr = P0.copy()
        for ix, k, d in zip(idxs, kc, dc):
            if k > 0: pr[prng.choice(ix, k, replace=False)] += d
        q = quant(M0s, lay_mat(y, np.clip(pr, 0, 100), th).sum(0)); pl.append((q['rel'], q['sgn'], q['com']))
    pl = np.array(pl)
    pu_ = np.clip(P0 + delta, 0, 100); q2 = quant(M0s, lay_mat(y, pu_, th).sum(0))
    placebo = pd.DataFrame([
        {'arm': 'A (gated, actual)', 'under_rate_rel': float(obsA['rel']), 'signed_change': float(obsA['sgn']), 'common_mae_change': float(obsA['com']), 'note': ''},
        {'arm': 'P1 random rows (mean of 1000)', 'under_rate_rel': float(pl[:, 0].mean()), 'signed_change': float(pl[:, 1].mean()), 'common_mae_change': float(pl[:, 2].mean()),
         'note': f'draws with rel <= actual: {(pl[:, 0] <= obsA["rel"]).mean():.3f}; signed >= actual: {(pl[:, 1] >= obsA["sgn"]).mean():.3f}'},
        {'arm': 'P2 ungated shift of all rows', 'under_rate_rel': float(q2['rel']), 'signed_change': float(q2['sgn']), 'common_mae_change': float(q2['com']), 'note': 'deterministic'}])
    placebo.to_csv(OUT / 'placebo.csv', index=False)
    p1 = float((pl[:, 0] <= obsA['rel']).mean()); p2 = float((pl[:, 1] >= obsA['sgn']).mean())
    summary['placebo'] = {'p_rel': p1, 'p_signed': p2, 'P1_mean_rel': float(pl[:, 0].mean()), 'P1_mean_signed': float(pl[:, 1].mean()), 'P2_common_change': float(q2['com']), 'A_common_change': float(obsA['com'])}
    summary['S6'] = bool(p1 <= 0.05 and p2 <= 0.05)

    # R6 bootstrap variants
    bv = []
    def addv(name, r): bv.append({'variant': name, **{k: r[k] for k in ('rel', 'rel_lo', 'rel_hi', 'com_ub95', 'sgn', 'sgn_lo', 'sgn_hi', 'r1', 'r2', 'r3', 'MEETS')}})
    addv('family B=2000 seed 2026 (v4 primary)', prim[90][0])
    for sd in (2027, 2028, 3000):
        addv(f'family B=5000 seed {sd}', rule_eval(arr0[90], arr1[90], mk(C, 5000, sd))[0])
    X0 = lay_mat(y, P0, th); X1 = lay_mat(y, PA, th); N = len(y); lr = np.random.default_rng(SEED); b0, b1 = [], []
    for _ in range(4):
        cn = lr.multinomial(N, np.full(N, 1.0 / N), size=500).astype(float); b0.append(cn @ X0); b1.append(cn @ X1)
    bt = quant(np.vstack(b0), np.vstack(b1)); pt = quant(X0.sum(0), X1.sum(0))
    rlo, rhi = np.nanpercentile(bt['rel'], [2.5, 97.5]); slo, shi = np.nanpercentile(bt['sgn'], [2.5, 97.5]); cub = np.nanpercentile(bt['com'], 95)
    rr = {'rel': float(pt['rel']), 'rel_lo': float(rlo), 'rel_hi': float(rhi), 'com_ub95': float(cub), 'sgn': float(pt['sgn']), 'sgn_lo': float(slo), 'sgn_hi': float(shi),
          'r1': bool(pt['rel'] <= -REL_FALL and rhi < 0), 'r2': bool(cub <= COMMON_UB), 'r3': bool(slo > 0)}; rr['MEETS'] = rr['r1'] and rr['r2'] and rr['r3']
    addv('lay-level naive B=2000 seed 2026', rr)
    bv = pd.DataFrame(bv); bv.to_csv(OUT / 'bootstrap_variants.csv', index=False); summary['S8'] = bool(bv.MEETS.all())

    # R7 absolute thresholds
    ab = []
    for T_ in (30.0, 35.0, 40.0):
        t_ = np.full(len(y), T_); r, _ = rule_eval(comp_arr(lay, P0, t_, comps), comp_arr(lay, PA, t_, comps), cnt)
        ab.append({'tail_def': f'y > {T_:g}', 'tail_lays': int((y > T_).sum()), **{k: r[k] for k in ('rel', 'rel_lo', 'rel_hi', 'com_ub95', 'sgn', 'sgn_lo', 'sgn_hi', 'r1', 'r2', 'r3', 'MEETS')}})
    pd.DataFrame(ab).to_csv(OUT / 'absolute_thresholds.csv', index=False)

    # R8 Holm
    hl = []
    for pp in PCTS:
        bt_ = prim[pp][1]
        pv = [(float((bt_['rel'] >= 0).sum()) + 1) / (B + 1), (float((bt_['com'] >= COMMON_UB).sum()) + 1) / (B + 1), (float((bt_['sgn'] <= 0).sum()) + 1) / (B + 1)]
        for n_, v in zip(('H1 rel under-rate change >= 0', 'H2 common MAE increase >= 0.25', 'H3 signed change <= 0'), pv):
            hl.append({'tail_pct': pp, 'test': n_, 'p_raw': v})
    hl = pd.DataFrame(hl); hl['p_holm_within_threshold'] = np.nan
    for pp in PCTS:
        m = hl.tail_pct == pp; hl.loc[m, 'p_holm_within_threshold'] = holm(hl.loc[m, 'p_raw'])
    hl['p_holm_all9'] = holm(hl['p_raw']); hl.to_csv(OUT / 'holm.csv', index=False)
    summary['S7'] = bool((hl[hl.tail_pct == 90].p_holm_within_threshold < 0.05).all())

    keys = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8']; summary['criteria_met'] = int(sum(summary[k] for k in keys)); summary['criteria_total'] = 8
    summary['seconds'] = round(time.time() - t0, 1); summary['primary_p90'] = prim[90][0]
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1, default=float), encoding='utf-8')

    rep = [f'# Novelty 3 v4 robustness battery ({label})', '', 'Exploratory. Data 21 = development dataset. Same predictions as the locked v4 run; nothing refitted.', '',
           f"Reproduction of v4 numbers: max abs diff {summary.get('reproduce_max_abs_diff', float('nan')):.2e}", '',
           '## Descriptive stability checklist', '', md(pd.DataFrame([{'criterion': k, 'met': summary[k]} for k in keys])), f"\nCriteria met: {summary['criteria_met']} of 8", '',
           '## R1 drop top families (p90)', md(inf), '', '## R2 jackknife range', json.dumps(summary['jackknife_range']), f"most influential: {summary['jackknife_most_influential_rel']}", '',
           '## R3 consistency across families (>=5 tail lays)', json.dumps(macro, indent=1), '', '## R4 sign-flip', md(pd.read_csv(OUT / 'signflip.csv')), '',
           '## R5 placebo', md(placebo), '', '## R6 bootstrap variants (p90)', md(bv), '', '## R7 absolute tail definitions', md(pd.read_csv(OUT / 'absolute_thresholds.csv')), '',
           '## R8 Holm', md(hl), '', '## R9 effect sizes (pp)', md(pd.read_csv(OUT / 'effect_sizes.csv')), '',
           '## Limitations', '66 families; 36% of p90 tail lays in one family; no independent data; rule chosen after seeing v2/v3 results; data source not factory-certified; the battery re-uses the same predictions so it measures stability, not new evidence. A positive shift lowers tail under-prediction by construction; rule 1 and 3 show direction, the informative parts are the common-MAE cost, the ungated comparison (P2) and the random placebo (P1).']
    (OUT / 'ROBUSTNESS_REPORT.md').write_text('\n'.join(rep), encoding='utf-8')
    return summary


def selftest():
    rng = np.random.default_rng(1); n = 600; comp = np.repeat([f'F{i}' for i in range(20)], 30)
    y = rng.uniform(1, 50, n); p0 = y * 0.7 + 5 + rng.normal(0, 2, n); d = 1.0; gate = np.full(n, 25.0)
    lay = pd.DataFrame({'component': comp, 'y': y, 'pred_M0': p0, 'gate': gate, 'delta': d, 'pred_A': np.clip(np.where(p0 >= gate, p0 + d, p0), 0, 100),
                        'thr85': 30.0, 'thr90': 35.0, 'thr95': 40.0})
    global OUT
    OUT = Path(__import__('tempfile').mkdtemp()); s = run(lay, 'selftest'); print('selftest ok', s['criteria_met'], 'of 8', OUT)


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        lk = verify()
        lay = pd.read_csv(SRC / 'lay_level.csv')
        s = run(lay, 'new_data_21'); print(json.dumps({k: s[k] for k in ('criteria_met', 'criteria_total', 'reproduce_max_abs_diff', 'seconds')}))
