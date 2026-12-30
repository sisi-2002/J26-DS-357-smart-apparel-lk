"""Novelty 2 EXTRA analyses (post-hoc / sensitivity).  Protocol: runs/PROTOCOL_novelty2_extra.md.  Writes ONLY to runs/new_data_19/artifacts/novelty2_extra/.

usage: python -B runs\\novelty2_extra_analyses.py              (the one real run)
       python -B runs\\novelty2_extra_analyses.py --selftest   (synthetic data, tiny, no real results printed)
Locked Novelty-2 files are only read (their hashes are checked before and after).
"""
import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
RUNS = Path(__file__).resolve().parent
HERE = RUNS / 'new_data_19'
sys.path.insert(0, str(RUNS)); sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--skip-loso', action='store_true'); ap.add_argument('--loso-smoke', action='store_true')
ARGS = ap.parse_args(); SELFTEST = ARGS.selftest
LOCKED = HERE / 'artifacts' / 'novelty2'
OUT = HERE / 'artifacts' / ('novelty2_extra_selftest' if (SELFTEST or ARGS.loso_smoke) else 'novelty2_extra')
OUT.mkdir(parents=True, exist_ok=True); (OUT / 'loso_folds').mkdir(exist_ok=True)
B = 200 if SELFTEST else 4000
SEED = 2026
MODEL, ARM, SETTING, XGB_SEED = 'XGBoost', 'S6', 1, 20262019
ALPHA_PI, INNER_K, K_NN, PCA_VAR = 0.10, 5, 5, 0.90
DESCRIPTORS = ['pattern_piece_count', 'total_piece_area_cm2', 'total_piece_perimeter_cm', 'largest_piece_area_cm2', 'smallest_piece_area_cm2',
               'mean_piece_compactness', 'mean_piece_concavity', 'perimeter_to_area_ratio', 'fabric_width_cm']
LOCK_FILES = ['PROTOCOL_novelty2.md', 'novelty2_style_novelty.py', 'family_groups.py']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def locked_state():
    st = {f: sha(RUNS / f) for f in LOCK_FILES}
    st.update({'novelty2_lock.json': sha(RUNS / 'novelty2_lock.json')})
    if not SELFTEST:
        for f in ('lay_level.csv', 'style_level.csv', 'confirmatory_H1_H2.csv', 'bins_knn.csv', 'NOVELTY2_REPORT.md', 'warning_boundary.json'):
            st['novelty2/' + f] = sha(LOCKED / f)
    return st


STATE0 = locked_state()
if not (SELFTEST or ARGS.loso_smoke):
    lock = json.loads((RUNS / 'novelty2_extra_lock.json').read_text())
    for rel, h in lock['sha256'].items():
        if sha(RUNS / rel) != h:
            raise SystemExit(f'LOCK VIOLATION: {rel}')
    assert all(STATE0[k] == v for k, v in json.loads((RUNS / 'novelty2_lock.json').read_text())['sha256'].items() if k in STATE0), 'locked Novelty-2 file changed'
    if (OUT / 'COMPLETE').exists():
        raise SystemExit('already ran once')


# ------------------------------------------------------------------ statistics helpers
def p_two_sided(b):
    b = b[np.isfinite(b)]
    return min(1.0, 2 * (min(int((b <= 0).sum()), int((b >= 0).sum())) + 1) / (len(b) + 1))


def ci(b):
    b = b[np.isfinite(b)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def wols(x, y, w):
    """weighted OLS slope; w shape (...,S) broadcast"""
    sw = w.sum(-1); xm = (w * x).sum(-1) / sw; ym = (w * y).sum(-1) / sw
    dx = x - xm[..., None]; dy = y - ym[..., None]
    return (w * dx * dy).sum(-1) / (w * dx * dx).sum(-1)


def wcorr(x, y, w):
    sw = w.sum(-1); xm = (w * x).sum(-1) / sw; ym = (w * y).sum(-1) / sw
    dx = x - xm[..., None]; dy = y - ym[..., None]
    return (w * dx * dy).sum(-1) / np.sqrt((w * dx * dx).sum(-1) * (w * dy * dy).sum(-1))


def logit_slope(z, p, w, iters=40):
    """fractional logit (IRLS) of proportions p on standardised z with weights w; w (...,S) -> slope per z unit (...,)"""
    lead = w.shape[:-1]
    b0 = np.zeros(lead); b1 = np.zeros(lead)
    for _ in range(iters):
        eta = np.clip(b0[..., None] + b1[..., None] * z, -30, 30); mu = 1 / (1 + np.exp(-eta))
        g0 = (w * (p - mu)).sum(-1); g1 = (w * (p - mu) * z).sum(-1)
        v = w * mu * (1 - mu)
        h00 = v.sum(-1) + 1e-9; h01 = (v * z).sum(-1); h11 = (v * z * z).sum(-1) + 1e-9
        det = h00 * h11 - h01 ** 2
        d0 = (h11 * g0 - h01 * g1) / det; d1 = (-h01 * g0 + h00 * g1) / det
        b0 = b0 + d0; b1 = b1 + d1
        if np.max(np.abs(d0)) < 1e-9 and np.max(np.abs(d1)) < 1e-9:
            break
    return b1


def style_table(lay):
    g = lay.groupby('style')
    S = pd.DataFrame({'component': g['component'].first(), 'n': g.size().astype(float), 'nov': g['nov_knn'].first(),
                      'mae': g['abs_err'].mean(), 'cov': g['covered'].mean(), 'signed': g['signed_err'].mean(), 'width': g['width'].mean()})
    return S


def draws(unit_of_style, n_units, rng):
    """multiplicity matrix (B, S): resample UNITS (components or styles) with replacement"""
    d = rng.integers(0, n_units, size=(B, n_units))
    W = np.zeros((B, n_units)); np.add.at(W, (np.arange(B)[:, None], d), 1)
    return W[:, unit_of_style]


# ------------------------------------------------------------------ item 1: continuous
def continuous(S, label, rows):
    comps = sorted(S['component'].unique()); ci_ = {c: j for j, c in enumerate(comps)}
    unit_fam = np.array([ci_[c] for c in S['component']]); unit_sty = np.arange(len(S))
    x = S['nov'].to_numpy(float); mae = S['mae'].to_numpy(float); cov = S['cov'].to_numpy(float)
    rx, rm, rc = rankdata(x), rankdata(mae), rankdata(cov)
    sd = x.std(); z = (x - x.mean()) / sd
    for mode, w0 in (('style_level_unweighted', np.ones(len(S))), ('lay_level_weighted', S['n'].to_numpy(float))):
        pts = {'linear_mae_slope_per_unit': wols(x, mae, w0[None])[0], 'rank_mae_spearman_rho': wcorr(rx, rm, w0[None])[0],
               'rank_coverage_spearman_rho': wcorr(rx, rc, w0[None])[0], 'logistic_coverage_logodds_per_unit': logit_slope(z, cov, w0[None])[0] / sd}
        res = {}
        for btype, unit, n_units in (('family', unit_fam, len(comps)), ('style', unit_sty, len(S))):
            M = draws(unit, n_units, np.random.default_rng(SEED + (11 if btype == 'family' else 12)))
            Wt = M * w0
            res[btype] = {'linear_mae_slope_per_unit': wols(x, mae, Wt), 'rank_mae_spearman_rho': wcorr(rx, rm, Wt),
                          'rank_coverage_spearman_rho': wcorr(rx, rc, Wt), 'logistic_coverage_logodds_per_unit': logit_slope(z, cov, Wt) / sd}
        for k, v in pts.items():
            lo, hi = ci(res['family'][k]); slo, shi = ci(res['style'][k])
            extra = {'slope_per_1SD': float(v * sd)} if k.startswith(('linear', 'logistic')) else {}
            rows.append({'dataset': label, 'weighting': mode, 'analysis': k, 'estimate': float(v), 'family_ci_lo': lo, 'family_ci_hi': hi, 'family_p': p_two_sided(res['family'][k]),
                         'style_ci_lo': slo, 'style_ci_hi': shi, 'style_p': p_two_sided(res['style'][k]), 'novelty_sd': float(sd),
                         'odds_ratio_per_unit': float(np.exp(v)) if k.startswith('logistic') else None, **extra})


# ------------------------------------------------------------------ items 2, 3 (+ locked-style quintile contrast): grouped comparisons
def group_stats(S, group, G, W, w0):
    """W: (B,S) multiplicities.  returns point (G,2) [mae,cov] and boot (B,G,2) with unit weights w0*W"""
    mae = S['mae'].to_numpy(float); cov = S['cov'].to_numpy(float)
    Wt = W * w0; out = np.full((W.shape[0], G, 2), np.nan)
    for g in range(G):
        m = (group == g); sw = Wt[:, m].sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[:, g, 0] = (Wt[:, m] * mae[m]).sum(1) / sw; out[:, g, 1] = (Wt[:, m] * cov[m]).sum(1) / sw
    return out


def grouped(S, label, rows, name, group, G, contrasts):
    comps = sorted(S['component'].unique()); ci_ = {c: j for j, c in enumerate(comps)}
    unit_fam = np.array([ci_[c] for c in S['component']])
    for mode, w0 in (('style_level_unweighted', np.ones(len(S))), ('lay_level_weighted', S['n'].to_numpy(float))):
        pt = group_stats(S, group, G, np.ones((1, len(S))), w0)[0]
        bf = group_stats(S, group, G, draws(unit_fam, len(comps), np.random.default_rng(SEED + 21)), w0)
        bs = group_stats(S, group, G, draws(np.arange(len(S)), len(S), np.random.default_rng(SEED + 22)), w0)
        for g in range(G):
            for k, nm in ((0, 'mae'), (1, 'coverage')):
                lo, hi = ci(bf[:, g, k]); slo, shi = ci(bs[:, g, k])
                rows.append({'dataset': label, 'weighting': mode, 'analysis': name, 'item': f'group{g + 1}_{nm}', 'styles': int((group == g).sum()),
                             'lays': int(S['n'][group == g].sum()), 'estimate': float(pt[g, k]), 'family_ci_lo': lo, 'family_ci_hi': hi, 'family_p': None,
                             'style_ci_lo': slo, 'style_ci_hi': shi, 'style_p': None})
        for (a, b_, text) in contrasts:
            for k, nm in ((0, 'mae'), (1, 'coverage')):
                d = pt[a, k] - pt[b_, k]; df_ = bf[:, a, k] - bf[:, b_, k]; ds = bs[:, a, k] - bs[:, b_, k]
                lo, hi = ci(df_); slo, shi = ci(ds)
                rows.append({'dataset': label, 'weighting': mode, 'analysis': name, 'item': f'{text}_{nm}', 'styles': None, 'lays': None, 'estimate': float(d),
                             'family_ci_lo': lo, 'family_ci_hi': hi, 'family_p': p_two_sided(df_), 'style_ci_lo': slo, 'style_ci_hi': shi, 'style_p': p_two_sided(ds)})


def all_analyses(lay, label, rows):
    S = style_table(lay); assert len(S) == (257 if not SELFTEST else len(S))
    continuous(S, label, rows)
    x = S['nov'].to_numpy(float)
    tert = np.searchsorted(np.quantile(x, [1 / 3, 2 / 3]), x, side='right')
    grouped(S, label, rows, '2_tertiles', tert, 3, [(2, 0, 'bin3_minus_bin1')])
    top = (x >= np.quantile(x, 0.8)).astype(int)
    grouped(S, label, rows, '3_top20_vs_rest', top, 2, [(1, 0, 'top20_minus_rest')])
    quint = np.searchsorted(np.quantile(x, [.2, .4, .6, .8]), x, side='right')
    grouped(S, label, rows, '2b_quintiles(reference,as_locked)', quint, 5, [(4, 0, 'bin5_minus_bin1')])
    return S


# ------------------------------------------------------------------ item 5: leave-one-style-out refit
def run_loso():
    import newdata_inputs as ni
    import family_groups as fg
    inp = ni.build_all(); import exploratory_runtime as transforms
    meta, X, Y, el = inp['meta'], inp['X'], inp['y'], inp['eligible']
    style = el['ERP.style_id'].astype(str).to_numpy(); n_lays = len(el)
    comp_of = fg.components(style, el['ERP.style_family'].astype(str).to_numpy()); comp = np.array([comp_of[s] for s in style])
    grids, fixed = meta['history']['inherited06c']['models'], meta['history']['inherited06c']['models_fixed_options']
    ftypes = {k: meta['types'][k] for k in meta['candidates']}; FEATURES = meta['source_sets'][ARM]
    markers = el.drop_duplicates('CAD.marker_run_uid').copy()
    for d in DESCRIPTORS:
        markers[d] = pd.to_numeric(markers['CAD.' + d], errors='coerce')
    SV = markers.groupby(markers['ERP.style_id'].astype(str))[DESCRIPTORS].mean(); SV = SV.loc[sorted(SV.index)]

    def fit_predict(train, ev):
        task = {'model': MODEL, 'setting': SETTING, 'seed': XGB_SEED, 'features': FEATURES, 'train_indices': list(map(int, train)),
                'validation_indices': list(map(int, ev)), 'forbidden_indices': list(map(int, ev))}
        r, _ = transforms.fit_task(task, X, Y.loc[list(map(int, train))], inp['audit_view'], ftypes, grids, fixed, transforms, 512)
        return np.asarray(r['predictions'], float)

    def novelty(train_styles, test_styles):
        T = SV.loc[train_styles].to_numpy(float); Q = SV.loc[test_styles].to_numpy(float)
        med = np.nanmedian(T, axis=0); T = np.where(np.isnan(T), med, T); Q = np.where(np.isnan(Q), med, Q)
        mu, sd = T.mean(0), T.std(0); sd[sd == 0] = 1.0; Tz, Qz = (T - mu) / sd, (Q - mu) / sd
        pca = PCA().fit(Tz); k = max(2, int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), PCA_VAR) + 1)); cm = pca.components_[:k]
        Tp, Qp = (Tz - pca.mean_) @ cm.T, (Qz - pca.mean_) @ cm.T
        return np.median(np.sort(cdist(Qp, Tp), axis=1)[:, :K_NN], axis=1)

    def inner_assign(train_idx):
        cnt = pd.Series(style[train_idx]).value_counts(); order = sorted(cnt.index, key=lambda g: (-cnt[g], g)); loads, a = [0] * INNER_K, {}
        for g in order:
            f = min(range(INNER_K), key=lambda k: (loads[k], k)); a[g] = f; loads[f] += cnt[g]
        return np.array([a[g] for g in style[train_idx]])

    styles_all = sorted(set(style)); todo = styles_all[:3] if (SELFTEST or ARGS.loso_smoke) else styles_all; t0 = time.time()
    for n, s in enumerate(todo, 1):
        fp = OUT / 'loso_folds' / f'{hashlib.md5(s.encode()).hexdigest()[:10]}.json'
        if fp.exists():
            continue
        test = np.where(style == s)[0]; train = np.where(style != s)[0]; inner = inner_assign(train); oof = np.zeros(len(train))
        for k in range(INNER_K):
            oof[inner == k] = fit_predict(train[inner != k], train[inner == k])
        res = np.sort(np.abs(oof - Y.loc[train].to_numpy())); q = float(res[min(len(res), math.ceil((len(res) + 1) * (1 - ALPHA_PI))) - 1])
        pred = fit_predict(train, test); nov = float(novelty(sorted(set(style[train])), [s])[0])
        fp.write_text(json.dumps({'style': s, 'q': q, 'nov': nov, 'lays': [{'idx': int(i), 'pred': float(p)} for i, p in zip(test, pred)]}))
        if n % 20 == 0 or SELFTEST:
            print(f'LOSO {n}/{len(todo)} ({time.time() - t0:.0f}s)', flush=True)
    recs = []
    for s in todo:
        d = json.loads((OUT / 'loso_folds' / f'{hashlib.md5(s.encode()).hexdigest()[:10]}.json').read_text())
        for r in d['lays']:
            recs.append({'idx': r['idx'], 'style': s, 'component': comp_of[s], 'pred': r['pred'], 'q': d['q'], 'nov_knn': d['nov']})
    lay = pd.DataFrame(recs).sort_values('idx').reset_index(drop=True); lay['y'] = Y.loc[lay['idx']].to_numpy()
    lay['abs_err'] = (lay['pred'] - lay['y']).abs(); lay['signed_err'] = lay['pred'] - lay['y']
    lay['covered'] = (lay['abs_err'] <= lay['q']).astype(float); lay['width'] = 2 * lay['q']
    return lay


# ------------------------------------------------------------------ main
rows = []
if ARGS.loso_smoke:
    _l = run_loso(); assert np.isfinite(_l[['pred', 'q', 'nov_knn']].to_numpy()).all()
    print('LOSO SMOKE OK: lays', len(_l), 'styles', _l['style'].nunique(), '(finite; no performance numbers printed)'); raise SystemExit(0)
if SELFTEST:
    rng = np.random.default_rng(1); ns, nc = 120, 30
    sty = [f's{i}' for i in range(ns)]; comp_ = [f'c{i % nc}' for i in range(ns)]; novs = rng.gamma(2, 1, ns); recs = []
    for i in range(ns):
        for _ in range(rng.integers(3, 20)):
            e = rng.normal(0, 1 + novs[i] * .4); recs.append({'style': sty[i], 'component': comp_[i], 'nov_knn': novs[i], 'abs_err': abs(e), 'signed_err': e, 'covered': float(abs(e) < 3.5), 'width': 7.0})
    lay_locked = pd.DataFrame(recs)
else:
    lay_locked = pd.read_csv(LOCKED / 'lay_level.csv')
S_locked = all_analyses(lay_locked, 'LOFO_locked', rows)
if not ARGS.skip_loso:
    lay_loso = run_loso() if not SELFTEST else lay_locked.copy()
    if not SELFTEST:
        lay_loso.to_csv(OUT / 'loso_lay_level.csv', index=False)
    all_analyses(lay_loso, 'LOSO', rows)
R = pd.DataFrame(rows)
R.to_csv(OUT / 'extra_all_results.csv', index=False)
for key, fn in (('continuous', R['analysis'].str.contains('slope|rho')), ('2_tertiles', R['analysis'] == '2_tertiles'), ('3_top20', R['analysis'] == '3_top20_vs_rest'), ('2b_quintiles', R['analysis'].str.startswith('2b'))):
    R[fn].to_csv(OUT / f'extra_{key}.csv', index=False)
if SELFTEST:
    print('SELFTEST OK: rows', len(R), '(synthetic; nothing real analysed)'); raise SystemExit(0)

# overall LOSO vs LOFO
def overall(lay):
    return {'mae': float(lay['abs_err'].mean()), 'coverage': float(lay['covered'].mean()), 'width': float(lay['width'].mean())}


ov = {'LOFO_locked': overall(lay_locked), 'LOSO': overall(lay_loso) if not ARGS.skip_loso else None}
assert locked_state() == STATE0, 'a locked file changed during the run'


def f(v, d=3):
    return 'NA' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.{d}f}'


L = ['# Novelty 2 EXTRA (post-hoc / sensitivity), data 19', '',
     'Locked Novelty-2 protocol/results are unchanged (hashes verified before and after).  Everything here is post-hoc, exploratory and uncorrected for multiplicity.  CI = family-component bootstrap (4000); style-bootstrap CI in the csv.', '',
     f"සමස්ත: LOFO (locked) MAE {f(ov['LOFO_locked']['mae'], 2)}, coverage {f(ov['LOFO_locked']['coverage'])}; LOSO MAE {f(ov['LOSO']['mae'], 2) if ov['LOSO'] else 'NA'}, coverage {f(ov['LOSO']['coverage']) if ov['LOSO'] else 'NA'}.", '']
for ds in ('LOFO_locked', 'LOSO'):
    L += [f'## {ds}', '', '### 1. Continuous novelty (styles 257)', '', '| Weighting | Analysis | Estimate | 95% CI (family) | p (family) | 95% CI (style) |', '|---|---|---:|---|---:|---|']
    for _, r in R[(R.dataset == ds) & R['analysis'].str.contains('slope|rho')].iterrows():
        L.append(f"| {r.weighting} | {r.analysis} | {f(r.estimate)} | [{f(r.family_ci_lo)}, {f(r.family_ci_hi)}] | {f(r.family_p, 4)} | [{f(r.style_ci_lo)}, {f(r.style_ci_hi)}] |")
    for nm, title in (('2_tertiles', '### 2. Tertile bins'), ('3_top20_vs_rest', '### 3. Top 20% vs rest'), ('2b_quintiles(reference,as_locked)', '### Reference: quintiles (as in locked Novelty 2)')):
        L += ['', title, '', '| Weighting | Item | Styles | Estimate | 95% CI (family) | p (family) |', '|---|---|---:|---:|---|---:|']
        for _, r in R[(R.dataset == ds) & (R.analysis == nm)].iterrows():
            L.append(f"| {r.weighting} | {r['item']} | {'' if pd.isna(r.styles) else int(r.styles)} | {f(r.estimate)} | [{f(r.family_ci_lo)}, {f(r.family_ci_hi)}] | {f(r.family_p, 4)} |")
    L.append('')
L += ['## සීමාවන්', '- Post-hoc (Novelty 2 ප්‍රතිඵල දැකලා ඉල්ලපු ඒවා), multiplicity නිවැරදි කරලා නෑ.', '- Styles 257, family components 66 (family bootstrap clusters 66ක්), CAD file එක data 15–19 ටම සමානයි, data සැබෑද තහවුරු නෑ.',
      '- Rank-based bootstrap වලදී ranks මුල් data වල ranks (fixed).', '- LOSO හි novelty අඩුයි (එකම family එකේ styles train එකේ ඉන්නවා), ඒ නිසා LOFO එක්ක කෙලින්ම novelty අගයන් සසඳන්න එපා.']
(OUT / 'NOVELTY2_EXTRA_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
(OUT / 'run_manifest.json').write_text(json.dumps({'locked_state_before_and_after_identical': True, 'B': B, 'seed': SEED, 'overall': ov}, indent=1))
(OUT / 'COMPLETE').write_text('complete')
print('done')
