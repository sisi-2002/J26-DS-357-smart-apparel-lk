"""Novelty 2 ROBUSTNESS analysis (post-hoc).  Protocol: runs/PROTOCOL_novelty2_robustness.md.  Reads locked files, writes only to artifacts/novelty2_robustness/.

usage: python -B runs\\novelty2_robustness_analysis.py          (the real run, once)
       python -B runs\\novelty2_robustness_analysis.py --dry    (tiny bootstrap, output to a _dryrun folder, prints nothing from it)
"""
import argparse
import hashlib
import json
import platform
import sys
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
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.preprocessing import SplineTransformer

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); ARGS = ap.parse_args(); DRY = ARGS.dry
LOCKED = HERE / 'artifacts' / 'novelty2'
ROB = HERE / 'artifacts' / 'novelty2_robustness'
OUT = ROB / ('_dryrun' if DRY else 'analysis'); OUT.mkdir(parents=True, exist_ok=True)
B = 40 if DRY else 4000
B_SMOOTH = 30 if DRY else 1000
SEED = 2026
K_NN, PCA_VAR, MIN_STYLE_SHARE = 5, 0.90, 0.10
CAD_DESC = ['pattern_piece_count', 'total_piece_area_cm2', 'total_piece_perimeter_cm', 'largest_piece_area_cm2', 'smallest_piece_area_cm2',
            'mean_piece_compactness', 'mean_piece_concavity', 'perimeter_to_area_ratio', 'fabric_width_cm']
AUG_NUM = ['ERP.order_quantity_pcs', 'ERP.primary_fabric_gsm', 'ERP.planned_consumption_yds_per_garment', 'ERP.size_count', 'ERP.primary_fabric_width_cm',
           'OPS.end_allowance_cm', 'OPS.planned_splice_count', 'OPS.approved_defect_allowance_pct']
CONFIGS = ['XGB_S6', 'XGB_S7', 'RF_S6', 'EN_S6']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if not DRY:
    for rel, h in json.loads((RUNS / 'novelty2_robustness_lock.json').read_text())['sha256'].items():
        if sha(RUNS / rel) != h:
            raise SystemExit(f'LOCK VIOLATION: {rel}')
    for rel, h in json.loads((RUNS / 'novelty2_robustness_analysis_lock.json').read_text())['sha256'].items():
        if sha(RUNS / rel) != h:
            raise SystemExit(f'LOCK VIOLATION: {rel}')
    if (OUT / 'COMPLETE').exists():
        raise SystemExit('already ran once')
LOCKED_FILES = ['lay_level.csv', 'style_level.csv', 'confirmatory_H1_H2.csv', 'bins_knn.csv', 'NOVELTY2_REPORT.md', 'warning_boundary.json']
STATE0 = {f: sha(LOCKED / f) for f in LOCKED_FILES}
EXTRA_DIR = HERE / 'artifacts' / 'novelty2_extra'
STATE0.update({'extra/' + f.name: sha(f) for f in EXTRA_DIR.glob('*.csv')})

import newdata_inputs as ni
import family_groups as fg
inp = ni.build_all(); el, Y = inp['eligible'], inp['y']
style = el['ERP.style_id'].astype(str).to_numpy()
comp_of = fg.components(style, el['ERP.style_family'].astype(str).to_numpy()); comp = np.array([comp_of[s] for s in style])
lay0 = pd.read_csv(LOCKED / 'lay_level.csv'); sty0 = pd.read_csv(LOCKED / 'style_level.csv').set_index('style'); sty0.index = sty0.index.astype(str)
lay0['style'] = lay0['style'].astype(str)
styles = sorted(set(style)); S_N = len(styles); sidx = {s: j for j, s in enumerate(styles)}
comp_style = np.array([comp_of[s] for s in styles]); comps_sorted = sorted(set(comp_style)); cidx = {c: j for j, c in enumerate(comps_sorted)}
unit_fam = np.array([cidx[c] for c in comp_style])
assert list(sty0.index) == styles
nov_locked = sty0.loc[styles, 'nov_knn'].to_numpy(float); bin_locked = sty0.loc[styles, 'bin_knn'].to_numpy(int) - 1


# ---------------------------------------------------------------- bootstrap multiplicities
def mult(unit, n_units, seed):
    d = np.random.default_rng(seed).integers(0, n_units, size=(B, n_units))
    W = np.zeros((B, n_units)); np.add.at(W, (np.arange(B)[:, None], d), 1)
    return W[:, unit]


M_FAM = mult(unit_fam, len(comps_sorted), SEED + 11)
M_STY = mult(np.arange(S_N), S_N, SEED + 12)


def p2(b):
    b = b[np.isfinite(b)]
    return min(1.0, 2 * (min(int((b <= 0).sum()), int((b >= 0).sum())) + 1) / (len(b) + 1))


def ci(b):
    b = b[np.isfinite(b)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def wcorr(x, y, w):
    sw = w.sum(-1); xm = (w * x).sum(-1) / sw; ym = (w * y).sum(-1) / sw; dx = x - xm[..., None]; dy = y - ym[..., None]
    return (w * dx * dy).sum(-1) / np.sqrt((w * dx * dx).sum(-1) * (w * dy * dy).sum(-1))


def wols(x, y, w):
    sw = w.sum(-1); xm = (w * x).sum(-1) / sw; ym = (w * y).sum(-1) / sw; dx = x - xm[..., None]; dy = y - ym[..., None]
    return (w * dx * dy).sum(-1) / (w * dx * dx).sum(-1)


def logit_slope(z, p, w, iters=40):
    lead = w.shape[:-1]; b0 = np.zeros(lead); b1 = np.zeros(lead)
    for _ in range(iters):
        eta = np.clip(b0[..., None] + b1[..., None] * z, -30, 30); mu = 1 / (1 + np.exp(-eta))
        g0 = (w * (p - mu)).sum(-1); g1 = (w * (p - mu) * z).sum(-1); v = w * mu * (1 - mu)
        h00 = v.sum(-1) + 1e-9; h01 = (v * z).sum(-1); h11 = (v * z * z).sum(-1) + 1e-9; det = h00 * h11 - h01 ** 2
        d0 = (h11 * g0 - h01 * g1) / det; d1 = (-h01 * g0 + h00 * g1) / det; b0 = b0 + d0; b1 = b1 + d1
        if np.max(np.abs(d0)) < 1e-9 and np.max(np.abs(d1)) < 1e-9:
            break
    return b1


def style_table(lay):
    g = lay.groupby(lay['style'].astype(str))
    S = pd.DataFrame({'n': g.size().astype(float), 'mae': g['abs_err'].mean(), 'cov': g['covered'].mean(), 'width': g['width'].mean(),
                      'sum_abs': g['abs_err'].sum(), 'sum_cov': g['covered'].sum(), 'sum_width': g['width'].sum()}).loc[styles]
    return S


WEIGHTS = (('style_level_unweighted', lambda S: np.ones(S_N)), ('lay_level_weighted', lambda S: S['n'].to_numpy(float)))
ROWS = {k: [] for k in ('t1', 't2', 't3', 't4', 't6')}


def rank_assoc(nov, S, group, label, store, measures=('mae', 'cov')):
    rx = rankdata(nov)
    for wname, wf in WEIGHTS:
        w0 = wf(S)
        for m in measures:
            ry = rankdata(S[m].to_numpy(float)); pt = float(wcorr(rx, ry, w0[None])[0])
            bf = wcorr(rx, ry, M_FAM * w0); bs = wcorr(rx, ry, M_STY * w0); lo, hi = ci(bf); slo, shi = ci(bs)
            store.append({'group': group, 'label': label, 'weighting': wname, 'measure': m, 'spearman_rho': pt, 'family_ci_lo': lo, 'family_ci_hi': hi,
                          'family_p': p2(bf), 'style_ci_lo': slo, 'style_ci_hi': shi, 'style_p': p2(bs)})


# ---------------------------------------------------------------- novelty variants (per leave-one-family-out fold)
def novelty_fn(SVm, onehot, train_styles, test_styles, k, pca_var):
    num = [c for c in SVm.columns if c not in onehot]
    T = SVm.loc[train_styles, num].to_numpy(float); Q = SVm.loc[test_styles, num].to_numpy(float)
    med = np.nanmedian(T, axis=0); T = np.where(np.isnan(T), med, T); Q = np.where(np.isnan(Q), med, Q)
    mu, sd = T.mean(0), T.std(0); sd[sd == 0] = 1.0; Tz, Qz = (T - mu) / sd, (Q - mu) / sd
    if onehot:
        Tz = np.hstack([Tz, SVm.loc[train_styles, onehot].to_numpy(float)]); Qz = np.hstack([Qz, SVm.loc[test_styles, onehot].to_numpy(float)])
    pca = PCA().fit(Tz); kd = max(2, int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), pca_var) + 1)); cm = pca.components_[:kd]
    Tp, Qp = (Tz - pca.mean_) @ cm.T, (Qz - pca.mean_) @ cm.T
    return np.median(np.sort(cdist(Qp, Tp), axis=1)[:, :k], axis=1)


def per_fold_novelty(SVm, onehot, k, pca_var):
    out = np.zeros(S_N)
    for c in comps_sorted:
        te = [s for s in styles if comp_of[s] == c]; tr = [s for s in styles if comp_of[s] != c]
        out[[sidx[s] for s in te]] = novelty_fn(SVm, onehot, tr, te, k, pca_var)
    return out


markers = el.drop_duplicates('CAD.marker_run_uid').copy()
for d in CAD_DESC:
    markers[d] = pd.to_numeric(markers['CAD.' + d], errors='coerce')
marker_style = markers['ERP.style_id'].astype(str)
usage = el.groupby('CAD.marker_run_uid').size(); markers['w'] = markers['CAD.marker_run_uid'].map(usage).astype(float)
SV_mean = markers.groupby(marker_style)[CAD_DESC].mean().loc[styles]
SV_med = markers.groupby(marker_style)[CAD_DESC].median().loc[styles]
wsum = pd.DataFrame({d: markers[d].notna() * markers['w'] for d in CAD_DESC}); wx = pd.DataFrame({d: markers[d].fillna(0) * markers['w'] for d in CAD_DESC})
SV_wt = (wx.groupby(marker_style).sum() / wsum.groupby(marker_style).sum().replace(0, np.nan)).loc[styles]
num = pd.DataFrame({c: pd.to_numeric(el[c], errors='coerce') for c in AUG_NUM}); num['style'] = style
cov_avail = num.groupby('style')[AUG_NUM].mean().notna().mean(); AUG_USED = [c for c in AUG_NUM if cov_avail[c] >= 0.90]
comp_mode = el.groupby(el['ERP.style_id'].astype(str))['ERP.primary_fabric_composition'].agg(lambda s: s.mode().iloc[0] if s.notna().any() else 'NA').loc[styles]
onehot = pd.get_dummies(comp_mode, prefix='fab', dtype=float)
SV_aug = pd.concat([SV_mean, num.groupby('style')[AUG_USED].mean().loc[styles], onehot], axis=1); AUG_ONEHOT = list(onehot.columns)

S_lock = style_table(lay0)
VARIANTS = [('ref_k5_pca90_mean', SV_mean, [], 5, .90), ('k3_pca90', SV_mean, [], 3, .90), ('k10_pca90', SV_mean, [], 10, .90),
            ('k5_pca80', SV_mean, [], 5, .80), ('k5_pca95', SV_mean, [], 5, .95), ('aug_erp_ops_k5_pca90', SV_aug, AUG_ONEHOT, 5, .90),
            ('marker_median_k5_pca90', SV_med, [], 5, .90), ('marker_usage_weighted_k5_pca90', SV_wt, [], 5, .90)]
NOV = {}
for name, SVm, oh, k, pv in VARIANTS:
    NOV[name] = per_fold_novelty(SVm, oh, k, pv)
repro_ref_maxdiff = float(np.max(np.abs(NOV['ref_k5_pca90_mean'] - nov_locked)))
NOV['locked_robust_mahalanobis'] = sty0.loc[styles, 'nov_mah'].to_numpy(float)
for name in NOV:
    grp = 't2' if name.startswith('marker') or name.startswith('ref') else 't1'
    rank_assoc(NOV[name], S_lock, 't1' if not name.startswith('marker') else 't2', name, ROWS['t1'] if not name.startswith('marker') else ROWS['t2'])
rank_assoc(NOV['ref_k5_pca90_mean'], S_lock, 't2', 'ref_k5_pca90_mean', ROWS['t2'])    # reference row shown in item 2 as well
agree = pd.DataFrame({a: {b: float(np.corrcoef(rankdata(NOV[a]), rankdata(NOV[b]))[0, 1]) for b in NOV} for a in NOV})
agree.to_csv(OUT / 't1_novelty_ranking_agreement_matrix.csv')


# ---------------------------------------------------------------- interval tables (item 3 and 4)
def pooled(S, ids):
    return S.loc[[styles[i] for i in ids], ['n', 'sum_abs', 'sum_cov', 'sum_width']].to_numpy(float)


def bins_rows(S, tag, group, store):
    rng = np.random.default_rng(SEED + 31); boot, pts = [], []
    for kb in range(5):
        ids = np.where(bin_locked == kb)[0]; A = pooled(S, ids); d = rng.integers(0, len(ids), size=(B, len(ids)))
        sums = A[d].sum(axis=1); bt = np.stack([sums[:, 1] / sums[:, 0], sums[:, 2] / sums[:, 0], sums[:, 3] / sums[:, 0]], axis=1); pt = A.sum(0)
        boot.append(bt); pts.append((pt[1] / pt[0], pt[2] / pt[0], pt[3] / pt[0]))
        for j, nm in enumerate(('mae', 'coverage', 'width')):
            lo, hi = ci(bt[:, j]); store.append({'group': group, 'label': tag, 'item': f'bin{kb + 1}_{nm}', 'styles': int(len(ids)), 'estimate': float(pts[-1][j]), 'ci_lo': lo, 'ci_hi': hi, 'p': None})
    for j, nm in enumerate(('mae', 'coverage', 'width')):
        dd = boot[4][:, j] - boot[0][:, j]; lo, hi = ci(dd)
        store.append({'group': group, 'label': tag, 'item': f'bin5_minus_bin1_{nm}', 'styles': None, 'estimate': float(pts[4][j] - pts[0][j]), 'ci_lo': lo, 'ci_hi': hi, 'p': p2(dd)})


def overall_row(S, tag, group, store):
    A = S[['n', 'sum_abs', 'sum_cov', 'sum_width']].to_numpy(float).sum(0)
    store.append({'group': group, 'label': tag, 'item': 'overall', 'styles': S_N, 'estimate': None, 'ci_lo': None, 'ci_hi': None, 'p': None,
                  'mae': float(A[1] / A[0]), 'coverage': float(A[2] / A[0]), 'width': float(A[3] / A[0])})


def lay_table(idx, pred, half):
    y = Y.loc[idx].to_numpy(float); st = style[idx]
    return pd.DataFrame({'style': st, 'abs_err': np.abs(pred - y), 'covered': (np.abs(pred - y) <= half).astype(float), 'width': 2 * half})


def load_fits(cfg):
    folds = [json.loads(p.read_text()) for p in sorted((ROB / f'fits_{cfg}').glob('fold_*.json'))]
    assert len(folds) == len(comps_sorted), f'{cfg}: {len(folds)} folds'
    return folds


FOLDS = {c: load_fits(c) for c in CONFIGS}
t3_t4 = ROWS['t3']; assoc34 = ROWS['t4']
LAYTAB = {}
for cfg in CONFIGS:
    parts = [lay_table(np.array(f['test_idx']), np.array(f['pred']), f['q']) for f in FOLDS[cfg]]
    LAYTAB[cfg] = pd.concat(parts, ignore_index=True)
    S_cfg = style_table(LAYTAB[cfg]); overall_row(S_cfg, cfg, 't4', t3_t4); bins_rows(S_cfg, cfg, 't4', t3_t4)
    rank_assoc(nov_locked, S_cfg, 't4', cfg + '_standard_interval', assoc34, ('mae', 'cov', 'width'))

# adaptive (item 3): XGB_S6, sigma(n) = max(0.25*mean(r), a + b*n) with the INNER novelty
ref_lay = lay0.set_index('idx'); nov_lay = dict(zip(ref_lay.index, ref_lay['nov_knn']))
adapt_parts, sigma_info = [], []
for f in FOLDS['XGB_S6']:
    tr = np.array(f['train_idx']); res = np.array(f['oof_abs_res']); inner = np.array(f['inner_fold']); tr_style = style[tr]
    n_tr = np.zeros(len(tr))
    for j in range(5):
        te_s = sorted(set(tr_style[inner == j])); tr_s = sorted(set(tr_style[inner != j]))
        nv = dict(zip(te_s, novelty_fn(SV_mean, [], tr_s, te_s, K_NN, PCA_VAR))); n_tr[inner == j] = [nv[s] for s in tr_style[inner == j]]
    A = np.vstack([np.ones(len(tr)), n_tr]).T; coef = np.linalg.lstsq(A, res, rcond=None)[0]; floor = 0.25 * res.mean()
    sg = np.maximum(floor, coef[0] + coef[1] * n_tr); sc = np.sort(res / sg); qs = float(sc[min(len(sc), int(np.ceil((len(sc) + 1) * 0.90))) - 1])
    te = np.array(f['test_idx']); n_te = np.array([nov_lay[i] for i in te]); half = qs * np.maximum(floor, coef[0] + coef[1] * n_te)
    adapt_parts.append(lay_table(te, np.array(f['pred']), half)); sigma_info.append((float(coef[0]), float(coef[1]), float(floor), qs))
LAY_AD = pd.concat(adapt_parts, ignore_index=True); S_ad = style_table(LAY_AD)
overall_row(S_ad, 'XGB_S6_adaptive', 't3', t3_t4); bins_rows(S_ad, 'XGB_S6_adaptive', 't3', t3_t4)
S_std = style_table(LAYTAB['XGB_S6']); overall_row(S_std, 'XGB_S6_standard', 't3', t3_t4); bins_rows(S_std, 'XGB_S6_standard', 't3', t3_t4)
rank_assoc(nov_locked, S_ad, 't3', 'XGB_S6_adaptive_interval', ROWS['t3_assoc'] if 't3_assoc' in ROWS else ROWS.setdefault('t3_assoc', []), ('cov', 'width'))
rank_assoc(nov_locked, S_std, 't3', 'XGB_S6_standard_interval', ROWS['t3_assoc'], ('cov', 'width'))
pd.DataFrame(sigma_info, columns=['a', 'b', 'floor', 'q_star']).to_csv(OUT / 't3_adaptive_sigma_per_fold.csv', index=False)

# ---------------------------------------------------------------- item 5: threshold sensitivity (locked smoother, reproduced)
xs = nov_locked; nlay = S_lock['n'].to_numpy(float); sum_cov = S_lock['sum_cov'].to_numpy(float); mae_s = S_lock['mae'].to_numpy(float)
spl = SplineTransformer(n_knots=5, degree=3, knots='quantile', extrapolation='constant', include_bias=False).fit(xs.reshape(-1, 1)); Phi = spl.transform(xs.reshape(-1, 1))
grid = np.linspace(np.percentile(xs, 2), np.percentile(xs, 98), 25); PhiG = spl.transform(grid.reshape(-1, 1)); perm = np.random.default_rng(SEED + 4).permutation(S_N) % 5


def fit_err(w, a):
    return Ridge(alpha=a).fit(Phi, mae_s, sample_weight=w)


def fit_cov(m, C):
    Z = np.vstack([Phi, Phi]); yy = np.r_[np.ones(S_N), np.zeros(S_N)]; ww = np.r_[sum_cov * m, (nlay - sum_cov) * m]
    return LogisticRegression(C=C, max_iter=3000).fit(Z, yy, sample_weight=np.maximum(ww, 1e-12))


alphas, Cs = [0.001, 0.01, 0.1, 1.0, 10.0], [0.1, 1.0, 10.0, 100.0]
cv_e = {a: np.mean([np.average((fit_err(nlay * (perm != k), a).predict(Phi[perm == k]) - mae_s[perm == k]) ** 2, weights=nlay[perm == k]) for k in range(5)]) for a in alphas}
a_best = min(cv_e, key=cv_e.get)


def ll(C):
    t = 0.0
    for k in range(5):
        m = fit_cov((perm != k).astype(float), C); p = np.clip(m.predict_proba(Phi[perm == k])[:, 1], 1e-6, 1 - 1e-6); c = sum_cov[perm == k]; nn = nlay[perm == k]
        t += -(c * np.log(p) + (nn - c) * np.log(1 - p)).sum() / nn.sum()
    return t


C_best = min(Cs, key=lambda C: ll(C))
err_pt = fit_err(nlay, a_best).predict(PhiG); cov_pt = fit_cov(np.ones(S_N), C_best).predict_proba(PhiG)[:, 1]
rng = np.random.default_rng(SEED + 5); Eb = np.zeros((B_SMOOTH, 25)); Cb = np.zeros((B_SMOOTH, 25))
for b_ in range(B_SMOOTH):
    m_ = np.bincount(rng.integers(0, S_N, S_N), minlength=S_N).astype(float); Eb[b_] = fit_err(nlay * m_, a_best).predict(PhiG); Cb[b_] = fit_cov(m_, C_best).predict_proba(PhiG)[:, 1]
e_lo = np.percentile(Eb, 2.5, axis=0); c_hi = np.percentile(Cb, 97.5, axis=0)


def stable(unsafe):
    for j in range(25):
        if unsafe[j:].all() and (xs >= grid[j]).mean() >= MIN_STYLE_SHARE:
            return float(grid[j])
    return None


t5 = []
for kind, limits in (('error_limit_pp', (2.5, 3.0, 3.5)), ('coverage_limit', (0.85, 0.90, 0.95))):
    for lim in limits:
        if kind == 'error_limit_pp':
            d = stable(e_lo > lim); cross = np.where(err_pt > lim)[0]
        else:
            d = stable(c_hi < lim); cross = np.where(cov_pt < lim)[0]
        cr = float(grid[cross[0]]) if len(cross) else None
        t5.append({'kind': kind, 'limit': lim, 'd_star_stable': d, 'share_of_styles_beyond_d_star': (float((xs >= d).mean()) if d is not None else None),
                   'point_curve_first_cross': cr, 'share_beyond_first_cross': (float((xs >= cr).mean()) if cr is not None else None)})
pd.DataFrame(t5).to_csv(OUT / 't5_threshold_sensitivity.csv', index=False)

# ---------------------------------------------------------------- item 6: outliers
t6 = ROWS['t6']
transforms_ = {'original': xs, 'log': np.log(xs), 'winsorised_99pct': np.minimum(xs, np.quantile(xs, 0.99))}
cov_s = S_lock['cov'].to_numpy(float)
for tname, xv in transforms_.items():
    sd = xv.std(); z = (xv - xv.mean()) / sd
    for wname, wf in WEIGHTS:
        w0 = wf(S_lock)
        for kind in ('linear_mae_slope', 'logistic_coverage_logodds'):
            f_ = (lambda W: wols(xv, mae_s, W)) if kind.startswith('linear') else (lambda W: logit_slope(z, cov_s, W) / sd)
            pt = float(f_(w0[None])[0]); bf = f_(M_FAM * w0); bs = f_(M_STY * w0); lo, hi = ci(bf); slo, shi = ci(bs)
            t6.append({'group': 't6', 'label': f'{tname}:{kind}', 'weighting': wname, 'measure': kind, 'estimate': pt, 'family_ci_lo': lo, 'family_ci_hi': hi, 'family_p': p2(bf),
                       'style_ci_lo': slo, 'style_ci_hi': shi, 'style_p': p2(bs)})

# ---------------------------------------------------------------- write tables
pd.DataFrame(ROWS['t1']).to_csv(OUT / 't1_novelty_stability.csv', index=False)
pd.DataFrame(ROWS['t2']).to_csv(OUT / 't2_marker_weighting.csv', index=False)
pd.DataFrame(ROWS['t3']).to_csv(OUT / 't3_adaptive_vs_standard_bins.csv', index=False)
pd.DataFrame(ROWS['t3_assoc']).to_csv(OUT / 't3_adaptive_vs_standard_association.csv', index=False)
pd.DataFrame(ROWS['t4']).to_csv(OUT / 't4_models_association.csv', index=False)
pd.DataFrame(t3_t4).to_csv(OUT / 't3_t4_interval_bins_all.csv', index=False)
pd.DataFrame(t6).to_csv(OUT / 't6_outliers.csv', index=False)

# ---------------------------------------------------------------- item 7: Holm
def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, j in enumerate(o):
        run = max(run, (m - r) * p[j]); adj[j] = min(1.0, run)
    return adj


pv = []
for g in ('t1', 't2', 't3_assoc', 't4', 't6'):
    for r in ROWS[g]:
        pv.append({'batch': 'robustness', 'task': g, 'label': r['label'], 'weighting': r['weighting'], 'measure': r['measure'], 'p_raw': r['family_p']})
for _, r in pd.DataFrame(ROWS['t3'] + ROWS['t4']).iterrows():
    pass
bins_p = pd.DataFrame(t3_t4); bins_p = bins_p[bins_p['p'].notna()]
for _, r in bins_p.iterrows():
    pv.append({'batch': 'robustness', 'task': r['group'] + '_bins', 'label': r['label'], 'weighting': 'lay_pooled', 'measure': r['item'], 'p_raw': float(r['p'])})
PV = pd.DataFrame(pv)
PV['p_holm_within_task'] = PV.groupby('task')['p_raw'].transform(lambda s: pd.Series(holm(s.to_numpy()), index=s.index))
PV['p_holm_this_batch'] = holm(PV['p_raw'].to_numpy())
prev = pd.read_csv(EXTRA_DIR / 'extra_all_results.csv'); prev = prev[prev['family_p'].notna()]
PV_prev = pd.DataFrame({'batch': 'extra1', 'task': prev['analysis'], 'label': prev['dataset'] + ':' + prev['item'].fillna('').astype(str), 'weighting': prev['weighting'], 'measure': prev['analysis'], 'p_raw': prev['family_p']})
ALLP = pd.concat([PV[['batch', 'task', 'label', 'weighting', 'measure', 'p_raw']], PV_prev], ignore_index=True); ALLP['p_holm_both_batches'] = holm(ALLP['p_raw'].to_numpy())
PV['p_holm_both_batches'] = ALLP.loc[ALLP['batch'] == 'robustness', 'p_holm_both_batches'].to_numpy()
PV.to_csv(OUT / 't7_holm_all_pvalues.csv', index=False); ALLP.to_csv(OUT / 't7_holm_both_batches.csv', index=False)

# ---------------------------------------------------------------- item 8: reproducibility
rep = {}
REP = ROB.parent / 'novelty2_repro_env2'
if REP.exists() and (REP / 'COMPLETE').exists():
    a = pd.read_csv(LOCKED / 'lay_level.csv'); b = pd.read_csv(REP / 'lay_level.csv'); assert (a['idx'] == b['idx']).all()
    rep['lay_level_max_abs_diff'] = {c: float(np.max(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in ('pred', 'q', 'nov_knn', 'nov_mah', 'abs_err', 'covered', 'width')}
    for f in ('bins_knn.csv', 'confirmatory_H1_H2.csv', 'bins_mahalanobis_sensitivity.csv', 'smoother_curves.csv', 'contrasts_mahalanobis_sensitivity.csv'):
        x = pd.read_csv(LOCKED / f); y_ = pd.read_csv(REP / f); num_cols = [c for c in x.columns if x[c].dtype.kind in 'fi']
        rep[f] = {'max_abs_diff_numeric': float(np.nanmax(np.abs(x[num_cols].to_numpy(float) - y_[num_cols].to_numpy(float)))), 'identical_bytes': sha(LOCKED / f) == sha(REP / f)}
    wl = json.loads((LOCKED / 'warning_boundary.json').read_text()); wr = json.loads((REP / 'warning_boundary.json').read_text())
    rep['warning_boundary_json_identical_content'] = wl == wr
    rep['report_md_identical_bytes'] = sha(LOCKED / 'NOVELTY2_REPORT.md') == sha(REP / 'NOVELTY2_REPORT.md')
else:
    rep['repro_run'] = 'MISSING'
xg = FOLDS['XGB_S6']; a = lay0.set_index('idx')
pd_ = [np.max(np.abs(np.array(f['pred']) - a.loc[f['test_idx'], 'pred'].to_numpy())) for f in xg]; qd = [abs(f['q'] - a.loc[f['test_idx'], 'q'].iloc[0]) for f in xg]
rep['robustness_XGB_S6_vs_locked'] = {'max_abs_pred_diff': float(max(pd_)), 'max_abs_q_diff': float(max(qd))}
rep['novelty_reference_variant_vs_locked_nov_knn_max_abs_diff'] = repro_ref_maxdiff
import numpy, scipy, sklearn, xgboost, openpyxl
rep['environment_now'] = {'python': platform.python_version(), 'numpy': numpy.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'xgboost': xgboost.__version__, 'openpyxl': openpyxl.__version__}
rep['locked_and_extra_files_unchanged_during_run'] = ({f: sha(LOCKED / f) for f in LOCKED_FILES} | {'extra/' + f.name: sha(f) for f in EXTRA_DIR.glob('*.csv')}) == STATE0
(OUT / 't8_reproducibility.json').write_text(json.dumps(rep, indent=1))
if not DRY:
    xl = {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted((ni.NEW_DATA).glob('*.xlsx'))}
    (RUNS / 'DATA19_excel_sha256.json').write_text(json.dumps({'computed': '2026-12-22', 'note': 'computed AFTER the data-19 results (NOT a pre-lock value); original Excel files, not modified', 'files': xl}, indent=1))

# ---------------------------------------------------------------- report
if not DRY:
    def f3(v, d=3):
        return 'NA' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.{d}f}'
    L = ['# Novelty 2 ROBUSTNESS (post-hoc), data 19', '', 'Locked Novelty-2 / extra-batch files unchanged (hashes before/after).  Main result = XGBoost S6 setting 1; other models/arms robustness only.  Post-hoc, exploratory; Holm in t7_*.csv.', '']
    def assoc_table(title, rows):
        T = ['### ' + title, '', '| Label | Weighting | Measure | Spearman rho | 95% CI (family) | p | Holm (batch) |', '|---|---|---|---:|---|---:|---:|']
        for r in rows:
            h = PV[(PV['label'] == r['label']) & (PV['weighting'] == r['weighting']) & (PV['measure'] == r['measure'])]['p_holm_this_batch']
            T.append(f"| {r['label']} | {r['weighting']} | {r['measure']} | {f3(r['spearman_rho'])} | [{f3(r['family_ci_lo'])}, {f3(r['family_ci_hi'])}] | {f3(r['family_p'], 4)} | {f3(h.iloc[0], 4) if len(h) else 'NA'} |")
        return T + ['']
    L += ['## 1. Novelty stability'] + assoc_table('k / PCA / ERP-OPS / Mahalanobis', ROWS['t1']) + ['## 2. Marker weighting'] + assoc_table('mean / median / usage-weighted', ROWS['t2'])
    L += ['### Novelty ranking agreement (Spearman between style novelty rankings)', '', '```', agree.round(2).to_string(), '```', '']
    L += ['## 3. Adaptive vs standard interval (XGB S6), quintile bins by locked novelty', '', '| Label | Item | Estimate | 95% CI | p |', '|---|---|---:|---|---:|']
    for r in [x for x in ROWS['t3'] if x['group'] == 't3']:
        if r['item'] == 'overall':
            L.append(f"| {r['label']} | overall MAE/coverage/width | {f3(r['mae'], 2)} / {f3(r['coverage'])} / {f3(r['width'], 2)} | | |")
        else:
            L.append(f"| {r['label']} | {r['item']} | {f3(r['estimate'])} | [{f3(r['ci_lo'])}, {f3(r['ci_hi'])}] | {f3(r['p'], 4)} |")
    L += [''] + assoc_table('Spearman of novelty with coverage / width', ROWS['t3_assoc'])
    L += ['## 4. Other models / source sets (standard interval, fixed settings)', ''] + assoc_table('association', ROWS['t4']) + ['| Label | Item | Estimate | 95% CI | p |', '|---|---|---:|---|---:|']
    for r in t3_t4:
        if r['group'] == 't4':
            L.append(f"| {r['label']} | {r['item']} | " + (f"{f3(r['mae'], 2)} / {f3(r['coverage'])} / {f3(r['width'], 2)} | | |" if r['item'] == 'overall' else f"{f3(r['estimate'])} | [{f3(r['ci_lo'])}, {f3(r['ci_hi'])}] | {f3(r['p'], 4)} |"))
    L += ['', '## 5. Threshold sensitivity (locked XGB S6 smoother)', '', pd.DataFrame(t5).round(3).to_string(index=False), '', '## 6. Outliers (log / winsorised 99%)', '', '| Transform:measure | Weighting | Estimate | 95% CI (family) | p | Holm (batch) |', '|---|---|---:|---|---:|---:|']
    for r in t6:
        h = PV[(PV['label'] == r['label']) & (PV['weighting'] == r['weighting']) & (PV['measure'] == r['measure'])]['p_holm_this_batch']
        L.append(f"| {r['label']} | {r['weighting']} | {f3(r['estimate'])} | [{f3(r['family_ci_lo'])}, {f3(r['family_ci_hi'])}] | {f3(r['family_p'], 4)} | {f3(h.iloc[0], 4) if len(h) else 'NA'} |")
    L += ['', '## 8. Reproducibility', '', '```', json.dumps(rep, indent=1), '```']
    (OUT / 'ROBUSTNESS_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
    (OUT / 'COMPLETE').write_text('complete')
print('dry run finished' if DRY else 'done')
