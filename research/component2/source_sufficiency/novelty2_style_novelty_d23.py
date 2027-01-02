"""Novelty 2: Style-novelty conditioned prediction reliability (proposal 3.5.2), data 23.  Protocol: runs/PROTOCOL_data23_novelty2.md (locked by hash).  EXPLORATORY, new dataset variant.

usage:  python -B runs\\novelty2_style_novelty_d23.py            (the one real run; refuses to start if the locked files changed or the run is complete)
        python -B runs\\novelty2_style_novelty_d23.py --smoke    (3 folds, tiny bootstrap, separate folder, prints NO performance numbers)

Nothing here changes a data file or any Novelty-1 script/result.  The novelty distance never touches waste (target) values.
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
HERE = RUNS / 'new_data_23_family'
sys.path.insert(0, str(RUNS)); sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.preprocessing import SplineTransformer

warnings.filterwarnings('ignore')
import run_full_v2_data23 as rf          # imports only (paths, locked loader, REM98/XGB/RF constants, components()); its main() is not run
ni = rf.ni

# ------------------------- frozen configuration (see PROTOCOL_novelty2.md) -------------------------
MODEL, ARM, SETTING, XGB_SEED = 'XGBoost', 'S6', 1, 20262019     # data 23: S6 (9/15) and setting 1 (15/15) = the most frequent Global choices of the locked Novelty 1 v2 full run
ALPHA_PI, INNER_K = 0.10, 5
K_NN, PCA_VAR, N_BINS = 5, 0.90, 5
DESCRIPTORS = ['pattern_piece_count', 'total_piece_area_cm2', 'total_piece_perimeter_cm', 'largest_piece_area_cm2',
               'smallest_piece_area_cm2', 'mean_piece_compactness', 'mean_piece_concavity', 'perimeter_to_area_ratio', 'fabric_width_cm']
MIN_DESCRIPTOR_STYLE_COVERAGE = 0.90
B_BIN, B_SMOOTH, BOOT_SEED = 4000, 1000, 2026
TARGET_COVERAGE, TOL_PP, GRID_M, MIN_STYLE_SHARE = 0.90, 3.0, 25, 0.10
LOCKED_FILES = []

parser = argparse.ArgumentParser()
parser.add_argument('--smoke', action='store_true')
ARGS = parser.parse_args()
SMOKE = ARGS.smoke
if SMOKE:
    B_BIN, B_SMOOTH = 40, 20
OUT = HERE / 'artifacts' / ('novelty2_smoke' if SMOKE else 'novelty2')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if not SMOKE:
    lock = json.loads((RUNS / 'novelty2_d23_lock.json').read_text())
    for rel, h in lock['sha256'].items():
        if sha(RUNS / rel) != h:
            raise SystemExit(f'LOCK VIOLATION: {rel} differs from the locked hash; the protocol/scripts must not change after locking.')
    if (OUT / 'COMPLETE').exists():
        raise SystemExit('Novelty 2 already ran once (COMPLETE marker present); the protocol forbids re-running.')
(OUT / 'folds').mkdir(parents=True, exist_ok=True)

# ------------------------- inputs (read-only) -------------------------
setup_t = time.time()
inp = ni.build_all()
assert not inp['errors'] and inp['report']['type_nonconformance_count'] == 0
import exploratory_runtime as transforms
meta, X, Y, eligible = inp['meta'], inp['X'], inp['y'], inp['eligible']
meta['source_sets'] = {a: [k for k in v if k not in rf.REM98] for a, v in meta['source_sets'].items()}      # 98 features, as in the locked full v2 run (V2)
assert len(meta['source_sets']['S7']) == 98
meta['history']['inherited06c']['models']['XGBoost'] = rf.XGB                                              # grids as in the locked full v2 run (V3)
meta['history']['inherited06c']['models']['RandomForest'] = rf.RF
n_lays = len(eligible)
style = eligible['ERP.style_id'].astype(str).to_numpy()
comp = np.asarray(rf.components(eligible)).astype(str)          # family components exactly as in the locked full v2 run
assert len(set(comp)) == 116
grids, fixed = meta['history']['inherited06c']['models'], meta['history']['inherited06c']['models_fixed_options']
feature_types = {k: meta['types'][k] for k in meta['candidates']}
FEATURES = meta['source_sets'][ARM]

# style vectors: mean of the style's markers (each marker once), outcome-free
markers = eligible.drop_duplicates('CAD.marker_run_uid').copy()
for d in DESCRIPTORS:
    markers[d] = pd.to_numeric(markers['CAD.' + d], errors='coerce')
SV = markers.groupby(markers['ERP.style_id'].astype(str))[DESCRIPTORS].mean()
all_desc = ['pattern_piece_count', 'distinct_piece_types', 'total_piece_area_cm2', 'total_piece_perimeter_cm', 'largest_piece_area_cm2',
            'smallest_piece_area_cm2', 'mean_piece_compactness', 'mean_piece_concavity', 'perimeter_to_area_ratio', 'piece_spacing_mm', 'fabric_width_cm']
tmp = markers.copy()
for d in all_desc:
    tmp[d] = pd.to_numeric(tmp['CAD.' + d], errors='coerce')
cover = tmp.groupby(tmp['ERP.style_id'].astype(str))[all_desc].mean().notna().mean()
usable = [d for d in all_desc if cover[d] >= MIN_DESCRIPTOR_STYLE_COVERAGE]
assert usable == DESCRIPTORS, f'descriptor availability rule gives {usable}, protocol froze {DESCRIPTORS}'
assert len(SV) == len(set(style))
SV = SV.loc[sorted(SV.index)]


def fit_predict(train, evaluation):
    task = {'model': MODEL, 'setting': SETTING, 'seed': XGB_SEED, 'features': FEATURES, 'train_indices': list(map(int, train)),
            'validation_indices': list(map(int, evaluation)), 'forbidden_indices': list(map(int, evaluation))}
    result, _ = transforms.fit_task(task, X, Y.loc[list(map(int, train))], inp['audit_view'], feature_types, grids, fixed, transforms, 512)
    return np.asarray(result['predictions'], dtype=float)


def inner_assignment(train_idx):
    """deterministic greedy balanced assignment of family components to INNER_K folds (largest first)"""
    counts = pd.Series(comp[train_idx]).value_counts()
    order = sorted(counts.index, key=lambda g: (-counts[g], g))
    loads, assign = [0] * INNER_K, {}
    for g in order:
        f = min(range(INNER_K), key=lambda k: (loads[k], k)); assign[g] = f; loads[f] += counts[g]
    return np.array([assign[g] for g in comp[train_idx]])


def novelty(train_styles, test_styles):
    T = SV.loc[train_styles].to_numpy(float); Q = SV.loc[test_styles].to_numpy(float)
    med = np.nanmedian(T, axis=0); T = np.where(np.isnan(T), med, T); Q = np.where(np.isnan(Q), med, Q)
    mu, sd = T.mean(0), T.std(0); sd[sd == 0] = 1.0
    Tz, Qz = (T - mu) / sd, (Q - mu) / sd
    pca = PCA().fit(Tz); k = max(2, int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), PCA_VAR) + 1))
    comps = pca.components_[:k]; Tp, Qp = (Tz - pca.mean_) @ comps.T, (Qz - pca.mean_) @ comps.T
    knn = np.median(np.sort(cdist(Qp, Tp), axis=1)[:, :K_NN], axis=1)
    mah = np.sqrt(MinCovDet(random_state=0).fit(Tp).mahalanobis(Qp))
    return knn, mah, k


# ------------------------- leave-one-family-component-out loop -------------------------
components_sorted = sorted(set(comp))
todo = components_sorted[:3] if SMOKE else components_sorted
t0 = time.time()
for n_done, c in enumerate(todo, 1):
    fpath = OUT / 'folds' / f"fold_{hashlib.md5(c.encode()).hexdigest()[:10]}.json"
    if fpath.exists():
        continue
    test = np.where(comp == c)[0]; train = np.where(comp != c)[0]
    inner = inner_assignment(train)
    oof = np.zeros(len(train))
    for k in range(INNER_K):
        oof[inner == k] = fit_predict(train[inner != k], train[inner == k])
    resid = np.sort(np.abs(oof - Y.loc[train].to_numpy()))
    rank = min(len(resid), math.ceil((len(resid) + 1) * (1 - ALPHA_PI)))
    q = float(resid[rank - 1])
    pred = fit_predict(train, test)
    test_styles = sorted(set(style[test])); train_styles = sorted(set(style[train]))
    knn, mah, kdim = novelty(train_styles, test_styles)
    nov = {s: (a, b) for s, a, b in zip(test_styles, knn, mah)}
    rec = {'component': c, 'q': q, 'pca_dims': kdim, 'train_styles': len(train_styles), 'test_styles': len(test_styles),
           'lays': [{'idx': int(i), 'style': style[i], 'pred': float(p), 'nov_knn': float(nov[style[i]][0]), 'nov_mah': float(nov[style[i]][1])}
                    for i, p in zip(test, pred)]}
    fpath.write_text(json.dumps(rec))
    print(f'fold {n_done}/{len(todo)} done ({time.time() - t0:.0f}s)', flush=True)

recs = []
for c in todo:
    d = json.loads((OUT / 'folds' / f'fold_{hashlib.md5(c.encode()).hexdigest()[:10]}.json').read_text())
    for r in d['lays']:
        recs.append(dict(idx=r['idx'], style=r['style'], component=c, pred=r['pred'], q=d['q'], nov_knn=r['nov_knn'], nov_mah=r['nov_mah'], pca_dims=d['pca_dims']))
lay = pd.DataFrame(recs).sort_values('idx').reset_index(drop=True)
lay['y'] = Y.loc[lay['idx']].to_numpy()
lay['abs_err'] = (lay['pred'] - lay['y']).abs(); lay['signed_err'] = lay['pred'] - lay['y']
lay['covered'] = ((lay['y'] >= lay['pred'] - lay['q']) & (lay['y'] <= lay['pred'] + lay['q'])).astype(float)
lay['width'] = 2 * lay['q']
assert lay['idx'].is_unique and (len(lay) == n_lays or SMOKE)
if SMOKE:
    assert np.isfinite(lay[['pred', 'q', 'nov_knn', 'nov_mah']].to_numpy()).all()
    print('SMOKE step 1 OK: real fits/intervals/novelty finite on', len(todo), 'folds | no performance numbers printed', flush=True)
    # step 2: exercise the whole analysis code on a SYNTHETIC lay table (random numbers, nothing real is analysed or reported)
    srng = np.random.default_rng(7)
    syn_style = pd.Series(style).astype(str); sty_nov = {s: float(v) for s, v in zip(sorted(set(style)), srng.gamma(2.0, 1.0, len(set(style))))}
    lay = pd.DataFrame({'idx': np.arange(n_lays), 'style': style, 'component': comp, 'y': Y.to_numpy()})
    lay['nov_knn'] = lay['style'].map(sty_nov); lay['nov_mah'] = lay['nov_knn'] * 1.3 + srng.normal(0, .2, n_lays); lay['q'] = 4.0; lay['pca_dims'] = 5
    lay['pred'] = lay['y'] + srng.normal(0, 1 + lay['nov_knn'].to_numpy() * 0.5)
    lay['abs_err'] = (lay['pred'] - lay['y']).abs(); lay['signed_err'] = lay['pred'] - lay['y']
    lay['covered'] = (lay['abs_err'] <= lay['q']).astype(float); lay['width'] = 2 * lay['q']
    components_sorted = sorted(set(comp))
lay.to_csv(OUT / 'lay_level.csv', index=False)

# style level
sg = lay.groupby('style')
S = pd.DataFrame({'component': sg['component'].first(), 'lays': sg.size(), 'nov_knn': sg['nov_knn'].first(), 'nov_mah': sg['nov_mah'].first(),
                  'sum_abs': sg['abs_err'].sum(), 'sum_signed': sg['signed_err'].sum(), 'sum_cov': sg['covered'].sum(), 'sum_width': sg['width'].sum()})
S['mae'] = S['sum_abs'] / S['lays']; S['coverage'] = S['sum_cov'] / S['lays']
styles_idx = S.index.to_numpy(); n_styles = len(S)
METRICS = ['lays', 'sum_abs', 'sum_signed', 'sum_cov', 'sum_width']
M = S[METRICS].to_numpy(float)


def stat(sums):  # sums: (..., 5)
    n = sums[..., 0]
    return {'mae': sums[..., 1] / n, 'signed': sums[..., 2] / n, 'coverage': sums[..., 3] / n, 'width': sums[..., 4] / n}


def p_two_sided(boot):
    B = len(boot)
    return min(1.0, 2 * (min(int((boot <= 0).sum()), int((boot >= 0).sum())) + 1) / (B + 1))


def bins_table(col):
    edges = np.quantile(S[col], np.linspace(0, 1, N_BINS + 1)[1:-1])
    b = np.searchsorted(edges, S[col].to_numpy(), side='right')
    rng = np.random.default_rng(BOOT_SEED)
    boots, rows = [], []
    for k in range(N_BINS):
        ids = np.where(b == k)[0]
        draws = rng.integers(0, len(ids), size=(B_BIN, len(ids)))
        bs = stat(M[ids][draws].sum(axis=1))
        boots.append(bs)
        pt = stat(M[ids].sum(axis=0))
        row = {'bin': k + 1, 'nov_min': float(S[col].to_numpy()[ids].min()), 'nov_max': float(S[col].to_numpy()[ids].max()), 'styles': int(len(ids)), 'lays': int(M[ids, 0].sum())}
        for name in ('mae', 'signed', 'coverage', 'width'):
            lo, hi = np.percentile(bs[name], [2.5, 97.5]); row[name] = float(pt[name]); row[name + '_lo'] = float(lo); row[name + '_hi'] = float(hi)
        rows.append(row)
    # family-component cluster bootstrap (sensitivity): resample whole components, bins fixed
    comps = sorted(S['component'].unique()); ci = {c: j for j, c in enumerate(comps)}; C = len(comps)
    CM = np.zeros((C, N_BINS, 5))
    for s_i in range(n_styles):
        CM[ci[S['component'].iloc[s_i]], b[s_i]] += M[s_i]
    draws = np.random.default_rng(BOOT_SEED + 1).integers(0, C, size=(B_BIN, C))
    W = np.zeros((B_BIN, C)); np.add.at(W, (np.arange(B_BIN)[:, None], draws), 1)
    cs = np.einsum('bc,ckm->bkm', W, CM)
    with np.errstate(invalid='ignore', divide='ignore'):
        cstat = stat(cs)
    for k in range(N_BINS):
        for name in ('mae', 'coverage'):
            lo, hi = np.nanpercentile(cstat[name][:, k], [2.5, 97.5]); rows[k][name + '_famboot_lo'] = float(lo); rows[k][name + '_famboot_hi'] = float(hi)
    top, bot = boots[-1], boots[0]
    contrasts = []
    for name, sign in (('mae', +1), ('coverage', -1)):
        diff = top[name] - bot[name]; pt = rows[-1][name] - rows[0][name]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        cd = cstat[name][:, -1] - cstat[name][:, 0]; clo, chi = np.nanpercentile(cd, [2.5, 97.5])
        contrasts.append({'measure': name, 'top_minus_bottom': float(pt), 'ci_lo': float(lo), 'ci_hi': float(hi), 'famboot_lo': float(clo), 'famboot_hi': float(chi),
                          'p_raw': p_two_sided(diff), 'expected_direction': 'positive' if sign > 0 else 'negative'})
    return pd.DataFrame(rows), pd.DataFrame(contrasts), b


bins_knn, contr_knn, bin_of_style = bins_table('nov_knn')
bins_mah, contr_mah, _ = bins_table('nov_mah')
# confirmatory Holm over H1 (MAE top-bottom > 0) and H2 (coverage top-bottom < 0), primary novelty only
ps = contr_knn['p_raw'].to_numpy(); order = np.argsort(ps); adj = np.empty(2); run = 0.0
for rank, j in enumerate(order):
    run = max(run, (2 - rank) * ps[j]); adj[j] = min(1.0, run)
contr_knn['p_holm2'] = adj
contr_knn['confirmed'] = [(a < 0.05) and ((d > 0) if e == 'positive' else (d < 0)) for a, d, e in zip(adj, contr_knn['top_minus_bottom'], contr_knn['expected_direction'])]
bins_knn.to_csv(OUT / 'bins_knn.csv', index=False); bins_mah.to_csv(OUT / 'bins_mahalanobis_sensitivity.csv', index=False)
contr_knn.to_csv(OUT / 'confirmatory_H1_H2.csv', index=False); contr_mah.to_csv(OUT / 'contrasts_mahalanobis_sensitivity.csv', index=False)

# overall coverage / MAE (style bootstrap)
rng = np.random.default_rng(BOOT_SEED + 2); dr = rng.integers(0, n_styles, size=(B_BIN, n_styles)); ov = stat(M.sum(axis=0)); ob = stat(M[dr].sum(axis=1))
overall = {k: {'point': float(ov[k]), 'lo': float(np.percentile(ob[k], 2.5)), 'hi': float(np.percentile(ob[k], 97.5))} for k in ov}

# Spearman (monotone association), style level
def spearman(x, y_):
    return float(np.corrcoef(rankdata(x), rankdata(y_))[0, 1])


sp = {}
xs = S['nov_knn'].to_numpy(); rng = np.random.default_rng(BOOT_SEED + 3)
for name, ycol in (('mae', 'mae'), ('coverage', 'coverage')):
    yv = S[ycol].to_numpy(); bs = []
    for _ in range(B_BIN):
        ii = rng.integers(0, n_styles, n_styles); bs.append(spearman(xs[ii], yv[ii]))
    sp[name] = {'rho': spearman(xs, yv), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5))}

# smoother (GAM substitute: cubic-spline basis + ridge / logistic), style-level weighted fits == lay-level fits
xs_all = S['nov_knn'].to_numpy(); nlay = S['lays'].to_numpy(float)
spl = SplineTransformer(n_knots=5, degree=3, knots='quantile', extrapolation='constant', include_bias=False).fit(xs_all.reshape(-1, 1))
Phi = spl.transform(xs_all.reshape(-1, 1))
grid = np.linspace(np.percentile(xs_all, 2), np.percentile(xs_all, 98), GRID_M); PhiG = spl.transform(grid.reshape(-1, 1))
perm_fold = np.random.default_rng(BOOT_SEED + 4).permutation(n_styles) % 5


def fit_err(w, alpha):  # target: style mean abs error, weight = n lays * multiplicity
    return Ridge(alpha=alpha).fit(Phi, S['mae'].to_numpy(), sample_weight=w)


def fit_cov(mult, C):  # style rows duplicated into covered / not covered with fractional weights
    ncov = S['sum_cov'].to_numpy() * mult; nmiss = (nlay - S['sum_cov'].to_numpy()) * mult
    Z = np.vstack([Phi, Phi]); yy = np.r_[np.ones(n_styles), np.zeros(n_styles)]; ww = np.r_[ncov, nmiss]
    return LogisticRegression(C=C, max_iter=3000).fit(Z, yy, sample_weight=np.maximum(ww, 1e-12))


alphas, Cs = [0.001, 0.01, 0.1, 1.0, 10.0], [0.1, 1.0, 10.0, 100.0]
cv_err = {a: np.mean([np.average((fit_err(nlay * (perm_fold != k), a).predict(Phi[perm_fold == k]) - S['mae'].to_numpy()[perm_fold == k]) ** 2, weights=nlay[perm_fold == k]) for k in range(5)]) for a in alphas}
alpha_best = min(cv_err, key=cv_err.get)


def cov_logloss(C):
    tot = 0.0
    for k in range(5):
        m = fit_cov((perm_fold != k).astype(float), C); p = np.clip(m.predict_proba(Phi[perm_fold == k])[:, 1], 1e-6, 1 - 1e-6)
        c = S['sum_cov'].to_numpy()[perm_fold == k]; nn = nlay[perm_fold == k]; tot += -(c * np.log(p) + (nn - c) * np.log(1 - p)).sum() / nn.sum()
    return tot


cv_cov = {C: cov_logloss(C) for C in Cs}; C_best = min(cv_cov, key=cv_cov.get)
err_pt = fit_err(nlay, alpha_best).predict(PhiG); cov_pt = fit_cov(np.ones(n_styles), C_best).predict_proba(PhiG)[:, 1]
rng = np.random.default_rng(BOOT_SEED + 5); E_b, C_b = np.zeros((B_SMOOTH, GRID_M)), np.zeros((B_SMOOTH, GRID_M))
for b_ in range(B_SMOOTH):
    mult = np.bincount(rng.integers(0, n_styles, n_styles), minlength=n_styles).astype(float)
    E_b[b_] = fit_err(nlay * mult, alpha_best).predict(PhiG); C_b[b_] = fit_cov(mult, C_best).predict_proba(PhiG)[:, 1]
lin = LinearRegression().fit(xs_all.reshape(-1, 1), S['mae'].to_numpy(), sample_weight=nlay); lin_pt = lin.predict(grid.reshape(-1, 1))
e_lo, e_hi = np.percentile(E_b, [2.5, 97.5], axis=0); c_lo, c_hi = np.percentile(C_b, [2.5, 97.5], axis=0)
# repeated 10-fold CV (style-level, weighted): linear vs spline
cv_lin, cv_spl = [], []
for rep in range(5):
    pf = np.random.default_rng(BOOT_SEED + 10 + rep).permutation(n_styles) % 10
    for k in range(10):
        tr, te = pf != k, pf == k
        l = LinearRegression().fit(xs_all[tr].reshape(-1, 1), S['mae'].to_numpy()[tr], sample_weight=nlay[tr]).predict(xs_all[te].reshape(-1, 1))
        s_ = Ridge(alpha=alpha_best).fit(Phi[tr], S['mae'].to_numpy()[tr], sample_weight=nlay[tr]).predict(Phi[te])
        cv_lin.append(np.average((l - S['mae'].to_numpy()[te]) ** 2, weights=nlay[te])); cv_spl.append(np.average((s_ - S['mae'].to_numpy()[te]) ** 2, weights=nlay[te]))
smooth = pd.DataFrame({'novelty_knn': grid, 'abs_error_smooth': err_pt, 'abs_error_lo': e_lo, 'abs_error_hi': e_hi, 'abs_error_linear': lin_pt,
                       'coverage_smooth': cov_pt, 'coverage_lo': c_lo, 'coverage_hi': c_hi, 'share_of_styles_at_or_above': [(xs_all >= g).mean() for g in grid]})
smooth.to_csv(OUT / 'smoother_curves.csv', index=False)
shape = {'hyper': {'ridge_alpha': alpha_best, 'logistic_C': C_best}, 'cv_rmse_linear': float(np.sqrt(np.mean(cv_lin))), 'cv_rmse_spline': float(np.sqrt(np.mean(cv_spl))),
         'error_curve_nondecreasing_share_of_bootstrap': float(np.mean((np.diff(E_b, axis=1) >= -1e-9).all(axis=1))),
         'coverage_curve_nonincreasing_share_of_bootstrap': float(np.mean((np.diff(C_b, axis=1) <= 1e-9).all(axis=1))),
         'point_error_curve_decreasing_steps': int((np.diff(err_pt) < 0).sum()), 'point_coverage_curve_increasing_steps': int((np.diff(cov_pt) > 0).sum()),
         'linear_inside_error_band_share_of_grid': float(((lin_pt >= e_lo) & (lin_pt <= e_hi)).mean())}

# warning boundary (pre-specified rule) + continuous risk score
def stable_boundary(unsafe):
    for j in range(GRID_M):
        if unsafe[j:].all() and (xs_all >= grid[j]).mean() >= MIN_STYLE_SHARE:
            return float(grid[j])
    return None


boundary = {'coverage_rule': f'upper 95% band of smoothed coverage < {TARGET_COVERAGE} for all novelty >= d*', 'error_rule': f'lower 95% band of smoothed |error| > {TOL_PP} pp for all novelty >= d*',
            'min_share_of_styles_beyond_d*': MIN_STYLE_SHARE, 'd_star_coverage': stable_boundary(c_hi < TARGET_COVERAGE), 'd_star_error': stable_boundary(e_lo > TOL_PP),
            'point_curve_first_cross_coverage_below_target': (float(grid[np.where(cov_pt < TARGET_COVERAGE)[0][0]]) if (cov_pt < TARGET_COVERAGE).any() else None),
            'point_curve_first_cross_error_above_tolerance': (float(grid[np.where(err_pt > TOL_PP)[0][0]]) if (err_pt > TOL_PP).any() else None)}
risk_err = Ridge(alpha=alpha_best).fit(Phi, S['mae'].to_numpy(), sample_weight=nlay).predict(Phi)
risk_cov = fit_cov(np.ones(n_styles), C_best).predict_proba(Phi)[:, 1]
S2 = S.drop(columns=['sum_abs', 'sum_signed', 'sum_cov', 'sum_width']).copy()
S2['novelty_knn_percentile'] = rankdata(S2['nov_knn']) / n_styles; S2['bin_knn'] = bin_of_style + 1
S2['risk_expected_abs_error_pp'] = risk_err; S2['risk_expected_coverage'] = risk_cov
S2.to_csv(OUT / 'style_level.csv')
(OUT / 'warning_boundary.json').write_text(json.dumps({'boundary': boundary, 'shape': shape, 'spearman_style_level': sp, 'overall': overall}, indent=1))

# report (simple tables; interpretation is written separately for the reader)
def f(v, d=2):
    return f'{v:.{d}f}'


L = ['# Novelty 2: Style novelty සහ prediction විශ්වාසනීයත්වය (data 23; EXPLORATORY, new dataset variant; Data 19/20/21 වගු සමඟ සංසන්දනය නොකරන්න)', '',
     f'Model: XGBoost (S6 = CAD+OPS, 98-feature set, setting 1 = {grids["XGBoost"][SETTING]}), leave-one-style-family-out (family components {len(components_sorted)}), novelty = training styles 5 ක median දුර (PCA space). '
     f'Interval = 90% cross-conformal (inner family-grouped OOF residuals). CI = style-grouped bootstrap ({B_BIN}).', '',
     '## A. Confirmatory (protocol එකේ කලින් නියම කළ)', '',
     f"සමස්ත: MAE {f(overall['mae']['point'])} pp [{f(overall['mae']['lo'])}, {f(overall['mae']['hi'])}], coverage {f(overall['coverage']['point'],3)} [{f(overall['coverage']['lo'],3)}, {f(overall['coverage']['hi'],3)}] (target 0.90), "
     f"මධ්‍යන්‍ය interval පළල {f(overall['width']['point'])} pp.", '',
     '### Novelty bin එකකට (quintile, styles අනුව)', '', '| Bin | Novelty පරාසය | Styles | Lays | MAE (pp) [95% CI] | Signed error (pred−actual) | Coverage [95% CI] | Interval පළල |', '|---|---|---:|---:|---|---:|---|---:|']
for _, r in bins_knn.iterrows():
    L.append(f"| {int(r['bin'])} | {f(r.nov_min)}–{f(r.nov_max)} | {int(r.styles)} | {int(r.lays)} | {f(r.mae)} [{f(r.mae_lo)}, {f(r.mae_hi)}] | {f(r.signed)} | {f(r.coverage,3)} [{f(r.coverage_lo,3)}, {f(r.coverage_hi,3)}] | {f(r.width)} |")
L += ['', '### H1, H2 (Holm, 2 hypotheses; bin 5 − bin 1)', '', '| | අගය | 95% CI | family-bootstrap CI | p raw | p Holm | තහවුරුද |', '|---|---:|---|---|---:|---:|:-:|']
for _, r in contr_knn.iterrows():
    nm = 'H1: MAE වැඩි වෙනවා' if r.measure == 'mae' else 'H2: coverage අඩු වෙනවා'
    L.append(f"| {nm} | {f(r.top_minus_bottom,3)} | [{f(r.ci_lo,3)}, {f(r.ci_hi,3)}] | [{f(r.famboot_lo,3)}, {f(r.famboot_hi,3)}] | {r.p_raw:.4f} | {r.p_holm2:.4f} | {'ඔව්' if r.confirmed else 'නෑ'} |")
L += ['', '## B. Exploratory', '', '### Mahalanobis (robust) novelty, bins', '', '| Bin | Styles | MAE [CI] | Coverage [CI] |', '|---|---:|---|---|']
for _, r in bins_mah.iterrows():
    L.append(f"| {int(r['bin'])} | {int(r.styles)} | {f(r.mae)} [{f(r.mae_lo)}, {f(r.mae_hi)}] | {f(r.coverage,3)} [{f(r.coverage_lo,3)}, {f(r.coverage_hi,3)}] |")
L += ['', '### Smoother (spline GAM substitute), Spearman, shape', '',
      f"Spearman (style level) novelty vs MAE: {f(sp['mae']['rho'],3)} [{f(sp['mae']['lo'],3)}, {f(sp['mae']['hi'],3)}]; vs coverage: {f(sp['coverage']['rho'],3)} [{f(sp['coverage']['lo'],3)}, {f(sp['coverage']['hi'],3)}].", '',
      '```', json.dumps(shape, indent=1), '```', '', '### Warning boundary (කලින් නියම කළ නීතිය)', '', '```', json.dumps(boundary, indent=1), '```', '',
      'Boundary එකක් (d*) නැත්නම්: continuous risk score පාවිච්චි කරන්න (`style_level.csv`: risk_expected_abs_error_pp, risk_expected_coverage). බලෙන් threshold එකක් හදලා නෑ.', '',
      '## C. සීමාවන්', '', f'- Styles {n_styles}ක්, family components {len(components_sorted)}ක්. Novelty පරාසය මේ styles වල විවිධත්වයෙන් සීමිතයි.',
      '- ස්වාධීන data නෑ: Data 23 හි CAD file එක Data 22 හා සමානයි; Data 21/22/23 එකම මූලයෙන්.', '- Style descriptors 11න් 9ක් පාවිච්චි කළා (availability rule: styles 90%ක්වත් අගයක් ඇති ඒවා පමණි).',
      '- Data 23: HIGH band waste අගයන් හිතාමතා වෙනස් කළ variant එකක්; MEDIUM band lays 222ක් generator හි HIGH band එකට අයිතියි. Novelty (CAD පමණක්) ඒකෙන් වෙනස් නොවේ, MAE/coverage බලපායි.',
      '- Interval පළල (conformal) novelty අනුව වෙනස් වෙන්නේ නෑ (fold එකකට q එකයි), ඒ නිසා coverage වෙනස්වීම = miscalibration.', '- Data සැබෑද තහවුරු නෑ, features factory-certified නෑ.']
(OUT / 'NOVELTY2_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
if SMOKE:
    print('SMOKE step 2 OK: analysis code ran end-to-end on synthetic data; files written only to the smoke folder; nothing printed from it')
    raise SystemExit(0)
manifest = {'locked_sha256': json.loads((RUNS / 'novelty2_d23_lock.json').read_text())['sha256'], 'folds': len(components_sorted), 'lays': int(len(lay)), 'styles': int(n_styles),
            'config': {'model': MODEL, 'arm': ARM, 'setting': SETTING, 'seed': XGB_SEED, 'alpha_pi': ALPHA_PI, 'inner_k': INNER_K, 'k_nn': K_NN, 'pca_var': PCA_VAR, 'bins': N_BINS,
                       'B_bin': B_BIN, 'B_smooth': B_SMOOTH, 'boot_seed': BOOT_SEED, 'tol_pp': TOL_PP, 'target_coverage': TARGET_COVERAGE, 'descriptors': DESCRIPTORS},
            'seconds': round(time.time() - setup_t)}
(OUT / 'run_manifest.json').write_text(json.dumps(manifest, indent=1))
(OUT / 'COMPLETE').write_text('complete')
print('\n'.join(L))
