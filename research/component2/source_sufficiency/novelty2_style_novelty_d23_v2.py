"""Novelty 2 v2 (data 23): band-routing XGBoost-only Specialist = PRIMARY model under test; one fixed Global XGBoost = within-data-23 comparison.
Protocol: runs/PROTOCOL_data23_novelty2_v2.md (locked by hash).  EXPLORATORY, new dataset variant; not comparable to the Data 19/20/21 tables.

usage:  python -B runs\\novelty2_style_novelty_d23_v2.py              (the one real run; refuses to start if a locked file changed or the run is complete)
        python -B runs\\novelty2_style_novelty_d23_v2.py --smoke      (3 folds with real fits + the analysis on a SYNTHETIC table; separate folder; prints NO performance numbers)
        python -B runs\\novelty2_style_novelty_d23_v2.py --bandcheck  (outcome-free: band assignment vs the stored band labels of outer fold 1, repeat 0, of the full v2 run)

Nothing here changes a data file or any locked script/result.  The novelty distance never touches waste (target) values.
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

warnings.filterwarnings('ignore')
import run_full_v2_data23 as rf          # imports only (paths, locked loader, REM98/XGB/RF constants, components()); its main() is not run
ni = rf.ni

# ------------------------- frozen configuration (see PROTOCOL_data23_novelty2_v2.md) -------------------------
MODEL, XGB_SEED = 'XGBoost', 20262019
GLOBAL_ARM, GLOBAL_SETTING = 'S6', 1                                   # ONE fixed Global comparison model for all lays
BAND_ARMS = {'LOW': ('S2', 0), 'MEDIUM': ('S6', 0), 'HIGH': ('S7', 0)}  # Specialist: arm / setting per band (fixed)
BANDS = ('LOW', 'MEDIUM', 'HIGH')
ALPHA_PI, INNER_K, N_STRATA = 0.10, 5, 3
K_NN, PCA_VAR, N_BINS = 5, 0.90, 5
DESCRIPTORS = ['pattern_piece_count', 'total_piece_area_cm2', 'total_piece_perimeter_cm', 'largest_piece_area_cm2',
               'smallest_piece_area_cm2', 'mean_piece_compactness', 'mean_piece_concavity', 'perimeter_to_area_ratio', 'fabric_width_cm']
MIN_DESCRIPTOR_STYLE_COVERAGE = 0.90
AUG_NUM = ['ERP.order_quantity_pcs', 'ERP.primary_fabric_gsm', 'ERP.planned_consumption_yds_per_garment', 'ERP.size_count', 'ERP.primary_fabric_width_cm',
           'OPS.end_allowance_cm', 'OPS.planned_splice_count', 'OPS.approved_defect_allowance_pct']
B_BOOT, BOOT_SEED = 4000, 2026

parser = argparse.ArgumentParser()
parser.add_argument('--smoke', action='store_true')
parser.add_argument('--bandcheck', action='store_true')
ARGS = parser.parse_args()
SMOKE, BANDCHECK = ARGS.smoke, ARGS.bandcheck
if SMOKE:
    B_BOOT = 40
OUT = HERE / 'artifacts' / ('novelty2_v2_smoke' if SMOKE else 'novelty2_v2')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if not SMOKE and not BANDCHECK:
    lock = json.loads((RUNS / 'novelty2_d23_v2_lock.json').read_text())
    for rel, h in lock['sha256'].items():
        if sha(RUNS / rel) != h:
            raise SystemExit(f'LOCK VIOLATION: {rel} differs from the locked hash; the protocol/scripts must not change after locking.')
    if (OUT / 'COMPLETE').exists():
        raise SystemExit('Novelty 2 v2 already ran once (COMPLETE marker present); the protocol forbids re-running.')
if not BANDCHECK:
    (OUT / 'folds').mkdir(parents=True, exist_ok=True)

# ------------------------- inputs (read-only) -------------------------
setup_t = time.time()
inp = ni.build_all()
assert not inp['errors'] and inp['report']['type_nonconformance_count'] == 0
import exploratory_runtime as transforms
meta, X, Y, eligible, G, ELIG = inp['meta'], inp['X'], inp['y'], inp['eligible'], inp['G'], inp['audit_view']
meta['source_sets'] = {a: [k for k in v if k not in rf.REM98] for a, v in meta['source_sets'].items()}      # 98 features, as in the locked full v2 run
assert len(meta['source_sets']['S7']) == 98
meta['history']['inherited06c']['models']['XGBoost'] = rf.XGB                                              # grids as in the locked full v2 run
meta['history']['inherited06c']['models']['RandomForest'] = rf.RF
n_lays = len(eligible)
style = eligible['ERP.style_id'].astype(str).to_numpy()
comp = np.asarray(rf.components(eligible)).astype(str)          # family components exactly as in the locked full v2 run
assert len(set(comp)) == 116
comp_of_style = dict(zip(style, comp))
grids, fixed = meta['history']['inherited06c']['models'], meta['history']['inherited06c']['models_fixed_options']
feature_types = {k: meta['types'][k] for k in meta['candidates']}
FEATURES = meta['source_sets']


def assign_bands(train, test):
    """original 06H CAD-complexity model fitted on the TRAINING markers only (as in PrimaryEngine.evaluate_outer)"""
    tr, te = list(map(int, train)), list(map(int, test))
    cm = transforms.MarkerComplexity(tuple(tr), tuple(te), ELIG).fit(G.loc[tr])
    return cm.transform(G.loc[tr]).complexity_band.to_numpy(), cm.transform(G.loc[te]).complexity_band.to_numpy()


if BANDCHECK:
    d = json.load(open(HERE / 'artifacts' / 'full_v2_rep0' / 'outer_1.json'))
    test = list(map(int, d['test_indices'])); ts = set(test); train = [int(i) for i in X.index if int(i) not in ts]
    bb = assign_bands(train, test)[1]
    same = list(map(str, bb)) == list(map(str, d['bands']))
    print('band check (outcome-free): band labels of', len(test), 'held-out lays', 'IDENTICAL to the stored full v2 labels' if same else 'DIFFERENT from the stored full v2 labels')
    raise SystemExit(0 if same else 1)

# style vectors: mean of the style's markers (each marker once), outcome-free
markers = eligible.drop_duplicates('CAD.marker_run_uid').copy()
for dsc in DESCRIPTORS:
    markers[dsc] = pd.to_numeric(markers['CAD.' + dsc], errors='coerce')
SV = markers.groupby(markers['ERP.style_id'].astype(str))[DESCRIPTORS].mean()
all_desc = ['pattern_piece_count', 'distinct_piece_types', 'total_piece_area_cm2', 'total_piece_perimeter_cm', 'largest_piece_area_cm2',
            'smallest_piece_area_cm2', 'mean_piece_compactness', 'mean_piece_concavity', 'perimeter_to_area_ratio', 'piece_spacing_mm', 'fabric_width_cm']
tmp = markers.copy()
for dsc in all_desc:
    tmp[dsc] = pd.to_numeric(tmp['CAD.' + dsc], errors='coerce')
cover = tmp.groupby(tmp['ERP.style_id'].astype(str))[all_desc].mean().notna().mean()
usable = [dsc for dsc in all_desc if cover[dsc] >= MIN_DESCRIPTOR_STYLE_COVERAGE]
assert usable == DESCRIPTORS, f'descriptor availability rule gives {usable}, protocol froze {DESCRIPTORS}'
assert len(SV) == len(set(style))
styles_all = sorted(set(style))
SV = SV.loc[styles_all]
# S3 sensitivity style vector: CAD + ERP/OPS numeric descriptors (>= 90% style availability) + style-mode fabric composition one-hot (as aug_erp_ops in novelty2_robustness_analysis.py)
numdf = pd.DataFrame({c: pd.to_numeric(eligible[c], errors='coerce') for c in AUG_NUM}); numdf['style'] = style
cov_avail = numdf.groupby('style')[AUG_NUM].mean().notna().mean(); AUG_USED = [c for c in AUG_NUM if cov_avail[c] >= MIN_DESCRIPTOR_STYLE_COVERAGE]
comp_mode = eligible.groupby(eligible['ERP.style_id'].astype(str))['ERP.primary_fabric_composition'].agg(lambda s_: s_.mode().iloc[0] if s_.notna().any() else 'NA').loc[styles_all]
onehot = pd.get_dummies(comp_mode, prefix='fab', dtype=float)
SV_aug = pd.concat([SV, numdf.groupby('style')[AUG_USED].mean().loc[styles_all], onehot], axis=1); AUG_ONEHOT = list(onehot.columns)


def fit_predict(train, evaluation, features, setting):
    task = {'model': MODEL, 'setting': setting, 'seed': XGB_SEED, 'features': features, 'train_indices': list(map(int, train)),
            'validation_indices': list(map(int, evaluation)), 'forbidden_indices': list(map(int, evaluation))}
    result, _ = transforms.fit_task(task, X, Y.loc[list(map(int, train))], ELIG, feature_types, grids, fixed, transforms, 512)
    return np.asarray(result['predictions'], dtype=float)


def inner_assignment(train_idx):
    """deterministic greedy balanced assignment of family components to INNER_K folds (largest first)"""
    counts = pd.Series(comp[train_idx]).value_counts()
    order = sorted(counts.index, key=lambda g: (-counts[g], g))
    loads, assign = [0] * INNER_K, {}
    for g in order:
        f = min(range(INNER_K), key=lambda k: (loads[k], k)); assign[g] = f; loads[f] += counts[g]
    return np.array([assign[g] for g in comp[train_idx]])


def conformal_q(abs_resid):
    r = np.sort(np.asarray(abs_resid, float)); rank = min(len(r), math.ceil((len(r) + 1) * (1 - ALPHA_PI)))
    return float(r[rank - 1])


def novelty(train_styles, test_styles, with_mah=True):
    T = SV.loc[train_styles].to_numpy(float); Q = SV.loc[test_styles].to_numpy(float)
    med = np.nanmedian(T, axis=0); T = np.where(np.isnan(T), med, T); Q = np.where(np.isnan(Q), med, Q)
    mu, sd = T.mean(0), T.std(0); sd[sd == 0] = 1.0
    Tz, Qz = (T - mu) / sd, (Q - mu) / sd
    pca = PCA().fit(Tz); k = max(2, int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), PCA_VAR) + 1))
    comps = pca.components_[:k]; Tp, Qp = (Tz - pca.mean_) @ comps.T, (Qz - pca.mean_) @ comps.T
    knn = np.median(np.sort(cdist(Qp, Tp), axis=1)[:, :K_NN], axis=1)
    mah = np.sqrt(MinCovDet(random_state=0).fit(Tp).mahalanobis(Qp)) if with_mah else None
    return knn, mah, k


def novelty_aug(train_styles, test_styles):
    num = [c for c in SV_aug.columns if c not in AUG_ONEHOT]
    T = SV_aug.loc[train_styles, num].to_numpy(float); Q = SV_aug.loc[test_styles, num].to_numpy(float)
    med = np.nanmedian(T, axis=0); T = np.where(np.isnan(T), med, T); Q = np.where(np.isnan(Q), med, Q)
    mu, sd = T.mean(0), T.std(0); sd[sd == 0] = 1.0; Tz, Qz = (T - mu) / sd, (Q - mu) / sd
    Tz = np.hstack([Tz, SV_aug.loc[train_styles, AUG_ONEHOT].to_numpy(float)]); Qz = np.hstack([Qz, SV_aug.loc[test_styles, AUG_ONEHOT].to_numpy(float)])
    pca = PCA().fit(Tz); kd = max(2, int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), PCA_VAR) + 1)); cmp_ = pca.components_[:kd]
    Tp, Qp = (Tz - pca.mean_) @ cmp_.T, (Qz - pca.mean_) @ cmp_.T
    return np.median(np.sort(cdist(Qp, Tp), axis=1)[:, :K_NN], axis=1)


# ------------------------- leave-one-family-component-out loop -------------------------
components_sorted = sorted(set(comp))
todo = components_sorted[:3] if SMOKE else components_sorted
t0 = time.time()
for n_done, c in enumerate(todo, 1):
    fpath = OUT / 'folds' / f"fold_{hashlib.md5(c.encode()).hexdigest()[:10]}.json"
    if fpath.exists():
        continue
    test = np.where(comp == c)[0]; train = np.where(comp != c)[0]
    # (1) fixed Global comparison model (S6, setting 1), one q per fold
    inner = inner_assignment(train)
    oof = np.zeros(len(train))
    for k in range(INNER_K):
        oof[inner == k] = fit_predict(train[inner != k], train[inner == k], FEATURES[GLOBAL_ARM], GLOBAL_SETTING)
    q_g = conformal_q(np.abs(oof - Y.loc[train].to_numpy()))
    pred_g = fit_predict(train, test, FEATURES[GLOBAL_ARM], GLOBAL_SETTING)
    # (2) novelty of the held-out styles against the training styles (outcome-free)
    test_styles = sorted(set(style[test])); train_styles = sorted(set(style[train]))
    knn, mah, kdim = novelty(train_styles, test_styles); nov_aug = novelty_aug(train_styles, test_styles)
    nov = {s: (a, b, g) for s, a, b, g in zip(test_styles, knn, mah, nov_aug)}
    # (3) band-routing Specialist, everything inside the fold
    tb, bb = assign_bands(train, test)
    pred_s, q_s, q_a = pred_g.copy(), np.full(len(test), q_g), np.full(len(test), q_g)     # UNKNOWN-band lays keep the Global model and its interval
    stratum = np.full(len(test), -1)
    band_info = {}
    for b in BANDS:
        arm, setting = BAND_ARMS[b]; feats = FEATURES[arm]
        bt = train[tb == b]
        assert len(set(comp[bt])) >= INNER_K, f'band {b}: fewer than {INNER_K} family components in the training part of fold {c}'
        inner_b = inner_assignment(bt)
        oof_b = np.zeros(len(bt))
        for k in range(INNER_K):
            oof_b[inner_b == k] = fit_predict(bt[inner_b != k], bt[inner_b == k], feats, setting)
        resid_b = np.abs(oof_b - Y.loc[bt].to_numpy()); q_b = conformal_q(resid_b)
        # OOF novelty of every inner-held-out style against the outer-training styles of the other inner folds' components (no fit needed)
        fold_components = {k: set(comp[bt[inner_b == k]]) for k in range(INNER_K)}
        oof_nov = np.zeros(len(bt))
        for k in range(INNER_K):
            te_st = sorted(set(style[bt[inner_b == k]])); tr_st = [s_ for s_ in train_styles if comp_of_style[s_] not in fold_components[k]]
            m_ = dict(zip(te_st, novelty(tr_st, te_st, with_mah=False)[0]))
            for i in np.where(inner_b == k)[0]:
                oof_nov[i] = m_[style[bt[i]]]
        cuts = np.quantile(oof_nov, np.linspace(0, 1, N_STRATA + 1)[1:-1]); st_oof = np.searchsorted(cuts, oof_nov, side='right')
        q_strata = [conformal_q(resid_b[st_oof == s_]) for s_ in range(N_STRATA)]
        tm = np.where(bb == b)[0]
        if len(tm):
            pred_s[tm] = fit_predict(bt, test[tm], feats, setting); q_s[tm] = q_b
            st_test = np.searchsorted(cuts, np.array([nov[style[test[i]]][0] for i in tm]), side='right')
            q_a[tm] = [q_strata[s_] for s_ in st_test]; stratum[tm] = st_test
        band_info[b] = {'arm': arm, 'setting': setting, 'train_lays': int(len(bt)), 'q': q_b, 'q_strata': q_strata, 'test_lays': int(len(tm))}
    rec = {'component': c, 'q_global': q_g, 'pca_dims': kdim, 'train_styles': len(train_styles), 'test_styles': len(test_styles), 'bands': band_info,
           'lays': [{'idx': int(i), 'style': style[i], 'band': str(bb[j]), 'pred_s': float(pred_s[j]), 'q_s': float(q_s[j]), 'q_a': float(q_a[j]), 'stratum': int(stratum[j]),
                     'pred_g': float(pred_g[j]), 'q_g': q_g, 'nov_knn': float(nov[style[i]][0]), 'nov_mah': float(nov[style[i]][1]), 'nov_aug': float(nov[style[i]][2])}
                    for j, i in enumerate(test)]}
    fpath.write_text(json.dumps(rec))
    print(f'fold {n_done}/{len(todo)} done ({time.time() - t0:.0f}s)', flush=True)

recs = []
for c in todo:
    d = json.loads((OUT / 'folds' / f'fold_{hashlib.md5(c.encode()).hexdigest()[:10]}.json').read_text())
    for r in d['lays']:
        recs.append(dict(idx=r['idx'], style=r['style'], component=c, band=r['band'], pred_s=r['pred_s'], q_s=r['q_s'], q_a=r['q_a'], stratum=r['stratum'],
                         pred_g=r['pred_g'], q_g=r['q_g'], nov_knn=r['nov_knn'], nov_mah=r['nov_mah'], nov_aug=r['nov_aug']))
lay = pd.DataFrame(recs).sort_values('idx').reset_index(drop=True)
lay['y'] = Y.loc[lay['idx']].to_numpy()
assert lay['idx'].is_unique and (len(lay) == n_lays or SMOKE)
if SMOKE:
    assert np.isfinite(lay[['pred_s', 'q_s', 'q_a', 'pred_g', 'q_g', 'nov_knn', 'nov_mah', 'nov_aug']].to_numpy()).all()
    print('SMOKE step 1 OK: real fits / intervals / bands / novelty finite on', len(todo), 'folds | no performance numbers printed', flush=True)
    # step 2: exercise the whole analysis code on a SYNTHETIC lay table (random numbers; nothing real is analysed or reported)
    srng = np.random.default_rng(7)
    sty_nov = {s: float(v) for s, v in zip(sorted(set(style)), srng.gamma(2.0, 1.0, len(set(style))))}
    lay = pd.DataFrame({'idx': np.arange(n_lays), 'style': style, 'component': comp, 'y': Y.to_numpy()})
    lay['band'] = srng.choice(list(BANDS) + ['UNKNOWN'], size=n_lays, p=[.33, .33, .33, .01])
    lay['nov_knn'] = lay['style'].map(sty_nov); lay['nov_mah'] = lay['nov_knn'] * 1.3 + srng.normal(0, .2, n_lays); lay['nov_aug'] = lay['nov_knn'] * 0.8 + srng.normal(0, .3, n_lays)
    lay['q_s'] = 4.0; lay['q_a'] = 3.5 + lay['nov_knn'].to_numpy() * 0.4; lay['q_g'] = 4.5; lay['stratum'] = srng.integers(0, 3, n_lays)
    lay['pred_s'] = lay['y'] + srng.normal(0, 1 + lay['nov_knn'].to_numpy() * 0.5); lay['pred_g'] = lay['y'] + srng.normal(0, 1.4 + lay['nov_knn'].to_numpy() * 0.5)
for m in ('s', 'g'):
    lay['abs_' + m] = (lay['pred_' + m] - lay['y']).abs(); lay['sgn_' + m] = lay['pred_' + m] - lay['y']
    q = lay['q_' + m]; lay['cov_' + m] = ((lay['y'] >= lay['pred_' + m] - q) & (lay['y'] <= lay['pred_' + m] + q)).astype(float); lay['wid_' + m] = 2 * q
lay['abs_a'], lay['sgn_a'] = lay['abs_s'], lay['sgn_s']
lay['cov_a'] = ((lay['y'] >= lay['pred_s'] - lay['q_a']) & (lay['y'] <= lay['pred_s'] + lay['q_a'])).astype(float); lay['wid_a'] = 2 * lay['q_a']
lay.to_csv(OUT / 'lay_level.csv', index=False)

# ------------------------- style level tables and the component bootstrap -------------------------
sg = lay.groupby('style')
S = pd.DataFrame({'component': sg['component'].first(), 'lays': sg.size(), 'nov_knn': sg['nov_knn'].first(), 'nov_mah': sg['nov_mah'].first(), 'nov_aug': sg['nov_aug'].first()})
MS = {}
for m in ('s', 'g', 'a'):
    MS[m] = np.column_stack([S['lays'].to_numpy(float), sg['abs_' + m].sum().reindex(S.index).to_numpy(), sg['sgn_' + m].sum().reindex(S.index).to_numpy(),
                             sg['cov_' + m].sum().reindex(S.index).to_numpy(), sg['wid_' + m].sum().reindex(S.index).to_numpy()])
    S['mae_' + m] = MS[m][:, 1] / MS[m][:, 0]; S['cov_' + m] = MS[m][:, 3] / MS[m][:, 0]
n_styles = len(S); comps_used = sorted(S['component'].unique()); cpos = {c_: j for j, c_ in enumerate(comps_used)}; C = len(comps_used)
ci_of_style = np.array([cpos[c_] for c_ in S['component']])
_draws = np.random.default_rng(BOOT_SEED).integers(0, C, size=(B_BOOT, C))
W = np.zeros((B_BOOT, C)); np.add.at(W, (np.arange(B_BOOT)[:, None], _draws), 1)          # component multiplicities (whole components resampled)


def stat(sums):
    n = sums[..., 0]
    return {'mae': sums[..., 1] / n, 'signed': sums[..., 2] / n, 'coverage': sums[..., 3] / n, 'width': sums[..., 4] / n}


def p_two_sided(boot):
    boot = boot[np.isfinite(boot)]; B_ = len(boot)
    return min(1.0, 2 * (min(int((boot <= 0).sum()), int((boot >= 0).sum())) + 1) / (B_ + 1))


def bins_and_contrasts(ncol, mdl):
    x = S[ncol].to_numpy(float); edges = np.quantile(x, np.linspace(0, 1, N_BINS + 1)[1:-1]); b = np.searchsorted(edges, x, side='right')
    CM = np.zeros((C, N_BINS, 5)); np.add.at(CM, (ci_of_style, b), MS[mdl])
    with np.errstate(invalid='ignore', divide='ignore'):
        cst = stat(np.einsum('bc,ckm->bkm', W, CM)); pt = stat(CM.sum(0))
    rows = []
    for k in range(N_BINS):
        ids = np.where(b == k)[0]
        row = {'bin': k + 1, 'nov_min': float(x[ids].min()), 'nov_max': float(x[ids].max()), 'styles': int(len(ids)), 'lays': int(MS[mdl][ids, 0].sum())}
        for name in ('mae', 'signed', 'coverage', 'width'):
            lo, hi = np.nanpercentile(cst[name][:, k], [2.5, 97.5]); row[name] = float(pt[name][k]); row[name + '_lo'] = float(lo); row[name + '_hi'] = float(hi)
        rows.append(row)
    rng = np.random.default_rng(BOOT_SEED + 2); sb = {}
    for k in (0, N_BINS - 1):
        ids = np.where(b == k)[0]; dr = rng.integers(0, len(ids), size=(B_BOOT, len(ids))); sb[k] = stat(MS[mdl][ids][dr].sum(axis=1))
    contrasts = []
    for name, sign in (('mae', +1), ('coverage', -1)):
        diff = cst[name][:, -1] - cst[name][:, 0]; lo, hi = np.nanpercentile(diff, [2.5, 97.5]); sd = sb[N_BINS - 1][name] - sb[0][name]; slo, shi = np.percentile(sd, [2.5, 97.5])
        contrasts.append({'measure': name, 'bin5_minus_bin1': float(pt[name][-1] - pt[name][0]), 'ci_lo_component': float(lo), 'ci_hi_component': float(hi), 'p_raw_component': p_two_sided(diff),
                          'ci_lo_style_info_only': float(slo), 'ci_hi_style_info_only': float(shi), 'expected_direction': 'positive' if sign > 0 else 'negative'})
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def wcorr(x, y_, w):
    sw = w.sum(-1); xm = (w * x).sum(-1) / sw; ym = (w * y_).sum(-1) / sw; dx = x - xm[..., None]; dy = y_ - ym[..., None]
    return (w * dx * dy).sum(-1) / np.sqrt((w * dx * dx).sum(-1) * (w * dy * dy).sum(-1))


def wslope(x, y_, w):
    sw = w.sum(-1); xm = (w * x).sum(-1) / sw; ym = (w * y_).sum(-1) / sw; dx = x - xm[..., None]; dy = y_ - ym[..., None]
    return (w * dx * dy).sum(-1) / (w * dx * dx).sum(-1)


def continuous(ncol, mdl):
    x = S[ncol].to_numpy(float); rx = rankdata(x); Wst = W[:, ci_of_style]; n = S['lays'].to_numpy(float); rows = []
    for label, yv, kind in (('spearman_novelty_vs_style_MAE', S['mae_' + mdl].to_numpy(float), 'rho'), ('spearman_novelty_vs_style_coverage', S['cov_' + mdl].to_numpy(float), 'rho'),
                            ('lay_weighted_slope_of_style_MAE_on_novelty', S['mae_' + mdl].to_numpy(float), 'slope')):
        if kind == 'rho':
            ry = rankdata(yv); pt = float(wcorr(rx, ry, np.ones((1, n_styles)))[0]); bs = wcorr(rx, ry, Wst)
        else:
            pt = float(wslope(x, yv, n[None])[0]); bs = wslope(x, yv, Wst * n)
        bs = bs[np.isfinite(bs)]; lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({'analysis': label, 'estimate': pt, 'ci_lo_component': float(lo), 'ci_hi_component': float(hi), 'p_raw_component': p_two_sided(bs)})
    return pd.DataFrame(rows)


# primary: band-routing Specialist; Holm over H1 and H2
bins_s, contr_s = bins_and_contrasts('nov_knn', 's')
ps = contr_s['p_raw_component'].to_numpy(); order = np.argsort(ps); adj = np.empty(2); run = 0.0
for rank, j in enumerate(order):
    run = max(run, (2 - rank) * ps[j]); adj[j] = min(1.0, run)
contr_s['p_holm2'] = adj
contr_s['confirmed'] = [(a < 0.05) and ((d > 0) if e == 'positive' else (d < 0)) for a, d, e in zip(adj, contr_s['bin5_minus_bin1'], contr_s['expected_direction'])]
# within-Data-23 comparison: fixed Global model, same bins and bootstrap, NO Holm and NO "confirmed"
bins_g, contr_g = bins_and_contrasts('nov_knn', 'g')
# secondary (exploratory)
s1_s, s1_g = continuous('nov_knn', 's'), continuous('nov_knn', 'g')
bins_a, contr_a = bins_and_contrasts('nov_knn', 'a')                       # S2 novelty-adaptive interval (Specialist)
bins_s_aug, contr_s_aug = bins_and_contrasts('nov_aug', 's'); bins_g_aug, contr_g_aug = bins_and_contrasts('nov_aug', 'g')      # S3 sensitivity
s1_s_aug, s1_g_aug = continuous('nov_aug', 's'), continuous('nov_aug', 'g')
bins_s_mah, contr_s_mah = bins_and_contrasts('nov_mah', 's')               # robust-Mahalanobis novelty (sensitivity of the base protocol)
for nm, df in (('bins_primary_specialist', bins_s), ('H1_H2_primary_specialist', contr_s), ('bins_comparison_global', bins_g), ('contrasts_comparison_global_no_holm', contr_g),
               ('S1_continuous_specialist', s1_s), ('S1_continuous_global', s1_g), ('S2_adaptive_interval_bins_specialist', bins_a), ('S2_adaptive_interval_contrasts_specialist', contr_a),
               ('S3_aug_novelty_bins_specialist', bins_s_aug), ('S3_aug_novelty_contrasts_specialist', contr_s_aug), ('S3_aug_novelty_bins_global', bins_g_aug),
               ('S3_aug_novelty_contrasts_global', contr_g_aug), ('S3_aug_novelty_S1_specialist', s1_s_aug), ('S3_aug_novelty_S1_global', s1_g_aug),
               ('mahalanobis_bins_specialist', bins_s_mah), ('mahalanobis_contrasts_specialist', contr_s_mah)):
    df.to_csv(OUT / f'{nm}.csv', index=False)
S.to_csv(OUT / 'style_level.csv')


def overall(mdl):
    s_ = MS[mdl].sum(0); return stat(s_)


def f(v, d=2):
    return f'{v:.{d}f}'


def bins_md(df):
    L = ['| Bin | Novelty range | Styles | Lays | MAE (pp) [95% CI comp.] | Signed error | Coverage [95% CI comp.] | Mean width |', '|---|---|---:|---:|---|---:|---|---:|']
    for _, r in df.iterrows():
        L.append(f"| {int(r['bin'])} | {f(r.nov_min)}-{f(r.nov_max)} | {int(r.styles)} | {int(r.lays)} | {f(r.mae)} [{f(r.mae_lo)}, {f(r.mae_hi)}] | {f(r.signed)} | {f(r.coverage, 3)} [{f(r.coverage_lo, 3)}, {f(r.coverage_hi, 3)}] | {f(r.width)} |")
    return L


def contr_md(df, holm):
    hdr = '| Contrast (bin 5 - bin 1) | Estimate | 95% CI (components) | raw p (components) | 95% CI (styles, info only) |' + (' Holm p | Confirmed |' if holm else '')
    L = [hdr, '|---|---:|---|---:|---|' + ('---:|:-:|' if holm else '')]
    for _, r in df.iterrows():
        nm = 'H1: MAE' if r.measure == 'mae' else 'H2: coverage'
        row = f"| {nm} | {f(r.bin5_minus_bin1, 3)} | [{f(r.ci_lo_component, 3)}, {f(r.ci_hi_component, 3)}] | {r.p_raw_component:.4f} | [{f(r.ci_lo_style_info_only, 3)}, {f(r.ci_hi_style_info_only, 3)}] |"
        if holm:
            row += f" {r.p_holm2:.4f} | {'YES' if r.confirmed else 'no'} |"
        L.append(row)
    return L


def s1_md(df):
    L = ['| Analysis | Estimate | 95% CI (components) | raw p |', '|---|---:|---|---:|']
    for _, r in df.iterrows():
        L.append(f"| {r.analysis} | {f(r.estimate, 3)} | [{f(r.ci_lo_component, 3)}, {f(r.ci_hi_component, 3)}] | {r.p_raw_component:.4f} |")
    return L


os_, og_, oa_ = overall('s'), overall('g'), overall('a')
unk = int((lay['band'] == 'UNKNOWN').sum())
L = ['# Novelty 2 v2 on data 23: band-routing XGBoost-only Specialist (primary) and fixed Global comparison', '',
     'EXPLORATORY, new dataset variant; not comparable to the Data 19/20/21 tables. Development evidence only (not an independent hold-out, not factory data). The Specialist is the primary model by the researcher\'s post-hoc decision; '
     f'the Global model is ONE fixed model (S6, setting 1 = {grids["XGBoost"][GLOBAL_SETTING]}) and is a within-Data-23 comparison only (no Holm, no "confirmed").', '',
     f'Leave-one-family-component-out, {len(components_sorted)} folds, {n_styles} styles, {len(lay)} lays ({unk} UNKNOWN-band lays use the Global model). Novelty = median of the 5 smallest PCA-space distances (CAD descriptors). '
     f'CI and p: bootstrap over family components (B = {B_BOOT}).', '',
     '## A. PRIMARY: Specialist', '',
     f"Overall MAE {f(os_['mae'])} pp, coverage {f(os_['coverage'], 3)} (target 0.90), mean interval width {f(os_['width'])} pp.", ''] + bins_md(bins_s) + ['', '### H1, H2 (Holm over 2, alpha 0.05)', ''] + contr_md(contr_s, True) + \
    ['', '## B. Within-Data-23 comparison: fixed Global model (no Holm, no "confirmed")', '',
     f"Overall MAE {f(og_['mae'])} pp, coverage {f(og_['coverage'], 3)}, mean interval width {f(og_['width'])} pp.", ''] + bins_md(bins_g) + ['', '### Bin 5 - bin 1 (descriptive)', ''] + contr_md(contr_g, False) + \
    ['', '## C. SECONDARY (exploratory, no Holm)', '', '### S1 continuous novelty vs error: Specialist', ''] + s1_md(s1_s) + ['', '### S1: Global comparison', ''] + s1_md(s1_g) + \
    ['', '### S2 novelty-adaptive interval (Specialist): bins', f"Overall coverage {f(oa_['coverage'], 3)}, mean width {f(oa_['width'])} pp.", ''] + bins_md(bins_a) + ['', '### S2: bin 5 - bin 1 (adaptive interval)', ''] + contr_md(contr_a, False) + \
    ['', '### S3 novelty from CAD + ERP + OPS descriptors: Specialist bins', ''] + bins_md(bins_s_aug) + ['', '### S3: contrasts (Specialist)', ''] + contr_md(contr_s_aug, False) + \
    ['', '### S3: contrasts (Global comparison)', ''] + contr_md(contr_g_aug, False) + ['', '### S3: S1 (Specialist)', ''] + s1_md(s1_s_aug) + ['', '### S3: S1 (Global comparison)', ''] + s1_md(s1_g_aug) + \
    ['', '### Robust-Mahalanobis novelty (Specialist, sensitivity of the base protocol): contrasts', ''] + contr_md(contr_s_mah, False) + \
    ['', '## D. Limitations', '',
     '- One dataset variant (805 styles, 116 components), no independent data; Data 21/22/23 share one source; the CAD file equals Data 22.',
     '- The Specialist was made the primary model by the researcher\'s decision, after seeing the Data 23 Novelty 1 results (which also chose its arms), so this choice is post-hoc; the XGBoost-only version of the Specialist is itself post-hoc.',
     '- The arm/setting of each band model come from the Novelty 1 selections on the same data 23, so they carry a small optimistic bias for the Specialist; the Global comparison model is one fixed model (S6, setting 1) fixed by the researcher; it is not selected inside the folds.',
     '- 9 of 11 requested descriptors; CI from a bootstrap of 116 components; the design was changed after seeing Data 19-21 results; verbal factory confirmation only.']
(OUT / 'NOVELTY2_V2_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
if SMOKE:
    print('SMOKE step 2 OK: analysis code ran end-to-end on synthetic data; files written only to the smoke folder; nothing printed from it')
    raise SystemExit(0)
manifest = {'locked_sha256': json.loads((RUNS / 'novelty2_d23_v2_lock.json').read_text())['sha256'], 'folds': len(components_sorted), 'lays': int(len(lay)), 'styles': int(n_styles), 'unknown_band_lays': unk,
            'config': {'model': MODEL, 'global': [GLOBAL_ARM, GLOBAL_SETTING], 'band_arms': BAND_ARMS, 'seed': XGB_SEED, 'alpha_pi': ALPHA_PI, 'inner_k': INNER_K, 'n_strata': N_STRATA, 'k_nn': K_NN, 'pca_var': PCA_VAR,
                       'bins': N_BINS, 'B': B_BOOT, 'boot_seed': BOOT_SEED, 'descriptors': DESCRIPTORS, 'aug_numeric': AUG_USED, 'aug_onehot_columns': len(AUG_ONEHOT)},
            'seconds': round(time.time() - setup_t)}
(OUT / 'run_manifest.json').write_text(json.dumps(manifest, indent=1))
(OUT / 'COMPLETE').write_text('complete')
print('\n'.join(L))
