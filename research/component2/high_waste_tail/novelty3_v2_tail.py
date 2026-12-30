"""Novelty 3 v2 (development run on new_data_21): Method A (gated shift on M0) and Method B (risk flag from the conformal upper bound).
Protocol: runs/PROTOCOL_novelty3_v2.md (locked by SHA-256 in runs/novelty3_v2_lock.json).  v1 files are only READ, never written.

usage (repo root, embedded Python):
  python -B runs\\novelty3_v2_tail.py --data new_data_21 --worker 0 --workers 2     (fold computation)
  python -B runs\\novelty3_v2_tail.py --data new_data_21 --analyze                   (metrics, bootstrap, verdict, report)
  python -B runs\\novelty3_v2_tail.py --data new_data_21 --smoke                     (1 real fold into a separate folder; prints NO performance numbers)
  python -B runs\\novelty3_v2_tail.py --selftest                                     (analysis code on synthetic numbers only)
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
parser = argparse.ArgumentParser()
parser.add_argument('--data', default='new_data_21')
parser.add_argument('--worker', type=int, default=0)
parser.add_argument('--workers', type=int, default=1)
parser.add_argument('--analyze', action='store_true')
parser.add_argument('--smoke', action='store_true')
parser.add_argument('--selftest', action='store_true')
ARGS = parser.parse_args()
HERE = RUNS / ARGS.data
sys.path.insert(0, str(RUNS)); sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ------------------------- frozen configuration (PROTOCOL_novelty3_v2.md) -------------------------
INNER_K, ALPHA_PI = 5, 0.10
XGB_FIXED = dict(n_estimators=200, learning_rate=0.05, subsample=1, colsample_bytree=1, tree_method='hist', device='cpu', random_state=20262019, n_jobs=2)
DEPTHS, MCWS = (3, 5, 7), (1, 5)
CONFIGS_M0 = [(d, w, None) for d in DEPTHS for w in MCWS]
PCTS = (85, 90, 95)
SELECTION_ANCHOR = 90
SEVERE_PP = 5.0
B_BOOT, BOOT_SEED = 2000, 2026
GATE_Q = 0.75
DELTA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
DELTA_REL_FALL = 0.20
RULE_REL_FALL, RULE_COMMON_UB = 0.20, 0.25
LARGEST_FAMILY = 'FAM|KNIT_BALLOON_COAT'
NEG_INF = -1.0e9
OUT = HERE / 'artifacts' / ('novelty3_v2_smoke' if ARGS.smoke else 'novelty3_v2')
V1_OUT = HERE / 'artifacts' / 'novelty3_newgrid'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def md(df):
    cols = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for row in df.itertuples(index=False):
        lines.append('| ' + ' | '.join('' if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + ' |')
    return '\n'.join(lines)


def relevance(y, q50, qa):
    return np.clip((np.asarray(y, float) - q50) / max(qa - q50, 1e-9), 0.0, 1.0)


def relevance_vec(y, q50, qa):
    return np.clip((y - q50) / np.maximum(qa - q50, 1e-9), 0.0, 1.0)


def conformal_q(oof_pred, y):
    resid = np.sort(np.abs(np.asarray(oof_pred) - np.asarray(y)))
    rank = min(len(resid), math.ceil((len(resid) + 1) * (1 - ALPHA_PI)))
    return float(resid[rank - 1])


def adjust(pred, gate, delta):
    """Method A: rows whose predicted waste is >= the gate get + delta pp (predictions stay in [0, 100])"""
    pred = np.asarray(pred, float)
    return np.clip(pred + delta * (pred >= gate), 0.0, 100.0)


# =============================================================================================
#                                         ANALYSIS
# =============================================================================================
SUM_COLS = ['n_tail', 'sum_abs_tail', 'sum_signed_tail', 'n_under', 'n_severe', 'n_cov_tail', 'sera', 'n_common', 'sum_abs_common', 'n_all', 'sum_abs_all']
METRIC_NAMES = ['tail_mae', 'tail_signed', 'under_rate', 'severe_under', 'sera', 'tail_coverage', 'common_mae', 'overall_mae']
FLAG_COLS = ['n_tail', 'tail_int', 'tail_base', 'n_non', 'non_int', 'non_base']


def comp_sums(df, pred, p):
    thr = df[f'thr{p}'].to_numpy(); q50 = df['q50'].to_numpy(); y = df['y'].to_numpy(); q = df['q'].to_numpy()
    pred = np.asarray(pred, float)
    e = pred - y; tail = y > thr
    phi = relevance_vec(y, q50, thr)
    cov = (y >= pred - q) & (y <= pred + q)
    cols = {'n_tail': tail.astype(float), 'sum_abs_tail': np.abs(e) * tail, 'sum_signed_tail': e * tail, 'n_under': ((pred < y) & tail).astype(float),
            'n_severe': (((y - pred) > SEVERE_PP) & tail).astype(float), 'n_cov_tail': (cov & tail).astype(float), 'sera': phi * e * e,
            'n_common': (~tail).astype(float), 'sum_abs_common': np.abs(e) * (~tail), 'n_all': np.ones(len(y)), 'sum_abs_all': np.abs(e)}
    g = pd.DataFrame(cols); g['comp'] = df['component'].to_numpy()
    return g.groupby('comp', sort=True).sum()


def metrics_from_sums(s):
    nt, sat, sst, nu, nsv, nct, sera, nc, sac, na, saa = [s[..., i] for i in range(11)]
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'tail_mae': sat / nt, 'tail_signed': sst / nt, 'under_rate': nu / nt, 'severe_under': nsv / nt, 'sera': sera,
                'tail_coverage': nct / nt, 'common_mae': sac / nc, 'overall_mae': saa / na, 'tail_n': nt}


def flag_sums(df, p):
    thr = df[f'thr{p}'].to_numpy(); y = df['y'].to_numpy(); tail = y > thr
    fi = (df['pred_M0'].to_numpy() + df['q'].to_numpy()) >= thr           # interval flag: upper bound >= training p-th percentile of waste
    fb = df['pred_M0'].to_numpy() >= df[f'tau{p}'].to_numpy()             # point-prediction baseline flag
    cols = {'n_tail': tail.astype(float), 'tail_int': (fi & tail).astype(float), 'tail_base': (fb & tail).astype(float),
            'n_non': (~tail).astype(float), 'non_int': (fi & ~tail).astype(float), 'non_base': (fb & ~tail).astype(float)}
    g = pd.DataFrame(cols); g['comp'] = df['component'].to_numpy()
    return g.groupby('comp', sort=True).sum()


def flag_metrics(s):
    nt, ti, tb, nn, ni, nb = [s[..., i] for i in range(6)]
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'recall_interval': ti / nt, 'recall_baseline': tb / nt, 'far_interval': ni / nn, 'far_baseline': nb / nn}


def load_folds(fold_dir, Y):
    recs, fold_rows = [], []
    files = sorted(Path(fold_dir).glob('fold_*.json'))
    for fp in files:
        d = json.loads(fp.read_text())
        for k, i in enumerate(d['test_idx']):
            r = {'idx': i, 'component': d['component'], 'q50': d['q50'], 'q': d['q'], 'gate': d['gate'], 'pred_M0': d['pred_M0'][k]}
            for p in PCTS:
                r[f'thr{p}'] = d['thr'][str(p)]; r[f'delta{p}'] = d['delta'][str(p)]; r[f'tau{p}'] = d['tau'][str(p)]
            recs.append(r)
        row = {'component': d['component'], 'max_depth': d['chosen']['depth'], 'min_child_weight': d['chosen']['mcw'], 'inner_sera': d['chosen']['inner_sera'], 'gate': d['gate'], 'conformal_q': d['q'],
               'seconds': d.get('seconds', 0.0)}
        for p in PCTS:
            row[f'delta_p{p}'] = d['delta'][str(p)]; row[f'delta_hit_target_p{p}'] = d['delta_hit'][str(p)]
            row[f'train_rate0_p{p}'] = d['rate0'][str(p)]; row[f'train_rate_at_delta_p{p}'] = d['rate_adj'][str(p)]
        fold_rows.append(row)
    lay = pd.DataFrame(recs).sort_values('idx').reset_index(drop=True)
    lay['y'] = Y.loc[lay['idx']].to_numpy()
    assert lay['idx'].is_unique
    lay['pred_A'] = adjust(lay['pred_M0'], lay['gate'], lay['delta90'])
    for p in PCTS:
        lay[f'pred_A_p{p}'] = adjust(lay['pred_M0'], lay['gate'], lay[f'delta{p}'])
    return lay, pd.DataFrame(fold_rows), files


def analyze(fold_dir, out_dir, Y, label, v1_dir=None):
    out_dir = Path(out_dir)
    lay, folds, files = load_folds(fold_dir, Y)
    lay.to_csv(out_dir / 'lay_level.csv', index=False)
    folds.to_csv(out_dir / 'chosen_settings_and_delta_per_fold.csv', index=False)
    comps = sorted(lay['component'].unique()); C = len(comps)
    rng = np.random.default_rng(BOOT_SEED)
    counts = rng.multinomial(C, np.full(C, 1.0 / C), size=B_BOOT).astype(float)    # B x C, shared by every method/threshold (paired)
    arms = {'M0': lambda p: lay['pred_M0'], 'A': lambda p: lay['pred_A'], 'A_p': lambda p: lay[f'pred_A_p{p}']}
    pooled, boots, pf = {}, {}, []
    for p in PCTS:
        for a, fn in arms.items():
            g = comp_sums(lay, fn(p), p).reindex(comps).fillna(0.0); arr = g[SUM_COLS].to_numpy(float)
            for ci, c in enumerate(comps):
                pf.append({'component': c, 'method': a, 'tail_pct': p, **{k: float(v) for k, v in metrics_from_sums(arr[ci]).items()}})
            pooled[(a, p)] = metrics_from_sums(arr.sum(axis=0)); boots[(a, p)] = metrics_from_sums(counts @ arr)
    pd.DataFrame(pf).to_csv(out_dir / 'per_fold_metrics_A.csv', index=False)
    pool_df = pd.DataFrame([{'tail_pct': p, 'method': a, **{k: float(v) for k, v in pooled[(a, p)].items()}} for p in PCTS for a in arms])
    pool_df.to_csv(out_dir / 'pooled_metrics_A.csv', index=False)
    drows = []
    for p in PCTS:
        for a in ('A', 'A_p'):
            for k in METRIC_NAMES + ['under_rate_rel']:
                if k == 'under_rate_rel':
                    pt = (pooled[(a, p)]['under_rate'] - pooled[('M0', p)]['under_rate']) / pooled[('M0', p)]['under_rate']
                    bd = (boots[(a, p)]['under_rate'] - boots[('M0', p)]['under_rate']) / boots[('M0', p)]['under_rate']
                else:
                    pt = pooled[(a, p)][k] - pooled[('M0', p)][k]; bd = boots[(a, p)][k] - boots[('M0', p)][k]
                lo, hi, ub = np.nanpercentile(bd, [2.5, 97.5, 95])
                drows.append({'tail_pct': p, 'comparison': f'{a} - M0', 'metric': k, 'difference': float(pt), 'ci95_lo': float(lo), 'ci95_hi': float(hi), 'one_sided_95_upper': float(ub)})
    dd = pd.DataFrame(drows); dd.to_csv(out_dir / 'paired_differences_A.csv', index=False)
    g = lambda k: dd[(dd.tail_pct == 90) & (dd.comparison == 'A - M0') & (dd.metric == k)].iloc[0]
    rel, sera, com = g('under_rate_rel'), g('sera'), g('common_mae')
    c1 = bool(rel.difference <= -RULE_REL_FALL); c2 = bool(sera.ci95_hi < 0); c3 = bool(com.one_sided_95_upper <= RULE_COMMON_UB)
    verdict = {'A': {'1_under_rate_relative_change': float(rel.difference), '1_pass': c1, '2_sera_diff': float(sera.difference), '2_sera_ci': [float(sera.ci95_lo), float(sera.ci95_hi)], '2_pass': c2,
                     '3_common_mae_increase_one_sided_95_upper': float(com.one_sided_95_upper), '3_pass': c3, 'MEETS_RULE': bool(c1 and c2 and c3)}}
    # Method B
    brow, bdiff = [], []
    for p in PCTS:
        g2 = flag_sums(lay, p).reindex(comps).fillna(0.0); arr = g2[FLAG_COLS].to_numpy(float)
        pt = flag_metrics(arr.sum(axis=0)); bt = flag_metrics(counts @ arr)
        brow.append({'tail_pct': p, **{k: float(v) for k, v in pt.items()}, 'tail_n': float(arr[:, 0].sum()), 'nontail_n': float(arr[:, 3].sum())})
        for name, (x, y_) in {'recall (interval - baseline)': ('recall_interval', 'recall_baseline'), 'false-alarm (interval - baseline)': ('far_interval', 'far_baseline')}.items():
            d_pt = pt[x] - pt[y_]; d_bt = bt[x] - bt[y_]; lo, hi = np.nanpercentile(d_bt, [2.5, 97.5])
            bdiff.append({'tail_pct': p, 'metric': name, 'difference': float(d_pt), 'ci95_lo': float(lo), 'ci95_hi': float(hi)})
    bdf, bdd = pd.DataFrame(brow), pd.DataFrame(bdiff)
    bdf.to_csv(out_dir / 'pooled_flags_B.csv', index=False); bdd.to_csv(out_dir / 'paired_differences_B.csv', index=False)
    b90 = bdd[(bdd.tail_pct == 90) & (bdd.metric == 'recall (interval - baseline)')].iloc[0]
    verdict['B'] = {'recall_difference_p90': float(b90.difference), 'ci95': [float(b90.ci95_lo), float(b90.ci95_hi)], 'USEFUL': bool(b90.ci95_lo > 0)}
    verdict['B_by_threshold'] = {int(p): bool(bdd[(bdd.tail_pct == p) & (bdd.metric == 'recall (interval - baseline)')].iloc[0].ci95_lo > 0) for p in PCTS}
    (out_dir / 'verdict_v2.json').write_text(json.dumps(verdict, indent=2))
    # family breakdown (largest family vs others), point estimates
    lay['group'] = np.where(lay['component'] == LARGEST_FAMILY, 'largest family', 'all other families')
    fam = []
    for p in PCTS:
        for grp, sub in lay.groupby('group'):
            for a, col in (('M0', 'pred_M0'), ('A', 'pred_A')):
                s = comp_sums(sub, sub[col], p)[SUM_COLS].to_numpy(float).sum(axis=0); m = metrics_from_sums(s)
                fam.append({'tail_pct': p, 'group': grp, 'method': a, 'lays': len(sub), 'tail_n': float(m['tail_n']), **{k: float(m[k]) for k in ('tail_mae', 'tail_signed', 'under_rate', 'sera', 'common_mae', 'overall_mae')}})
            s = flag_sums(sub, p)[FLAG_COLS].to_numpy(float).sum(axis=0); fm = flag_metrics(s)
            fam.append({'tail_pct': p, 'group': grp, 'method': 'B flags', 'lays': len(sub), 'tail_n': float(s[0]), **{k: float(v) for k, v in fm.items()}})
    fam = pd.DataFrame(fam); fam.to_csv(out_dir / 'family_breakdown.csv', index=False)
    # tail counts, delta per fold
    tcnt = pd.DataFrame({f'tail_lays_p{p}': lay.assign(t=lay['y'] > lay[f'thr{p}']).groupby('component')['t'].sum() for p in PCTS}); tcnt['lays'] = lay.groupby('component').size()
    tcnt.to_csv(out_dir / 'tail_cases_per_fold.csv')
    starts = [float(x.read_text()) for x in Path(fold_dir).glob('started_*.txt')]; ends = [float(x.read_text()) for x in Path(fold_dir).glob('finished_*.txt')]
    runtime = {'wall_seconds': (max(ends) - min(starts)) if starts and ends else None, 'summed_fold_seconds': float(folds['seconds'].sum()), 'folds': len(files)}
    (out_dir / 'runtime.json').write_text(json.dumps(runtime, indent=2))
    # side by side with v1 and reproducibility check
    side, check = None, 'v1 outputs not available'
    if v1_dir is not None and (Path(v1_dir) / 'pooled_metrics.csv').exists():
        v1 = pd.read_csv(Path(v1_dir) / 'pooled_metrics.csv').rename(columns={'model': 'method', 'severe_under': 'severe_under', 'tail_n': 'tail_n'})
        v1['method'] = 'v1 ' + v1['method']
        v2 = pool_df[pool_df.method.isin(['M0', 'A'])].copy(); v2['method'] = 'v2 ' + v2['method']
        cols = ['tail_pct', 'method', 'tail_mae', 'tail_signed', 'under_rate', 'severe_under', 'sera', 'tail_coverage', 'common_mae', 'overall_mae', 'tail_n']
        side = pd.concat([v1[cols], v2[cols]]).sort_values(['tail_pct', 'method'], kind='stable').reset_index(drop=True)
        side.to_csv(out_dir / 'side_by_side_v1_v2.csv', index=False)
        l1 = pd.read_csv(Path(v1_dir) / 'lay_level.csv')[['idx', 'pred_M0']].rename(columns={'pred_M0': 'v1'})
        mm = lay[['idx', 'pred_M0']].merge(l1, on='idx')
        check = f'v2 M0 vs v1 M0 predictions on {len(mm)} lays: max |difference| = {float(np.abs(mm.pred_M0 - mm.v1).max()):.3g} pp'
    # report
    L = [f'# Novelty 3 v2 (Methods A and B), {label}', '',
         'Protocol: runs/PROTOCOL_novelty3_v2.md (SHA-256 in runs/novelty3_v2_lock.json).  **new_data_21 is the DEVELOPMENT dataset for v2** (the idea came from inspecting v1 results on it), so a pass on data 21 is NOT confirmatory.  Exploratory; not factory-validated.', '',
         f'Held-out lays {len(lay)}, outer folds (family components) {C}.  Wall time {runtime["wall_seconds"]}s, summed fold time {runtime["summed_fold_seconds"]:.0f}s.', '',
         f'Reproducibility check: {check}', '',
         '## Method A: success-rule verdict (90th-percentile tail)', '', '```', json.dumps(verdict['A'], indent=2), '```', '',
         '## Method B: usefulness verdict (tail recall, interval flag vs point-prediction baseline at equal false-alarm rate)', '', '```', json.dumps({'B': verdict['B'], 'B_by_threshold': verdict['B_by_threshold']}, indent=2), '```', '',
         '## Method A: pooled metrics (M0; A = gated shift with delta chosen at the 90th percentile; A_p = delta chosen for each threshold)', '', md(pool_df.round(3)), '',
         '## Method A: paired family-bootstrap differences vs M0 (B=2000)', '', md(dd.round(3)), '',
         '## Method B: pooled recall and false-alarm rate', '', md(bdf.round(3)), '',
         '## Method B: paired differences (interval flag minus point-prediction baseline)', '', md(bdd.round(3)), '',
         f'## Largest family ({LARGEST_FAMILY}) versus all other families (point estimates, no CI)', '', md(fam.round(3)), '']
    if side is not None:
        L += ['## Side by side with v1 (M0, M1, M2 from the existing v1 results; v2 M0 and A)', '', md(side.round(3)), '']
    L += ['## Chosen delta and settings per fold', '', md(folds.round(3)), '', '## Tail cases per fold', '', md(tcnt.reset_index()), '',
          'Limitations: see section 8 of the protocol.  All outcomes reported regardless of direction.']
    (out_dir / 'NOVELTY3_V2_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
    return verdict, runtime


# =============================================================================================
#                          synthetic self test of the analysis code
# =============================================================================================
def synthetic_selftest(tmp):
    tmp = Path(tmp); (tmp / 'folds').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3); idx0 = 0; ys = []
    for ci in range(12):
        n = int(rng.integers(30, 60)); y = rng.gamma(4, 5, n); ys.append(pd.Series(y, index=np.arange(idx0, idx0 + n)))
        pred = np.clip(y + rng.normal(0, 2, n) - 0.5, 0, 100)
        d = {'component': LARGEST_FAMILY if ci == 0 else f'C{ci}', 'test_idx': list(range(idx0, idx0 + n)), 'q50': 20.0, 'thr': {'85': 28.0, '90': 31.0, '95': 36.0}, 'pred_M0': pred.tolist(), 'q': 4.0,
             'chosen': {'depth': 5, 'mcw': 1, 'inner_sera': 1.0}, 'gate': 25.0, 'delta': {'85': 0.5, '90': 0.75, '95': 1.0}, 'delta_hit': {'85': True, '90': True, '95': False},
             'rate0': {'85': 0.7, '90': 0.7, '95': 0.7}, 'rate_adj': {'85': 0.5, '90': 0.5, '95': 0.5}, 'tau': {'85': 24.0, '90': 27.0, '95': 32.0}, 'seconds': 1.0}
        (tmp / 'folds' / f'fold_{ci:02d}.json').write_text(json.dumps(d)); idx0 += n
    (tmp / 'folds' / 'started_0.txt').write_text('0'); (tmp / 'folds' / 'finished_0.txt').write_text('10')
    verdict, runtime = analyze(tmp / 'folds', tmp, pd.concat(ys), 'SYNTHETIC SELF TEST')
    assert set(verdict) == {'A', 'B', 'B_by_threshold'}
    return True


# =============================================================================================
#                                       FOLD COMPUTATION
# =============================================================================================
def main_fold_run():
    lock = json.loads((RUNS / 'novelty3_v2_lock.json').read_text())
    for rel, h in lock['sha256'].items():
        if sha(RUNS / rel) != h:
            raise SystemExit(f'LOCK VIOLATION: {rel} differs from the locked hash.')
    v1lock = json.loads((RUNS / 'novelty3_lock.json').read_text())
    for rel, h in v1lock['sha256'].items():
        if sha(RUNS / rel) != h:
            raise SystemExit(f'V1 FILE CHANGED: {rel}')
    import newdata_inputs as ni
    import family_groups as fg
    ni.setup_paths()
    inp = ni.build_all()
    assert not inp['errors'] and inp['report']['type_nonconformance_count'] == 0
    import exploratory_runtime as transforms
    from scipy.sparse import csr_matrix
    from threadpoolctl import threadpool_limits
    from xgboost import XGBRegressor
    meta, X, Y, eligible, audit = inp['meta'], inp['X'], inp['y'], inp['eligible'], inp['audit_view']
    style = eligible['ERP.style_id'].astype(str).to_numpy()
    comp_of_style = fg.components(style, eligible['ERP.style_family'].astype(str).to_numpy())
    comp = np.array([comp_of_style[s] for s in style])
    columns = tuple(meta['source_sets']['S7'])
    ftypes = {k: meta['types'][k] for k in meta['candidates']}
    numeric = tuple(k for k in columns if ftypes[k] in ('number', 'integer'))
    y_all = Y.to_numpy(float)
    (OUT / 'folds').mkdir(parents=True, exist_ok=True)
    (OUT / 'folds' / f'started_{ARGS.worker}.txt').write_text(str(time.time()))

    def design(train, evaluation):
        p = transforms.ExploratoryPreprocessor(columns, numeric, 'XGBoost', tuple(map(int, train)), tuple(map(int, evaluation)), audit)
        with threadpool_limits(limits=2):
            xt = p.fit_transform(X.loc[list(map(int, train)), list(columns)])
            xv = p.transform(X.loc[list(map(int, evaluation)), list(columns)])
        return csr_matrix(xt.astype(np.float32)), csr_matrix(xv.astype(np.float32))

    def fit_predict(xt, yt, xv, cfg, base):
        depth, mcw, _ = cfg
        est = XGBRegressor(**dict(XGB_FIXED, max_depth=depth, min_child_weight=mcw, base_score=base))
        est.fit(xt, yt)
        return np.clip(est.predict(xv), 0, 100)

    def inner_assignment(train_idx):
        counts = pd.Series(comp[train_idx]).value_counts()
        order = sorted(counts.index, key=lambda g: (-counts[g], g))
        loads, assign = [0] * INNER_K, {}
        for g in order:
            f = min(range(INNER_K), key=lambda k: (loads[k], k)); assign[g] = f; loads[f] += counts[g]
        return np.array([assign[g] for g in comp[train_idx]])

    components_sorted = sorted(set(comp))
    todo_all = components_sorted[:1] if ARGS.smoke else components_sorted
    todo = todo_all[ARGS.worker::ARGS.workers]
    t_start = time.time()
    for n_done, c in enumerate(todo, 1):
        fpath = OUT / 'folds' / f"fold_{hashlib.md5(c.encode()).hexdigest()[:10]}.json"
        if fpath.exists():
            continue
        t0 = time.time()
        test = np.where(comp == c)[0]; train = np.where(comp != c)[0]
        inner = inner_assignment(train)
        ytr_all = y_all[train]
        sera = np.zeros(len(CONFIGS_M0)); oof = np.zeros((len(CONFIGS_M0), len(train)))
        for k in range(INNER_K):
            tr, va = train[inner != k], train[inner == k]
            xt, xv = design(tr, va)
            ytr, yva = y_all[tr], y_all[va]
            q50, q90 = np.quantile(ytr, 0.5), np.quantile(ytr, SELECTION_ANCHOR / 100)
            phi = relevance(yva, q50, q90)
            base = float(ytr.mean())
            for j, cfg in enumerate(CONFIGS_M0):
                pr = fit_predict(xt, ytr, xv, cfg, base)
                sera[j] += float((phi * (pr - yva) ** 2).sum()); oof[j][inner == k] = pr
        j = int(np.argmin(sera)); depth, mcw, _ = CONFIGS_M0[j]; oof_best = oof[j]
        q = conformal_q(oof_best, ytr_all)
        xt, xv = design(train, test)
        pred = fit_predict(xt, ytr_all, xv, CONFIGS_M0[j], float(ytr_all.mean()))
        gate = float(np.quantile(oof_best, GATE_Q))
        thr = {str(p): float(np.quantile(ytr_all, p / 100)) for p in PCTS}
        delta, hit, rate0, rate_adj, tau = {}, {}, {}, {}, {}
        for p in PCTS:
            t = thr[str(p)]; tail = ytr_all > t

            def rate(d):
                a = adjust(oof_best, gate, d)
                return float((a[tail] < ytr_all[tail]).mean()) if tail.any() else float('nan')
            r0 = rate(0.0); rate0[str(p)] = r0
            pick, ok = DELTA_GRID[-1], False
            for d in DELTA_GRID:
                if rate(d) <= (1.0 - DELTA_REL_FALL) * r0 + 1e-12:
                    pick, ok = d, True; break
            delta[str(p)] = float(pick); hit[str(p)] = bool(ok); rate_adj[str(p)] = rate(pick)
            # Method B baseline threshold from inner out-of-fold data: smallest point-prediction cut-off whose false-alarm rate does not exceed the interval flag's
            non = ~tail; vals = np.sort(oof_best[non])[::-1]
            far_int = float(((oof_best + q) >= t)[non].mean())
            K = int(math.floor(far_int * non.sum() + 1e-9))
            tau[str(p)] = NEG_INF if K >= len(vals) else float(np.nextafter(vals[K], np.inf))
        rec = {'component': c, 'test_idx': [int(i) for i in test], 'q50': float(np.quantile(ytr_all, 0.5)), 'thr': thr, 'pred_M0': pred.tolist(), 'q': q,
               'chosen': {'depth': depth, 'mcw': mcw, 'inner_sera': float(sera[j])}, 'gate': gate, 'delta': delta, 'delta_hit': hit, 'rate0': rate0, 'rate_adj': rate_adj, 'tau': tau,
               'n_train': int(len(train)), 'n_test': int(len(test)), 'seconds': time.time() - t0}
        fpath.write_text(json.dumps(rec))
        print(f'worker {ARGS.worker}: fold {n_done}/{len(todo)} done ({time.time() - t_start:.0f}s)', flush=True)
    (OUT / 'folds' / f'finished_{ARGS.worker}.txt').write_text(str(time.time()))
    if ARGS.smoke:
        d = json.loads(next((OUT / 'folds').glob('fold_*.json')).read_text())
        assert np.isfinite(d['pred_M0']).all() and np.isfinite(d['q']) and np.isfinite(d['gate'])
        assert set(d['delta']) == {'85', '90', '95'} and all(v in DELTA_GRID for v in d['delta'].values())
        print('SMOKE step 1 OK: 1 real fold (31 fits), finite predictions/interval/gate, delta on the grid | no performance numbers printed', flush=True)
        print('SMOKE step 2:', synthetic_selftest(OUT / 'synthetic_selftest'), '(analysis code on SYNTHETIC numbers only)')


if __name__ == '__main__':
    if ARGS.selftest:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            print('SELFTEST (synthetic numbers only):', synthetic_selftest(td))
        raise SystemExit(0)
    OUT.mkdir(parents=True, exist_ok=True)
    if ARGS.analyze:
        lock = json.loads((RUNS / 'novelty3_v2_lock.json').read_text())
        for rel, h in lock['sha256'].items():
            if sha(RUNS / rel) != h:
                raise SystemExit(f'LOCK VIOLATION: {rel} differs from the locked hash.')
        import newdata_inputs as ni
        ni.setup_paths(); inp = ni.build_all()
        v, r = analyze(OUT / 'folds', OUT, inp['y'], ARGS.data, V1_OUT)
        print(json.dumps(v, indent=2)); print(json.dumps(r))
    else:
        main_fold_run()
