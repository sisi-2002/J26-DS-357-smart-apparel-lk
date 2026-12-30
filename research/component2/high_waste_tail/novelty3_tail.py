"""Novelty 3: high-waste tail under-prediction reliability ("new grid").  Protocol: runs/PROTOCOL_novelty3.md (locked by SHA-256).

usage (repo root, embedded Python):
  python -B runs\\novelty3_tail.py --data new_data_21 --worker 0 --workers 2      (fold computation; start one process per worker)
  python -B runs\\novelty3_tail.py --data new_data_21 --analyze                    (after all folds exist: metrics, bootstrap, verdict, report)
  python -B runs\\novelty3_tail.py --data new_data_21 --smoke                      (1 real fold in a separate folder, prints NO performance numbers; plus synthetic test of the analysis code)

Nothing here changes a data file, research/, or any Novelty 1 / Novelty 2 file.  Test outcomes never select anything.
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
ARGS = parser.parse_args()
HERE = RUNS / ARGS.data
sys.path.insert(0, str(RUNS)); sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

warnings.filterwarnings('ignore')

# ------------------------- frozen configuration (PROTOCOL_novelty3.md) -------------------------
INNER_K, ALPHA_PI = 5, 0.10
XGB_FIXED = dict(n_estimators=200, learning_rate=0.05, subsample=1, colsample_bytree=1, tree_method='hist', device='cpu', random_state=20262019, n_jobs=2)
DEPTHS, MCWS = (3, 5, 7), (1, 5)
OWN = {'M0': (None,), 'M1': (0.5, 1.0, 2.0), 'M2': (2.0, 4.0)}
MODELS = ('M0', 'M1', 'M2')
PCTS = (85, 90, 95)
SELECTION_ANCHOR = 90
SEVERE_PP = 5.0
B_BOOT, BOOT_SEED = 2000, 2026
RULE_REL_FALL, RULE_COMMON_UB = 0.20, 0.25
CONFIGS = {m: [(d, w, o) for d in DEPTHS for w in MCWS for o in OWN[m]] for m in MODELS}
OUT = HERE / 'artifacts' / ('novelty3_newgrid_smoke' if ARGS.smoke else 'novelty3_newgrid')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def md(df):
    """plain GitHub markdown table without the optional 'tabulate' package"""
    cols = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for row in df.itertuples(index=False):
        lines.append('| ' + ' | '.join('' if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + ' |')
    return '\n'.join(lines)


def relevance(y, q50, qa):
    return np.clip((np.asarray(y, float) - q50) / max(qa - q50, 1e-9), 0.0, 1.0)


def dense_weights(y, alpha_grid):
    f = gaussian_kde(y)(y)
    fn = (f - f.min()) / (f.max() - f.min())
    out = {}
    for a in alpha_grid:
        w = np.maximum(1.0 - a * fn, 1e-6)
        out[a] = w / w.mean()
    return out


def asym_objective(c):
    """loss = 0.5 * c * r^2 when the prediction is below the truth (r = y - prediction > 0), 0.5 * r^2 otherwise: the loss weight on
    under-predicted residuals is c itself (protocol amendment, see PROTOCOL_novelty3.md)."""
    def obj(y_true, y_pred):
        r = y_true - y_pred
        under = r > 0
        grad = np.where(under, -c * r, -r)
        hess = np.where(under, c, 1.0)
        return grad, hess
    return obj


def conformal_q(oof_pred, y):
    resid = np.sort(np.abs(np.asarray(oof_pred) - np.asarray(y)))
    rank = min(len(resid), math.ceil((len(resid) + 1) * (1 - ALPHA_PI)))
    return float(resid[rank - 1])


# =============================================================================================
#                                         ANALYSIS
# =============================================================================================
def per_comp_sums(df, model, p):
    """per-component sufficient statistics for one model and tail percentile p"""
    thr = df[f'thr{p}'].to_numpy(); q50 = df['q50'].to_numpy()
    y = df['y'].to_numpy(); pred = df[f'pred_{model}'].to_numpy(); q = df[f'q_{model}'].to_numpy()
    e = pred - y; tail = y > thr
    phi = relevance_vec(y, q50, thr)
    cov = (y >= pred - q) & (y <= pred + q)
    cols = {'n_tail': tail.astype(float), 'sum_abs_tail': np.abs(e) * tail, 'sum_signed_tail': e * tail, 'n_under': ((pred < y) & tail).astype(float),
            'n_severe': (((y - pred) > SEVERE_PP) & tail).astype(float), 'n_cov_tail': (cov & tail).astype(float), 'sera': phi * e * e,
            'n_common': (~tail).astype(float), 'sum_abs_common': np.abs(e) * (~tail), 'n_all': np.ones(len(y)), 'sum_abs_all': np.abs(e)}
    g = pd.DataFrame(cols); g['comp'] = df['component'].to_numpy()
    return g.groupby('comp', sort=True).sum()


def relevance_vec(y, q50, qa):
    return np.clip((y - q50) / np.maximum(qa - q50, 1e-9), 0.0, 1.0)


def metrics_from_sums(s):
    """s: (..., 11) in the column order of per_comp_sums -> dict of metric arrays"""
    nt, sat, sst, nu, nsv, nct, sera, nc, sac, na, saa = [s[..., i] for i in range(11)]
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'tail_mae': sat / nt, 'tail_signed': sst / nt, 'under_rate': nu / nt, 'severe_under': nsv / nt, 'sera': sera,
                'tail_coverage': nct / nt, 'common_mae': sac / nc, 'overall_mae': saa / na, 'tail_n': nt}


SUM_COLS = ['n_tail', 'sum_abs_tail', 'sum_signed_tail', 'n_under', 'n_severe', 'n_cov_tail', 'sera', 'n_common', 'sum_abs_common', 'n_all', 'sum_abs_all']
METRIC_NAMES = ['tail_mae', 'tail_signed', 'under_rate', 'severe_under', 'sera', 'tail_coverage', 'common_mae', 'overall_mae']


def analyze(fold_dir, out_dir, Y, label):
    fold_dir, out_dir = Path(fold_dir), Path(out_dir)
    recs, fold_rows, chosen_rows = [], [], []
    files = sorted(fold_dir.glob('fold_*.json'))
    for fp in files:
        d = json.loads(fp.read_text())
        for k, i in enumerate(d['test_idx']):
            r = {'idx': i, 'component': d['component'], 'q50': d['q50'], 'thr85': d['thr']['85'], 'thr90': d['thr']['90'], 'thr95': d['thr']['95']}
            for m in MODELS:
                r[f'pred_{m}'] = d['pred'][m][k]; r[f'q_{m}'] = d['q'][m]
            recs.append(r)
        for m in MODELS:
            c = d['chosen'][m]
            chosen_rows.append({'component': d['component'], 'model': m, 'max_depth': c['depth'], 'min_child_weight': c['mcw'], 'own_param': c['own'], 'inner_sera': c['inner_sera'], 'conformal_q': d['q'][m]})
    lay = pd.DataFrame(recs).sort_values('idx').reset_index(drop=True)
    lay['y'] = Y.loc[lay['idx']].to_numpy()
    assert lay['idx'].is_unique
    lay.to_csv(out_dir / 'lay_level.csv', index=False)
    pd.DataFrame(chosen_rows).to_csv(out_dir / 'chosen_settings_per_fold.csv', index=False)
    comps = sorted(lay['component'].unique()); C = len(comps)
    # per-fold metrics
    pf = []
    pooled, boots = {}, {}
    rng = np.random.default_rng(BOOT_SEED)
    counts = rng.multinomial(C, np.full(C, 1.0 / C), size=B_BOOT).astype(float)    # B x C, shared by every model/threshold (paired)
    for p in PCTS:
        for m in MODELS:
            g = per_comp_sums(lay, m, p).reindex(comps).fillna(0.0)
            arr = g[SUM_COLS].to_numpy(float)
            for ci, c in enumerate(comps):
                mm = metrics_from_sums(arr[ci])
                pf.append({'component': c, 'model': m, 'tail_pct': p, **{k: float(v) for k, v in mm.items()}})
            pooled[(m, p)] = metrics_from_sums(arr.sum(axis=0))
            boots[(m, p)] = metrics_from_sums(counts @ arr)
    pd.DataFrame(pf).to_csv(out_dir / 'per_fold_metrics.csv', index=False)
    rows = []
    for p in PCTS:
        for m in MODELS:
            r = {'tail_pct': p, 'model': m}; r.update({k: float(v) for k, v in pooled[(m, p)].items()}); rows.append(r)
    pool_df = pd.DataFrame(rows); pool_df.to_csv(out_dir / 'pooled_metrics.csv', index=False)
    # paired differences vs M0
    drows, verdict = [], {}
    for p in PCTS:
        for m in ('M1', 'M2'):
            for k in METRIC_NAMES + ['under_rate_rel']:
                if k == 'under_rate_rel':
                    pt = (pooled[(m, p)]['under_rate'] - pooled[('M0', p)]['under_rate']) / pooled[('M0', p)]['under_rate']
                    bd = (boots[(m, p)]['under_rate'] - boots[('M0', p)]['under_rate']) / boots[('M0', p)]['under_rate']
                else:
                    pt = pooled[(m, p)][k] - pooled[('M0', p)][k]; bd = boots[(m, p)][k] - boots[('M0', p)][k]
                lo, hi, ub = np.nanpercentile(bd, [2.5, 97.5, 95])
                drows.append({'tail_pct': p, 'comparison': f'{m} - M0', 'metric': k, 'difference': float(pt), 'ci95_lo': float(lo), 'ci95_hi': float(hi), 'one_sided_95_upper': float(ub)})
    dd = pd.DataFrame(drows); dd.to_csv(out_dir / 'paired_differences.csv', index=False)
    for m in ('M1', 'M2'):
        g = lambda k: dd[(dd.tail_pct == 90) & (dd.comparison == f'{m} - M0') & (dd.metric == k)].iloc[0]
        rel, sera, com = g('under_rate_rel'), g('sera'), g('common_mae')
        c1 = bool(rel.difference <= -RULE_REL_FALL)
        c2 = bool(sera.ci95_hi < 0)
        c3 = bool(com.one_sided_95_upper <= RULE_COMMON_UB)
        verdict[m] = {'1_under_rate_relative_change': float(rel.difference), '1_pass': c1, '2_sera_diff': float(sera.difference), '2_sera_ci': [float(sera.ci95_lo), float(sera.ci95_hi)], '2_pass': c2,
                      '3_common_mae_increase_one_sided_95_upper': float(com.one_sided_95_upper), '3_pass': c3, 'MEETS_RULE': bool(c1 and c2 and c3)}
    (out_dir / 'verdict.json').write_text(json.dumps(verdict, indent=2))
    # tail counts per fold
    tc = pd.DataFrame(pf)[lambda x: x.model == 'M0'].pivot(index='component', columns='tail_pct', values='tail_n'); tc.columns = [f'tail_lays_p{c}' for c in tc.columns]
    tc['lays'] = lay.groupby('component').size(); tc.to_csv(out_dir / 'tail_cases_per_fold.csv')
    # run time
    starts = [float(x.read_text()) for x in fold_dir.glob('started_*.txt')]; ends = [float(x.read_text()) for x in fold_dir.glob('finished_*.txt')]
    busy = sum(json.loads(fp.read_text()).get('seconds', 0.0) for fp in files)
    runtime = {'wall_seconds': (max(ends) - min(starts)) if starts and ends else None, 'summed_fold_seconds': busy, 'folds': len(files)}
    (out_dir / 'runtime.json').write_text(json.dumps(runtime, indent=2))
    # report
    ch = pd.DataFrame(chosen_rows)
    L = [f'# Novelty 3 (high-waste tail under-prediction), "new grid", {label}', '', 'Protocol: runs/PROTOCOL_novelty3.md (SHA-256 in runs/novelty3_lock.json).  Exploratory; not factory-validated.', '',
         f'Held-out lays {len(lay)}, outer folds (family components) {C}.  Wall time {runtime["wall_seconds"]}s, summed fold time {busy:.0f}s.', '',
         '## Pooled metrics (all models, all thresholds)', '', md(pool_df.round(3)), '',
         '## Paired family-bootstrap differences vs M0 (B=2000)', '', md(dd.round(3)), '',
         '## Success-rule verdict (90th-percentile tail)', '', '```', json.dumps(verdict, indent=2), '```', '',
         '## Tail cases per fold', '', md(tc.reset_index()), '',
         '## Chosen settings per fold (counts)', '']
    for m in MODELS:
        L += [f'### {m}', '', md(ch[ch.model == m].fillna({'own_param': -1}).groupby(['max_depth', 'min_child_weight', 'own_param']).size().rename('folds').reset_index()), '']
    L += ['Per-fold chosen settings: chosen_settings_per_fold.csv; per-fold metrics: per_fold_metrics.csv.']
    (out_dir / 'NOVELTY3_REPORT.md').write_text('\n'.join(L), encoding='utf-8')
    return verdict, runtime


# =============================================================================================
#                          synthetic self test of the analysis code (smoke)
# =============================================================================================
def synthetic_selftest(tmp):
    tmp = Path(tmp); (tmp / 'folds').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3); idx0 = 0; ys = []
    for ci in range(12):
        n = int(rng.integers(30, 60)); y = rng.gamma(4, 5, n); ys.append(pd.Series(y, index=np.arange(idx0, idx0 + n)))
        pred = {m: (y + rng.normal(0, 2, n) - (0.5 if m == 'M0' else 0.0)).tolist() for m in MODELS}
        d = {'component': f'C{ci}', 'test_idx': list(range(idx0, idx0 + n)), 'q50': 20.0, 'thr': {'85': 28.0, '90': 31.0, '95': 36.0}, 'pred': pred, 'q': {m: 4.0 for m in MODELS},
             'chosen': {m: {'depth': 5, 'mcw': 1, 'own': (None if m == 'M0' else 1.0), 'inner_sera': 1.0} for m in MODELS}, 'seconds': 1.0}
        (tmp / 'folds' / f'fold_{ci:02d}.json').write_text(json.dumps(d)); idx0 += n
    (tmp / 'folds' / 'started_0.txt').write_text('0'); (tmp / 'folds' / 'finished_0.txt').write_text('10')
    verdict, runtime = analyze(tmp / 'folds', tmp, pd.concat(ys), 'SYNTHETIC SELF TEST')
    assert set(verdict) == {'M1', 'M2'}
    return True


# =============================================================================================
#                                       FOLD COMPUTATION
# =============================================================================================
def main_fold_run():
    lock = json.loads((RUNS / 'novelty3_lock.json').read_text())
    for rel, h in lock['sha256'].items():
        if sha(RUNS / rel) != h:
            raise SystemExit(f'LOCK VIOLATION: {rel} differs from the locked hash.')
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

    def fit_predict(xt, yt, xv, model, cfg, base, weights):
        depth, mcw, own = cfg
        params = dict(XGB_FIXED, max_depth=depth, min_child_weight=mcw, base_score=base)
        if model == 'M2':
            params['objective'] = asym_objective(own)
        est = XGBRegressor(**params)
        if model == 'M1':
            est.fit(xt, yt, sample_weight=weights[own])
        else:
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
        sera = {m: np.zeros(len(CONFIGS[m])) for m in MODELS}
        oof = {m: np.zeros((len(CONFIGS[m]), len(train))) for m in MODELS}
        for k in range(INNER_K):
            tr, va = train[inner != k], train[inner == k]
            xt, xv = design(tr, va)
            ytr, yva = y_all[tr], y_all[va]
            q50, q90 = np.quantile(ytr, 0.5), np.quantile(ytr, SELECTION_ANCHOR / 100)
            phi = relevance(yva, q50, q90)
            base = float(ytr.mean())
            wts = dense_weights(ytr, OWN['M1'])
            for m in MODELS:
                for j, cfg in enumerate(CONFIGS[m]):
                    pr = fit_predict(xt, ytr, xv, m, cfg, base, wts)
                    sera[m][j] += float((phi * (pr - yva) ** 2).sum())
                    oof[m][j][inner == k] = pr
        chosen, qd = {}, {}
        for m in MODELS:
            j = int(np.argmin(sera[m]))          # first minimum = first config in grid order
            depth, mcw, own = CONFIGS[m][j]
            chosen[m] = {'depth': depth, 'mcw': mcw, 'own': own, 'inner_sera': float(sera[m][j])}
            qd[m] = conformal_q(oof[m][j], ytr_all)
        xt, xv = design(train, test)
        base = float(ytr_all.mean()); wts = dense_weights(ytr_all, OWN['M1'])
        pred = {m: fit_predict(xt, ytr_all, xv, m, (chosen[m]['depth'], chosen[m]['mcw'], chosen[m]['own']), base, wts).tolist() for m in MODELS}
        thr = {str(p): float(np.quantile(ytr_all, p / 100)) for p in PCTS}
        rec = {'component': c, 'test_idx': [int(i) for i in test], 'q50': float(np.quantile(ytr_all, 0.5)), 'thr': thr, 'pred': pred, 'q': qd, 'chosen': chosen,
               'n_train': int(len(train)), 'n_test': int(len(test)), 'seconds': time.time() - t0}
        fpath.write_text(json.dumps(rec))
        print(f'worker {ARGS.worker}: fold {n_done}/{len(todo)} done ({time.time() - t_start:.0f}s)', flush=True)
    (OUT / 'folds' / f'finished_{ARGS.worker}.txt').write_text(str(time.time()))
    if ARGS.smoke:
        d = json.loads(next((OUT / 'folds').glob('fold_*.json')).read_text())
        assert all(np.isfinite(d['pred'][m]).all() for m in MODELS) and all(np.isfinite(list(d['q'].values())))
        assert set(d['chosen']) == set(MODELS)
        print('SMOKE step 1 OK: 1 real fold (all 183 fits), finite predictions/intervals | no performance numbers printed', flush=True)
        print('SMOKE step 2:', synthetic_selftest(OUT / 'synthetic_selftest'), '(analysis code on SYNTHETIC numbers only)')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if ARGS.analyze:
        lock = json.loads((RUNS / 'novelty3_lock.json').read_text())
        for rel, h in lock['sha256'].items():
            if sha(RUNS / rel) != h:
                raise SystemExit(f'LOCK VIOLATION: {rel} differs from the locked hash.')
        import newdata_inputs as ni
        ni.setup_paths(); inp = ni.build_all()
        v, r = analyze(OUT / 'folds', OUT, inp['y'], ARGS.data)
        print(json.dumps(v, indent=2)); print(json.dumps(r))
    else:
        main_fold_run()
