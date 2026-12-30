"""Information package for new data 15 (read-only: no data file changed, nothing re-tuned, no model refit).

Writes runs/new_data_15/artifacts/analysis/info_package/ :
  feature_lists.csv, source_set_lists.md, column_gate_all_sources.csv,
  oof_predictions_xgboost_data15.csv, permutation_importance_S7_by_band.csv / .md
Permutation importance re-uses the STORED outer-fold S7 XGBoost models (model.joblib) on their own held-out lays.
"""
import sys, json, glob
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import newdata_inputs as ni
ni.setup_paths()
import joblib
from scipy.sparse import csr_matrix
import preprocessing_complexity as strict
import exploratory_safety as safety

OUT = HERE / 'artifacts' / 'analysis' / 'info_package'; OUT.mkdir(parents=True, exist_ok=True)
R = HERE / 'artifacts' / 'primary_v1'
inp = ni.build_all(); meta, rows, X, G, y = inp['meta'], inp['rows'], inp['X'], inp['G'], inp['y']
frames = ni.read_workbooks(); master, _ = ni.join_master(frames); eligible, _ = ni.prepare_cohort(master)
names, S, types = meta['candidates'], meta['source_sets'], meta['types']
reg = {r['master_column']: r for r in meta['registry']}; eng = {r['feature']: r for r in meta['engineered']}
confirmed = set(getattr(safety, 'CONFIRMED', []))
ARMS = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']

# ---------------------------------------------------------------- 1. feature lists
fl = []
for n in names:
    r = reg.get(n, {}); e = eng.get(n)
    fl.append(dict(feature=n, source=n.split('.')[0], type=types.get(n), kind='engineered' if e else 'direct',
                   engineered_formula=(e['historical_formula'] if e else ''), engineered_inputs=(e['inputs'] if e else ''),
                   **{a: (n in S[a]) for a in ARMS},
                   registry_classification=r.get('classification', 'ENGINEERED' if e else ''), approved_predictor=r.get('approved_predictor', ''),
                   availability_timing=r.get('availability_timing', e['availability'] if e else ''),
                   timing_evidence='USER_CONFIRMED_PRECUT' if n in confirmed else 'NOT_FACTORY_CERTIFIED'))
pd.DataFrame(fl).to_csv(OUT / 'feature_lists.csv', index=False)
lines = ['# Source-set membership (new data 15; same 120-feature list for every data version)', '',
         'S1=ERP, S2=CAD, S3=OPS, S4=ERP+CAD, S5=ERP+OPS, S6=CAD+OPS, S7=ERP+CAD+OPS. CAD is always acquired for complexity bands (band is NOT a model input).', '']
for a in ARMS: lines.append(f'- {a}: {len(S[a])} features')
def block(title, cols):
    return ['', f'## {title} ({len(cols)})', ''] + [f'- {c} [{types.get(c)}]' + (' (engineered)' if c in eng else '') for c in cols]
lines += block('S2 = CAD set', S['S2']) + block('S1 = ERP set', S['S1']) + block('S3 = OPS set', S['S3'])
lines += block('S6 minus S2 (what OPS adds to CAD)', [c for c in S['S6'] if c not in S['S2']])
lines += block('S7 minus S6 (what ERP adds to CAD+OPS)', [c for c in S['S7'] if c not in S['S6']])
(OUT / 'source_set_lists.md').write_text('\n'.join(lines), encoding='utf-8')

# ---------------------------------------------------------------- column gate for every workbook column
gate = []
for src, fr in frames.items():
    for col in fr.columns:
        r = reg.get(col, {})
        gate.append(dict(column=col, source=src, in_120_candidates=col in names, registry_classification=r.get('classification', 'NOT_IN_REGISTRY'),
                         approved_predictor=r.get('approved_predictor', ''), availability_timing=r.get('availability_timing', ''),
                         rationale=(r.get('rationale', '') or '')[:200], distinct_values=int(fr[col].nunique(dropna=True))))
gdf = pd.DataFrame(gate); gdf.to_csv(OUT / 'column_gate_all_sources.csv', index=False)
flags = {c: frames[c.split('.')[0]][c].value_counts(dropna=False).to_dict() for c in
         [c for s in frames.values() for c in s.columns if 'prediction_time' in c or 'timing' in c]}
print('time-flag columns and values:', json.dumps(flags, default=str)[:600])
print('workbook columns per source:', {k: len(v.columns) for k, v in frames.items()}, '| in 120:', gdf.groupby('source').in_120_candidates.sum().to_dict())

# ---------------------------------------------------------------- band facts
geom = strict.MarkerComplexity.geometry(G)
invalid_lay = ~np.isfinite(geom).all(axis=1)
print('lays with invalid/missing geometry (UNKNOWN):', int(invalid_lay.sum()), '| excluded for missing/out-of-range target:', len(master) - len(eligible))
if invalid_lay.any():
    i = int(np.where(invalid_lay)[0][0]); print('UNKNOWN lay raw compactness/concavity(after flip):', G.iloc[i].to_dict())

# ---------------------------------------------------------------- 4. OOF predictions
recs, folds = [], {}
for f in range(1, 6):
    d = json.load(open(R / f'outer_{f}.json')); folds[f] = d
    P = {k: np.asarray(d['predictions'][f'GLOBAL/XGBoost/{a}'], float) for k, a in
         (('pred_CAD', 'S2'), ('pred_CAD_ERP', 'S4'), ('pred_CAD_OPS', 'S6'), ('pred_S7', 'S7'))}
    for k, i in enumerate(d['test_indices']):
        recs.append(dict(lay_id=rows[i]['lay_id'], lay_id_raw=eligible.loc[i, 'OPS.lay_id'], order_id=rows[i]['order_id'], style_id=rows[i]['group_id'],
                         outer_fold=f, band=d['bands'][k], y_true=float(y.loc[i]), **{n: float(P[n][k]) for n in P}))
oof = pd.DataFrame(recs); oof.to_csv(OUT / 'oof_predictions_xgboost_data15.csv', index=False)
print('OOF rows', len(oof), 'unique lays', oof.lay_id.nunique(), oof.band.value_counts().to_dict())
for c in ('pred_CAD', 'pred_CAD_ERP', 'pred_CAD_OPS', 'pred_S7'):
    print(c, 'MAE', round((oof[c] - oof.y_true).abs().mean(), 4))

# ---------------------------------------------------------------- 5. permutation importance (stored S7 XGBoost models)
manifests = {}
for m in glob.glob(str(R / '*' / 'manifest.json')):
    t = json.load(open(m))['task']
    if t.get('phase') == 'OUTER_RESEARCH' and t.get('scope') == 'GLOBAL' and t.get('model') == 'XGBoost' and t.get('source_set') == 'S7':
        manifests.setdefault(t['outer_fold'], []).append((Path(m).parent, t))
REP = 20; rng = np.random.default_rng(20261019)
BANDS = ['LOW', 'MEDIUM', 'HIGH']
acc, base_err, nband = {}, {b: 0.0 for b in BANDS}, {b: 0 for b in BANDS}
chosen = {}
for f in range(1, 6):
    d = folds[f]; test = list(d['test_indices']); stored = np.asarray(d['predictions']['GLOBAL/XGBoost/S7'], float)
    bands = np.asarray(d['bands']); yt = y.loc[test].to_numpy()
    # The outer run tunes the setting PER BAND (inner-CV on that band's lays), so each band uses its own stored model.
    band_setting = {b: next(c['setting'] for c in d['selection']['global']['decisions'][b]['candidates']
                            if c['model'] == 'XGBoost' and c['arm'] == 'S7') for b in BANDS}
    chosen[f] = band_setting
    models = {}
    for folder, t in manifests[f]:
        models[t['setting']] = joblib.load(folder / 'model.joblib')
    cols = list(next(iter(models.values()))['task']['features'])
    Xt = X.loc[test, cols].copy()
    def predict(setting, frame):
        m = models[setting]
        return np.clip(m['estimator'].predict(csr_matrix(m['preprocessor'].transform(frame).astype(np.float32))), 0, 100)
    used = sorted(set(band_setting.values()))
    base = {s: predict(s, Xt) for s in used}
    assembled = np.full(len(test), np.nan)
    for b in BANDS: assembled[bands == b] = base[band_setting[b]][bands == b]
    known = bands != 'UNKNOWN'
    assert np.allclose(assembled[known], stored[known], atol=1e-4), f'baseline does not reproduce stored predictions (fold {f})'
    be = {s: np.abs(base[s] - yt) for s in used}
    groups = {('group', g): [c for c in cols if c.startswith(g + '.')] for g in ('CAD', 'ERP', 'OPS')}
    for c in cols:
        if c.startswith('OPS.'): groups[('column', c)] = [c]
    for key, gc in groups.items():
        deltas = {s: np.zeros((REP, len(test))) for s in used}
        for r in range(REP):
            perm = rng.permutation(len(test)); Xp = Xt.copy()
            Xp.loc[:, gc] = Xt[gc].iloc[perm].to_numpy()
            for s in used: deltas[s][r] = np.abs(predict(s, Xp) - yt) - be[s]
        for b in BANDS:
            mk = bands == b
            acc.setdefault((key, b), []).append(deltas[band_setting[b]][:, mk].sum(axis=1))
    for b in BANDS:
        mk = bands == b; base_err[b] += float(be[band_setting[b]][mk].sum()); nband[b] += int(mk.sum())
    print('fold', f, 'band settings', band_setting, '- baseline reproduced', flush=True)
out = []
for (key, b), parts in acc.items():
    per_repeat = np.sum(parts, axis=0) / nband[b]
    out.append(dict(level=key[0], name=key[1], band=b, delta_mae_pp=float(per_repeat.mean()), sd_over_repeats=float(per_repeat.std(ddof=1)),
                    pct_of_band_mae=float(100 * per_repeat.mean() / (base_err[b] / nband[b])), band_mae=base_err[b] / nband[b], n_lays=nband[b]))
pi = pd.DataFrame(out); pi.to_csv(OUT / 'permutation_importance_S7_by_band.csv', index=False)
md = ['# Permutation importance, global XGBoost S7 (stored outer-fold models, held-out lays)', '',
      f'{REP} permutations per fold; columns of one group are permuted jointly (same row shuffle). Increase in MAE (pp) pooled over the 5 outer folds; '
      'sd = spread over the 20 repeats (not a CI over styles). Correlated columns share importance; group = column prefix CAD./ERP./OPS.', '',
      f'Stored model setting used per fold and band (tuned per band by the original selection): {chosen}', '']
for lvl, title in (('group', 'Source groups'), ('column', 'OPS columns')):
    md += [f'## {title}', '', '| name | LOW | MEDIUM | HIGH |', '|---|---:|---:|---:|']
    sub = pi[pi.level == lvl]
    order = sub[sub.band == 'HIGH'].sort_values('delta_mae_pp', ascending=False).name
    for n in order:
        cells = []
        for b in BANDS:
            r = sub[(sub.name == n) & (sub.band == b)].iloc[0]; cells.append(f'{r.delta_mae_pp:+.3f} ({r.pct_of_band_mae:.1f}%)')
        md.append(f'| {n} | ' + ' | '.join(cells) + ' |')
    md.append('')
(OUT / 'permutation_importance_S7_by_band.md').write_text('\n'.join(md), encoding='utf-8')
print('\n'.join(md))

