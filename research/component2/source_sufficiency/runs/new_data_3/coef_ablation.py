"""Analysis of the selected ElasticNet/S6 specialist per band (no retuning, originals untouched).

1. standardised non-zero coefficients per outer fold from the SAVED outer checkpoints;
2. leave-one-input-group-out held-out MAE, refit with the original fit_task, the SAME fold-specific
   inner-tuned setting, seed, band assignment and fold structure as the original outer evaluation.
"""
import glob
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import newdata_inputs as ni

ni.setup_paths()
import joblib
import exploratory_runtime as rt

RUN = HERE / 'artifacts' / 'primary_v1'
OUT = HERE / 'artifacts' / 'analysis'
OUT.mkdir(exist_ok=True)
BANDS = ('LOW', 'MEDIUM', 'HIGH')

inp = ni.build_all()
meta, X, G, y, parts = inp['meta'], inp['X'], inp['G'], inp['y'], inp['partitions']
audit, S6 = inp['audit_view'], meta['source_sets']['S6']
ftypes = {k: meta['types'][k] for k in meta['candidates']}
grids = meta['history']['inherited06c']['models']
fixed = meta['history']['inherited06c']['models_fixed_options']


def load_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


# ---------- settings chosen by the original inner tuning for ElasticNet/S6, per fold and band ----------
setting = {}
for f in range(1, 6):
    sel = load_json(RUN / f'outer_{f}.json')['selection']['specialist']['decisions']
    for b in BANDS:
        c = next(c for c in sel[b]['candidates'] if c['model'] == 'ElasticNet' and c['arm'] == 'S6')
        setting[f, b] = c['setting']

# ---------- 1. coefficients from saved outer checkpoints ----------
index = {}
for m in glob.glob(str(RUN / '*' / 'manifest.json')):
    t = load_json(m)['task']
    if t.get('phase') == 'OUTER_RESEARCH' and t['model'] == 'ElasticNet' and t['source_set'] == 'S6' and t['scope'] in BANDS:
        index[t['outer_fold'], t['scope'], t['setting']] = Path(m).parent / 'model.joblib'
rows = []
for f in range(1, 6):
    for b in BANDS:
        bundle = joblib.load(index[f, b, setting[f, b]])
        pipe = bundle['preprocessor'].pipeline_
        names = pipe.named_steps['columns'].get_feature_names_out()
        names = np.asarray(names)[pipe.named_steps['prune'].keep_]
        coef = bundle['estimator'].coef_
        assert len(coef) == len(names)
        for n, c in zip(names, coef):
            if c != 0:
                rows.append({'fold': f, 'band': b, 'setting': setting[f, b], 'alpha': grids['ElasticNet'][setting[f, b]]['alpha'],
                             'feature': n, 'coef_pp_per_sd': float(c), 'abs': abs(float(c)),
                             'train_lays': len(bundle['task']['train_indices']), 'encoded_width': len(names),
                             'intercept': float(bundle['estimator'].intercept_)})
coef_df = pd.DataFrame(rows).sort_values(['band', 'fold', 'abs'], ascending=[True, True, False])
coef_df.to_csv(OUT / 'elasticnet_s6_nonzero_coefficients.csv', index=False)
summary = coef_df.groupby(['band', 'fold']).agg(nonzero=('feature', 'size'), width=('encoded_width', 'first'), alpha=('alpha', 'first'), intercept=('intercept', 'first'))
summary.to_csv(OUT / 'coefficient_summary.csv')
print(summary.to_string())

# ---------- 2. leave-one-group-out ----------
def closure_removal(field):
    return {n for n in S6 if field in audit[n]['dependencies']}

CAD = lambda *xs: {f'CAD.{x}' for x in xs}
PIECE = CAD('bounding_box_fill_ratio', 'distinct_piece_types', 'largest_piece_area_cm2', 'mean_piece_compactness', 'mean_piece_concavity',
            'pattern_piece_count', 'perimeter_to_area_ratio', 'smallest_piece_area_cm2', 'total_piece_area_cm2',
            'total_piece_perimeter_cm', 'cut_line_length_in', 'cut_path_to_marker_length')
MARKER_DIMS = CAD('marker_area_m2', 'marker_length_cm', 'marker_length_m', 'marker_length_per_pc_cm', 'marker_aspect_ratio', 'marker_piece_density_m2')
EFF = CAD('marker_efficiency_pct')
OPS_FIELDS = ['approved_defect_allowance_pct', 'cutting_machine_class', 'cutting_table_id', 'end_allowance_cm', 'operator_group',
              'planned_splice_count', 'pre_cut_inspection_flag', 'shade_split_flag', 'shift_plan', 'spreading_mode']
groups = {'FULL S6 (no removal)': set(), 'marker efficiency': EFF, 'other CAD geometry (piece + marker dims)': PIECE | MARKER_DIMS,
          '  - piece shape/area only': PIECE, '  - marker length/area only': MARKER_DIMS,
          'efficiency + other CAD geometry': EFF | PIECE | MARKER_DIMS}
for field in OPS_FIELDS:
    groups[f'OPS.{field}'] = closure_removal(f'OPS.{field}')
groups['all OPS'] = {n for n in S6 if n.startswith('OPS.')}
for k, v in groups.items():
    assert v <= set(S6), (k, v - set(S6))

cache = {}
def split(f, b):
    if f not in cache:
        p = parts[f - 1]
        tr, te = p['train_indices'], p['test_indices']
        cm = rt.MarkerComplexity(tuple(tr), tuple(te), audit).fit(G.loc[tr])
        tb = cm.transform(G.loc[tr]).complexity_band.to_numpy()
        eb = cm.transform(G.loc[te]).complexity_band.to_numpy()
        cache[f] = (tr, te, tb, eb)
    tr, te, tb, eb = cache[f]
    return [i for i, k in zip(tr, tb == b) if k], [i for i, k in zip(te, eb == b) if k]


def run(group_name, removed, f, b):
    train, test = split(f, b)
    feats = [n for n in S6 if n not in removed]
    task = {'model': 'ElasticNet', 'setting': setting[f, b], 'seed': 20261019 + f - 1, 'features': feats,
            'train_indices': train, 'validation_indices': test, 'forbidden_indices': test}
    result, _ = rt.fit_task(task, X, y.loc[train], audit, ftypes, grids, fixed, rt, 512)
    return test, np.asarray(result['predictions']), len(feats)


records = []
for gname, removed in groups.items():
    for b in BANDS:
        ys, ps = [], []
        for f in range(1, 6):
            test, pred, k = run(gname, removed, f, b)
            ys += list(y.loc[test]); ps += list(pred)
            records.append({'group': gname, 'band': b, 'fold': f, 'n': len(test), 'features_kept': k,
                            'mae': float(np.abs(y.loc[test].to_numpy() - pred).mean()) if len(test) else None})
        ys, ps = np.array(ys), np.array(ps)
        records.append({'group': gname, 'band': b, 'fold': 'pooled', 'n': len(ys), 'features_kept': k,
                        'mae': float(np.abs(ys - ps).mean()), 'r2': float(1 - ((ys - ps) ** 2).sum() / ((ys - ys.mean()) ** 2).sum())})
abl = pd.DataFrame(records)
abl.to_csv(OUT / 'leave_group_out_mae.csv', index=False)
pooled = abl[abl.fold == 'pooled'].pivot(index='group', columns='band', values='mae').reindex(list(groups))[list(BANDS)]
full = pooled.loc['FULL S6 (no removal)']
delta = pooled - full
print('\nPOOLED held-out MAE (pp)'); print(pooled.round(3).to_string()); print('\nDELTA vs full'); print(delta.round(3).to_string())
# reproduction check against the original saved SPECIALIST/ElasticNet/S6 band MAEs
nr = load_json(RUN / 'nested_results.json')['performance']
print('\nreproduction check (mine vs saved):', {b: (round(float(full[b]), 4), round(nr['SPECIALIST/ElasticNet/S6'][b]['mae'], 4)) for b in BANDS})
pooled.to_csv(OUT / 'leave_group_out_pooled.csv')
