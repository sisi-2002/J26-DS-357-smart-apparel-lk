"""Input builder for the new_data re-run of the original 06H Component 2 pipeline.

Reuses the ORIGINAL code read-only (nothing under research/ is modified):
  shared/features06h.py                      -> engineered features
  stages/08_outer_grouped_cv/run.py          -> balanced_folds (outer allocation)
  stages/09_inner_cv_design/run.py           -> build_inner (3 inner folds)
  stages/11_model_training/exploratory_safety -> audit_graph (eligibility view)
  stages/05, 06, 07 saved metadata           -> 120 candidates, registries, S1-S7

Every deviation from the original Stage 04/08 behaviour is listed in DEVIATIONS and
is written to the run's data_report.json.  Provenance: the user states that all
three workbooks are real factory data; this is recorded as USER_ATTESTED, and the
observed diagnostics (target vs marker efficiency, ...) are reported, not hidden.
"""
import csv
import importlib.util
import json
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / 'research/component2/experiments/clean_06h_rebuild_v1'
NEW_DATA = REPO / 'new data 21'
FILES = {'ERP': NEW_DATA / '01_ERP_order_dataset_6_filled.xlsx',
         'CAD': NEW_DATA / '02_CAD_marker_dataset_7_filled.xlsx',
         'OPS': NEW_DATA / '03_cutting_lay_dataset_5_filled.xlsx'}
# The original feature-type contract lives in a sibling checkout recorded in the
# Stage 05 snapshot; it is read, never written.
HISTORICAL_BASE = Path('E:/J26-DS-357-smart-apparel-lk(4)/research/component2')
POST_CUT_PREFIXES = ('actual_', 'cpi_', 'post_cut_', 'reusable_remnant_')

# Scale of the NEW target relative to the original fraction.  Original Stage 04
# multiplied the stored fraction by 100 exactly once.  New files are already in
# percent, so the multiplier is 1 (never 100 again).
TARGET_MULTIPLIER = 1

DEVIATIONS = [
    'D1 target scale: new OPS.actual_waste_pct is already percent; multiplier 1 instead of x100 '
    '(original range check 0..1 replaced by 0..100).',
    'D2 join keys: marker_run_id/lay_id are reused across different orders in the new files, so original '
    'Stage 04 require_unique() would hard-fail.  Joins use composite (order_id, marker_run_id) and '
    '(order_id, lay_id); composite uids are used for lay/marker identity.',
    'D3 CAD->ERP orphan check restricted to CAD rows referenced by a lay (original checked every CAD row).',
    'D4 workbook values read as cached formula results (new files contain formulas; original had none).',
    'D5 grouping key: style_id only (user instruction).  Original Stage 08B connected order_id, style_id, '
    'style_family, factory_style_ref, buyer_style_no, marker_run_id and cut_plan_line_id links.',
    'D6 outer/inner fold allocation reuses original balanced_folds/allocate_three with seed 20261019 on style_id groups; '
    'original saved 8,183-lay fold files are not reusable.',
    'D7 Stage 04/06 preview artifacts are not reused: the 120 candidate values are recomputed from the new '
    'workbooks with original shared/features06h.py and the original candidate order.',
    'D8 package versions differ from the originals (see environment block of the report).',
    'D9 SHAP not run: package `shap` is not installed and no installs were authorised.',
    'D10 user_precut_attestations.json (four USER_CONFIRMED_PRECUT fields) reused unchanged.',
    'D11 the CAD.mean_piece_concavity column behaves like solidity (area/hull; correlates +0.7 with bounding_box_fill_ratio), '
    'so the complexity-band input uses 1 - value. Model features (X) keep the original column. The user reports that the CAD data owner confirmed the flipped version is correct (not independently verified).',
    'D14 (revised-settings run, runs/PROTOCOL_data21_xgb200.md) XGBoost n_estimators 100 -> 200 in both settings (max_depth 3 and 5, learning_rate 0.05, subsample 1, colsample_bytree 1 unchanged); '
    'ElasticNet and RandomForest settings unchanged; environment variable XGB_TREES (default 200) lets the control run use the original 100.',
]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_paths():
    for p in (WORK / 'shared', WORK / 'stages/11_model_training'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def read_workbooks():
    frames = {}
    for source, path in FILES.items():
        frame = pd.read_excel(path, sheet_name=0)  # cached formula values (D4)
        frame = frame.dropna(how='all').reset_index(drop=True)
        frame.columns = [f'{source}.{c}' for c in frame.columns]
        frames[source] = frame.astype(object).where(frame.notna(), None)
    return frames


def join_master(frames):
    """Composite-key many-to-one joins with the original consistency checks (D2, D3)."""
    ops, cad, erp = (frames[k].copy() for k in ('OPS', 'CAD', 'ERP'))
    log = {'input_rows': {k: len(v) for k, v in frames.items()}}
    for frame, keys in ((ops, ['OPS.order_id', 'OPS.lay_id']), (cad, ['CAD.order_id', 'CAD.marker_run_id']), (erp, ['ERP.order_id'])):
        dup = frame.duplicated(keys, keep=False)
        if dup.any():
            raise ValueError(f'composite key {keys} not unique: {int(dup.sum())} rows')
    ops['OPS.lay_uid'] = ops['OPS.order_id'].astype(str) + '|' + ops['OPS.lay_id'].astype(str)
    cad['CAD.marker_run_uid'] = cad['CAD.order_id'].astype(str) + '|' + cad['CAD.marker_run_id'].astype(str)
    master = ops.merge(cad, how='left', left_on=['OPS.order_id', 'OPS.marker_run_id'],
                       right_on=['CAD.order_id', 'CAD.marker_run_id'], validate='many_to_one', indicator='_cad')
    log['unmatched_ops_to_cad'] = int((master['_cad'] != 'both').sum())
    master = master.drop(columns='_cad')
    master = master.merge(erp, how='left', left_on='OPS.order_id', right_on='ERP.order_id',
                          validate='many_to_one', indicator='_erp')
    log['unmatched_ops_to_erp'] = int((master['_erp'] != 'both').sum())
    master = master.drop(columns='_erp')
    if log['unmatched_ops_to_cad'] or log['unmatched_ops_to_erp']:
        raise ValueError(f'orphan lays: {log}')
    log['rows_after_joins'] = len(master)
    log['row_expansion'] = len(master) - len(ops)
    referenced = set(master['CAD.marker_run_uid'])
    orphan_cad = cad[~cad['CAD.order_id'].isin(erp['ERP.order_id']) & cad['CAD.marker_run_uid'].isin(referenced)]
    log['referenced_cad_rows_without_erp_order'] = len(orphan_cad)
    log['cad_rows_without_lays'] = int((~cad['CAD.marker_run_uid'].isin(referenced)).sum())
    log['cad_rows_with_order_missing_in_erp'] = int((~cad['CAD.order_id'].isin(erp['ERP.order_id'])).sum())
    log['erp_orders_without_lays'] = int((~erp['ERP.order_id'].isin(master['OPS.order_id'])).sum())
    consistency = {}
    for left, right in (('OPS.order_id', 'CAD.order_id'), ('OPS.order_id', 'ERP.order_id'), ('OPS.style_id', 'CAD.style_id'),
                        ('OPS.style_id', 'ERP.style_id'), ('OPS.cut_plan_line_id', 'CAD.cut_plan_line_id'),
                        ('OPS.component_id', 'CAD.component_id'), ('OPS.marker_code', 'CAD.marker_code')):
        consistency[f'{left}=={right}'] = int(sum(a != b for a, b in zip(master[left], master[right])))
    log['identifier_conflicts'] = consistency
    return master, log


def prepare_cohort(master):
    """Original prepare_cohort with the scale changed (D1): finite target in [0,100]."""
    value = master['OPS.actual_waste_pct']
    def reason(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return 'MISSING_RECORDED_TARGET'
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            return 'NONFINITE_OR_NONNUMERIC_RECORDED_TARGET'
        if not 0 <= v <= 100:
            return 'RECORDED_TARGET_OUTSIDE_PERCENT_RANGE'
        return ''
    reasons = value.map(reason)
    result = master.copy()
    result['target_waste_pp'] = [v * TARGET_MULTIPLIER if not r else None for v, r in zip(value, reasons)]
    eligible = result.loc[reasons == ''].reset_index(drop=True)
    excluded = result.loc[reasons != ''].copy()
    excluded['META.exclusion_reason'] = reasons.loc[reasons != '']
    return eligible, excluded


def load_metadata():
    stages = WORK / 'stages'
    candidates = json.loads((stages / '06_feature_engineering/results/candidate_set_manifest.json').read_text())['names_in_original_order']
    source_sets = json.loads((stages / '07_source_sets/results/metrics.json').read_text())['source_sets_in_original_s7_order']
    def rows(p):
        with p.open(encoding='utf-8', newline='') as s:
            return list(csv.DictReader(s))
    registry = rows(stages / '05_feature_registry/results/full_feature_registry.csv')
    engineered = rows(stages / '06_feature_engineering/results/engineered_feature_registry.csv')
    attest = json.loads((stages / '11_model_training/user_precut_attestations.json').read_text())
    contract = json.loads((HISTORICAL_BASE / 'preprocessing/data_contract.json').read_text())
    types = {f'{s}.{c["name"]}': c['type'] for s, t in contract['sources'].items() for c in t['columns']}
    for r in engineered:
        types[r['feature']] = 'text' if r['feature'] == 'OPS.shade_inspection_state' else 'number'
    grids = json.loads((HISTORICAL_BASE / 'source_sufficiency/lay_novelty1_protocol.json').read_text())
    _x = grids['models']['XGBoost']                      # D14: only the number of XGBoost trees is changed
    assert [s['n_estimators'] for s in _x] == [100, 100] and [s['max_depth'] for s in _x] == [3, 5] and all(s['learning_rate'] == 0.05 for s in _x), 'unexpected original XGBoost grid'
    _trees = int(os.environ.get('XGB_TREES', '200'))
    grids['models']['XGBoost'] = [{**s, 'n_estimators': _trees} for s in _x]
    protocol =json.loads((HISTORICAL_BASE / 'clean_experiment/protocol06h.json').read_text())
    history = {'protocol06h': protocol, 'inherited06c': grids}
    return dict(candidates=candidates, source_sets=source_sets, registry=registry, engineered=engineered,
                attestations=attest, types=types, history=history)


def build_features(eligible, meta):
    """120 candidate columns in original order; engineered ones via original features06h (D7)."""
    setup_paths()
    import features06h
    names, engineered = meta['candidates'], {r['feature'] for r in meta['engineered']}
    records = eligible.to_dict(orient='records')
    columns = {}
    for name in names:
        if name in engineered:
            columns[name] = [features06h.calculate(name, row) for row in records]
        else:
            columns[name] = list(eligible[name])
    X = pd.DataFrame(columns, index=range(len(eligible)), dtype=object)
    # Explicit post-cut guard in addition to the original ancestry audit.
    for name in names:
        if name.split('.', 1)[1].startswith(POST_CUT_PREFIXES):
            raise ValueError('post-cut column among candidates: ' + name)
    return X.loc[:, names]


def type_conformance(X, types):
    """Find values the original strict normalizer would reject (numeric non-finite/non-number, bool category)."""
    problems = []
    for name in X.columns:
        series = X[name]
        for i, v in enumerate(series):
            if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()):
                continue
            if types[name] in ('number', 'integer'):
                if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number)) or not np.isfinite(v):
                    problems.append((name, i, type(v).__name__))
            else:
                if isinstance(v, (bool, np.bool_)) or not isinstance(v, (str, int, float, np.number)) or (not isinstance(v, str) and not np.isfinite(v)):
                    problems.append((name, i, type(v).__name__))
    return problems


def build_folds(eligible):
    """Style-grouped folds (D5, D6) using the ORIGINAL allocators."""
    stage08 = _load(WORK / 'stages/08_outer_grouped_cv/run.py', 'orig_stage08')
    stage09 = _load(WORK / 'stages/09_inner_cv_design/run.py', 'orig_stage09')
    groups = list(eligible['ERP.style_id'].astype(str))
    import os
    REPEAT = int(os.environ.get('FOLD_REPEAT', '0'))  # repeated grouped CV (5x5): repeat r uses seed SEED + 1000*r; r=0 is the original seed
    folds = stage08.balanced_folds(groups, stage08.SEED + 1000 * REPEAT)
    rows = [{'row_index': i, 'lay_id': u, 'order_id': o, 'group_id': g, 'test_fold': f,
             'grouping_status': stage09.STATUS, 'factory_verified': False}
            for i, (u, o, g, f) in enumerate(zip(eligible['OPS.lay_uid'], eligible['OPS.order_id'], groups, folds))]
    partitions = [{'fold': f, 'train_indices': [r['row_index'] for r in rows if r['test_fold'] != f],
                   'test_indices': [r['row_index'] for r in rows if r['test_fold'] == f]} for f in range(1, 6)]
    plans = stage09.build_inner(rows, partitions)
    return rows, groups, folds, partitions, plans


def alias_crossing(eligible, folds):
    """Diagnostic for D5: aliases the original grouping linked that cross outer test folds."""
    out = {}
    for col in ('ERP.style_family', 'ERP.factory_style_ref', 'ERP.buyer_style_no', 'OPS.order_id', 'OPS.marker_run_id', 'OPS.cut_plan_line_id'):
        seen, crossing = {}, set()
        for v, f in zip(eligible[col], folds):
            if v is None:
                continue
            if v in seen and seen[v] != f:
                crossing.add(v)
            seen.setdefault(v, f)
        out[col] = {'distinct': len(seen), 'values_spanning_multiple_outer_folds': len(crossing)}
    return out


def build_all():
    setup_paths()
    meta = load_metadata()
    frames = read_workbooks()
    master, join_log = join_master(frames)
    eligible, excluded = prepare_cohort(master)
    X = build_features(eligible, meta)
    G = pd.DataFrame({'CAD.mean_piece_compactness': list(eligible['CAD.mean_piece_compactness']),
                      'CAD.mean_piece_concavity': [(1.0 - v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v else v
                                                   for v in eligible['CAD.mean_piece_concavity']],  # D11 solidity -> concavity
                      'CAD.marker_run_id': list(eligible['CAD.marker_run_uid'])}, index=X.index)  # composite identity (D2)
    y = pd.Series([float(v) for v in eligible['target_waste_pp']], index=X.index, dtype=float)
    rows, groups, folds, partitions, plans = build_folds(eligible)
    from exploratory_safety import audit_graph
    errors, audit_view, closure = audit_graph(meta['candidates'], meta['registry'], meta['engineered'],
                                              meta['source_sets'], meta['attestations'])
    problems = type_conformance(X, meta['types'])
    report = {
        'provenance': 'new data 21 workbooks; the 2026-12-08 real-factory-data statement predates them and was not repeated; not independently verified',
        'join': join_log,
        'cohort': {'lays_after_joins': len(master), 'excluded_lays': len(excluded),
                   'exclusion_reasons': dict(Counter(excluded['META.exclusion_reason'])),
                   'eligible_lays': len(eligible), 'orders': int(eligible['OPS.order_id'].nunique()),
                   'styles': int(eligible['ERP.style_id'].nunique()), 'markers': int(eligible['CAD.marker_run_uid'].nunique())},
        'target': {'multiplier': TARGET_MULTIPLIER, 'min': float(y.min()), 'median': float(y.median()), 'max': float(y.max())},
        'folds': {'outer_test_lays': [len(p['test_indices']) for p in partitions],
                  'outer_test_styles': [len({groups[i] for i in p['test_indices']}) for p in partitions]},
        'alias_values_spanning_outer_folds': alias_crossing(eligible, folds),
        'eligibility_audit_errors': errors, 'type_nonconformances': [list(p) for p in problems[:50]],
        'type_nonconformance_count': len(problems), 'deviations': DEVIATIONS}
    return dict(meta=meta, eligible=eligible, excluded=excluded, X=X, G=G, y=y, rows=rows, groups=groups,
                partitions=partitions, plans=plans, audit_view=audit_view, errors=errors, report=report)


if __name__ == '__main__':
    out = build_all()
    out_dir = Path(__file__).resolve().parent / 'artifacts'
    out_dir.mkdir(exist_ok=True)
    (out_dir / 'data_report.json').write_text(json.dumps(out['report'], indent=2, default=str), encoding='utf-8')
    print(json.dumps(out['report'], indent=2, default=str)[:6000])




