"""Generate descriptive research evidence from existing authenticated artifacts.

No estimator fitting, preprocessing fitting, inference, split generation, feature
selection or source-data editing. Run manually; outputs stay in report_evidence.
"""
import argparse
import datetime as dt
import math
from collections import Counter

from evidence_common import (Evidence, WORK, RUN_REL, require, write_csv, write_json,
                             output, final_evidence, plot_style, savefig, bar_chart,
                             markdown_table)

MASTER = 'artifacts/stage04_master_dataset/master_lay.jsonl'
PREVIEW = 'artifacts/stage06_feature_engineering/historical_06h_120_candidate_preview.jsonl'
META = 'configs/stage02_historical_metadata.json'
SPLIT = 'artifacts/stage08_provisional_06h_style/'
LABELS = {'Median': 'Median baseline', 'GlobalFixed': 'Globally selected model',
          'JointSpecialist': 'Complexity-conditioned specialists',
          'GLOBAL/ElasticNet/S7': 'ElasticNet / ERP + CAD + OPS',
          'GLOBAL/RandomForest/S7': 'Random Forest / ERP + CAD + OPS',
          'GLOBAL/XGBoost/S7': 'XGBoost / ERP + CAD + OPS'}


def missing(v):
    return v is None or isinstance(v, str) and not v.strip()


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def stats(values):
    import numpy as np
    a = np.asarray(values, float)
    if not len(a):
        return {'count': 0, **{k: None for k in ('mean', 'median', 'std_sample', 'minimum', 'maximum', 'q1', 'q3', 'iqr')}}
    q1, q3 = np.quantile(a, [.25, .75], method='linear')
    return {'count': len(a), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'std_sample': float(a.std(ddof=1)) if len(a) > 1 else None,
            'minimum': float(a.min()), 'maximum': float(a.max()), 'q1': float(q1), 'q3': float(q3),
            'iqr': float(q3 - q1)}


def load_originals(evidence):
    from openpyxl import load_workbook
    metadata = evidence.json(META)
    result = {}
    for source, spec in metadata['sources'].items():
        path = evidence.path('artifacts/raw_data/' + spec['filename'])
        require(evidence.used['artifacts/raw_data/' + spec['filename']] == spec['sha256'],
                'Raw source/hash contract mismatch')
        wb = load_workbook(path, read_only=True, data_only=False)
        try:
            require(spec['sheet'] in wb.sheetnames, 'Missing source sheet: ' + source)
            sheet = wb[spec['sheet']]
            cells = sheet.iter_rows()
            headers = [c.value for c in next(cells)]
            require(headers == [c['name'] for c in spec['columns']], 'Original source column/order mismatch: ' + source)
            rows, blanks, formula_count, error_count = [], 0, 0, 0
            for row in cells:
                values = [c.value for c in row]
                formula_count += sum(c.data_type == 'f' for c in row)
                error_count += sum(c.data_type == 'e' for c in row)
                if all(missing(v) for v in values):
                    blanks += 1
                else:
                    rows.append(dict(zip(headers, values)))
            require(formula_count == 0, 'Formula-bearing raw workbook needs a documented cached-value audit: ' + source)
            result[source] = {'rows': rows, 'headers': headers, 'blank_rows': blanks,
                              'worksheet_rows_without_header': sheet.max_row - 1,
                              'formulas': formula_count, 'excel_errors': error_count,
                              'definitions': {c['name']: c for c in spec['columns']}}
        finally:
            wb.close()
    return result


def profiles(evidence, raw):
    import numpy as np
    saved_inventory = {r['source']: r for r in evidence.json('stages/02_data_audit/results/metrics.json')['inventory']}
    summaries, missing_rows, numeric_rows, categories, invalid, dates, uniques, dictionaries = [], [], [], [], [], [], [], []
    for source, data in raw.items():
        rows, definitions = data['rows'], data['definitions']
        fingerprints = [tuple((type(row[k]).__name__, str(row[k])) for k in data['headers']) for row in rows]
        summaries.append({'Dataset': source, 'Populated records': len(rows), 'Columns': len(data['headers']),
            'Previously reported populated records': saved_inventory[source]['populated_rows'],
            'Difference from structural audit': len(rows) - saved_inventory[source]['populated_rows'],
            'Worksheet data rows': data['worksheet_rows_without_header'], 'Fully blank worksheet rows': data['blank_rows'],
            'Duplicate populated records (excess)': len(rows) - len(set(fingerprints)),
            'Excel error cells': data['excel_errors'], 'Formula cells': data['formulas'],
            'Evidence': source + ' original workbook / data sheet'})
        for key in data['headers']:
            values = [r[key] for r in rows]
            spec = definitions[key]
            observed = [v for v in values if not missing(v)]
            nmiss = len(values) - len(observed)
            dictionaries.append({'Dataset': source, 'Column': key, 'Declared type': spec['type'],
                'Meaning and units': spec.get('meaning_units'), 'Historical role (not approval)': spec.get('classification'),
                'Availability limitation': spec.get('risk'), 'Evidence': 'Source dictionary'})
            missing_rows.append({'Dataset': source, 'Column': key, 'Missing': nmiss,
                'Missing (%)': 100 * nmiss / len(rows), 'Denominator': 'Populated source records only',
                'Evidence': source + ' original workbook / data sheet'})
            if key in ('order_id', 'marker_run_id', 'marker_code', 'lay_id', 'style_id', 'style_family'):
                unique = len({(type(v).__name__, str(v)) for v in observed})
                uniques.append({'Dataset': source, 'Identifier': key, 'Nonmissing records': len(observed),
                    'Distinct values': unique, 'Repeated-value excess': len(observed) - unique,
                    'Interpretation': 'Repeated values can be valid parent-child relationships', 'Evidence': source + ' original workbook'})
            if spec['type'] in ('number', 'integer'):
                valid = [v for v in observed if number(v)]
                summary = stats(valid)
                q1, q3, iqr = summary['q1'], summary['q3'], summary['iqr']
                low, high = (q1 - 1.5 * iqr, q3 + 1.5 * iqr) if valid else (None, None)
                outliers = sum(v < low or v > high for v in valid) if valid else 0
                numeric_rows.append({'Dataset': source, 'Column': key, **summary,
                    'IQR lower fence': low, 'IQR upper fence': high, 'Flagged outliers': outliers,
                    'Evidence': source + ' original workbook; 1.5 IQR diagnostic, no deletion'})
                rules = [('Invalid numeric type/nonfinite', sum(not number(v) for v in observed)),
                         ('Noninteger in declared integer field', sum(number(v) and not float(v).is_integer() for v in observed)
                          if spec['type'] == 'integer' else 0)]
                if 'minimum' in spec:
                    rules.append(('Below documented minimum', sum(v < spec['minimum'] for v in valid)))
                if 'maximum' in spec:
                    rules.append(('Above documented maximum', sum(v > spec['maximum'] for v in valid)))
                if spec.get('strictly_positive'):
                    rules.append(('Not strictly positive', sum(v <= 0 for v in valid)))
                for rule, count in rules:
                    invalid.append({'Dataset': source, 'Column': key, 'Diagnostic': rule, 'Flagged count': count,
                                    'Evidence': 'Source dictionary and populated original records'})
            elif spec['type'] == 'date':
                parsed = []
                for v in observed:
                    if isinstance(v, (dt.datetime, dt.date)):
                        parsed.append(v.isoformat())
                    elif isinstance(v, str):
                        try:
                            parsed.append(dt.datetime.fromisoformat(v.replace('Z', '+00:00')).isoformat())
                        except ValueError:
                            pass
                dates.append({'Dataset': source, 'Column': key, 'Valid dates': len(parsed),
                    'Unparsed nonmissing': len(observed) - len(parsed), 'Earliest ISO': min(parsed) if parsed else None,
                    'Latest ISO': max(parsed) if parsed else None,
                    'Evidence': source + ' source timestamp; does not establish pre-cut availability'})
            else:
                # No actual factory category values/IDs exported. Counts still exact.
                counts = Counter((type(v).__name__, str(v)) for v in observed)
                if key.endswith('_id') or len(counts) > 50:
                    categories.append({'Dataset': source, 'Column': key, 'Category': 'High-cardinality values suppressed',
                        'Count': len(observed), 'Distinct categories': len(counts), 'Percentage': None,
                        'Evidence': source + ' original workbook'})
                else:
                    rare = sum(count for count in counts.values() if count < 5)
                    for i, (_, count) in enumerate(sorted(counts.items()), 1):
                        if count >= 5:
                            categories.append({'Dataset': source, 'Column': key, 'Category': f'Category {i:02d}',
                                'Count': count, 'Distinct categories': len(counts), 'Percentage': 100 * count / len(rows),
                                'Evidence': source + ' original workbook; anonymized category code'})
                    if rare:
                        categories.append({'Dataset': source, 'Column': key, 'Category': 'Rare categories combined',
                            'Count': rare, 'Distinct categories': len(counts), 'Percentage': 100 * rare / len(rows),
                            'Evidence': source + ' original workbook; counts below five pooled'})
            invalid.append({'Dataset': source, 'Column': key, 'Diagnostic': 'Leading/trailing categorical whitespace',
                'Flagged count': sum(isinstance(v, str) and v != v.strip() for v in observed),
                'Evidence': source + ' original workbook; no normalization applied'})
    for name, table in [('overview', summaries), ('missingness', missing_rows), ('numeric_statistics', numeric_rows),
                        ('categorical_frequencies', categories), ('invalid_values', invalid), ('date_coverage', dates),
                        ('identifier_coverage', uniques), ('data_dictionary', dictionaries)]:
        write_csv('dataset_profiles/' + name + '.csv', table)
    plt = plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, source in zip(axes, raw):
        top = sorted([r for r in missing_rows if r['Dataset'] == source], key=lambda r: r['Missing (%)'], reverse=True)[:10]
        bars = ax.barh([r['Column'] for r in top][::-1], [r['Missing (%)'] for r in top][::-1], color='#087F8C')
        ax.bar_label(bars, fmt='%.1f', padding=2)
        ax.set(title=source, xlabel='Missing in populated records (%)', xlim=(0, 110))
    savefig(fig, 'source_missingness')
    plt.close(fig)
    return summaries


def master_data(evidence):
    rows = evidence.jsonl(MASTER)
    require(rows and len({r['OPS.lay_id'] for r in rows}) == len(rows), 'Missing/duplicated master lays')
    for row in rows:
        require(number(row['target_waste_pp']) and number(row['OPS.actual_waste_pct'])
                and math.isclose(row['target_waste_pp'], row['OPS.actual_waste_pct'] * 100, rel_tol=0, abs_tol=1e-10),
                'Target conversion differs from exact-once fraction-to-pp implementation')
    return rows


def integration(evidence, raw, master):
    erp, cad, ops = [raw[s]['rows'] for s in ('ERP', 'CAD', 'OPS')]
    for rows, key in ((erp, 'order_id'), (cad, 'marker_run_id'), (ops, 'lay_id')):
        require(all(not missing(r[key]) for r in rows) and len({r[key] for r in rows}) == len(rows),
                'Raw primary-key cardinality conflict')
    require({r['lay_id'] for r in ops} == {r['OPS.lay_id'] for r in master}, 'Master/source lay coverage mismatch')
    erp_by = {r['order_id']: r for r in erp}
    cad_by = {r['marker_run_id']: r for r in cad}
    joins = []
    for label, child, field, parent, parent_field in (
            ('CAD to ERP', cad, 'order_id', erp_by, 'order_id'),
            ('OPS to CAD', ops, 'marker_run_id', cad_by, 'marker_run_id'),
            ('OPS to ERP', ops, 'order_id', erp_by, 'order_id')):
        joins.append({'Relationship': label, 'Child key': field, 'Parent key': parent_field,
            'Cardinality': 'Many to one', 'Child records': len(child),
            'Missing child keys': sum(missing(r[field]) for r in child),
            'Unmatched child records': sum(r[field] not in parent for r in child),
            'Unreferenced parents': len(set(parent) - {r[field] for r in child}),
            'Evidence': 'Authenticated raw workbooks and lay master'})
    conflicts = sum(r['marker_run_id'] in cad_by and r['order_id'] != cad_by[r['marker_run_id']]['order_id'] for r in ops)
    require(conflicts == 0 and all(r['Unmatched child records'] == 0 for r in joins), 'Recorded join relationships conflict')
    for row in master:
        require(row['OPS.order_id'] == row['CAD.order_id'] == row['ERP.order_id']
                and row['OPS.marker_run_id'] == row['CAD.marker_run_id'], 'Joined identifier inconsistency')
    saved = evidence.json('stages/04_master_dataset/results/metrics.json')
    require(saved['joined_master_rows'] == len(master), 'Saved master population mismatch')
    write_csv('dataset_profiles/join_cardinality.csv', joins)
    write_json('documentation/generated/population_accounting.json', {
        'original_populated_lays': len(ops), 'integrated_lays': len(master),
        'structural_exclusions': saved['exclusion_reasons'], 'excluded_lays': saved['excluded_rows'],
        'blank_ops_worksheet_rows_not_observations': raw['OPS']['blank_rows'],
        'historical_cohort': saved['historical_06h_eligible_reference'],
        'difference_not_forced': saved['difference_from_historical'],
        'quarantine_rule': 'Historical protocol describes a smaller non-quarantined cohort. No independently recovered exclusion rule authorizes removing current lays.',
    })
    plt = plot_style()
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('off')
    boxes = [(.14, 'ERP\nOrders\n' + str(len(erp))), (.50, 'CAD\nMarker runs\n' + str(len(cad))),
             (.86, 'OPS\nCutting lays\n' + str(len(ops)))]
    for x, label in boxes:
        ax.text(x, .6, label, ha='center', va='center', transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=1', facecolor='#D9E9E8', edgecolor='#087F8C'))
    for left, right, label in ((.24, .40, 'One → many'), (.60, .76, 'One → many')):
        ax.annotate('', xy=(right, .6), xytext=(left, .6), arrowprops=dict(arrowstyle='->', color='#142D4E'))
        ax.text((left + right) / 2, .28, label, ha='center', fontsize=9)
    ax.set_title('Recorded order–marker–lay relationships')
    savefig(fig, 'data_integration')
    plt.close(fig)
    return joins


def complexity(evidence, master):
    import numpy as np
    context = evidence.json(RUN_REL + '/final_context.json')
    refs = [np.asarray(r, float) for r in context['references']]
    require(len(refs) == 2 and all(len(r) == context['marker_count'] and np.isfinite(r).all()
                and np.all(r[:-1] <= r[1:]) for r in refs), 'Frozen complexity reference invalid')
    bounds = context['boundaries']
    require(len(bounds) == 2 and all(number(v) for v in bounds) and bounds[0] <= bounds[1], 'Invalid frozen boundaries')
    markers, bands, scores = {}, [], []
    for row in master:
        c, v = row['CAD.mean_piece_compactness'], row['CAD.mean_piece_concavity']
        geometry = (c, v)
        marker = row['CAD.marker_run_id']
        require(marker not in markers or markers[marker] == geometry, 'Conflicting repeated-marker geometry')
        markers[marker] = geometry
        if number(c) and number(v) and 0 < c <= 1 and 0 <= v < 1:
            score = float((np.searchsorted(refs[0], 1 - c, side='right') / len(refs[0]) +
                           np.searchsorted(refs[1], v, side='right') / len(refs[1])) / 2)
            band = 'LOW' if score <= bounds[0] else 'MEDIUM' if score <= bounds[1] else 'HIGH'
        else:
            score, band = None, 'UNKNOWN'
        scores.append(score)
        bands.append(band)
    valid = [(1 - c, v) for c, v in markers.values() if number(c) and number(v) and 0 < c <= 1 and 0 <= v < 1]
    require(len(valid) == context['marker_count'] and all(np.array_equal(np.sort(np.asarray(valid)[:, i]), refs[i]) for i in range(2)),
            'Frozen calibration is not the reconstructed development-marker distribution')
    # Reuse frozen bounds, do not refit thresholds or any evaluation classifier.
    unique_bands = {}
    for row, band in zip(master, bands):
        unique_bands[row['CAD.marker_run_id']] = band
    counts = [{'Complexity': b, 'Development lays': bands.count(b), 'Unique marker runs': list(unique_bands.values()).count(b),
               'Evidence': 'Frozen final-development calibration; not outer-test band assignment'}
              for b in ('LOW', 'MEDIUM', 'HIGH', 'UNKNOWN')]
    write_csv('features/complexity_population.csv', counts)
    write_json('features/complexity_calibration.json', {'lower_boundary': bounds[0], 'upper_boundary': bounds[1],
        'reference_markers': context['marker_count'], 'formula': '(right_ECDF(1-compactness) + right_ECDF(concavity))/2',
        'weighting': 'Equal unique valid training marker runs', 'threshold_rule': 'Linear training marker-score tertiles',
        'comparisons': 'LOW <= lower; MEDIUM <= upper; HIGH > upper; invalid -> UNKNOWN',
        'limitation': 'Historical CAD definitions do not independently verify HPG boundaries, holes or averaging equivalence'})
    bar_chart([r['Complexity'] for r in counts], [r['Unique marker runs'] for r in counts],
              'Development markers by complexity', 'Unique marker runs', 'marker_complexity_counts')
    return bands


def target_analysis(evidence, master, bands):
    import numpy as np
    import pandas as pd
    register = evidence.json('stages/03_target_validation/results/target_definition_register.json')
    require(any(t['source'] == 'OPS' and t['column'] == 'actual_waste_pct' for t in register['targets']),
            'Cutting-lay target definition unavailable')
    valid, invalid_count, missing_count = [], 0, 0
    for row in master:
        fraction, value = row['OPS.actual_waste_pct'], row['target_waste_pp']
        if missing(fraction):
            missing_count += 1
        elif not number(fraction) or not 0 <= fraction <= 1 or not number(value):
            invalid_count += 1
        else:
            valid.append(value)
    summary = {**stats(valid), 'p90': float(np.quantile(valid, .90)), 'p95': float(np.quantile(valid, .95)),
               'skewness_sample_adjusted': float(pd.Series(valid).skew()), 'missing': missing_count,
               'invalid': invalid_count, 'unit': 'Percentage points', 'grain': 'Cutting lay',
               'target': 'Recorded waste fraction multiplied by 100 once', 'evidence': 'Lay master and target register'}
    write_json('dataset_profiles/target_statistics.json', summary)
    grouped = []
    for band in ('LOW', 'MEDIUM', 'HIGH', 'UNKNOWN'):
        values = [r['target_waste_pp'] for r, b in zip(master, bands) if b == band and number(r['target_waste_pp'])]
        grouped.append({'Complexity': band, **stats(values), 'Unit': 'Percentage points',
                        'Evidence': 'Development lays; frozen final-development bands; descriptive only'})
    write_csv('dataset_profiles/target_by_complexity.csv', grouped)
    plt = plot_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(valid, bins=30, color='#087F8C', edgecolor='white')
    ax.set(title='Recorded waste distribution', xlabel='Recorded waste (%)', ylabel='Cutting lays')
    savefig(fig, 'recorded_waste_histogram')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.boxplot(valid, vert=False)
    ax.set(title='Recorded waste', xlabel='Recorded waste (%)', yticks=[])
    savefig(fig, 'recorded_waste_boxplot')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    selected = [b for b in ('LOW', 'MEDIUM', 'HIGH', 'UNKNOWN') if b in bands]
    ax.boxplot([[r['target_waste_pp'] for r, b in zip(master, bands) if b == band] for band in selected], tick_labels=selected)
    ax.set(title='Recorded waste by development complexity', xlabel='Complexity', ylabel='Recorded waste (%)')
    savefig(fig, 'waste_by_complexity')
    plt.close(fig)
    return summary


def transformations(evidence):
    registry = evidence.csv('stages/05_feature_registry/results/full_feature_registry.csv')
    engineered = evidence.csv('stages/06_feature_engineering/results/engineered_feature_registry.csv')
    write_csv('features/source_field_eligibility.csv', [{k: r[k] for k in ('master_column', 'source', 'classification',
        'approved_predictor', 'availability_timing', 'meaning_and_units', 'leakage_risk', 'direct_dependencies', 'transitive_dependencies')}
        for r in registry])
    write_csv('features/engineering_definitions.csv', [{k: r[k] for k in ('feature', 'historical_formula', 'inputs', 'unit',
        'input_source_dependencies', 'release_status', 'missing_input_policy', 'safety_guards')} for r in engineered])
    techniques = [
        ('Numeric types', 'Strict genuine finite numeric types; blanks become missing; no numeric-string/boolean substitution', 'Saved source normalizer'),
        ('Numeric missingness', 'Training median; missing indicators; all-empty columns retained before train-only pruning', 'Saved numeric imputer'),
        ('Categorical missingness', 'Constant missing token; typed text/number prefixes remain distinct', 'Saved categorical imputer'),
        ('Categorical encoding', 'Training-only one-hot encoding; unseen categories ignored', 'Saved one-hot encoder'),
        ('Scaling', 'ElasticNet numeric columns and numeric indicators standardized; trees unscaled', 'Saved numeric transformer'),
        ('Encoded pruning', 'Remove exact training constants and exact duplicate encoded columns before estimator fitting', 'Saved pruning indices'),
        ('Dates', 'No date-to-predictor transform in the saved source schema; source dates profiled descriptively', 'Candidate inventory and source schema'),
        ('Derived features', 'Deterministic planning definitions; missing dependencies remain missing; structural size-slot assumptions disclosed', 'Engineering registry'),
        ('Complexity', 'Unique training marker right-ECDF ranks, equal descriptor weights, training marker-score tertiles', 'Complexity transformer and saved context'),
        ('Scope', 'Imputation, encoding, scaling and pruning learned only from actual estimator training rows', 'Exploratory runtime and task manifests'),
        ('Safety', 'Targets and known prohibited post-cut dependencies blocked mechanically; unknown timing not independently approved', 'Assumptions/evidence manifest'),
    ]
    write_csv('preprocessing/transformation_evidence.csv', [
        {'Technique': name, 'Implementation': rule, 'Evidence': source,
         'Inspection scope': 'Code evidence; fitted specialist metadata checked separately by coefficient audit'}
        for name, rule, source in techniques])
    for path in ('shared/preprocessing_complexity.py', 'stages/11_model_training/historical06h.py',
                 'stages/11_model_training/exploratory_runtime.py', 'shared/features06h.py',
                 'stages/11_model_training/primary_evaluation.py', 'stages/03_target_validation/run.py'):
        evidence.path(path)


def evaluation(evidence, master):
    import numpy as np
    _, _, assumptions = final_evidence(evidence)
    nested = evidence.json(RUN_REL + '/nested_results.json')
    require(nested['outer_labels_used_for_selection'] is False and nested['target'] == 'PERCENTAGE_POINTS',
            'Nested evaluation provenance/units differ')
    oof = evidence.json(RUN_REL + '/outer_oof.json')
    splits = evidence.json(SPLIT + 'outer_folds.json')
    split_manifest = evidence.json(SPLIT + 'manifest.json')
    require(evidence.used[SPLIT + 'outer_folds.json'] == split_manifest['split_fingerprint']['sha256'],
            'Outer split fingerprint mismatch')
    assignments = evidence.jsonl(SPLIT + 'lay_fold_assignments.jsonl')
    require(evidence.used[SPLIT + 'lay_fold_assignments.jsonl'] == split_manifest['assignment_fingerprint']['sha256'],
            'Assignment fingerprint mismatch')
    by_index = {r['row_index']: r for r in assignments}
    require(len(by_index) == len(assignments) == len(master) and set(by_index) == set(range(len(master))),
            'Assignment/master row coverage mismatch')
    for i, row in by_index.items():
        require(row['lay_id'] == master[i]['OPS.lay_id'] and row['order_id'] == master[i]['OPS.order_id'],
                'Assignment/master identity mismatch')
    all_test = []
    isolation = []
    inner = evidence.json('artifacts/stage09_inner_grouped_cv/inner_folds.json')
    require(len(splits['folds']) == 5 and len(inner['plans']) == 5, 'Five outer partitions required')
    for fold in splits['folds']:
        train, test = set(fold['train_indices']), set(fold['test_indices'])
        require(not train & test and train | test == set(by_index), 'Outer partition coverage/overlap')
        for field in ('group_id', 'order_id'):
            require(not {by_index[i][field] for i in train} & {by_index[i][field] for i in test},
                    'Observed outer identity leakage: ' + field)
        require(not {master[i]['CAD.marker_run_id'] for i in train} & {master[i]['CAD.marker_run_id'] for i in test},
                'Outer marker-run leakage')
        require(all(by_index[i]['test_fold'] == fold['fold'] for i in test), 'Assignment/fold mismatch')
        plan = next(p for p in inner['plans'] if p['outer_fold'] == fold['fold'])
        require(len(plan['inner_folds']) == 3, 'Three inner partitions required')
        inner_validation = []
        for partition in plan['inner_folds']:
            tr, va = set(partition['train_indices']), set(partition['validation_indices'])
            require(not tr & va and tr | va == train and not (tr | va) & test, 'Inner/outer scope contamination')
            for field in ('group_id', 'order_id'):
                require(not {by_index[i][field] for i in tr} & {by_index[i][field] for i in va},
                        'Inner identity overlap: ' + field)
            require(not {master[i]['CAD.marker_run_id'] for i in tr} & {master[i]['CAD.marker_run_id'] for i in va},
                    'Inner marker-run overlap')
            inner_validation.extend(va)
        require(len(inner_validation) == len(set(inner_validation)) == len(train) and set(inner_validation) == train,
                'Inner validation coverage mismatch')
        all_test.extend(test)
        isolation.append({'Outer fold': fold['fold'], 'Training lays': len(train), 'Held-out lays': len(test),
                          'Group overlap': 0, 'Order overlap': 0, 'Marker overlap': 0,
                          'Evidence': 'Saved outer and inner assignments; observed identifiers only'})
    indices = oof['indices']
    require(len(indices) == len(set(indices)) == len(master) and set(indices) == set(all_test), 'OOF coverage mismatch')
    require(len(oof['bands']) == len(indices), 'OOF band alignment mismatch')
    positions = {index: j for j, index in enumerate(indices)}
    import hashlib
    import json
    for split in splits['folds']:
        fold = split['fold']
        saved_fold = evidence.json(RUN_REL + f'/outer_{fold}.json')
        locked = evidence.json(RUN_REL + f'/locked_selection_{fold}.json')
        require(saved_fold['test_indices'] == split['test_indices'] and locked['outer_labels_used'] is False
                and saved_fold['outer_labels_used_for_selection'] is False
                and saved_fold['selection'] == locked['selection'], 'Fold output/locked selection mismatch')
        require(saved_fold['selection_sha256'] == hashlib.sha256(
            json.dumps(locked, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
            'Locked-selection fingerprint mismatch')
        loc = [positions[i] for i in saved_fold['test_indices']]
        require(saved_fold['bands'] == [oof['bands'][j] for j in loc], 'Pooled/fold complexity mismatch')
        for key in LABELS:
            require(saved_fold['predictions'][key] == [oof['predictions'][key][j] for j in loc],
                    'Pooled/fold prediction mismatch')
    target = np.array([master[i]['target_waste_pp'] for i in indices], float)
    groups = np.array([by_index[i]['group_id'] for i in indices])
    bands = np.array(oof['bands'])  # Fold-local bands, never substitute final-development bands.
    rows, errors = [], []
    for key, label in LABELS.items():
        pred = np.array(oof['predictions'][key], float)
        require(pred.shape == target.shape and np.isfinite(pred).all() and ((0 <= pred) & (pred <= 100)).all(),
                'Invalid saved outer prediction vector')
        for band in ('overall', 'LOW', 'MEDIUM', 'HIGH', 'UNKNOWN'):
            mask = np.ones(len(indices), bool) if band == 'overall' else bands == band
            if not mask.any():
                continue
            yy, pp = target[mask], pred[mask]
            residual = yy - pp
            mae, rmse = float(abs(residual).mean()), float(np.sqrt((residual ** 2).mean()))
            r2 = float(1 - (residual ** 2).sum() / ((yy - yy.mean()) ** 2).sum()) if len(yy) > 1 and yy.var() > 0 else None
            saved = nested['performance'][key][band]
            require(math.isclose(mae, saved['mae'], abs_tol=1e-10) and math.isclose(rmse, saved['rmse'], abs_tol=1e-10)
                    and len(yy) == saved['lays'] and len(set(groups[mask])) == saved['groups'], 'Saved metric replay mismatch')
            require(r2 is None or math.isclose(r2, nested['r2'][key][band], abs_tol=1e-10), 'Saved R-squared mismatch')
            rows.append({'Strategy': label, 'Complexity': 'All' if band == 'overall' else band, 'MAE (pp)': saved['mae'],
                'RMSE (pp)': saved['rmse'], 'R-squared': nested['r2'][key][band], 'Lays': saved['lays'], 'Groups': saved['groups'],
                'Validation': 'Five outer grouped folds; three inner grouped folds', 'Evidence': 'Saved nested performance and authenticated outer predictions'})
            errors.append({'Strategy': label, 'Complexity': band, 'Mean underprediction (pp)': float(np.maximum(residual, 0).mean()),
                'Mean overprediction (pp)': float(np.maximum(-residual, 0).mean()), 'Underprediction count': int((residual > 0).sum()),
                'Overprediction count': int((residual < 0).sum()), 'Exact matches': int((residual == 0).sum()),
                'Median absolute error (pp)': float(np.median(abs(residual))), 'Maximum absolute error (pp)': float(abs(residual).max()),
                'Evidence': 'Saved paired outer-held-out targets and predictions'})
        plt = plot_style()
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        # Rasterize scatter points in the SVG; export no row-level table or factory IDs.
        axes[0].scatter(target, pred, s=5, alpha=.2, color='#087F8C', rasterized=True)
        lo, hi = min(target.min(), pred.min()), max(target.max(), pred.max())
        axes[0].plot([lo, hi], [lo, hi], color='#142D4E', linestyle='--')
        axes[0].set(xlabel='Actual recorded waste (%)', ylabel='Predicted recorded waste (%)')
        axes[1].hist(target - pred, bins=35, color='#087F8C', edgecolor='white')
        axes[1].set(xlabel='Actual − predicted (pp)', ylabel='Cutting lays')
        axes[2].scatter(pred, target - pred, s=5, alpha=.2, color='#087F8C', rasterized=True)
        axes[2].axhline(0, color='#142D4E', linestyle='--')
        axes[2].set(xlabel='Predicted recorded waste (%)', ylabel='Actual − predicted (pp)')
        fig.suptitle(label + ': outer-held-out errors')
        savefig(fig, 'errors_' + key.replace('/', '_').lower())
        plt.close(fig)
    write_csv('evaluation/outer_performance.csv', rows)
    write_csv('evaluation/error_analysis.csv', errors)
    write_csv('evaluation/split_isolation.csv', isolation)
    paired_rows = []
    for key, values in nested['paired'].items():
        for band, value in values.items():
            ci = value.get('ci')
            paired_rows.append({'Comparison': 'Complexity-conditioned specialists minus ' + LABELS.get(key, key),
                'Complexity': band, 'MAE difference (pp)': value.get('mae_difference'),
                'Lower 95% (pp)': ci.get('lower_95') if ci else None,
                'Upper 95% (pp)': ci.get('upper_95') if ci else None,
                'One-sided upper 95% (pp)': ci.get('one_sided_upper_95') if ci else None,
                'Evidence': 'Saved dependency-group bootstrap; conditional on fitted outer OOF models'})
    write_csv('evaluation/saved_paired_differences.csv', paired_rows)
    summary = [r for r in rows if r['Complexity'] == 'All']
    bar_chart([r['Strategy'].replace(' / ', '\n') for r in summary], [r['MAE (pp)'] for r in summary],
              'Outer-held-out model comparison', 'MAE (percentage points)', 'outer_model_comparison')
    plt = plot_style()
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(3)
    for j, key in enumerate(('Median', 'GlobalFixed', 'JointSpecialist')):
        values = [nested['performance'][key][band]['mae'] for band in ('LOW', 'MEDIUM', 'HIGH')]
        ax.bar(x + (j - 1) * .25, values, width=.25, label=LABELS[key])
    ax.set(xticks=x, xticklabels=['LOW', 'MEDIUM', 'HIGH'], ylabel='MAE (percentage points)', title='Outer-held-out error by complexity')
    ax.legend(fontsize=8)
    savefig(fig, 'outer_band_mae')
    plt.close(fig)
    return summary


def relationships(evidence, master):
    import numpy as np
    import pandas as pd
    # Descriptive questions declared independently of measured correlation strength.
    candidates = ['ERP.primary_fabric_gsm', 'ERP.primary_fabric_width_cm', 'CAD.marker_length_m',
                  'CAD.planned_plies', 'OPS.approved_defect_allowance_pct', 'CAD.marker_efficiency_pct',
                  'CAD.mean_piece_compactness', 'CAD.mean_piece_concavity']
    registry = {r['master_column']: r for r in evidence.csv('stages/05_feature_registry/results/full_feature_registry.csv')}
    eligible = []
    skipped = []
    for name in candidates:
        item = registry.get(name)
        if item is None or item['classification'] in ('TARGET_ONLY', 'POSTCUT_PROHIBITED', 'ID_GROUP_ONLY'):
            skipped.append({'Feature': name, 'Reason': 'Absent, outcome, post-cut or identifier role'})
        else:
            eligible.append(name)
    frame = pd.DataFrame({name: [r[name] if number(r.get(name)) else np.nan for r in master] for name in eligible})
    target = np.array([r['target_waste_pp'] for r in master])
    corr = frame.corr(method='pearson', min_periods=3)
    pair_rows = []
    for left in eligible:
        for right in eligible:
            paired_n = int(frame[[left, right]].notna().all(axis=1).sum())
            val = corr.loc[left, right]
            pair_rows.append({'Left feature': left, 'Right feature': right, 'Pearson r': float(val) if pd.notna(val) else None,
                'Paired lays': paired_n, 'Availability': 'Candidate timing remains unverified',
                'Evidence': 'Correctly joined lay master; descriptive lay-weighted association'})
    write_csv('features/correlations.csv', pair_rows)
    write_csv('features/relationship_exclusions.csv', skipped, ['Feature', 'Reason'])
    plt = plot_style()
    if eligible:
        fig, ax = plt.subplots(figsize=(10, 8))
        image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap='BrBG')
        ax.set(xticks=range(len(eligible)), yticks=range(len(eligible)), xticklabels=eligible, yticklabels=eligible,
               title='Candidate predictor correlations: descriptive only')
        plt.setp(ax.get_xticklabels(), rotation=55, ha='right')
        fig.colorbar(image, ax=ax, label='Pearson correlation')
        savefig(fig, 'candidate_correlations')
        plt.close(fig)
        fig, axes = plt.subplots(math.ceil(len(eligible) / 3), 3, figsize=(13, math.ceil(len(eligible) / 3) * 3.4), squeeze=False)
        for ax, name in zip(axes.flat, eligible):
            mask = frame[name].notna().to_numpy()
            ax.scatter(frame[name][mask], target[mask], s=4, alpha=.15, color='#087F8C', rasterized=True)
            ax.set(xlabel=name, ylabel='Recorded waste (%)', title=f'Paired lays: {int(mask.sum())}')
        for ax in list(axes.flat)[len(eligible):]:
            ax.axis('off')
        savefig(fig, 'candidate_target_relationships')
        plt.close(fig)
    evidence.notes.append('Correlations are descriptive, pairwise complete, repeated at lay grain; source-level replication, group dependence, confounding and unverified timing prevent causal/feature-importance claims. No feature selection performed.')


def sufficiency(evidence):
    _, final, assumptions = final_evidence(evidence)
    rows, candidates, grids, sets, set_summary = [], [], [], [], []
    protocol = assumptions['historical_protocol']
    for band in ('LOW', 'MEDIUM', 'HIGH'):
        decision = final['selection']['specialist']['decisions'][band]
        ref, choice = decision['reference'], decision['choice']
        require(choice is not None and choice['qualifies'] is True, 'Unsupported final-development choice')
        rows.append({'Complexity': band, 'Best reference': ref['model'] + ' / ' + ref['arm'],
            'Reference MAE (pp)': ref['inner_mae'], 'Selected model': choice['model'], 'Selected source set': choice['arm'],
            'Predictor sources': ' + '.join(choice['predictor_sources']), 'Predictor source count': choice['predictor_count'],
            'Acquired source count': choice['acquired_count'], 'Selected MAE (pp)': choice['inner_mae'],
            'Upper one-sided 95% penalty (pp)': choice['paired_ci']['one_sided_upper_95'],
            'Margin (pp)': protocol['protocol06h']['margin_pp'], 'Evidence': 'Final-development grouped validation; not outer-held-out performance'})
        for candidate in decision['candidates']:
            candidates.append({'Complexity': band, 'Algorithm': candidate['model'], 'Source set': candidate['arm'],
                'Setting index': candidate['setting'], 'Inner MAE (pp)': candidate['inner_mae'],
                'Upper penalty (pp)': candidate['paired_ci']['one_sided_upper_95'], 'Qualifies': candidate['qualifies'],
                'Predictor source count': candidate['predictor_count'], 'Evidence': 'Saved final-development selection'})
    for model, settings in protocol['inherited06c']['models'].items():
        for i, params in enumerate(settings):
            grids.append({'Algorithm': model, 'Setting index': i, **params,
                          **protocol['inherited06c']['models_fixed_options'][model], 'Evidence': 'Archived training protocol'})
    metrics = evidence.json('stages/07_source_sets/results/metrics.json')
    require(assumptions['source_sets'] == metrics['source_sets_in_original_s7_order'], 'Frozen source inventory differs')
    require(len(assumptions['candidate_names']) == len(set(assumptions['candidate_names'])) == 120,
            'Full historical candidate inventory changed')
    for arm, names in assumptions['source_sets'].items():
        dependencies = sorted({dependency.split('.')[0] for name in names
                               for dependency in assumptions['transitive_dependencies'][name]})
        require(set(dependencies) <= {'ERP', 'CAD', 'OPS'}, 'Unknown source dependency')
        set_summary.append({'Source set': arm, 'Candidate feature slots': len(names),
            'Predictor source dependencies': ' + '.join(dependencies),
            'Predictor source blocks': len(dependencies),
            'Acquisition including CAD complexity': ' + '.join(sorted(set(dependencies) | {'CAD'})),
            'Evidence': 'Frozen feature membership and complete transitive dependency registry'})
        for index, feature in enumerate(names):
            sets.append({'Source set': arm, 'Ordered slot': index, 'Feature': feature,
                         'Dependencies': '|'.join(assumptions['transitive_dependencies'][feature]),
                         'Evidence': 'Frozen candidate inventory; unverified timing remains unapproved'})
    write_csv('features/source_inventory.csv', sets)
    write_csv('features/source_set_summary.csv', set_summary)
    write_csv('evaluation/hyperparameter_settings.csv', grids)
    write_csv('evaluation/development_source_sufficiency.csv', rows)
    write_csv('evaluation/development_all_candidates.csv', candidates)
    plt = plot_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    x = __import__('numpy').arange(3)
    for offset, label, key in ((-.18, 'Best-error reference', 'Reference MAE (pp)'), (.18, 'Minimum-source choice', 'Selected MAE (pp)')):
        bars = ax.bar(x + offset, [r[key] for r in rows], width=.36, label=label)
        ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set(xticks=x, xticklabels=[r['Complexity'] for r in rows], ylabel='Development-validation MAE (pp)', title='Minimum-source selection')
    ax.margins(y=.2)
    ax.legend(fontsize=9)
    savefig(fig, 'development_source_mae')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([r['Complexity'] for r in rows], [r['Upper one-sided 95% penalty (pp)'] for r in rows], color='#087F8C')
    ax.bar_label(bars, fmt='%.6f', padding=3)
    ax.axhline(protocol['protocol06h']['margin_pp'], color='#E4A75A', linestyle='--', label='Prespecified margin')
    ax.set(title='Development-validation source penalty', ylabel='One-sided 95% upper MAE penalty (pp)', ylim=(0, .65))
    ax.legend()
    savefig(fig, 'source_penalty_bound')
    plt.close(fig)
    write_json('documentation/generated/selection_protocol.json', {'selection': protocol['protocol06h'],
        'support': protocol['protocol06h']['support'], 'uncertainty': protocol['protocol06h']['uncertainty'],
        'scope': 'Exploratory, conditional on saved fitted OOF models; no new bootstrap or selection performed'})
    return rows


def artifact_inventory(evidence):
    """Metadata inventory only: no joblib deserialization or prediction here."""
    from evidence_common import sha
    records = []
    for directory in ('artifacts', 'stages', 'configs', 'shared', 'logs'):
        for path in sorted((WORK / directory).rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or '.ipynb_checkpoints' in path.parts:
                continue
            relative = path.relative_to(WORK).as_posix()
            size = path.stat().st_size
            records.append({'path': relative, 'bytes': size, 'kind': path.suffix,
                            'inspection': 'File metadata only; existence does not establish shared population'})
    write_csv('documentation/generated/physical_artifact_inventory.csv', records)
    write_json('documentation/generated/archive_reference_status.json', {
        'current_research_readme': 'Setup-era scaffold is stale; later completion artifacts are authoritative for actual execution.',
        'historical_subdirectory_exists': (WORK / 'historical').exists(),
        'original_builder_present_at_claimed_location': (WORK / 'historical/build_task06d_findings.py').is_file(),
        'interpretation': 'Missing archival sources remain an archival provenance limitation. This evidence package uses separately pinned current saved artifacts; it does not replace expected archival hashes.',
    })
    # Verify representative saved algorithm bundles exist, without importing them.
    from evidence_common import HERE, raw_json
    inspected = raw_json(HERE / 'source_evidence.json')['representative_checkpoints']
    for algorithm, item in inspected.items():
        path = WORK / RUN_REL / item['checkpoint'] / 'model.joblib'
        require(path.is_file(), 'MISSING_FILE: saved ' + algorithm + ' representative model')
        require(sha(path) == item['model_hash'], 'HASH_MISMATCH: representative ' + algorithm + ' model')
    write_json('documentation/generated/model_family_inventory.json', inspected)
    evidence.notes.append('The physical inventory is filename/metadata evidence, not validation of every checkpoint. Only specified final and representative bundles are fingerprint-checked; unrelated optimization artifacts are not pooled into this study.')


def report(results, blocked):
    sections = [
        ('Dataset Overview', 'Original source records are profiled separately at order, marker-run and cutting-lay grain. Fully blank worksheet rows are layout, not observations.'),
        ('Data Cleaning and Missing Values', 'Missingness denominators use populated source records. No imputation, outlier deletion or source cleaning occurs in this analysis. IQR fences are Q1 − 1.5 IQR and Q3 + 1.5 IQR; zero IQR is reported without arbitrary adjustment.'),
        ('Data Integration', 'Cutting lays reference unique marker runs and orders. Null keys, unmatched references, shared-identifier conflicts and row multiplication are checked. A smaller archived cohort is not reproduced by deleting an arbitrary number of current observations.'),
        ('Data Preprocessing', 'Numeric median imputation, indicators, categorical missing tokens, one-hot encoding, ElasticNet numeric scaling and exact encoded constant/duplicate pruning were learned within actual estimator training partitions. See the transformation evidence and fitted specialist metadata.'),
        ('Feature Engineering', 'Source fields, candidate slots, pre-pruning encoded columns, fitted columns and nonzero coefficients are different counts. The complete candidate inventory is preserved. Derived planning formulas are copied from the saved engineering registry; no new predictive feature is created.'),
        ('Target Variable Analysis', 'The cutting-lay target is the recorded OPS waste fraction multiplied by 100 once. Errors are in percentage points. The physical numerator, denominator and irrecoverable-discarded accounting are not independently established. ERP order targets are not substituted.'),
        ('Exploratory Data Analysis', 'Associations use aligned lay records and pairwise valid numeric values. Repeated source values across lays, unverified timing, missingness, group dependence and confounding limit interpretation. No correlation-based feature selection or causal claim is made.'),
        ('ElasticNet Coefficient Audit', 'Alpha is the overall penalty strength; l1_ratio apportions L1 and L2 penalties. Exact-zero coefficients and near-zero nonzero coefficients are counted separately. Encoded columns removed before fitting are not counted as zero fitted coefficients. Zero coefficients do not prove scientific irrelevance.'),
        ('Model Comparison', 'Outer-held-out results evaluate the fold-specific selection procedure. Final specialist bundles were refitted on development data and have no new independent test. R-squared is not percentage prediction accuracy. Saved clipped predictions are used without generating new predictions.'),
        ('Complexity-Based Source Sufficiency', 'Development validation selects the best-error reference among tuned candidates and the fewest predictor-source blocks whose saved one-sided group-bootstrap upper MAE penalty is at most the prespecified margin. Upstream CAD acquisition is still required for complexity even when CAD is absent from model X.'),
        ('Limitations and Unverified Claims', 'Results are exploratory, not factory-validated. Source identity is user-confirmed; independent extraction provenance, historical pre-cut timing, provisional dependency groups, target accounting and HPG-to-CAD metric equivalence remain limited. Conditional bootstrap does not cover full model-refit uncertainty or multiple comparisons. No additional novelty experiment is certified by this package.'),
        ('Recommended Figures and Tables for the Report', 'Use dataset overview/missingness, join cardinality and integration diagram, recorded-waste distribution, fitted coefficient comparison and magnitude figures, outer-held-out model comparison and error diagnostics, and development source-sufficiency tables and penalty bounds. Keep development selection separate from outer evaluation.'),
    ]
    text = '# Research data analysis evidence\n\nExploratory results — not factory-validated.\n\n'
    for i, (heading, body) in enumerate(sections, 1):
        text += f'## {i}. {heading}\n\n{body}\n\n'
        key = {1: 'profiles', 3: 'integration', 6: 'target', 8: 'elasticnet', 9: 'evaluation', 10: 'sufficiency'}.get(i)
        if key in results:
            data = results[key]
            if isinstance(data, list) and data:
                columns = {'profiles': ['Dataset', 'Populated records', 'Columns', 'Fully blank worksheet rows'],
                    'integration': ['Relationship', 'Child records', 'Unmatched child records', 'Unreferenced parents'],
                    'elasticnet': ['Complexity', 'Source set', 'Alpha (lambda)', 'Fitted columns', 'Exact zero', 'Nonzero'],
                    'evaluation': ['Strategy', 'MAE (pp)', 'RMSE (pp)', 'R-squared', 'Lays'],
                    'sufficiency': ['Complexity', 'Best reference', 'Reference MAE (pp)', 'Selected source set', 'Selected MAE (pp)', 'Upper one-sided 95% penalty (pp)']}[key]
                text += markdown_table(data, columns) + '\n\n'
        elif key:
            text += 'Evidence not generated in this invocation. See execution status before quoting a result.\n\n'
    output('documentation/generated/master_evidence_summary.md').write_text(text, encoding='utf-8')
    write_json('documentation/generated/execution_status.json', {'completed_sections': sorted(results), 'blocked_sections': blocked,
               'models_fitted': 0, 'new_predictions': 0, 'note': 'Outputs from earlier invocations are not proof a blocked section passed now.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--section', choices=('all', 'profiles', 'elasticnet', 'evaluation'), default='all')
    args = parser.parse_args()
    evidence, results, blocked = Evidence(), {}, []

    def attempt(name, fn):
        try:
            results[name] = fn()
        except (ValueError, OSError, ImportError, KeyError, TypeError) as exc:
            blocked.append({'section': name, 'error_type': type(exc).__name__, 'reason': str(exc)})
            print(f'BLOCKED {name}: {exc}')

    if args.section in ('all', 'profiles'):
        attempt('artifact_inventory', lambda: artifact_inventory(evidence))
        raw = master = bands = None
        try:
            raw = load_originals(evidence)
            master = master_data(evidence)
        except (ValueError, OSError, ImportError, KeyError) as exc:
            blocked.append({'section': 'data_inputs', 'reason': str(exc)})
        if raw is not None:
            attempt('profiles', lambda: profiles(evidence, raw))
        if master is not None:
            if raw is not None:
                attempt('integration', lambda: integration(evidence, raw, master))
            try:
                bands = complexity(evidence, master)
                results['complexity'] = 'Generated'
            except (ValueError, OSError, ImportError, KeyError) as exc:
                blocked.append({'section': 'complexity', 'reason': str(exc)})
            if bands is not None:
                attempt('target', lambda: target_analysis(evidence, master, bands))
            attempt('relationships', lambda: relationships(evidence, master))
        attempt('transformations', lambda: transformations(evidence))
        attempt('sufficiency', lambda: sufficiency(evidence))
    if args.section in ('all', 'evaluation'):
        attempt('evaluation', lambda: evaluation(evidence, master_data(evidence)))
    if args.section in ('all', 'elasticnet'):
        from audit_elasticnet import audit
        attempt('elasticnet', lambda: audit(evidence))
    evidence.finish()
    report(results, blocked)
    print('Evidence outputs saved under report_evidence. No model fit or prediction was executed.')
    return 2 if blocked else 0


if __name__ == '__main__':
    raise SystemExit(main())
