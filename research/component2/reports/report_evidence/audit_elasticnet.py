"""Inspect authenticated fitted ElasticNet bundles; never fit or predict.

Run manually in the original model environment. Pickle deserialization is limited
to hash-verified, locally trusted final bundles. It is never attempted at import.
"""
import argparse
import hashlib
import importlib.metadata
import json
import sys
import warnings
from evidence_common import (Evidence, WORK, RUN, RUN_REL, require, sha, raw_json,
                             write_csv, write_json, output, final_evidence,
                             markdown_table, plot_style, savefig, HERE)


def encoded_mapping(preprocessor, features):
    """Map each encoded column BEFORE pruning, using the fitted transformer."""
    pipeline = preprocessor.pipeline_
    require(list(pipeline.named_steps) == ['source', 'columns', 'prune'],
            'Unsupported saved pipeline structure')
    columns = pipeline.named_steps['columns']
    numeric = list(preprocessor.numeric)
    categorical = [f for f in features if f not in numeric]
    require(list(preprocessor.columns) == features and len(set(features)) == len(features),
            'Saved source feature order mismatch')
    numeric_pipeline = columns.named_transformers_['numeric']
    imputer = numeric_pipeline.named_steps['missing']
    encoder = columns.named_transformers_['category'].named_steps['encode']
    require(imputer.keep_empty_features and imputer.add_indicator,
            'Unexpected missing-value indicator/empty-column contract')
    require(encoder.drop is None and encoder.min_frequency is None and encoder.max_categories is None,
            'Unsupported categorical grouping contract; cannot infer mapping')
    mapping = [(f, 'numeric') for f in numeric]
    mapping += [(numeric[int(i)], 'missing_indicator') for i in imputer.indicator_.features_]
    require(len(encoder.categories_) == len(categorical), 'Categorical width mismatch')
    for feature, categories in zip(categorical, encoder.categories_):
        mapping.extend((feature, 'one_hot') for _ in categories)
    names = [str(n) for n in columns.get_feature_names_out()]
    require(len(names) == len(mapping), 'Encoded feature-name mapping mismatch')
    prune = pipeline.named_steps['prune']
    keep = [int(i) for i in prune.keep_]
    require(len(keep) == len(set(keep)) and all(0 <= i < len(names) for i in keep),
            'Invalid saved pruning indices')
    require(prune.n_features_in_ == len(names), 'Pre-pruning width mismatch')
    return names, mapping, keep, prune.reasons_


def audit(evidence, near_zero=1e-10):
    import numpy as np
    completion, final, assumptions = final_evidence(evidence)
    # Refuse silent cross-version pickle migration. No pip installation performed.
    versions = assumptions['runtime_versions']
    for package in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib'):
        require(importlib.metadata.version(package) == versions[package],
                f'Use original model environment: {package}=={versions[package]} required')
    original_pins = {key.replace('\\', '/'): value for key, value in assumptions['input_fingerprints'].items()}
    for relative in ('shared/preprocessing_complexity.py', 'stages/11_model_training/historical06h.py',
                     'stages/11_model_training/exploratory_runtime.py', 'stages/11_model_training/training_core.py',
                     'stages/11_model_training/exploratory_safety.py'):
        require(relative in original_pins and sha(evidence.path(relative)) == original_pins[relative]['sha256'],
                'Original custom preprocessing class implementation differs: ' + relative)
    sys.path.insert(0, str(WORK / 'shared'))
    sys.path.insert(0, str(WORK / 'stages/11_model_training'))
    # Imports resolve original custom pickle classes only; no entry point called.
    import historical06h  # noqa: F401
    import exploratory_runtime  # noqa: F401
    import joblib
    from sklearn.exceptions import InconsistentVersionWarning
    from sklearn.linear_model import ElasticNet
    from sklearn.preprocessing import StandardScaler
    summaries, coefficients, pruning_rows, source_rows, parameters = [], [], [], [], []
    development = evidence.json(RUN_REL + '/development_splits.json')
    context = evidence.json(RUN_REL + '/final_context.json')
    model_pins = raw_json(HERE / 'source_evidence.json')['models']
    for band in ('LOW', 'MEDIUM', 'HIGH'):
        entry = final['models'][band]
        folder = RUN / entry['checkpoint']
        manifest_rel = RUN_REL + '/' + entry['checkpoint'] + '/manifest.json'
        manifest = evidence.json(manifest_rel)
        task = manifest['task']
        canonical = json.dumps(task, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        require(hashlib.sha256(canonical).hexdigest() == entry['checkpoint'], 'Checkpoint/task identity mismatch')
        require(task['phase'] == 'FINAL_SELECTED_INFERENCE_NOT_RESEARCH_CV'
                and task['outer_fold'] == 'DEVELOPMENT' and task['scope'] == band
                and task['model'] == 'ElasticNet' and not task['validation_indices']
                and not task['forbidden_indices'] and task['contract_sha'] == completion['contract_sha']
                and task['locked_selection_sha256'] == context['selection_sha256'],
                'Wrong final-refit task scope')
        require(task['source_set'] == entry['choice']['arm'] and task['setting'] == entry['choice']['setting'],
                'Final model/selection mismatch')
        require(task['features'] == assumptions['source_sets'][task['source_set']], 'Feature schema/order mismatch')
        train = task['train_indices']
        require(train and len(train) == len(set(train)) and set(train) <= set(development['outer_train_indices']),
                'Final training membership unavailable/duplicated')
        for filename, digest in manifest['files'].items():
            require(filename in ('model.joblib', 'predictions.json'), 'Unexpected checkpoint payload')
            verified = evidence.path(RUN_REL + '/' + entry['checkpoint'] + '/' + filename)
            require(sha(verified) == digest, 'Checkpoint payload HASH_MISMATCH: ' + filename)
        require(manifest['files']['model.joblib'] == model_pins[band]['model_sha256'],
                'Frozen model differs from inspected identity')
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            payload = joblib.load(folder / 'model.joblib')
        require(sha(folder / 'model.joblib') == model_pins[band]['model_sha256'],
                'Frozen model changed during read-only deserialization')
        require(payload['task'] == task and isinstance(payload['estimator'], ElasticNet), 'Model payload identity mismatch')
        p, estimator = payload['preprocessor'], payload['estimator']
        require(tuple(p.fit_indices_) == tuple(train) == tuple(p.train_indices)
                and not p.forbidden_indices, 'Fitted preprocessing training membership differs')
        names, mapping, keep, reasons = encoded_mapping(p, task['features'])
        coef = np.asarray(estimator.coef_, float)
        require(coef.ndim == 1 and len(coef) == len(keep) == estimator.n_features_in_
                and np.isfinite(coef).all(), 'Coefficient dimensions/nonfinite values')
        grid = assumptions['historical_protocol']['inherited06c']
        expected = {**grid['models_fixed_options']['ElasticNet'], **grid['models']['ElasticNet'][task['setting']],
                    'random_state': task['seed']}
        actual = estimator.get_params()
        require(all(actual[k] == v for k, v in expected.items()), 'Frozen ElasticNet parameters differ from saved grid')
        scaler = p.pipeline_.named_steps['columns'].named_transformers_['numeric'].named_steps['scale']
        require(isinstance(scaler, StandardScaler), 'Saved ElasticNet numeric scaling absent')
        require(np.isfinite(estimator.dual_gap_).all() and estimator.n_iter_ < estimator.max_iter,
                'Convergence metadata needs review; refusing a clean coefficient summary')
        local_rows = []
        for position, (j, value) in enumerate(zip(keep, coef)):
            source, kind = mapping[j]
            row = {'complexity': band, 'source_set': task['source_set'], 'coefficient_index': position,
                   'encoded_feature': names[j], 'source_feature': source, 'source': source.split('.')[0],
                   'encoding': kind, 'coefficient_pp_per_transformed_unit': float(value),
                   'absolute_coefficient': abs(float(value)), 'exact_zero': bool(value == 0),
                   'near_zero_nonzero': bool(0 < abs(value) <= near_zero), 'near_zero_tolerance': near_zero,
                   'evidence': 'Final fitted estimator and preprocessing', 'model_sha256': model_pins[band]['model_sha256']}
            local_rows.append(row)
        coefficients.extend(local_rows)
        for j, reason in sorted(reasons.items()):
            j = int(j)
            pruning_rows.append({'complexity': band, 'encoded_feature': names[j],
                                 'source_feature': mapping[j][0], 'reason': reason,
                                 'stage': 'Training-only encoded pruning before ElasticNet fitting'})
        for feature in task['features']:
            members = [r for r in local_rows if r['source_feature'] == feature]
            source_rows.append({'complexity': band, 'source_feature': feature, 'source': feature.split('.')[0],
                'retained_encoded_columns': len(members), 'exact_zero_columns': sum(r['exact_zero'] for r in members),
                'nonzero_columns': sum(not r['exact_zero'] for r in members),
                'status': 'All encoded columns pruned before fit' if not members else
                          'All retained coefficients zero' if all(r['exact_zero'] for r in members) else 'Has nonzero coefficient'})
        exact = int((coef == 0).sum())
        summaries.append({'Complexity': band, 'Source set': task['source_set'], 'Alpha (lambda)': actual['alpha'],
            'L1 ratio': actual['l1_ratio'], 'Source feature slots': len(task['features']),
            'Encoded before pruning': len(names), 'Pruned before fitting': len(names) - len(keep),
            'Fitted columns': len(coef), 'Exact zero': exact, 'Nonzero': len(coef) - exact,
            'Zero (%)': exact / len(coef) * 100, 'Near-zero nonzero': int(((abs(coef) <= near_zero) & (coef != 0)).sum()),
            'Intercept (pp)': float(estimator.intercept_), 'Training lays': len(train),
            'Iterations': int(estimator.n_iter_), 'Duality gap': float(estimator.dual_gap_),
            'Evidence': 'Final fitted estimator; no independent final-model test'})
        parameters.append({'complexity': band, 'parameters': actual, 'model_sha256': model_pins[band]['model_sha256'],
            'numeric_features': list(p.numeric), 'categorical_features': [f for f in task['features'] if f not in p.numeric],
            'ordered_source_features': task['features'], 'fitted_pipeline_steps': list(p.pipeline_.named_steps),
            'scaler': type(scaler).__name__, 'final_training_indices_sha256': hashlib.sha256(
                json.dumps(train, separators=(',', ':')).encode()).hexdigest()})
        write_csv(f'elasticnet/{band.lower()}_zero_coefficients.csv', [r for r in local_rows if r['exact_zero']], list(local_rows[0]))
        write_csv(f'elasticnet/{band.lower()}_nonzero_coefficients.csv', [r for r in local_rows if not r['exact_zero']], list(local_rows[0]))
        # Labels group OHE levels by source to avoid exposing factory category names in figures.
        top = sorted(local_rows, key=lambda r: r['absolute_coefficient'], reverse=True)[:15]
        plt = plot_style()
        fig, ax = plt.subplots(figsize=(10, 7))
        labels = [f"{r['source_feature']} [{r['encoding']} #{r['coefficient_index']}]" for r in top]
        values = [r['absolute_coefficient'] for r in top]
        bars = ax.barh(labels[::-1], values[::-1], color='#087F8C')
        ax.bar_label(bars, fmt='%.3f', padding=3)
        ax.set(title=band + ' complexity: largest coefficient magnitudes', xlabel='Absolute coefficient (pp per transformed unit)')
        ax.margins(x=.18)
        savefig(fig, band.lower() + '_elasticnet_coefficients')
        plt.close(fig)
    write_csv('elasticnet/coefficient_audit.csv', coefficients)
    write_csv('elasticnet/encoded_columns_pruned_before_fitting.csv', pruning_rows,
              ['complexity', 'encoded_feature', 'source_feature', 'reason', 'stage'])
    write_csv('elasticnet/source_feature_status.csv', source_rows)
    write_csv('elasticnet/specialist_comparison.csv', summaries)
    write_json('elasticnet/fitted_transformation_metadata.json', parameters)
    text = '''# ElasticNet regularization and coefficient audit

Exploratory results; not factory-validated. These are final development-refitted specialists, not independently tested model files.

The fitted objective is (1 / (2 n)) ||y - Xw||² + alpha × l1_ratio × ||w||₁ + (alpha × (1 - l1_ratio) / 2) ||w||²₂.
Here alpha is the overall regularization strength (often called lambda). L1 can set coefficients exactly to zero; L2 shrinks coefficients jointly.
Numeric values and numeric missingness indicators are standardized; one-hot columns are not standardized by the numeric scaler.
Encoded constants and exact duplicates are removed using training rows before fitting. Those removals are distinct from zero fitted coefficients.
Source slots, pre-pruning encoded columns, fitted columns, exact zeros and near-zero nonzeros are reported separately.

'''
    text += markdown_table(summaries, ['Complexity', 'Source set', 'Alpha (lambda)', 'L1 ratio', 'Source feature slots',
                                      'Fitted columns', 'Exact zero', 'Nonzero', 'Zero (%)'])
    text += '''

Zero coefficients are conditional on the saved encoding, scaling, penalty, correlated predictors and training cohort. They do not establish scientific irrelevance or causality.
Increasing alpha often increases shrinkage but no monotonic individual-feature claim is made. Only the two archived settings were tested in this study; this audit fits no regularization path.
Exact zero uses coefficient == 0. Near-zero nonzero uses 0 < absolute coefficient <= the recorded tolerance; it never replaces the exact-zero count.
OHE levels and missing indicators are mapped back to their original source features. A source is not eliminated merely because one category coefficient is zero.
All complete encoded names are in private local CSV outputs; figures use source names plus encoded-column indices.
'''
    output('elasticnet/panel_lambda_answer.md').write_text(text, encoding='utf-8')
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--near-zero', type=float, default=1e-10)
    args = parser.parse_args()
    require(0 < args.near_zero < 1, 'Invalid near-zero tolerance')
    evidence = Evidence()
    audit(evidence, args.near_zero)
    evidence.finish()
    print('Coefficient evidence saved under report_evidence/elasticnet. No fit or prediction performed.')


if __name__ == '__main__':
    main()
