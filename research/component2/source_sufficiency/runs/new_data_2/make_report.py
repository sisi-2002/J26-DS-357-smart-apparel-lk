"""Build runs/new_data_2/REPORT_TABLES.md + CSVs from the completed run (no refits)."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import newdata_inputs as ni

NEW = HERE / 'artifacts' / (sys.argv[1] if len(sys.argv) > 1 else 'primary_v1')
OLD = ni.WORK / 'artifacts/stage11_historical_exploratory/historical_06h_exploratory_v1'
BANDS = ['overall', 'LOW', 'MEDIUM', 'HIGH', 'UNKNOWN']
POLICIES = ['Median', 'GlobalFixed', 'JointGlobal', 'JointSpecialist', 'BestS7', 'MatchedS7Sensitivity']
MODELS = ['ElasticNet', 'RandomForest', 'XGBoost']


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def cell(doc, key, band, field='mae'):
    try:
        if field == 'r2':
            return doc['r2'][key][band]
        return doc['performance'][key][band][field]
    except (KeyError, TypeError):
        return None


def n(doc, key, band, field):
    try:
        return doc['performance'][key][band][field]
    except (KeyError, TypeError):
        return None


def f(v, d=3):
    return '—' if v is None else f'{v:.{d}f}'


def main():
    new, old = load(NEW / 'nested_results.json'), load(OLD / 'nested_results.json')
    oof = load(NEW / 'outer_oof.json')
    dev = load(NEW / 'final_context.json')
    data = load(HERE / 'artifacts' / 'data_report.json')
    lines = []
    out = lines.append
    out('# New-data re-run: result tables (generated from nested_results.json; no refits)\n')
    out('Provenance: user-attested real factory data. Units: percentage points (pp). Median = training-fold median baseline.\n')

    out('## 1. Rows, styles, joins\n')
    j, c = data['join'], data['cohort']
    out(f"- Input rows: ERP {j['input_rows']['ERP']}, CAD {j['input_rows']['CAD']}, OPS {j['input_rows']['OPS']}")
    out(f"- After joins: {j['rows_after_joins']} lays (row expansion {j['row_expansion']}); unmatched OPS->CAD {j['unmatched_ops_to_cad']}, OPS->ERP {j['unmatched_ops_to_erp']}")
    out(f"- CAD rows without lays: {j['cad_rows_without_lays']}; CAD rows whose order is absent from ERP: {j['cad_rows_with_order_missing_in_erp']} (none referenced by a lay); ERP orders without lays: {j['erp_orders_without_lays']}")
    out(f"- Excluded (missing target): {c['excluded_lays']} -> eligible {c['eligible_lays']} lays, {c['orders']} orders, {c['styles']} styles, {c['markers']} markers")
    out(f"- Outer test lays per fold: {data['folds']['outer_test_lays']}; styles per fold: {data['folds']['outer_test_styles']}\n")

    out('## 2. Per-band counts (band of each lay assigned from its own outer training fold)\n')
    bands = Counter(oof['bands'])
    out('| Band | Lays | Held-out styles (pooled) |\n|---|---:|---:|')
    for b in BANDS[1:]:
        s = n(new, 'Median', b, 'groups')
        out(f"| {b} | {bands.get(b, 0)} | {s if s is not None else '—'} |")
    out(f"\nFull-development complexity reference: {dev['marker_count']} unique valid markers; tertile boundaries {[round(x, 4) if x is not None else None for x in dev['boundaries']]}\n")

    out('## 3. Policies vs median baseline (held-out, 5 outer style-grouped folds)\n')
    out('| Policy | Band | Lays | Styles | MAE new | R2 new | MAE old | R2 old | MAE vs median (new) |\n|---|---|---:|---:|---:|---:|---:|---:|---:|')
    rows = []
    for p in POLICIES:
        for b in BANDS:
            mae, r2 = cell(new, p, b), cell(new, p, b, 'r2')
            omae, or2 = cell(old, p, b), cell(old, p, b, 'r2')
            base = cell(new, 'Median', b)
            delta = None if mae is None or base is None else mae - base
            out(f"| {p} | {b} | {n(new, p, b, 'lays') or '—'} | {n(new, p, b, 'groups') or '—'} | {f(mae)} | {f(r2)} | {f(omae)} | {f(or2)} | {f(delta)} |")
            rows.append([p, b, n(new, p, b, 'lays'), n(new, p, b, 'groups'), mae, r2, omae, or2, delta])
    with (HERE / 'policy_table.csv').open('w', newline='', encoding='utf-8') as s:
        w = csv.writer(s); w.writerow(['policy', 'band', 'lays', 'styles', 'mae_new', 'r2_new', 'mae_old', 'r2_old', 'mae_minus_median_new']); w.writerows(rows)

    out('\n## 4. Model families, full source set S7 (ERP+CAD+OPS), per band\n')
    out('Specialist = trained on the band only; Global = trained on all training lays and evaluated within the band. Settings are the inner-tuned (best of 2) per original rule.\n')
    out('| Model | Approach | Band | MAE new | R2 new | MAE old | R2 old | Median MAE new | Delta vs median |\n|---|---|---|---:|---:|---:|---:|---:|---:|')
    rows = []
    for m in MODELS:
        for a in ('SPECIALIST', 'GLOBAL'):
            key = f'{a}/{m}/S7'
            for b in BANDS[:4]:
                mae, r2, base = cell(new, key, b), cell(new, key, b, 'r2'), cell(new, 'Median', b)
                delta = None if mae is None or base is None else mae - base
                out(f"| {m} | {a} | {b} | {f(mae)} | {f(r2)} | {f(cell(old, key, b))} | {f(cell(old, key, b, 'r2'))} | {f(base)} | {f(delta)} |")
                rows.append([m, a, 'S7', b, mae, r2, cell(old, key, b), cell(old, key, b, 'r2'), base, delta])
    with (HERE / 'model_table_s7.csv').open('w', newline='', encoding='utf-8') as s:
        w = csv.writer(s); w.writerow(['model', 'approach', 'source_set', 'band', 'mae_new', 'r2_new', 'mae_old', 'r2_old', 'median_mae_new', 'delta']); w.writerows(rows)

    out('\n## 5. All 63 band x model x source-set comparisons (specialist) -> primary_63_comparisons.csv in the run folder\n')
    out('Locked inner selections per outer fold:\n')
    out('| Outer fold | Band | Status | Chosen (model/arm/setting) | Inner MAE |\n|---|---|---|---|---:|')
    for fold in range(1, 6):
        doc = load(NEW / f'outer_{fold}.json')
        for b in BANDS[1:4]:
            d = doc['selection']['specialist']['decisions'][b]
            ch = d.get('choice')
            out(f"| {fold} | {b} | {d['status']} | {('%s/%s/%s' % (ch['model'], ch['arm'], ch['setting'])) if ch else '—'} | {f(ch['inner_mae']) if ch else '—'} |")
    gf = load(NEW / 'outer_1.json')['selection'].get('fixed_global')
    out(f"\nGlobalFixed reference (fold 1): {gf['model'] + '/' + gf['arm'] if gf else '—'}\n")
    (HERE / 'REPORT_TABLES.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
