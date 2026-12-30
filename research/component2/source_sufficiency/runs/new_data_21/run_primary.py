"""Run the ORIGINAL PrimaryEngine (stages/11_model_training/primary_evaluation.py) on the new data.

Resumable: every fit is checkpointed by the original core.Checkpoints.  Output goes only
to runs/new_data/artifacts/<run-id>/ ; nothing under research/, backend/ or frontend/ is touched.

  python -B run_primary.py --run-id primary_v1 [--max-new-fits N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import newdata_inputs as ni

ni.setup_paths()
import training_core as core
import exploratory_runtime as transforms
import primary_evaluation as pe
import historical06h as h06
sys.path.insert(0, str(HERE.parent))
import ci_rule_select
ci_rule_select.install(h06)  # D12: CI-excludes-zero rule replaces the original 0.5 pp margin (research/ untouched)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='primary_v1')
    parser.add_argument('--max-new-fits', type=int, default=0)
    args = parser.parse_args()
    inp = ni.build_all()
    if inp['errors'] or inp['report']['type_nonconformance_count']:
        print(json.dumps({'BLOCKED': inp['errors'], 'types': inp['report']['type_nonconformances']}, indent=2))
        return 2
    meta, rows = inp['meta'], inp['rows']
    root = HERE / 'artifacts' / args.run_id
    (HERE / 'artifacts').mkdir(exist_ok=True)
    (HERE / 'artifacts' / 'data_report.json').write_text(json.dumps(inp['report'], indent=2, default=str), encoding='utf-8')
    contract = {'workflow': 'NEW_DATA_RERUN_OF_ORIGINAL_06H', 'data_provenance': inp['report']['provenance'],
                'deviations': list(ni.DEVIATIONS) + ['D12 source selection: the original fixed 0.5 pp margin is replaced by a 95% CI rule (OPS/ERP is required for a band when adding it to CAD lowers inner MAE with a CI that excludes 0); user decision taken after seeing new data 15 results; not applied to new data 3-15.', 'D13 fixed global comparator (from new data 18, locked before its results): ONE choice for all three bands from the same grid (3 models x S2/S4/S6/S7 x 2 settings), same inner CV and same CI rule as the specialists, pooled over all training lays; replaces the original unrestricted best-of-21 reference. Confirmatory contrasts (XGBoost global: MEDIUM OPS gain, HIGH OPS gain, HIGH ERP gain; Holm) fixed in runs/PROTOCOL_data18.md; everything else exploratory.'], 'lays': len(rows), 'target_multiplier': ni.TARGET_MULTIPLIER,
                'threads': 2, 'candidate_count': len(meta['candidates'])}
    store = core.Checkpoints(root, contract)
    feature_types = {k: meta['types'][k] for k in meta['candidates']}
    groups = {r['row_index']: r['group_id'] for r in rows}
    orders = {r['row_index']: r['order_id'] for r in rows}
    started, counter = time.time(), {'n': 0}

    def counting_fit(*a, **k):
        counter['n'] += 1
        if counter['n'] % 50 == 0:
            print(f"[{time.time() - started:8.0f}s] new fits this session: {counter['n']}", flush=True)
        return transforms.fit_task(*a, **k)

    engine = pe.PrimaryEngine(inp['plans'], inp['partitions'], groups, orders, inp['X'], inp['G'], inp['y'],
                              meta['source_sets'], inp['audit_view'], feature_types, meta['history'], transforms,
                              store, core.fingerprint(contract), args.max_new_fits, 512, task_fit=counting_fit)
    try:
        with store.lock():
            engine.run()
    except core.Paused:
        print(json.dumps({'status': 'PAUSED', 'new_fits': counter['n']}))
        return 3
    print(json.dumps({'status': 'COMPLETE', 'new_fits': counter['n'], 'seconds': round(time.time() - started)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

