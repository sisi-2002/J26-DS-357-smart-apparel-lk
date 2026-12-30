"""Read-only evidence helpers. Importing this module performs no analysis."""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys

sys.dont_write_bytecode = True  # Do not create caches in original research directories.

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
WORK = PROJECT / 'research/component2/experiments/clean_06h_rebuild_v1'
RUN_REL = 'artifacts/stage11_historical_exploratory/historical_06h_exploratory_v1'
RUN = WORK / RUN_REL


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def raw_json(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return json.load(stream)


class Evidence:
    def __init__(self):
        self.pins = raw_json(HERE / 'source_evidence.json')['sha256']
        self.used = {}
        self.notes = []

    def path(self, relative):
        relative = str(relative).replace('\\', '/')
        path = (WORK / relative).resolve()
        require(path.is_relative_to(WORK.resolve()), 'Input escaped research workspace')
        require(path.is_file(), 'MISSING_FILE: ' + relative)
        require(relative in self.pins, 'No inspected fingerprint registered: ' + relative)
        if relative not in self.used:
            actual = sha(path)
            require(actual == self.pins[relative], 'HASH_MISMATCH: ' + relative)
            self.used[relative] = actual
        return path

    def json(self, relative):
        return raw_json(self.path(relative))

    def csv(self, relative):
        with self.path(relative).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def jsonl(self, relative):
        with self.path(relative).open(encoding='utf-8') as stream:
            return [json.loads(line) for line in stream if line.strip()]

    def unchanged(self):
        for relative, expected in self.used.items():
            require(sha(WORK / relative) == expected, 'Input changed during analysis: ' + relative)

    def finish(self):
        self.unchanged()
        write_json('documentation/generated/input_provenance.json', {
            'inputs': self.used, 'notes': self.notes,
            'models_fitted': 0, 'predictions_generated': 0,
            'original_inputs_unchanged': True,
        })


def output(relative):
    path = (HERE / relative).resolve()
    require(path.is_relative_to(HERE.resolve()) and path != HERE, 'Output escaped report_evidence')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(relative, value):
    output(relative).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n', encoding='utf-8')


def write_csv(relative, rows, columns=None):
    rows = list(rows)
    keys = columns or list(dict.fromkeys(k for row in rows for k in row))
    require(bool(keys), 'Explicit columns required for an empty evidence table')
    with output(relative).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows, columns):
    def cell(v):
        if isinstance(v, float):
            return f'{v:.6f}' if math.isfinite(v) else 'Unavailable'
        return str(v if v is not None else 'Unavailable').replace('|', '/').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(columns) + ' |',
                      '| ' + ' | '.join(['---'] * len(columns)) + ' |'] +
                     ['| ' + ' | '.join(cell(row.get(k)) for k in columns) + ' |' for row in rows])


def final_evidence(evidence):
    completion = evidence.json(RUN_REL + '/primary_completion.json')
    contract = evidence.json(RUN_REL + '/run_contract.json')
    require(completion['contract_sha'] == hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
        'Completion/run-contract identity mismatch')
    for name, expected in completion['files'].items():
        # Check completion-linked payloads when requested, without reading models.
        relative = RUN_REL + '/' + name
        if relative in evidence.pins:
            evidence.path(relative)
            require(evidence.pins[relative] == expected, 'Completion payload fingerprint mismatch: ' + name)
    assumptions = evidence.json(RUN_REL + '/assumptions_evidence_manifest.json')
    require(sha(WORK / RUN_REL / 'assumptions_evidence_manifest.json') == contract['manifest_sha256'],
            'Assumptions/run-contract mismatch')
    final = evidence.json(RUN_REL + '/final_artifacts.json')
    require(final['context_sha256'] == sha(evidence.path(RUN_REL + '/final_context.json')),
            'Final calibration identity mismatch')
    require(final['selection']['outer_labels_used'] is False and final['no_independent_test'] is True,
            'Final-development selection provenance differs')
    return completion, final, assumptions


def plot_style():
    import os
    config = output('documentation/generated/matplotlib_config/.keep').parent
    os.environ['MPLCONFIGDIR'] = str(config)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.dpi': 160, 'savefig.dpi': 220, 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'figure.constrained_layout.use': True})
    return plt


def savefig(fig, name):
    fig.savefig(output('figures/' + name + '.png'), bbox_inches='tight')
    fig.savefig(output('figures/' + name + '.svg'), bbox_inches='tight')


def bar_chart(labels, values, title, ylabel, name):
    plt = plot_style()
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.1), 4))
    bars = ax.bar(labels, values, color='#087F8C')
    ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set(title=title, ylabel=ylabel)
    ax.margins(y=.15)
    savefig(fig, name)
    plt.close(fig)
