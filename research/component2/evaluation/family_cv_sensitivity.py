"""POST-HOC SENSITIVITY (Novelty 2 protocol step 7): Novelty-1 confirmatory contrasts C1-C3 with a style-FAMILY-grouped CV.

Run the Novelty-1 pipeline on runs/new_data_19_family (single 5-fold run, groups = family components), then the LOCKED
runs/confirmatory_holm.py on it (its bootstrap resamples the groups = family components); this script only tabulates the
comparison with the locked style-grouped data-19 results.  Read-only; nothing is refitted; no locked result is changed.

usage: python -B runs\\family_cv_sensitivity.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
RUNS = Path(__file__).resolve().parent
fam = pd.read_csv(RUNS / 'new_data_19_family' / 'artifacts' / 'analysis' / 'confirmatory_holm.csv').set_index('id')
rep = pd.read_csv(RUNS / 'new_data_19' / 'artifacts' / 'analysis' / 'confirmatory_holm_repeated.csv').set_index('id')
L = ['# POST-HOC SENSITIVITY: Novelty-1 C1-C3 with style-family-grouped CV vs the locked style-grouped result (data 19)', '',
     'Family run = ONE 5-fold run (seed 20261019), groups = style-family connected components; bootstrap resamples family components. '
     'Locked run = repeated style-grouped CV 5x5 (mean of 5 repeats), bootstrap resamples styles. Locked results are unchanged.', '',
     '| ID | Contrast | Locked style-CV 5x5 gain [95% CI] (Holm p) | style-CV rep0 only gain | Family-CV gain [95% CI] | Family-CV Holm p | Family-CV confirmed |', '|---|---|---|---:|---|---:|:-:|']
names = {'C1': 'MEDIUM OPS', 'C2': 'HIGH OPS', 'C3': 'HIGH ERP'}
for cid in ('C1', 'C2', 'C3'):
    r, q = rep.loc[cid], fam.loc[cid]
    rep0 = float(str(r['repeats']).split(';')[0])
    L.append(f"| {cid} | {names[cid]} | {r.gain_pp:.3f} [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}] ({r.p_holm:.4f}) | {rep0:.3f} | {q.gain_pp:.3f} [{q.ci95_lo:.3f}, {q.ci95_hi:.3f}] | {q.p_holm:.4f} | {'YES' if q.confirmed else 'no'} |")
L += ['', 'Notes: the family run is a single split (no repeats) so its fold noise is larger than the 5x5 mean; compare it with the rep0 column too. '
      'Post-hoc sensitivity, not part of the locked protocol; same CAD file as data 15-18; data provenance unverified.']
out = RUNS / 'new_data_19_family' / 'artifacts' / 'analysis' / 'family_cv_sensitivity.md'
out.write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L))
