"""Side by side: original locked style-grouped result vs family-grouped result (data 21). Read-only: no refits, no change of any rule.
usage: python -B runs\\new_data_21_family\\compare_style_vs_family.py
Reads  runs/new_data_21/artifacts/analysis/{confirmatory_holm_repeated.csv, exploratory_specialist_vs_global_repeated.csv}   (original, locked)
       runs/new_data_21_family/artifacts/analysis/{same two files}                                                          (family-grouped)
Writes runs/new_data_21_family/artifacts/analysis/side_by_side_style_vs_family.{csv,md} and residual_style_sharing.csv
Residual diagnostic: with style_family grouping a style_id that belongs to more than one family can sit in a training fold and a test fold;
for each repeat the share of test lays whose style_id also occurs among that fold's training lays is reported."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ORIG = RUNS / 'new_data_21' / 'artifacts' / 'analysis'
NEW = HERE / 'artifacts' / 'analysis'
sys.path.insert(0, str(HERE))


def md(df):
    cols = list(df.columns)
    out = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(f'{v:.4g}' if isinstance(v, (float, np.floating)) else str(v) for v in r) + ' |')
    return '\n'.join(out)


def ci(lo, hi):
    return f'[{lo:.3f}, {hi:.3f}]'


o = pd.read_csv(ORIG / 'confirmatory_holm_repeated.csv'); n = pd.read_csv(NEW / 'confirmatory_holm_repeated.csv')
rows = []
for _, a in o.iterrows():
    b = n[n['id'] == a['id']].iloc[0]
    rows.append({'ID': a['id'], 'band': a['band'], 'source': a['source'],
                 'orig gain (pp)': a['gain_pp'], 'orig 95% CI (styles)': ci(a['ci95_lo'], a['ci95_hi']), 'orig p Holm': a['p_holm'], 'orig confirmed': bool(a['confirmed']),
                 'family gain (pp)': b['gain_pp'], 'family 95% CI (families)': ci(b['ci95_lo'], b['ci95_hi']), 'family Bonferroni CI': ci(b['bonf_lo'], b['bonf_hi']),
                 'family p Holm': b['p_holm'], 'family confirmed': bool(b['confirmed']), 'family % of CAD MAE': b['pct_of_CAD_MAE'], 'family repeat range': f"{b['repeat_min']:.3f} .. {b['repeat_max']:.3f}"})
sbs = pd.DataFrame(rows)
eo = pd.read_csv(ORIG / 'exploratory_specialist_vs_global_repeated.csv'); en = pd.read_csv(NEW / 'exploratory_specialist_vs_global_repeated.csv')
erows = []
for _, a in eo.iterrows():
    b = en[en['band'] == a['band']].iloc[0]
    erows.append({'band': a['band'], 'orig Global-Specialist (pp)': a['global_minus_specialist_pp'], 'orig CI': ci(a['ci95_lo'], a['ci95_hi']),
                  'family Global-Specialist (pp)': b['global_minus_specialist_pp'], 'family CI': ci(b['ci95_lo'], b['ci95_hi'])})
exp = pd.DataFrame(erows)

import newdata_inputs as ni
ni.setup_paths(); fr = ni.read_workbooks(); master, _ = ni.join_master(fr); elig, _ = ni.prepare_cohort(master)
sty = elig['ERP.style_id'].astype(str).to_numpy(); res = []
for r in range(5):
    import os
    os.environ['FOLD_REPEAT'] = str(r); rws, groups, folds, parts, plans = ni.build_folds(elig); folds = np.asarray(folds)
    shared = 0
    for f in range(1, 6):
        te = folds == f; train_styles = set(sty[~te]); shared += int(sum(s in train_styles for s in sty[te]))
    res.append({'repeat': r, 'test lays whose style also occurs in the training lays': shared, 'share of all lays': shared / len(sty)})
resdf = pd.DataFrame(res)

NEW.mkdir(parents=True, exist_ok=True)
sbs.to_csv(NEW / 'side_by_side_style_vs_family.csv', index=False); exp.to_csv(NEW / 'side_by_side_specialist_vs_global.csv', index=False); resdf.to_csv(NEW / 'residual_style_sharing.csv', index=False)
L = ['# Data 21: original style-grouped result vs family-grouped result (side by side)', '',
     'The family-grouping correction was decided AFTER the original style-grouped results were seen; it makes the test stricter (no family is split between training and test, and the bootstrap resamples 68 families instead of 449 styles). Both results are shown whatever the outcome. Nothing was retuned.', '',
     '## C1-C3 (fixed GLOBAL XGBoost, repeated CV 5x5, Holm over 3)', '', md(sbs), '',
     '## Exploratory: Global minus Specialist MAE (positive = Specialist lower)', '', md(exp), '',
     '## Residual style sharing in the family-grouped folds (18 of 449 styles belong to more than one family)', '', md(resdf), '',
     'Caveats: the original run used an older Python/package environment that is no longer available; the family-grouped run uses Python 3.11.9, xgboost 3.2.0, scikit-learn 1.9.0, so a part of any difference could come from the environment (no control run). The 5 repeats share the same lays. Data partly overlap data 19. Not factory-certified.']
(NEW / 'side_by_side_style_vs_family.md').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L))
