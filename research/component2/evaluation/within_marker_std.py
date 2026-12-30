"""Within-marker spread of actual_waste_pct, with the exact formula and counts.  Read-only.

usage: python -B runs\\within_marker_std.py runs\\new_data_N

Definitions (all on the eligible lays; marker = CAD.marker_run_uid):
  M_all      number of distinct markers; N lays.
  Markers with >= 2 lays form the subset used (single-lay markers carry no within-marker information and are dropped).
  m = number of such markers, n = number of lays in them, ybar_k = mean waste of marker k.
  A (published so far) : sd_pandas   = sqrt( sum_k sum_i (y_ki - ybar_k)^2 / (n - 1) )        (pandas .std(), ddof=1 over the n residuals)
  B (df-corrected)     : sd_pooled   = sqrt( sum_k sum_i (y_ki - ybar_k)^2 / (n - m) )        (pooled within-marker SD, loses 1 df per marker)
  total_sd = sd of y over the same n lays;  between_share = 1 - SSW / SST.
  C: B restricted to markers with >= 3 lays, to show the effect of marker size.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
run = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(run))
import numpy as np
import pandas as pd
import newdata_inputs as ni

E = ni.build_all()['eligible']
y = pd.to_numeric(E['OPS.actual_waste_pct'], errors='coerce').to_numpy(dtype=float)
df = pd.DataFrame({'m': E['CAD.marker_run_uid'].to_numpy(), 'y': y}).dropna()
size = df.groupby('m').y.transform('size')


def stats(sub):
    mean = sub.groupby('m').y.transform('mean'); ssw = float(((sub.y - mean) ** 2).sum()); sst = float(((sub.y - sub.y.mean()) ** 2).sum())
    n, k = len(sub), int(sub.m.nunique())
    return {'markers_used': k, 'lays_used': n, 'SSW': ssw, 'sd_pandas_ddof1_over_residuals': float(np.sqrt(ssw / (n - 1))),
            'sd_pooled_df_corrected': float(np.sqrt(ssw / (n - k))), 'total_sd_same_lays': float(sub.y.std()), 'between_marker_share': float(1 - ssw / sst)}


res = {'lays': int(len(df)), 'distinct_markers': int(df.m.nunique()), 'single_lay_markers': int((df.groupby('m').y.size() == 1).sum()),
       'marker_size_distribution': {int(k): int(v) for k, v in df.groupby('m').y.size().value_counts().sort_index().items()},
       'A_B_markers_with_2plus_lays': stats(df[size >= 2]), 'C_markers_with_3plus_lays': stats(df[size >= 3]) if (size >= 3).any() else None}
(run / 'artifacts' / 'analysis').mkdir(parents=True, exist_ok=True)
(run / 'artifacts' / 'analysis' / 'within_marker_std.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print(json.dumps(res, indent=1))
