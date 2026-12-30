"""Diagnostic (not part of the original pipeline): train-fold linear fit of waste on marker_efficiency_pct only,
evaluated on the same 5 style-grouped outer folds."""
import sys, json
sys.dont_write_bytecode = True
import numpy as np
import newdata_inputs as ni
inp = ni.build_all()
X, y, parts = inp['X'], inp['y'], inp['partitions']
eff = np.array([np.nan if v is None else float(v) for v in X['CAD.marker_efficiency_pct']])
pred = np.full(len(y), np.nan)
for p in parts:
    tr = [i for i in p['train_indices'] if np.isfinite(eff[i])]
    a, b = np.polyfit(eff[tr], y.to_numpy()[tr], 1)
    for i in p['test_indices']:
        pred[i] = a * eff[i] + b if np.isfinite(eff[i]) else np.median(y.to_numpy()[p['train_indices']])
yy = y.to_numpy()
mae = float(np.abs(yy - pred).mean()); r2 = float(1 - ((yy - pred) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
res = {'efficiency_only_linear_MAE_pp': round(mae, 3), 'R2': round(r2, 3), 'lays': int(len(yy)), 'missing_efficiency': int((~np.isfinite(eff)).sum())}
print(json.dumps(res)); open('artifacts/efficiency_only_baseline.json', 'w').write(json.dumps(res))
