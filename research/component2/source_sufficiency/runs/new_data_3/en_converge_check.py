import sys, copy, warnings
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import newdata_inputs as ni
ni.setup_paths()
import exploratory_runtime as rt
inp = ni.build_all(); meta, X, y, parts, audit = inp['meta'], inp['X'], inp['y'], inp['partitions'], inp['audit_view']
ft = {k: meta['types'][k] for k in meta['candidates']}; fixed = meta['history']['inherited06c']['models_fixed_options']
cands = [(0.003,.5),(0.01,.5),(0.03,.5),(0.1,.5),(0.3,.5),(0.01,.9),(0.03,.9),(0.1,.9),(0.001,.5)]
for f in (1, 3):
    p = parts[f-1]; tr, te = p['train_indices'], p['test_indices']
    for arm in ('S7','S6','S4','S2'):
        for a, l in cands:
            grids = {'ElasticNet': [{'alpha': a, 'l1_ratio': l}]}
            task = {'model':'ElasticNet','setting':0,'seed':1,'features':meta['source_sets'][arm],'train_indices':tr,'validation_indices':te,'forbidden_indices':te}
            try:
                rt.fit_task(task, X, y.loc[tr], audit, ft, grids, fixed, rt, 512); ok='ok'
            except Exception as e: ok='FAIL '+type(e).__name__
            if ok!='ok': print(f, arm, a, l, ok)
print('done')
