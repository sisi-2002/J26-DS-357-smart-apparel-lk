"""Checks for the new_data driver (unittest, no pytest needed).

  python -B -m unittest discover -s runs/new_data/tests -v
"""
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np
import newdata_inputs as ni

INP = None


def inputs():
    global INP
    if INP is None:
        INP = ni.build_all()
    return INP


class TargetScale(unittest.TestCase):
    def test_target_not_multiplied_twice(self):
        i = inputs()
        raw = i['eligible']['OPS.actual_waste_pct'].astype(float).to_numpy()
        self.assertEqual(ni.TARGET_MULTIPLIER, 1)
        np.testing.assert_allclose(i['y'].to_numpy(), raw, rtol=0, atol=0)
        self.assertLessEqual(float(i['y'].max()), 100.0)
        self.assertGreater(float(i['y'].median()), 1.0, 'median looks like a fraction, not percent')


class Leakage(unittest.TestCase):
    def test_no_post_cut_or_target_inputs(self):
        i = inputs()
        for name in i['X'].columns:
            field = name.split('.', 1)[1]
            self.assertFalse(field.startswith(ni.POST_CUT_PREFIXES), name)
        self.assertNotIn('target_waste_pp', i['X'].columns)
        self.assertEqual(len(i['X'].columns), 120)
        self.assertEqual(i['errors'], [])

    def test_outer_and_inner_folds_group_by_style(self):
        i = inputs()
        groups = {r['row_index']: r['group_id'] for r in i['rows']}
        styles = dict(zip(range(len(i['eligible'])), i['eligible']['ERP.style_id'].astype(str)))
        self.assertEqual(groups, styles)
        for part in i['partitions']:
            self.assertFalse({groups[k] for k in part['train_indices']} & {groups[k] for k in part['test_indices']})
        for plan in i['plans']:
            held = {groups[k] for k in next(p for p in i['partitions'] if p['fold'] == plan['outer_fold'])['test_indices']}
            for inner in plan['inner_folds']:
                tr, va = ({groups[k] for k in inner[key]} for key in ('train_indices', 'validation_indices'))
                self.assertFalse(tr & va)
                self.assertFalse(held & (tr | va))

    def test_each_lay_in_exactly_one_outer_test_fold(self):
        i = inputs()
        seen = [k for p in i['partitions'] for k in p['test_indices']]
        self.assertEqual(sorted(seen), list(range(len(i['eligible']))))


class Joins(unittest.TestCase):
    def test_no_expansion_or_orphans(self):
        log = inputs()['report']['join']
        self.assertEqual(log['row_expansion'], 0)
        self.assertEqual(log['unmatched_ops_to_cad'], 0)
        self.assertEqual(log['unmatched_ops_to_erp'], 0)
        self.assertTrue(all(v == 0 for v in log['identifier_conflicts'].values()))

    def test_composite_identity_unique(self):
        e = inputs()['eligible']
        self.assertTrue(e['OPS.lay_uid'].is_unique)


class FoldLocalComplexity(unittest.TestCase):
    def test_bands_fit_on_training_fold_only(self):
        ni.setup_paths()
        import exploratory_runtime as rt
        i = inputs()
        bounds = []
        for part in i['partitions']:
            tr, te = part['train_indices'], part['test_indices']
            cm = rt.MarkerComplexity(tuple(tr), tuple(te), i['audit_view']).fit(i['G'].loc[tr])
            self.assertEqual(set(cm.fit_indices_), set(tr))
            self.assertFalse(set(cm.fit_indices_) & set(te))
            bounds.append(tuple(np.round(cm.boundaries_, 6)))
        self.assertGreater(len(set(bounds)), 1, 'thresholds should be recomputed per training fold')


if __name__ == '__main__':
    unittest.main()
