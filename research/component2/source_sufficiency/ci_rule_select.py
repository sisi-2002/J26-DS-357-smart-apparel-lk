"""CI-based data-source rule (replaces the original fixed 0.5 pp margin) -- used from new data 16 on.

The ORIGINAL research code is NOT modified.  install() swaps historical06h.select at run time
(select_records resolves `select` from the module globals when it is called).

Rule (user decision, no numeric margin):
  For one band, one model family, with CAD as the base (arm S2):
    adding OPS  = S2 -> S6, adding ERP = S2 -> S4.
    reduction   = paired lay-level |error|(S2) - |error|(S6 or S4), style-grouped bootstrap, 95% CI.
    A source is REQUIRED for the band if the two-sided 95% CI of the reduction excludes 0 on the
    positive side (lower_95 > 0).
  Arm per model = S2 / S4 (ERP) / S6 (OPS) / S7 (both).  The band choice is the model with the lowest
  inner MAE among these rule-determined candidates.
Everything else (best-of-21 inner setting, supports, 63 comparisons, folds, bootstrap seed 841) is the original.
Old 0.5 pp fields are kept only so the downstream engine keeps working: `qualifies` now means
"this candidate is the rule-determined arm of its model"; the S7 sensitivity choice is the chosen model's S7 arm.
"""
import numpy as np


def _select_factory(h):
    def select(ip, y, groups, bands, support, plan, target='PERCENTAGE_POINTS', approach='SPECIALIST'):
        y, groups, bands = np.asarray(y), np.asarray(groups), np.asarray(bands)
        decisions = {}
        for band in ('overall',) + h.BANDS:
            mask = np.ones(len(y), bool) if band == 'overall' else bands == band
            info = support[band]
            h.require(info['pooled'] == {'lays': int(mask.sum()), 'groups': len(np.unique(groups[mask]))}, 'INNER_SUPPORT_MISMATCH')
            if not mask.any() or not h.supported(info, plan['support']):
                decisions[band] = {'status': 'INCONCLUSIVE_INSUFFICIENT_SUPPORT', 'choice': None, 'candidates': [], 'support': info}
                continue
            source = ip['GLOBAL' if band == 'overall' or approach == 'GLOBAL' else band]
            rows, losses = [], {}
            for model in h.MODELS:
                for arm in h.ARMS:
                    setting = min((0, 1), key=lambda s: (float(np.abs(y[mask] - source[model, arm, s][mask]).mean()), s))
                    loss = np.abs(y[mask] - source[model, arm, setting][mask])
                    losses[model, arm] = loss
                    rows.append({'model': model, 'arm': arm, 'setting': setting, 'inner_mae': float(loss.mean()), **h.counts(arm)})
            reference = min(rows, key=lambda c: (c['inner_mae'], c['model'], c['arm'], c['setting']))
            best = losses[reference['model'], reference['arm']]
            gm = groups[mask]
            rule, rule_arm = {}, {}
            for model in h.MODELS:
                base = losses[model, 'S2']
                ci_ops = h.grouped_interval(base - losses[model, 'S6'], gm, 841, 1000)
                ci_erp = h.grouped_interval(base - losses[model, 'S4'], gm, 841, 1000)
                need_ops = bool(ci_ops and ci_ops['lower_95'] > 0)
                need_erp = bool(ci_erp and ci_erp['lower_95'] > 0)
                rule[model] = {'add_OPS_reduction_ci': ci_ops, 'add_ERP_reduction_ci': ci_erp,
                               'OPS_required': need_ops, 'ERP_required': need_erp}
                rule_arm[model] = 'S7' if need_ops and need_erp else 'S6' if need_ops else 'S4' if need_erp else 'S2'
            for row in rows:
                ci = h.grouped_interval(losses[row['model'], row['arm']] - best, gm, 841, 1000)
                s7ci = h.grouped_interval(losses[row['model'], row['arm']] - losses[row['model'], 'S7'], gm, 841, 1000)
                row.update(reference=reference['model'] + '/' + reference['arm'], paired_ci=ci, matched_S7_ci=s7ci,
                           qualifies=bool(target == 'PERCENTAGE_POINTS' and row['arm'] == rule_arm[row['model']]),
                           matched_S7_qualifies=bool(target == 'PERCENTAGE_POINTS' and row['arm'] == 'S7'),
                           ci_rule=rule[row['model']])
            eligible = [c for c in rows if c['qualifies']]
            rank = lambda c: (c['inner_mae'], c['model'], c['arm'], c['setting'])
            choice = min(eligible, key=rank) if target == 'PERCENTAGE_POINTS' and eligible else reference if target == 'KG' else None
            s7 = [c for c in rows if choice and c['model'] == choice['model'] and c['arm'] == 'S7']
            decisions[band] = {'status': 'SELECTED_PROVISIONAL' if choice else 'INCONCLUSIVE', 'choice': choice,
                               'reference': reference, 's7_sensitivity_choice': s7[0] if s7 else None,
                               'candidates': rows, 'support': info, 'selection_rule': 'CI_EXCLUDES_ZERO_V1'}
        if approach == 'GLOBAL':
            # Protocol V2 (locked before new data 18): the fixed global comparator is ONE choice for all three bands,
            # taken from the SAME grid (3 models x S2/S4/S6/S7 x 2 settings), the SAME inner CV and the SAME CI rule as
            # the specialists (pooled over all training lays).  The original used the unrestricted best-of-21 reference.
            overall = decisions['overall']
            if overall.get('choice'):
                overall['reference'] = overall['choice']
                overall['global_selection_rule'] = 'ONE_CHOICE_SAME_GRID_AND_CI_RULE_V2'
        decisions['UNKNOWN'] = {'status': 'INCONCLUSIVE_UNKNOWN_GEOMETRY', 'choice': None, 'candidates': []}
        return {'approach': approach, 'target': target, 'selection_scope': 'INNER_GROUPED_VALIDATION_ONLY', 'decisions': decisions}
    return select


def install(h):
    """Call after ni.setup_paths() with the imported historical06h module."""
    h.select = _select_factory(h)
    return h
