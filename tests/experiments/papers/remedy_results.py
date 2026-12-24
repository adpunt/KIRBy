"""Build paired summaries and check the shared-vector comparison before reuse."""
from hashlib import sha256
import json
import math
import os

import numpy as np


# The target and the three-representation sets. Changed 2026-10-05 from
# chemberta / (ecfp4, pdv) / (ecfp4, usrcat), agreed 2026-09-16, because
# chemberta and usrcat are not on herg_ki's pruned list (only
# DATASET_REPS[ds]['general'] is used now). 'auto' picks the representation
# on the list that merges the most genuinely different molecules. The second
# pair swaps usrcat for mhg_gnn, which tied no herg_ki molecule in the census
# of 29 Sep, as usrcat did. ⛔ Adelaide's choice; see the result file's
# 'choice' block for what was picked.
#
# The pairs are per dataset since 2026-10-05: a named pair is only valid on
# a dataset whose pruned list holds both names, and ginkgo_colloidal and
# ginkgo_hic (the only datasets where B and D run, answer 4) hold protein
# embeddings only. A dataset not named here gets one pair picked by
# measurement (choose_representations).
DEFAULT_TARGET = 'auto'
DEFAULT_PARTNER_SETS = {
    'herg_ki': (('ecfp4', 'pdv'), ('ecfp4', 'mhg_gnn')),
    # ADDED 2026-11-02 (Adelaide: run this on Caco-2 and LogD too). Same shape
    # as herg_ki: the first pair cannot separate the stereoisomers, the second
    # can, so the two together say whether the score gain needs the shared rows
    # broken. Counts are from the census of
    # tests/results/comparisons/opig_shared_vectors_census.json; every name
    # below is on the dataset's pruned ten (DATASET_REPS[ds]['general']).
    #   caco2: the target 'auto' should pick graph_kernel, which merges 203 of
    #     2,158 molecules, 177 of them stereoisomers. ecfp4 (179, all 177
    #     stereo) with smited (177, all 177 stereo) cannot split those 177;
    #     mhg_gnn merges none, so ecfp4 with mhg_gnn can.
    #   logd: the target 'auto' should pick top_torsion, which merges 675 of
    #     5,028, 631 of them stereoisomers. ecfp4 (641, 633 stereo) with
    #     mordred (633, all 633 stereo) cannot split them; mhg_gnn merges none.
    # 'auto' re-measures the target on the loaded matrices and raises if it
    # picks a name that is also a partner here, so check what it prints.
    'caco2': (('ecfp4', 'smited'), ('ecfp4', 'mhg_gnn')),
    'logd': (('ecfp4', 'mordred'), ('ecfp4', 'mhg_gnn')),
}

TARGETS = {'herg_ki': 'graph_kernel', 'caco2': 'graph_kernel', 'logd': 'top_torsion'}

ONE_FOLD_NOTE = 'one fold, no spread'

# The order slots are reported in, per model, for every C arm.
C_SLOTS = ('hybrid1', 'hybrid2', 'base1', 'base2')


VARIABLE = 'KIRBY_PAPER2_PARTNER_FEATURES'


def request(settings, task):
    choices = (settings.get('paper2') or {}).get('partner_features', {})
    method = choices.get(task) if isinstance(choices, dict) else None
    if task not in TARGETS or method not in ('all', 'selected'):
        raise ValueError(f'waiting for the partner features to add beside every original feature on {task}')
    return method


def job_request(task):
    return request({'paper2': {'partner_features': {task: os.environ.get(VARIABLE)}}}, task)


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def input_id(meta, index):
    """Include the vocabulary and values learned for this fold in the search cache key."""
    return fingerprint([meta['split_ids'][index], meta['original_by_fold'][index]])


def _spread(values):
    """Standard deviation over folds, or the one-fold note."""
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if len(vals) < 2:
        return ONE_FOLD_NOTE if len(vals) == 1 else None
    return float(np.std(vals, ddof=1))


def arm_rows(arm, fold_recs, target, metric_name, lower):
    """One row per (model, slot) of one C arm, over the folds finished so far.

    Each row carries the held-out score per fold, the target alone on the same
    folds, the paired difference signed so positive is better, and for a
    hybrid the recipe and the three tie counts per fold.
    """
    fold_recs = sorted(fold_recs, key=lambda r: r['fold'])
    models = sorted({m for r in fold_recs for m in r['models']})
    rows = []
    for m in models:
        for slot in C_SLOTS:
            folds, scores, base_scores, reps, recipes, ties = [], [], [], [], [], []
            for r in fold_recs:
                mr = r['models'].get(m)
                if not mr or slot not in mr['slots']:
                    continue
                e = mr['slots'][slot]
                folds.append(r['fold'])
                scores.append(e.get('heldout_score'))
                base_scores.append(mr['target_alone'].get('heldout_score'))
                reps.append(e.get('rep'))
                if slot.startswith('hybrid'):
                    recipes.append({kk: e.get(kk) for kk in (
                        'label', 'allocation_method', 'importance_method',
                        'budget_features', 'internal_evaluator',
                        'representation_count', 'augmentation_condition',
                        'n_features', 'features_by_rep',
                        'training_rows_score')})
                    ties.append(e.get('ties'))
            if not folds:
                continue
            paired = [i for i, (h, b) in enumerate(zip(scores, base_scores))
                      if h is not None and b is not None]
            deltas = [((base_scores[i] - scores[i]) if lower
                       else (scores[i] - base_scores[i])) for i in paired]
            rows.append({
                'comparison': f'{arm}__{slot}', 'arm': arm, 'slot': slot,
                'search': 'general', 'sweep_point': None, 'model': m,
                'condition_suffix': None,
                'metric_name': metric_name, 'lower_is_better': bool(lower),
                'target_representation': target,
                'folds': folds,
                'slot_fold_scores': scores,
                'target_alone_fold_scores': base_scores,
                'base_representation_per_fold': (reps if slot.startswith('base')
                                                  else None),
                'recipes_per_fold': (recipes if slot.startswith('hybrid')
                                     else None),
                'paired_folds': [folds[i] for i in paired],
                'delta_vs_target_alone_per_fold': deltas,
                'delta_vs_target_alone_mean': (float(np.mean(deltas))
                                               if deltas else None),
                'delta_vs_target_alone_spread': _spread(deltas),
                'n_paired_folds': len(deltas),
                'ties_per_fold': ties,
                'donor_features_admitted': None,
                'no_op': None,
                'pool_representations': sorted(fold_recs[0]['representations']),
                'selection_scope': 'fold_train_rows',
            })
    return rows


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete partner comparison for {where}')


def _positive(value):
    return type(value) is int and value > 0


def _rmse(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_plan(meta, ds, count):
    """Require both named pairs and all views used to choose the target."""
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.papers.plan import _registered_models
    from experiments.opig_shared_vectors_census import MOLECULAR_KEYS_METHOD

    choice = meta['choice']
    target = choice['target']
    models = list(_registered_models(ds))
    merged = choice['molecules_merged_per_representation']
    views = set(DATASET_REPS[ds]['general'])
    pairs = DEFAULT_PARTNER_SETS[ds]
    compared = {v for pair in pairs for v in pair}
    samples = meta['n_samples']
    from experiments.papers import training_views
    _require(meta['partner_features'] in ('all', 'selected') and set(meta['partner_widths']) == compared
             and all(_positive(n) for n in meta['partner_widths'].values())
             and len(meta['original_by_fold']) == count
             and len(meta['split_ids']) == count
             and all(isinstance(k, str) and len(k) == 64 for k in meta['split_ids']),
             f'{ds} partner features')
    for details in meta['original_by_fold']:
        training_views.check(details, [target], ds)
        _require(_positive(details['width']) and (target != 'graph_kernel'
                 or details['training_view_widths'] == {target: details['width']}), f'{ds} original width')
    _require(meta['molecular_keys_method'] == MOLECULAR_KEYS_METHOD and meta['dataset'] == ds
             and meta['metric'] == 'rmse' and meta['lower_is_better'] is True
             and _positive(samples) and models and meta['models'] == models
             and _positive(count) and meta['n_outer_folds'] == count
             and meta['search_grid'] == 'reduced' and meta['selection_scope'] == 'fold_train_rows'
             and meta['augmentation_arms']['run'] is False and choice['donor'] is None
             and not meta.get('error') and not meta['search_failures'] and not meta['rule_missing'], ds)
    _require(target == TARGETS[ds] and choice['partner_sets'] == [list(pair) for pair in pairs]
             and compared <= views and target not in compared and set(merged) == views
             and all(type(n) is int and 0 <= n <= samples for n in merged.values())
             and target == min(views, key=lambda v: (-merged[v], v)) and merged[target] > 0
             and set(meta['cache_check']) == views, f'{ds} target and partners')
    together = choice['still_tied_with_each_whole_set']
    alone = choice['still_tied_target_plus_each_partner']
    original = choice['target_molecules_sharing_a_row']
    _require(_positive(original) and merged[target] <= original <= samples
             and set(together) == {'+'.join(pair) for pair in pairs} and set(alone) == compared
             and all(type(n) is int and 0 <= n <= original and n != 1
                     for n in [*alone.values(), *together.values()])
             and all(together['+'.join(pair)] <= min(alone[v] for v in pair) for pair in pairs),
             f'{ds} shared molecules')
    for name in compared | {target}:
        check = meta['cache_check'][name]
        _require(check['checked'] is True and check['matches'] is True and not check.get('error')
                 and _positive(check['rows_checked']) and check['rows_that_differ'] == 0
                 and _rmse(check['largest_difference']), f'{ds} {name} view check')
    _require(all(c.get('matches') is not False for c in meta['cache_check'].values()),
             f'{ds} stale views')


def _ties(entry, samples, width, where):
    _require(entry['n_rows'] == samples and _positive(entry['n_features'])
             and (width is None or entry['n_features'] == width)
             and type(entry['n_tied_rows']) is int and type(entry['n_tied_groups']) is int
             and 0 <= 2 * entry['n_tied_groups'] <= entry['n_tied_rows'] <= samples
             and (entry['n_tied_rows'] == 0) == (entry['n_tied_groups'] == 0)
             and entry['percent_tied'] == round(100.0 * entry['n_tied_rows'] / samples, 3)
             and _rmse(entry['ceiling']['rmse_floor_label_units']), where)


def _model(row, views, target, fold, samples, where):
    baseline, slots = row['target_alone'], row['slots']
    _require(not row.get('error') and baseline['rep'] == target and not baseline['error']
             and _rmse(baseline['heldout_score']), f"{where} target alone {baseline.get('error') or ''}")
    one = 'hybrid2' not in slots
    skipped = row['hybrids_skipped_identical_features']
    _require(set(slots) == (set(C_SLOTS) - {'hybrid2'} if one else set(C_SLOTS))
             and (not one or (isinstance(skipped, list) and skipped and all(skipped)))
             and slots['base1']['rep'] != slots['base2']['rep'], f'{where} selected views')
    labels = set()
    for name, entry in slots.items():
        key = f'{where} {name}'
        _require(not entry['error'] and _rmse(entry['training_rows_score'])
                 and _rmse(entry['heldout_score']), f"{key} {entry.get('error') or ''}")
        if name.startswith('base'):
            _require(entry['rep'] in views, key)
            continue
        counts, width, ties = entry['features_by_rep'], entry['n_features'], entry['ties']
        _require(entry['label'] and entry['label'] not in labels
                 and entry['augmentation_condition'] == 'none'
                 and _positive(width) and _positive(entry['budget_features'])
                 and width <= entry['budget_features'] and set(counts) <= set(views)
                 and all(type(n) is int and n >= 0 for n in counts.values())
                 and sum(counts.values()) == width and ties['fold'] == fold
                 and ties['hybrid_width'] == width, f'{key} features')
        labels.add(entry['label'])
        _ties(ties['target_full_width'], samples, None, f'{key} target')
        _ties(ties['built_hybrid'], samples, width, f'{key} hybrid')
        kept = ties['target_columns_the_hybrid_kept']
        if counts.get(target):
            _ties(kept, samples, counts[target], f'{key} selected target')
        else:
            _require(kept == {'note': 'the hybrid gave this representation no features'}, key)
    return one


def _retained(row, meta, group, index, where):
    target = meta['choice']['target']
    partners = meta['choice']['partner_sets'][int(group[1:]) - 1]
    width = meta['original_by_fold'][index]['width']
    available = meta['partner_widths']
    selected = meta['partner_features'] == 'selected'
    slots = {s: v for s, v in row['slots'].items() if s.startswith('hybrid')}
    fits = row['retaining_original']
    _require(isinstance(fits, dict) and set(fits) == (set(slots) if selected else {'all'}),
             f'{where} missing partner fit')
    original = slots['hybrid1']['ties']['target_full_width']
    _require(original['n_features'] == width
             and all(v['ties']['target_full_width'] == original for v in slots.values()),
             f'{where} inconsistent original view')
    for key, fit in fits.items():
        _require(fit['partners'] == partners and fit['original_features'] == width
                 and _rmse(fit['heldout_rmse']) and not fit.get('error'), f'{where} {key} {target}')
        indices = fit['selected_indices']
        if selected:
            _require(isinstance(indices, dict) and set(indices) == set(partners), f'{where} partners')
            for name in partners:
                seq = indices[name]
                _require(isinstance(seq, list) and len(seq) == slots[key]['features_by_rep'].get(name, 0)
                         and all(type(i) is int and 0 <= i < available[name] for i in seq)
                         and len(set(seq)) == len(seq), f'{where} {key} indices for {name}')
            _require(slots[key]['partner_indices_sha256'] == fingerprint(indices),
                     f'{where} {key} selected partner features')
            extra = sum(map(len, indices.values()))
        else:
            _require(indices is None, f'{where} unexpected feature selection')
            extra = sum(available[name] for name in partners)
        n = fit['molecules_still_identical']
        _require(type(n) is int and n != 1 and 0 <= n <= original['n_tied_rows']
                 and fit['total_features'] == width + extra, f'{where} {key} width or count')
        if not extra:
            _require(fit['heldout_rmse'] == row['target_alone']['heldout_score']
                     and n == original['n_tied_rows'], f'{where} unchanged view')


def paired_results(records):
    """Report paired RMSE and counts over the same available folds for each comparison."""
    results = {}
    for record in records:
        for model, row in record['models'].items():
            before = row['target_alone']['heldout_score']
            original = row['slots']['hybrid1']['ties']['target_full_width']
            for key, fit in row['retaining_original'].items():
                group = record['arm'], model, key
                results.setdefault(group, []).append(dict(
                    fold=record['fold'], held_out=record['n_heldout'], all_molecules=original['n_rows'],
                    original_rmse=before, combined_rmse=fit['heldout_rmse'],
                    originally_identical=original['n_tied_rows'], still_identical=fit['molecules_still_identical'],
                    original_features=fit['original_features'], total_features=fit['total_features']))
    return [dict(pair=pair, model=model, source=source, folds=folds,
                 mean_rmse_improvement=float(np.mean([f['original_rmse'] - f['combined_rmse'] for f in folds])))
            for (pair, model, source), folds in sorted(results.items())]


def validate_fold(record, meta, group, index, train):
    ds = meta['dataset']
    where = f'{ds} {group} fold {index}'
    try:
        target = meta['choice']['target']
        views = sorted([target, *DEFAULT_PARTNER_SETS[ds][int(group[1:]) - 1]])
        samples = meta['n_samples']
        _require(record['search_failures'] == [], f"{where} search {record['search_failures']}")
        identity = input_id(meta, index)
        _require(record['input_id'] == identity
                 and record['cache_namespace'].endswith(f'__inputs_{identity[:24]}')
                 and record['original'] == meta['original_by_fold'][index]
                 and record['partner_features'] == meta['partner_features'], f'{where} original features')
        _require(record['dataset'] == ds and record['arm'] == group
                 and type(record['fold']) is int and record['fold'] == index
                 and record['n_outer_folds'] == meta['n_outer_folds']
                 and _positive(record['n_train']) and record['n_train'] == train
                 and _positive(record['n_heldout']) and record['n_heldout'] + train == samples
                 and record['target_representation'] == target and record['representations'] == views
                 and record['metric'] == 'rmse' and record['lower_is_better'] is True
                 and record['search_tier'] == 'general' and record['selection_scope'] == 'fold_train_rows'
                 and not record.get('error') and set(record['models']) == set(meta['models']), where)
        short = []
        for name in meta['models']:
            if _model(record['models'][name], views, target, index, samples, f'{where} {name}'):
                short.append(name)
            _retained(record['models'][name], meta, group, index, f'{where} {name}')
        _require([s['model'] for s in record['shortfall']] == short
                 and all(s['fold'] == index and s['dataset'] == ds and s['arm'] == group
                         and s['n_base'] == 2 and s['n_hybrids'] == 1 and s['reason']
                         for s in record['shortfall']), f'{where} duplicate hybrids')
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Invalid partner comparison for {where}. {exc}') from exc


def validate(data, ds, count, *, method):
    """Check every fit and reproduce the paired summaries from the measured folds."""
    try:
        meta, = data['per_dataset']
        _require(data['prediction_task'] == ds and data['result_status'] == 'ok'
                 and not data.get('error') and not data.get('skipped')
                 and isinstance(data['reduced_search_id'], str) and data['reduced_search_id'], ds)
        validate_plan(meta, ds, count)
        _require(meta['partner_features'] == method, f'{ds} choice of partner features')
        groups = ['C1', 'C2']
        records = data['per_fold']
        _require(len(records) == count * len(groups), f'{ds} fold count')
        expected = []
        for i, group in enumerate(groups):
            folds = records[i * count:(i + 1) * count]
            for k, record in enumerate(folds):
                validate_fold(record, meta, group, k, records[k]['n_train'])
            _require(sum(r['n_heldout'] for r in folds) == meta['n_samples'], f'{ds} {group} split')
            summary = arm_rows(group, folds, meta['choice']['target'], 'rmse', True)
            expected.extend(dict(row, dataset=ds) for row in summary)
        _require(meta['shortfall'] == [s for r in records for s in r['shortfall']]
                 and data['rows'] == expected and data['retaining_original'] == paired_results(records),
                 f'{ds} paired results')
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError(f'Invalid partner comparison for {ds}. {exc}') from exc
