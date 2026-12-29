"""Check C24's five transfers for every ordered pair of outer folds."""
import math
from collections import Counter

import numpy as np

from experiments.papers import paper2_views, selected_features, training_views


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent c24 {where}')


def _positive(n):
    return type(n) is int and n > 0


def _score(value):
    return type(value) in (float, int) and math.isfinite(value)


def _recipe(row, grid, model, widths, donors, where, *, fold=None):
    """The same search record is written for a diagonal and a two-fold exclusion."""
    from experiments.papers import budget_selection
    from kirby.find_best_hybrid import _matched_evaluator_name

    bp = row['hybrid']
    evaluators = {_matched_evaluator_name(model) if e == 'match' else e
                  for e in grid['internal_evaluators']}
    counts = {n if n is not None and n < len(widths) else None for n in grid['rep_counts']}
    _require('error' not in row and _score(row['training_rows_score']) and _score(row['heldout_score'])
             and (bp['budget'] in grid['budgets'] or budget_selection.matches(
                 fold, model, bp, row['training_rows_score'], step=False))
             and bp['rep_count'] in counts
             and bp['importance_method'] in grid['importance_methods']
             and bp['allocation_method'] in grid['allocation_methods']
             and bp['internal_evaluator'] in evaluators and bp['aug_condition'] in selected_features.conditions(),
             f'{where} recipe or score')
    _features(row, widths, donors, bp, row['width_built'], where)


def _features(row, widths, donors, bp, built, where):
    if bp['aug_condition'] != 'none':
        row = dict(row, augmentation_widths=donors)
    selected_features.check_counts(row, widths, bp['aug_condition'], bp['budget'], built,
                                   where=f'c24 {where}')


def _diagonal(table, records, model, grid, widths, donors):
    from experiments.complexity import c24_blueprint_transfer as c24

    stability = table['stability']
    folds = list(range(len(records)))
    keys = set(map(str, folds))
    _require(stability['folds'] == folds and stability['n_feature_sets'] == len(folds)
             and set(stability['feature_sets_per_fold']) == set(table['fold_blueprints']) == keys,
             f'{model} fold selections')
    selections = []
    for i, fold in enumerate(records):
        where = f'{model} fold {i}'
        current = paper2_views.widths(fold, widths)
        available = {**current, **{selected_features.PREFIX + k: v for k, v in donors.items()}}
        for name in ('graph_kernel', 'onehot_components'):
            if name in widths:
                vocabulary = fold['training_feature_names'][name]
                _require(len(vocabulary) == current[name] and training_views._hash(vocabulary)
                         == fold['training_views'][name]['features_sha256'], f'{where} {name} names')
        row = fold['models'][model]
        _recipe(row, grid, model, current, donors, where, fold=i)
        _require(table['fold_blueprints'][str(i)] == dict(row['hybrid'], width_built=row['width_built'])
                 and table['transfer_matrix'][f'{i},{i}'] == row['heldout_score']
                 and table['training_molecules_per_cell'][f'{i},{i}'] == row['n_train_molecules']
                 == fold['n_train'], f'{where} own fit')
        features = stability['feature_sets_per_fold'][str(i)]
        selected = {(rep, idx) for rep, idx in features}
        _require(len(features) == len(selected) == row['width_built']
                 and all(type(idx) is int and 0 <= idx < available[rep] for rep, idx in selected)
                 and Counter(rep for rep, _ in selected) == Counter(row['features_by_rep']),
                 f'{where} feature indices')
        selections.append(selected)
    sizes = list(map(len, selections))
    _require(stability['n_features_selected_per_fold'] == sizes
             and stability['mean_features_selected'] == float(np.mean(sizes)), f'{model} selection sizes')
    denominator = c24.stability_width(records, widths, donors)
    phi = stability['nogueira_phi']
    if denominator is None:
        _require(phi is None and stability.get('undefined_reason') == c24.DIFFERENT_FEATURES,
                 f'{model} different training features')
        return
    # Selecting the entire pool on every fold makes the denominator zero.
    expected = c24.nogueira_stability(selections, denominator)
    _require(type(phi) in (float, int) and 'undefined_reason' not in stability
             and (phi == expected or math.isnan(phi) and math.isnan(expected)), f'{model} stability')


def _pair(table, records, model, grid, widths, donors, prefix, c24, source, target):
    key = f'{source},{target}'
    where = f'{model} {source}->{target}'
    pair = table['cell_recipe_provenance'][f'{source}->{target}']
    own = records[source]['models'][model]
    fit = records[target]['n_train']
    outside = fit - records[source]['n_val']
    a, b = sorted((source, target))
    training_views.check(pair, widths, where)
    _require(pair.get('training_view_sources') == records[source].get('training_view_sources')
             == records[target].get('training_view_sources'), f'{where} training inputs')
    _recipe(pair, grid, model, paper2_views.widths(pair, widths), donors, where)
    _require(outside > 0 and pair['folds_excluded_from_selection'] == [a, b]
             and pair['selection_scope'] == 'fold_train_rows'
             and pair['cache_namespace'] == f'{prefix}c24_ocv{len(records)}drop{a}_{b}s{c24.SEED}'
             and pair['rows_selection_saw'] == pair['rows_model_fitted_on']
             == table['training_molecules_per_cell'][key] == outside
             and pair['heldout_score'] == table['transfer_matrix'][key], f'{where} pair search')
    if source < target:
        # Both directions score the same fit on different held-out rows.
        reverse = table['cell_recipe_provenance'][f'{target}->{source}']
        _require(all(pair.get(k) == reverse.get(k) for k in ('training_views', 'training_view_widths')),
                 f'{where} shared pair features')
        _require(all(pair[k] == reverse[k] for k in ('hybrid', 'training_rows_score', 'features_by_rep',
                                                     'width_built')), f'{where} shared pair recipe')
    cells = table['cells_by_kind'][key]
    _require(set(cells) == set(c24.CELL_KINDS), f'{where} transfer scores')
    for kind, saw_target in c24.CELL_SAW_TARGET.items():
        cell = cells[kind]
        fresh = kind == 'fresh_search_3folds'
        recipe = own if saw_target else pair
        bp = recipe['hybrid']
        if kind.endswith('_repicked') and bp['aug_condition'] != 'none':
            _features(cell, paper2_views.widths(records[target], widths), donors, bp,
                      cell['width'], f'{where} {kind}')
        _require('error' not in cell and _score(cell['score']) and _positive(cell['width'])
                 and (bp['aug_condition'] == 'uncapped' or cell['width'] <= bp['budget'])
                 and cell['selection_saw_target'] is saw_target
                 and cell['n_fit_molecules'] == (outside if fresh else fit)
                 and cell['n_selection_molecules'] == (records[source]['n_train'] if saw_target else outside)
                 and (cell['score'] == pair['heldout_score'] if fresh else cell['hybrid'] == recipe['hybrid'])
                 and (kind.endswith('_repicked') or cell['width'] == recipe['width_built']),
                 f'{where} {kind}')


def _summaries(table, model, count, lower, c24):
    """Reproduce the writer's source order, score direction and target means."""
    targets = set(map(str, range(count)))
    _require(set(table['per_target']) == targets
             and set(table['per_target_by_kind']) == set(table['aggregate_by_kind']) == set(c24.CELL_KINDS),
             f'{model} target summaries')
    for kind, saw_target in c24.CELL_SAW_TARGET.items():
        by_target = table['per_target_by_kind'][kind]
        where = f'{model} {kind}'
        _require(set(by_target) == targets, f'{where} targets')
        deltas = []
        for t in range(count):
            sources = [s for s in range(count) if s != t]
            own = table['transfer_matrix'][f'{t},{t}']
            fit = table['training_molecules_per_cell'][f'{t},{t}']
            cells = [table['cells_by_kind'][f'{s},{t}'][kind] for s in sources]
            scores = [cell['score'] for cell in cells]
            fitted = [cell['n_fit_molecules'] for cell in cells]
            mean = float(np.mean(scores))
            delta = mean - own if lower else own - mean
            deltas.append(delta)
            _require(by_target[str(t)] == dict(
                own_score=own, mean_cell_score=mean, cell_scores=scores, sources=sources,
                delta=delta, own_n_fit_molecules=fit, cell_n_fit_molecules=fitted,
                cell_n_selection_molecules=[cell['n_selection_molecules'] for cell in cells],
                selection_saw_target=saw_target), f'{where} target {t}')
            if kind == 'fresh_search_3folds':
                _require(table['per_target'][str(t)] == dict(
                    own_score=own, mean_cross_score=mean, cross_scores=scores, delta=delta,
                    own_n_train_molecules=fit, cross_n_train_molecules=fitted), f'{where} target {t}')
        summary = dict(mean_delta=float(np.mean(deltas)), mean_abs_delta=float(np.mean(np.abs(deltas))),
                       n_target_folds=count)
        _require(table['aggregate_by_kind'][kind] == dict(summary, selection_saw_target=saw_target),
                 f'{where} mean differences')
        if kind == 'fresh_search_3folds':
            _require(table['aggregate'] == dict(summary, max_abs_delta=float(np.max(np.abs(deltas))),
                                                n_nonfinite_targets=0), f'{model} mean differences')


def validate(data, ds, count):
    """Verify C24 after serialization, both before a skip and at ledger completion."""
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from experiments.complexity import c24_blueprint_transfer as c24
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers.additional_search import require_importance
    from experiments.papers.search_inputs import expected_grid
    from kirby.find_best_hybrid import nested_cv_cache_namespace
    from kirby.registry import require

    try:
        grid, _ = expected_grid(ds, 'full')
        models = grid['models']
        info = require(ds)
        fp = data['input_fingerprint']
        require_importance(fp, ds)
        reduction = data['reduced_search_id']
        prefix = f'reduced_{reduction}_'
        records = data['per_fold']
        _require(not data.get('error') and not data.get('skipped') and data.get('result_status', 'ok') == 'ok'
                 and data.get('has_computed_results', True) is True
                 and data['dataset'] == ds and data.get('prediction_task', ds) == ds
                 and data['result_identity'] == c24.RESULT_IDENTITY
                 and isinstance(reduction, str) and reduction and fp['reduced_search_ids'] == {ds: reduction}
                 and data['metric'] == data.get('metric_name', info.metric) == info.metric
                 and data['lower_is_better'] is info.lower_is_better
                 and data['selection_scope'] == 'fold_train_rows' and data['decided_grid'] == grid
                 and data['features_transferred'] is True and data['transfer_not_computed'] is None
                 and data['cell_kinds'] == list(c24.CELL_KINDS) and data['cell_saw_target'] == c24.CELL_SAW_TARGET
                 and data['search_failures'] == data['fold_diagnostics'] == []
                 and models and data['models'] == models and set(data['by_model']) == set(models),
                 f'{ds} search, models or transfer settings')
        cuts = data['condition_cuts']
        _require(count >= 3 and len(records) == fp['n_splits'] == data['n_folds'] == data['n_folds_requested']
                 == cuts['n_outer_folds_requested'] == cuts['n_outer_folds_used'] == count
                 and data['outer_split'] == dict(splitter='nested_cv_outer_folds', seed=c24.SEED, n_folds=count)
                 and _positive(fp['n_samples']) and fp['n_groups'] >= count
                 and sum(row['n_val'] for row in records) == fp['n_samples'], f'{ds} outer folds')
        dims = data['_rep_dims']
        widths = dims['per_rep']
        donors = data.get('augmentation_widths', {})
        methods = selected_features.conditions(ds)
        selected_features.known_widths(data, widths, methods[-1])
        views = DATASET_REPS['herg_ki' if ds == 'herg_ic50' else ds]['general']
        _require(views and set(widths) == set(views) and all(map(_positive, widths.values()))
                 and dims['n_reps'] == len(widths) and sorted([k, v] for k, v in widths.items()) == fp['reps']
                 and sum(widths.values()) == dims['total_dim']
                 and sum(widths.values()) + sum(donors.values()) == data['total_features'],
                 f'{ds} view widths')
        for i, row in enumerate(records):
            namespace = nested_cv_cache_namespace(i, count, c24.SEED)
            if ds in MOLECULE_MEAN_SEARCH_DATASETS:
                namespace = prefix + namespace
            _require(type(row['fold']) is int and row['fold'] == i and row['search_failures'] == []
                     and 'error' not in row and row['cache_namespace'] == namespace
                     and row['selection_scope'] == 'fold_train_rows' and set(row['models']) == set(models)
                     and row['metric'] == info.metric and row['lower_is_better'] is info.lower_is_better
                     and _positive(row['n_train']) and _positive(row['n_val'])
                     and row['n_train'] + row['n_val'] == fp['n_samples'], f'{ds} fold {i}')
        pairs = [(s, t) for s in range(count) for t in range(count) if s != t]
        keys = {f'{s},{t}' for s, t in pairs}
        for model in models:
            table = data['by_model'][model]
            _require('error' not in table and table['cell_kinds'] == list(c24.CELL_KINDS)
                     and set(table['cells_by_kind']) == keys
                     and set(table['cell_recipe_provenance']) == {f'{s}->{t}' for s, t in pairs}
                     and set(table['transfer_matrix']) == set(table['training_molecules_per_cell'])
                     == keys | {f'{i},{i}' for i in range(count)}, f'{ds} {model} fold pairs')
            _diagonal(table, records, model, grid, widths, donors)
            for source, target in pairs:
                _pair(table, records, model, grid, widths, donors, prefix, c24, source, target)
            _summaries(table, model, count, info.lower_is_better, c24)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Incomplete c24 result for {ds} ({exc})') from exc
