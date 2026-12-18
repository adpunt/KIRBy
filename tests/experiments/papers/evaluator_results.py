"""Check c23's evaluator comparisons on the folds assigned to a Papers task."""
import math

import numpy as np


ABC = ('A_matched', 'B_slight_off', 'C_strong_off')
REDUCED_AXES = ('importance_methods', 'allocation_methods', 'rep_counts')


def _score(value):
    return type(value) in (float, int) and math.isfinite(value)


def _same_score(value, expected):
    return _score(value) and value == expected


def validate_arm(result, model, condition, evaluators, folds, grid, lower):
    """Check one saved or freshly computed condition before using its scores."""
    from kirby.find_best_hybrid import _matched_evaluator_name

    name = f'c23 {model} {condition}'
    allowed = {_matched_evaluator_name(model) if e == 'match' else e for e in evaluators}
    expected = {axis: grid[axis] for axis in (*REDUCED_AXES, 'budgets', 'speed')}
    expected.update(models=[model], internal_evaluators=evaluators)
    try:
        if 'error' in result:
            raise ValueError(f"{name} failed: {result['error']}")
        if (result.get('skipped') or result['search_grid'] != expected or result['aug_condition'] != 'none'
                or result['selection_scope'] != 'fold_train_rows'
                or result['n_folds_scored'] != len(folds)
                or any(len(result[key]) != len(folds)
                       for key in ('recipe_per_fold', 'fold_scores', 'per_fold'))):
            raise ValueError(f'{name} has a different search or missing folds')
        for fold, recipe, row, score in zip(folds, result['recipe_per_fold'],
                                           result['per_fold'], result['fold_scores']):
            if (row.get('error') or row.get('skipped') or row['model'] != model or row['condition'] != condition
                    or row['evaluators_searched'] != evaluators
                    or row['selection_scope'] != 'fold_train_rows'
                    or type(row['fold']) is not int or row['fold'] != fold
                    or recipe['fold'] != fold or recipe.get('error')
                    or any(row[k] != v for k, v in recipe.items())):
                raise ValueError(f'{name} fold {fold} has inconsistent model or recipe records')
            # Counts at least as large as the pool become the whole pool in the engine.
            size = recipe['n_reps']
            counts = {n if n is not None and n < size else None for n in grid['rep_counts']}
            if (type(size) is not int or size <= 0 or recipe['rep_count'] not in counts
                    or recipe['internal_evaluator'] not in allowed or recipe['aug_condition'] != 'none'
                    or recipe['allocation_method'] not in grid['allocation_methods']
                    or recipe['importance_method'] not in grid['importance_methods']
                    or recipe['budget'] not in grid['budgets']
                    or type(recipe['n_features']) is not int or recipe['n_features'] <= 0):
                raise ValueError(f'{name} fold {fold} has an unexpected winning recipe')
            if (not _score(row['train_rows_score']) or not _score(score)
                    or not _same_score(row['held_out_score'], score)):
                raise ValueError(f'{name} fold {fold} has a missing or inconsistent score')
        first = result['recipe_per_fold'][0]
        if (result['recipe_is_from_fold'] != folds[0]
                or result['winning_evaluator'] != first['internal_evaluator']
                or any(result[k] != first[k] for k in ('budget', 'allocation_method', 'importance_method'))
                or result['n_features'] != round(np.mean([r['n_features'] for r in result['per_fold']]))):
            raise ValueError(f'{name} has an inconsistent first winner or mean width')
        held = float(np.mean(result['fold_scores']))
        train = float(np.mean([r['train_rows_score'] for r in result['per_fold']]))
        if (not _same_score(result['score_mean'], held)
                or not _same_score(result['score_std'], float(np.std(result['fold_scores'])))
                or not _same_score(result['search_mean'], train)
                or not _same_score(result['selection_bias'], held - train if lower else train - held)):
            raise ValueError(f'{name} has inconsistent training or held-out scores')
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f'{name} has an incomplete result ({exc})') from exc


def _comparison(matched, other, comparison, lower, *, difference_of_means):
    from experiments.complexity import c23_evaluator_model_matching as c23

    sign = -1 if lower else 1
    delta, count = c23._paired_fold_delta(matched, other, sign)
    if (not _same_score(comparison['delta_vs_matched'], delta)
            or comparison['n_paired_folds'] != count
            or comparison['width_gap_vs_matched_per_fold'] != c23._paired_width_gap(matched, other)):
        raise ValueError('c23 has inconsistent paired comparisons')
    if difference_of_means and not _same_score(
            comparison['delta_of_means'], sign * (matched['score_mean'] - other['score_mean'])):
        raise ValueError('c23 has an inconsistent difference between means')


def validate(data, dataset, folds):
    """Require one result per model, applicable condition and assigned fold."""
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from experiments.complexity import c23_evaluator_model_matching as c23
    from experiments.papers.search_inputs import expected_grid
    from kirby.registry import require

    try:
        full, _ = expected_grid(dataset, 'full')
        info = require(dataset)
        models = [m for m in full['models'] if m != 'knn']
        evaluators = full['internal_evaluators']
        if (not models or not folds or data.get('skipped') or data.get('error')
                or data.get('result_status', 'ok') != 'ok'
                or data.get('has_computed_results', True) is not True
                or not isinstance(data.get('reduced_search_id'), str) or not data['reduced_search_id']
                or data.get('dataset', dataset) != dataset or data.get('prediction_task', dataset) != dataset
                or data['metric'] != info.metric or data.get('metric_name', info.metric) != info.metric
                or data['lower_is_better'] is not info.lower_is_better
                or data['result_version'] != c23.RESULT_VERSION or data['n_outer_folds'] != 5
                or data['models_decided'] != models or data['models_tested'] != models
                or data['models_not_run'] != [] or data['arms_failed'] != []
                or data['selection_scope'] != 'fold_train_rows' or data['aug_condition'] != 'none'
                or data['conditions_run'] != list('ABCDE') or data['conditions_shipped'] != list('ABCDE')
                or data['budgets'] != full['budgets'] or data['budgets_decided'] != full['budgets']
                or data['condition_e_evaluators'] != evaluators):
            raise ValueError(f'c23 {dataset} has incomplete or mismatched models, settings or conditions')

        groups = {(r['model'], r['condition_type']): r for r in data['results']}
        sizes = dict(c23.NN_PAIRS)
        required = {(m, kind) for m in models for kind in ('ABC', 'E_quick_set')}
        required.update((m, 'D_nn_size') for m in models if m in sizes)
        if len(groups) != len(data['results']) or set(groups) != required:
            raise ValueError(f'c23 {dataset} has missing, duplicate or unexpected evaluator groups')

        # The worker checks the exact reduced axes against the prepared search.
        # The ledger checks the reduced search ID and every arm must agree here.
        grid = dict(full)
        first = groups[models[0], 'ABC']['scores']['A_matched']['search_grid']
        for key in REDUCED_AXES:
            chosen = first[key]
            if not chosen or chosen != [v for v in full[key] if v in chosen]:
                raise ValueError(f'c23 {dataset} has an invalid reduced list for {key}')
            grid[key] = chosen

        rows = {}
        for (model, kind), group in groups.items():
            if kind == 'ABC':
                labels = dict(zip(ABC, c23.MATCH_TABLE[model]))
                arms = {name: [evaluator] for name, evaluator in labels.items()}
            elif kind == 'D_nn_size':
                labels = dict(downstream=model, evaluator=sizes[model])
                arms = {kind: [sizes[model]]}
            else:
                labels = evaluators
                arms = {kind: evaluators}
            if (group.get('error') or group.get('skipped')
                    or group['evaluators'] != labels or set(group['scores']) != set(arms)):
                raise ValueError(f'c23 {model} has missing or unexpected {kind} evaluators')
            matched = groups[model, 'ABC']['scores']['A_matched']
            for name, requested in arms.items():
                score = group['scores'][name]
                validate_arm(score, model, name, requested, folds, grid, info.lower_is_better)
                for row in score['per_fold']:
                    rows[model, name, row['fold']] = row
                if name == 'E_quick_set' and (
                        score['evaluators_searched'] != evaluators
                        or score['evaluator_set_contains_matched'] is not (
                            'match' in evaluators or c23.MATCH_TABLE[model][0] in evaluators)
                        or score['winning_evaluator_is_from_fold'] != folds[0]
                        or score['winning_evaluator_per_fold'] != [
                            r['internal_evaluator'] for r in score['per_fold']]):
                    raise ValueError(f'c23 {model} has inconsistent evaluator winners')
                if name != 'A_matched':
                    comparison = group if kind == 'D_nn_size' else score
                    _comparison(matched, score, comparison, info.lower_is_better,
                                difference_of_means=kind == 'ABC')
        flat = {(r['model'], r['condition'], r['fold']): r for r in data['per_fold']}
        if len(flat) != len(data['per_fold']) or flat != rows:
            raise ValueError(f'c23 {dataset} per-fold rows disagree with the evaluator scores')
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f'c23 {dataset} has an incomplete result ({exc})') from exc
