"""Check the fits inside each Paper 3 S08 fold and S10 comparison."""
from contextlib import contextmanager
from itertools import product
import math
import os


def papers():
    return bool(os.getenv('KIRBY_PAPERS_RUN')) and os.getenv('KIRBY_PAPER3') == '1'


@contextmanager
def _at(name):
    try:
        yield
    except (KeyError, TypeError, AttributeError, IndexError, ValueError, OverflowError) as exc:
        raise ValueError(f'Incomplete {name}. {exc}') from exc


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _errors(row):
    for key, value in row.items():
        if value and (key in ('error', 'errors', 'failed') or key.endswith('_error')):
            raise ValueError(f'{key} {value}')


def _score(value, what, *, undefined=False):
    _require(type(value) in (float, int)
             and (math.isfinite(value) or undefined and math.isnan(value)),
             f'Invalid {what} score')


def measured(row, field, value, labels, predictions, metric):
    """Preserve an undefined score only when the fit actually returned finite predictions."""
    if not math.isnan(value) or not papers():
        return value
    import numpy as np

    y, p = np.asarray(labels), np.asarray(predictions)
    if len(y) and len(p) == len(y) and np.isfinite(y).all() and np.isfinite(p).all():
        reason = None
        if metric in ('spearman', 'pearson'):
            if np.ptp(p) == 0:
                reason = 'constant predictions'
            elif np.ptp(y) == 0:
                reason = 'constant labels'
        elif metric == 'auc' and len(np.unique(y)) == 1:
            reason = 'one class'
        if reason:
            row.setdefault('undefined_scores', {})[field] = reason
    return value


def _prediction(row, field, metric, scores=None):
    value = (row if scores is None else scores)[field]
    reason = row.get('undefined_scores', {}).get(field)
    if reason:
        _require(type(value) is float and math.isnan(value) and (
            metric in ('spearman', 'pearson') and reason in ('constant predictions', 'constant labels')
            or metric == 'auc' and reason == 'one class'), f'Invalid undefined {field} score')
    else:
        _score(value, field)


def _setting(row):
    _errors(row)
    return row['distance'], row['k'], row['scheme']


def _knn(rows, axes, n_train, metric):
    expected = set(product(axes['metrics'], axes['ks'], axes['schemes']))
    _require(len(rows) == len(expected) and {_setting(r) for r in rows} == expected,
             'Missing or repeated kNN setting')
    for row in rows:
        if row['k'] > n_train:
            _require(row['score'] is None and row['note'] == f'only {n_train} training rows',
                     'Invalid kNN training count')
        else:
            _prediction(row, 'score', metric)


def _selection(task, record, selection, models):
    from experiments.dataset_policy import similarity_objective_undefined

    _errors(record)
    why = similarity_objective_undefined(task)
    _require(record['unavailable'] == ({'similarity_hybrid': why} if why else {}),
             f"Unexpected missing comparison {record['unavailable']}")
    _require(selection['distance_hybrid'] and bool(selection['similarity_hybrid']) == (not why),
             'Missing or unexpected distance or similarity hybrid')
    _require(len(selection['knn_base']) == len(set(selection['knn_base'])) == 2,
             'Expected both single representations for kNN')
    _require(set(selection['models']) == set(models), 'Missing model')
    for model in models:
        selected = selection['models'][model]
        _require(1 <= len(selected['hybrids']) <= 2, f'Missing hybrid for {model}')
    return why


def _neighbours(cell, axes, n_train, prediction_metric):
    _errors(cell)
    block = cell['neighbour']
    _errors(block)
    missing = block.get('weighted_unavailable')
    _require(cell['width_built'] > 0 and not cell.get('weighted_unavailable')
             and missing in (None, 'every importance value is 0'),
             'Missing features or feature importance')
    _knn(block['knn_rows'], axes, n_train, prediction_metric)
    for metric in axes['metrics']:
        row = block['by_distance'][metric]
        _errors(row)
        # Constant distances or label differences have undefined rank correlation.
        # The measured value is NaN. An absent key or a failed calculation differs.
        _score(row['sac_unweighted'], metric, undefined=True)
        _score(row['dist_corr_with_full'], metric, undefined=True)
        if not missing:
            _score(row['sac_weighted'], metric, undefined=True)
            _score(row['dist_corr_with_full_weighted'], metric, undefined=True)
        for k in axes['ks']:
            if k <= n_train:
                _score(row['violation_rate'][str(k)], f'{metric} k={k} violation')


def s08_fold(task, record, fold, models, budgets, axes):
    with _at(f'{task} s08 fold {fold}'):
        _require(record['fold'] == fold, 'Wrong fold')
        sel = record['selection']
        why = _selection(task, record, sel, models)
        n, metric = record['n_train'], record['metric']
        for model in models:
            rows = record['prediction_base'][model]
            _require(len(rows) == 2 and [r['representation'] for r in rows] == sel['models'][model]['base'],
                     f'Missing single representation for {model}')
            for row in rows:
                _errors(row)
                _prediction(row, 'held_out_score', metric)
            for b in budgets:
                with _at(f'{model} at {b} features'):
                    result = record['prediction'][model][str(b)]
                    _errors(result)
                    cells = result['hybrids']
                    ranks = [c['rank'] for c in cells]
                    shortfall = f'the per-fold search holds 1 hybrid(s) for {model} at {b} features'
                    _require(ranks == [1, 2] or ranks == [1] and result.get('shortfall') == shortfall,
                             'Missing selected hybrid')
                    for cell in cells:
                        _require(cell['budget_asked'] == b, 'Wrong feature budget')
                        _neighbours(cell, axes, n, metric)
                        _prediction(cell, 'held_out_score', metric)
        _require([r['representation'] for r in record['neighbour_base']] == sel['knn_base'],
                 'Missing kNN comparison')
        for row in record['neighbour_base']:
            _neighbours(row, axes, n, metric)
        if why:
            _require(record['similarity_family'] == {'unavailable': why}, 'Wrong similarity exclusion')
        for family in (['distance_family'] if why else ['distance_family', 'similarity_family']):
            for b in budgets:
                with _at(f'{family} at {b} features'):
                    cell = record[family][str(b)]
                    _require(cell['budget_asked'] == b, 'Wrong feature budget')
                    _neighbours(cell, axes, n, metric)


def _qrasar(q, models, axes, n_train, top, conditions, metric):
    _errors(q)
    expected = set(product(axes['metrics'], [k for k in axes['ks'] if k < n_train], axes['schemes']))
    for m in models:
        _prediction(q, m, metric, q['base_only'])
    rows = {}
    for cond in conditions:
        screen = q['screen'][cond]
        _errors(screen)
        table = screen['table']
        _require(expected and len(table) == len(expected) and {_setting(r) for r in table} == expected,
                 f'Incomplete q-RASAR screen for {cond}')
        _require(screen['scored_on'] in ('inner_holdout', 'training_rows')
                 and all(r['scored_on'] == screen['scored_on'] for r in table),
                 'Unexpected samples for q-RASAR screening')
        for row in table:
            _prediction(row, 'score', metric)
        valid = {_setting(r) for r in table if math.isfinite(r['score'])}
        kept = [_setting(r) for r in screen['kept']]
        _require(len(kept) == (min(top, len(valid)) if top > 0 else len(valid))
                 and set(kept) <= valid
                 and len(set(kept)) == len(kept)
                 and set(kept) == {_setting(r) for r in table if r['kept']},
                 f'Missing selected q-RASAR setting for {cond}')
        rows.update({(cond, rank): choice for rank, choice in enumerate(kept, 1)})
    _require(len(rows) == len(q['rows']), 'Missing q-RASAR fits')
    for row in q['rows']:
        _require(rows.pop((row['condition'], row['screen_rank'])) == _setting(row),
                 'Wrong selected q-RASAR setting')
        for m in models:
            _prediction(row, m, metric, row['scores'])


def _s10_tasks(tasks, models, axes, n_train, size, classification, metric):
    from experiments.similarity import s10_importance_downstream as s10

    _errors(tasks)
    for cond in s10.CONDITIONS:
        _knn(tasks['weighted_knn'][cond], axes, n_train, metric)
    _qrasar(tasks['qrasar'], models, axes, n_train, s10._qrasar_screen_top(), s10.CONDITIONS, metric)
    for key, limit in [('weighted_gp', s10._GP_MAX_SAMPLES), ('weighted_svr', s10._SVR_MAX_SAMPLES)]:
        task = tasks[key]
        _errors(task)
        if classification or size > limit:
            reason = 'classification (regressor)' if classification else f'{size} molecules > {limit}'
            _require(task == {'skipped': True, 'reason': reason}, f'Wrong exclusion for {key}')
            continue
        _require(not task.get('skipped'), f'Unexpected exclusion for {key}')
        if key == 'weighted_svr':
            for cond in s10.CONDITIONS:
                _prediction(task, cond, metric)
        else:
            # A fit at the length-scale bound still counts in the diagnostic.
            for start in s10._gp_lengthscale_starts():
                pair = task[start]
                _errors(pair)
                for cond in s10.CONDITIONS:
                    fit = pair[cond + '_fit']
                    _require(type(fit['at_bound']) is bool and fit['lengthscale_start'] == start,
                             'Missing GP fit diagnostic')
                    _score(pair[cond], f'GP {cond}', undefined=(
                        fit['constant_predictor'] is True and metric in ('spearman', 'pearson')))


def s10_arm(task, record, name, arm, models, axes, source, selected):
    from experiments._shared import FULL_BUDGETS, DISTANCE_BUDGETS
    from experiments.papers import plan

    with _at(f"{task} s10 fold {record.get('fold')} {name}"):
        _errors(arm)
        if source is None:
            _require(arm['kind'] == 'single' and arm['representation'] == selected,
                     'Different single representation')
            widths = {'all'}
        else:
            _require(arm['kind'] == 'hybrid' and arm['hybrid'] == selected and arm['source_search'] == source,
                     'Different selected hybrid')
            budgets = DISTANCE_BUDGETS if source == 'distance' else FULL_BUDGETS
            recipe = selected['budget_features']
            widths = set(map(str, [*budgets, recipe]))
            _require(arm['recipe_width_key'] == str(recipe) and set(map(str, arm['budgets'])) == widths,
                     'Different feature budgets')
        _require(set(arm['widths']) == widths, 'Missing feature budgets')
        n = record['n_train']
        size = n if task == 'herg_ic50' else n + record['n_val']
        classification = plan.dataset_info(task)[1] == 'classification'
        for width, scores in arm['widths'].items():
            with _at(f'{width} features'):
                _errors(scores)
                _require(scores['width_built'] > 0 and (
                    source is None or str(scores['budget_features']) == width), 'Wrong feature budget')
                _s10_tasks(scores['tasks'], models, axes, n, size, classification, record['metric'])


def s10_fold(task, record, models, axes):
    with _at(f"{task} s10 fold {record.get('fold')}"):
        why = _selection(task, record, record, models)
        expected = {f'single_knn{i}': (None, rep) for i, rep in enumerate(record['knn_base'], 1)}
        expected['distance_hybrid'] = ('distance', record['distance_hybrid'])
        missing = {}
        if why:
            missing['similarity_hybrid'] = why
        else:
            expected['similarity_hybrid'] = ('similarity', record['similarity_hybrid'])
        for m in models:
            selected = record['models'][m]['hybrids']
            for rank, entry in enumerate(selected, 1):
                expected[f'general_{m}_{rank}'] = ('general', entry)
            if len(selected) == 1:
                missing[f'general_{m}_2'] = (
                    f'the per-fold general search gave {m} fewer than 2 hybrids with distinct selected features')
        _require(set(record['arms']) == set(expected) and record['arms_missing'] == missing,
                 'Missing comparison or unexpected exclusion')
        for name, (source, selected) in expected.items():
            s10_arm(task, record, name, record['arms'][name], models, axes, source, selected)


def check_result(task, key, result, folds):
    """Check a completed comparison before reuse, audit or the S09 summary."""
    from experiments.papers import plan
    if task not in plan.PAPER3_DATASETS or key not in ('s08', 's10'):
        return
    from experiments._shared import FULL_BUDGETS, DISTANCE_BUDGETS
    from experiments.similarity.similarity_helpers import knn_axes

    with _at(f'{task} {key}'):
        models = sorted(m for m in plan._registered_models(task) if m != 'knn')
        scores = result if key == 's08' else result['results']
        _require(models and sorted(scores['models']) == models, 'Different prediction models')
        if key == 's08':
            records = scores['folds']
            budgets = sorted(set(FULL_BUDGETS).union(DISTANCE_BUDGETS))
            _require(scores['general_budgets'] == scores['distance_budgets'] == budgets,
                     'Different S08 feature budgets')
        else:
            from experiments.similarity import s10_importance_downstream as s10
            records = list(scores['per_fold'].values())
            _require(sorted(scores['qrasar_models']) == models and not scores['qrasar_models_missing'],
                     'Missing q-RASAR models')
            _require(scores['qrasar_screen']['top'] == s10._qrasar_screen_top()
                     and scores['weighting_settings']['gp_lengthscale_starts'] == s10._gp_lengthscale_starts(),
                     'Different q-RASAR or GP settings')
        _require(sorted(r['fold'] for r in records) == list(folds), 'Different folds')
        for rec in records:
            count = rec['n_train'] + rec['n_held_out' if key == 's08' else 'n_val']
            axes = knn_axes(None, count)
            given = scores['knn_axes' if key == 's08' else 'knn_settings']
            _require(all(given[k] == axes[k] for k in ('metrics', 'ks', 'schemes')), 'Different kNN settings')
            if key == 's08':
                s08_fold(task, rec, rec['fold'], models, budgets, axes)
            else:
                s10_fold(task, rec, models, axes)
        if key == 's10':
            _require(scores['gp_diagnostic'] == s10._gp_diagnostic(scores['per_fold'], task),
                     'Different GP fit counts')
