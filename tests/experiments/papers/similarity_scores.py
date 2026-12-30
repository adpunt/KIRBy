"""Check Paper 3 similarity comparisons before saving or reusing their scores."""
from contextlib import contextmanager
from itertools import product
import json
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
        if value and (key in ('error', 'errors', 'failed', 'build_failed', 'not_computed')
                      or key.endswith('_error')):
            raise ValueError(f'{key} {value}')


def _score(value, what, *, undefined=False):
    _require(type(value) in (float, int)
             and (math.isfinite(value) or undefined and math.isnan(value)),
             f'Invalid {what} score')


def _her2_metric(task):
    from experiments.papers import paper2
    if task in paper2.TZ:
        return 'auc' if task == 'tz_her2_binary' else 'f1_weighted'


def _mutation_sizes(task, record, size='n_val'):
    from experiments.papers import her2_results
    metric = _her2_metric(task)
    if metric is None:
        _require(her2_results.FIELD not in record, 'Unexpected HER2 fold')
        return None
    _require(record.get('metric') == metric, 'Different HER2 metric')
    return her2_results.check_fold(record.get(her2_results.FIELD), record.get(size))


def measured(row, field, value, labels, predictions, metric, *, mutation_info=None):
    """Preserve an undefined score only when the fit actually returned finite predictions."""
    if mutation_info is not None:
        import numpy as np
        from experiments.papers import paper2
        task, counts, metric_fn = mutation_info
        _require(task in paper2.TZ and metric == _her2_metric(task), 'Different HER2 task or metric')
        pred = predictions
        if metric == 'auc' and np.ndim(predictions) == 2:
            # kNN gives class shares in increasing class order, as in score_prediction.
            shares = np.asarray(predictions)
            _require(shares.shape == (len(labels), 2) and not np.ma.is_masked(predictions)
                     and shares.dtype.kind in 'fiu' and np.isfinite(shares).all()
                     and (shares >= 0).all() and (shares <= 1).all()
                     and np.allclose(shares.sum(axis=1), 1), 'Invalid HER2 class probabilities')
            pred = shares[:, 1]
        scores = paper2.task_metrics(task, labels, pred, metric_fn, counts)
        row.setdefault('by_mutation_count', {})[field] = scores['by_mutation_count']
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


def _prediction(row, field, metric, scores=None, *, groups=None):
    if groups is None:
        _require('by_mutation_count' not in row, 'Unexpected HER2 test scores')
    else:
        from experiments.papers import paper2
        detail = row.get('by_mutation_count')
        expected = {field} if scores is None else set(scores)
        _require(isinstance(detail, dict) and set(detail) == expected and field in detail,
                 f'Missing or unexpected HER2 scores for {field}')
        paper2.check_mutation_scores(detail[field], sum(groups.values()), expected=groups)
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


def _knn(rows, axes, n_train, metric, *, groups=None):
    expected = set(product(axes['metrics'], axes['ks'], axes['schemes']))
    _require(len(rows) == len(expected) and {_setting(r) for r in rows} == expected,
             'Missing or repeated kNN setting')
    for row in rows:
        if row['k'] > n_train:
            _require('by_mutation_count' not in row and row['score'] is None and row['note'] == f'only {n_train} training rows',
                     'Invalid kNN training count')
        else:
            _prediction(row, 'score', metric, groups=groups)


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


def s01_rep(name, record, axes, n_pairs, width=None):
    """Check each distance before saving or reusing a representation in S01."""
    with _at(f'S01 {name}'):
        _errors(record)
        _require(type(record['dim']) is int and record['dim'] > 0
                 and (width is None or record['dim'] == width), 'Different feature count')
        scores = record['by_distance']
        _require(set(scores) == set(axes['metrics']), 'Different distances')
        for metric, score in scores.items():
            _errors(score)
            _require(score['distance'] == metric, 'Mislabeled distance')
            missing = score['sac_n_pairs_undefined_distance']
            _require(type(missing) is int and 0 <= missing <= n_pairs, 'Invalid pair count')
            reason = score.get('sac_undefined')
            value = score['sac_rho']
            if value is None:
                reasons = ('one pair',) if n_pairs == 1 else ('constant distances', 'constant label differences')
                _require(reason in reasons, f'Missing {metric} correlation')
            else:
                _score(value, 'Spearman')
                _require(reason is None and n_pairs > 1 and missing < n_pairs and -1 <= value <= 1,
                         f'Invalid {metric} correlation')


def s01_result(task, result, names, splits=None):
    from experiments.similarity import s01_similarity_baseline as s01
    from experiments.similarity.similarity_helpers import (
        PAIR_LABEL_SHUFFLES, SIMILARITY_EXTRA, knn_axes,
    )

    with _at(f'{task} S01'):
        _require(result['metric_name'] == 'spearman' and result['lower_is_better'] is False,
                 'Different correlation metric')
        records = result['folds']
        inputs = result['input_fingerprint']
        size = inputs['n_samples']
        widths = dict(inputs['reps'])
        _require(len(widths) == len(inputs['reps']) and names <= widths.keys(),
                 'Missing or duplicate S01 input representations')
        _require(inputs['n_splits'] == result['n_outer_folds'], 'Different S01 fold counts')
        _require(result['scaler_fit_scope'] == 'fold_train_rows', 'Different S01 scaling')
        axes = knn_axes(None, size)
        _require(result['knn_axes']['metrics'] == axes['metrics'], 'Different S01 distances')
        for i, fold in enumerate(records):
            _errors(fold)
            nt, nv = fold['n_train'], fold['n_val']
            _require(type(nt) is int and type(nv) is int and nt > 0 and nv >= 2 and nt + nv == size
                     and (splits is None or (nt, nv) == tuple(map(len, splits[i]))),
                     f'Different sample counts in fold {i}')
            _require(fold['scaler_fit_scope'] == result['scaler_fit_scope'],
                     f'Different S01 scaling in fold {i}')
            sample = fold['sac_sampling']
            count = sample['n_pairs']
            available = nv * (nv - 1) // 2
            _require(type(count) is int and type(sample['n_pairs_available']) is int
                     and sample['n_pairs_available'] == available
                     and count == min(available, SIMILARITY_EXTRA['n_sample']),
                     f'Invalid pair counts in fold {i}')
            _require(type(sample['n_permutations']) is int
                     and sample['n_permutations'] == PAIR_LABEL_SHUFFLES,
                     f'Different number of label shuffles in fold {i}')
            fitted = fold.get('training_view_widths', {})
            for name, rep in fold['reps'].items():
                # Training-dependent features can have a different width on every fold.
                s01_rep(name, rep, axes, count, fitted.get(name, widths[name]))
        summary = s01._summarise(records, names, axes, paper3=True)
        _require(json.dumps(summary, sort_keys=True) == json.dumps(result['by_rep'], sort_keys=True),
                 'S01 summary differs from the fold scores')


def _correlations(rows, axes, weightings):
    expected = set(product(axes['metrics'], ['unweighted', *weightings]))
    _require(len(rows) == len(expected) and {(r['distance'], r['weighting']) for r in rows} == expected,
             'Missing distance or importance comparison')
    for row in rows:
        _errors(row)
        if row['sac_rho'] is None:
            _require(row.get('sac_undefined') is True, 'Missing distance correlation')
        else:
            _score(row['sac_rho'], 'distance correlation')


def s02_fold(task, record, fold, models, axes, general, distance, methods, names):
    """Recreate each pairing from the training correlations, including the budget sweep."""
    from experiments.similarity import s02_hybrid_similarity as s02

    with _at(f'{task} s02 fold {fold}'):
        _errors(record)
        sel = record['selection']
        why = _selection(task, sel, sel, models)
        singles = record['singles']
        _require(record['fold'] == fold and set(singles) == set(names), 'Different fold or representations')
        for name, single in singles.items():
            with _at(name):
                _errors(single)
                for key in ('scores', 'training_scores'):
                    _correlations(single[key], axes, [s02._SINGLE_WEIGHT_METHOD])
        _require(set(record['by_budget']) == set(map(str, set(general).union(distance))),
                 'Missing feature budgets')
        for budget, block in [(None, record), *record['by_budget'].items()]:
            with _at('selected hybrids' if budget is None else f'{budget} features'):
                hybrids = block['hybrids']
                main = budget is None
                predictive = main or int(budget) in general
                knn = main or int(budget) in distance
                target = {}
                if main:
                    counts = {m: len(sel['models'][m]['hybrids']) for m in models}
                else:
                    counts = block['selected_counts']
                    _require(block['budget_features'] == int(budget)
                             and block['unavailable'] == (
                                 {'similarity_hybrid': why} if predictive and why else {}),
                             f"Unexpected missing comparison {block['unavailable']}")
                _require(set(counts) == (set(models) if predictive else set()), 'Missing model')
                for m, count in counts.items():
                    _require(count in (1, 2), f'Missing hybrid for {m}')
                    for rank in range(count):
                        target[f'{m}/hybrid{rank + 1}'] = sel['models'][m]['hybrids'][rank] if main else None
                if knn:
                    target['knn/distance_hybrid'] = sel['distance_hybrid'] if main else None
                if predictive and not why:
                    target['similarity_hybrid'] = sel['similarity_hybrid'] if main else None
                _require(set(hybrids) == set(target), 'Different selected hybrids')
                for arm, hybrid in hybrids.items():
                    with _at(arm):
                        _errors(hybrid)
                        recipe = hybrid['record']
                        _require(hybrid['width_built'] > 0 and (
                            recipe == target[arm] if main else recipe['budget_features'] == int(budget)),
                            'Different selected hybrid')
                        _correlations(hybrid['scores'], axes, methods)
                pairs = s02._model_pairs(
                    {m: dict(hybrids=range(n)) for m, n in counts.items()}, None,
                    distance_arm='knn/distance_hybrid' if knn else None,
                    similarity_arm='similarity_hybrid' if predictive and not why else None)
                expected = s02._comparisons(singles, hybrids, pairs, axes=axes, weight_methods=methods)
                _require(block['comparisons'] == expected, 'Different training winner or held-out difference')


def _expected_arms(task, record, models):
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
    return expected


def s05_fold(task, record, fold, models, axes, selection):
    from experiments.papers import s05_distances
    from experiments.similarity import s05_knn_prediction as s05

    with _at(f'{task} s05 fold {fold}'):
        groups = _mutation_sizes(task, record)
        _require(record['fold'] == fold, 'Wrong fold')
        for name, (source, selected) in _expected_arms(task, record, models).items():
            with _at(name):
                arm = record['arms'][name]
                _errors(arm)
                _require(arm['width_built'] > 0 and (
                    arm['kind'] == 'single' and arm['representation'] == selected if source is None else
                    arm['kind'] == 'hybrid' and arm['hybrid'] == selected), 'Different selected representation')
                _require(not arm['conditions_unavailable'] and set(arm['conditions']) == set(s05.CONDITIONS),
                         f"Missing weighting {arm['conditions_unavailable']}")
                extra = s05_distances.definitions(arm['training_feature_kind'])
                _require(arm['overlap_distances'] == extra, 'Missing or changed overlap distances')
                settings = dict(axes, metrics=[*axes['metrics'], *extra])
                for condition, result in arm['conditions'].items():
                    with _at(condition):
                        _errors(result)
                        _knn(result['rows'], settings, record['n_train'], record['metric'], groups=groups)
                        if selection == 'training':
                            _knn(result['training'], settings, record['n_train'] - 1, record['metric'])


def _s05_summary(result):
    from experiments.similarity import s05_knn_prediction as s05

    settings = result['paper3_settings']
    selection = settings['KIRBY_S05_SELECTION']
    _require(result['selection'] == selection and selection in ('equal', 'training'),
             'Different S05 selection rule')
    if selection == 'equal':
        _require(result['options'] == [s.strip() for s in settings['KIRBY_S05_OPTIONS'].split(',')],
                 'Different S05 hybrid choices')
    rebuilt = {k: result[k] for k in ('selection', 'options', 'per_fold')}
    s05._summarise(rebuilt, result['n_outer_folds'], result['knn_settings'], result['lower_is_better'],
                   result['metric'], quiet=True)
    for name in ('cells', 'fold_reselection', 'fold_reselection_result', 'selected_comparison'):
        # Undefined correlations are NaN, which does not compare equal to itself.
        _require(json.dumps(result[name], sort_keys=True) == json.dumps(rebuilt[name], sort_keys=True),
                 f'S05 {name} changed relative to the saved scores')
    for key in ('fixed_ref', 'fixed_ref_status'):
        _require(result['summary'].get(key) == rebuilt['summary'].get(key),
                 'S05 fixed comparison changed relative to the saved scores')


def _neighbours(cell, axes, n_train, prediction_metric, *, groups=None):
    _errors(cell)
    block = cell['neighbour']
    _errors(block)
    missing = block.get('weighted_unavailable')
    _require(cell['width_built'] > 0 and not cell.get('weighted_unavailable')
             and missing in (None, 'every importance value is 0'),
             'Missing features or feature importance')
    _knn(block['knn_rows'], axes, n_train, prediction_metric, groups=groups)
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
        groups = _mutation_sizes(task, record, 'n_held_out')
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
                _prediction(row, 'held_out_score', metric, groups=groups)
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
                        _neighbours(cell, axes, n, metric, groups=groups)
                        _prediction(cell, 'held_out_score', metric, groups=groups)
        _require([r['representation'] for r in record['neighbour_base']] == sel['knn_base'],
                 'Missing kNN comparison')
        for row in record['neighbour_base']:
            _neighbours(row, axes, n, metric, groups=groups)
        if why:
            _require(record['similarity_family'] == {'unavailable': why}, 'Wrong similarity exclusion')
        for family in (['distance_family'] if why else ['distance_family', 'similarity_family']):
            for b in budgets:
                with _at(f'{family} at {b} features'):
                    cell = record[family][str(b)]
                    _require(cell['budget_asked'] == b, 'Wrong feature budget')
                    _neighbours(cell, axes, n, metric, groups=groups)


def _qrasar(q, models, axes, n_train, top, conditions, metric, *, groups=None):
    _errors(q)
    expected = set(product(axes['metrics'], [k for k in axes['ks'] if k < n_train], axes['schemes']))
    for m in models:
        _prediction(q, m, metric, q['base_only'], groups=groups)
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
            _prediction(row, m, metric, row['scores'], groups=groups)


def _s10_tasks(tasks, models, axes, n_train, size, classification, metric, *, groups=None):
    from experiments.similarity import s10_importance_downstream as s10

    _errors(tasks)
    for cond in s10.CONDITIONS:
        _knn(tasks['weighted_knn'][cond], axes, n_train, metric, groups=groups)
    _qrasar(tasks['qrasar'], models, axes, n_train, s10._qrasar_screen_top(),
            s10.CONDITIONS, metric, groups=groups)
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
        groups = _mutation_sizes(task, record)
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
                _s10_tasks(scores['tasks'], models, axes, n, size, classification, record['metric'],
                           groups=groups)


def s10_fold(task, record, models, axes):
    with _at(f"{task} s10 fold {record.get('fold')}"):
        for name, (source, selected) in _expected_arms(task, record, models).items():
            s10_arm(task, record, name, record['arms'][name], models, axes, source, selected)


def check_result(task, key, result, folds):
    """Check a completed comparison before reuse, audit or the S09 summary."""
    from experiments.papers import plan
    if task not in plan.PAPER3_DATASETS or key not in ('s02', 's05', 's08', 's10'):
        return
    from experiments._shared import FULL_BUDGETS, DISTANCE_BUDGETS
    from experiments.similarity.similarity_helpers import knn_axes

    with _at(f'{task} {key}'):
        models = sorted(m for m in plan._registered_models(task) if m != 'knn')
        scores = result['results'] if key == 's10' else result
        _require(models and sorted(scores['models']) == models, 'Different prediction models')
        records = scores['folds'] if key in ('s02', 's08') else list(scores['per_fold'].values())
        if key == 's02':
            from experiments.papers import augmentation
            names = augmentation.views_for(task)['general']
            _require(scores['budgets']['general'] == list(FULL_BUDGETS)
                     and scores['budgets']['distance'] == list(DISTANCE_BUDGETS)
                     and scores['weight_methods'], 'Different S02 feature budgets or missing weights')
        elif key == 's08':
            budgets = sorted(set(FULL_BUDGETS).union(DISTANCE_BUDGETS))
            _require(scores['general_budgets'] == scores['distance_budgets'] == budgets,
                     'Different S08 feature budgets')
        elif key == 's10':
            from experiments.similarity import s10_importance_downstream as s10
            _require(sorted(scores['qrasar_models']) == models and not scores['qrasar_models_missing'],
                     'Missing q-RASAR models')
            _require(scores['qrasar_screen']['top'] == s10._qrasar_screen_top()
                     and scores['weighting_settings']['gp_lengthscale_starts'] == s10._gp_lengthscale_starts(),
                     'Different q-RASAR or GP settings')
        _require(sorted(r['fold'] for r in records) == list(folds), 'Different folds')
        for rec in records:
            count = rec['n_train'] + rec[{'s02': 'n_test', 's08': 'n_held_out'}.get(key, 'n_val')]
            axes = knn_axes(None, count)
            given = scores['knn_axes' if key in ('s02', 's08') else 'knn_settings']
            _require(all(given[k] == axes[k] for k in ('metrics', 'ks', 'schemes')), 'Different kNN settings')
            if key == 's02':
                s02_fold(task, rec, rec['fold'], models, axes, FULL_BUDGETS, DISTANCE_BUDGETS,
                         scores['weight_methods'], names)
            elif key == 's05':
                s05_fold(task, rec, rec['fold'], models, axes, scores['selection'])
            elif key == 's08':
                s08_fold(task, rec, rec['fold'], models, budgets, axes)
            else:
                s10_fold(task, rec, models, axes)
        if key == 's05':
            _s05_summary(scores)
        if key == 's10':
            _require(scores['gp_diagnostic'] == s10._gp_diagnostic(scores['per_fold'], task),
                     'Different GP fit counts')
