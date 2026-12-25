"""Match n47's individual held-out fits to the per-fold measurements.

A configuration can be unavailable on one fold or one repetition. Match the
saved scores to the exact fits and check the separate comparisons using
features selected on the original training labels.
"""
from __future__ import annotations

import hashlib
import json
import math


_CLEAN = 'labels_as_delivered'
_MOVE = 'n27_move_toward_oof'
_TWINS = (_MOVE + '__random_twin', _MOVE + '__shuffled_twin')
_UNRECORDED = object()


def _number(value):
    """Both JSON null and NaN denote an undefined measurement."""
    if value is None:
        return None
    if type(value) not in (int, float) or math.isinf(value):
        raise ValueError(f'Invalid n47 score {value!r}')
    return None if math.isnan(value) else value


def _same(actual, expected, field):
    if _number(actual) != _number(expected):
        raise ValueError(f'n47 {field} differs from the recorded fit')


def _score(row, name):
    """Return the score and held-out MSE exactly as n47._mse computes it."""
    score = _number(row['score_' + name])
    metrics = row['all_' + name]
    if row['metric'] in metrics:
        _same(metrics[row['metric']], score, 'all_' + name)
    rmse = _number(metrics['rmse'])
    if rmse is not None and rmse < 0:
        raise ValueError('Negative n47 RMSE')
    return score, None if rmse is None else rmse ** 2


def _match(actual, expected, name):
    score, mse = actual
    _same(score, expected[0], 'score_' + name)
    if expected[1] is _UNRECORDED:
        return
    other = _number(expected[1])
    # n37 computes the plain MSE directly from residuals. Squaring a
    # square-rooted score can differ in the last floating-point digits.
    if mse != other and (None in (mse, other) or not math.isclose(mse, other, rel_tol=1e-12)):
        raise ValueError(f'n47 all_{name} RMSE differs from the recorded MSE')


def _count_fits(section, depth):
    """Count the terminal per-fit dictionaries without holding copies of them."""
    if depth == 1:
        return len(section)
    return sum(_count_fits(values, depth - 1) for values in section.values())


def check_inputs(configs, models, spaces):
    """A reason for one missing hybrid cannot excuse a failed search or fit."""
    from experiments.noise.noise_identity import unavailable_input
    if set(configs) != set(models):
        raise ValueError('Incomplete n47 model list')
    for model, config in configs.items():
        missing = config.get('configurations_unavailable', {})
        built = set(config['n_features'])
        if (not built or set(spaces) - built != set(missing) or built - set(spaces)
                or any(not unavailable_input(k, v) for k, v in missing.items())):
            raise ValueError(f'Incomplete n47 configurations for {model}')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def fold_identity(dataset, fold, info):
    """Both selections must use the same ordered molecules and held-out labels."""
    return _digest([dataset, fold, info['n_train'], info['n_held_out'],
                    info['training_samples_id'], info['heldout_samples_id'],
                    info['original_labels_id'], info['heldout_labels_id']])


def fit_identity(record):
    """Keep a measurement with its model, selection, training labels and scores."""
    return _digest({k: v for k, v in record.items() if k != 'fit_id'})


def fit_context(fold, model, condition, info, labels):
    return dict(fold=fold, model=model, condition=condition, level=labels['level'],
                draw=labels['draw'], fold_id=info['fold_id'],
                fit_labels_id=labels['labels_id'], n_corrupted_train=labels['n_corrupted_train'],
                injected_variance=labels['injected_variance'])


def original_context(context, reference):
    """Match the selection and exact reference fit from level zero."""
    return dict(context, reference_fit_id=reference['fit_id'], **{k: reference[k] for k in (
        'space', 'configuration', 'n_features', 'features_id', 'selection_labels_id')})


def _array_id(value):
    # noise_cache.array_hash covers the dtype, shape and every value in order.
    return isinstance(value, str) and len(value) == 40 and all(c in '0123456789abcdef' for c in value)


def check_fit(record, expected, metric):
    """Also used at restart, before accepting a separate original-selection fit."""
    from experiments.noise.d_vs_dprime import ALL_METRICS
    if (type(record['fold']) is not int or type(record['draw']) is not int
            or type(record['level']) not in (float, int)
            or any(record[k] != v for k, v in expected.items())
            or record['fit_id'] != fit_identity(record)
            or not _array_id(record['features_id'])
            or type(record['n_features']) is not int or record['n_features'] < 1
            or record['metric'] != metric):
        raise ValueError('Wrong n47 fit, labels or selected features')
    metrics = record['heldout_metrics']
    if set(metrics) != set(ALL_METRICS['regression']):
        raise ValueError('Incomplete n47 held-out metrics')
    for value in metrics.values():
        _number(value)
    _number(record['heldout_score_clean_labels_same_features'])
    _number(record['heldout_score'])
    if metric in metrics:
        _same(record['heldout_score'], metrics[metric], 'held-out score')
    rmse = _number(metrics['rmse'])
    if rmse is None or rmse < 0:
        raise ValueError('Missing or invalid n47 held-out RMSE')
    _same(record['heldout_mse'], rmse ** 2, 'held-out MSE')
    if _number(record['heldout_mse_clean_labels_same_features']) is None:
        raise ValueError('Missing n47 original fit MSE')


def _same_metrics(measured, expected):
    if set(measured) != set(expected):
        raise ValueError('Different n47 held-out metrics')
    for name, value in expected.items():
        _same(measured[name], value, name)


def same_fit(context, reference, current):
    """The requested predictions already exist in either of these cases."""
    if context['fit_labels_id'] == reference['fit_labels_id']:
        return reference
    if current is not None and current['features_id'] == reference['features_id']:
        return current
    return None


def check_original_fit(extra, context, reference, current, metric):
    check_fit(extra, original_context(context, reference), metric)
    _same(extra['heldout_score_clean_labels_same_features'], reference['heldout_score'], 'original fit')
    _same(extra['heldout_mse_clean_labels_same_features'], reference['heldout_mse'], 'original fit MSE')
    same = same_fit(context, reference, current)
    if same is not None:
        _same(extra['heldout_score'], same['heldout_score'], 'identical fit')
        _same_metrics(extra['heldout_metrics'], same['heldout_metrics'])


def _check_combinations(summary, dataset, condition, folds, by_pass, index):
    """Require exactly one damaged fit for each available level-zero selection.

    A later selection can lose or gain a hybrid. Only the original selection
    determines whether fitting that hybrid on the damaged labels is possible.
    """
    metric = summary['metric']
    original = {}
    for r in summary['c10']['original_selection_fits']:
        key = r['fold'], r['model'], r['space'], r['level'], r['draw']
        if key in original:
            raise ValueError(f'Duplicate n47 original selection fit {key}')
        original[key] = r
    if set(summary['folds']) != {str(f) for f in folds}:
        raise ValueError('Missing or unexpected n47 selection fold')
    for f in folds:
        info = summary['folds'][str(f)]
        if (info['fold_id'] != fold_identity(dataset, f, info)
                or type(info['n_train']) is not int or type(info['n_held_out']) is not int
                or min(info['n_train'], info['n_held_out']) < 1
                or not all(_array_id(info[k]) for k in (
                    'training_samples_id', 'heldout_samples_id', 'original_labels_id',
                    'heldout_labels_id'))):
            raise ValueError(f'Wrong n47 molecules or labels on fold {f}')
        labels = {(item['level'], item['draw']): item for item in info['label_sets']}
        if (set(labels) != by_pass or len(labels) != len(info['label_sets'])
                or labels[0., 0]['labels_id'] != info['original_labels_id']
                or labels[0., 0]['n_corrupted_train'] or labels[0., 0]['injected_variance']):
            raise ValueError(f'Wrong n47 training labels on fold {f}')
        for (level, rep), target in labels.items():
            if (type(level) not in (int, float) or type(rep) is not int
                    or not _array_id(target['labels_id'])
                    or type(target['n_corrupted_train']) is not int
                    or not 0 <= target['n_corrupted_train'] <= info['n_train']
                    or not math.isfinite(target['injected_variance']) or target['injected_variance'] < 0):
                raise ValueError(f'Invalid n47 training labels on fold {f}')
            for model in summary['models']:
                context = fit_context(f, model, condition, info, target)
                for space in summary['configuration_spaces']:
                    key = f, model, space, level, rep
                    current = index.get(key)
                    if current is not None:
                        check_fit(current, dict(context, space=space,
                                                selection_labels_id=target['labels_id']), metric)
                    ref = index.get((f, model, space, 0., 0))
                    if not level or ref is None:
                        continue
                    extra = original.pop(key, None)
                    if extra is None:
                        raise ValueError(f'Missing n47 original selection fit {key}')
                    check_original_fit(extra, context, ref, current, metric)
    if original:
        raise ValueError(f'Unexpected n47 original selection fit {next(iter(original))}')


def _condition_fits(summary, dataset, condition, folds):
    """Index c10's successful fits. The Gaussian n27 section reuses them."""
    by_pass = {(0., 0)} | {(level, draw) for level in summary['levels'] if level
                           for draw in range(summary['draws_per_nonzero_level'])}
    models = summary['models']
    spaces = summary['configuration_spaces']
    missing = summary['unavailable']
    seen = {}
    gaussian = condition == 'gaussian'
    if gaussian:
        injected = summary['n27_injected']['per_fold']
        references = damaged = 0
    for record in summary['c10']['records']:
        fold, model, space = record['fold'], record['model'], record['space']
        level, draw = record['level'], record['draw']
        if (record['condition'] != condition or fold not in folds or model not in models
                or space not in spaces or (level, draw) not in by_pass):
            raise ValueError('Unexpected n47 c10 configuration, fold or draw')
        fit = fold, model, space, level, draw
        if fit in seen:
            raise ValueError(f'Duplicate n47 summary fit {fit}')
        seen[fit] = record
        measured = record['heldout_score'], record['heldout_mse'], record.get('heldout_metrics')
        clean = (record['heldout_score_clean_labels_same_features'],
                 record.get('heldout_mse_clean_labels_same_features', _UNRECORDED))
        if gaussian and record['heldout_mse'] is not None:
            f = f'f{fold}'
            if level == 0:
                check = injected['reference'][space][model][f]
                references += 1
            else:
                lv = f'{level:g}'
                check = injected['injected'][space][lv][model][f'l{lv}d{draw}{f}']
                damaged += 1
                if check['fold'] != f:
                    raise ValueError('Wrong n47 injected fold')
                _same(check['injected_variance'], record['injected_variance'], 'injected variance')
            _same(check['score'], measured[0], 'Gaussian score')
            _same(check['mse'], measured[1], 'Gaussian MSE')
        key = fold, model, space, 'c10_score_drop', 'no_treatment', condition, level, draw
        yield key, (measured, clean, None)

    if gaussian and (_count_fits(injected['reference'], 3) != references
                     or _count_fits(injected['injected'], 4) != damaged):
        raise ValueError('Unmatched n47 Gaussian scores')

    if (summary.get('input_fingerprint', {}).get('reduced_search_ids')
            or 'original_selection_fits' in summary['c10']
            or any('fit_id' in r for r in seen.values())):
        from experiments.noise.noise_identity import unavailable_input
        requested = {(f, m, sp, lv, d) for f in folds for m in models for sp in spaces
                     for lv, d in by_pass}
        for item in summary['unavailable_by_pass']:
            key = tuple(item['key'])
            if key not in requested or key in seen or not unavailable_input(key[2], item['reason']):
                raise ValueError(f'Invalid n47 exclusion {key}')
            requested.remove(key)
        if requested != set(seen):
            raise ValueError('Missing n47 scores for a model, input or repetition')
        _check_combinations(summary, dataset, condition, folds, by_pass, seen)
        return
    # Older standalone reports collected unavailable spaces across repetitions.
    for fold in folds:
        for model in models:
            prefix = f'f{fold}|{model}'
            for space in spaces:
                if missing.get(prefix) or missing.get(f'{prefix}|{space}'):
                    continue
                if any((fold, model, space, lv, d) not in seen for lv, d in by_pass):
                    raise ValueError(f'Missing n47 c10 fit for {prefix}|{space}')


def check_condition_summary(summary, dataset, condition, folds):
    """Check the original scores as well as the new fits before replacing a summary."""
    from experiments.noise.d_vs_dprime import jsonl_records
    path = summary['rows']['rows_file']
    fits = (_condition_fits(summary, dataset, condition, folds) if path is None else
            check_measurement_scores(jsonl_records(path), summary, dataset, condition, folds))
    for _ in fits:
        pass


def _removal_fits(part, folds):
    """The reference fit has no row of its own, including at share 1."""
    data = part['per_fold']
    references = removals = moves = 0
    for fold in folds:
        for model, config in part['fold_configurations'][str(fold)].items():
            for space in config['n_features']:
                f = f'f{fold}'
                ref = data['reference'][space][model][f]
                clean = ref['score'], ref['mse']
                _same(config['held_out_score_correct_labels'][space], clean[0], 'reference score')
                references += 1
                for share in part['shares']:
                    if share >= 1:
                        continue
                    label = f'{share:g}'
                    draws = data['removal_cost'][space][label][model]
                    for draw in range(part['repeats']):
                        item = draws[f'r{draw}'][f]
                        setting = f'share={label}|draw=r{draw}'
                        key = fold, model, space, 'n27_removal_cost', setting, 'none', None, draw
                        removals += 1
                        yield key, (clean, clean, (item['score'], item['mse']))
                for alpha in part['alphas']:
                    label = f'{alpha:g}'
                    item = data['relabelled'][space][label][model][f]
                    key = fold, model, space, _MOVE, f'alpha={label}', 'none', None, 0
                    moves += 1
                    yield key, (clean, clean, (item['score'], item['mse']))
    if (_count_fits(data['reference'], 3) != references or _count_fits(data['removal_cost'], 5) != removals
            or _count_fits(data['relabelled'], 4) != moves):
        raise ValueError('Unmatched n47 removal or relabelling scores')


def _error_fits(part, folds, curves):
    """n37 keeps one plain fit and a possibly empty SIMEX curve for each input."""
    completed = set()
    for rec in part['per_fold']:
        fold = rec['fold']
        if fold not in folds or fold in completed:
            raise ValueError('Wrong or repeated n47 model-error fold')
        completed.add(fold)
        n_inputs = sum(len(config['n_features']) for config in rec['models'].values())
        if _count_fits(rec['model_error'], 2) != n_inputs or _count_fits(rec['simex'], 2) != n_inputs:
            raise ValueError(f'Missing or unmatched n47 model-error fits on fold {fold}')
        if rec.get('refused'):
            continue
        for model, config in rec['models'].items():
            for space in config['n_features']:
                item = rec['model_error'][model][space]
                clean = item['held_out_score'], item['mse']
                key = fold, model, space, 'n37_model_error', _CLEAN, 'none', None, 0
                yield key, (clean, clean, None)
                simex = rec['simex'][model][space]
                grid = _number(rec['simex_s2_grid'])
                if grid is None or grid <= 0:
                    if not simex.get('not_run'):
                        raise ValueError('Missing n47 SIMEX reason')
                    continue
                _same(simex['s2_grid'], grid, 'SIMEX grid')
                for lam in part['simex_lambdas']:
                    setting = f'lambda={lam:g}|s2_grid={grid:.6g}'
                    prefix = fold, model, space, 'n37_simex', setting, 'simex_gaussian', float(lam)
                    curves[prefix] = simex['per_draw'][f'{lam:g}'], {}
                    for draw in part['simex_draws']:
                        yield (*prefix, draw), (None, clean, None)
    if completed != set(folds):
        raise ValueError('Missing n47 model-error fold')


def _check_curves(curves, draws):
    # Only draws with a finite RMSE went into n47's two parallel lists.
    # A partial run can finish draws out of file order, so use their IDs.
    for key, (summary, values) in curves.items():
        fitted = [values[d] for d in draws if values[d][1] is not None]
        if len(fitted) != len(summary['held_out_score']) or len(fitted) != len(summary['mse']):
            raise ValueError(f'Missing n47 SIMEX measurements for {key}')
        for i, pair in enumerate(fitted):
            _match(pair, (summary['held_out_score'][i], summary['mse'][i]), 'D')


def _row_key(row, summary, dataset):
    # These three constant fields and the eight fields below form the full
    # d_vs_dprime.KEY_FIELDS identity. A clean c10 fit still names its condition.
    if (row['dataset'] != dataset or row['experiment'] != 'n47' or row['similarity_setting'] != 'none'
            or row['metric'] != summary['metric'] or row['lower_is_better'] is not summary['lower_is_better']
            or type(row['fold']) is not int or type(row['draw']) is not int
            or (row['level'] is not None and type(row['level']) not in (int, float))):
        raise ValueError('Wrong n47 score identity or metric')
    return (row['fold'], row['model'], row['model_input'], row['method'], row['method_setting'],
            row['noise_condition'], row['level'], row['draw'])


def check_measurement_scores(rows, summary, dataset, condition, folds):
    """Yield each original row once. Exhaust the iterator to verify coverage."""
    pending, controls, curves = {}, {}, {}
    clean = condition == _CLEAN
    try:
        folds = tuple(folds)
        if summary.get('noise_condition', summary.get('part')) != condition:
            raise ValueError('Wrong n47 condition')
        fp = summary.get('input_fingerprint', {})
        if fp.get('reduced_search_ids'):
            from experiments.noise.noise_identity import model_inputs
            models, spaces = model_inputs(dataset, fp['noise_hybrid_roles'])
            section = summary['n37'] if clean else summary
            if section['models'] != models or section['models_decided'] != models:
                raise ValueError('Incomplete n47 model list')
            if clean:
                for f in folds:
                    check_inputs(summary['n27']['fold_configurations'][str(f)], models, spaces)
                for result in section['per_fold']:
                    if not result.get('refused'):
                        check_inputs(result['models'], models, spaces)
            elif sorted(summary['configuration_spaces']) != sorted(spaces):
                raise ValueError('Incomplete n47 input spaces')
        if clean:
            fits = (_removal_fits(summary['n27'], folds), _error_fits(summary['n37'], folds, curves))
        else:
            fits = (_condition_fits(summary, dataset, condition, folds),)
        for section in fits:
            for key, scores in section:
                if key in pending:
                    raise ValueError(f'Duplicate n47 summary fit {key}')
                pending[key] = scores
                if key[3] == _MOVE:
                    # Optional controls have no treated score in the summary.
                    for twin in _TWINS:
                        controls[(*key[:3], twin, *key[4:])] = scores[0]
        count = 0
        for count, row in enumerate(rows, 1):
            key = _row_key(row, summary, dataset)
            if key in controls:
                expected = reference = controls.pop(key)
                treated = _UNRECORDED
            elif key in pending:
                expected, reference, treated = pending.pop(key)
            else:
                raise ValueError(f'Unexpected or repeated n47 score {key}')
            measured = _score(row, 'D')
            if expected is None:
                curves[key[:-1]][1][key[-1]] = measured
            else:
                _match(measured, expected, 'D')
                if len(expected) == 3 and expected[2] is not None:
                    _same_metrics(row['all_D'], expected[2])
            _match(_score(row, 'clean'), reference, 'clean')
            if treated is None:
                if _number(row['score_Dprime']) is not None or row.get('all_Dprime') is not None:
                    raise ValueError(f'Unexpected n47 treatment for {key}')
                gain = None
            else:
                result = _score(row, 'Dprime')
                if treated is not _UNRECORDED:
                    _match(result, treated, 'Dprime')
                a, b = measured[0], result[0]
                gain = None if a is None or b is None else (a - b if row['lower_is_better'] else b - a)
            _same(row['gain'], gain, 'gain')
            yield row
        if pending:
            raise ValueError(f'Missing n47 score {next(iter(pending))}')
        if 'rows' in summary:
            counts = summary['rows']
            if count != counts['rows_on_disk_at_start'] + counts['rows_written_this_run']:
                raise ValueError('Wrong n47 score count')
        if curves:
            _check_curves(curves, summary['n37']['simex_draws'])
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Incomplete n47 measurements for {dataset} {condition} | {exc}') from exc
