"""Check the C17 ranking, each fitted comparison and the reported means."""
import math

from experiments.papers import selected_features


VARIABLES = {
    'max_budget': 'KIRBY_C17_MRMR_MAX_BUDGET',
    'prefilter': 'KIRBY_C17_MRMR_PREFILTER',
    'max_samples': 'KIRBY_C17_MRMR_MAX_SAMPLES',
}


def limits(settings):
    """Never inherit a thesis limit from a login session."""
    options = (settings.get('paper2') or {}).get('c17_mrmr')
    if (not isinstance(options, dict) or set(options) != set(VARIABLES)
            or not all(_positive(value) for value in options.values())):
        raise ValueError('waiting for paper2.c17_mrmr with max_budget, prefilter and max_samples')
    return tuple(options[key] for key in VARIABLES)


def from_environment():
    """Read the exact settings passed by the worker when checking an existing file."""
    import os
    return {key: int(os.environ.get(name, '0')) for key, name in VARIABLES.items()}


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent c17 {where}')


def _positive(value):
    return type(value) is int and value > 0


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_ranking(rank, width, needed):
    """The training ranking is a prefix of distinct original feature indices."""
    _require(_positive(width) and type(needed) is int and 0 <= needed <= width
             and isinstance(rank, list) and len(rank) == needed
             and all(type(i) is int and 0 <= i < width for i in rank)
             and len(set(rank)) == needed, 'mRMR ranking')


def _cell(row, index, where):
    _require(not row.get('error') and not row.get('not_run')
             and _positive(row['n_features']) and _finite(row['heldout_score'])
             and _finite(row['mi']) and row['mi'] >= 0
             and _finite(row['effective_rank']) and row['effective_rank'] >= 0
             and _finite(row['mi_density']) and row['mi_density'] == row['mi'] / row['n_features'],
             where)
    return dict(fold=index, **{k: row[k] for k in (
        'n_features', 'heldout_score', 'mi', 'mi_density', 'effective_rank')})


def _hybrid(row, budget, model, widths, where):
    from experiments.decided_grid import full_space_lists
    from experiments.papers.saved_search import _order
    from kirby.find_best_hybrid import _DEFAULT_STEP_SIZE

    grid = full_space_lists('general', use_environment=False)
    grid['budgets'] = [budget]
    config = (row['allocation_method'], budget, row['importance_method'],
              row['internal_evaluator'], row['rep_count'])
    fields = ('allocation_method', 'importance_method', 'budget', 'internal_evaluator',
              'step_size', 'rep_count')
    label = '/'.join(str(row[k]) for k in fields)
    _require(not row.get('signature_error') and row['budget'] == budget
             and row['aug_condition'] in selected_features.conditions() and config in _order(grid, widths, model)
             and row['step_size'] == _DEFAULT_STEP_SIZE and row['tune'] in (None, False)
             and row['label'] == selected_features.label(f"{label}/all/{row['tune']}", row['aug_condition'])
             and _finite(row['training_rows_score']), f'{where} configuration')
    # Each signature lists the sorted selected indices in each contributing view.
    # A hybrid may run out of features with positive importance below its budget.
    signature = row['feature_signature']
    counts = row['features_by_rep']
    widths = selected_features.check_counts(
        row, widths, row['aug_condition'], budget, row['n_features'], where=f'c17 {where}')
    _require([name for name, _ in signature] == sorted(counts), f'{where} width')
    for name, indices in signature:
        validate_ranking(indices, widths[name], counts[name])
        _require(indices == sorted(indices), f'{where} selected features')


def validate_fold(record, index, models, budgets, widths, metric, lower,
                  mrmr_max_budget, mrmr_max_samples, *, ranking_budgets=None):
    """Return the original C17 scores by integer budget, model and method."""
    from experiments.complexity import c17_information_theoretic_decomposition as c17
    from experiments.papers import paper2_views

    where = f'fold {index}'
    try:
        widths = paper2_views.widths(record, widths)
        train = record['n_train']
        _require(type(record['fold']) is int and record['fold'] == index
                 and not record.get('error') and record['search_failures'] == []
                 and record['selection_scope'] == 'fold_train_rows'
                 and record['metric'] == metric and record['lower_is_better'] is lower
                 and _positive(train) and _positive(record['n_val'])
                 and set(record['models']) == set(models), where)
        ranked = budgets if ranking_budgets is None else ranking_budgets
        needed = max((b for b in ranked if b <= mrmr_max_budget), default=0)
        validate_ranking(record['mrmr_ranking'], sum(widths.values()), needed)
        _require(record['mrmr_n_samples'] == (min(train, mrmr_max_samples) if needed else 0),
                 f'{where} mRMR samples')
        unavailable = {
            str(b): {'mrmr': 'RuntimeError: ' + c17._mrmr_shortfall(needed, b, mrmr_max_budget)}
            for b in budgets if b > mrmr_max_budget}
        _require(record['methods_unavailable'] == unavailable, f'{where} methods')
        scores = {b: {} for b in budgets}
        measures = {}
        for model in models:
            where = f'fold {index} {model}'
            block = record['models'][model]
            _require(not block.get('error') and set(block['budgets']) == set(map(str, budgets)),
                     f'{where} budgets')
            if budgets:
                base = block['base']
                _require(len(base) <= 2 and len({r['rep'] for r in base}) == len(base)
                         and bool(block.get('base_shortfall')) == (len(base) < 2)
                         and all(r['rep'] in widths and _finite(r['training_rows_score'])
                                 for r in base), f'{where} base views')
            for b in budgets:
                where = f'fold {index} {model} budget {b}'
                group = block['budgets'][str(b)]
                pair = group['hybrids']
                rows = scores[b][model] = {}
                _require(not group.get('error') and not group.get('search_failed')
                         and [r['arm'] for r in pair] == list(c17._C17_HYBRID_ARMS),
                         f'{where} hybrids')
                ranks = []
                for i, row in enumerate(pair):
                    arm = row['arm']
                    if i == 1 and 'error' in row:
                        reason = (f'the per-fold search gave {model} 1 hybrid(s) '
                                  f'with distinct features at budget {b}')
                        _require(row == {'arm': arm, 'error': reason}, f'{where} second hybrid')
                        rows[arm] = dict(fold=index, error=reason)
                        continue
                    rows[arm] = _cell(row, index, f'{where} {arm}')
                    _hybrid(row, b, model, widths, f'{where} {arm}')
                    score = row['training_rows_score']
                    ranks.append((score if lower else -score, row['label']))
                _require(ranks == sorted(ranks) and (len(ranks) == 1 or (
                    selected_features.contributing(pair[0]['feature_signature'])
                    != selected_features.contributing(pair[1]['feature_signature'])
                    and pair[0]['label'] != pair[1]['label'])), f'{where} hybrid selection')

                omitted = unavailable.get(str(b), {})
                methods = group['methods']
                _require(set(methods) == set(c17._C17_METHODS).difference(omitted),
                         f'{where} methods')
                for name, error in omitted.items():
                    rows[name] = dict(fold=index, error=error)
                for name, row in methods.items():
                    cell = rows[name] = _cell(row, index, f'{where} {name}')
                    width = min(b, train - 1) if name == 'pca' else b
                    values = (cell['mi'], cell['mi_density'], cell['effective_rank'])
                    _require(cell['n_features'] == width
                             and values == measures.setdefault((b, name), values),
                             f'{where} {name} features')
        return scores
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f'Incomplete c17 {where} ({exc})') from exc


def _same(actual, expected):
    """Only a comparison with no scored folds has a NaN mean in the saved JSON."""
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and set(actual) == set(expected)
                and all(_same(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(_same(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, float) and math.isnan(expected):
        return isinstance(actual, float) and math.isnan(actual)
    return type(actual) is type(expected) and actual == expected


def validate(data, ds, count, mrmr_max_budget, mrmr_prefilter, mrmr_max_samples):
    """Check a saved C17 result against the registered task and explicit limits."""
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from experiments._shared import FULL_BUDGETS, convert_numpy
    from experiments.complexity import c17_information_theoretic_decomposition as c17
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.papers import additional_search
    from experiments.papers.plan import _registered_models
    from kirby.registry import require

    try:
        limits = [mrmr_max_budget, mrmr_prefilter, mrmr_max_samples]
        saved = [data['mrmr_max_budget'], data['mrmr_prefilter'], data['mrmr_max_rows']]
        _require(all(_positive(v) for v in limits + saved) and limits == saved,
                 f'{ds} mRMR limits')
        views = DATASET_REPS['herg_ki' if ds == 'herg_ic50' else ds]['general']
        dims = data['_rep_dims']
        widths = dims['per_rep']
        width = data['total_dim']
        _require(views and sorted(data['representations']) == sorted(views) == sorted(widths)
                 and data['representations_outside_general'] == []
                 and all(_positive(n) for n in widths.values())
                 and dims['n_reps'] == len(views) and dims['total_dim'] == width == sum(widths.values()),
                 f'{ds} views')
        budgets = [b for b in FULL_BUDGETS if b < width]
        skipped = [{'budget': b, 'reason': (
            f'at or above the total width of {width} features: every method would keep every feature')}
            for b in FULL_BUDGETS if b >= width]
        served = [b for b in budgets if b <= mrmr_max_budget]
        _require(data['budgets_decided'] == list(FULL_BUDGETS) and data['budgets'] == budgets
                 and data['budgets_not_run'] == skipped and data['budget_unit'] == 'features'
                 and data['mrmr_budgets_served'] == served and max(served, default=0) <= mrmr_prefilter,
                 f'{ds} budgets')
        info = require(ds)
        models = [m for m in _registered_models(ds) if m != 'knn']
        strategies = [*c17._C17_HYBRID_ARMS, *c17._C17_METHODS]
        total, folds = data['n_samples'], data['per_fold']
        fp = data['input_fingerprint']
        additional_search.require_importance(fp, ds)
        if additional_search.mode('paper2', 'c17', ds):
            reduction = data['reduced_search_id']
            _require(isinstance(reduction, str) and reduction and fp['reduced_search_ids'] == {ds: reduction},
                     f'{ds} reduced search')
        _require(fp['n_samples'] == total and fp['n_splits'] == count
                 and fp['reps'] == sorted([name, size] for name, size in widths.items()),
                 f'{ds} samples and views')
        _require(not data.get('skipped') and not data.get('error') and data.get('result_status', 'ok') == 'ok'
                 and data.get('has_computed_results', True) is True
                 and data.get('dataset', ds) == data.get('prediction_task', ds) == ds
                 and data['result_identity'] == c17.RESULT_IDENTITY
                 and data['task_type'] == info.task_type and data['metric'] == info.metric
                 and data.get('metric_name', info.metric) == info.metric
                 and data['lower_is_better'] is info.lower_is_better
                 and data['selection_scope'] == 'fold_train_rows' and data['measured_on'] == 'held-out rows'
                 and models and data['models_decided'] == data['models'] == models
                 and data['models_skipped_size_guard'] == [] and data['strategies'] == strategies
                 and data['hybrid_arms'] == list(c17._C17_HYBRID_ARMS)
                 and data['outer_split'] == {'splitter': 'nested_cv_outer_folds', 'seed': c17.SEED}
                 and _positive(count) and data['n_folds_requested'] == data['n_folds'] == len(folds) == count
                 and _positive(total) and (data.get('input_fingerprint') or {}).get('n_samples', total) == total
                 and (count == 1 or sum(f['n_val'] for f in folds) == total), f'{ds} settings or folds')
        cells = {b: {m: {s: [] for s in strategies} for m in models} for b in budgets}
        for index, record in enumerate(folds):
            rows = validate_fold(record, index, models, budgets, widths, info.metric,
                                 info.lower_is_better, mrmr_max_budget, mrmr_max_samples)
            _require(record['n_train'] + record['n_val'] == total
                     and record['cache_namespace'] == c17.nested_cv_cache_namespace(index, count, c17.SEED),
                     f'{ds} fold {index} samples or search')
            for b in budgets:
                for model in models:
                    for key, row in rows[b][model].items():
                        cells[b][model][key].append(row)
        expected, summary = c17._summarise(cells, budgets, models, strategies, info.metric, count)
        _require(_same(data['per_budget'], convert_numpy(expected))
                 and _same(data['summary'], convert_numpy(summary)), f'{ds} summary')
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f'Incomplete c17 result for {ds} ({exc})') from exc
