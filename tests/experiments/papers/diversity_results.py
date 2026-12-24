"""Check the c18 comparisons before reusing a fold or accepting a report."""
import math

from experiments.papers import selected_features


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent c18 {where}')


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _positive(value):
    return type(value) is int and value > 0


def budgets_at_width(budgets, width):
    """c18 retains a budget equal to the pool width, and always tries the smallest."""
    return (sorted({b for b in budgets if b <= width} or {min(budgets)}),
            sorted(b for b in budgets if b > width))


def _fit(row, where):
    _require(not row.get('error') and not row.get('not_run') and _finite(row['heldout_score']),
             where)


def _conditions(group, model, budget, views, widths, where):
    from experiments.complexity.c18_diversity_vs_depth import pooled_n_reps

    arms = group['arms']
    depths = pooled_n_reps(len(views))
    natural = ['natural', 'natural__general2']
    n = sum(key in arms for key in natural)
    required = {f'depth_{size}' for size in depths}
    required.update(['uniform_all', 'uniform_every_rep', *natural[:n]])
    shortfall = (None if n == 2 else
                 f'the search on this fold gave {model} {n} hybrid(s) with distinct features at budget {budget}')
    method = group['importance_method']
    _require(not group.get('error') and set(arms) == required and method
             and group['hybrid_shortfall'] == shortfall
             and group['importance_method_source'] == ('search' if n else 'fallback'), where)

    def hand_built(key, names, target, available=widths):
        row = arms[key]
        _fit(row, f'{where} {key}')
        width = min(target, sum(available[name] for name in names))
        _require(row['importance_method'] == method and row['reps_used'] == names
                 and row['n_reps_used'] == len(names) and row['width_built'] == width,
                 f'{where} {key} views or width')

    # The pooled comparisons use successive prefixes of the same ranking.
    ranked = arms[f'depth_{len(views)}']['reps_used']
    _require(sorted(ranked) == sorted(views), f'{where} ranked views')
    for size in depths:
        hand_built(f'depth_{size}', ranked[:size], budget)
    hand_built('uniform_every_rep', views, budget)

    for i, key in enumerate(natural[:n], 1):
        row = arms[key]
        _fit(row, f'{where} {key}')
        counts = row['features_by_rep']
        selected_features.check_counts(row, widths, row['aug_condition'], budget,
                                       row['width_built'], where=f'c18 {where} {key}')
        # A searched hybrid can stop before its budget. Count only views
        # which contributed features, even if more were offered to the search.
        _require(row['slot'] == f'hybrid{i}' and row['budget'] == row['recipe_budget']
                 == row['built_at_budget'] == budget and _finite(row['train_score'])
                 and row['aug_condition'] in selected_features.conditions() and row['importance_method']
                 and (i != 1 or row['importance_method'] == method)
                 and row['n_reps_used'] == sum(v > 0 for v in counts.values()),
                 f'{where} {key} recipe or width')

    matched = arms['uniform_all']
    _require(matched['matched_to'] == 'natural', f'{where} uniform_all')
    if n:
        first = arms['natural']
        names = sorted(k for k, v in first['features_by_rep'].items() if v > 0)
        _require(matched['width_target'] == first['width_built'], f'{where} matched width')
        available = selected_features.known_widths(first, widths, first['aug_condition'])
        hand_built('uniform_all', names, first['width_built'], available)
    else:
        reason = (f'the search on this fold gave {model} no hybrid at budget {budget}, '
                  'so there is no natural arm to match')
        _require(matched['not_run'] == reason and matched['heldout_score'] is None
                 and not matched.get('error'), f'{where} unpaired uniform_all')


def validate_fold(record, index, models, budgets, views, widths, metric, lower, *, serialized=False):
    """Check one fold and return a copy with integer budget keys for c18._summarise."""
    where = f'fold {index}'
    try:
        _require(type(record['fold']) is int and record['fold'] == index
                 and record['selection_scope'] == 'fold_train_rows'
                 and record['metric'] == metric and record['lower_is_better'] is lower
                 and _positive(record['n_train']) and _positive(record['n_val'])
                 and not record.get('error') and not record['search_failed']
                 and set(record['models']) == set(models), where)
        blocks = {}
        for model in models:
            where = f'fold {index} {model}'
            block = record['models'][model]
            base = block['base']
            _require(1 <= len(base) <= 2 and len({r['rep'] for r in base}) == len(base)
                     and bool(block['base_shortfall']) == (len(base) < 2), f'{where} base views')
            for rank, row in enumerate(base, 1):
                _fit(row, f'{where} base{rank}')
                _require(row['slot'] == f'base{rank}' and _finite(row['train_score'])
                         and row['n_features'] == widths[row['rep']], f'{where} base{rank}')

            # Checkpoints preserve integer keys. JSON reports store strings.
            by_budget = block['per_budget']
            if serialized and set(by_budget) == set(map(str, budgets)):
                by_budget = {b: by_budget[str(b)] for b in budgets}
            _require(set(by_budget) == set(budgets), f'{where} budgets')
            for b in budgets:
                _conditions(by_budget[b], model, b, views, widths, f'{where} budget {b}')
            blocks[model] = dict(block, per_budget=by_budget)
        return dict(record, models=blocks)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Incomplete c18 {where} ({exc})') from exc


def validate(data, ds, count):
    """Verify all general views, applicable budgets, per-fold scores and their summary."""
    from experiments import dataset_policy  # noqa: F401  populate the registry
    from experiments._shared import FULL_BUDGETS, convert_numpy
    from experiments.complexity import c18_diversity_vs_depth as c18
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.papers.plan import _registered_models
    from kirby.registry import require

    try:
        # Only the worker registers the IC50 alias for the Ki view names.
        views = list(DATASET_REPS['herg_ki' if ds == 'herg_ic50' else ds]['general'])
        widths = data['_rep_dims']['per_rep']
        _require(views and data['representations'] == views and data['n_reps'] == len(views)
                 and all(_positive(widths[r]) for r in views), f'{ds} general views')
        budgets, omitted = budgets_at_width(FULL_BUDGETS, sum(widths[r] for r in views))
        models = [m for m in _registered_models(ds) if m != 'knn']
        info = require(ds)
        _require(data['result_format'] == c18.RESULT_FORMAT and data['selection_scope'] == 'fold_train_rows'
                 and data['metric'] == info.metric and data['lower_is_better'] is info.lower_is_better
                 and data['budgets'] == budgets and data['budgets_left_out_above_pool_width'] == omitted
                 and data['n_outer_folds_asked'] == data['n_outer_folds'] == len(data['per_fold']) == count
                 and models and data['models'] == models
                 and not data['models_without_factory'] and not data['search_failed'],
                 f'{ds} settings or coverage')
        from experiments.papers import paper2_views
        records = []
        for i, row in enumerate(data['per_fold']):
            current = paper2_views.widths(row, widths)
            _require(budgets_at_width(FULL_BUDGETS, sum(current[r] for r in views))
                     == (budgets, omitted), f'{ds} fold {i} available budgets')
            records.append(validate_fold(row, i, models, budgets, views, current,
                                         info.metric, info.lower_is_better, serialized=True))
        expected = c18._summarise(records, models, budgets)
        _require(convert_numpy(data['per_model']) == convert_numpy(expected), f'{ds} summary')
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Incomplete c18 result for {ds} ({exc})') from exc
