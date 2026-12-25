"""Check the selected views, rebuilt hybrids and grouped shuffling scores in c22."""
import math

from experiments.papers import selected_features


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent c22 {where}')


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _positive(value):
    return type(value) is int and value > 0


def _shuffling(row, views, n_val, where):
    from experiments.complexity.c22_explainability import PERM_REPEATS

    drops = row['perm_drop_by_rep']
    spreads = row['perm_drop_sd_by_rep']
    shares = row['perm_share_by_rep']
    _require(not row.get('perm_error') and set(drops) == set(spreads) == set(shares) == views
             and row['perm_n_val_rows'] == n_val and row['perm_repeats'] == PERM_REPEATS
             and row['perm_n_predict_calls'] == 1 + PERM_REPEATS * len(views)
             and _finite(row['perm_baseline_score'])
             and math.isclose(row['perm_baseline_score'], row['heldout_score'], abs_tol=1e-12)
             and all(_finite(drop) for drop in drops.values())
             and all(_finite(sd) and sd >= 0 for sd in spreads.values()), f'{where} shuffling')
    # The denominator counts positive drops only. Negative drops still have
    # signed shares. Serializing a checkpoint can reorder the summands.
    total = sum(drop for drop in drops.values() if drop > 0)
    for name, drop in drops.items():
        share = shares[name]
        _require((share is None if total == 0 else
                  _finite(share) and math.isclose(share, drop / total, rel_tol=1e-12)),
                 f'{where} share for {name}')


def _hybrid(row, model, grid, widths, n_val, where):
    from experiments.papers.saved_search import _order
    from kirby.find_best_hybrid import _DEFAULT_STEP_SIZE

    count = row['rep_count']
    budget = row['budget']
    configuration = (row['allocation_method'], budget, row['importance_method'],
                     row['internal_evaluator'], count)
    # top_hybrids constructs this label from the search row. A database
    # reload can carry None for the final tuning field.
    fields = ('allocation_method', 'importance_method', 'budget', 'internal_evaluator',
              'step_size', 'rep_count')
    label = '/'.join(str(row[key]) for key in fields)
    method = row['aug_condition']
    labels = {selected_features.label(label + suffix, method) for suffix in ('/all/None', '/all/False')}
    _require(row['label'] in labels
             and configuration in _order(grid, widths, model)
             and row['step_size'] == _DEFAULT_STEP_SIZE
             and row.get('rep_count_applied') == count
             and _positive(budget)
             and row['objective'] == 'predictive' and method in selected_features.conditions(), f'{where} search configuration')

    # A quota can exceed the number of features with positive importance.
    # Only views with at least one built feature are shuffled.
    quota, built = row['allocation'], row['allocation_built']
    active = {r for r, n in built.items() if n > 0}
    counts = dict(built)
    for donor, info in (row.get('augmentation_info') or {}).items():
        counts[selected_features.PREFIX + donor] = info['n_features']
    selected_features.check_counts(dict(row, features_by_rep=counts), widths,
                                   method, budget, row['n_features'], where=f'c22 {where}')
    _require(len(quota) == (count or len(widths)) and set(built) <= set(quota)
             and all(type(n) is int and 0 <= n <= widths[r] for r, n in quota.items())
             and all(type(n) is int and 0 <= n <= quota[r] for r, n in built.items())
             and (method == 'capped' or active == {r for r, n in quota.items() if n > 0})
             and sum(built.values()) <= sum(quota.values()) <= budget,
             f'{where} feature counts')
    # Check the original allocation above, then require shuffling scores
    # for all contributing views, including each donor kept by the hybrid.
    _shuffling(row, {name for name, n in counts.items() if n > 0}, n_val, where)


def validate_fold(record, index, grid, widths, metric, lower, n_train, n_val):
    """c22 selects across budgets. Each model can have its own winning budgets."""
    from experiments._shared import STANDARD_N_BASE, STANDARD_N_HYBRIDS
    from experiments.papers import fit_coverage

    models = [m for m in grid['models'] if m != 'knn']
    fit_coverage.validate_fold('c22', record, models)
    where = f'fold {index}'
    try:
        _require(record['fold'] == index and record['search_failed'] == []
                 and record['selection_scope'] == 'fold_train_rows'
                 and record['metric'] == metric and record['lower_is_better'] is lower
                 and record['n_train'] == n_train and record['n_val'] == n_val
                 and _positive(record['n_val']), where)
        short = {r['model']: r for r in record['shortfall']}
        _require(len(short) == len(record['shortfall']), f'{where} shortfalls')
        for model in models:
            where = f'fold {index} {model}'
            block = record['models'][model]
            base, hybrids = block['base'], block['hybrids']
            skipped = block['hybrids_skipped_identical_features']
            _require(not block.get('error') and 1 <= len(base) <= STANDARD_N_BASE
                     and 1 <= len(hybrids) <= STANDARD_N_HYBRIDS
                     and len({r['rep'] for r in base}) == len(base)
                     and len({r['label'] for r in hybrids}) == len(hybrids)
                     and isinstance(skipped, list) and all(isinstance(s, str) and s for s in skipped)
                     and not set(skipped).intersection(r['label'] for r in hybrids),
                     f'{where} selection')
            if len(base) < STANDARD_N_BASE or len(hybrids) < STANDARD_N_HYBRIDS:
                detail = short.pop(model)
                _require(detail['n_base'] == len(base) and detail['n_hybrids'] == len(hybrids)
                         and bool(detail['reason']) == (len(base) < STANDARD_N_BASE)
                         and (len(hybrids) == STANDARD_N_HYBRIDS or skipped),
                         f'{where} shortfall')
            for kind, rows in (('base', base), ('hybrid', hybrids)):
                ranks = []
                for rank, row in enumerate(rows, 1):
                    slot = f'{kind}{rank}'
                    _require(row['slot'] == slot and _finite(row['training_rows_score']),
                             f'{where} {slot}')
                    if kind == 'base':
                        _require(row['in_general_list'] is True and row['n_features'] == widths[row['rep']]
                                 and not row.get('perm_drop_by_rep'), f'{where} {slot} view')
                    else:
                        _hybrid(row, model, grid, widths, n_val, f'{where} {slot}')
                    score = row['training_rows_score']
                    if kind == 'base':
                        ranks.append((score if lower else -score, row['rep']))
                    else:
                        ranks.append(selected_features.hybrid_order(score, lower, row))
                _require(ranks == sorted(ranks), f'{where} {kind} ranking')
        _require(not short, f'fold {index} unexpected shortfalls')
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f'Incomplete c22 {where} ({exc})') from exc


def validate(data, ds, count):
    """Check all reported folds and reproduce the summary from their scores."""
    from experiments.papers import paper2_views
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from experiments.complexity import c22_explainability as c22
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.papers.search_inputs import expected_grid
    from kirby.registry import require

    try:
        grid, _ = expected_grid(ds, 'full')
        models = [m for m in grid['models'] if m != 'knn']
        # Only the worker has the IC50 alias in DATASET_REPS.
        views = list(DATASET_REPS['herg_ki' if ds == 'herg_ic50' else ds]['general'])
        dims = data['_rep_dims']
        widths = dims['per_rep']
        _require(views and data['representations_general'] == views
                 and data['representations'] == sorted(views) == sorted(widths)
                 and data['representations_outside_general'] == []
                 and all(_positive(w) for w in widths.values())
                 and dims['total_dim'] == sum(widths.values()) and dims['n_reps'] == len(views),
                 f'{ds} general views')
        info = require(ds)
        folds = data['per_fold']
        total = data['n_samples']
        _require(not data.get('skipped') and not data.get('error') and data.get('result_status', 'ok') == 'ok'
                 and data.get('has_computed_results', True) is True
                 and data.get('dataset', ds) == data.get('prediction_task', ds) == ds
                 and data['result_format'] == c22.RESULT_FORMAT and data['selection_scope'] == 'fold_train_rows'
                 and data['metric'] == info.metric and data.get('metric_name', info.metric) == info.metric
                 and data['lower_is_better'] is info.lower_is_better and data['seed'] == c22.SEED
                 and data['perm_repeats'] == c22.PERM_REPEATS and data['base_representations_shuffled'] is False
                 and models and data['models'] == models and data['models_without_factory'] == []
                 and data['n_folds_requested'] == data['n_outer_folds'] == len(folds) == count
                 and _positive(total) and (data.get('input_fingerprint') or {}).get('n_samples', total) == total
                 and (count == 1 or sum(f['n_val'] for f in folds) == total), f'{ds} settings or folds')
        for index, record in enumerate(folds):
            size = record['n_val']
            validate_fold(record, index, grid, paper2_views.widths(record, widths),
                          info.metric, info.lower_is_better, total - size, size)
        _require(data['summary_by_model'] == c22._summarise(folds, models), f'{ds} summary')
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f'Incomplete c22 result for {ds} ({exc})') from exc
