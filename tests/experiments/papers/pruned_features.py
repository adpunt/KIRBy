"""Inspect the saved features of verified capped and uncapped Pruned winners.

Keep this separate from score verification. Old fits can have a valid score
without enough information to recover their selected features.
"""
from contextlib import closing
import sqlite3


def counts(record, inputs, method):
    """Return the selected counts in inner-fold order, before any outer rebuild."""
    from experiments.papers.check_ginkgo import _blueprint
    from kirby.result_cache import feature_counts

    bp = _blueprint(record['blueprint'])
    budget, n = int(record['budget']), inputs['inner_folds']
    requested = int(record['rep_count']) if record['rep_count'] else None
    widths, donors = inputs['widths'], inputs['augmentation']['widths']
    if (method not in ('capped', 'uncapped') or inputs['augmentation']['method'] != method
            or record['aug_strategy'] != method or bp.augmentation_strategy != method
            or bp.reps != inputs['view_order'] or bp.n_folds != n or bp.budget != budget
            or bp.rep_count != requested or bp.seed != inputs['seed'] or bp.objective != 'predictive'
            or bp.metric != inputs['metric'] or record['metric'] != bp.metric
            or any(record[field] != inputs[field] for field in ('labels_hash', 'groups_hash'))
            or any(getattr(bp, field) != record[field] for field in
                   ('objective', 'allocation_method', 'importance_method', 'internal_evaluator'))):
        raise ValueError('The blueprint does not match the verified training fit')
    original = getattr(bp, 'allocation_per_fold', None)
    extra = bp.kept_augmentations
    if extra is None:
        extra = {}
    if (getattr(bp, 'allocation_is_selected', None) is not True
            or not isinstance(original, dict) or not isinstance(extra, dict)
            or any(type(fold) is not int for fold in (*original, *extra))
            or set(original) != set(range(n)) or not extra.keys() <= original.keys()):
        raise ValueError('Incomplete selection records for the inner folds')

    selected = []
    for fold in range(n):
        # A representation count can select a different subset on each training split.
        base, additions = original[fold], extra.get(fold, {})
        if (not isinstance(base, dict) or not base.keys() <= widths.keys()
                or len(base) != (requested if requested is not None else len(widths))
                or any(type(k) is not int or not 0 <= k <= widths[name] for name, k in base.items())
                or not isinstance(additions, dict) or not additions.keys() <= donors.keys()):
            raise ValueError(f'Check selected representations on inner fold {fold}')
        for name, indices in additions.items():
            if (not isinstance(indices, list)
                    or any(type(i) is not int or not 0 <= i < donors[name] for i in indices)
                    or len(indices) != len(set(indices))):
                raise ValueError(f'Check added features from {name} on inner fold {fold}')
        kept = sum(base.values())
        added = sum(map(len, additions.values()))
        if not 0 < kept <= budget or (method == 'capped' and kept + added > budget):
            raise ValueError(f'Check the feature budget on inner fold {fold}')
        selected.append(dict(original=kept, added=added))

    totals = [s['original'] + s['added'] for s in selected]
    measured = feature_counts(record, n)
    if (measured is not None and measured != totals) or sum(totals) // n != record['n_features']:
        raise ValueError('Selected features differ from the fitted widths')
    return selected


def winners(path, source, method):
    """Read all exact ties for each model from the same checked database."""
    from experiments.reduced_search import clean_tier

    query = """SELECT * FROM results WHERE tier=? AND objective='predictive'
               AND rep_subset='all' AND tune='' AND aug_strategy=?
               AND model=? AND budget=? AND score_mean=?"""
    fields = ('allocation_method', 'importance_method', 'internal_evaluator', 'rep_count')
    task = source['task']
    found = []
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        for model, result in source['models'].items():
            for budget in result['top_budgets']:
                best = result['budgets'][str(budget)]
                expected = {tuple(w[k] for k in fields): w for w in best['winners']}
                if not expected or len(expected) != len(best['winners']) or best['score'] != result['score']:
                    raise ValueError('Check tied Pruned winners before reading features')
                params = clean_tier(task), method, model, str(budget), best['score']
                for record in db.execute(query, params):
                    key = tuple(record[k] for k in fields[:-1]) + (
                        int(record['rep_count']) if record['rep_count'] else None,)
                    if key not in expected:
                        raise ValueError(f'Unexpected {method} winner for {model} at {budget}')
                    entry = dict(model=model, budget=budget, settings=expected.pop(key))
                    try:
                        entry['inner_folds'] = counts(record, source['input_record'], method)
                    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError,
                            RecursionError, ImportError) as exc:
                        entry['unavailable'] = str(exc)
                    found.append(entry)
                if expected:
                    raise ValueError(f'Missing {method} winner for {model} at {budget}')
    return found
