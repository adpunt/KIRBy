"""Read a completed Papers fold without entering the search or creating cache files."""
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from experiments import _shared
from experiments.papers import audit, full_search_audit as full, ledger, pruned_winners
from experiments.papers import saved_search, search_inputs, training_views
from experiments.reduced_search import clean_tier
from kirby import _ranking, _view_order, result_cache
from kirby.find_best_hybrid import (
    BUILTIN_METRICS, DEFAULT_N_FOLDS, HIGH_DIM_FILTER_THRESHOLD, SearchResult,
    _PERIOD_AWARE_METRIC_NAMES, _aggregate_results, _baseline_cache_path, _db_row_to_result,
    _fold_input_hash, _fold_score_cache_path, _geometry_fold_mean, _hash_array, _load_cache_with_meta,
    _make_baseline_meta, _make_cv_splitter, _objective_metric_name, _rep_pool_key,
    _sac_not_a_prediction_metric, _training_split, nested_cv_cache_namespace, nested_cv_outer_folds,
)
from kirby.hybrid import RANKING_METRICS, internal_holdout_split
from kirby.registry import require


class _ReadOnly(result_cache.ResultCache):
    def __init__(self, path):
        self.conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute('PRAGMA trusted_schema=OFF')


def read(task, reps, labels, groups, train, fold, n, seed, suffix, namespace,
         tier, objective, metric, task_type, kind, horizon, requested, *, augmentations=None,
         original_only=False):
    """Validate the caller's actual arrays even when the fold is already in memory."""
    root = Path(os.environ['KIRBY_PAPERS_RUN'])
    settings = ledger.read_settings(root)
    fold = int(fold)
    path = pruned_winners._database(settings, task, fold)
    from experiments.papers import main_augmentation as aug
    from kirby.find_best_hybrid import _cache_root_override
    # C21 holds the original winner fixed and evaluates its own additions.
    methods = ('none',) if original_only else aug.methods(settings, task)
    paths = {m: pruned_winners._database(settings, task, fold, m) for m in methods}
    stamps = {m: audit._search_stamp(p) for m, p in paths.items()}
    spec = require(task)
    objective = 'predictive' if objective is None else objective
    if (os.environ.get('KIRBY_PAPER2_TASK', task) != task
            or Path(os.environ['KIRBY_CACHE_DIR']).absolute() != path.parent.parent
            or namespace not in (None, nested_cv_cache_namespace(fold, n, seed))
            or seed != 42 or n != 5 or groups is None or kind not in (None, 'vector')
            or horizon not in (None, 0) or metric != spec.metric or task_type != spec.task_type
            or tier not in ('general', 'general_distance')
            or objective not in ('predictive', 'similarity')
            or objective == 'similarity' and tier != 'general'):
        raise ValueError('The request differs from the main pruned search')
    method = 'none' if original_only else None
    pruned_winners.bound_inputs(root, settings, task, fold, method=method)
    source = pruned_winners.load(root, settings, task, fold, method=method)
    saved = source['input_record']
    grid = saved['general' if tier == 'general' else 'distance']
    if requested != dict(tier=tier, **{k: v for k, v in grid.items() if k != 'aug_conditions'}):
        raise ValueError('The requested settings differ from the saved grid')
    groups = np.asarray(groups)
    expected, heldout = nested_cv_outer_folds(reps, labels, groups, n, seed, task_type)[fold]
    if not np.array_equal(train, expected):
        raise ValueError('Different training samples or sample order')
    data = dict(reps=reps, labels=labels, groups=groups)
    actual = search_inputs.record(task, data, train, heldout, fold=fold, n=n, seed=seed, suffix=suffix)
    if actual != saved:
        wrong = sorted(k for k in actual.keys() | saved.keys() if actual.get(k) != saved.get(k))
        raise ValueError(f'Different pruned search inputs in {wrong}')

    training = training_views.training_subset(data['reps'], train)
    conditions = source.get('conditions', {'none': saved})
    if set(paths) != set(conditions):
        raise ValueError('Missing pruned augmentation conditions')
    from experiments.papers import full_winners
    comparisons = ()
    if (not original_only and tier == 'general' and objective == 'predictive'
            and full_winners.enabled(settings)):
        comparisons = full_winners.comparisons(root, settings, task, fold, verify=True)
        if {entry.model for entry in comparisons} != set(grid['models']):
            raise ValueError(f'Different full and pruned models for {task} fold {fold}')
    searches = _shared.PrecomputeResults()
    for method, file in paths.items():
        details = conditions[method]
        if method != 'none':
            donor_inputs = aug.inputs(task, method, augmentations, len(labels))
            if donor_inputs['augmentation'] != details['augmentation']:
                raise ValueError(f'Different augmentation donors on {task} fold {fold}')
        with _cache_root_override(file.parent.parent):
            searches[method] = _read_one(file, stamps[method], task, training, labels[train],
                                        groups[train], details, grid, tier, objective, spec,
                                        source['source_sha256'], comparisons)
    full_winners.unchanged(comparisons)
    if not original_only and tier == 'general' and objective == 'predictive':
        from experiments.papers import budget_prediction

        if os.environ.get(budget_prediction.VARIABLE):
            searches['none'] = budget_prediction.attach(
                searches['none'], settings, task, dict(data, task_type=task_type), fold, n, seed,
                saved['inner_folds'])
    if stamps != {m: audit._search_stamp(p) for m, p in paths.items()}:
        raise ValueError('Pruned scores changed while reading conditions')
    return searches


def _read_one(path, stamp, task, training, labels, groups, saved, grid, tier, objective, spec,
              digest, comparisons=()):
    key = ('papers-clean', path, stamp, tier, objective, tuple(training), digest,
           json.dumps(saved, sort_keys=True), comparisons)
    entry = _shared._FOLD_SEARCH_MEMO.get(key)
    if entry is None:
        dependencies = {}
        cached = _load(path, task, training, labels, groups, saved, grid,
                       tier, objective, spec, dependencies, comparisons)
    else:
        cached, dependencies = entry
    for file, before in dependencies.items():
        if audit._stamp(file) != before:
            raise ValueError(f'Baseline or allocation scores changed at {file}')
    if audit._search_stamp(path) != stamp:
        raise ValueError(f'Pruned search changed during the read at {path}')
    _shared._FOLD_SEARCH_MEMO[key] = cached, dependencies
    return cached


def _with_full_scores(rows, identity, method, comparisons):
    """Use every configuration at the selected budget. Keep the other budgets for fixed-budget comparisons."""
    selected = {entry.model: result_cache.canon(entry.budget) for entry in comparisons}
    kept = [row for row in rows if row['rep_subset'] == 'all'
            and row['budget'] != selected[row['model']]]
    complete = []
    for entry in comparisons:
        with _ReadOnly(entry.db) as db:
            scores = [r for r in db.fetch_rows(identity) if r['aug_strategy'] == method]
        if not scores or any(r['model'] != entry.model or r['budget'] != selected[entry.model]
                             or r['rep_subset'] != 'all' for r in scores):
            raise ValueError(f'Missing or mismatched full scores for {entry.model}, {method}')
        complete.extend(scores)
    return complete + kept


def _load(path, task, reps, labels, groups, saved, grid, tier, objective, spec, dependencies,
          comparisons=()):
    geometry = objective == 'similarity'
    metric = _objective_metric_name(objective) if geometry else spec.metric
    lower = False if geometry else spec.lower_is_better
    stored_tier = (audit.similarity_tier(task) if geometry else
                   clean_tier(task).replace('general', tier, 1))
    from experiments.papers import main_augmentation as aug
    method = saved.get('augmentation', {}).get('method', 'none')
    constants = aug.constants(task, method)
    identity = dict(constants, tier=stored_tier, objective=objective, metric=metric,
                    labels_hash=saved['labels_hash'], groups_hash=saved['groups_hash'],
                    rep_pool=_rep_pool_key([(k, v.shape) for k, v in reps.items()]))
    with _ReadOnly(path) as db:
        rows = db.fetch_rows(identity)
    if comparisons:
        rows = _with_full_scores(rows, identity, method, comparisons)
    scored = saved['inner_folds']
    models = grid['models']
    # KIRBy breaks exact ties by first occurrence. SQLite storage order can
    # differ after a restart. Restore allocation, model and then the inner axes.
    order = {m: {cfg: (grid['allocation_methods'].index(cfg[0]), i, j)
                 for j, cfg in enumerate(saved_search._order(grid, reps, m))}
             for i, m in enumerate(models)}
    ordered, seen = {}, set()
    for row in rows:
        if row['rep_subset'] != 'all':
            continue  # Includes the vote scores of configurations removed by pruning.
        r = dict(_db_row_to_result(row), tune=False)
        bp, m, scores = r['blueprint'], r['model'], r['fold_scores']
        cfg = (r['allocation_method'], r['budget'], r['importance_method'],
               r['internal_evaluator'], bp.rep_count)
        if (m != row['model'] or m not in order or cfg not in order[m]
                or any(row[k] != v for k, v in constants.items())
                or full._checked_scores(row, metric, scores, bp is not None) != scored
                or list(bp.reps) != list(reps) or bp.metric != metric or bp.lower_is_better != lower
                or bp.task_type != spec.task_type or bp.objective != objective
                or bp.input_kind != 'vector' or bp.tabular_transformation
                or bp.augmentation_strategy != method or bp.forced_augmentations
                or bp.seed != 42 or bp.n_folds != DEFAULT_N_FOLDS
                or result_cache.canon(bp.rep_count) != row['rep_count']
                or any(getattr(bp, k) != r[k] for k in ('allocation_method', 'importance_method',
                                                        'budget', 'internal_evaluator', 'step_size'))):
            raise ValueError(f'Inconsistent saved {tier} scores or blueprint at {path}')
        ordered[order[m].pop(cfg)] = r
        seen.add((None if geometry else m, r['budget']))
    results = [ordered[k] for k in sorted(ordered)]
    if comparisons:
        selected = {entry.model: entry.budget for entry in comparisons}
        for r in results:
            r['full_search'] = r['budget'] == selected[r['model']]
        results.sort(key=lambda r: not r['full_search'])
    required = {(m, b) for m in ([None] if geometry else models) for b in grid['budgets']}
    if required != seen:
        raise ValueError(f'Incomplete {tier} {objective} scores at {path}')
    baselines, folds = _baselines(path.stem, reps, labels, groups, models, metric, objective,
                                  scored, dependencies)
    evaluators = {r['internal_evaluator'] for r in results}
    alloc = {} if geometry else _allocation_scores(
        path.stem, reps, labels, groups, evaluators, spec, scored, dependencies)
    if not geometry:
        changed = _view_order.changes({'all': reps}, evaluators, grid['rep_counts'],
                                      scored, alloc, metric)
        for r in results:
            bp = r['blueprint']
            expected = changed.get(('all', r['internal_evaluator'], bp.rep_count))
            _view_order.check(bp, expected, path)
    best = {}
    for name, scores in baselines.items():
        values = [scores[m] for m in models if np.isfinite(scores[m])]
        if values:
            best[name] = -min(values) if lower else max(values)
    for r in results:
        r['blueprint'].rep_scores = dict(best)
    # Same aggregation and dimension summaries as _find_best_hybrid_inner.
    search = SearchResult(**_aggregate_results(results, baselines, lower, [50, 100, 200, 500]),
                          baselines=baselines, baseline_fold_scores=folds, all_results=results,
                          metric_name=metric, lower_is_better=lower, dataset_name=task,
                          alloc_cache=alloc, fold0_pruned=True)
    _shared._attach_evaluator_rep_scores(search)
    return search


def allocation_meta(metric, evaluator, inner, digest):
    """Match the vector search's allocation files, including the metric versions."""
    metrics = tuple(sorted(name for name, (fn, _) in BUILTIN_METRICS.items()
                           if fn is not _sac_not_a_prediction_metric
                           and name not in _PERIOD_AWARE_METRIC_NAMES))
    return dict(kind='fold_alloc', evaluator=evaluator, fold_idx=inner, input_hash=digest,
                metrics=metrics, ranking_metrics_graded=tuple(RANKING_METRICS),
                **_ranking.identity(metric))


def check_allocation(saved, meta, reps, metric, path):
    """Undefined scores are possible. Missing scores cannot stand in for them."""
    scores = saved.get('metric_scores') if isinstance(saved, dict) else None
    if (not isinstance(scores, dict) or set(scores) != set(meta['metrics'])
            or metric == 'auc' and not _ranking.allocation_complete(saved, reps)):
        raise ValueError(f'Missing or incompatible allocation scores at {path}')
    for name, values in [('default', saved.get('default_scores')), (metric, scores.get(metric))]:
        if not isinstance(values, dict) or set(values) != set(reps):
            raise ValueError(f'Incomplete {name} allocation scores at {path}')
        if any(isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))
               for v in values.values()):
            raise ValueError(f'Expected one numeric {name} score per view at {path}')


def _allocation_scores(namespace, reps, labels, groups, evaluators, spec, scored, dependencies):
    """Restore the vector allocation cache, including undefined scores for individual views."""
    splitter, grouped = _make_cv_splitter(groups, DEFAULT_N_FOLDS, 42, task_type=spec.task_type,
                                          shrink_to_fit=True)
    splits = list(splitter.split(next(iter(reps.values())), labels, groups))
    if not grouped or len(splits) != scored:
        raise ValueError(f'{namespace}: different inner folds')
    alloc = {}
    for i, (tr, _) in enumerate(splits):
        carve = internal_holdout_split(len(tr), labels[tr], groups[tr], dataset_name=namespace)
        key = _fold_input_hash({k: _training_split(x, tr)[0] for k, x in reps.items()}, labels[tr], *carve)
        for ev in sorted(evaluators):
            path = _fold_score_cache_path(namespace, 'alloc', i, ev, key)
            meta = allocation_meta(spec.metric, ev, i, key)
            dependencies[path] = audit._stamp(path)
            saved = _load_cache_with_meta(path, meta)
            check_allocation(saved, meta, reps, spec.metric, path)
            alloc[i, ev] = saved['default_scores']
            for name, scores in saved['metric_scores'].items():
                alloc[i, ev, name] = scores
            for name, scores in [('default', alloc[i, ev]), (spec.metric, alloc[i, ev, spec.metric])]:
                failed = [k for k, v in scores.items() if not np.isfinite(v)]
                if failed:
                    print(f'{namespace} inner fold {i}, {ev}: undefined {name} allocation '
                          f'scores for {", ".join(failed)}')
    return alloc


def _baselines(namespace, reps, labels, groups, models, metric, objective, scored, dependencies):
    """Keep the geometry baselines separate and retain the recorded inner scores."""
    baselines, folds = {}, {}
    for name, x in reps.items():
        baselines[name], folds[name] = {'dimension': x.shape[1]}, {}
        if x.shape[1] > HIGH_DIM_FILTER_THRESHOLD:
            # _evaluate_baselines reports the width after the high-dimensional filter.
            baselines[name]['dimension_scored'] = 500 if len(labels) >= 1000 else 200
        digest = _hash_array(x)
        for model in models:
            path = _baseline_cache_path(namespace, name, model, metric, DEFAULT_N_FOLDS, 42,
                                        objective=objective)
            meta = _make_baseline_meta(namespace, name, x.shape, model, metric, DEFAULT_N_FOLDS,
                                       42, labels, groups, objective=objective)
            meta['rep_hash'] = digest
            if getattr(x, 'kirby_training_id', None):
                meta['training_view_id'] = x.kirby_training_id
            dependencies[path] = audit._stamp(path)
            saved = _load_cache_with_meta(path, meta, ignore_keys=('code_timestamp',),
                                          kind='baseline')
            if (not saved or saved.get('dimension') != x.shape[1]
                    or (metric == 'auc' and objective != 'similarity'
                        and not _ranking.baseline_complete(saved, scored, x.shape[1]))
                    or len(saved.get('fold_scores') or []) != scored):
                raise ValueError(f'Missing or incomplete baseline at {path}')
            values = saved['fold_scores']
            geometry = objective == 'similarity'
            mean = _geometry_fold_mean(values)[0] if geometry else float(np.mean(values))
            if (np.isinf(values).any() or not geometry and not np.isfinite(values).all()
                    or not np.isclose(saved['score'], round(mean, 4), atol=0, rtol=0, equal_nan=True)):
                raise ValueError(f'Inconsistent baseline score at {path}')
            baselines[name][model] = saved['score']
            folds[name][model] = saved['fold_scores']
    return baselines, folds
