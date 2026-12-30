"""Read completed vector searches for the Papers comparisons.

Read the original scores, single views and allocation scores for a specific
training fold. Missing evidence cannot trigger a new search or a schema change.
"""
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np

from kirby import _ranking

SEED = 42


def _baselines(namespace, reps, labels, groups, models, n_inner, metric, scored):
    """Check every training matrix against its stored per-model baseline."""
    from kirby.find_best_hybrid import (_baseline_cache_path, _make_baseline_meta,
                                        _hash_array, _load_cache_with_meta)
    scores = {}
    for name, x in reps.items():
        scores[name] = {'dimension': x.shape[1]}
        digest = _hash_array(x)
        for model in models:
            path = _baseline_cache_path(namespace, name, model, metric, n_inner, SEED)
            meta = _make_baseline_meta(namespace, name, x.shape, model, metric,
                                       n_inner, SEED, labels, groups)
            # The usual loader ignores neural feature hashes. This comparison
            # reuses the original saved matrices and requires exact equality.
            meta['rep_hash'] = digest
            if getattr(x, 'kirby_training_id', None):
                meta['training_view_id'] = x.kirby_training_id
            saved = _load_cache_with_meta(path, meta, ignore_keys=('code_timestamp',),
                                          kind='baseline')
            if (not saved or (metric == 'auc' and not _ranking.baseline_complete(saved, scored, x.shape[1]))
                    or len(saved.get('fold_scores') or []) != scored
                    or not np.isfinite(saved['fold_scores']).all()
                    or not np.isfinite(saved['score'])):
                raise ValueError(f'Missing, mismatched or incomplete baseline {path}')
            scores[name][model] = saved['score']
    return scores


def _allocation_scores(namespace, reps, labels, groups, evaluators, n_inner, task, scored):
    """Read the evaluator's own scores on the same inner training splits as KIRBy."""
    from kirby.find_best_hybrid import (_make_cv_splitter, _fold_input_hash, _training_split,
                                        _fold_score_cache_path, _load_cache_with_meta)
    from kirby.hybrid import internal_holdout_split

    splitter, grouped = _make_cv_splitter(groups, n_inner, SEED, task_type=task.task_type,
                                          shrink_to_fit=True)
    splits = list(splitter.split(next(iter(reps.values())), labels, groups))
    if not grouped or len(splits) != scored:
        raise ValueError(f'{namespace}: missing inner folds')
    alloc = {}
    for i, (tr, _) in enumerate(splits):
        carve = internal_holdout_split(len(tr), labels[tr], groups[tr], dataset_name=namespace)
        key = _fold_input_hash({k: _training_split(x, tr)[0] for k, x in reps.items()}, labels[tr], *carve)
        for ev in evaluators:
            path = _fold_score_cache_path(namespace, 'alloc', i, ev, key)
            meta = dict(kind='fold_alloc', evaluator=ev, fold_idx=i, input_hash=key,
                        **_ranking.identity(task.metric))
            saved = _load_cache_with_meta(path, meta)
            scores = (saved or {}).get('metric_scores', {}).get(task.metric, {})
            if (set(scores) != set(reps) or not np.isfinite(list(scores.values())).all()
                    or task.metric == 'auc' and not _ranking.allocation_complete(saved, reps)):
                raise ValueError(f'Missing or incomplete allocation scores {path}')
            alloc[i, ev, task.metric] = scores
    return alloc


def read_search(ds, fold, n_outer, reps, labels, groups, models, *, complete_grid=False, verified_grid=None):
    """Read verified general results without starting a new search on a miss."""
    from kirby import result_cache
    from kirby.find_best_hybrid import (DEFAULT_N_FOLDS, _canonical_bytes, _db_row_to_result,
                                        _distance_identity_token, _hash_bytes, _rep_pool_key,
                                        nested_cv_cache_namespace)
    from kirby.registry import require
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from experiments.papers import full_search_audit, plan
    from experiments.papers.audit import _search_stamp
    from experiments.reduced_search import clean_tier
    from experiments._shared import _attach_evaluator_rep_scores
    from experiments.decided_grid import decided_search
    from experiments.reduction_record import standard_search

    class ReadOnly(result_cache.ResultCache):
        def __init__(self, path):
            # The ordinary constructor creates the schema and acquires a write lock.
            self.conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
            self.conn.row_factory = sqlite3.Row

    if ds not in plan.PAPER2_DATASETS or not 0 <= fold < n_outer:
        raise ValueError('Expected a registered vector prediction task and outer fold')
    if groups is None or not reps or any(len(x) != len(labels) for x in [groups, *reps.values()]):
        raise ValueError('Inconsistent groups, labels or views in the training fold')
    task = require(ds)
    namespace = _ranking.search_key(f'{ds}__{nested_cv_cache_namespace(fold, n_outer, SEED)}', task.metric)
    path = result_cache.db_path_for(namespace)
    grid = decided_search(ds, 'general') if verified_grid is None else verified_grid
    if list(grid['models']) != list(models) or list(grid['aug_conditions']) != ['none']:
        raise ValueError(f'{ds}: expected the recorded models and unaugmented general search')
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f'Linked search database at {path}')
    try:
        before = _search_stamp(path)
    except FileNotFoundError as exc:
        raise ValueError(f'Missing saved search for {ds}, fold {fold} at {path}') from exc
    # One database holds every search run on this dataset, fold and seed, because
    # the representation list is not part of the namespace. The searches differ on
    # rep_pool, so the pool is named here and the read selects it. Without that,
    # read_search raises 'mixed searches' as soon as a second search has written a
    # row (seen 2026-12-17 on logd fold 0: 725 rows under nine representations and
    # 50 under ten). The mismatch check below is unchanged: a database holding only
    # the wrong pool still raises, now on a missing search rather than a mixed one.
    expected = dict(metric=task.metric, task_type=task.task_type, seed=str(SEED),
                    labels_hash=str(_hash_bytes(_canonical_bytes(labels))),
                    groups_hash=str(_hash_bytes(_canonical_bytes(groups))),
                    rep_pool=_rep_pool_key([(k, v.shape) for k, v in reps.items()]),
                    distance_metric=_distance_identity_token(), n_folds=str(DEFAULT_N_FOLDS),
                    input_kind='V', cv_splitter_id='', rep_factories_id='', aug_names='()')
    source = standard_search(path, ds, grid, verify_only=True,
                             filters=dict(rep_pool=expected['rep_pool']))
    scored = len(source.scores[0].folds)
    if complete_grid:
        _check_grid(source, grid, reps, path, task=ds)
    if complete_grid or verified_grid is not None:
        constants = full_search_audit._constants(ds)
    mismatch = [k for k, v in expected.items() if source.identity.get(k) != v]
    if mismatch:
        raise ValueError(f'{path}: wrong search identity {mismatch}')
    with ReadOnly(path) as store:
        rows = store.fetch_rows(dict(expected, tier=clean_tier(ds), objective='predictive', tune=''))
    results = []
    for row in rows:
        if row['model'] not in models or row['rep_subset'] != 'all' or row['aug_strategy'] != 'none':
            continue
        r = dict(_db_row_to_result(row), tune=False)
        bp = r['blueprint']
        if complete_grid or verified_grid is not None:
            # Pretraining can read the saved search directly, without the
            # ledger's check of all three searches. Check the general scores
            # and the actual blueprint used to select the features here too.
            changed = [k for k, v in constants.items() if row[k] != v]
            if changed:
                raise ValueError(f'{path}: wrong search settings {changed}')
            full_search_audit._checked_scores(row, task.metric, r['fold_scores'], bp is not None)
            if (bp.aug_per_source_budget or bp.candidate_ranking != row['candidate_ranking']
                    or result_cache.canon(bp.augmentation_threshold) != row['aug_threshold']
                    or result_cache.canon(bp.augmentation_budget) != row['aug_budget']
                    or result_cache.canon(bp.augmentation_margin) != row['augmentation_margin']
                    or result_cache.canon(bp.augmentation_fraction) != row['augmentation_fraction']):
                raise ValueError(f'{path}: blueprint differs from the search settings')
        if (bp is None or list(bp.reps) != list(reps)
                or bp.metric != task.metric or row['ranking_metric'] != task.metric
                or bp.lower_is_better != task.lower_is_better
                or bp.task_type != task.task_type or bp.objective != 'predictive'
                or bp.input_kind != 'vector' or bp.tabular_transformation
                or bp.augmentation_strategy != 'none' or bp.forced_augmentations
                or bp.seed != SEED or bp.n_folds != DEFAULT_N_FOLDS
                or result_cache.canon(bp.rep_count) != row['rep_count']
                or any(getattr(bp, k) != r[k] for k in ('allocation_method', 'importance_method',
                                                         'budget', 'internal_evaluator', 'step_size'))
                or r['n_folds_scored'] != scored
                or not np.isclose(r['score_mean'], np.mean(r['fold_scores']))):
            raise ValueError(f'{path}: inconsistent blueprint or fold scores')
        results.append(r)
    if len(results) != len(source.scores):
        raise ValueError(f'{path}: incomplete fold scores')
    baselines = _baselines(namespace, reps, labels, groups, models, DEFAULT_N_FOLDS,
                           task.metric, scored)
    evaluators = {r['blueprint'].internal_evaluator for r in results}
    alloc = _allocation_scores(namespace, reps, labels, groups, evaluators, DEFAULT_N_FOLDS,
                               task, scored)
    if before != _search_stamp(path):
        raise ValueError(f'{path}: search changed during verification')
    search = SimpleNamespace(metric_name=task.metric, lower_is_better=task.lower_is_better, dataset_name=ds,
                             all_results=results, baselines=baselines, alloc_cache=alloc, tune=False)
    _attach_evaluator_rep_scores(search)
    return search


def _order(grid, reps, model):
    """Use the same order as _run_search to resolve equal scores."""
    from itertools import product
    from kirby.find_best_hybrid import _matched_evaluator_name

    evaluators = [name for name in grid['internal_evaluators'] if name != 'match']
    if 'match' in grid['internal_evaluators']:
        matched = _matched_evaluator_name(model)
        if matched and matched not in evaluators:
            evaluators.append(matched)
    counts = dict.fromkeys(n if n is not None and n < len(reps) else None
                           for n in grid['rep_counts'])
    return product(grid['allocation_methods'], grid['budgets'], grid['importance_methods'],
                   evaluators, counts)


def _check_grid(source, grid, reps, path, *, task=None):
    """An unpruned search must cover every configuration, including ties."""
    unranked = {}
    if task and source.identity['metric'] == 'spearman':
        from contextlib import closing
        from kirby import _undefined_spearman
        from experiments.papers import full_search_audit
        from experiments.reduced_search import clean_tier

        filters = dict(full_search_audit._constants(task), tier=clean_tier(task), objective='predictive')
        filters.update(source.identity)
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
            for record, evidence in _undefined_spearman.read(
                    db, filters, inner_folds=len(source.scores[0].folds)):
                key = (record['allocation_method'], int(record['budget']), record['importance_method'],
                       record['internal_evaluator'], int(record['rep_count']) if record['rep_count'] else None)
                items = unranked.setdefault(record['model'], set())
                if evidence['phase'] != 'all' or key in items or record['model'] not in grid['models']:
                    raise ValueError(f'{path}: conflicting undefined configuration {key}')
                items.add(key)
    for model in grid['models']:
        actual = {(a, s.budget, i, ev, n)
                  for s in source.scores if s.model == model for i, a, ev, n in [s.values]}
        expected = set(_order(grid, reps, model))
        if actual.intersection(unranked.get(model, ())):
            raise ValueError(f'{path}: conflicting scores and undefined Spearman')
        if {k[1] for k in unranked.get(model, ())} - {k[1] for k in actual}:
            raise ValueError(f'{path}: missing a required score for {model} alongside undefined Spearman')
        actual.update(unranked.get(model, ()))
        if actual != expected:
            raise ValueError(f'{path}: incomplete unpruned search for {model}. '
                             f'{len(expected - actual)} missing configurations, '
                             f'{len(actual - expected)} unexpected configurations')


def get_fold_best_search(reps, labels, groups, *, train_idx, fold_i, n_outer_folds,
                         downstream_model, dataset_name, task_type, seed, condition_suffix,
                         augmentations=None, verbose=False):
    """Return the same model-specific blueprint and metadata as the fold search."""
    from experiments._shared import get_best_for_downstream
    from experiments.decided_grid import decided_search, search_pruning_mode
    from experiments.reduced_search import clean_tier
    from experiments.papers import plan
    from kirby.find_best_hybrid import _aggregate_results

    if dataset_name not in plan.PAPER2_DATASETS or seed != SEED:
        raise ValueError('Expected the standard Papers prediction task and seed')
    tier = 'general' + (f'__cond-{condition_suffix}' if condition_suffix else '')
    if tier != clean_tier(dataset_name):
        raise ValueError(f'{dataset_name} uses a different labelling condition')
    grid = decided_search(dataset_name)
    if downstream_model not in grid['models']:
        raise ValueError(f'No registered search for {downstream_model} on {dataset_name}')
    if set(os.environ.get('KIRBY_SEARCH_REPS_EXCLUDE', '').split(',')) & set(reps):
        raise ValueError('The training data contain an excluded representation')
    if task_type != plan.dataset_info(dataset_name)[1] or groups is None:
        raise ValueError(f'Check the task and groups for {dataset_name}')
    # A stored training matrix alone cannot prove which samples were held out.
    # The Papers pretraining worker also has the pre-fit record of the whole fold.
    root = os.environ.get('KIRBY_PAPERS_RUN')
    provenance = {}
    selected = os.environ.get('KIRBY_PRETRAINING_SOURCE')
    if selected and (not root or not os.environ.get('KIRBY_SEARCH_REPS_EXCLUDE')
                     or downstream_model != 'dnn'):
        raise ValueError('Expected the pretraining DNN and search exclusions')
    if root and os.environ.get('KIRBY_SEARCH_REPS_EXCLUDE'):
        from experiments.papers import ledger, pretraining_artifacts, search_inputs
        from kirby.find_best_hybrid import nested_cv_outer_folds

        settings = ledger.read_settings(Path(root))
        search = plan.REPS_EXCLUDED_SEARCH
        if selected:
            from experiments.papers import pretraining_searches
            if selected != plan.blueprint_search(settings):
                raise ValueError('Pretraining search changed after dispatch')
            cache, grid, saved, choices, digest = pretraining_searches.selected(
                root, settings, dataset_name, fold_i)
        else:
            cache = Path(ledger.search_cache(settings, search))
            saved, _ = search_inputs._saved(settings, dataset_name, search, fold_i)
        if cache.resolve() != Path(os.environ['KIRBY_CACHE_DIR']).resolve():
            raise ValueError('The pretraining search uses a different run cache')
        expected, heldout = nested_cv_outer_folds(reps, labels, groups, n_outer_folds, seed, task_type)[fold_i]
        if not np.array_equal(expected, train_idx):
            raise ValueError(f'{dataset_name} fold {fold_i} has different training samples')
        data = dict(reps=reps, labels=labels, groups=groups)
        actual = search_inputs.record(dataset_name, data, train_idx, heldout, fold=fold_i,
                                      n=n_outer_folds, seed=seed, suffix=condition_suffix)
        if actual != saved:
            raise ValueError(f'{dataset_name} fold {fold_i} has different pretraining search inputs')
        provenance['search_inputs_sha256'] = digest if selected else pretraining_artifacts.fingerprint(saved)
    from experiments.papers.training_views import training_subset
    train = training_subset(reps, train_idx)
    search = read_search(dataset_name, fold_i, n_outer_folds, train,
                         np.asarray(labels)[train_idx], np.asarray(groups)[train_idx],
                         grid['models'], complete_grid=search_pruning_mode() is None,
                         verified_grid=grid if selected else None)
    by_config = {(v['allocation_method'], v['budget'], v['importance_method'],
                  v['internal_evaluator'], v['blueprint'].rep_count): v
                 for v in search.all_results if v['model'] == downstream_model}
    ordered = [by_config[k] for k in _order(grid, train, downstream_model) if k in by_config]
    if len(ordered) != len(by_config) or not ordered:
        raise ValueError(f'{dataset_name} has unexpected settings for {downstream_model}')
    best = _aggregate_results(ordered, search.baselines, search.lower_is_better, [])
    search.best_by_model = best['best_by_model']
    search.best_by_model_budget = best['best_by_model_budget']
    entry = get_best_for_downstream(search, downstream_model)
    if not entry or entry['model'] != downstream_model:
        raise ValueError(f'Missing {downstream_model} blueprint on {dataset_name}')
    if selected:
        bp = entry['blueprint']
        if (entry['score_mean'], bp.budget, bp.allocation_method, bp.importance_method,
                bp.internal_evaluator, bp.rep_count) not in choices:
            raise ValueError('DNN blueprint differs from the selected comparison')
    return search, dict(tier='general', aug_condition='none', score_mean=entry['score_mean'],
                        model=downstream_model, budget=None, best_config=entry,
                        fold=int(fold_i), n_outer_folds=int(n_outer_folds), **provenance)
