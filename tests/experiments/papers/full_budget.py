"""Compare one model at one budget selected by the same fold's pruned search."""
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time

import numpy as np

from experiments import dataset_policy
from experiments.papers import full_search_audit as audit, plan, saved_search, search_inputs
from experiments.papers.pruned_winners import standard_grid
from experiments.reduced_search import clean_tier
from experiments.reduction_record import source_path
from kirby import _ranking, result_cache
from kirby.find_best_hybrid import DEFAULT_N_FOLDS, _rep_pool_key
from kirby.registry import require


def _check(task, fold, model, budget, source, n):
    if (task not in plan.PAPER2_DATASETS or type(fold) is not int or type(n) is not int
            or n < 2 or not 0 <= fold < n or type(budget) is not int):
        raise ValueError('Expected a Papers prediction task, outer fold and feature budget')
    spec = require(task)
    grid = standard_grid(task)
    candidate = source.get('models', {}).get(model, {})
    if (model not in grid['models'] or model in dataset_policy.resolve_model_skips(task, 'none')
            or budget not in grid['budgets'] or budget not in candidate.get('top_budgets', [])
            or not math.isfinite(candidate.get('score', math.nan))):
        raise ValueError(f'{task}: expected a registered model and its pruned top budget')
    identity = dict(task=task, fold=fold, n_outer_folds=n, metric=spec.metric)
    record = source.get('input_record')
    if (not isinstance(record, dict) or source.get('lower_is_better') != spec.lower_is_better
            or any(source.get(k) != v for k, v in identity.items())):
        raise ValueError(f'{task}: missing or mismatched pruned search inputs')
    suffix = clean_tier(task).partition('__cond-')[2] or None
    expected = dict(identity, general=grid, space='full', pruning='calibrated', seed=42,
                    condition=suffix, excluded=[], widths=source['widths'],
                    labels_hash=source['labels_hash'], groups_hash=source['groups_hash'],
                    **_ranking.identity(spec.metric))
    views = record.get('views_sha256', {})
    hashes = [record.get(k + '_sha256') for k in ('train', 'heldout', 'labels', 'groups')]
    inner = record.get('inner_folds')
    if (any(k not in record or record[k] != v for k, v in expected.items())
            or type(inner) is not int or not 2 <= inner <= DEFAULT_N_FOLDS
            or set(views) != set(source['widths']) or set(views) != set(audit._representations(task))
            or any(type(w) is not int or w <= 0 for w in source['widths'].values())
            or any(not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h)
                   for h in [source.get('source_sha256'), *hashes, *views.values()])):
        raise ValueError(f'{task}: incomplete or inconsistent pruned search inputs')
    return dict(grid, models=[model], budgets=[budget])


def _database(cache, task, n, fold):
    """Allow mounted aliases above the cache. Never follow links inside the cache."""
    cache = Path(cache).absolute()
    cache = cache.parent.resolve() / cache.name
    path = source_path(cache, task, n, fold)
    if cache.is_symlink() or path.parent.is_symlink() or path.is_symlink():
        raise ValueError(f'Linked comparison cache at {path}')
    for suffix in ('-wal', '-shm', '-journal'):
        side = Path(str(path) + suffix)
        if side.is_symlink() or side.exists():
            raise ValueError(f'SQLite side file present at {side}')
    return path


def _read(path, task, model, source, grid, *, partial=False, general_model_only=False):
    """Verify even resumed scores before allowing KIRBy to read this database."""
    before = audit._stamp(path)
    widths = source['widths']
    identity = dict(audit._constants(task), tier=clean_tier(task), objective='predictive',
                    model=model, labels_hash=source['labels_hash'], groups_hash=source['groups_hash'],
                    metric=source['metric'], rep_pool=_rep_pool_key([(k, (w,)) for k, w in widths.items()]))
    axes = ('allocation_method', 'budget', 'importance_method', 'internal_evaluator', 'rep_count')
    expected = {tuple(map(result_cache.canon, cfg)): cfg
                for cfg in saved_search._order(grid, widths, model)}
    scores, inner = {}, {}
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        fields = {r[1] for r in db.execute('PRAGMA table_info(results)')}
        if set(result_cache.ALL_COLS) - fields or set(result_cache.KEY_COLS) != set(identity) | set(axes):
            raise ValueError(f'{path}: unexpected search schema')
        query = ('SELECT ' + ','.join(result_cache.KEY_COLS) + ',score_mean,score_std,'
                 'ranking_metric,fold_scores_json,length(blueprint)>0 AS has_blueprint FROM results')
        params = ()
        if general_model_only:
            query += " WHERE tier=? AND objective='predictive' AND model=?"
            params = (identity['tier'], model)
        for row in db.execute(query, params):
            key = tuple(row[k] for k in axes)
            wrong = [k for k, v in identity.items() if row[k] != v]
            if wrong or key not in expected or key in scores:
                raise ValueError(f'{path}: unexpected or duplicate configuration {key}, differences {wrong}')
            if audit._scores(row, source['metric']) != source['input_record']['inner_folds']:
                raise ValueError(f'{path}: wrong number of inner folds')
            scores[key] = row['score_mean']
            inner[key] = json.loads(row['fold_scores_json'])
    if audit._stamp(path) != before:
        raise ValueError(f'{path}: scores changed during verification')
    if partial:
        return
    if not scores or len(scores) != len(expected):
        raise ValueError(f'{path}: found {len(scores)} of {len(expected)} configurations')
    best = (min if source['lower_is_better'] else max)(scores.values())
    winners = [dict(allocation_method=a, importance_method=i, internal_evaluator=e, rep_count=c)
               for k, (a, _, i, e, c) in expected.items() if scores[k] == best]
    trials = [(k, scores[k], inner[k]) for k in sorted(scores)]
    digest = hashlib.sha256(json.dumps(trials, separators=(',', ':')).encode()).hexdigest()
    result = dict(score=best, winners=winners, configurations=len(scores), db=str(path),
                  scores_sha256=digest)
    if len(grid['budgets']) > 1:
        choose = min if source['lower_is_better'] else max
        by_budget = {}
        for budget in grid['budgets']:
            keys = [k for k, cfg in expected.items() if cfg[1] == budget]
            score = choose(scores[k] for k in keys)
            by_budget[str(budget)] = dict(
                score=score, configurations=len(keys),
                winners=[dict(allocation_method=a, importance_method=i,
                              internal_evaluator=e, rep_count=c)
                         for k in keys if scores[k] == score
                         for a, _, i, e, c in [expected[k]]])
        result.update(budgets=by_budget, top_budgets=[
            b for b in grid['budgets'] if by_budget[str(b)]['score'] == best])
        result.pop('winners')
    return result


def inspect_store(task, fold, model, budget, source, cache, *, n=5):
    """Read only the specified comparison, without loading datasets or unpickling results."""
    grid = _check(task, fold, model, budget, source, n)
    return _read(_database(cache, task, n, fold), task, model, source, grid)


def run_one(task, fold, model, budget, source, *, n=5):
    """Run just the predictive general comparison in the caller's dedicated cache."""
    required = dict(KIRBY_SEARCH_SPACE='full', KIRBY_SEARCH_PRUNING='none',
                    KIRBY_TUNE='0', KIRBY_SEARCH_AUG='none')
    if (any(os.environ.get(k) != v for k, v in required.items())
            or not os.environ.get('KIRBY_CACHE_DIR')
            or any(os.environ.get(k) for k in ('KIRBY_REDUCED_SEARCH', 'KIRBY_SEARCH_BUDGETS',
                                                'KIRBY_SEARCH_REPS_EXCLUDE'))):
        raise ValueError('Expected an isolated full search without pruning, tuning or exclusions')
    grid = _check(task, fold, model, budget, source, n)
    return run_grid(task, fold, model, source, grid, n=n)


def run_grid(task, fold, model, source, grid, *, n=5):
    """Run one verified general search on exactly the original training samples."""
    path = _database(os.environ['KIRBY_CACHE_DIR'], task, n, fold)
    resumed = path.exists()
    if path.exists():
        _read(path, task, model, source, grid, partial=True)

    data, train, actual = fold_inputs(task, fold, n)
    labels, groups = np.asarray(data['labels']), data['groups']
    spec = require(task)
    suffix = actual['condition']
    horizon = int(data.get('label_horizon') or 0)
    from experiments._shared import search_on_fold
    expected = dict(source['input_record'], pruning=None)
    if actual != expected:
        wrong = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
        raise ValueError(f'{task}: inputs differ from the pruned search in {wrong}')
    start = time.monotonic()
    result = search_on_fold(
        data['reps'], labels, groups, train_idx=np.asarray(train), fold_i=fold, n_outer_folds=n,
        dataset_name=task, augmentations=data.get('augmentations'), task_type=spec.task_type,
        metric=spec.metric, seed=42, verbose=True, condition_suffix=suffix,
        input_kind='vector', label_horizon=horizon, models=[model], budgets=grid['budgets'],
        fixed_grid=({k: v for k, v in grid.items() if k != 'aug_conditions'}
                    if len(grid['budgets']) > 1 else None),
        tier='general', objective='predictive', require_complete_search=True)
    seconds = time.monotonic() - start
    if result.failures or set(result) != {'none'} or result['none'] is None:
        raise ValueError(f'{task}: failed general search {result.failures}')
    if result['none'].config_failures:
        raise ValueError(f"{task}: failed configuration {result['none'].config_failures[0]}")
    result = dict(_read(path, task, model, source, grid), seconds=seconds)
    if len(grid['budgets']) > 1:
        result['resumed'] = resumed
    return result


def fold_inputs(task, fold, n):
    from experiments.noise.noise_helpers import (
        load_noise_data, molecule_mean_data, MOLECULE_MEAN_SEARCH_SUFFIX)
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from kirby.find_best_hybrid import nested_cv_outer_folds

    data, _ = load_noise_data(task)
    suffix = None
    if task in MOLECULE_MEAN_SEARCH_DATASETS:
        data = molecule_mean_data(data, task)
        if data is None:
            raise ValueError(f'{task}: missing molecule groups for mean labels')
        suffix = MOLECULE_MEAN_SEARCH_SUFFIX
    spec = require(task)
    if ((data.get('input_kind') or 'vector') != 'vector'
            or (data.get('task_type') or 'regression') != spec.task_type):
        raise ValueError(f'{task}: wrong input kind or task type')
    labels, groups = np.asarray(data['labels']), data['groups']
    horizon = int(data.get('label_horizon') or 0)
    train, heldout = nested_cv_outer_folds(
        data['reps'], labels, groups, n, 42, spec.task_type,
        input_kind='vector', label_horizon=horizon)[fold]
    actual = search_inputs.record(task, data, train, heldout, fold=fold, n=n, seed=42, suffix=suffix)
    return data, train, actual
