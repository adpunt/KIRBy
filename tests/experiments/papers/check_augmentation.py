"""Check added features on one recorded hERG Ki training fold in a separate ARC run.

Use an existing choice per model for a short fit and a database read. These
scores cannot complete a search or select a winner for either paper.
"""
import argparse
from contextlib import closing
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import socket
import sqlite3
import subprocess
import sys
import time

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import (full_budget, ledger, main_augmentation as aug,
                                 pruned_winners, search_inputs, selected_features, training_views)


TASK = 'herg_ki'
STEP = 'search_pruned'


def source_run(root):
    current = ledger.PapersLedger(root)
    current.load()
    settings = current.settings()
    if (settings.get('worker_smoke') is not True or settings.get('paper3_smoke')
            or set(current.state['rows']) != {TASK} or settings['n_outer_folds'] != 5
            or current.root.resolve() != Path(current.state['root']).resolve()):
        raise ValueError('Use the separate hERG Ki search check')
    stage = current.stage_of(current.row(TASK), STEP)
    if (not stage or stage['units']['search_f0']['status'] != 'ok'
            or any(unit['status'] == 'running' for item in current.row(TASK)['stages']
                   for unit in item['units'].values())):
        raise ValueError('Finish the isolated hERG Ki fold 0 before this check')
    return current


def requests(source):
    """Use each model's recorded best choice to check the search and the score reader."""
    for model, entry in sorted(source['models'].items()):
        budget = min(entry['top_budgets'])
        choice = entry['budgets'][str(budget)]['winners'][0]
        yield model, dict(models=[model], budgets=[budget],
                          allocation_methods=[choice['allocation_method']],
                          importance_methods=[choice['importance_method']],
                          internal_evaluators=[choice['internal_evaluator']],
                          rep_counts=[choice['rep_count']])


def fit(task, model, grid, data, train, held, saved, method, cache):
    from experiments import _shared
    from experiments.papers import clean_read
    from kirby.find_best_hybrid import _cache_root_override
    from kirby.registry import require

    spec = require(task)
    budget, = grid['budgets']
    labels = np.asarray(data['labels'])
    groups = np.asarray(data['groups'])
    extra = data['augmentations']
    actual = search_inputs.record(task, data, train, held, fold=0, n=5, seed=42,
                                  suffix=saved['condition'], method=method)
    if aug.original_inputs(actual) != saved:
        raise ValueError('Different samples, training splits, representations or settings')
    aug.check_inputs(actual, task, method)
    start = time.monotonic()
    with _cache_root_override(cache):
        scored = _shared.search_on_fold(
            data['reps'], labels, groups, train_idx=train, fold_i=0, n_outer_folds=5,
            dataset_name=task, augmentations=extra, only_augmentation=method,
            task_type=spec.task_type, metric=spec.metric, input_kind='vector', label_horizon=0,
            condition_suffix=saved['condition'], fixed_grid=grid,
            require_complete_search=True)
        if (scored.failures or set(scored) != {method} or scored[method] is None
                or scored[method].config_failures or set(scored[method].best_by_model) != {model}):
            raise ValueError(f'Incomplete {method} fit for {model}')
        score = scored[method].best_by_model[model]['score_mean']
        if not math.isfinite(score):
            raise ValueError(f'Invalid {method} score for {model}')
        file = full_budget._database(cache, task, 5, 0)
        with closing(sqlite3.connect(file.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
            found = db.execute('SELECT model, aug_strategy, score_mean FROM results').fetchall()
        if found != [(model, method, score)]:
            raise ValueError(f'Expected exactly one {method} score at {file}')
        views = training_views.training_subset(data['reps'], train)
        result = clean_read._load(file, task, views, labels[train], groups[train], actual, grid,
                                  'general', 'predictive', spec, {})
        best = result.best_by_model[model]
        if best['score_mean'] != score or best['blueprint'].augmentation_strategy != method:
            raise ValueError(f'Changed {method} score or setting after reading {file}')
        tr, va, info = _shared.build_fold_hybrid(
            views, {k: v[held] for k, v in data['reps'].items()}, labels[train],
            best['blueprint'], groups=groups[train],
            augmentations_train={k: v[train] for k, v in extra.items()},
            augmentations_val={k: v[held] for k, v in extra.items()})
    if (len(tr) != len(train) or va.shape != (len(held), tr.shape[1])
            or not np.isfinite(tr).all() or not np.isfinite(va).all()):
        raise ValueError(f'Missing or invalid features for {model} {method}')
    settings = dict(experiments_search='pruned', searches={'pruned': {aug.FIELD: list(aug.METHODS)}})
    counts = selected_features.feature_counts(info)
    record = dict(features_by_rep=counts, **selected_features.expected(settings, task, 'paper2', 'c02'))
    selected_features.add_widths(record, method, extra)
    with selected_features.checking(settings, task, 'paper2', 'c02', record):
        selected_features.check_counts(record, actual['widths'], method, budget, tr.shape[1])
    added = sum(n for k, n in counts.items() if k.startswith(selected_features.PREFIX))
    if not added:
        raise ValueError(f'{model} {method} did not exercise the added features')
    return dict(model=model, method=method, budget=budget, features=tr.shape[1], added=added,
                metric=spec.metric, score=score, seconds=round(time.monotonic() - start, 2),
                inputs=actual['augmentation'], configuration=grid, db=str(file))


def evidence(root):
    import kirby
    from experiments import _shared
    from kirby import find_best_hybrid

    repo = Path(__file__).resolve().parents[3]
    paths = [Path(p).resolve() for p in (__file__, kirby.__file__, _shared.__file__,
             find_best_hybrid.__file__, selected_features.__file__, search_inputs.__file__,
             aug.__file__, pruned_winners.__file__)]
    if any(not p.is_relative_to(repo) for p in paths):
        raise ValueError(f'Check imported files for {repo}. Set PYTHONPATH to its src and tests directories')
    rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True, timeout=5).strip()
    keys = ['SLURM_JOB_ID', 'SLURM_CPUS_PER_TASK', 'SLURM_MEM_PER_NODE', 'OMP_NUM_THREADS',
            'KIRBY_LGBM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'KIRBY_DATA_DIR',
            'KIRBY_CACHE_DIR', 'KIRBY_SEARCH_SPACE', 'KIRBY_SEARCH_PRUNING']
    return dict(run=str(root), host=socket.gethostname(), machine=platform.machine(),
                revision=rev, python=sys.executable, version=platform.python_version(),
                versions={p: importlib.metadata.version(p) for p in
                          ('numpy', 'scikit-learn', 'lightgbm', 'torch')},
                files={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                command=sys.argv, cwd=str(Path.cwd()), settings={k: os.environ.get(k) for k in keys})


def check(root, directory):
    from kirby.find_best_hybrid import nested_cv_outer_folds
    from slurm_scripts.papers_early_checks import session

    session()
    current = source_run(root)
    if (directory.is_symlink() or directory.resolve().parent != root / 'logs'
            or not directory.name.startswith('check_augmentation_')
            or Path(os.environ.get('KIRBY_PAPERS_RUN', '')).resolve() != root
            or os.environ.get('KIRBY_STANDARD_PRUNED') != '1'):
        raise ValueError('Expected a private directory and the original search environment')
    with (directory / 'environment.json').open('x') as output:
        json.dump(evidence(root), output, sort_keys=True)
    settings = current.settings()
    original = pruned_winners.load(root, settings, TASK, 0, verify=True, method='none')
    data, train, saved = full_budget.fold_inputs(TASK, 0, 5)
    if saved != original['input_record']:
        diff = [k for k in saved.keys() | original['input_record'].keys()
                if saved.get(k) != original['input_record'].get(k)]
        raise ValueError(f'Inputs differ from hERG Ki fold 0 in {sorted(diff)}')
    tr, held = nested_cv_outer_folds(data['reps'], np.asarray(data['labels']), data['groups'],
                                    5, 42, data['task_type'])[0]
    groups = np.asarray(data['groups'])
    if not np.array_equal(train, tr) or set(groups[train]) & set(groups[held]):
        raise ValueError('Changed training samples or shared test scaffold')
    print(f'{TASK} | {len(train)} training molecules | {len(held)} held out | '
          f'{len(data["augmentations"])} extra views | checks only', flush=True)
    results = []
    for model, grid in requests(original):
        for method in aug.METHODS:
            cache = directory / f'{model}_{method}'
            cache.mkdir()
            os.environ['KIRBY_CACHE_DIR'] = str(cache)
            saved_fit = fit(TASK, model, grid, data, train, held, saved, method, cache)
            results.append(saved_fit)
            (cache / 'check.json').write_text(json.dumps(saved_fit, sort_keys=True, allow_nan=False))
            print(f"Read back | {model} {method} | budget {saved_fit['budget']} | "
                  f"{saved_fit['features']} features including {saved_fit['added']} added | "
                  f"inner {saved_fit['metric']} {saved_fit['score']:.6g} | {saved_fit['seconds']} s",
                  flush=True)
    if len(results) != 4 or original != pruned_winners.load(root, settings, TASK, 0, method='none'):
        raise ValueError('Missing fits or changed original scores')
    print(f'Checked {len(results)} example fits. The main searches retain every configuration.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--directory', required=True, type=Path)
    args = parser.parse_args()
    check(args.run.resolve(strict=True), args.directory)
