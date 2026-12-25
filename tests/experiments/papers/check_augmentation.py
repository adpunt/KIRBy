"""Check added features on one recorded hERG Ki training fold in a separate ARC run.

Use an existing choice per model for a short fit and a database read. These
scores cannot complete a search or select a winner for either paper.
"""
import argparse
from contextlib import closing, contextmanager, nullcontext
import faulthandler
import fcntl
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
from tempfile import NamedTemporaryFile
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


def _digest(record):
    return hashlib.sha256(json.dumps(
        record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _publish(path, record):
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as out:
        json.dump(record, out, sort_keys=True, allow_nan=False)
        tmp = Path(out.name)
    tmp.replace(path)


def _request(cache, actual, grid):
    path = cache / 'request.json'
    request = dict(inputs=actual, configuration=grid)
    if path.is_file():
        if _digest(json.loads(path.read_text())) != _digest(request):
            raise ValueError(f'Changed training inputs or settings in {cache}')
    else:
        if any(cache.iterdir()):
            raise ValueError(f'No original input record in {cache}. Start a new check')
        _publish(path, request)
    return _digest(request)


def _saved_score(file, model, method):
    if not file.exists():
        return None
    with closing(sqlite3.connect(file.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        found = db.execute('SELECT model, aug_strategy, score_mean FROM results').fetchall()
    if not found:
        return None
    if (len(found) != 1 or found[0][:2] != (model, method)
            or found[0][2] is None or not math.isfinite(found[0][2])):
        raise ValueError(f'Expected exactly one {method} score at {file}')
    return found[0][2]


def checked_choice(record):
    """Keeping the original features is valid when no addition beat them on validation."""
    added = record.get('added')
    if type(added) is not int or added < 0:
        return False
    scores = record.get('admission_scores')
    if scores is None:
        return added > 0  # Earlier checks saved only positive additions.
    if (not isinstance(scores, dict) or '0' not in scores or len(scores) < 2
            or any(not isinstance(k, str) or not k.isdecimal() or str(int(k)) != k
                   or type(v) not in (float, int) or not math.isfinite(v)
                   for k, v in scores.items())):
        return False
    # The search uses negative RMSE and keeps the smallest count on an exact tie.
    return added == int(max(scores, key=lambda k: (scores[k], -int(k))))


def _finished(output, request, file, model, method, metric, score):
    result = json.loads(output.read_text())
    if not isinstance(result, dict):
        raise ValueError(f'Invalid augmentation check at {output}')
    recorded = result.pop('verified_sha256', None)
    if (recorded != _digest([request, result, hashlib.sha256(file.read_bytes()).hexdigest()])
            or result['score'] != score or result['model'] != model or result['method'] != method
            or result['db'] != str(file) or result['metric'] != metric
            or not checked_choice(result) or result['features'] <= 0 or result['features'] < result['added']):
        raise ValueError(f'Changed saved augmentation check at {output}')
    return dict(result, verified_sha256=recorded)


def _comparison(directory, original, results):
    """Identify the four examples and the original search at the end of this attempt."""
    scores = {r['model'] + '_' + r['method']: r['verified_sha256'] for r in results}
    if set(scores) != {f'{model}_{method}' for model in ('dnn', 'svm') for method in aug.METHODS}:
        raise ValueError('Expected one capped and one uncapped result per model')
    sessions = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in directory.glob('environment*.json')}
    return dict(original_sha256=_digest(original), examples=scores, sessions=sessions)


def _verify_final(root, directory, settings, original, results):
    if len(results) != 4 or original != pruned_winners.load(root, settings, TASK, 0, method='none'):
        raise ValueError('Missing fits or changed original scores')
    _publish(directory / 'comparison.json', _comparison(directory, original, results))


def _read_attempt(root, directory):
    """Read only after the writer releases its lock. Old checks had no lock."""
    lock = directory / '.lock'
    if (directory.parent != root / 'logs' or not directory.name.startswith('check_augmentation_')
            or directory.is_symlink() or not directory.is_dir() or lock.is_symlink()):
        raise ValueError(f'Expected a private augmentation check in {root / "logs"}')
    with lock.open('rb') if lock.is_file() else nullcontext() as stream:
        if stream is not None:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if any(p.is_symlink() for p in directory.rglob('*')):
            raise ValueError(f'Linked check files in {directory}')
        environment = directory / 'environment.json'
        info = json.loads(environment.read_text()) if environment.is_file() else {}
        if not isinstance(info, dict) or (info and Path(info['run']).resolve() != root.resolve()):
            raise ValueError(f'Different run at {directory}')
        required = ('revision', 'files', 'version', 'versions', 'machine', 'settings')
        resumable = stream is not None and all(info.get(k) for k in required)
        saved, done = 0, []
        for model in ('dnn', 'svm'):
            for method in aug.METHODS:
                folder = directory / f'{model}_{method}'
                db = full_budget._database(folder, TASK, 5, 0)
                result, request = folder / 'check.json', folder / 'request.json'
                if request.is_file():
                    inputs = json.loads(request.read_text())
                    if not isinstance(inputs, dict) or not inputs.get('inputs') or not inputs.get('configuration'):
                        raise ValueError(f'Incomplete request at {request}')
                elif folder.exists() and any(folder.iterdir()):
                    resumable = False
                score = _saved_score(db, model, method)
                if score is not None:
                    saved += 1
                if result.exists():
                    if score is None or not request.is_file():
                        raise ValueError(f'Missing score or original inputs for {result}')
                    done.append(_finished(result, _digest(inputs), db, model, method, 'rmse', score))
        # A disconnect or changed winner can stop the check after all four files exist.
        comparison = directory / 'comparison.json'
        verified = False
        if len(done) == 4 and resumable and comparison.is_file():
            current = pruned_winners.load(root, ledger.read_settings(root), TASK, 0, method='none')
            if json.loads(comparison.read_text()) != _comparison(directory, current, done):
                raise ValueError('The final comparison with the original search changed. '
                                 'Check the hERG Ki fold and the last attempt.')
            verified = True
        return info['revision'] if resumable else None, saved, done, verified


def progress(root, directory=None, *, interrupted=False):
    """Read one isolated check without loading molecules or restarting a fit."""
    logs = root / 'logs'
    try:
        if logs.is_symlink():
            raise ValueError('Expected a private logs directory')
        if directory is None:
            attempts = [p for p in logs.glob('check_augmentation_*') if p.is_dir() and not p.is_symlink()]
            if not attempts:
                print('hERG Ki | no isolated augmentation check found')
                return False
            directory = max(attempts, key=lambda p: p.stat().st_mtime_ns)
        revision, saved, done, verified = _read_attempt(root, directory)
        print(f'hERG Ki | {directory.name} | {saved}/4 scores saved | '
              f'{len(done)}/4 feature checks recorded and unchanged')
        for fit_record in done:
            print(f"  {fit_record['model']} {fit_record['method']} | "
                  f"inner RMSE {fit_record['score']:.6g} | {fit_record['features']} features "
                  f"including {fit_record['added']} added")
        if not revision:
            print('  This check cannot resume without the original inputs and environment. '
                  'Start a separate check using --only augmentation --use-remaining.')
            return False
        if len(done) == 4 and not verified:
            print('  Missing final comparison with the original hERG Ki search. Check the last log.')
        if interrupted or not verified:
            print(f"  If interrupted, use revision {revision[:8]} and "
                  f"add --resume-augmentation {directory.name}")
            return False
        print(f'  Final comparison with the original hERG Ki fold verified on revision {revision[:8]}.')
        return True
    except BlockingIOError:
        print(f'hERG Ki | {directory.name} is in use. Check its progress after the current fit finishes.')
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError, sqlite3.Error) as exc:
        print(f'hERG Ki | could not verify the isolated augmentation check | {exc}')
    return False


def fit(task, model, grid, data, train, held, saved, method, cache):
    from experiments import _shared
    from experiments.papers import clean_read
    from kirby.find_best_hybrid import BUILTIN_METRICS, _cache_root_override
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
    request = _request(cache, actual, grid)
    start = time.monotonic()
    file = full_budget._database(cache, task, 5, 0)
    output = cache / 'check.json'
    score = _saved_score(file, model, method)
    if score is None and output.exists():
        raise ValueError(f'Missing saved score at {file}')
    with _cache_root_override(cache):
        if score is None:
            print(f'Fit | {model} {method} | {budget} features requested', flush=True)
            scored = _shared.search_on_fold(
                data['reps'], labels, groups, train_idx=train, fold_i=0, n_outer_folds=5,
                dataset_name=task, augmentations=extra, only_augmentation=method,
                task_type=spec.task_type, metric=spec.metric, input_kind='vector', label_horizon=0,
                condition_suffix=saved['condition'], fixed_grid=grid,
                require_complete_search=True, verbose=True)
            if (scored.failures or set(scored) != {method} or scored[method] is None
                    or scored[method].config_failures or set(scored[method].best_by_model) != {model}):
                raise ValueError(f'Incomplete {method} fit for {model}')
            score = scored[method].best_by_model[model]['score_mean']
            if not math.isfinite(score):
                raise ValueError(f'Invalid {method} score for {model}')
            file = full_budget._database(cache, task, 5, 0)
            if _saved_score(file, model, method) != score:
                raise ValueError(f'Changed score at {file}')
        else:
            print(f'Resume | {model} {method} | saved {spec.metric} {score:.6g}', flush=True)
        print(f'Check score | {model} {method} | {time.monotonic()-start:.1f} s elapsed', flush=True)
        views = training_views.training_subset(data['reps'], train)
        result = clean_read._load(file, task, views, labels[train], groups[train], actual, grid,
                                  'general', 'predictive', spec, {})
        best = result.best_by_model[model]
        if best['score_mean'] != score or best['blueprint'].augmentation_strategy != method:
            raise ValueError(f'Changed {method} score or setting after reading {file}')
        if output.exists():
            return _finished(output, request, file, model, method, spec.metric, score)
        print(f'Rebuild features | {model} {method} | {time.monotonic()-start:.1f} s elapsed', flush=True)
        # Reproduce the predictive rebuild used in C02. Admission of extra
        # features depends on this model's validation RMSE on training data.
        bp = best['blueprint']
        metric_fn, lower = BUILTIN_METRICS[spec.metric]
        factory = _shared.get_model_factories(
            [model], task_type=spec.task_type, n_samples=len(train))[model]
        tr, va, info = _shared.build_fold_hybrid(
            views, {k: v[held] for k, v in data['reps'].items()}, labels[train],
            bp, groups=groups[train], precomputed_alloc_scores=bp.rep_scores,
            model=factory(), metric_fn=metric_fn, lower_is_better=lower,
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
    scores = {str(k): float(value) for k, value in (info.get('augmentation_rung_scores') or {}).items()}
    if (not checked_choice(dict(added=added, admission_scores=scores))
            or scores['0'] != info.get('augmentation_baseline')
            or scores[str(added)] != info.get('augmentation_final')):
        raise ValueError(f'Check the validation scores for {model} {method} and {added} added features')
    result = dict(model=model, method=method, budget=budget, features=tr.shape[1], added=added,
                  admission_scores=scores,
                  metric=spec.metric, score=score, seconds=round(time.monotonic() - start, 2),
                  inputs=actual['augmentation'], configuration=grid, db=str(file))
    result['verified_sha256'] = _digest([request, result, hashlib.sha256(file.read_bytes()).hexdigest()])
    _publish(output, result)
    return result


def evidence(root):
    import kirby
    from experiments import _shared
    from kirby import find_best_hybrid, hybrid

    repo = Path(__file__).resolve().parents[3]
    paths = [Path(p).resolve() for p in (__file__, kirby.__file__, _shared.__file__,
             find_best_hybrid.__file__, hybrid.__file__, selected_features.__file__, search_inputs.__file__,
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


@contextmanager
def _session(root, directory, resume):
    if directory.is_symlink() or any(p.is_symlink() for p in directory.rglob('*')):
        raise ValueError('Use a private augmentation check without links')
    with (directory / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'An augmentation check is already running in {directory}') from exc
        path = directory / 'environment.json'
        now = evidence(root)
        if resume:
            previous = json.loads(path.read_text())
            for field in ('run', 'revision', 'files', 'version', 'versions', 'machine'):
                if previous[field] != now[field]:
                    raise ValueError(f'Changed {field} in {directory}. Start a new check')
            if previous['settings'] != now['settings'] and any(
                    previous['settings'].get(k) != v for k, v in now['settings'].items()
                    if not k.startswith('SLURM_')):
                raise ValueError('Changed augmentation check environment. Start a new check')
            path = directory / f'environment_{time.time_ns()}.json'
        with path.open('x') as output:
            json.dump(now, output, sort_keys=True)
        faulthandler.dump_traceback_later(300, repeat=True)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()


def check(root, directory, resume=False):
    from slurm_scripts.papers_early_checks import session

    session()
    current = source_run(root)
    if (directory.is_symlink() or directory.resolve().parent != root / 'logs'
            or not directory.name.startswith('check_augmentation_')
            or Path(os.environ.get('KIRBY_PAPERS_RUN', '')).resolve() != root
            or os.environ.get('KIRBY_STANDARD_PRUNED') != '1'):
        raise ValueError('Expected a private directory and the original search environment')
    with _session(root, directory, resume):
        _examples(root, directory, current.settings())


def _examples(root, directory, settings):
    from kirby.find_best_hybrid import nested_cv_outer_folds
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
          f'{len(data["augmentations"])} donor views | checks only', flush=True)
    results = []
    for model, grid in requests(original):
        for method in aug.METHODS:
            cache = directory / f'{model}_{method}'
            cache.mkdir(exist_ok=True)
            os.environ['KIRBY_CACHE_DIR'] = str(cache)
            saved_fit = fit(TASK, model, grid, data, train, held, saved, method, cache)
            results.append(saved_fit)
            print(f"Read back | {model} {method} | budget {saved_fit['budget']} | "
                  f"{saved_fit['features']} features including {saved_fit['added']} added | "
                  f"inner {saved_fit['metric']} {saved_fit['score']:.6g} | {saved_fit['seconds']} s",
                  flush=True)
    _verify_final(root, directory, settings, original, results)
    print(f'Checked {len(results)} example fits. The main searches retain every configuration.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    check(args.run.resolve(strict=True), args.directory, args.resume)
