"""Compare importance methods for per-series or per-time-step input.

This framework experiment is separate from the papers ledger. One settings file
names one prediction task. Each outer fold shares the training samples, test
samples, single-view scores and fitted importance networks across methods.
Each method has its own hybrid search, including every requested budget.
No experiment chooses a method or writes to the model lists.

--list per_series or --list per_time_step prints the registered candidates.
--template DATASET prints the inputs without choosing open settings.
--settings FILE --check checks the task and every split without fitting a model.
--settings FILE --run FOLDER runs the experiment. --fold N assigns one outer
fold to one process. Each process needs the same settings and output folder.
Use f44_analyse.py --run FOLDER for scores, agreement and time.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if __package__ in ('', None):
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests'), str(ROOT / 'tests/experiments')]
    from experiments.framework import f44_analyse, f44_feature_scores, f44_heldout
else:
    from . import f44_analyse, f44_feature_scores, f44_heldout


LISTS = ('views', 'models', 'internal_evaluators', 'budgets', 'allocation_methods', 'rep_counts')
FIELDS = {*LISTS, 'dataset', 'input_kind', 'loader_kwargs', 'n_outer_folds', 'n_folds',
          'importance_epochs', 'network_timeout_seconds',
          'epochs', 'seed', 'tune', 'adaptive_pruning'}


def _kind(dataset):
    from experiments import dataset_policy
    if dataset in dataset_policy.PER_SERIES_DATASET_NAMES:
        return 'per_series'
    if dataset in dataset_policy.PER_TIME_STEP_DATASET_NAMES:
        return 'per_time_step'
    raise ValueError('Choose a registered per-series or per-time-step prediction task')


def template(dataset):
    kind = _kind(dataset)
    return dict(dict.fromkeys(sorted(FIELDS)), dataset=dataset, input_kind=kind,
                importance_epochs=dict.fromkeys(f44_feature_scores.networks(kind)),
                n_outer_folds=5)


def check(settings):
    """Keep model choices explicit. Include every applicable importance method."""
    from kirby import hybrid
    from kirby.models.ts_defaults import default_models_for, default_internal_evaluators_for

    if not isinstance(settings, dict) or set(settings) != FIELDS:
        raise ValueError(f'Expected these settings: {sorted(FIELDS)}')
    kind = _kind(settings['dataset'])
    if settings['input_kind'] != kind:
        raise ValueError('The input kind and the prediction task disagree')
    missing = sorted(k for k in FIELDS if settings[k] is None)
    if missing:
        raise ValueError(f'Missing settings: {missing}')
    if not isinstance(settings['loader_kwargs'], dict):
        raise ValueError('Supply the loader arguments as a JSON object')
    for key in LISTS:
        values = settings[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f'{key} needs a nonempty list')
        for v in values:
            if key in ('budgets', 'rep_counts'):
                if key == 'rep_counts' and v is None:
                    continue
                if type(v) is not int or v <= 0:
                    raise ValueError(f'{key} must contain positive integers')
            elif not isinstance(v, str) or not v.strip():
                raise ValueError(f'Expected names in {key}')
        if len(set(values)) != len(values):
            raise ValueError(f'Repeated value in {key}')
    for key, available in [('models', default_models_for(kind, 'fast')),
                           ('internal_evaluators', default_internal_evaluators_for(kind, 'fast'))]:
        unknown = set(settings[key]) - set(available)
        if unknown:
            raise ValueError(f'Unavailable {kind} fast tier {key}: {sorted(unknown)}')
    for name in settings['allocation_methods']:
        base = hybrid.NAMED_ALLOCATIONS.get(name, (name, {}))[0]
        if base not in ('performance_weighted', 'fixed'):
            raise ValueError(f'{name} cannot reuse the supplied scores for every feature '
                             'in KIRBy. No allocation method was removed.')
    for key in ('n_outer_folds', 'n_folds', 'epochs', 'seed'):
        if type(settings[key]) is not int:
            raise ValueError(f'An integer is required for {key}')
    if settings['n_outer_folds'] != 5 or settings['n_folds'] < 2:
        raise ValueError('Expected 5 outer folds and at least 2 inner folds')
    if settings['epochs'] < 1 or not 0 <= settings['seed'] < 2**32:
        raise ValueError('Check epochs and seed')
    f44_feature_scores.check_training(kind, settings['importance_epochs'],
                                      settings['network_timeout_seconds'])
    for k in ('tune', 'adaptive_pruning'):
        if type(settings[k]) is not bool:
            raise ValueError(f'Supply true or false for {k}')
    if settings['tune']:
        raise ValueError('KIRBy has no tuning settings for the sequence models')
    methods = list(f44_feature_scores.candidates(kind))
    if not methods or len(set(methods)) != len(methods):
        raise ValueError('Invalid importance method list')
    return dict(settings, methods=methods)


def _take(views, index):
    return {k: v[index] for k, v in views.items()}


def _metric_direction(info):
    """Check the registered direction with known predictions before any fit, as in f30."""
    from kirby.find_best_hybrid import _resolve_metric
    from kirby.registry import period_context
    score, lower = _resolve_metric(info.metric)
    labels = np.tile(np.arange(3), 4)
    with period_context(np.repeat(np.arange(4), 3)):
        same = float(score(labels, labels))
        other = float(score(labels, 2 - labels))
    if (lower != info.lower_is_better or not np.isfinite([same, other]).all()
            or not (same < other if lower else same > other)):
        raise ValueError(f'Check the direction of {info.metric} before fitting')
    return bool(lower)


def _data(settings):
    from experiments._shared import load_data, _resolve_search_metric
    from kirby.registry import require

    ds = settings['dataset']
    data = load_data(ds, loader_kwargs=settings['loader_kwargs'])
    if data['dataset_name'] != ds or data['input_kind'] != settings['input_kind']:
        raise ValueError('The loader returned a different prediction task or input kind')
    if data.get('tabular_transformation') or data.get('groups') is None:
        raise ValueError('Expected original sequence views and groups')
    labels = np.asarray(data['labels'])
    groups = np.asarray(data['groups'])
    if labels.ndim != 1 or groups.shape != labels.shape or not len(labels):
        raise ValueError('Expected one label and one group per sample')
    metric, task = _resolve_search_metric(labels, task_type=data['task_type'],
                                          dataset_name=ds, domain=data.get('domain'))
    info = require(ds)
    if metric != info.metric or task != info.task_type or info.input_kind != settings['input_kind']:
        raise ValueError(f'{ds} has a different metric or task in the registry')
    lower = _metric_direction(info)
    missing = set(settings['views']).difference(data['reps'])
    if missing:
        raise ValueError(f'{ds} has no views {sorted(missing)}. Available views {list(data["reps"])}')
    views = {k: data['reps'][k] for k in settings['views']}
    for name, view in views.items():
        if len(view.shape) != 3 or view.shape[0] != len(labels) or min(view.shape) < 1:
            raise ValueError(f'{name} does not have one sequence per sample')
    horizon = None
    if settings['input_kind'] == 'per_time_step':
        if (not isinstance(data.get('label_horizon'), (int, np.integer))
                or isinstance(data['label_horizon'], bool) or data['label_horizon'] < 0):
            raise ValueError('No label horizon from the loader')
        horizon = int(data['label_horizon'])
    return views, labels, groups, dict(metric=metric, task_type=task, lower_is_better=bool(lower),
                                       label_horizon=horizon)


def _carve(indices, labels, groups, settings, horizon):
    from kirby.hybrid import internal_holdout_split
    kind = settings['input_kind']
    training, _ = internal_holdout_split(
        len(indices), None if kind == 'per_time_step' else labels[indices],
        groups[indices], input_kind=kind, label_horizon=horizon, dataset_name=settings['dataset'])
    if len(training) < 2:
        raise ValueError('Too few training samples for importance scoring')
    return indices[training]


def _inner_splits(labels, groups, settings, info):
    from kirby.find_best_hybrid import _make_cv_splitter
    splitter, use_groups = _make_cv_splitter(
        groups, settings['n_folds'], settings['seed'], task_type=info['task_type'],
        input_kind=settings['input_kind'], label_horizon=info['label_horizon'],
        shrink_to_fit=True)
    return list(splitter.split(np.empty((len(labels), 0)), labels, groups if use_groups else None))


def _check_training_splits(outer, labels, groups, settings, info, *, views=None, checks=None):
    """Check all nested splits before committing a server job to any fit."""
    from kirby.timeseries.preprocess import label_transform_for
    from kirby.timeseries.walk_forward import walk_forward_holdout
    transform = label_transform_for(settings['dataset'])
    horizon = info['label_horizon']
    counts = []
    for fold, (tr, te) in enumerate(outer):
        try:
            if not len(te) or np.intersect1d(groups[tr], groups[te]).size:
                raise ValueError('Missing held-out samples or overlapping groups')
            if transform.transforms_anything:
                training = transform.training_labels(labels, periods=groups, train_idx=tr)
                if not np.array_equal(training.index, tr):
                    raise ValueError("KIRBy's inner search cannot yet drop samples from training "
                                     "while keeping every validation sample for this task")
            inner = _inner_splits(labels[tr], groups[tr], settings, info)
            counts.append(len(inner))
            for i, part in enumerate([tr, *(tr[j] for j, _ in inner)]):
                sub = _carve(part, labels, groups, settings, horizon)
                if settings['input_kind'] == 'per_time_step' and any(
                        m.endswith('@lstm_placeholder') for m in settings['methods']):
                    walk_forward_holdout(groups=groups[sub], gap=horizon,
                                         dataset_name=settings['dataset'])
                if checks is not None:
                    _, preps = _training_views(views, settings['dataset'], part, sub)
                    widths = {name: len(preps[name].kept_features_) for name in views}
                    checks.append(dict(outer_fold=fold, inner_fold=i - 1 if i else None,
                                       features_kept=widths,
                                       budgets_covering_every_retained_feature=[
                                           b for b in settings['budgets'] if b >= sum(widths.values())]))
            if len(inner) != settings['n_folds']:
                raise ValueError(f"Requested {settings['n_folds']} inner folds, "
                                 f"but the splitter produced {len(inner)} folds")
        except ValueError as exc:
            raise ValueError(f"{settings['dataset']} outer fold {fold}: {exc}") from exc
    return counts


def _coverage(settings, views, counts):
    """Expose uninformative budgets without changing the requested comparison."""
    width = {k: int(view.shape[-1]) for k, view in views.items()}
    full = [b for b in settings['budgets'] if b >= sum(width.values())]
    n = len(settings['methods'])
    return dict(features_by_view=width, budgets_covering_every_input_feature=full,
                methods_including_networks=n, outer_folds=len(counts),
                per_fold_searches=n * len(counts),
                importance_calls=n * sum(k + 1 for k in counts) * len(views),
                hybrid_scores=n * len(counts) * len(settings['models']) * len(settings['budgets']))


def _version():
    """Prevent a restart from mixing different search or importance code."""
    paths = [Path(__file__), Path(f44_heldout.__file__), Path(f44_feature_scores.__file__),
             ROOT / 'tests/experiments/_shared.py', ROOT / 'tests/experiments/dataset_policy.py']
    for name in ('hybrid.py', 'find_best_hybrid.py', 'registry.py', 'result_cache.py',
                 'datasets/per_series.py', 'datasets/per_time_step.py'):
        paths.append(ROOT / 'src/kirby' / name)
    for area in ('models', 'timeseries', 'importance'):
        paths.extend(sorted((ROOT / 'src/kirby' / area).rglob('*.py')))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.resolve().relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    versions = {}
    for name in ('numpy', 'scipy', 'scikit-learn', 'torch', 'captum', 'lightgbm', 'shap', 'aeon'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'code': digest.hexdigest(), 'libraries': versions}


def _write(path, content):
    if path.name != 'manifest.json':
        content = dict(content, sha256=f44_analyse.digest(content))
    tmp = path.with_suffix(f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(content, allow_nan=False, indent=2) + '\n')
    os.replace(tmp, path)


@contextmanager
def _lock(folder, *, wait=False):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / '.f44.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process is working in {folder}') from None
        yield


def _start(run, manifest):
    manifest = dict(manifest, checksums='sha256')
    manifest = dict(manifest, run_id=f44_analyse.digest(manifest))
    path = run / 'manifest.json'
    # Different folds may start together. Only hold this lock for the manifest.
    with _lock(run, wait=True):
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError('The task, data, settings or code changed. Use a new folder.')
        else:
            if any(p.name != '.f44.lock' for p in run.iterdir()):
                raise ValueError('A new experiment needs an empty folder')
            _write(path, manifest)
    return manifest


def _training_views(views, ds, indices, sub):
    from kirby.find_best_hybrid import fit_fold_preprocessing
    train = _take(views, sub)
    preps, _ = fit_fold_preprocessing(train, dataset_name=ds)
    selection, _ = fit_fold_preprocessing(_take(views, indices), dataset_name=ds)
    for name in views:
        if not len(preps[name].kept_features_):
            raise ValueError(f'{name} has no features after training preprocessing')
        if not np.array_equal(preps[name].kept_features_, selection[name].kept_features_):
            raise ValueError(f'{name} retained different features for scoring and selection')
    return train, preps


def _importance_split(views, labels, groups, indices, settings, info):
    """Match KIRBy's training samples, feature order and missing-value policy."""
    from kirby.find_best_hybrid import transform_fold_views
    sub = _carve(indices, labels, groups, settings, info['label_horizon'])
    train, preps = _training_views(views, settings['dataset'], indices, sub)
    filled = transform_fold_views(train, preps)
    return f44_feature_scores.FeatureScores(
        filled, labels[sub], groups[sub], input_kind=settings['input_kind'],
        task_type=info['task_type'], importance_epochs=settings['importance_epochs'],
        network_timeout_seconds=settings['network_timeout_seconds'],
        label_horizon=info['label_horizon'])


def _failure(folder, record, exc):
    status = 'timeout' if isinstance(exc, TimeoutError) else 'failed'
    result = dict(record, status=status, error=f'{type(exc).__name__}: {exc}')
    _write(folder / (record['method'] + '.json'), result)
    print(f"{folder.name} {record['method']} {status}: {result['error']}", flush=True)


_TIMING = ('seconds', 'importance_seconds', 'network_seconds', 'shared_network_seconds')


def _part_path(folder, method, part):
    return folder / 'feature_scores' / f'{method}__{part}.json'


def _clear_parts(folder, method, count):
    """Only the temporary training scores owned by this method in this fold."""
    for part in range(count):
        _part_path(folder, method, part).unlink(missing_ok=True)


def _load_part(path, identity, views):
    """A saved split is usable only after all views finished together."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f'Invalid feature scores in {path}')
    f44_analyse.check_file(data, path)
    if data.get('identity') != identity or set(data['values']) != set(views):
        raise ValueError(f'{path} belongs to a different training split')
    for key in _TIMING:
        value = data[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{path} has invalid timing for {key}')
    values = {}
    for k, raw in data['values'].items():
        arr = np.asarray(raw)
        if (arr.dtype.kind not in 'iuf' or arr.ndim != 1 or not 0 < arr.size <= views[k].shape[-1]
                or not np.isfinite(arr).all()):
            raise ValueError(f'{path} has invalid feature scores for {k}')
        values[k] = arr.astype(float)
    return values, data


def _measure(folder, pending, views, labels, groups, parts, settings, info):
    """Hold one split's networks in memory. Reuse each fit across methods."""
    per_method = {m: [] for m in pending}
    (folder / 'feature_scores').mkdir(exist_ok=True)
    for i, indices in enumerate(parts):
        if not pending:
            break
        features = None
        split = hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()
        for method, record in list(pending.items()):
            path = _part_path(folder, method, i)
            identity = dict(run_id=record['run_id'], fold=record['fold'], method=method,
                            part=i, training=split)
            if path.exists():
                values, times = _load_part(path, identity, views)
            else:
                if features is None:
                    features = _importance_split(views, labels, groups, indices, settings, info)
                print(f'{folder.name} training split {i + 1} of {len(parts)} {method}', flush=True)
                started = time.monotonic()
                before = features.network_seconds
                try:
                    values = features.score(method)
                except Exception as exc:
                    record['seconds'] += time.monotonic() - started
                    _failure(folder, record, exc)
                    _clear_parts(folder, method, len(parts))
                    del per_method[method], pending[method]
                    continue
                duration = time.monotonic() - started
                training = features.network_seconds - before
                times = dict(seconds=duration, importance_seconds=max(0., duration - training),
                             network_seconds=training,
                             shared_network_seconds=features.network_seconds_for(method))
                _write(path, dict(identity=identity, values={k: v.tolist() for k, v in values.items()},
                                  **times))
            per_method[method].append(values)
            for key in _TIMING:
                record[key] += times[key]
        del features
    return per_method


def _search(folder, fold, method, values, settings, info, train, labels, groups, transformed):
    from kirby.find_best_hybrid import find_best_hybrid, nested_cv_cache_namespace
    from kirby.hybrid import set_ts_evaluator_settings, ts_evaluator_settings

    if len(values) != settings['n_folds']:
        raise ValueError('Missing feature scores for one or more inner folds')
    options = {k: settings[k] for k in ('models', 'internal_evaluators', 'budgets',
               'allocation_methods', 'rep_counts', 'n_folds', 'seed', 'epochs',
               'input_kind', 'tune', 'adaptive_pruning')}
    if transformed is not None:
        options['train_labels'] = transformed
    # Share the single-view cache only within one run and outer fold. The
    # per-method search has its own name, separate from every paper search.
    namespace = nested_cv_cache_namespace(fold, settings['n_outer_folds'], settings['seed'])
    previous = ts_evaluator_settings()
    try:
        return find_best_hybrid(
            base_reps=train, labels=labels, groups=groups, dataset_name=settings['dataset'],
            metric=info['metric'], task_type=info['task_type'], label_horizon=info['label_horizon'],
            importance_methods=[method], importance_cache={(i, method): v for i, v in enumerate(values)},
            cache=True, cache_dir=str(folder / 'searches'), cache_namespace=namespace,
            speed='fast', tier='f44_' + method, own_search=True, augmentation_strategy='none',
            tabular_transformation=False, verbose=False, **options)
    finally:
        set_ts_evaluator_settings(previous)


def _resume(folder, manifest, fold):
    settings = manifest['settings']
    pending, singles = {}, {}
    for method in settings['methods']:
        path = folder / (method + '.json')
        result = f44_analyse._load(path, manifest['run_id'], fold, method, settings,
                                   checksums=manifest.get('checksums') == 'sha256')
        if result['status'] == 'missing':
            pending[method] = dict(fold=fold, method=method, run_id=manifest['run_id'],
                                   **dict.fromkeys(_TIMING, 0.))
        elif result['status'] == 'invalid':
            raise ValueError(f"{path}: {result['error']}")
        elif result['status'] == 'ok':
            _clear_parts(folder, method, settings['n_folds'] + 1)
            for (model, _), s in result['scores'].items():
                item = dict(view=s['best_single_view'], score=s['best_single_score'])
                if singles.setdefault(model, item) != item:
                    raise ValueError(f'{path}: inconsistent single-view scores')
        else:
            _clear_parts(folder, method, settings['n_folds'] + 1)
            print(f"{path}: {result['status']} (no retry in the same search)", flush=True)
    return pending, singles


def run_fold(folder, manifest, fold, tr, te, views, labels, groups):
    from kirby.timeseries.preprocess import label_transform_for

    pending, singles = _resume(folder, manifest, fold)
    if pending:
        settings = manifest['settings']
        train, test = _take(views, tr), _take(views, te)
        raw, periods = labels[tr], groups[tr]
        transform = label_transform_for(settings['dataset'])
        target = transform.training_labels(labels, periods=groups, train_idx=tr)
        if not np.array_equal(target.index, tr):
            raise ValueError('The training-label transform changed the training sample set')
        y = target.labels
        inner_splits = _inner_splits(raw, periods, settings, manifest)
        parts = [i for i, _ in inner_splits] + [np.arange(len(tr))]
        values = _measure(folder, pending, train, y, periods, parts, settings, manifest)
        for method, record in pending.items():
            started = time.monotonic()
            inner_values, outer_values = values[method][:-1], values[method][-1]
            print(f'{folder.name} {method} hybrid search', flush=True)
            try:
                inner = _search(folder, fold, method, inner_values, settings, manifest, train,
                                raw, periods, y if transform.transforms_anything else None)
                scores = f44_heldout.score(
                    inner, method, outer_values, train, y, periods, test, labels[te], groups[te],
                    settings=settings, metric=manifest['metric'],
                    task_type=manifest['task_type'], label_horizon=manifest['label_horizon'],
                    singles=singles)
            except Exception as exc:
                record['seconds'] += time.monotonic() - started
                _failure(folder, record, exc)
                _clear_parts(folder, method, len(parts))
                continue
            record['seconds'] += time.monotonic() - started
            result = dict(record, status='ok', scores=scores,
                          importance={k: v.tolist() for k, v in outer_values.items()})
            _write(folder / (method + '.json'), result)
            _clear_parts(folder, method, len(parts))
            print(f"{folder.name} {method} {record['seconds']:.1f} seconds", flush=True)
    return all(f44_analyse._load(folder / (m + '.json'), manifest['run_id'], fold, m,
                                 manifest['settings'], checksums=True)['status'] == 'ok'
               for m in manifest['settings']['methods'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--list', choices=('per_series', 'per_time_step'))
    mode.add_argument('--template', metavar='DATASET')
    mode.add_argument('--settings', type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true')
    action.add_argument('--run', type=Path)
    parser.add_argument('--fold', type=int)
    a = parser.parse_args(argv)
    if a.settings is None:
        if a.run or a.fold is not None or a.check:
            parser.error('Only --settings takes --run, --fold or --check')
        if a.list:
            print(*f44_feature_scores.candidates(a.list), sep='\n')
        else:
            print(json.dumps(template(a.template), indent=2))
        return 0
    if not a.check and not a.run:
        parser.error('Supply --check or --run FOLDER')
    if a.fold is not None and (not a.run or a.fold not in range(5)):
        parser.error('Use --fold with --run and an outer fold from 0 to 4')

    from kirby.find_best_hybrid import nested_cv_outer_folds, _fold_input_hash
    settings = check(json.loads(a.settings.read_text()))
    views, labels, groups, info = _data(settings)
    outer = nested_cv_outer_folds(
        views, labels, groups, settings['n_outer_folds'], settings['seed'], info['task_type'],
        input_kind=settings['input_kind'], label_horizon=info['label_horizon'])
    if len(outer) != settings['n_outer_folds']:
        raise ValueError('Wrong outer fold count')
    checks = [] if a.check else None
    counts = _check_training_splits(outer, labels, groups, settings, info, views=views, checks=checks)
    coverage = _coverage(settings, views, counts)
    print(f"{settings['dataset']} {info['metric']}, {len(labels)} samples, "
          f"{len(views)} views, {len(settings['methods'])} importance candidates, "
          f"{counts} inner folds per outer fold", flush=True)
    print(json.dumps(coverage, indent=2), flush=True)
    full = set(coverage['budgets_covering_every_input_feature'])
    if checks is not None:
        for item in checks:
            full.update(item['budgets_covering_every_retained_feature'])
        for name in views:
            sizes = sorted({item['features_kept'][name] for item in checks})
            print(f'{name} retains {sizes} features across the training splits', flush=True)
    if len(views) == 1 and full:
        print(f'Budgets of {sorted(full)} features cover the entire view on at least one split. '
              'Feature order can differ. All requested budgets are still included.', flush=True)
    if a.check:
        return 0
    manifest = _start(a.run, dict(settings=settings, **info, **_version(), inner_folds=counts,
                                  planned=coverage,
                                  inputs=_fold_input_hash(views, labels, groups),
                                  folds=[_fold_input_hash({}, tr, te) for tr, te in outer]))
    incomplete = False
    for fold, (tr, te) in enumerate(outer):
        if a.fold is not None and fold != a.fold:
            continue
        folder = a.run / f'fold_{fold}'
        with _lock(folder):
            if not run_fold(folder, manifest, fold, tr, te, views, labels, groups):
                incomplete = True
    return int(incomplete)


if __name__ == '__main__':
    raise SystemExit(main())
