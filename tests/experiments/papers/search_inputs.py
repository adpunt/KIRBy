"""Describe the actual inputs of a Papers search in the unit log."""
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from kirby import _ranking
from experiments.papers import main_augmentation as aug

PREFIX = 'Papers search inputs '


def digest(values):
    """Hash in sample order with bounded temporary memory, including for a strided view."""
    if hasattr(values, 'tocsr'):
        csr = values.tocsr()
        return hashlib.sha256(json.dumps([csr.shape, digest(csr.indptr), digest(csr.indices),
                                         digest(csr.data)]).encode()).hexdigest()
    values = np.asarray(values)
    h = hashlib.sha256(repr((values.dtype.str, values.shape)).encode())
    if not values.size:
        return h.hexdigest()
    batch = max(1, (4 * 1024 * 1024) // max(1, values.nbytes // len(values)))
    if values.dtype.hasobject:
        batch = min(batch, 4096)
    for i in range(0, len(values), batch):
        block = values[i:i + batch]
        if values.dtype.hasobject:
            # Object array bytes contain addresses, which change across workers.
            h.update(json.dumps(block.tolist(), default=str, ensure_ascii=True).encode())
        else:
            h.update(memoryview(np.ascontiguousarray(block)).cast('B'))
    return h.hexdigest()


def _inner_splits(labels, groups, task_type, seed):
    """Fingerprint the ordered indices inside the outer training set, as used by the fits."""
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS, _make_cv_splitter

    labels, groups = labels.ravel(), groups.ravel()
    splitter, grouped = _make_cv_splitter(groups, DEFAULT_N_FOLDS, seed, task_type=task_type,
                                          input_kind='vector', label_horizon=0, shrink_to_fit=True)
    if not grouped:
        raise ValueError('Expected grouped inner folds for the Papers search')
    # Both vector splitters use X only for its sample count. Preserve the
    # requested fold count above, including the fallback for too few groups.
    indices = np.empty((len(labels), 0))
    folds = [[digest(train), digest(heldout)] for train, heldout in splitter.split(indices, labels, groups)]
    return len(folds), hashlib.sha256(json.dumps(folds).encode()).hexdigest()


def record(name, data, train, heldout, *, fold, n, seed, suffix, method='none'):
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from experiments.decided_grid import (decided_search, reps_excluded_env, search_pruning_mode,
                                          search_space_mode)
    from experiments.papers import ledger, plan, sweep_selection, training_views
    from kirby.find_best_hybrid import _canonical_bytes, _distance_identity_token, _hash_bytes
    from kirby.registry import require

    if name not in plan.PAPER2_DATASETS or data.get('input_kind', 'vector') not in (None, 'vector'):
        raise ValueError('Expected a Papers vector prediction task')
    task = require(name)
    if data.get('task_type') not in (None, task.task_type) or data.get('groups') is None:
        raise ValueError(f'Expected {task.task_type} with groups for {name}')
    train, heldout = np.asarray(train), np.asarray(heldout)
    labels = np.asarray(data['labels'])
    groups = np.asarray(data['groups'])
    count, splits = _inner_splits(labels[train], groups[train], task.task_type, seed)
    training_views.attach(data)
    # The searches must receive the exact outer view recorded here. Its
    # training subset also knows how to fit the view again for inner folds.
    reps = data['reps'] = training_views.for_fold(data['reps'], train)
    fitted = {k: x.record for k, x in reps.items() if k in training_views.RULES}
    extra = aug.inputs(name, method, data.get('augmentations'), len(labels))
    excluded = sorted(reps_excluded_env() or ())
    reviewed = {}
    root = os.environ.get('KIRBY_PAPERS_RUN')
    if root and name in plan.model_sweep.ADAPTERS:
        reviewed = sweep_selection.search_identity(
            ledger.read_settings(root), name, reps, extra.get('augmentation'), excluded)
    return dict(task=name, fold=int(fold), n_outer_folds=int(n), seed=int(seed),
                metric=task.metric, condition=suffix, **_ranking.identity(task.metric),
                space=search_space_mode(), pruning=search_pruning_mode(),
                excluded=excluded,
                general=aug.grid_for(decided_search(name), method),
                distance=aug.grid_for(decided_search(name, 'general_distance'), method),
                **extra, **reviewed,
                labels_hash=str(_hash_bytes(_canonical_bytes(labels[train]))),
                groups_hash=str(_hash_bytes(_canonical_bytes(groups[train]))),
                inner_folds=count, inner_splits_sha256=splits,
                train_sha256=digest(train), heldout_sha256=digest(heldout),
                labels_sha256=digest(labels), groups_sha256=digest(groups),
                view_order=list(reps), distance_metric=_distance_identity_token(),
                widths={k: int(v.shape[-1]) for k, v in reps.items()},
                views_sha256={k: v.inputs.source if k in fitted else digest(v)
                              for k, v in reps.items()},
                **({'training_views': fitted} if fitted else {}))


def log(*args, **kwargs):
    details = record(*args, **kwargs)
    print(PREFIX + json.dumps(details, sort_keys=True, separators=(',', ':')), flush=True)
    return details


def _paths(settings, task, search, fold, method='none'):
    from experiments.papers import ledger, plan
    from experiments.reduction_record import source_path
    if (task not in plan.PAPER2_DATASETS or 'search_' + search not in plan.ACTIVE_SEARCH_STEPS
            or type(fold) is not int or not 0 <= fold < 5 or settings.get('n_outer_folds') != 5
            or settings.get('aug_conditions') != ['none']):
        raise ValueError('Expected a main search on one of 5 outer folds with separate augmentation settings')
    if search == 'fast' and method != aug.fast_method(settings, task):
        raise ValueError(f'Unexpected fast search condition for {task}')
    if method != 'none' and method not in aug.methods(settings, task):
        raise ValueError(f'Unexpected {method} search for {task}')
    cache = aug.cache(settings, search, method).absolute()
    db = source_path(cache, task, 5, fold)
    path = cache / 'papers_inputs' / (db.stem + '.json')
    if any(p.is_symlink() for p in (cache, db.parent, db, path.parent, path, cache / 'searches',
                                    cache / 'baselines', cache / 'folds', cache / 'fold_scores',
                                    cache / 'fold_scores' / db.stem)):
        raise ValueError(f'Linked search results or inputs for {task} fold {fold}')
    return db, path


def expected_grid(task, space):
    """The worker clears inherited budget and augmentation settings before launch."""
    from experiments.decided_grid import (_knn_only_distance, fast_space_lists, full_space_lists)
    from experiments.papers import plan
    models = list(plan._registered_models(task))
    if not models:
        raise ValueError(f'Missing registered models for {task}')
    lists = fast_space_lists if space == 'fast' else full_space_lists
    general = dict(lists('general', use_environment=False), models=models)
    distance = lists('general_distance', use_environment=False)
    return general, _knn_only_distance(distance, 'general_distance')


def check_view_order_and_distance(saved, names, description):
    """JSON key ordering cannot identify the order used to break ties between views."""
    from kirby.find_best_hybrid import _distance_identity_token

    order = saved.get('view_order')
    if (not isinstance(order, list) or len(order) != len(names)
            or any(not isinstance(name, str) for name in order) or set(order) != set(names)):
        raise ValueError(f'Missing or different view_order for {description}')
    if saved.get('distance_metric') != _distance_identity_token():
        raise ValueError(f'Missing or different distance_metric for {description}')
    from experiments.papers import training_views
    training_views.check(saved, names, description)


def _validate(saved, settings, task, search, fold, path, method='none'):
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from experiments.papers import full_search_audit
    from experiments.reduced_search import clean_tier
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS
    from kirby.registry import require

    cfg = settings['searches'][search]
    excluded = sorted(cfg.get('reps_excluded') or ())
    names = set(full_search_audit._representations(task)).difference(excluded)
    general, distance = expected_grid(task, cfg['space'])
    general, distance = aug.grid_for(general, method), aug.grid_for(distance, method)
    expected = dict(task=task, fold=fold, n_outer_folds=5, seed=42, space=cfg['space'],
                    pruning=cfg['pruning'], excluded=excluded, metric=require(task).metric,
                    condition=clean_tier(task).partition('__cond-')[2] or None,
                    general=general, distance=distance, **_ranking.identity(require(task).metric))
    if not isinstance(saved, dict) or any(k not in saved or saved[k] != v for k, v in expected.items()):
        raise ValueError(f'Mismatched search inputs at {path}')
    aug.check_inputs(saved, task, method)
    check_view_order_and_distance(saved, names, path)
    from experiments.papers import sweep_selection
    reviewed = sweep_selection.search_identity(
        settings, task, saved['view_order'], saved.get('augmentation'), excluded)
    if {k: saved[k] for k in ('sweep_selection',) if k in saved} != reviewed:
        raise ValueError(f'Changed initial model selection for {task} at {path}')
    shape = saved.get('widths')
    views = saved.get('views_sha256')
    hashes = [saved.get(k + '_sha256') for k in ('train', 'heldout', 'labels', 'groups', 'inner_splits')]
    if (type(saved.get('inner_folds')) is not int or not 2 <= saved['inner_folds'] <= DEFAULT_N_FOLDS
            or type(saved['fold']) is not int or type(saved['seed']) is not int
            or not isinstance(shape, dict) or not isinstance(views, dict)
            or not names or set(shape) != names or set(views) != names
            or any(type(w) is not int or w <= 0 for w in shape.values())
            or any(not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h)
                   for h in [*hashes, *views.values()])
            or any(not isinstance(saved.get(k), str) or not saved[k].isdigit()
                   for k in ('labels_hash', 'groups_hash'))):
        raise ValueError(f'Incomplete search inputs at {path}')


def _unrecorded_work(db):
    """A timed-out fit can leave baselines before the first database write."""
    if db.exists() or any(Path(str(db) + ext).exists() for ext in ('-wal', '-journal')):
        return True
    cache = db.parent.parent
    prefix = db.stem + '__'
    for directory, start, end in ((cache / 'searches', prefix, ''),
                                   (cache / 'baselines', prefix, '.pkl'),
                                   (cache / 'folds', prefix, '.pkl'),
                                   (cache / 'fold_scores' / db.stem, '', '.pkl')):
        try:
            with os.scandir(directory) as files:
                if any(f.name.startswith(start) and f.name.endswith(end) for f in files):
                    return True
        except FileNotFoundError:
            continue
    return False


def _saved(settings, task, search, fold, method='none'):
    db, path = _paths(settings, task, search, fold, method)
    if not path.exists():
        if _unrecorded_work(db):
            raise ValueError(f'Unverified earlier search for {task} fold {fold} in {db.parent.parent}')
        return None, path
    if path.stat().st_size > 2 ** 20:
        raise ValueError(f'Unexpected search input file size at {path}')
    saved = json.loads(path.read_text())
    _validate(saved, settings, task, search, fold, path, method)
    return saved, path


def resume_hold(settings, task, search, fold, *, method='none'):
    """Do not spend a worker attempt trying to resume an unidentified partial search."""
    try:
        _saved(settings, task, search, fold, method)
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        return str(exc)
    return None


def outer_split_hashes(task, folds, count):
    if len(folds) != count:
        raise ValueError(f'Check the number of outer folds for {task}')
    return [(digest(train), digest(test)) for train, test in folds]


def check_outer_fold(task, search, fold, saved, splits):
    if splits is not None and (saved['train_sha256'], saved['heldout_sha256']) != splits[fold]:
        raise ValueError(f'{task} {search} fold {fold} used different training or held-out samples. '
                         'Check the complete set of outer folds before starting another search.')


def _compare_task_inputs(settings, search, actual, splits):
    """Reject changed task data before another fold or search spends hours fitting."""
    from experiments.papers import plan

    task = actual['task']
    method = actual.get('augmentation', {}).get('method', 'none')
    for step in plan.ACTIVE_SEARCH_STEPS:
        other = step[len('search_'):]
        if other == plan.REPS_EXCLUDED_SEARCH and task not in plan.PRETRAINING_DATASETS:
            continue
        methods = (aug.methods(settings, task) if other == 'pruned' else
                   (aug.fast_method(settings, task),) if other == 'fast' else ('none',))
        for other_method in methods:
            if not (aug.cache(settings, other, other_method) / 'papers_inputs').is_dir():
                continue
            _compare_folds(settings, search, actual, method, other, other_method, splits)


def _compare_folds(settings, search, actual, method, other, other_method, splits):
    task = actual['task']
    for fold in range(settings['n_outer_folds']):
        if other == search and method == other_method and fold == actual['fold']:
            continue
        _, path = _paths(settings, task, other, fold, other_method)
        if not path.is_file():
            continue
        prior, _ = _saved(settings, task, other, fold, other_method)
        if prior is None:
            raise ValueError(f'Search inputs disappeared at {path}')
        check_outer_fold(task, other, fold, prior, splits)
        if (search == other and fold == actual['fold']
                and aug.original_inputs(actual) != aug.original_inputs(prior)):
            raise ValueError(f'{task} fold {fold} differs across augmentation conditions')
        if (other_method != 'none' and method != 'none'
                and dict(prior['augmentation'], method=method) != actual['augmentation']):
            raise ValueError(f'{task} has different augmentation donors across searches')
        keys = ['labels_sha256', 'groups_sha256']
        if fold == actual['fold']:
            keys.extend(('train_sha256', 'heldout_sha256', 'inner_folds', 'inner_splits_sha256'))
        wrong = [key for key in keys if actual[key] != prior[key]]
        shared = actual['views_sha256'].keys() & prior['views_sha256'].keys()
        # The pretraining search leaves out three views. Compare only
        # the relative order of the views common to both searches.
        if ([name for name in actual['view_order'] if name in shared] !=
                [name for name in prior['view_order'] if name in shared]):
            wrong.append('view_order')
        for name in sorted(shared):
            fitted = actual.get('training_views', {}).get(name)
            other_fit = prior.get('training_views', {}).get(name)
            if (actual['views_sha256'][name] != prior['views_sha256'][name]
                    or ((not fitted or fold == actual['fold'])
                        and actual['widths'][name] != prior['widths'][name])
                    or (fold == actual['fold'] and fitted != other_fit)):
                wrong.append(name)
        if wrong:
            raise ValueError(f'{task} {search} fold {actual["fold"]} differs from {other} '
                             f'fold {fold} in {", ".join(wrong)}. Check the original inputs.')


def begin(root, details, *, outer_folds=None):
    """Bind a fresh search to the exact inputs before the first fit or any cache reuse."""
    from experiments.papers import ledger, training_views
    settings = ledger.read_settings(root)
    current = ledger.PapersLedger(root)
    task, fold = details['task'], details['fold']
    search = ('reps_excluded' if details.get('excluded') else
              'fast' if details.get('space') == 'fast' else 'pruned')
    why = ledger.search_settings_hold(settings, search)
    if why:
        raise ValueError(why)
    method = details.get('augmentation', {}).get('method', 'none')
    expected_cache = aug.cache(settings, search, method).absolute()
    if Path(os.environ['KIRBY_CACHE_DIR']).absolute() != expected_cache:
        raise ValueError(f'Wrong search cache for {task} {search}')
    saved, path = _saved(settings, task, search, fold, method)
    payload = json.dumps(details, sort_keys=True, separators=(',', ':'), allow_nan=False)
    actual = json.loads(payload)
    _validate(actual, settings, task, search, fold, path, method)
    # The worker has all five splits. Check earlier folds against their own
    # indices even when the groups and the sizes of all folds still match.
    # Existing records and single-fold readers keep their original format.
    splits = None
    if outer_folds is not None:
        splits = outer_split_hashes(task, outer_folds, settings['n_outer_folds'])
        check_outer_fold(task, search, fold, actual, splits)
    needs_comparison = True
    if saved is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as tmp:
            try:
                tmp.write(payload + '\n')
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                # An expired worker can resume after another worker took the unit.
                # Never replace a competing claim's input identity.
                with current.locked(write=False):
                    if not path.exists() and not path.is_symlink():
                        _compare_task_inputs(settings, search, actual, splits)
                        if search == 'pruned':
                            training_views.pruned_inputs(current, settings, actual, splits)
                        needs_comparison = False
                        os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        saved, _ = _saved(settings, task, search, fold, method)
    if actual != saved:
        wrong = sorted(k for k in actual.keys() | saved.keys()
                       if k not in actual or k not in saved or actual[k] != saved[k])
        raise ValueError(f'Cannot resume {task} fold {fold}. Search inputs differ in {wrong}')
    if needs_comparison:
        _compare_task_inputs(settings, search, actual, splits)
        if search == 'pruned':
            with current.locked(write=False):
                training_views.pruned_inputs(current, settings, actual, splits)
    return settings


def check_full(details, name, fold, searches, saved):
    """Check the log against both the current grid and the scores in the named database."""
    from experiments.reduced_search import clean_tier
    from kirby.registry import require
    grids = {title: grid for title, _, grid in searches.values()}
    suffix = clean_tier(name).partition('__cond-')[2] or None
    expected = dict(task=name, fold=fold, n_outer_folds=5, seed=42, metric=require(name).metric,
                    space='full', pruning=None, condition=suffix, excluded=[],
                    general=grids['general'], distance=grids['distance'], **saved)
    expected.update(_ranking.identity(expected['metric']))
    wrong = [k for k, v in expected.items() if k not in details or details[k] != v]
    if wrong:
        raise ValueError(f'Logged search differs in {wrong}')
    from experiments.papers import training_views
    training_views.check(details, saved['widths'], name)
    views = details['views_sha256']
    hashes = [details[k + '_sha256'] for k in ('train', 'heldout', 'labels', 'groups')]
    if set(views) != set(saved['widths']) or any(
            not re.fullmatch('[0-9a-f]{64}', h) for h in [*hashes, *views.values()]):
        raise ValueError('Missing search input hashes')
