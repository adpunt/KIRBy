"""Validate completed standard searches and publish their shared reduced lists."""
import ast
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.reduced_search import FIELDS, clean_tier, read_search
from experiments.reduced_space import conditional_space, sizes

RULE = 'conditional_3_v1'


def source_path(cache, dataset, n, fold):
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from kirby import _ranking
    from kirby.find_best_hybrid import nested_cv_cache_namespace
    from kirby.registry import lookup

    namespace = nested_cv_cache_namespace(fold, n, 42)
    task = lookup(dataset)
    key = _ranking.search_key(f'{dataset}__{namespace}', task.metric if task else None)
    return Path(cache) / 'result_db' / f'{key}.db'


def standard_grid(dataset):
    from experiments.decided_grid import decided_models, full_space_lists
    from experiments._shared import FULL_BUDGETS

    return dict(
        full_space_lists(use_environment=False), models=list(decided_models(dataset)), budgets=list(FULL_BUDGETS)
    )


def standard_search(path, dataset, grid, *, verify_only=False, filters=None, method='none'):
    models = grid['models']
    source = read_search(path, models, tier=clean_tier(dataset), verify_only=verify_only,
                         filters=filters, method=method)
    groups = set(source.groups(models))
    expected = {(m, b) for m in models for b in grid['budgets']}
    if not models or len(set(models)) != len(models) or expected - groups:
        raise ValueError(
            f'{path}: need every registered model at every budget, missing {sorted(expected-groups)}'
        )
    if groups - expected or any(not s.inside(grid) for s in source.scores):
        raise ValueError(f'{path}: settings outside the standard general search')
    if source.incomplete or len({(s.group, s.values) for s in source.scores}) != len(source.scores):
        raise ValueError(f'{path}: incomplete or duplicate clean configurations')
    # A grouped splitter can reduce the requested inner fold count.
    if not 2 <= len(source.scores[0].folds) <= int(source.identity['n_folds']):
        raise ValueError(f'{path}: invalid inner fold count')
    if str(source.identity['seed']) != '42':
        raise ValueError(f'{path}: wrong clean search seed')
    return source


def _revision(paths):
    def stamp(p):
        # A same-size transaction can finish inside one filesystem clock tick.
        # The first 32 bytes include SQLite's change counter or the WAL salts.
        with p.open('rb') as f:
            s = os.fstat(f.fileno())
            header = f.read(32)
        return (s.st_ino, s.st_size, s.st_mtime_ns, header.hex())

    return tuple(
        (stamp(p), stamp(wal) if wal.exists() and wal.stat().st_size else None)
        for p in paths
        for wal in [Path(str(p) + '-wal')]
    )


def pretraining_fold_record(cache, dataset, fold):
    """Read only the pruned training scores for the requested outer fold."""
    from experiments.papers import plan
    if dataset not in plan.PRETRAINING_DATASETS or type(fold) is not int or not 0 <= fold < 5:
        raise ValueError('Expected a pretraining task and one of five outer folds')
    paths = (source_path(cache, dataset, 5, fold),)
    grid = standard_grid(dataset)
    relevant = {k: grid[k] for k in ('models', 'budgets', *(f + 's' for f in FIELDS))}
    return _prepare(dataset, paths, _revision(paths), json.dumps(relevant, sort_keys=True),
                    verify_only=True)


def _inputs(dataset, request):
    if request.get('rule') != RULE or dataset not in request['datasets']:
        raise ValueError(f'{dataset}: expected a standard {RULE} request')
    n = request['n']
    folds = (0,) if request.get('smoke') else tuple(range(n))
    if n < 2 or tuple(request['folds']) != folds:
        raise ValueError(f'{dataset}: need all standard pruned outer folds')
    methods = request.get('augmentation', {}).get(dataset, [])
    if (not isinstance(methods, list) or any(m not in ('capped', 'uncapped') for m in methods)
            or len(methods) != len(set(methods))):
        raise ValueError(f'{dataset}: invalid pruned augmentation conditions')
    caches = [request['cache'], *(f"{request['cache']}_{m}" for m in methods)]
    paths = tuple(source_path(cache, dataset, n, i) for i in folds for cache in caches)
    grid = standard_grid(dataset)
    relevant = {k: grid[k] for k in ('models', 'budgets', *(f + 's' for f in FIELDS))}
    if methods:
        relevant['augmentation'] = ['none', *methods]
    if request.get('use_full_winners'):
        from experiments.papers import full_winners, ledger

        settings = ledger.read_settings(Path(request['cache']).parent)
        if (not full_winners.enabled(settings)
                or Path(request['cache']) != Path(ledger.search_cache(settings, 'pruned'))):
            raise ValueError(f'{dataset}: different full search settings')
        relevant[full_winners.FIELD] = full_winners.identity(settings, dataset)
    return paths, _revision(paths), json.dumps(relevant, sort_keys=True)


def _source_key(paths, revision, grid_json):
    return _digest([RULE, grid_json, [p.name for p in paths], revision])


def _saved(target, key):
    saved = json.loads(target.read_text())
    digest = saved.pop('id')
    if saved.get('source_key') != key or digest != _digest(saved)[:16]:
        raise ValueError(f'{target}: invalid reduced search record')
    return dict(saved, id=digest)


def saved_record(dataset, request):
    """Check the published lists against the current file revisions without reading scores."""
    paths, revision, grid_json = _inputs(dataset, request)
    key = _source_key(paths, revision, grid_json)
    record = _saved(_record_path(paths, dataset, key), key)
    _check_saved_widths(record, paths)
    return record


def reduced_record(dataset, request, *, verify_only=False):
    paths, revision, grid_json = _inputs(dataset, request)
    record = _prepare(dataset, paths, revision, grid_json, verify_only=verify_only)
    _check_saved_widths(record, paths)
    if verify_only:
        # The saved lists can change independently of the standard search files.
        target = _record_path(paths, dataset, record['source_key'])
        if target.is_file() and _digest(json.loads(target.read_text())) != _digest(record):
            raise ValueError(f'{target}: saved reduced search differs from the standard scores')
    if 'records' in request and request['records'].get(dataset) != record['id']:
        raise ValueError(f'{dataset}: clean results changed after dispatch')
    return record


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _record_path(paths, dataset, key):
    return paths[0].parent.parent / 'reduced_search' / f'{dataset}__{key}.json'


def _pruned_inputs(dataset, paths, methods):
    """Require the same original views, splits and fitted features within each fold."""
    from experiments.papers import audit, ledger, main_augmentation as aug, pruned_winners, search_inputs

    root = paths[0].parent.parent.parent
    settings = ledger.read_settings(root)
    common = {}
    for fold, start in enumerate(range(0, len(paths), len(methods))):
        inputs, donors = {}, None
        for index, method in enumerate(methods):
            db, marker = search_inputs._paths(settings, dataset, 'pruned', fold, method)
            if db != paths[start + index].absolute():
                raise ValueError(f'{dataset}: different pruned search database for fold {fold}')
            # Check the original views, order, training rules and donors against
            # the completed report. The fingerprint omits fold-specific fits.
            stamp = audit._stamp(marker)
            fingerprint = pruned_winners.bound_inputs(root, settings, dataset, fold, method=method)
            if common.setdefault(method, fingerprint) != fingerprint:
                raise ValueError(f'{dataset}: different pruned inputs across folds for {method}')
            details, _ = search_inputs._saved(settings, dataset, 'pruned', fold, method)
            if not details or stamp != audit._stamp(marker):
                raise ValueError(f'{dataset}: training inputs changed during reduction')
            inputs[method] = details
            if method != 'none':
                if aug.original_inputs(details) != inputs['none']:
                    raise ValueError(f'{dataset} fold {fold}: different training inputs across conditions')
                current = {k: v for k, v in details['augmentation'].items() if k != 'method'}
                if donors is not None and donors != current:
                    raise ValueError(f'{dataset} fold {fold}: different augmentation donors')
                donors = current
        yield inputs


def _fold_views(dataset, paths, methods):
    """Only a training vocabulary can explain a change in width."""
    try:
        evidence = list(_pruned_inputs(dataset, paths, methods))
    except FileNotFoundError as exc:
        raise ValueError(f'{dataset}: differing view widths need pruned training evidence at {exc.filename}') from exc
    seen, folds = {}, []
    for inputs in evidence:
        original = inputs['none']
        fitted = original.get('training_views', {})
        for name, count in original['widths'].items():
            # ESM-2 entropy learns positions but keeps a fixed vector width.
            if name not in fitted or name not in ('graph_kernel', 'onehot_components'):
                if folds and count != folds[0]['widths'][name]:
                    raise ValueError(f'{dataset}: changed width for fixed view {name}')
                continue
            for field, value in (('train_sha256', original['train_sha256']),
                                 ('features_sha256', fitted[name]['features_sha256']),
                                 ('values_sha256', fitted[name]['values_sha256'])):
                if seen.setdefault((name, field, value), count) != count:
                    raise ValueError(f'{dataset}: incompatible {name} widths for the same {field}')
        folds.append(dict(widths=original['widths'], training_views=fitted,
                          inputs_sha256={m: _digest(v) for m, v in inputs.items()},
                          labels_hash=original['labels_hash'], groups_hash=original['groups_hash'],
                          inner_folds=original['inner_folds']))
    return folds


def _check_saved_widths(record, paths):
    """The pre-fit records can change independently of the cached scores."""
    saved = record['folds']
    if not any('widths' in fold for fold in saved):
        return
    current = _fold_views(record['dataset'], paths, record.get('augmentation', ['none']))
    if len(saved) != len(current) or any(
            fold.get(k) != v for fold, views in zip(saved, current) for k, v in views.items()):
        raise ValueError(f'{record["dataset"]}: changed training inputs for reduced search')


@lru_cache(maxsize=128)
def _prepare(dataset, paths, revision, grid_json, *, verify_only=False):
    grid = json.loads(grid_json)
    key = _source_key(paths, revision, grid_json)
    target = _record_path(paths, dataset, key)
    directory = target.parent
    if target.is_file() and not verify_only:
        return _saved(target, key)
    # Paper 3 can use the full result on unchanged training samples. Only the
    # pruned scores determine the lists for searches on changed samples.
    full_digest = grid.pop('full_winners_sha256', None)
    methods = grid.pop('augmentation', ['none'])
    width = len(methods)
    sources = []
    for j, path in enumerate(paths):
        method = methods[j % width]
        kw = {'method': method} if method != 'none' else {}
        source = standard_search(path, dataset, grid, verify_only=verify_only, **kw)
        if width > 1:
            from experiments.papers import main_augmentation as aug
            if source.identity['aug_names'] != aug.constants(dataset, method)['aug_names']:
                raise ValueError(f'{dataset}: unexpected augmentation features in {path}')
            if j % width:
                original = sources[j - j % width]
                if any(source.identity[k] != original.identity[k] for k in ('labels_hash', 'groups_hash')):
                    raise ValueError(f'{dataset}: incompatible training samples across conditions')
                if source.identity['rep_pool'] != original.identity['rep_pool']:
                    raise ValueError(f'{dataset}: incompatible view widths across conditions')
        sources.append(source)
    ignored = {'labels_hash', 'groups_hash'}
    if width > 1:
        ignored.add('aug_names')
    identity = {k: v for k, v in sources[0].identity.items() if k not in ignored}
    # Preserve historical records when all widths agree. Otherwise compare
    # each database with its own verified widths, including every fixed view.
    fold_views = None
    if any(s.identity['rep_pool'] != identity['rep_pool'] for s in sources[::width]):
        from kirby.find_best_hybrid import _rep_pool_key

        fold_views = _fold_views(dataset, paths, methods)
    for j, source in enumerate(sources):
        expected = identity
        if fold_views:
            details = fold_views[j // width]
            expected = dict(identity, labels_hash=details['labels_hash'], groups_hash=details['groups_hash'],
                            rep_pool=_rep_pool_key([(k, (w,)) for k, w in details['widths'].items()]))
            if len(source.scores[0].folds) != details['inner_folds']:
                raise ValueError(f'{paths[j]}: pruned scores disagree with the recorded inner folds')
        if any(source.identity[k] != v for k, v in expected.items()):
            raise ValueError(f'{dataset}: incompatible clean search settings across folds at {paths[j]}')
    # Counts at or above the pool size are filed once as the whole pool.
    if identity['rep_pool']:
        pool_size = len(ast.literal_eval(identity['rep_pool']))
        grid['rep_counts'] = [v for v in grid['rep_counts'] if v is None or v < pool_size]
        if any(not score.inside(grid) for source in sources for score in source.scores):
            raise ValueError(f'{dataset}: inconsistent representation counts')
    lists = conditional_space(sources, grid, 3)
    evidence = []
    for j, (path, source) in enumerate(zip(paths, sources)):
        models = {}
        for model in grid['models']:
            rows = [s for s in source.scores if s.model == model]
            winner = max(rows, key=lambda s: source.direction * s.mean)
            retained = [s for s in rows if s.inside(lists) and s.mean == winner.mean]
            if not retained:
                raise ValueError(f'{path}: reduction lost the best {model} score')
            chosen = retained[0]
            models[model] = dict(
                score=chosen.mean,
                budget=chosen.budget,
                values=chosen.values,
                source_count=len(rows),
            )
        if width == 1:
            evidence.append(dict(source=path.name, models=models))
        else:
            # Preserve the best of every condition under the same four lists.
            # Keep one entry per outer fold and all ties in its source reports.
            if j % width == 0:
                evidence.append(dict(source=path.name, models={}, conditions={}))
            entry = evidence[-1]
            method = methods[j % width]
            entry['conditions'][method] = models
            for model, result in models.items():
                previous = entry['models'].get(model)
                if previous is None or source.direction * (result['score'] - previous['score']) > 0:
                    entry['models'][model] = dict(result, aug_condition=method)
    if fold_views:
        for entry, views in zip(evidence, fold_views):
            entry.update(views)
    if revision != _revision(paths):
        raise ValueError(f'{dataset}: clean results changed during reduction')
    record = dict(
        dataset=dataset,
        rule=RULE,
        source_key=key,
        lists=lists,
        folds=evidence,
        metric=sources[0].metric,
        grid=grid,
        planned_per_fold=sizes(lists, grid),
    )
    if full_digest:
        record['full_winners_sha256'] = full_digest
    if width > 1:
        record['augmentation'] = methods
        record['planned_per_fold'] = {k: width * v for k, v in record['planned_per_fold'].items()}
    record['id'] = _digest(record)[:16]
    if verify_only:
        return record
    directory.mkdir(exist_ok=True)
    if not target.exists():
        with NamedTemporaryFile('w', dir=directory, delete=False) as tmp:
            json.dump(record, tmp, indent=2, allow_nan=False)
        os.replace(tmp.name, target)
    return record
