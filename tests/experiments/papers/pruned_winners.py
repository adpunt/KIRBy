"""Read the clean pruned training scores of one outer fold, retaining all ties."""
import ast
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile

from experiments.reduced_search import clean_tier
from experiments.reduction_record import source_path, standard_search

from experiments.papers import main_augmentation as aug

MAX_BYTES = 8 * 1024 * 1024
SCHEMA = 'pruned_winners_v2'


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def standard_grid(task):
    from experiments.papers import search_inputs
    return search_inputs.expected_grid(task, 'full')[0]


def _database(settings, task, fold, method='none'):
    from experiments.papers import ledger, plan

    n = settings.get('n_outer_folds')
    if (task not in plan.PAPER2_DATASETS or type(n) is not int or n != 5
            or type(fold) is not int or not 0 <= fold < n):
        raise ValueError('Expected a Papers prediction task and one of 5 outer folds')
    why = ledger.search_settings_hold(settings, 'pruned')
    if why or settings.get('aug_conditions') != ['none']:
        raise ValueError(why or 'Expected the clean pruned search without augmentation')
    if not settings.get('cache_dir'):
        raise ValueError('Missing Papers cache directory')
    if method != 'none' and method not in aug.methods(settings, task):
        raise ValueError(f'Unexpected pruned method {method} for {task}')
    cache = aug.cache(settings, 'pruned', method).absolute()
    path = source_path(cache, task, n, fold)
    if (any(p.is_symlink() for p in (cache, path.parent, path))
            or settings.get('shared_cache') and cache.resolve() == Path(settings['shared_cache']).resolve()):
        raise ValueError(f'Expected a separate pruned search database at {path}')
    return path


def record(settings, task, fold, *, inner_folds=None, verify=False, method='none'):
    """The caller checks completion in the ledger. No other fold enters the comparison."""
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from experiments.papers import audit, full_search_audit as full, search_inputs

    path = _database(settings, task, fold, method)
    expected = None
    if verify:
        # In a resumed search even a high-scoring complete fit might no
        # longer have been selected for evaluation after pruning.
        saved, _ = search_inputs._saved(settings, task, 'pruned', fold, method)
        if not saved:
            raise ValueError(f'Missing original search inputs for {task} fold {fold}')
        report = audit._pruning_path(path, clean_tier(task), saved['condition'], method)
        before, info = audit._checked_pruning_record(report, 'general')
        expected = (info.get('configs_after'), info.get('survivors_sha256'),
                    info.get('undefined_spearman', 0), info.get('undefined_sha256'))
    result = record_from_path(path, task, fold, settings['n_outer_folds'], full._representations(task),
                              inner_folds=inner_folds, verify=verify, method=method,
                              expected=expected)
    if verify and before != audit._stamp(report):
        raise ValueError('Pruning record changed during verification')
    return result


def record_from_path(path, task, fold, n, names, *, inner_folds, verify, method='none', expected=None):
    from experiments.papers import audit, full_search_audit as full
    from kirby.registry import require

    revision = audit._search_stamp(path)
    grid = standard_grid(task)
    if len(set(grid['budgets'])) != 8 or grid['aug_conditions'] != ['none']:
        raise ValueError('Expected the full clean grid with 8 budgets')
    spec = require(task)
    info = dict(task=task, fold=fold, n_outer_folds=n, metric=spec.metric,
                lower_is_better=spec.lower_is_better)
    try:
        read = _read.__wrapped__ if verify else _read
        summary, scored, selection = read(path, revision, _json(info), _json(grid),
                                          _json(aug.constants(task, method)), tuple(names))
    except (sqlite3.Error, SyntaxError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Cannot verify pruned search at {path}. {exc}') from exc
    if audit._search_stamp(path) != revision:
        raise ValueError('Pruned search changed during verification')
    if expected is not None and expected != selection:
        raise ValueError(f'general search configurations disagree with the pruning record at {path}')
    if inner_folds is not None and inner_folds != scored:
        raise ValueError('Pruned search used a different number of inner folds')
    return json.loads(summary)


@lru_cache(maxsize=256)
def _read(path, revision, info_json, grid_json, constants_json, names):
    """Cache just the verified report, keyed by file revision and current settings."""
    from experiments.papers import full_search_audit as full

    info, grid, constants = map(json.loads, (info_json, grid_json, constants_json))
    task, metric = info['task'], info['metric']
    source = standard_search(path, task, grid, verify_only=True, method=constants['aug_strategy'])
    identity = source.identity
    reps = ast.literal_eval(identity['rep_pool'])
    widths = dict(reps)
    if (not names or len(reps) != len(widths) or set(widths) != set(names)
            or any(type(w) is not int or w < 1 for w in widths.values())
            or not identity['labels_hash'].isdigit()
            or identity['groups_hash'] and not identity['groups_hash'].isdigit()):
        raise ValueError(f'Invalid representations, labels or groups in {path}')
    info.update(widths=widths, labels_hash=identity['labels_hash'], groups_hash=identity['groups_hash'])
    tier = clean_tier(task)
    digest = hashlib.sha256(_json([info, tier, identity, constants, grid, 'calibrated']).encode())
    best = min if info['lower_is_better'] else max
    models = {model: dict(budgets={}) for model in grid['models']}
    keys = []
    # Read the stored mean used by KIRBy. standard_search recomputes means with
    # fmean, which can differ in the last bit. Never unpickle a blueprint.
    query = f"""SELECT {','.join(constants)}, model, budget, metric, ranking_metric,
                       allocation_method, importance_method, internal_evaluator, rep_count,
                       score_mean, score_std, fold_scores_json, n_features, metrics_json, length(blueprint) AS has_blueprint
                FROM results WHERE tier=? AND objective='predictive'
                    AND aug_strategy=? AND rep_subset='all' AND tune=''
                ORDER BY model, budget, allocation_method, importance_method, internal_evaluator, rep_count"""
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        for r in db.execute(query, (tier, constants['aug_strategy'])):
            model, budget, score = r['model'], r['budget'], r['score_mean']
            if model not in models or any(r[k] != v for k, v in constants.items()):
                raise ValueError(f'Unexpected model or search settings in {path}')
            full._scores(r, metric)
            keys.append(('all', r['allocation_method'], budget, r['importance_method'], model,
                         r['internal_evaluator'], r['rep_count']))
            count = int(r['rep_count']) if r['rep_count'] else None
            if count is not None and count >= len(widths):
                raise ValueError(f'Invalid representation count in {path}')
            choice = dict(allocation_method=r['allocation_method'], importance_method=r['importance_method'],
                          internal_evaluator=r['internal_evaluator'], rep_count=count)
            digest.update(_json([model, budget, choice, score, json.loads(r['fold_scores_json'])]).encode())
            budgets = models[model]['budgets']
            previous = budgets.get(budget)
            if previous and best(previous['score'], score) != score:
                continue
            if not previous or score != previous['score']:
                budgets[budget] = dict(score=score, winners=[])
            budgets[budget]['winners'].append(choice)
        from experiments.papers import audit
        expected = dict(constants, labels_hash=identity['labels_hash'], groups_hash=identity['groups_hash'],
                        rep_pool=identity['rep_pool'])
        early, late, records = audit._pruned_undefined(
            db, tier, 'predictive', metric, expected, grid, widths, set(keys), len(source.scores[0].folds))
        if records:
            info['undefined_spearman'] = {
                constants['aug_strategy']: dict(pruning=len(early), all=len(late))}
            digest.update(_json(sorted(records.items())).encode())
            keys.extend(late)
    for entry in models.values():
        budgets = entry['budgets']
        if set(budgets) != set(map(str, grid['budgets'])):
            raise ValueError(f'Unexpected feature budgets in {path}')
        entry['score'] = best(b['score'] for b in budgets.values())
        entry['top_budgets'] = sorted(int(k) for k, b in budgets.items() if b['score'] == entry['score'])
    from kirby.find_best_hybrid import _pruned_keys_sha256
    summary = _json(dict(info, source_sha256=digest.hexdigest(), models=models))
    selection = (len(keys), _pruned_keys_sha256(keys), len(early),
                 _pruned_keys_sha256(early) if early else None)
    return summary, len(source.scores[0].folds), selection


def _file(root, task, fold, method='none'):
    suffix = '' if method == 'none' else '__' + method
    path = Path(root) / 'pruned_winners' / f'{task}__f{fold}{suffix}.json'
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError(f'Linked pruned search report at {path}')
    return path


def _check(source, settings, task, fold, method='none'):
    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from experiments.papers import full_search_audit as full, plan, search_inputs, sweep_selection
    from kirby import _ranking
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS
    from kirby.registry import require

    if not plan.models_recorded(task):
        raise ValueError(f'Missing registered models for {task}')
    spec = require(task)
    grid, distance = search_inputs.expected_grid(task, 'full')
    identity = dict(task=task, fold=fold, n_outer_folds=5, metric=spec.metric)
    if (len(set(grid['budgets'])) != 8 or grid['aug_conditions'] != ['none']
            or set(source['models']) != set(grid['models'])
            or source['lower_is_better'] is not spec.lower_is_better
            or any(source[k] != v for k, v in identity.items())):
        raise ValueError('Different pruned prediction task, models, budgets or metric')
    if 'undefined_spearman' in source:
        counts = source['undefined_spearman']
        if (spec.metric != 'spearman' or not isinstance(counts, dict) or set(counts) != {method}
                or not isinstance(counts[method], dict) or set(counts[method]) != {'pruning', 'all'}
                or any(type(n) is not int or n < 0 for n in counts[method].values())
                or not sum(counts[method].values())):
            raise ValueError('Invalid counts of undefined Spearman configurations')
    widths, details = source['widths'], source['input_record']
    aug.check_inputs(details, task, method)
    grid, distance = aug.grid_for(grid, method), aug.grid_for(distance, method)
    expected = dict(identity, seed=42, space='full', pruning='calibrated', excluded=[],
                    condition=clean_tier(task).partition('__cond-')[2] or None,
                    general=grid, distance=distance, widths=widths,
                    labels_hash=source['labels_hash'], groups_hash=source['groups_hash'],
                    **_ranking.identity(spec.metric))
    views = details['views_sha256']
    search_inputs.check_view_order_and_distance(details, widths, f'{task} pruned fold {fold}')
    expected.update(sweep_selection.search_identity(
        settings, task, details['view_order'], details.get('augmentation'), ()))
    hashes = [details[k + '_sha256'] for k in ('train', 'heldout', 'labels', 'groups', 'inner_splits')]
    if (set(details).difference({'training_views', 'augmentation'}) != set(expected) | {'inner_folds', 'views_sha256', 'train_sha256',
                                       'view_order', 'distance_metric', 'inner_splits_sha256',
                                       'heldout_sha256', 'labels_sha256', 'groups_sha256'}
            or _json({k: details[k] for k in expected}) != _json(expected)
            or type(details['inner_folds']) is not int or not 2 <= details['inner_folds'] <= DEFAULT_N_FOLDS
            or set(views) != set(widths) or set(widths) != set(full._representations(task))
            or any(type(w) is not int or w <= 0 for w in widths.values())
            or any(not re.fullmatch('[0-9a-f]{64}', h)
                   for h in [source['source_sha256'], *hashes, *views.values()])):
        raise ValueError('Missing or different pruned search inputs')
    choose = min if spec.lower_is_better else max
    for model, data in source['models'].items():
        budgets = data['budgets']
        if set(budgets) != set(map(str, grid['budgets'])):
            raise ValueError(f'Missing feature budgets for {model}')
        for b in budgets.values():
            if type(b['score']) not in (int, float) or not math.isfinite(b['score']) or not b['winners']:
                raise ValueError(f'Invalid winning score or settings for {model}')
            for w in b['winners']:
                if (w['allocation_method'] not in grid['allocation_methods']
                        or w['importance_method'] not in grid['importance_methods']
                        or w['internal_evaluator'] not in [model, *grid['internal_evaluators']]
                        or w['rep_count'] not in grid['rep_counts']
                        or w['rep_count'] is not None and w['rep_count'] >= len(widths)):
                    raise ValueError(f'Unexpected winning settings for {model}')
        score = choose(b['score'] for b in budgets.values())
        top = sorted(int(k) for k, b in budgets.items() if b['score'] == score)
        if data['score'] != score or data['top_budgets'] != top:
            raise ValueError(f'Inconsistent winning budgets for {model}')


def _envelope(db, revision, pruning, source):
    # Device numbers can differ between hosts mounting the same shared volume.
    return dict(schema=SCHEMA, database=str(db), revision=list(revision[1:]),
                pruning=list(map(list, pruning)), source=source)


def _prepare(settings, task, fold, input_record, *, method, verify):
    """Build the exact report in memory so a recovery preview never publishes a file."""
    from experiments.papers import audit, search_inputs

    db = _database(settings, task, fold, method)
    revision = audit._search_stamp(db)
    pruning = audit.pruning_revisions(db, task, method)
    try:
        details = json.loads(_json(input_record))
        source = record(settings, task, fold, method=method, inner_folds=details['inner_folds'],
                        verify=verify)
        source['input_record'] = details
        _check(source, settings, task, fold, method)
        saved, _ = search_inputs._saved(settings, task, 'pruned', fold, method)
        if saved != details:
            raise ValueError('The pruned scores and pre-fit inputs differ')
        audit.verify_search_scores(settings, task, 'search_pruned', aug.key(fold, method))
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f'Invalid pruned search inputs. {exc}') from exc
    report = _envelope(db, revision, pruning, source)
    report['sha256'] = hashlib.sha256(_json(report).encode()).hexdigest()
    raw = _json(report).encode()
    if len(raw) > MAX_BYTES:
        raise ValueError('Pruned search report exceeds the size limit')
    return source, raw, db, revision, pruning


def _publish(path, task, method, raw, db, revision, pruning, *, exclusive=False):
    from experiments.papers import audit

    def unchanged():
        if audit._search_stamp(db) != revision or audit.pruning_revisions(db, task, method) != pruning:
            raise ValueError('Pruned search changed before saving')

    path.parent.mkdir(exist_ok=True)
    if exclusive:
        # During recovery the ledger lock protects status. The filesystem must
        # also refuse to replace a competing report, even on volumes without links.
        unchanged()
        with path.open('xb') as report:
            report.write(raw)
        unchanged()
        return
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(raw)
        unchanged()
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save(root, settings, task, fold, input_record, *, method='none'):
    """Publish only after validating the actual inputs against the finished fold."""
    path = _file(root, task, fold, method)
    source, raw, db, revision, pruning = _prepare(
        settings, task, fold, input_record, method=method, verify=False)
    _publish(path, task, method, raw, db, revision, pruning)
    return source


def load(root, settings, task, fold, *, verify=False, method=None):
    """Read a bounded summary. Only explicit verification reads the score database."""
    from experiments.papers import audit

    if method is None:
        return aug.combine({m: load(root, settings, task, fold, verify=verify, method=m)
                            for m in aug.methods(settings, task)})
    db = _database(settings, task, fold, method)
    path = _file(root, task, fold, method)
    stamp = audit._stamp(path)
    revision = audit._search_stamp(db)
    pruning = audit.pruning_revisions(db, task, method)
    if stamp[2] > MAX_BYTES or not path.is_file():
        raise ValueError(f'Invalid pruned search report size or file at {path}')
    with path.open('rb') as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) != stamp[2]:
        raise ValueError('Pruned search report changed while reading')
    try:
        report = json.loads(raw)
        digest = report.pop('sha256')
        source = report['source']
        if (report != _envelope(db, revision, pruning, source)
                or digest != hashlib.sha256(_json(report).encode()).hexdigest()):
            raise ValueError(f'Changed pruned search or report at {path}')
        _check(source, settings, task, fold, method)
        if verify:
            details = source['input_record']
            actual = record(settings, task, fold, method=method, inner_folds=details['inner_folds'], verify=True)
            if dict(actual, input_record=details) != source:
                raise ValueError('Saved winners differ from the pruned scores')
    except (KeyError, AttributeError, TypeError, RecursionError) as exc:
        raise ValueError(f'Invalid pruned search report at {path}. {exc}') from exc
    if (stamp != audit._stamp(path) or revision != audit._search_stamp(db)
            or pruning != audit.pruning_revisions(db, task, method)):
        raise ValueError('Pruned search or report changed during verification')
    return source


def bound_inputs(root, settings, task, fold, *, method=None):
    """Compare the stored pre-fit inputs with the completed report without reading scores."""
    from experiments.papers import audit, plan, search_inputs
    from kirby.find_best_hybrid import _distance_identity_token

    if method is None:
        methods = aug.methods(settings, task)
        checked = [bound_inputs(root, settings, task, fold, method=m) for m in methods]
        if len(checked) > 1:
            load(root, settings, task, fold)
            return _json(checked)
        return checked[0]
    db, inputs = search_inputs._paths(settings, task, 'pruned', fold, method)
    report = _file(root, task, fold, method)
    if not plan.models_recorded(task):
        raise ValueError(f'Missing registered models for {task}')
    relevant = {k: settings.get(k) for k in ('cache_dir', 'shared_cache', 'n_outer_folds',
                                              'aug_conditions', 'searches')}
    if task in settings.get('model_sweep', {}) and not (settings.get('worker_smoke') or settings.get('paper3_smoke')):
        relevant['model_sweep'] = {task: {'selection': settings['model_sweep'][task].get('selection')}}
    return _bound(Path(root), _json(relevant), task, fold, plan._GRID_SEEN['mtime'],
                  audit._search_stamp(db), audit._stamp(inputs), audit._stamp(report),
                  audit.pruning_revisions(db, task, method), _distance_identity_token(), method)


@lru_cache(maxsize=256)
def _bound(root, saved, task, fold, grid_stamp, db_stamp, input_stamp, report_stamp, pruning, distance, method):
    """Keep only a fingerprint per verified revision. Any changed file invalidates the check."""
    from experiments.papers import search_inputs

    settings = json.loads(saved)
    source = load(root, settings, task, fold, method=method)
    details, _ = search_inputs._saved(settings, task, 'pruned', fold, method)
    if not details or source['input_record'] != details:
        raise ValueError(f'{task} fold {fold} has different inputs from the pruned winners')
    keys = ['labels_sha256', 'groups_sha256', 'views_sha256', 'view_order', 'distance_metric']
    if 'sweep_selection' in details:
        keys.append('sweep_selection')
    if method != 'none':
        keys.append('augmentation')
    return _json([details[key] for key in keys])
