"""Verify the production reduced search through the Papers worker without launching a unit."""
import json
import sqlite3
import sys

from experiments import reduced_search, reduction_record as records
from experiments.papers import audit, ledger, plan as P, worker


FOLDS = range(5)
STEP = 'search_pruned'


def _units(row, step):
    stages = [s for s in row['stages'] if s['name'] == step]
    if len(stages) != 1:
        raise ValueError(f"{row['dataset']} needs one {step} step")
    return stages[0]['units']


def _progress(state, settings):
    """No lookup of any database until the last production fold succeeds."""
    if (state['kind'] != 'papers' or settings.get('paper3_smoke')
            or settings.get('worker_smoke') or settings['n_outer_folds'] != len(FOLDS)):
        raise ValueError('Expected a production Papers ledger with 5 outer folds')
    rows = state['rows']
    tasks = {name for name, row in rows.items() if row['kind'] == 'dataset'}
    if tasks != set(P.PAPER2_DATASETS):
        raise ValueError(f'Expected all {len(P.PAPER2_DATASETS)} vector prediction tasks')
    keys = {P.SEARCH_UNIT.format(fold=i) for i in FOLDS}
    done = 0
    for ds in P.PAPER2_DATASETS:
        row = rows[ds]
        units = _units(row, STEP)
        if row['dataset'] != ds or row.get('datasets') or set(units) != keys:
            raise ValueError(f'{ds} needs its own 5 standard pruned search folds')
        done += sum(unit['status'] == 'ok' for unit in units.values())
    return done, len(tasks) * len(keys)


def _sources(settings):
    cache = ledger.search_cache(settings, 'pruned')
    stamps = {}
    identities = set()
    for ds in P.PAPER2_DATASETS:
        for i in FOLDS:
            path = records.source_path(cache, ds, len(FOLDS), i)
            stamp = audit._search_stamp(path)
            if path.is_symlink() or path.parent.is_symlink() or stamp[:2] in identities:
                raise ValueError(f'Expected a separate standard search database for {ds} fold {i}')
            stamps[path] = stamp
            identities.add(stamp[:2])
    return stamps


def _record(ds, request):
    from experiments._shared import FULL_BUDGETS
    from experiments.decided_grid import decided_models
    from kirby.registry import require

    record = records.reduced_record(ds, request, verify_only=True)
    models = list(decided_models(ds))
    grid = record['grid']
    if (record['dataset'] != ds or record['rule'] != records.RULE
            or record['metric'] != require(ds).metric or grid['models'] != models
            or len(set(FULL_BUDGETS)) != 8 or grid['budgets'] != list(FULL_BUDGETS)):
        raise ValueError(f'{ds} has different search settings, models, metric or budgets')
    expected = [records.source_path(request['cache'], ds, len(FOLDS), i).name for i in FOLDS]
    if ([f['source'] for f in record['folds']] != expected
            or any(set(f['models']) != set(models) for f in record['folds'])):
        raise ValueError(f'{ds} needs a best score for every model on every fold')
    return record


def _apply(ds, request, record):
    grid = records.standard_grid(ds)
    ident = reduced_search.reduce_search(grid, ds, request, verify_only=True)
    axes = {field + 's' for field in reduced_search.FIELDS}
    if (ident != record['id'] or {key: grid[key] for key in axes} != record['lists']
            or any(not grid[key] for key in axes)
            or any(grid[key] != record['grid'][key] for key in ('models', 'budgets'))):
        raise ValueError(f'{ds} did not receive the shared lists, models and budgets')


def _worker(root, rows, settings, checked, name, stage, key):
    row = rows[name]
    expected = ledger.reduction_request(settings, row)
    expected['records'] = {ds: checked[ds]['id'] for ds in expected['datasets']}
    argv, env, _ = worker.prepared_command(name, row, stage, key, root, verify_only=True)
    request = json.loads(env['KIRBY_REDUCED_SEARCH'])
    if (request != expected or env['KIRBY_CACHE_DIR'] != expected['cache']
            or env['KIRBY_SEARCH_SPACE'] != 'full' or env['KIRBY_SEARCH_PRUNING'] != 'none'
            or env['KIRBY_TUNE'] != '0' or any(k in env for k in (
                'KIRBY_STANDARD_PRUNED', 'KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_REPS_EXCLUDE'))):
        raise ValueError(f'{name} {stage} {key} has the wrong reduced search settings')
    if row['kind'] == 'cross':
        if argv[argv.index('--datasets') + 1] != ','.join(expected['datasets']):
            raise ValueError(f'{key} has different prediction tasks')
    elif name not in argv:
        raise ValueError(f'{key} has the wrong prediction task for {name}')
    for ds in request['datasets']:
        _apply(ds, request, checked[ds])


def _verify(root, rows, settings):
    requests = {ds: ledger.reduction_request(settings, rows[ds]) for ds in P.PAPER2_DATASETS}
    ds = P.PAPER2_DATASETS[0]
    _, env, _ = worker.prepared_command(ds, rows[ds], STEP, P.SEARCH_UNIT.format(fold=0),
                                        root, verify_only=True)
    if (env.get('KIRBY_STANDARD_PRUNED') != '1' or 'KIRBY_REDUCED_SEARCH' in env
            or env['KIRBY_SEARCH_PRUNING'] != 'calibrated' or env['KIRBY_TUNE'] != '0'
            or env['KIRBY_SEARCH_SPACE'] != 'full' or env['KIRBY_CACHE_DIR'] != requests[ds]['cache']):
        raise ValueError('The standard pruned worker has different search settings')
    stamps = _sources(settings)
    checked = {}
    for ds, request in requests.items():
        for i in FOLDS:
            audit.verify_search_scores(settings, ds, STEP, P.SEARCH_UNIT.format(fold=i))
        checked[ds] = _record(ds, request)
        if ds not in P.PAPER3_DATASETS:
            _apply(ds, request, checked[ds])

    # Every condition on a task uses the same request. Exercise each task,
    # the later folds, a cliff unit when present, and the shared comparison.
    cliff_checked = False
    for ds in P.PAPER3_DATASETS:
        units = _units(rows[ds], 'paper3')
        keys = P.noise_rest_units(ds)
        if not keys or keys[0] not in units or keys[0] not in _units(rows[ds], P.NOISE_REST_STEP):
            raise ValueError(f'{ds} needs a noise unit on both sides of the fold 0 pause')
        _worker(root, rows, settings, checked, ds, 'paper3', keys[0])
        if ds == P.PAPER3_DATASETS[0]:
            _worker(root, rows, settings, checked, ds, P.NOISE_REST_STEP, keys[0])
        if not cliff_checked:
            cliff = next((key for key in P.CLIFF_EXPERIMENTS if key in units), None)
            if cliff:
                _worker(root, rows, settings, checked, ds, 'paper3', cliff)
                cliff_checked = True
    key = 'hybrid_metric_scores'
    name = 'cross:' + key
    row = rows[name]
    if (row['kind'] != 'cross' or row['dataset'] != key or key not in _units(row, 'paper3')
            or row['datasets'] != list(P.COMPARISONS[key])):
        raise ValueError(f'{key} needs the representative prediction tasks')
    _worker(root, rows, settings, checked, name, 'paper3', key)
    if stamps != _sources(settings):
        raise ValueError('Standard search files changed during verification')
    return sum(len(f['models']) for record in checked.values() for f in record['folds'])


def run(root):
    if not root:
        print('Specify a Papers run with --run.', file=sys.stderr)
        return 2
    current = audit.Snapshot(root)
    path = current.root / ledger.SETTINGS_NAME
    try:
        before = audit._stamp(path)
        state = current.load()
        settings = current.settings()
        done, total = _progress(state, settings)
        print(f'{done} of {total} standard pruned search folds are ok.')
        if done != total:
            print('Waiting for all standard pruned folds. No search files were opened.')
            return 1
        winners = _verify(current.root, state['rows'], settings)
        # Other steps may have progressed while the scores were checked.
        if audit._stamp(path) != before or _progress(current.load(), settings) != (done, total):
            raise ValueError('Run settings or standard fold status changed during verification')
    except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError,
            RuntimeError, sqlite3.Error) as exc:
        print(f'Cannot verify the reduced search. {exc}', file=sys.stderr)
        return 1
    print(f'{records.RULE} preserved {winners} best model scores across '
          f'{len(P.PAPER2_DATASETS)} prediction tasks with 8 budgets. '
          'The worker supplied the shared lists for Paper 3 and the hybrid metric comparison.')
    return 0
