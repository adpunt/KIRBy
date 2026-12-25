"""Verify the production reduced search through the Papers worker without launching a unit."""
import json
import sqlite3
import sys

from experiments import reduced_search, reduction_record as records
from experiments.papers import (additional_search, audit, ledger, main_augmentation as aug, plan as P,
                                pruned_winners, search_inputs, worker)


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
    done = total = 0
    for ds in P.PAPER2_DATASETS:
        keys = set(aug.keys(settings, ds, FOLDS))
        total += len(keys)
        row = rows[ds]
        units = _units(row, STEP)
        if row['dataset'] != ds or row.get('datasets') or set(units) != keys:
            raise ValueError(f'{ds} needs its own 5 standard pruned search folds')
        done += sum(unit['status'] == 'ok' for unit in units.values())
    return done, total


def _sources(root, settings, tasks=None):
    stamps = {}
    identities = set()
    for ds in (P.PAPER2_DATASETS if tasks is None else tasks):
        for key in aug.keys(settings, ds, FOLDS):
            i, method = aug.parse(settings, ds, STEP, key)
            path = records.source_path(aug.cache(settings, 'pruned', method), ds, len(FOLDS), i)
            stamp = audit._search_stamp(path)
            if path.is_symlink() or path.parent.is_symlink() or stamp[:2] in identities:
                raise ValueError(f'Expected a separate standard search database for {ds} fold {i}')
            stamps[path] = stamp
            identities.add(stamp[:2])
            for report in (pruned_winners._file(root, ds, i, method),
                           search_inputs._paths(settings, ds, 'pruned', i, method)[1]):
                stamps[report] = audit._stamp(report)
    return stamps


def _winners(root, settings, ds):
    """Verify the posted winners against both the database and the pre-fit input record."""
    common = None
    for fold in FOLDS:
        for key in aug.keys(settings, ds, [fold]):
            audit.verify_search_scores(settings, ds, STEP, key)
        source = pruned_winners.load(root, settings, ds, fold, verify=True)
        fingerprint = pruned_winners.bound_inputs(root, settings, ds, fold)
        if common is not None and fingerprint != common:
            raise ValueError(f'{ds} changed labels, groups or representations between folds')
        common = fingerprint
        yield source['models']


def _winner_retained(model, selected, lists):
    """Check exact stored winners even if the replay's arithmetic mean rounds differently."""
    for budget in selected['top_budgets']:
        for choice in selected['budgets'][str(budget)]['winners']:
            if choice['internal_evaluator'] == 'match':
                choice = dict(choice, internal_evaluator=model)
            values = tuple(choice[k] for k in reduced_search.FIELDS)
            if reduced_search.Score(model, budget, values, selected['score'], (), None).inside(lists):
                return True
    return False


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


def _worker(root, rows, settings, checked, name, stage, key, mode=additional_search.REDUCED):
    row = rows[name]
    if additional_search.mode(stage, key, row['dataset']) != mode:
        raise ValueError(f'{name} {stage} {key} uses the wrong search')
    expected = ledger.reduction_request(settings, row, paper3=stage in ('paper3', P.NOISE_REST_STEP))
    if expected.get('use_full_winners'):
        direct = {ds: _record(ds, expected) for ds in expected['datasets']}
        for ds, record in direct.items():
            if (not record.get('full_winners_sha256') or record['lists'] != checked[ds]['lists']
                    or record['folds'] != checked[ds]['folds']):
                raise ValueError(f'{ds}: the full search changed the reduced lists or pruned scores')
        checked = direct
    expected['records'] = {ds: checked[ds]['id'] for ds in expected['datasets']}
    argv, env, _ = worker.prepared_command(name, row, stage, key, root, verify_only=True)
    # A mixed experiment must still read the calibrated search outside reduced().
    pruning = 'calibrated' if mode == additional_search.EXTRA else 'none'
    modes = {additional_search.REDUCED, additional_search.EXTRA}
    request = json.loads(env.get(mode, '{}'))
    if (modes.intersection(env) != {mode} or request != expected
            or env['KIRBY_CACHE_DIR'] != expected['cache'] or env['KIRBY_SEARCH_AUG'] != 'none'
            or env['KIRBY_SEARCH_SPACE'] != 'full' or env['KIRBY_SEARCH_PRUNING'] != pruning
            or env.get('KIRBY_RESULT_DB') != '1' or env.get('KIRBY_PAPERS_CLEAN_READ') != '1'
            or env['KIRBY_TUNE'] != '0' or any(k in env for k in (
                'KIRBY_STANDARD_PRUNED', 'KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_REPS_EXCLUDE'))):
        raise ValueError(f'{name} {stage} {key} has the wrong reduced search settings')
    if row['kind'] == 'cross':
        if argv[argv.index('--datasets') + 1] != ','.join(expected['datasets']):
            raise ValueError(f'{key} has different prediction tasks')
        if key in P.METRIC_UNITS:
            result = P.result_file(root, stage, name, key)
            if argv[argv.index('--output-dir') + 1] != str(result.parent):
                raise ValueError(f'{key} has the wrong output directory')
            base = P.result_file(root, stage, f'cross:{P.METRICS}', P.METRICS)
            if key == P.METRICS:
                if '--scores-only' not in argv or '--recovery-from' in argv:
                    raise ValueError('The main comparison must run independently of cleanup')
            elif ('--scores-only' in argv or '--recovery-from' not in argv
                  or argv[argv.index('--recovery-from') + 1] != str(base)):
                raise ValueError('Recovery must read the original comparison scores')
    elif name not in argv:
        raise ValueError(f'{key} has the wrong prediction task for {name}')
    for ds in request['datasets']:
        _apply(ds, request, checked[ds])


def _additional(root, rows, settings, checked):
    """Exercise each distinct command once. Avoid repeated ledger reads for identical routes."""
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS

    seen = set()
    for ds in P.PAPER2_DATASETS:
        special = ds in MOLECULE_MEAN_SEARCH_DATASETS
        for paper in ((2, 3) if ds in P.PAPER3_DATASETS else (2,)):
            stage = f'paper{paper}'
            units = _units(rows[ds], stage)
            keys = (P.PAPER3_EXPERIMENTS['similarity'] if paper == 3 else
                    (key for key, _ in P.paper_units(2, ds, len(FOLDS))))
            for key in keys:
                mode = additional_search.mode(stage, key, ds)
                if mode is None:
                    continue
                if key not in units:
                    raise ValueError(f'{ds} is missing {stage} {key}')
                route = stage, 'meta' if P.META_UNIT_RE.fullmatch(key) else key, mode, special
                if route not in seen:
                    _worker(root, rows, settings, checked, ds, stage, key, mode)
                    seen.add(route)
    if not all(any(r[0] == stage and r[2] == mode for r in seen)
               for stage, mode in [('paper2', additional_search.REDUCED),
                                   ('paper2', additional_search.EXTRA),
                                   ('paper3', additional_search.EXTRA)]):
        raise ValueError('Missing direct or mixed reduced search commands for Papers 2 and 3')


def _check_scores(root, settings, ds, request):
    winners = list(_winners(root, settings, ds))
    record = _record(ds, request)
    for fold, models in enumerate(winners):
        for model, selected in models.items():
            if not _winner_retained(model, selected, record['lists']):
                raise ValueError(f'{ds} fold {fold} lost the stored best score for {model}')
    return record


def _noise_command(ds, record):
    """Separate the additional N43 fit from the shared retention check."""
    from experiments.papers import n43_search

    keys = P.noise_rest_units(ds)
    extra = next((key for key in keys if n43_search.required(ds, 'paper3', key)), None)
    if extra:
        try:
            n43_search.check(ds, record)
        except reduced_search.EmptySelection as exc:
            print(f'N43 waiting | {ds} | extra DNN search | {exc}')
            other = next((key for key in keys if not key.startswith('n43__')), None)
            if not other:
                raise ValueError(f'{ds} has no other noise calculation to check') from exc
            return other
    return keys[0]


def verify_task(root, ds):
    """Verify one task's five folds and its direct and additional Paper 3 searches."""
    current = audit.Snapshot(root)
    try:
        path = current.root / ledger.SETTINGS_NAME
        before = audit._stamp(path)
        settings = current.settings()
        state = current.load()
        row = state['rows'][ds]
        if (state['kind'] != 'papers' or ds not in P.PAPER3_DATASETS
                or row['kind'] != 'dataset' or row['dataset'] != ds or row.get('datasets')
                or settings.get('worker_smoke') or settings.get('paper3_smoke')
                or settings['n_outer_folds'] != 5 or settings['aug_conditions'] != ['none']):
            raise ValueError('Expected a production Paper 3 prediction task')
        request = ledger.reduction_request(settings, row)
        units = _units(row, STEP)
        if set(units) != set(aug.keys(settings, ds, FOLDS)):
            raise ValueError('Expected five standard pruned folds')
        done = sum(u['status'] == 'ok' for u in units.values())
        if done != len(units):
            title = 'folds' if len(units) == 5 else 'searches across five folds'
            print(f'{ds} | {done} of {len(units)} standard pruned {title} complete. No scores opened.')
            return 1
        stamps = _sources(current.root, settings, [ds])
        record = _check_scores(current.root, settings, ds, request)
        checks = _units(row, 'paper3')
        for key in (_noise_command(ds, record), 's08'):
            mode = additional_search.mode('paper3', key, ds)
            if key not in checks or not mode:
                raise ValueError(f'Missing Paper 3 reduced search for {key}')
            _worker(current.root, state['rows'], settings, {ds: record}, ds, 'paper3', key, mode)
        if (before != audit._stamp(path) or stamps != _sources(current.root, settings, [ds])
                or _units(current.load()['rows'][ds], STEP) != units):
            raise ValueError('Inputs or completed folds changed during verification')
    except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError,
            RuntimeError, sqlite3.Error) as exc:
        print(f'Cannot verify {ds}. {exc}', file=sys.stderr)
        return 1
    print(f"{ds} | verified 5 pruned folds, {len(record['grid']['models'])} models, "
          f"8 budgets. Reduced search {record['id']} retained every best model score.")
    return 0


def _verify(root, rows, settings):
    requests = {ds: ledger.reduction_request(settings, rows[ds]) for ds in P.PAPER2_DATASETS}
    ds = P.PAPER2_DATASETS[0]
    _, env, _ = worker.prepared_command(ds, rows[ds], STEP, P.SEARCH_UNIT.format(fold=0),
                                        root, verify_only=True)
    if (env.get('KIRBY_STANDARD_PRUNED') != '1'
            or env.get('KIRBY_RESULT_DB') != '1' or env.get('KIRBY_SEARCH_AUG') != 'none'
            or 'KIRBY_PAPERS_CLEAN_READ' in env
            or {additional_search.REDUCED, additional_search.EXTRA}.intersection(env)
            or env['KIRBY_SEARCH_PRUNING'] != 'calibrated' or env['KIRBY_TUNE'] != '0'
            or env['KIRBY_SEARCH_SPACE'] != 'full' or env['KIRBY_CACHE_DIR'] != requests[ds]['cache']):
        raise ValueError('The standard pruned worker has different search settings')
    stamps = _sources(root, settings)
    checked = {}
    for ds, request in requests.items():
        checked[ds] = _check_scores(root, settings, ds, request)
        if ds not in P.PAPER3_DATASETS:
            _apply(ds, request, checked[ds])

    _additional(root, rows, settings, checked)
    # Every condition on a task uses the same request. Exercise each task,
    # the later folds, a cliff unit when present, and the shared comparison.
    cliff_checked = False
    for ds in P.PAPER3_DATASETS:
        units = _units(rows[ds], 'paper3')
        keys = P.noise_rest_units(ds)
        if not keys or keys[0] not in units or keys[0] not in _units(rows[ds], P.NOISE_REST_STEP):
            raise ValueError(f'{ds} needs a noise unit on both sides of the fold 0 pause')
        sample = _noise_command(ds, checked[ds])
        if sample not in units or sample not in _units(rows[ds], P.NOISE_REST_STEP):
            raise ValueError(f'{ds} is missing {sample} in the noise experiments')
        _worker(root, rows, settings, checked, ds, 'paper3', sample)
        if ds == P.PAPER3_DATASETS[0]:
            _worker(root, rows, settings, checked, ds, P.NOISE_REST_STEP, sample)
        if not cliff_checked:
            cliff = next((key for key in P.CLIFF_EXPERIMENTS if key in units), None)
            if cliff:
                _worker(root, rows, settings, checked, ds, 'paper3', cliff)
                cliff_checked = True
    for key in P.METRIC_UNITS:
        name = 'cross:' + key
        row = rows.get(name)
        if (not row or row['kind'] != 'cross' or row['dataset'] != key or key not in _units(row, 'paper3')
                or row['datasets'] != list(P.COMPARISONS[key])):
            raise ValueError(f'{key} needs the representative prediction tasks. Check extend --all --dry-run.')
        _worker(root, rows, settings, checked, name, 'paper3', key)
    if stamps != _sources(root, settings):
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
        label = 'search folds' if total == 5 * len(P.PAPER2_DATASETS) else 'searches across all conditions'
        print(f'{done} of {total} standard pruned {label} are ok.')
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
          'This verifies the shared lists. Any additional N43 searches waiting are listed separately.')
    return 0
