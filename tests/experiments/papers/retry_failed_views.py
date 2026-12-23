"""Review the hERG blocking and QM9 failures before private builds. Keep old files and attempts."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.orchestrate import runner
from experiments.papers import check_herg_order, ledger, plan, qm9_structures, resources
from experiments.papers import representation_cache as views
from experiments.papers.check_antibody_views import _check_run


QM9_TASKS = ('qm9', 'qm9_mu', 'qm9_alpha')


def _failed(current, task, message):
    row = current.state['rows'].get(task)
    if (not row or row['kind'] != 'dataset' or row['dataset'] != task or row.get('claim')
            or row.get('cut') or task not in plan.PAPER2_DATASETS):
        raise ValueError(f'Expected an unclaimed prediction task for {task}')
    for step in row['stages']:
        if step['name'] != 'reps' and any(
                u['status'] != 'pending' or u['attempts'] for u in step['units'].values()):
            raise ValueError(f'Work after the view build has already started for {task}')
    step = current.stage_of(row, 'reps')
    if (not step or step['status'] != 'done_with_failures' or set(step['units']) != {'reps'}):
        raise ValueError(f'Expected a closed failed view build for {task}')
    unit = step['units']['reps']
    path = runner.log_path(current.root, task, 'reps', 'reps')
    if (unit['status'] != 'failed' or type(unit['attempts']) is not int
            or not 0 < unit['attempts'] < ledger.L_mod.MAX_ATTEMPTS_STALE
            or not unit.get('ended') or not unit.get('job') or not unit.get('rc')
            or unit.get('log') != str(path) or path.parent.is_symlink() or path.is_symlink()
            or not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError(f'Check the original failure, attempts and log for {task}')
    stamp = views._stamp(path)
    with path.open('rb') as stream:
        stream.seek(max(0, stamp[2] - 32768))
        last = stream.read().decode(errors='replace')
    # Each attempt appends a timestamped command before its own output.
    last = re.split(r'(?m)^=== \d{4}-\d\d-\d\d ', last)[-1]
    if message not in last or views._stamp(path) != stamp:
        raise ValueError(f'Check the latest failure in {path}')
    # Device numbers can differ between ARC nodes on the same mount.
    return dict(step=deepcopy(step), log=stamp[1:])


def _settings(current):
    # The December run can predate the separate, closed reduced comparison.
    # Recovering the failed views must not extend or edit its search settings.
    settings = _check_run(current, view_retry=True)
    if (current.root.name == 'run_2026_11_03' or settings.get('worker_smoke')
            or current.events.is_symlink() or current.md.is_symlink()):
        raise ValueError('Use the new production ledger')
    ledger.check_extension_caches(settings)
    return settings


def _herg_snapshot(current):
    settings = _settings(current)
    folder = Path(settings['cache_dir']) / 'rep_cache' / 'herg'
    failed = _failed(current, 'herg', f'The original sample order at {folder} differs from the current samples')
    _unused(current, settings, 'herg')
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f'Expected private view directory {folder}')
    records = {}
    for path in sorted(folder.iterdir()):
        if path.name in ('_identity.json', '_linked_views.json'):
            if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError(f'Expected a private record at {path}')
        else:
            expected = Path(settings['shared_cache']) / 'rep_cache' / 'herg' / path.name
            if (path.suffix != '.npy' or not path.is_symlink() or Path(os.readlink(path)) != expected
                    or not expected.is_file()):
                raise ValueError(f'Stop before moving any private arrays or unexpected files at {path}')
            views.check_original_link(path)
        records[path.name] = views._source_record(path)
    if '_identity.json' not in records or '_linked_views.json' not in records or len(records) < 3:
        raise ValueError(f'Expected the original linked views at {folder}')
    return dict(root=str(current.root), settings=settings, failed=failed, records=records)


def _pending(current, task):
    step = current.stage_of(current.row(task), 'reps')
    unit = step['units']['reps']
    previous = unit.pop('previous_failures', [])
    history = previous + [deepcopy(unit)]
    attempts = unit['attempts']
    unit.clear()
    unit.update(plan.OP._unit(), attempts=attempts, previous_failures=history)
    step.update(status='pending', started=None, ended=None, seconds=None)


def _unused(current, settings, task):
    """Reject files which could otherwise be discovered as finished after the retry."""
    from experiments.reduction_record import source_path

    def absent(path):
        if path.is_symlink() or path.exists():
            raise ValueError(f'Check existing {task} work at {path} before retrying')

    absent(resources.order_check_path(settings, task))
    for name in ('cache_pretraining_searches', 'cache_full_check', 'cache_reduced_check'):
        absent(current.root / name / task)
    for stage in current.row(task)['stages']:
        if stage['name'] in plan.RESULT_STEPS:
            for unit in stage['units']:
                path = plan.result_file(current.root, stage['name'], task, unit)
                if path:
                    absent(path)
    for search in plan.SEARCHES:
        base = Path(ledger.search_cache(settings, search))
        for fold in range(settings['n_outer_folds']):
            db = source_path(base, task, settings['n_outer_folds'], fold)
            absent(db)
            absent(base / 'papers_inputs' / (db.stem + '.json'))


def _qm9_snapshot(current):
    settings = _settings(current)
    failed = {task: _failed(current, task, 'SELFormer SELFIES conversion failed at molecule index 762.')
              for task in QM9_TASKS}
    for task in QM9_TASKS:
        _unused(current, settings, task)
    cache = Path(settings['cache_dir'])
    folder = cache / 'rep_cache' / 'qm9'
    shared = Path(settings['shared_cache']) / 'rep_cache' / 'qm9'
    if folder.is_symlink() or not (folder / 'selformer.npy').is_symlink():
        raise ValueError('Check the original QM9 folder and linked SELFormer file')
    order = views._stored_order(folder)
    if views._stored_order(shared) != order:
        raise ValueError('The original and linked QM9 sample records differ')
    # Earlier attempts can have published private matrices before reaching SELFormer.
    # Preserve the whole folder, including the records for those matrices.
    records = {}
    for path in sorted(folder.iterdir()):
        if path.is_symlink():
            expected = shared / path.name
            if path.suffix != '.npy' or Path(os.readlink(path)) != expected or not expected.is_file():
                raise ValueError(f'Unexpected QM9 link at {path}')
            views.check_original_link(path)
        elif not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f'Expected a private QM9 file at {path}')
        elif path.suffix == '.npy':
            views._check_private(path, views._stamp(path), order)
        elif path.name.endswith('.build.json'):
            array = folder / (path.name.removesuffix('.build.json') + '.npy')
            if not array.is_file() or array.is_symlink():
                raise ValueError(f'Missing private QM9 array for {path}')
        elif path.name not in ('_identity.json', '_linked_views.json', '.build.lock'):
            raise ValueError(f'Unexpected QM9 file at {path}')
        records[path.name] = views._source_record(path)
    # The expensive structure check runs outside the lock. Verify the same
    # processed data, index lists and reference again inside the lock.
    paths = [qm9_structures.REFERENCE, cache / 'valid_qm9_indices.pth',
             Path(__file__).resolve().parents[3] / 'data/valid_qm9_indices.pth',
             *sorted((cache / 'QM9/processed').glob('*.pt'))]
    return dict(root=str(current.root), settings=settings, failed=failed,
                order=order, records=records, sources=[views._source_record(p) for p in paths])


def _review(current, snapshot, inputs, apply, path, tasks, verify):
    token = hashlib.sha256(json.dumps([snapshot, inputs], sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(snapshot['settings']['cache_dir'])
    archive = cache / f'{tasks[0]}_before_rebuild_{token}'
    print(', '.join(tasks), '|', json.dumps(inputs, sort_keys=True))
    print(f'Original {path.name} to keep at {archive}')
    if apply is None:
        print(f'Preview only | {token} | no files changed')
        return token
    if apply != token:
        raise ValueError('The inputs or failed build differ from the reviewed preview')
    if tasks == QM9_TASKS:
        views.molecular_input('qm9', 'selformer')
    else:
        views.molecular_input('herg', 'molclr')
    with current.locked(write=False):
        if not verify() or archive.is_symlink() or archive.exists():
            raise ValueError('Changed view files, source or ledger. Check the preview again.')
        for task in tasks:
            _pending(current, task)
        markers = []
        try:
            if tasks == QM9_TASKS:
                for task in tasks:
                    marker = resources.order_check_path(snapshot['settings'], task)
                    with marker.open('xb') as stream:
                        markers.append(marker)
                        stream.write(resources.qm9_build_record(task))
            path.rename(archive)
        except Exception:
            for marker in markers:
                marker.unlink()
            raise
        try:
            current.save()
        except Exception:
            archive.rename(path)
            for marker in markers:
                marker.unlink()
            raise
        for task in tasks:
            current.event(what='retry_views', row=task, previous=str(archive), inputs=inputs)
    print('Private build pending | attempts retained | no job submitted')


def _current(root):
    if root.is_symlink():
        raise ValueError('Use the private Papers run path')
    current = ledger.PapersLedger(root.resolve(strict=True))
    current.load()
    return current


def retry_herg(root, apply=None):
    current = _current(root)
    snapshot = _herg_snapshot(current)
    cache = Path(snapshot['settings']['cache_dir'])
    source = check_herg_order._source()
    before = views._stamp(source)
    inputs = check_herg_order.inspect(cache, compare_folds=True)
    if inputs['current'] == inputs['saved'] or inputs['current']['n_rows'] != inputs['saved']['n_rows']:
        raise ValueError('The order now matches or the molecule count changed. Check the source first.')
    inputs = dict(inputs, explicit_hydrogens=views.HERG_EXPLICIT_HYDROGENS)

    def unchanged():
        return (_herg_snapshot(current) == snapshot and check_herg_order._source() == source
                and before == views._stamp(source))

    return _review(current, snapshot, inputs, apply, cache / 'rep_cache' / 'herg', ('herg',), unchanged)


def retry_qm9(root, apply=None):
    from experiments.papers import check_qm9_selfies

    current = _current(root)
    snapshot = _qm9_snapshot(current)
    inputs = check_qm9_selfies.check(current.root)
    identity = inputs['previous']
    if ((identity['n_rows'], identity['sha1']) != snapshot['order']
            or inputs['failed'][:1] != [762] or inputs['source'] != qm9_structures.SOURCE_SHA256
            or (inputs['current']['n_rows'], inputs['current']['sha1']) != qm9_structures.ORDER):
        raise ValueError('Check the current QM9 sample order and failed conversions')
    path = Path(snapshot['settings']['cache_dir']) / 'rep_cache' / 'qm9'
    if _qm9_snapshot(current) != snapshot:
        raise ValueError('QM9 inputs changed during verification. Repeat the preview.')
    return _review(current, snapshot, inputs, apply, path, QM9_TASKS,
                   lambda: _qm9_snapshot(current) == snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--dataset', choices=('herg', 'qm9'), required=True,
                        help='qm9 checks all three prediction tasks sharing 14 views')
    parser.add_argument('--apply', metavar='REVIEWED_PREVIEW')
    args = parser.parse_args()
    try:
        retry = retry_qm9 if args.dataset == 'qm9' else retry_herg
        retry(args.run, args.apply)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
