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
from experiments.papers import check_herg_order, ledger, plan, representation_cache as views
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
    return dict(step=deepcopy(step), log=stamp)


def _settings(current):
    settings = _check_run(current)
    if (current.root.name == 'run_2026_11_03' or settings.get('worker_smoke')
            or current.events.is_symlink() or current.md.is_symlink()):
        raise ValueError('Use the new production ledger')
    ledger.check_extension_caches(settings)
    return settings


def _herg_snapshot(current):
    settings = _settings(current)
    folder = Path(settings['cache_dir']) / 'rep_cache' / 'herg'
    failed = _failed(current, 'herg', f'The original sample order at {folder} differs from the current samples')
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
        records[path.name] = views._stamp(path)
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


def _qm9_snapshot(current):
    settings = _settings(current)
    failed = {task: _failed(current, task, 'SELFormer SELFIES conversion failed at molecule index 762.')
              for task in QM9_TASKS}
    folder = Path(settings['cache_dir']) / 'rep_cache' / 'qm9'
    path = folder / 'selformer.npy'
    expected = Path(settings['shared_cache']) / 'rep_cache' / 'qm9' / path.name
    if (folder.is_symlink() or not path.is_symlink() or Path(os.readlink(path)) != expected
            or not expected.is_file()):
        raise ValueError('Check the original linked QM9 SELFormer file')
    views.check_original_link(path)
    order = views._stored_order(folder)
    if views._stored_order(expected.parent) != order:
        raise ValueError('The original and linked QM9 sample records differ')
    return dict(root=str(current.root), settings=settings, failed=failed,
                order=order, link=views._source_record(expected))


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
        path.rename(archive)
        try:
            current.save()
        except Exception:
            archive.rename(path)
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
    inputs = check_herg_order.inspect(cache)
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
    identity, failed = check_qm9_selfies.check(current.root)
    if ((identity['n_rows'], identity['sha1']) != snapshot['order'] or not failed or failed[0] != 762):
        raise ValueError('Check the current QM9 sample order and failed conversions')
    inputs = dict(identity=identity, failed=failed, original_smiles=views.QM9_ORIGINAL_SMILES)
    path = Path(snapshot['settings']['cache_dir']) / 'rep_cache' / 'qm9' / 'selformer.npy'
    return _review(current, snapshot, inputs, apply, path, QM9_TASKS,
                   lambda: _qm9_snapshot(current) == snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--dataset', choices=('herg', 'qm9'), required=True,
                        help='qm9 checks all three prediction tasks sharing SELFormer')
    parser.add_argument('--apply', metavar='REVIEWED_PREVIEW')
    args = parser.parse_args()
    try:
        retry = retry_qm9 if args.dataset == 'qm9' else retry_herg
        retry(args.run, args.apply)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
