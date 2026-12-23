"""Review the hERG blocking order failure before a private rebuild. Keep old files and attempts."""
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
            views.check_linked_array(path)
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


def retry_herg(root, apply=None):
    if root.is_symlink():
        raise ValueError('Use the private Papers run path')
    current = ledger.PapersLedger(root.resolve(strict=True))
    current.load()
    snapshot = _herg_snapshot(current)
    cache = Path(snapshot['settings']['cache_dir'])
    folder = cache / 'rep_cache' / 'herg'
    source = check_herg_order._source()
    before = views._stamp(source)
    inputs = check_herg_order.inspect(cache)
    if inputs['current'] == inputs['saved'] or inputs['current']['n_rows'] != inputs['saved']['n_rows']:
        raise ValueError('The order now matches or the molecule count changed. Check the source first.')
    token = hashlib.sha256(json.dumps([snapshot, inputs], sort_keys=True).encode()).hexdigest()[:20]
    archive = cache / f'herg_before_rebuild_{token}'
    print('hERG blocking |', json.dumps(inputs, sort_keys=True))
    print(f'Original links and order record to keep at {archive}')
    if apply is None:
        print(f'Preview only | {token} | no files changed')
        return token
    if apply != token:
        raise ValueError('The hERG inputs or failed build differ from the reviewed preview')
    with current.locked(write=False):
        if (_herg_snapshot(current) != snapshot or check_herg_order._source() != source
                or before != views._stamp(source) or archive.is_symlink() or archive.exists()):
            raise ValueError('Changed hERG view files, source or ledger. Check the preview again.')
        _pending(current, 'herg')
        folder.rename(archive)
        try:
            current.save()
        except Exception:
            archive.rename(folder)
            raise
        current.event(what='retry_views', row='herg', previous=str(archive), inputs=inputs)
    print('hERG blocking | private build pending | attempts retained | no job submitted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--dataset', choices=('herg',), required=True)
    parser.add_argument('--apply', metavar='REVIEWED_PREVIEW')
    args = parser.parse_args()
    try:
        retry_herg(args.run, args.apply)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
