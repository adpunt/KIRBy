"""Preview or add the chosen conditions to the existing main pruned search."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

TESTS = Path(__file__).resolve().parents[2]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from experiments.papers import ledger, main_augmentation as aug, plan, search_start


STEP = 'search_pruned'
DEPENDENT = (*plan.COMPARISON_STEPS, 'paper2', 'paper3', plan.NOISE_REST_STEP)


def _paths(current):
    root = current.root.resolve()
    if (root.name == 'run_2026_11_03' or current.root.is_symlink()
            or any(path.is_symlink() for path in (
                current.path, current.lock_path, current.md, root / ledger.SETTINGS_NAME))
            or not current.path.is_file() or not (root / ledger.SETTINGS_NAME).is_file()):
        raise ValueError('Use a private December or later Papers run')
    return root


def _fast(current, proposed, tasks):
    """Change only unstarted fast comparisons, keeping every existing fold."""
    from experiments.papers import search_inputs
    if proposed['open'].get('search_fast') is not False:
        raise ValueError('Keep fast searches closed during this change')
    for task in tasks:
        stage = current.stage_of(current.row(task), 'search_fast')
        if (not stage or set(stage['units']) != {aug.key(i, 'none') for i in range(5)}
                or any(u['status'] != 'pending' or u['attempts'] for u in stage['units'].values())):
            raise ValueError(f'{task} has missing or previously started fast searches')
        for i in range(5):
            db, marker = search_inputs._paths(proposed, task, 'fast', i)
            if marker.exists() or search_inputs._unrecorded_work(db):
                raise ValueError(f'Keep earlier fast work for {task} fold {i} separate')
    proposed['searches']['fast'][aug.FIELD] = ['uncapped']
    if not aug.fast_uncapped(proposed) or ledger.search_settings_hold(proposed, 'fast'):
        raise ValueError('Check the fast search settings')


def _proposal(current, methods, *, fast_uncapped=False):
    root = _paths(current)
    cfg = current.settings()
    rows = current.state['rows']
    # A search-only check may have been created before either paper named
    # its source. Its result cannot be used by the production papers.
    isolated = cfg.get('worker_smoke') is True and cfg['experiments_search'] is None
    if (current.state['kind'] != 'papers' or Path(current.state['root']).resolve() != root
            or cfg.get('paper3_smoke') or cfg['n_outer_folds'] != 5
            or cfg['aug_conditions'] != ['none']
            or (cfg['experiments_search'] != 'pruned' and not isolated)
            or cfg['open'].get(STEP) is not True or search_start.missing_settings(current, cfg, (STEP,))):
        raise ValueError('Expected the main pruned search or its isolated worker check')
    base = Path(cfg['cache_dir'])
    if (base.resolve() != root / 'cache' or base.is_symlink() or (base / 'rep_cache').is_symlink()
            or not (base / 'rep_cache').is_dir()):
        raise ValueError('Expected the private view directory for this run')
    proposed = deepcopy(cfg)
    proposed['searches']['pruned'][aug.FIELD] = list(methods)
    chosen = aug.choices(proposed)
    previous = aug.choices(cfg)
    if previous and previous != chosen:
        raise ValueError('Do not replace previously selected augmentation methods')
    why = ledger.search_settings_hold(proposed, 'pruned')
    if why:
        raise ValueError(why)
    ledger.check_extension_caches(proposed)
    additions, tasks = {}, {}
    for name, row in rows.items():
        if row['kind'] != 'dataset':
            continue
        if name not in plan.PAPER2_DATASETS or row['dataset'] != name:
            raise ValueError(f'Unregistered prediction task {name}')
        stage = current.stage_of(row, STEP)
        if not stage:
            raise ValueError(f'Missing main search for {name}')
        existing = set(stage['units'])
        expected = aug.keys(proposed, name, range(5))
        original = {aug.key(i, 'none') for i in range(5)}
        if (not original.issubset(existing) or existing.difference(expected)
                or not previous and existing != original):
            raise ValueError(f'Check the recorded search folds for {name}')
        if len(expected) == len(original):
            continue
        tasks[name] = list(aug.donors(name))
        missing = [k for k in expected if k not in existing]
        if missing:
            additions[name] = missing
    if not tasks:
        raise ValueError('None of the selected tasks has augmentation features')
    if fast_uncapped and not aug.fast_uncapped(cfg):
        _fast(current, proposed, tasks)
    if additions:
        for name, row in rows.items():
            if name not in additions and not set(row.get('datasets') or ()).intersection(additions):
                continue
            for step in row['stages']:
                if step['name'] in DEPENDENT and any(
                        (u['status'] != 'pending' or u['attempts'])
                        and not ledger.can_start_before_augmented_search(cfg, row, step['name'], key)
                        for key, u in step['units'].items()):
                    raise ValueError(f'{name} {step["name"]} has already started. Keep its results separate.')
    # Hash the proposed outcome, not changing counts or attempt numbers. The
    # same reviewed ID can finish a write interrupted between the two files.
    payload = json.dumps([str(root), current.state['created'], proposed, tasks], sort_keys=True)
    return proposed, tasks, additions, hashlib.sha256(payload.encode()).hexdigest()[:20]


def _write(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix='.augmentation-', delete=False) as stream:
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            Path(stream.name).unlink(missing_ok=True)
            raise
    try:
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def add_units(current, additions):
    """Update the in-memory plan, including any completed original search."""
    for name, keys in additions.items():
        step = current.stage_of(current.row(name), STEP)
        for key in keys:
            step['units'][key] = plan.OP._unit()
        if step['status'] in ledger.CLOSED:
            step.update(status='pending', ended=None, seconds=None)


def _update(current, proposed, additions):
    path = current.root / ledger.SETTINGS_NAME
    original = path.read_bytes()
    for method in aug.choices(proposed):
        aug.prepare(proposed, method)
    add_units(current, additions)
    if json.loads(original) != current.settings(False) or path.read_bytes() != original:
        raise ValueError('Settings changed. Repeat the preview.')
    encoded = (json.dumps(proposed, indent=1) + '\n').encode()
    _write(path, encoded)
    try:
        current._settings = proposed
        current.save()
    except BaseException:
        if path.read_bytes() == encoded and json.loads(current.path.read_bytes()) != current.state:
            _write(path, original)
        raise


def change(root, methods, apply=None, *, fast_uncapped=False):
    current = ledger.PapersLedger(Path(root))
    _paths(current)
    if apply is None:
        current.load()
        proposed, tasks, additions, token = _proposal(current, methods, fast_uncapped=fast_uncapped)
        changed = proposed != current.settings(False)
    else:
        with current.locked(write=False):
            proposed, tasks, additions, token = _proposal(current, methods, fast_uncapped=fast_uncapped)
            changed = proposed != current.settings(False)
            if apply != token:
                raise ValueError('Different run, settings or methods. Repeat the preview.')
            if additions or changed:
                _update(current, proposed, additions)
    count = sum(map(len, additions.values()))
    print(f'Main pruned search | {len(tasks)} tasks with augmentation features | '
          f'original plus {" and ".join(aug.choices(proposed))}')
    print(f'Additional searches | {count} | original scores and attempts retained')
    if aug.fast_uncapped(proposed):
        print('Fast | uncapped where donors are available | original elsewhere | one search per fold')
    if not additions and not changed:
        print('Already planned. No changes or submissions.')
    elif apply is None:
        print(f'Preview only | {token} | no changes or submissions')
    else:
        print('Added to the ledger. No jobs submitted.')
    return token


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--methods', nargs='+', choices=aug.METHODS, required=True)
    parser.add_argument('--fast-uncapped', action='store_true',
                        help='compare fast with uncapped full where donors are available')
    parser.add_argument('--apply', metavar='REVIEWED_PREVIEW')
    args = parser.parse_args(argv)
    try:
        change(args.run, args.methods, args.apply, fast_uncapped=args.fast_uncapped)
    except (OSError, ValueError, KeyError, TypeError, TimeoutError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
