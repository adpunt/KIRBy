"""Read the proposed Crop requests into a new, closed ledger for interactive checks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from . import crop_data, crop_inventory, crop_models, ledger, model_sweep as sweep
from . import plan, sweep_inventory as inventory, sweep_preview, sweep_resources

# Adelaide's 29 December instruction for new initial fits. An existing fit or
# a separate, shorter interactive check retains its own specification and key.
INITIAL_SECONDS = 10800
TASK = 'ucr_crop'


def _contents(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected the prepared file {path}')
    return path.read_bytes()


def _read(path):
    return json.loads(_contents(path), object_pairs_hook=inventory._unique)


def _compare(actual, expected, label):
    if sweep._json(actual) != sweep._json(expected):
        raise ValueError(f'Check the prepared Crop {label} against the separate requests')


def _defaults(request):
    """Require every Full model and fold, including explicit incompatibilities."""
    defaults = crop_models.full('sequence')
    declared = request['full_defaults']
    cases = [request['cases'][key] for key in declared]
    partitions = {sweep._json(case['partition']) for case in cases}
    seen = Counter((case['model'], sweep._json(case['partition'])) for case in cases)
    if not cases or seen != Counter((model, p) for model in defaults for p in partitions):
        raise ValueError('Check every Full default on every requested Crop fold')
    for case in cases:
        _compare(case['settings'], defaults[case['model']], 'Full model settings')
    for case in request['cases'].values():
        if (case['split'] != crop_data.TRAIN_SPLIT or case['preprocessing'] != 'training_mean_sd'
                or case['fit_limit_seconds'] != INITIAL_SECONDS):
            raise ValueError('Check grouped Crop training folds, training mean and SD, and 10800 s per fit')
    if request['source_fits']:
        raise ValueError('Keep published Crop comparisons separate from the initial fits')


def checked(source):
    """Recreate the inventory before trusting a settings file or a list of keys."""
    source = Path(source)
    requests = _read(source / 'crop_requests.json')
    if not isinstance(requests, dict) or requests.keys() != {TASK}:
        raise ValueError('Supply only the Crop sequence proposal for this check')
    request = requests[TASK]
    _defaults(request)
    options, record = crop_inventory.build(TASK, **request)
    block = {sweep.STEP: {TASK: options}}
    _compare(_read(source / 'crop_settings.json'), block, 'settings')
    reviewed = dict(schema=inventory.REQUESTS, tasks={TASK: record})
    data = _contents(source / 'crop_inventory.json')
    _compare(json.loads(data, object_pairs_hook=inventory._unique), reviewed, 'inventory')
    fits = sweep.units(TASK, block)
    _compare(_read(source / 'crop_keys.json'), {TASK: list(fits)}, 'fit keys')
    inventory.verify_task(TASK, record, fits)
    devices = sweep_resources.requirements(fits, task=TASK)
    for key, spec in fits.items():
        if (spec['fit_limit_seconds'] != INITIAL_SECONDS
                or spec['split'] != crop_data.TRAIN_SPLIT
                or spec['comparison'].get('training_sha256') != crop_data.TRAIN_DIGEST
                or spec['comparison']['source_only'] or devices[key] not in ('cpu', 'gpu')):
            raise ValueError(f'Check the training samples, device and time limit for {key}')
    return block, data, fits, devices


def _membership(fits):
    """Check actual source indices, including all requested validation folds."""
    import numpy as np

    data = crop_data.load_training()
    splits = {}
    validation = {}

    def digest(ids):
        return hashlib.sha256(sweep._json(data.ids[ids].tolist()).encode()).hexdigest()

    for spec in fits.values():
        params = spec['configuration']['partition']
        name = sweep._json(params)
        if name in splits:
            continue
        train, valid = crop_data.indices(data, crop_data.TRAIN_SPLIT, params)
        if (not data.train.all() or not len(train) or not len(valid)
                or not np.array_equal(np.sort(np.r_[train, valid]), np.arange(len(data.y)))
                or np.intersect1d(data.groups[train], data.groups[valid]).size):
            raise ValueError('Check Crop training membership and repeated sequences')
        key = params['n_folds'], params['split_seed']
        held = validation.setdefault(key, {})
        held[params['fold']] = valid
        splits[name] = dict(partition=params, training=len(train), validation=len(valid),
                            training_ids=digest(train), validation_ids=digest(valid))
    for (n, _), held in validation.items():
        ids = np.concatenate(list(held.values()))
        if len(np.unique(ids)) != len(ids) or (len(held) == n and len(ids) != len(data.y)):
            raise ValueError('Check Crop validation coverage across folds')
    return list(splits.values())


def prepare(source, destination, *, verify_training=False):
    """Create a private source for sweep-smoke. Never modify an existing run."""
    root = Path(destination)
    block, data, fits, devices = checked(source)
    members = _membership(fits) if verify_training else None
    settings = ledger.default_settings(root.resolve() / 'cache', None)
    settings.update(block)
    settings[inventory.PIN] = hashlib.sha256(data).hexdigest()
    if any(settings['open'].values()):
        raise ValueError('Expected every step closed for the private fit list')
    rows = dict(plan.sweep_rows(settings))
    root.mkdir(exist_ok=False)
    current = ledger.PapersLedger(root)
    current.init(rows, settings, pointer=False)
    (root / inventory.FILE).write_bytes(data)
    expected = root / 'expected_fits.jsonl'
    with expected.open('x') as stream:
        for key, spec in fits.items():
            stream.write(sweep._json(dict(task=TASK, unit=key, spec=spec)) + '\n')
    sweep_preview.preview(root, expected=[expected])
    counts = Counter(devices.values())
    print(f'{TASK} | {len(fits)} proposed fits | CPU {counts["cpu"]} | CUDA {counts["gpu"]} | '
          f'{INITIAL_SECONDS} s each | no live fits added')
    if members:
        with (root / 'partitions.json').open('x') as stream:
            json.dump(members, stream, indent=2)
        print(f'Crop_TRAIN.txt | {len(members)} partitions checked | no identical sequences across a split')
    else:
        print('Sample membership still needs checking on the training archive.')
    print(f'Private settings and fit keys | {root.resolve()}')
    return expected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='directory produced by crop_inventory.prepare')
    parser.add_argument('destination', type=Path, help='new private directory')
    parser.add_argument('--verify-training', action='store_true', help='also check the ordered training sample IDs')
    args = parser.parse_args()
    prepare(args.source, args.destination, verify_training=args.verify_training)
