"""Check proposed Crop input widths and intact additions without fitting any model."""
from collections import defaultdict
import hashlib
import json

from experiments.papers import crop_data, crop_embeddings, crop_fit, crop_inventory, crop_sweep
from experiments.papers import model_sweep as sweep, sweep_intake, sweep_resources
from . import check, coverage


def _partitions(expected):
    splits = sweep_intake._membership(expected)
    digest = hashlib.sha256(json.dumps(splits, indent=2).encode()).hexdigest()
    check.require(digest == check.FILES['partitions.json'], 'The ordered Crop training splits differ')
    return splits


def _inputs(spec, data, train, valid):
    import numpy as np

    check.require(spec['split'] == crop_data.TRAIN_SPLIT and spec['comparison']['input'] == 'sequence'
                  and spec['view'] not in crop_embeddings.VIEWS, 'Check only the proposed sequence inputs')
    view = crop_fit.FoldView(spec, data, {})
    a, b = view(train, valid, data.y[train])
    check.require(np.isfinite(a).all() and np.isfinite(b).all(), f"Nonfinite Crop input for {spec['view']}")
    return a, b, list(view.names), view.info


def _fingerprint(a, b, names):
    return dict(names=names, training_shape=a.shape, validation_shape=b.shape,
                training_dtype=a.dtype.str, validation_dtype=b.dtype.str, **crop_fit.input_digests(a, b))


def _match(start, donor, a, b, names, info):
    """Compare actual trajectories with both independent inputs in both partitions."""
    width = len(donor['names'])
    extra = info['augmentation']
    check.require(width in (1, 2) and names == start['names'] + donor['names']
                  and extra['method'] == 'all' and extra['selected_indices'] == list(range(width)),
                  'The Crop feature names, order or admitted trajectories differ')
    for field, expected, section in [('starting', start, slice(None, -width)),
                                     ('added', donor, slice(-width, None))]:
        observed = _fingerprint(a[..., section], b[..., section], names[section])
        check.require(observed == expected and all(extra[part][field] == expected[part]
                      for part in ('training', 'heldout')), f'Check the {field} Crop trajectories')


def _pairs(request):
    views = request['views']
    combinations = [(base, donor) for donor, view in views.items() if view['name'] in crop_inventory.NARROW
                    for base in coverage.candidates(views, donor)]
    seen = set()
    for case in request['cases'].values():
        for base, donor in combinations:
            fit = coverage.combined(case, views, base, donor)
            key = crop_inventory._key(check.TASK, fit)
            spec = crop_sweep.specification(check.TASK, fit)
            check.require(key not in seen and spec['fit_limit_seconds'] == sweep_intake.INITIAL_SECONDS
                          and sweep_resources.requirements({key: spec}, task=check.TASK)[key] == 'cpu',
                          'Check each possible addition, CPU requirement and fit limit')
            seen.add(key)
    print(f'Possible starting views and additions across each model and fold | '
          f'{len(combinations)} combinations | {len(seen)} specifications checked')
    return combinations


def verify():
    request, expected, keys = coverage.proposal()
    splits = _partitions(expected)
    views, cases = request['views'], request['cases']
    pairs = _pairs(request)
    groups = defaultdict(list)
    for label, case in cases.items():
        groups[sweep._json(case['partition'])].append(label)
    data = crop_data.load_training()
    for counter, split in enumerate(splits):
        partition = split['partition']
        labels = groups[sweep._json(partition)]
        train, valid = crop_data.indices(data, crop_data.TRAIN_SPLIT, partition)
        values = {}
        for alias, view in views.items():
            specs = [expected[keys[label, alias]] for label in labels]
            check.require(len({crop_fit.view_identity(s) for s in specs}) == 1,
                          'Check which Crop inputs are identical across the models')
            if view['name'] in crop_embeddings.VIEWS:
                continue
            a, b, names, _ = _inputs(specs[0], data, train, valid)
            check.require(len(names) == view['width'], f'Check the Crop width for {alias}')
            values[alias] = _fingerprint(a, b, names)
        matched = 0
        for base, donor in pairs:
            if base not in values or donor not in values:
                continue
            fit = coverage.combined(cases[labels[0]], views, base, donor)
            spec = crop_sweep.specification(check.TASK, fit)
            _match(values[base], values[donor], *_inputs(spec, data, train, valid))
            matched += 1
        print(f"Crop fold {partition['fold']} | {len(train)} training | {len(valid)} validation | "
              f"{len(values)}/{len(views)} inputs | {matched}/{len(pairs)} matched additions", flush=True)
        if counter == 0:
            print('The remaining inputs need trained encoders. No performance or fit approval follows.')
    print('All checks finished. No model fitted, settings changed or jobs requested.')


if __name__ == '__main__':
    verify()
