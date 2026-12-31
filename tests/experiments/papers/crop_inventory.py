"""Build a small explicit Crop request independently of what the ledger planned.

Every value comes from the caller. The same request can be checked against a
closed ledger before release. No model is ranked and no starting view is chosen.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from . import crop_additions, crop_data, crop_sweep, crop_views, model_sweep, sweep_inventory


# The scientific comparisons in crop_step2.md, expressed independently of the
# implementation's width resolver. Alternative settings keep their own IDs.
OBSERVED = ('raw', 'z_normalized', 'minmax')
CHANGES = ('changes', 'changes_with_indicators')
SMOOTH = ('savgol', 'fourier', 'whittaker')
FITTED = ('season', 'season_slope')
NARROW = {
    **{n: (1, (*CHANGES, 'state', 'ts2vec')) for n in (*OBSERVED, *SMOOTH)},
    **{n: (2, (*OBSERVED, *SMOOTH, 'tst')) for n in ('diff1', 'diff2')},
    **{n: (1, (*CHANGES, 'ts2vec')) for n in ('double_logistic', 'asymmetric_gaussian')},
    'season': (1, (*CHANGES, 'ts2vec', 'departure', 'raw')),
    'season_slope': (2, (*CHANGES, 'ts2vec', 'departure')),
    'departure': (1, (*FITTED, 'season_slope_curvature', *CHANGES, 'ts2vec')),
    'cycles2': (2, (*CHANGES, 'tst')),
    'tempcnn_pca_1': (1, (*OBSERVED, *CHANGES)),
    'tempcnn_pca_2': (2, (*OBSERVED, *CHANGES)),
}


def _id(parts):
    return hashlib.sha256(model_sweep._json(parts).encode()).hexdigest()


def _distinct(keys, label):
    if len(keys) != len(set(keys)):
        raise ValueError(f'Repeated Crop {label}')


def view_id(view):
    return _id([view['name'], view['settings'], None, None, view['seed']])


def case_id(case):
    split = case['split']
    partition = case['partition']
    definition = dict(model=case['settings'], partition=partition)
    if 'device' in case:
        definition['device'] = case['device']
    return _id([case['model'], definition,
                split, partition.get('fold'), None, case['seed'], case['preprocessing'],
                'accuracy', False])


def _key(task, request):
    spec = crop_sweep.specification(task, request)
    return 'fit__' + _id([model_sweep.SCHEMA, task, crop_sweep.ADAPTERS[task].VERSION, spec])


def _fit(case, view):
    config = dict(model=case['settings'], view=view['settings'], partition=case['partition'])
    if 'device' in view:
        config['view_device'] = view['device']
    if 'device' in case:
        config['device'] = case['device']
    return dict(model=case['model'], view=view['name'], view_seed=view['seed'],
                configuration=config,
                **{k: case[k] for k in ('seed', 'preprocessing', 'split', 'fit_limit_seconds')})


def build(task, *, views, cases, full_defaults, research_views, additional_views,
          other_additions, source_fits):
    """Return the explicit options and independent inventory for one task.

    Keys of views and cases are readable aliases for this request only.
    Each case declares every incompatible view and one entry per requested
    narrow donor. None records that the starting view still needs validation.
    A classifier limited to one trajectory needs an explicit incompatibility
    reason, verified against its width check after planning.
    A list of starting aliases requests one separate fit for each. A whole
    donor uses its exact declared width as the admission budget.
    """
    if task not in crop_sweep.INPUTS or not views or not cases:
        raise ValueError('Specify the Crop task and independent inputs and cases')
    native = task == 'ucr_crop'
    if native:
        crop_sweep.check_aliases((v['name'], v['settings']) for v in views.values())
    names = {alias: view_id(v) for alias, v in views.items()}
    models = {alias: case_id(c) for alias, c in cases.items()}
    _distinct(names.values(), 'view')
    _distinct(models.values(), 'model and split')
    inputs, requirements = {}, {}
    for alias, view in views.items():
        if view.keys() - {'device'} != {'name', 'settings', 'seed', 'width'}:
            raise ValueError('Each Crop view needs a name, settings, seed and width')
        name, width = view['name'], view['width']
        narrow = native and name in NARROW
        if narrow and width != NARROW[name][0]:
            raise ValueError(f'Check the separate narrow width for {name}')
        if not native:
            expected = crop_views.vector_width(name, view['settings'])
            if expected != 'fitted' and width != expected:
                raise ValueError(f'Check the vector width for {name}, expected {expected}')
        inputs[names[alias]] = dict(name=name, width=width, narrow=narrow)
    defaults = [models[a] for a in full_defaults]
    research = [k for k in models.values() if k not in defaults]
    common = None if research_views is None else [names[a] for a in research_views]
    requested = dict(full_defaults=defaults, research_models=research, research_views=common,
                     additional_views={models[c]: [names[a] for a in vv]
                                       for c, vv in additional_views.items()},
                     other_additions=[])
    record = dict(views=inputs, cases=requirements, requested=requested, fit_keys_sha256=None)
    for key, case in cases.items():
        if case.keys() - {'device'} != {'model', 'settings', 'seed', 'partition', 'preprocessing',
                                        'split', 'fit_limit_seconds', 'incompatible', 'additions'}:
            raise ValueError('Specify the Crop model, split, limits, exclusions and additions')
        if case['split'] not in crop_data.VALIDATION_SPLITS:
            raise ValueError('Keep source comparisons separate from Crop validation')
        excluded = {names[a]: reason for a, reason in case['incompatible'].items()}
        donors = {names[a]: deepcopy(bases) if bases is None or isinstance(bases, dict)
                  else [names[b] for b in bases]
                  for a, bases in case['additions'].items()}
        requirements[models[key]] = dict(incompatible=excluded, additions=donors)
    # Requirements above precede unit generation. Make a second pass through the
    # aliases to produce the actual fit requests without consulting ledger output.
    sweep_inventory._requirements(task, record)
    fits, starts = [], {}
    for key, case in cases.items():
        for alias, view in views.items():
            if alias in case['incompatible']:
                continue
            if (key not in full_defaults and alias not in (research_views or ())
                    and alias not in additional_views.get(key, ())):
                continue
            start = _fit(case, view)
            starts[key, alias] = start
            fits.append(start)
        for alias, bases in case['additions'].items():
            if isinstance(bases, dict):
                continue
            v = views[alias]
            for base in bases or ():
                if v['seed'] != views[base]['seed']:
                    raise ValueError('Use identical Crop view seeds for whole additions')
                fits.append(crop_additions.request(starts[key, base], v['name'], v['settings'],
                                                   budget=v['width'], donor_device=v.get('device')))
    for extra in other_additions:
        if (extra.keys() != {'case', 'base', 'name', 'settings', 'budget'}
                or extra['name'] not in crop_additions.CONDITIONS):
            raise ValueError('Specify a conditional Crop comparison with its starting fit')
        start = starts[extra['case'], extra['base']]
        augmented = crop_additions.request(start, extra['name'], extra['settings'], budget=extra['budget'])
        requested['other_additions'].append(_key(task, augmented))
        fits.append(augmented)
    for fit in source_fits:
        if not crop_sweep.specification(task, fit)['comparison']['source_only']:
            raise ValueError('Only a source-specific Crop model can bypass a validation request')
        fits.append(fit)
    record['fit_keys_sha256'] = sweep_inventory.fit_digest([_key(task, f) for f in fits])
    return dict(fits=deepcopy(fits)), record


def verify(task, record, settings, *, selection=False):
    """Read back the requested pairs without requiring a score or running a search."""
    fits = model_sweep.units(task, settings)
    return sweep_inventory.verify_task(task, record, fits, selection=selection)


def prepare(request_path, destination):
    """Write checked Crop fragments to a new directory. Never change a ledger."""
    requests = json.loads(Path(request_path).read_bytes(), object_pairs_hook=sweep_inventory._unique)
    if (not isinstance(requests, dict) or not requests
            or not requests.keys() <= crop_sweep.INPUTS.keys()):
        raise ValueError('Specify one or both Crop tasks with explicit settings')
    options, records, keys = {}, {}, {}
    for task, request in requests.items():
        options[task], records[task] = build(task, **request)
        keys[task] = [_key(task, f) for f in options[task]['fits']]
    settings = {model_sweep.STEP: options}
    reviewed = dict(schema=sweep_inventory.REQUESTS, tasks=records)
    for task, record in records.items():
        verify(task, record, settings)
    path = Path(destination)
    path.mkdir(exist_ok=False)
    for name, data in [('crop_requests.json', requests), ('crop_settings.json', settings),
                       ('crop_inventory.json', reviewed), ('crop_keys.json', keys)]:
        with (path / name).open('x') as f:
            json.dump(data, f, allow_nan=False, indent=2)
            f.write('\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=prepare.__doc__)
    parser.add_argument('requests', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    prepare(args.requests, args.destination)
