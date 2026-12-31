"""Match the recorded BEANS predictions and both inputs to their own validation fits."""
import math
import re

from . import model_sweep as sweep, sweep_inventory as inventory


def _partition(spec):
    return inventory._digest(spec['comparison']['membership'])


def split_fits(fits):
    """Released validation and each recording-disjoint fold have separate declarations."""
    groups = {}
    for key, spec in fits.items():
        groups.setdefault(_partition(spec), {})[key] = spec
    return groups


def donor_keys(fits, links):
    """A comparison needs the same classifier and preprocessing on the added input alone."""
    standalone = {inventory._digest(spec): key for key, spec in fits.items()
                  if key not in links and not spec['comparison'].get('source_only')}
    out = {}
    for key, base in links.items():
        extra = fits[key]['configuration']['augmentation']
        donor, = extra['donors']
        request = donor['request']
        config = dict(fits[base]['configuration'], view=donor['view'], view_id=request['id'],
                      view_inputs=request['inputs'], view_seed=request['seed'])
        spec = dict(fits[base], view=donor['view']['name'], configuration=config)
        out[key] = standalone.get(inventory._digest(spec))
    return out


def check_plan(task, fits, links, views, *, selection):
    from experiments.beans.inventory import roles
    from .beans_sweep import check_spec

    for spec in fits.values():
        check_spec(task, spec)
        if selection and spec['configuration']['diagnostic']:
            raise ValueError('Keep diagnostic BEANS fits out of model selection')
        item = views[inventory.view_id(spec)]
        width = item['width']
        if type(width) is int:
            roles(spec['configuration']['view']['request'], width)
    for key, standalone in donor_keys(fits, links).items():
        if standalone is None:
            raise ValueError(f'{task} check the standalone BEANS input with the same model and split for {key}')
        donor = fits[standalone]
        item = views[inventory.view_id(donor)]
        width = item['width']
        if width in (1, 2):
            allowed = roles(donor['configuration']['view']['request'], width)
            start = fits[key]['configuration']['view']['request']
            if start['name'] not in allowed and not ('embedding' in allowed and 'encoder' in start['settings']):
                raise ValueError(f"Check the independent starting input for {item['name']}")


def check_job(details, job, memory, host):
    """Check the job and memory saved inside the fit against the worker allocation."""
    assigned = details['allocation']
    env = assigned['environment']
    if (assigned['host'] != host or env['SLURM_CLUSTER_NAME'] != 'arc'
            or not job or env['SLURM_JOB_ID'] != job or not math.isfinite(memory) or memory <= 0):
        raise ValueError('Check the BEANS fit job and host')
    limits = []
    if env['SLURM_MEM_PER_NODE']:
        limits.append((float(env['SLURM_MEM_PER_NODE']) / 1024, 'SLURM_MEM_PER_NODE'))
    if env['SLURM_MEM_PER_CPU']:
        per_cpu, cpus = float(env['SLURM_MEM_PER_CPU']), int(env['SLURM_CPUS_ON_NODE'] or 0)
        if per_cpu <= 0 or cpus <= 0:
            raise ValueError('Check the BEANS memory per CPU and allocated CPU count')
        limits.append((per_cpu * cpus / 1024, 'SLURM_MEM_PER_CPU'))
    if env['KIRBY_JOB_MEMORY_GB']:
        limits.append((float(env['KIRBY_JOB_MEMORY_GB']), 'KIRBY_JOB_MEMORY_GB'))
    if not limits or any(limit != memory for limit, _ in limits):
        raise ValueError('Check the BEANS fit memory against the allocation')
    return limits[0][1]


def _signature(batch):
    """Compare the actual values on both sides of a split, including the order of the inputs."""
    keys = ['names', 'ids_sha256', 'train_shape', 'heldout_shape', 'train_sha256', 'heldout_sha256']
    if 'positions_sha256' in batch:
        keys.extend(('positions_sha256', 'valid_sha256', 'valid_counts'))
    for field in keys:
        if field.endswith('_sha256') and not re.fullmatch(r'[a-f0-9]{64}', batch[field]):
            raise ValueError(f'Check the BEANS input digest {field}')
    return inventory._digest([batch[name] for name in keys])


def _match(review, key, role, batch, name):
    identity = _signature(batch)
    expected, owners = review.identities.setdefault(role, (identity, set()))
    owners.add(key)
    if identity != expected:
        review.identities[role] = (None, owners)
        for affected in owners:
            review.conflicts[affected] = f'BEANS values or feature order differ for {name}'


def read(review, result, *, allocation=None):
    """Check the recorded predictions once per fit and the three measurements in either order."""
    from experiments.beans import data, evidence

    key = result['unit']
    spec = review.fits[key]
    record = review.views
    if 'folds' in record:
        record = record['folds'][_partition(spec)]
    views = record['views']
    path = sweep.result_file(review.root, review.task, key)
    if not 0 < result['seconds'] <= spec['fit_limit_seconds']:
        raise ValueError('Check the BEANS fit time against its limit')
    if review.values is None:
        review.values = data.load()
    checked, details = evidence.read(path, review.values, spec, with_details=True, published=result)
    if allocation is not None:
        check_job(details, **allocation)
    batch = details['input']
    start = inventory.view_id(spec)
    measurements = {start: batch}
    if 'augmentation' in spec['configuration']:
        extra = batch['augmentation']
        donor = inventory._donor_id(spec)
        measurements = {start: extra['starting'], donor: extra['donor']}
        if extra['intact'] and any(extra[f] != extra['donor'][f] for f in ('train_sha256', 'heldout_sha256')):
            raise ValueError('The complete BEANS addition changed its values')
    report = {'features_used': checked['features_used']}
    case = inventory.case_id(spec)
    for view, actual in measurements.items():
        item = views[view]
        width = len(actual['names'])
        if item['width'] != 'fitted' and width != item['width']:
            raise ValueError(f"Expected {item['width']} features for {item['name']}, found {width}")
        if width <= 2 and item['width'] == 'fitted':
            report['selection_hold'] = f"Review the separate intact BEANS addition of {item['name']} on this fold"
        _match(review, key, (case, view), actual, item['name'])
    if 'second_input' in details:
        _match(review, key, (case, start, 'second'), details['second_input'], 'second input')
    if key in review.conflicts:
        raise ValueError(review.conflicts[key])
    return report
