"""Match the recorded BEANS predictions and both inputs to their own validation fits."""
import hashlib
import json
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


def _read_inputs(path, result):
    """Find only the successful attempt responsible for the published score."""
    folder = path.parent / 'evidence' / path.stem
    if folder.resolve() != folder.absolute() or path.is_symlink():
        raise ValueError('Expected local BEANS evidence')
    matches = []
    for note in folder.glob('*/attempt.json'):
        if note.is_symlink() or note.parent.is_symlink():
            raise ValueError('Expected local BEANS attempts')
        saved = json.loads(note.read_bytes())
        if (saved['status'] == 'ok' and saved['unit'] == path.stem and saved['task'] == result['task']
                and saved['seconds'] == result['seconds']
                and saved['spec_sha256'] == inventory._digest(result['spec'])):
            matches.append((note.with_name('details.json'), saved['details_sha256']))
    if len(matches) != 1 or matches[0][0].is_symlink():
        raise ValueError('Check the successful BEANS attempt')
    file, expected = matches[0]
    content = file.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected or json.loads(path.read_bytes()) != result:
        raise ValueError('BEANS evidence changed during verification')
    return json.loads(content)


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


def read(review, result):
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
    checked = evidence.read(path, review.values, spec)
    details = _read_inputs(path, result)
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
