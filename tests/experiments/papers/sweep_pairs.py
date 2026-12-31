"""Compare each augmented initial fit with its exact starting fit.

A pair measures adding features to a view. Neither the number of pairs nor
the extra fit for a view counts as a separate test of a donor on its own.
"""
import hashlib

from . import model_sweep as sweep


def augmented(spec):
    comparison = spec.get('comparison', {})
    return ('unaugmented_sha256' in comparison
            or comparison.get('augmentation') == 'kirby_c21_admission_1'
            or 'augmentation' in spec.get('configuration', {}))


def _without_extra(spec):
    """Keep the model, fold, seed, preprocessing, starting input and fit limit."""
    result = dict(spec)
    # A donor can add observations outside the original archive or have
    # different checkpoint exposure. The base digest still covers its source.
    result.pop('source')
    result['comparison'] = {k: v for k, v in spec['comparison'].items() if k not in
                            ('unaugmented_sha256', 'augmentation',
                             'additional_observations', 'checkpoint_exposure')}
    result['configuration'] = {k: v for k, v in spec['configuration'].items() if k != 'augmentation'}
    return sweep._json(result)


def pairs(fits):
    """Map an additional fit to the complete starting input in the same plan."""
    extra = {key: spec for key, spec in fits.items() if augmented(spec)}
    if not extra:
        return {}
    base = {hashlib.sha256(sweep._json(spec).encode()).hexdigest(): key
            for key, spec in fits.items() if key not in extra
            and not spec['comparison'].get('source_only') and 'augmentation' not in spec['configuration']}
    links = {}
    for key, spec in extra.items():
        comparison = spec['comparison']
        digest = comparison.get('unaugmented_sha256')
        before = base.get(digest) if isinstance(digest, str) else None
        if (not before or comparison.get('source_only')
                or comparison.get('augmentation') != 'kirby_c21_admission_1'
                or _without_extra(fits[before]) != _without_extra(spec)):
            raise ValueError(f'Check the exact starting fit for augmented fit {key}')
        try:
            description(spec)
        except (KeyError, TypeError) as exc:
            raise ValueError(f'Check the proposed features for augmented fit {key}') from exc
        links[key] = before
    return links


def description(spec):
    extra = spec['configuration']['augmentation']
    if not extra['donors']:
        raise ValueError('A paired augmentation test needs at least one donor')
    donors = ', '.join(d['view']['name'] for d in extra['donors'])
    return f"augmentation {extra['admission']['method']} | features offered by {donors}"


def _value(item, state):
    if state != 'ok' or item['status'] != 'ok':
        return f"ledger {state}, file {item['status']}"
    return f"{item['heldout_score']:.8g} in {item['seconds']:g} s"


def report(task, step, records):
    """Show saved measurements and missing fits separately, without choosing a model."""
    results = {item['unit']: item for item in records}
    fits = {key: item['spec'] for key, item in results.items()}
    links = pairs(fits)
    donors = None
    if task == 'ucr_crop':
        from .sweep_inventory import crop_donors
        donors = crop_donors(fits, links)
    elif task in sweep.BEANS:
        from .sweep_beans import donor_keys
        donors = donor_keys(fits, links)
    elif task in ('robo6', 'robo6_tabular'):
        from .sweep_inventory import robo6_donors
        donors = robo6_donors(fits, links)
    yield f'{task} | augmentation comparisons {len(links)} | starting fits {len(set(links.values()))}'
    for after, before in links.items():
        spec = results[after]['spec']
        split = spec['split'] + (f" fold {spec['fold']}" if 'fold' in spec else '')
        direction = 'lower' if spec['lower_is_better'] else 'higher'
        yield (f"{spec['model']} | {spec['view']} | {split} | {description(spec)} | "
               f"held-out {spec['metric']}, {direction} is better")
        for name, key in (('Starting fit', before), ('With augmentation', after)):
            state = step['units'][key]['status']
            yield f"  {name} | {_value(results[key], state)} | {key}"
        if donors is not None:
            if after not in donors:
                yield '  Conditional features depend on the starting view. Compare the two fits above.'
            elif donors[after] is None:
                dataset = 'BEANS' if task in sweep.BEANS else 'Crop' if task == 'ucr_crop' else 'RoBo6'
                yield f'  Missing standalone {dataset} fit for the added view with this model and split.'
            else:
                key = donors[after]
                state = step['units'][key]['status']
                yield f"  Added view alone | {_value(results[key], state)} | {key}"
        if (spec['comparison'].get('additional_observations')
                and not results[before]['spec']['comparison'].get('additional_observations')):
            yield '  The augmented fit adds observations outside the archive.'
    if links and donors is not None:
        yield 'Check the saved training and validation inputs before selection.'
    elif links:
        yield 'Check the paired predictions before selection. Each donor needs a separate fit to measure its own score.'
