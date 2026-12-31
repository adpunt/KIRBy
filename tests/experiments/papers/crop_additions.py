"""One intact Crop view or one conditional set per comparison on a common split."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np

from . import crop_data, crop_growth, crop_signals, crop_views


OBSERVED = frozenset(('raw', 'z_normalized', 'minmax'))
CHANGES = frozenset(('changes', 'changes_with_indicators'))
SMOOTH = frozenset(('savgol', 'fourier', 'whittaker', 'smooth_derivatives'))
FITTED = (frozenset(crop_signals.SEASON) - {'departure'}) | set(crop_views._NONLINEAR)
CONDITIONS = {
    'recovery': OBSERVED | CHANGES | SMOOTH,
    'peak_prominence': OBSERVED | SMOOTH | FITTED,
    'growth_phase': OBSERVED | FITTED,
    'cumulative': OBSERVED | CHANGES | FITTED,
    'curve_uncertainty': FITTED,
    'state_uncertainty': {'state'},
    'availability': OBSERVED - {'raw'} | FITTED | {'departure', 'changes', 'state'},
    'possible_interpolation': OBSERVED | CHANGES,
}
FIELDS = {
    'recovery': ('drop', 'include_available'),
    'peak_prominence': ('prominence', 'include_peak'),
    'growth_phase': ('curve', 'low', 'high', 'coding'),
    'cumulative': ('baseline', 'include_available'),
    'curve_uncertainty': (), 'state_uncertainty': (),
    'availability': ('condition',),
    'possible_interpolation': ('tolerance', 'minimum_run'),
}


def _level(value):
    return crop_views._number(value) and 0 <= value <= 1


def _definition(name, settings):
    return dict(family=name, fit=settings) if name in crop_views._NONLINEAR else settings


def conditional_width(base, definition, name, s):
    definition = _definition(base, definition)
    if (base not in CONDITIONS[name] or not isinstance(s, dict) or s.keys() != set(FIELDS[name])):
        raise ValueError(f'Check starting view and settings for Crop {name}')
    if name == 'recovery':
        if crop_views._number(s['drop']) and s['drop'] > 0 and type(s['include_available']) is bool:
            return 1 + s['include_available']
    elif name == 'peak_prominence':
        if (crop_views._number(s['prominence']) and s['prominence'] >= 0
                and type(s['include_peak']) is bool):
            return 1 + s['include_peak']
    elif name == 'growth_phase':
        crop_growth.validate(s['curve'])
        if (base in FITTED and definition != s['curve']):
            raise ValueError('Use the same fitted Crop curve for the growth phase')
        if _level(s['low']) and _level(s['high']) and 0 < s['low'] < s['high'] < 1:
            if s['coding'] in ('integer', 'indicators'):
                return 1 if s['coding'] == 'integer' else 5
    elif name == 'cumulative':
        baseline = s['baseline']
        if isinstance(baseline, dict) and type(s['include_available']) is bool:
            if baseline.keys() == {'curve'}:
                crop_growth.validate(baseline['curve'])
                if base in FITTED and definition != baseline['curve']:
                    raise ValueError('Use the same Crop season for the cumulative share')
                return 1 + s['include_available']
            if baseline.keys() == {'training_quantile'} and _level(baseline['training_quantile']):
                return 1 + s['include_available']
    elif name == 'curve_uncertainty':
        if definition['family'] == 'zhang':
            raise ValueError('The discrete Zhang switch has no local covariance estimate')
        return 1
    elif name == 'state_uncertainty':
        if definition['variance'] != 'per_sample':
            raise ValueError('Shared variances give identical uncertainty for every complete pixel')
        return 2
    elif name == 'availability':
        allowed = {'scaling': OBSERVED - {'raw'}, 'fit': FITTED | {'departure', 'state'},
                   'first_change': {'changes'}, 'centred_curvature': {'changes'}}
        if base in allowed.get(s['condition'], ()):
            return 1
    elif name == 'possible_interpolation':
        if (crop_views._number(s['tolerance']) and s['tolerance'] >= 0
                and type(s['minimum_run']) is int and 1 <= s['minimum_run'] <= 44):
            return 1
    raise ValueError(f'Invalid settings for Crop {name} on {base}')


def _overlap(base, definition, name, settings):
    """Do not give a trajectory two positions in the same comparison."""
    if base == name:
        return True
    names = {base, name}
    if names == {'cycles2', 'cycles3'}:
        return True
    if (crop_signals.components(base) and crop_signals.components(name)
            and definition == settings):
        return True
    definition = _definition(base, definition)
    settings = _definition(name, settings)
    if names & CHANGES and names & {'diff1', 'diff2'}:
        return True
    if names <= FITTED and definition == settings:
        return True
    if names & FITTED and 'departure' in names and definition != settings:
        raise ValueError('Compare departures with their matching fitted curve')
    if base == 'smooth_derivatives' and definition == dict(smoother=name, smoothing=settings):
        return True
    if base == 'fourier' and name == 'cycles2' and definition['harmonics'] == 2:
        return True
    if name == 'fourier' and base == 'cycles2' and settings['harmonics'] == 2:
        return True
    if base == 'cycles3' and name == 'fourier' and settings['harmonics'] == 3:
        return True
    return False


def width(base, definition, name, settings):
    if name in CONDITIONS:
        return conditional_width(base, definition, name, settings)
    crop_views.validate('sequence', name, settings)
    count = crop_views.channels(name)
    if count > 2 or _overlap(base, definition, name, settings):
        raise ValueError('A Crop addition needs a distinct compatible narrow view or conditional features')
    return count


def request(start, name, settings, *, budget, donor_device=None):
    """Preserve the complete starting request, including all model and split settings."""
    if 'augmentation' in start['configuration']:
        raise ValueError('Use one donor per Crop comparison')
    result = deepcopy(start)
    result['configuration']['augmentation'] = {
        'admission': dict(method='all', augmentation_budget=budget),
        'donors': [dict(view=dict(name=name, settings=deepcopy(settings)), shared=[],
                        request=dict(id=None, inputs=None, seed=start['view_seed']))]}
    if donor_device is not None:
        if not crop_signals.components(name) or donor_device not in ('cpu', 'cuda'):
            raise ValueError('Only TempCNN components can request a device as a narrow donor')
        result['configuration']['augmentation']['admission']['donor_device'] = donor_device
    return result


def validate(start, extra):
    """Verify the exact donor structure consumed by the independent ledger check."""
    if start['task'] != 'ucr_crop' or start['comparison']['source_only']:
        raise ValueError('Crop additions require a compatible general sequence model')
    if start['split'] not in crop_data.VALIDATION_SPLITS:
        raise ValueError('Keep the original Crop test split separate from validation additions')
    try:
        donor, = extra['donors']
        name, s = donor['view']['name'], donor['view']['settings']
        budget = extra['admission']['augmentation_budget']
        expected = request(start, name, s, budget=budget,
                           donor_device=extra['admission'].get('donor_device'))['configuration']['augmentation']
        if (not isinstance(name, str) or type(budget) is not int
                or json.dumps(extra, sort_keys=True) != json.dumps(expected, sort_keys=True)):
            raise ValueError('Pass one complete Crop donor with the original view seed')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Expected one complete Crop addition with admission method all') from exc
    count = width(start['view'], start['configuration']['view'], name, s)
    if budget < count:
        raise ValueError('The Crop admission budget must include every trajectory in this donor')
    return count


def _recovery(x, cutoff):
    change = np.diff(x, axis=1, prepend=x[:, :1])
    last = np.maximum.accumulate(np.where(change < -cutoff, np.arange(46), 0), axis=1)
    size = -np.take_along_axis(change, last, axis=1)
    gain = x - np.take_along_axis(x, last, axis=1)
    return np.divide(gain, size, out=np.zeros_like(x), where=last > 0), last > 0


def _phase(curves, low, high):
    """Five ordered periods using separate rising and falling amplitudes."""
    codes = np.zeros_like(curves)
    for i, curve in enumerate(curves):
        if not np.isfinite(curve).all():
            continue
        peak = curve.argmax()
        left, right = curve[:peak+1], curve[peak:]
        if min(np.ptp(left), np.ptp(right)) <= 0:
            continue
        l, r = (left-left.min()) / np.ptp(left), (right-right.min()) / np.ptp(right)
        a, b = (np.flatnonzero(l >= v)[0] for v in (low, high))
        c, d = (peak + np.flatnonzero(r >= v)[-1] for v in (high, low))
        codes[i] = 1
        codes[i, a:b], codes[i, b:c+1], codes[i, c+1:d+1], codes[i, d+1:] = 2, 3, 4, 5
    return codes


def _straight(x, s):
    from scipy.ndimage import label
    marked = np.zeros(x.shape, bool)
    for i, curve in enumerate(x):
        groups, _ = label(np.abs(np.diff(curve, n=2)) <= s['tolerance'])
        marked[i, 1:-1] = (groups > 0) & (np.bincount(groups)[groups] >= s['minimum_run'])
    return marked


def _conditional(name, s, base, definition, x, z, raw, info, base_info, scaling, fitted):
    """Use original greenness units for thresholds, accumulation and the diagnostic."""
    if name == 'state_uncertainty':
        a, b = fitted['uncertainty']
        info['unavailable'] = base_info['unavailable']
        return a, b, ['level_sd', 'slope_sd']
    if name == 'curve_uncertainty':
        errors = [fitted[key][1] for key in ('training', 'heldout')]
        a, b = crop_growth.filled(*errors, info)
        return a[..., None], b[..., None], ['curve_sd']
    if name == 'cumulative' and 'training_quantile' in s['baseline']:
        info['baseline'] = float(np.quantile(raw[0].min(1), s['baseline']['training_quantile']))

    def make(v, original, split):
        def level(curve):
            if base in FITTED:
                return fitted[split][0][:, :, 0]
            return crop_growth.fitted(v, curve)[0][:, :, 0]
        if name == 'recovery':
            values, ok = _recovery(original, s['drop'])
            fields = {'recovery': values}
            if s['include_available']:
                fields['recovery_available'] = ok
        elif name == 'peak_prominence':
            values = crop_signals.peaks(original, s['prominence'])
            fields = {'prominence': values}
            if s['include_peak']:
                fields['peak'] = values > 0
        elif name == 'possible_interpolation':
            fields = {'straight': _straight(original, s)}
        elif name == 'availability':
            condition = s['condition']
            if condition == 'scaling':
                ok = np.ptp(v, axis=1, keepdims=True) > 0
            elif condition == 'fit':
                ok = np.ones((len(v), 1), bool)
                ok[base_info['unavailable'][split]] = False
            else:
                ok = np.arange(46) > 0
                if condition == 'centred_curvature':
                    ok[-1] = False
            fields = {condition + '_available': np.broadcast_to(ok, v.shape)}
        elif name == 'growth_phase':
            phase = _phase(level(s['curve']), s['low'], s['high'])
            if s['coding'] == 'integer':
                fields = {'phase': phase}
            else:
                fields = {label: phase == i for i, label in enumerate(
                    ('before', 'growth', 'maturity', 'decline', 'after'), start=1)}
        elif name == 'cumulative':
            if 'baseline' in info:
                baseline = info['baseline']
            else:
                values = level(s['baseline']['curve'])
                if scaling:
                    values = values * np.asarray(scaling['sd']).item() + np.asarray(scaling['mean']).item()
                peak = values.argmax(1)
                pos = np.arange(46)
                left = np.where(pos <= peak[:, None], values, np.inf).min(1)
                right = np.where(pos >= peak[:, None], values, np.inf).min(1)
                baseline = ((left+right)/2)[:, None]
                baseline[values.max(1) <= np.maximum(left, right)] = np.nan
            total = np.maximum(original-baseline, 0.).cumsum(1)
            ok = (total[:, -1:] > 0) & (np.ptp(original, axis=1, keepdims=True) > 0)
            fields = {'cumulative': np.divide(total, total[:, -1:], out=np.zeros_like(total), where=ok)}
            if s['include_available']:
                fields['cumulative_available'] = np.broadcast_to(ok, total.shape)
        else:
            raise ValueError('Unexpected Crop addition')
        return np.stack(list(fields.values()), axis=-1).astype(float), list(fields)

    a, names = make(x, raw[0], 'training')
    b, _ = make(z, raw[1], 'heldout')
    return a, b, names


def combine(base, base_settings, base_result, x, y, z, raw, scaling, seed, groups, extra, *, fitted):
    """Admit using training only. Replay exactly those indices on both partitions."""
    from .c21_hybrid import _admit
    from .crop_fit import input_digests
    from kirby.hybrid import apply_feature_selection

    (a, b, names, original) = base_result
    donor, = extra['donors']
    name, s = donor['view']['name'], donor['view']['settings']
    count = width(base, base_settings, name, s)
    if name in CONDITIONS:
        info = {}
        left, right, fields = _conditional(name, s, base, base_settings, x[..., 0].astype(float),
                                           z[..., 0].astype(float), raw, info, original, scaling, fitted)
        fields = [name + '__' + f for f in fields]
    elif (base in FITTED | {'departure'} and name in FITTED | {'departure'}
          and _definition(name, s) == _definition(base, base_settings)):
        def matched(split, source):
            estimates = fitted[split][0]
            if name == 'departure':
                return source - estimates[..., :1]
            return estimates[..., :count]
        info = dict(same_fit=True)
        left, right = crop_growth.filled(matched('training', x), matched('heldout', z), info)
        labels = (['departure'] if name == 'departure' else
                  ['NDVI'] if name in crop_views._NONLINEAR else ['level', 'slope'][:count])
        fields = [f'{name}__ch0__{field}' for field in labels]
    else:
        left, right, fields, info = crop_views.transform('sequence', name, s, x, y, z, seed, groups=groups)
    if (left.shape != (*a.shape[:2], count) or right.shape != (*b.shape[:2], count)
            or len(fields) != count or set(fields) & set(names)
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError('Crop donor positions, values or feature identities differ')
    rule = extra['admission']
    if rule.get('donor_device') == 'cuda' and info.get('device') != 'cuda':
        raise ValueError('Crop donor did not confirm CUDA execution')
    selected, removed = _admit(rule['method'], rule, SimpleNamespace(task_type='classification'),
                               a, {name: left}, y, groups, np.arange(len(y)), None, None, None)
    indices = np.asarray(selected[name]['selected_indices'])
    if removed or not np.array_equal(indices, np.arange(count)):
        raise ValueError('A Crop comparison must add the complete set')
    selection = {base: dict(selected_indices=np.arange(a.shape[-1])), 'augmentation_info': selected}

    def apply(starting, added):
        result = apply_feature_selection({base: starting}, selection, augmentations={name: added})
        if (not np.array_equal(result[..., :-count], starting.astype('f'))
                or not np.array_equal(result[..., -count:], added.astype('f'))):
            raise ValueError('KIRBy changed the Crop feature order or values')
        return result

    full_train, full_test = apply(a, left), apply(b, right)
    record = dict(name=name, selected_indices=indices.tolist(), names=fields, width=count,
                  starting_width=len(names), evidence=info, method=rule['method'])
    first = input_digests(full_train[..., :-count], full_test[..., :-count])
    last = input_digests(full_train[..., -count:], full_test[..., -count:])
    for split in ('training', 'heldout'):
        record[split] = dict(starting=first[split], added=last[split])
    return full_train, full_test, names + fields, dict(original, augmentation=record)
