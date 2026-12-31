"""Aligned Crop measurements and summaries, without fitting a downstream model."""
import numpy as np

from . import crop_growth

SEASON = {'season': 1, 'season_slope': 2, 'season_slope_curvature': 3, 'departure': 1}
WIDTHS = {**SEASON, 'minmax': 1, 'changes': 5, 'changes_with_indicators': 7,
          'smooth_derivatives': 3, 'cycles2': 2, 'cycles3': 3, 'state': 3,
          'class_alignment': 48, 'nearest_alignment': 3,
          'class_maps': 24, 'tempcnn_features': 64, 'fcn_features': 128, 'resnet_features': 128}
VECTOR = {'minmax', 'cycle_statistics', 'beck_parameters'}
CONVOLUTIONS = ('tempcnn_features', 'fcn_features', 'resnet_features', 'class_maps')


def components(name):
    prefix = 'tempcnn_pca_'
    if name.startswith(prefix):
        value = name[len(prefix):]
        if value in map(str, range(1, 65)):
            return int(value)
    return None


def width(name):
    if name in WIDTHS:
        return WIDTHS[name]
    count = components(name)
    if not count:
        raise ValueError(f'Unknown Crop sequence width for {name}')
    return count


def supports(kind, name):
    if kind == 'sequence':
        return name in WIDTHS or components(name) is not None
    return name in VECTOR


def candidates(kind):
    yield 'minmax', dict(constant='zero')
    if kind == 'sequence':
        for name in ('changes', 'changes_with_indicators'):
            yield name, dict(window=5, ddof=0, boundary=0)
        for count in (2, 3):
            yield f'cycles{count}', {}
            yield 'smooth_derivatives', dict(smoother='fourier', smoothing=dict(harmonics=count))
        for window in (11, 23):
            yield 'smooth_derivatives', dict(smoother='savgol', smoothing=dict(window=window))


def open_settings(kind):
    if kind == 'vector':
        return {'cycle_statistics': ('prominence',), 'beck_parameters': ('family', 'fit')}
    convolution = ('network', 'training', 'inner_folds', 'inner_seed', 'alignment')
    return {
        **{k: ('family', 'fit') for k in SEASON},
        'state': ('estimate', 'variance', 'maxiter'),
        'smooth_derivatives': ('smoother', 'smoothing'),
        'changes': ('window', 'ddof', 'boundary'),
        'changes_with_indicators': ('window', 'ddof', 'boundary'),
        'class_alignment': ('prototype', 'settings', 'window'),
        'nearest_alignment': ('prototype', 'settings', 'window'),
        **{k: convolution for k in CONVOLUTIONS},
        **{f'tempcnn_pca_{k}': convolution for k in range(1, 65)}
    }


def validate(kind, name, s):
    from . import crop_views as views
    if name in SEASON or name == 'beck_parameters':
        crop_growth.validate(s)
        if name == 'beck_parameters' and s['family'] != 'double_logistic':
            raise ValueError('Beck parameters need a double logistic fit')
        return
    if s.keys() != set(open_settings(kind).get(name, ())):
        raise ValueError(f'Check Crop {name} settings')
    if name in ('changes', 'changes_with_indicators'):
        if (s['window'] == 5 and type(s['window']) is int and type(s['ddof']) is int
                and s['ddof'] in (0, 1) and views._number(s['boundary'])):
            return
    elif name == 'smooth_derivatives' and s['smoother'] in ('savgol', 'fourier', 'whittaker'):
        return views.validate('sequence', s['smoother'], s['smoothing'])
    elif name == 'state':
        if (s['estimate'] in ('filtered', 'smoothed')
                and s['variance'] in ('per_sample', 'training_median')
                and views._positive_int(s['maxiter'])):
            return
    elif name in ('class_alignment', 'nearest_alignment'):
        if (s['prototype'] in views._PROTOTYPES and
                (s['window'] is None or views._number(s['window']) and 0 <= s['window'] <= 1)):
            return views.validate('vector', s['prototype'], s['settings'])
    elif name == 'cycle_statistics':
        if views._number(s['prominence']) and s['prominence'] >= 0:
            return
    elif name in CONVOLUTIONS or components(name):
        from .crop_activations import validate as check
        return check(name, s)
    raise ValueError(f'Unexpected Crop settings for {name}')


def changes(x, s, indicators):
    first = np.full_like(x, s['boundary'])
    first[:, 1:] = np.diff(x)
    curvature = np.full_like(x, s['boundary'])
    curvature[:, 1:-1] = np.diff(x, n=2)
    k = s['window']//2
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((0, 0), (k, k)), constant_values=np.nan), s['window'], axis=1)
    fields = [first, curvature, x - np.nanmedian(windows, axis=-1),
              np.nanstd(windows, axis=-1, ddof=s['ddof']), x - np.maximum.accumulate(x, axis=1)]
    names = ['first_change', 'centred_curvature', 'departure_from_median', 'local_sd',
             'departure_from_running_maximum']
    if indicators:
        position = np.arange(x.shape[1])
        fields.extend(np.broadcast_to(v, x.shape) for v in (position > 0, (position > 0) & (position < 45)))
        names.extend(['first_change_available', 'centred_curvature_available'])
    return np.stack(fields, axis=-1), names


def peaks(x, prominence):
    from scipy.signal import find_peaks
    out = np.zeros_like(x)
    for i, curve in enumerate(x):
        ix, details = find_peaks(curve, prominence=prominence)
        out[i, ix] = details['prominences']
    return out


def _per_sample(name, s, x):
    if name.startswith('changes'):
        return changes(x, s, name.endswith('indicators'))
    if name == 'cycle_statistics':
        values = [x.min(1), x.max(1), x.mean(1), np.ptp(x, axis=1),
                  np.count_nonzero(peaks(x, s['prominence']), axis=1), x.argmax(1)]
        return np.stack(values, axis=-1), ['minimum', 'maximum', 'mean', 'range', 'peaks', 'peak_position']
    if name == 'smooth_derivatives':
        from .crop_phenology import smooth
        z = smooth(x, s['smoother'], s['smoothing'])
        slope = np.gradient(z, axis=1, edge_order=2)
        curvature = np.gradient(slope, axis=1, edge_order=2)
        return np.stack((z, slope, curvature), axis=-1), ['level', 'slope', 'curvature']
    if name.startswith('cycles'):
        coeff = np.fft.rfft(x)
        parts = []
        for k in range(1, width(name)+1):
            single = np.zeros_like(coeff)
            single[:, k] = coeff[:, k]
            if k == 1:
                single[:, 0] = coeff[:, 0]
            parts.append(np.fft.irfft(single, n=x.shape[1]))
        return np.stack(parts, axis=-1), [f'cycle_{k+1}' for k in range(len(parts))]
    raise ValueError(f'Unknown Crop view {name}')


def transformed_season(name, s, x, z, info, *, fitted=None):
    def make(values, split):
        uncertainty = fitted is not None and fitted['addition'] == 'curve_uncertainty'
        estimates, errors, params, flat = crop_growth.fitted(values, s, uncertainty=uncertainty)
        if fitted is not None:
            fitted[split] = estimates, errors
        info[split] = dict(flat=np.flatnonzero(flat).tolist(),
                           failed=np.flatnonzero(~np.isfinite(estimates[:, 0, 0])).tolist())
        if name == 'beck_parameters':
            return params
        if name == 'departure':
            return values[..., None] - estimates[:, :, :1]
        return estimates[:, :, :width(name)]

    a, b = crop_growth.filled(make(x, 'training'), make(z, 'heldout'), info)
    if name == 'beck_parameters':
        return a, b, crop_growth.BECK
    names = ['departure'] if name == 'departure' else ['level', 'slope', 'curvature'][:width(name)]
    return a, b, names


def transform(name, s, train, labels, test, seed, groups, info, *, fitted=None):
    if name in CONVOLUTIONS or components(name):
        from . import crop_activations
        return crop_activations.transform(name, s, train, labels, test, seed, groups, info)
    x, z = (np.ascontiguousarray(a[..., 0], float) for a in (train, test))
    if name in SEASON or name == 'beck_parameters':
        return transformed_season(name, s, x, z, info, fitted=fitted)
    if name == 'state':
        from .crop_states import estimate
        a, b = estimate(x, z, s, info)
        if fitted is not None:
            fitted['uncertainty'] = a[..., 3:], b[..., 3:]
        return a[:, :, :3], b[:, :, :3], ['level', 'slope', 'standardised_innovation']
    if name in ('class_alignment', 'nearest_alignment'):
        from .crop_views import _distance_view
        return _distance_view(s['prototype'], s['settings'], x, labels, z, seed, groups, info,
                              alignment=dict(output=name.split('_')[0], window=s['window']))
    a, names = _per_sample(name, s, x)
    b, _ = _per_sample(name, s, z)
    return a, b, names
