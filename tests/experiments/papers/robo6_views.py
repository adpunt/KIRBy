"""One RoBo6 view per fit, with features last and the original sample order."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import warnings

import numpy as np

from .robo6_data import STEPS
from . import robo6_signals as signals


@dataclass(frozen=True)
class ViewSpec:
    steps: int | None
    width: int
    preprocessing: tuple[str, ...]
    coordinates: str
    source: str
    embedding: bool = False


@dataclass(frozen=True)
class View:
    values: np.ndarray
    names: tuple[str, ...]
    units: tuple[str, ...]
    details: dict
    observed: np.ndarray | None
    support: dict | None = None


SOURCE = 'RoBo6_Model_Comparison@8d0e6f9'
LCDC = 'lcdc@64e1446'
PROPOSAL = 'PAPER2_DATASETS/robo6.md'
BENCHMARK = 'tests/experiments/benchmarks/robo6_published.py'
SOURCE_MEAN = (3.249605641147699, 90.0)
SOURCE_SD = (0.733620018883441, 90.0)
SOURCE_MODELS = {'resnet20': 'magnitude', 'resnet': 'magnitude',
                 'astroconformer': 'magnitude', 'allworth': 'allworth',
                 'furfaro': 'furfaro', 'yao': 'yao'}
_RAW = ('raw',)
_SCALING = ('raw', 'source', 'train_nonzero')
_TIME = 'elapsed steps 0..9999 at 10 Hz'
_SHORT = 'elapsed steps 0..499 at 10 Hz'
_EIGHT = 'elapsed steps [8j, 8j + 8) for j=0..1199 at 10 Hz'
_FOLD = '200 bins from the formatted float32 period, nearest even with half-bin offset'
_VECTOR = 'one vector per sample'
_ORDERS = (5, 6, 8)
_GROUPS = {'mean_100': 100, 'mean_10': 10, 'mean_100_masked': 100,
           'mean_10_masked': 10, 'mean_8_masked': 8}
_SCATTERING = {6: (157, 126), 8: (39, 234)}
_SCALES = (1, 2, 3, 4, 5)
_EMD = dict(max_imf=7, residue='last_feature', missing_modes='zero',
            longer='prefix', shorter='repeat_observed_span', gaps='keep_zero')
_CHANNELS = ('magnitude', 'phase')
_UNITS = ('mag', 'degrees')
_FREQUENCY = 10.0
_BINS = 200


def _vector(width, source):
    return ViewSpec(None, width, _RAW, _VECTOR, source)


CATALOG = {
    'raw': ViewSpec(STEPS, 2, _SCALING, _TIME, 'kirby.datasets.per_series.load_robo6'),
    'magnitude': ViewSpec(STEPS, 1, _SCALING, _TIME, SOURCE),
    'phase': ViewSpec(STEPS, 1, _SCALING, _TIME, PROPOSAL),
    'magnitude_masked': ViewSpec(STEPS, 2, _SCALING, _TIME, PROPOSAL),
    'raw_masked': ViewSpec(STEPS, 4, _SCALING, _TIME, PROPOSAL),
    'furfaro': ViewSpec(500, 1, _SCALING, _SHORT, SOURCE),
    'first_500_masked': ViewSpec(500, 4, _SCALING, _SHORT, PROPOSAL),
    'allworth': ViewSpec(1200, 2, _SCALING, _EIGHT, SOURCE),
    'allworth_benchmark': ViewSpec(1200, 2, ('source',), _EIGHT, BENCHMARK),
    'yao': ViewSpec(_BINS, 1, _SCALING, _FOLD, SOURCE),
    'yao_benchmark': ViewSpec(_BINS, 1, ('source',),
                              '200 bins from the float64 period', BENCHMARK),
    'folded_observed': ViewSpec(_BINS, 2, _SCALING, _FOLD, PROPOSAL),
    'folded_phase': ViewSpec(_BINS, 2, _SCALING, _FOLD, PROPOSAL),
    'rotations': ViewSpec(_BINS, 3, _SCALING,
                          '200 equal bins from each segment start', PROPOSAL),
    'minmax': ViewSpec(STEPS, 2, _RAW, _TIME, PROPOSAL),
    'interpolated': ViewSpec(STEPS, 2, _SCALING, _TIME, PROPOSAL),
    'phase_residual': ViewSpec(STEPS, 2, _RAW, _TIME, PROPOSAL),
    'emd': ViewSpec(2000, 8, _RAW, '2000 steps at 10 Hz from first magnitude, repeating short spans',
                    'Simon et al. (2023) §IV, adapted for RoBo6'),
    'period': _vector(1, PROPOSAL),
    'log_period': _vector(1, PROPOSAL),
    'fourier_summary': _vector(16, PROPOSAL),
    'amplitude': _vector(1, LCDC),
    'mean_elapsed': _vector(1, PROPOSAL),
    'mean_phase': _vector(1, LCDC),
    'magnitude_stats': _vector(7, PROPOSAL),
    'lomb_scargle': _vector(2, PROPOSAL),
    'phase_dispersion': _vector(2, PROPOSAL),
    'feets': _vector(14, PROPOSAL),
    'feets_stetson_k_ac': _vector(1, 'feets 1.0.1 StetsonKAC'),
    'light_curve': _vector(3, PROPOSAL),
    'cesium': _vector(2, PROPOSAL),
    'astromer1': ViewSpec(None, 256, _RAW, _VECTOR, PROPOSAL, True),
    'astromer2': ViewSpec(None, 256, _RAW, _VECTOR, PROPOSAL, True),
    'astroconformer_frozen': ViewSpec(None, 128, ('source', 'train_nonzero'), _VECTOR,
                                      PROPOSAL, True),
    'astroconformer_disjoint': ViewSpec(None, 128, ('source', 'train_nonzero'), _VECTOR,
                                        PROPOSAL, True),
    'badura': ViewSpec(None, 16, _RAW, _VECTOR, PROPOSAL, True),
}
for _name, _group in _GROUPS.items():
    _steps = 1200 if _group == 8 else STEPS // _group
    _coords = _EIGHT if _group == 8 else (
        f'elapsed steps [{_group}j, {_group}j + {_group}) for j=0..{_steps - 1} at 10 Hz')
    CATALOG[_name] = ViewSpec(_steps, 4 if _name.endswith('_masked') else 1,
                              _SCALING, _coords, PROPOSAL)
for _order in _ORDERS:
    CATALOG[f'fourier_{_order}'] = _vector(2 * _order + 2, LCDC)
    CATALOG[f'harmonics_{_order}'] = ViewSpec(STEPS, _order, _RAW, _TIME, PROPOSAL)
    CATALOG[f'morlet_{_order}'] = ViewSpec(STEPS, len(_SCALES), _RAW, _TIME, PROPOSAL)
for _j, (_steps, _width) in _SCATTERING.items():
    CATALOG[f'scattering_{_j}'] = ViewSpec(
        _steps, _width, _RAW, f'Kymatio 1D native grid J={_j}', PROPOSAL)
    CATALOG[f'scattering_mean_{_j}'] = _vector(_width, PROPOSAL)

signals.register(CATALOG, ViewSpec, _TIME, _VECTOR)
for _encoder in ("astromer1", "astromer2"):
    CATALOG[_encoder + "_tokens"] = ViewSpec(STEPS, 256, _RAW, _TIME, signals.SOURCE, True)
    CATALOG[_encoder + "_summary"] = ViewSpec(None, 256, _RAW, _VECTOR, signals.SOURCE, True)
    CATALOG[_encoder + "_concat"] = ViewSpec(None, 51200, _RAW, _VECTOR, signals.SOURCE, True)
for _variant in ("prediction", "error", "pair"):
    CATALOG["astromer1_" + _variant] = ViewSpec(STEPS, 2 if _variant == "pair" else 1,
                                               _RAW, _TIME, signals.SOURCE, True)
for _encoder in ("astroconformer_frozen", "astroconformer_disjoint"):
    CATALOG[_encoder + "_tokens"] = ViewSpec(500, 128, CATALOG[_encoder].preprocessing,
        "elapsed steps [20j, 20j + 20) for j=0..499 at 10 Hz", signals.SOURCE, True)
CATALOG["badura_tokens"] = ViewSpec(STEPS, 16, _RAW, _TIME, signals.SOURCE, True)
CATALOG["badura_error"] = ViewSpec(STEPS, 1, _RAW, _TIME, signals.SOURCE, True)
CATALOG["kerr_tokens"] = ViewSpec(313, 128, _RAW,
    "elapsed steps [32j, 32j + 32) with final partial group", signals.SOURCE, True)


def variants(name):
    """Return candidate settings, leaving unspecified training settings open."""
    if name not in CATALOG:
        raise ValueError(f'Unknown RoBo6 view {name!r}')
    if name in signals.ALL:
        return signals.variants(name)
    if CATALOG[name].embedding:
        from .robo6_embeddings import embedding_variants
        return embedding_variants(name)
    if name == 'emd':
        return [_EMD.copy()]
    if name == 'feets_stetson_k_ac':
        return [{'slot_seconds': 1}]
    if name.startswith(('fourier_', 'harmonics_', 'morlet_')) or name == 'rotations':
        return [{'period_to_steps': multiplier} for multiplier in (1, 10)]
    return [{}]


def validate_view(name, preprocessing, settings):
    if not isinstance(name, str) or name not in CATALOG:
        raise ValueError(f'Unknown RoBo6 view {name!r}')
    spec = CATALOG[name]
    if preprocessing not in spec.preprocessing or not isinstance(settings, dict):
        raise ValueError(f'Invalid RoBo6 preprocessing or settings for {name}')
    if spec.embedding:
        from .robo6_embeddings import validate_embedding
        validate_embedding(name, settings)
    elif not any(settings == choice and all(type(settings[k]) is type(v) for k, v in choice.items())
                 for choice in variants(name)):
        raise ValueError(f'Invalid RoBo6 settings for {name}: {settings}')


def _inputs(x, period):
    x, period = np.asarray(x), np.asarray(period, np.float64)
    if (x.ndim != 3 or x.shape[1:] != (STEPS, 2) or not len(x)
            or period.shape != (len(x),) or x.dtype.kind not in 'fiu'
            or not np.isfinite(x).all() or not np.isfinite(period).all()
            or np.any(period <= 0)):
        raise ValueError('Expected aligned finite RoBo6 grids and positive periods')
    return x, period


def _indices(train, size):
    idx = np.asarray(train)
    if (idx.ndim != 1 or not len(idx) or idx.dtype.kind not in 'iu'
            or np.any(idx < 0) or np.any(idx >= size)
            or len(np.unique(idx)) != len(idx)):
        raise ValueError('Expected distinct training indices in range')
    return idx


def _sample_order(sample_ids, size):
    ids = np.asarray(sample_ids, dtype=object)
    if (ids.shape != (size,) or any(not isinstance(i, str) or not i.strip() for i in ids)
            or len(set(ids.tolist())) != size):
        raise ValueError('Expected one distinct RoBo6 sample ID per sample')
    return sha256(json.dumps(ids.tolist(), separators=(',', ':')).encode()).hexdigest()


def source_scale(x):
    """Scale nonzero float64 measurements before formatting them as float32."""
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1:] != (STEPS, 2):
        raise ValueError('Expected magnitude then phase for all 10,000 time steps')
    out = np.empty(x.shape, np.float32)
    for i in range(0, len(x), 128):
        block = x[i:i + 128]
        if not np.isfinite(block).all():
            raise ValueError('Nonfinite RoBo6 measurement')
        for c, (mean, sd) in enumerate(zip(SOURCE_MEAN, SOURCE_SD)):
            values = block[..., c].astype(np.float64, copy=True)
            mask = values != 0
            values[mask] = (values[mask] - mean) / sd
            out[i:i + len(block), :, c] = values
    return out


def _scaled(x, preprocessing, train, details):
    if preprocessing == 'source':
        details.update(mean=list(SOURCE_MEAN), sd=list(SOURCE_SD))
        return source_scale(x)
    grid = np.asarray(x, np.float32)
    if preprocessing == 'train_nonzero':
        from kirby.timeseries.preprocess import preprocessing_for
        rule = preprocessing_for('robo6').fit(grid, train)
        details.update(mean=rule.mean_.tolist(), sd=rule.scale_.tolist())
        values = np.empty_like(grid)
        for i in range(0, len(grid), 128):
            values[i:i + 128] = rule.transform(grid[i:i + 128])
        return values
    return grid


def _allworth(grid, *, benchmark):
    out = np.empty((len(grid), 1200, 2), np.float32)
    for c in (0, 1):
        x = np.ascontiguousarray(grid[:, :9600, c]).reshape(len(grid), 1200, 8)
        if benchmark:
            out[..., c] = x.sum(2) / np.maximum((x != 0).sum(2), 1)
        else:
            # The authors' torch reduction and the NumPy reduction differ in float32.
            import torch
            channel = torch.from_numpy(x)
            count = channel.ne(0).sum(2).clamp_min(1)
            out[..., c] = (channel.sum(2) / count).numpy()
    return out


def _assign(period, *, benchmark):
    # The authors call .item() on a float32 tensor. Their arithmetic then uses
    # a Python float. The previous independent benchmark kept the CSV precision.
    p = float(period) if benchmark else float(np.float32(period))
    d = p / _BINS
    return np.rint((np.arange(STEPS) - d / 2) / d).astype(np.int64) % _BINS


def _fold(name, values, mask, period):
    benchmark = name == 'yao_benchmark'
    include_zeros = name in ('yao', 'yao_benchmark')
    out = np.zeros((len(period), _BINS, CATALOG[name].width), np.float32)
    observed = np.zeros((len(period), _BINS), bool)
    for i, p in enumerate(period):
        bins = _assign(p, benchmark=benchmark)
        assigned = np.bincount(bins, minlength=_BINS)
        present = np.bincount(bins[mask[i]], minlength=_BINS)
        observed[i] = present > 0
        if benchmark:
            sums = np.bincount(bins, weights=values[i], minlength=_BINS)
        else:
            # Adding one torch scalar at a time to the authors' NumPy array
            # accumulates in float32, including at repeated bin indices.
            sums = np.zeros(_BINS, np.float32)
            np.add.at(sums, bins, values[i])
        out[i, :, 0] = sums / np.maximum(assigned if include_zeros else present, 1)
        if not include_zeros:
            out[i, :, 1] = present / np.maximum(assigned, 1)
    return out, observed


def source_view(name, x, period):
    """Single application of the released transform. Return samples × steps × features."""
    name = SOURCE_MODELS[name.lower()]
    x, period = _inputs(x, period)
    return _chronological(name, source_scale(x), x != 0, period, {}, {})[0]


def _segment_statistics(values, mask, period):
    """Keep the final partial rotation and one target for the original sample."""
    positions = np.flatnonzero(mask)
    if not len(positions):
        raise ValueError('Individual rotations require observed magnitudes')
    segments = []
    start = 0
    while start < len(positions):
        origin = positions[start]
        stop = np.searchsorted(positions, origin + period)
        if stop <= start:
            raise ValueError('Rotation period cannot advance to another observation')
        steps = positions[start:stop]
        bins = np.minimum(((steps - origin) * _BINS / period).astype(int), _BINS - 1)
        count = np.bincount(bins, minlength=_BINS)
        total = np.bincount(bins, weights=values[steps], minlength=_BINS)
        segments.append((total / np.maximum(count, 1), count > 0))
        start = stop
    means, present = map(np.array, zip(*segments))
    denominator = np.maximum(present.sum(0), 1)
    mean = means.sum(0) / denominator
    variance = (((means - mean) ** 2) * present).sum(0) / denominator
    return np.stack((mean, np.sqrt(variance), present.mean(0)), axis=1)


def _chronological(name, grid, mask, period, settings, details):
    spec = CATALOG[name]
    if spec.steps == 500:
        grid, mask = grid[:, :500], mask[:, :500]
    mag, phase = grid[..., 0], grid[..., 1]
    m, p = mask[..., 0], mask[..., 1]
    units = _UNITS if 'mean' not in details else ('unitless', 'unitless')
    if name in ('raw', 'phase', 'magnitude', 'furfaro'):
        features = (0, 1) if name == 'raw' else (int(name == 'phase'),)
        return (grid if name == 'raw' else grid[..., features[0]:features[0] + 1],
                mask.any(2) if name == 'raw' else mask[..., features[0]],
                tuple(_CHANNELS[c] for c in features), tuple(units[c] for c in features))
    if name in ('allworth', 'allworth_benchmark'):
        benchmark = name.endswith('_benchmark')
        details['aggregation'] = 'numpy' if benchmark else 'torch'
        return (_allworth(grid, benchmark=benchmark),
                mask[:, :9600].reshape(len(grid), 1200, 16).any(2), _CHANNELS, units)
    if name in ('yao', 'yao_benchmark', 'folded_observed', 'folded_phase'):
        c = int(name == 'folded_phase')
        out, observed = _fold(name, grid[..., c], mask[..., c], period)
        details.update(zeros_in_denominator=name.startswith('yao'),
                       period_dtype='float64' if name == 'yao_benchmark' else 'float32')
        suffix = () if spec.width == 1 else ('observed_fraction',)
        return out, observed, (_CHANNELS[c],) + suffix, (units[c],) + ('fraction',) * len(suffix)
    if name == 'rotations':
        periods = period * settings['period_to_steps']
        out = np.array([_segment_statistics(a, b, d) for a, b, d in zip(mag, m, periods)])
        return (out, out[..., 2] > 0, ('mean', 'sd', 'observed_rotation_fraction'),
                (units[0], units[0], 'fraction'))
    if name in _GROUPS:
        length = _GROUPS[name]
        stop = spec.steps * length
        shape = len(grid), spec.steps, length, 2
        counts = mask[:, :stop].reshape(shape).sum(2)
        values = grid[:, :stop].reshape(shape).sum(2) / np.maximum(counts, 1)
        if spec.width == 1:
            return values[..., :1], counts[..., 0] > 0, ('magnitude',), units[:1]
        return (np.concatenate([values, counts / length], axis=2), counts.any(2),
                _CHANNELS + ('magnitude_fraction', 'phase_fraction'),
                units + ('fraction', 'fraction'))
    if name in ('raw_masked', 'first_500_masked'):
        return (np.concatenate([grid, mask], axis=2), mask.any(2),
                _CHANNELS + ('magnitude_observed', 'phase_observed'),
                units + ('indicator', 'indicator'))
    if name == 'magnitude_masked':
        return np.stack((mag, m), 2), m, ('magnitude', 'observed'), (units[0], 'indicator')

    observed = m & p if name == 'phase_residual' else m
    out = np.zeros(mag.shape, np.float32)
    for i, valid in enumerate(observed):
        pos = np.flatnonzero(valid)
        if not len(pos):
            raise ValueError(f'{name} undefined for sample {i} without observed values')
        values = mag[i, pos].astype(np.float64)
        if name == 'minmax':
            span = np.ptp(values)
            if span:
                out[i, pos] = (values - values.min()) / span
        elif name == 'interpolated':
            interior = np.arange(pos[0], pos[-1] + 1)
            out[i, interior] = np.interp(interior, pos, values)
        elif name == 'phase_residual':
            phi = phase[i, pos].astype(np.float64)
            phi -= phi.mean()
            centered = values - values.mean()
            slope = (phi @ centered) / (phi @ phi) if np.ptp(phi) else 0.0
            out[i, pos] = centered - slope * phi
        else:
            raise ValueError(f'Unknown chronological view {name}')
    unit = 'fraction' if name == 'minmax' else units[0]
    return np.stack((out, observed), 2), observed, (name, 'observed'), (unit, 'indicator')


def _contribution(i, period, order, weights):
    angle = order * i / period * (2 * np.pi)
    return weights[2 * order - 1] * np.cos(angle) + weights[2 * order] * np.sin(angle)


def _calculate(details, sample, function, *args, **kwargs):
    """Keep numerical warnings even when the requested features remain finite."""
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            details['failed_calculation'] = dict(sample=sample, error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            for message in messages:
                key = f'{message.category.__name__}: {message.message}'
                indices = details.setdefault('warning_samples', {}).setdefault(key, [])
                if not indices or indices[-1] != sample:
                    indices.append(sample)


def _fourier(name, x, period, settings, details):
    from scipy.optimize import curve_fit

    spec = CATALOG[name]
    order = 6 if name == 'fourier_summary' else int(name.rsplit('_', 1)[1])
    details.update(order=order, scipy=version('scipy'), method='lm', maxfev=10_000)
    if name.startswith('morlet_'):
        import pywt
        details.update(wavelet='morl', scales=list(_SCALES), pywavelets=version('PyWavelets'))
        names = tuple(f'morl_{scale}' for scale in _SCALES)
    elif name.startswith('harmonics_'):
        names = tuple(f'harmonic_{j}' for j in range(1, order + 1))
    else:
        names = ('constant',) + tuple(f'{term}_{j}' for j in range(1, order + 1)
                                      for term in ('cos', 'sin')) + ('amplitude',)
    units = ('mag',) * len(names)
    if name == 'fourier_summary':
        names += ('mean_phase', 'log_period')
        units += ('degrees', 'unitless')

    shape = (len(x),) if spec.steps is None else (len(x), spec.steps)
    out = np.zeros((*shape, spec.width), np.float32)
    observed = x[..., 0] != 0
    for i, sample in enumerate(x):
        pos = np.flatnonzero(observed[i])
        if len(pos) < 2 * order + 1:
            raise ValueError(f'{name} has too few observed magnitudes in sample {i}')
        mag = sample[pos, 0]
        p = period[i] * settings['period_to_steps']

        def evaluate(steps, *weights):
            fitted = weights[0]
            for j in range(1, order + 1):
                fitted += _contribution(steps, p, j, weights)
            return fitted

        try:
            weights, _ = _calculate(details, i, curve_fit, evaluate, pos, mag,
                                    p0=np.ones(2 * order + 1), absolute_sigma=False,
                                    method='lm', maxfev=10_000)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f'Fourier fit failed for {name} sample {i}: {exc}') from exc
        if spec.steps is None:
            amp = np.ptp(evaluate(np.linspace(0, pos[-1], 1000), *weights))
            out[i, :len(weights)] = weights
            out[i, len(weights)] = amp
            if name == 'fourier_summary':
                out[i, -2:] = _phase_mean(sample, i), np.log(period[i])
        elif name.startswith('harmonics_'):
            for j in range(1, order + 1):
                out[i, pos, j - 1] = _contribution(pos, p, j, weights)
        else:
            inside = np.arange(pos[0], pos[-1] + 1)
            missing = inside[~observed[i, inside]]
            signal = sample[:, 0].astype(np.float64)
            signal[missing] = evaluate(missing, *weights)
            transformed, _ = pywt.cwt(signal, _SCALES, 'morl', sampling_period=0.1)
            out[i, inside] = transformed[:, inside].T
    return out, None if spec.steps is None else observed, names, units


def _phase_mean(sample, i):
    phase = sample[sample[:, 1] != 0, 1]
    if not len(phase):
        raise ValueError(f'Mean phase undefined for sample {i} without phase observations')
    return phase.mean()


def dispersion(time, magnitude, period):
    """Isoletta et al. (2023), §3, using ten equal bins for the proposed transfer."""
    if len(time) < 2 or not np.ptp(magnitude):
        raise ValueError('Phase dispersion needs nonconstant observed magnitudes')
    bins = np.minimum(np.floor(np.remainder(time, period) / period * 10).astype(int), 9)
    count = np.bincount(bins)
    dof = len(time) - np.count_nonzero(count)
    if dof <= 0:
        raise ValueError('Phase dispersion has no residual degrees of freedom')
    means = np.bincount(bins, weights=magnitude) / np.maximum(count, 1)
    residual = magnitude - means[bins]
    return (residual @ residual) / dof / np.var(magnitude, ddof=1)


def _phase_dispersion(time, magnitude):
    duration = time[-1] - time[0]
    if duration <= 15:
        raise ValueError('Phase dispersion requires more than 15 seconds of observations')
    periods = np.linspace(5, duration / 3, 1002)[1:-1]
    theta = np.array([dispersion(time, magnitude, p) for p in periods])
    index = theta.argmin()
    return periods[index], theta[index]


def _lomb_scargle(time, magnitude):
    from astropy.timeseries import LombScargle
    duration = time[-1] - time[0]
    if duration <= 0 or not np.ptp(magnitude):
        raise ValueError('Lomb–Scargle requires nonconstant observed magnitudes')
    model = LombScargle(time, magnitude, fit_mean=True, normalization='standard')
    freq, power = model.autopower(minimum_frequency=1 / duration, maximum_frequency=5.,
                                  samples_per_peak=5)
    allowed = freq <= 5
    freq, power = freq[allowed], power[allowed]
    if not len(freq) or not np.isfinite(power).all():
        raise ValueError('Undefined Lomb–Scargle spectrum')
    idx = power.argmax()
    return freq[idx], power[idx]


def _summary(name, x, period, details):
    if name == 'period':
        return period[:, None], None, ('period',), ('stored period',)
    if name == 'log_period':
        return np.log(period[:, None]), None, ('log_period',), ('unitless',)
    if name == 'amplitude':
        names, units = ('range',), ('mag',)
    elif name == 'mean_elapsed':
        names, units = ('mean_elapsed',), ('seconds',)
    elif name == 'mean_phase':
        names, units = ('mean_phase',), ('degrees',)
    elif name == 'magnitude_stats':
        names = ('period', 'mean', 'sd', 'min', 'max', 'median', 'iqr')
        units = ('stored period',) + ('mag',) * 6
    elif name == 'phase_dispersion':
        names, units = ('period', 'theta'), ('seconds', 'unitless')
        details.update(bins=10, interior_periods=1000)
    elif name == 'lomb_scargle':
        names, units = ('frequency', 'power'), ('Hz', 'unitless')
        details.update(astropy=version('astropy'), samples_per_peak=5,
                       normalization='standard', maximum_hz=5)
    else:
        raise ValueError(f'Unknown vector view {name}')

    out = np.empty((len(x), len(names)), np.float32)
    for i, sample in enumerate(x):
        if name == 'mean_phase':
            out[i] = _phase_mean(sample, i)
            continue
        pos = np.flatnonzero(sample[:, 0])
        if not len(pos):
            raise ValueError(f'{name} undefined for sample {i} without observed magnitudes')
        mag, time = sample[pos, 0], pos / _FREQUENCY
        if name == 'amplitude':
            out[i] = np.ptp(mag)
        elif name == 'mean_elapsed':
            out[i] = time.mean()
        elif name == 'magnitude_stats':
            q25, median, q75 = np.percentile(mag, (25, 50, 75))
            out[i] = period[i], mag.mean(), mag.std(), mag.min(), mag.max(), median, q75 - q25
        else:
            try:
                fn = _lomb_scargle if name == 'lomb_scargle' else _phase_dispersion
                out[i] = _calculate(details, i, fn, time, mag)
            except ValueError as exc:
                raise ValueError(f'{name} undefined for sample {i}: {exc}') from exc
    return out, None, names, units


def _empirical_modes(x, settings, details):
    from PyEMD import EMD

    spec = CATALOG['emd']
    count = settings['max_imf']
    operator = EMD()
    parameters = ('energy_ratio_thr', 'std_thr', 'svar_thr', 'total_power_thr', 'range_thr',
                  'nbsym', 'scale_factor', 'spline_kind', 'extrema_detection', 'FIXE',
                  'FIXE_H', 'MAX_ITERATION')
    details.update(emd_signal=version('EMD-signal'), scipy=version('scipy'),
                   library_settings={k: getattr(operator, k) for k in parameters},
                   first_input_step=[], input_span_steps=[], modes_returned=[])
    out = np.zeros((len(x), spec.steps, spec.width), np.float32)
    observed = np.empty((len(x), spec.steps), bool)
    for i, magnitude in enumerate(x[..., 0]):
        pos = np.flatnonzero(magnitude)
        if not len(pos):
            raise ValueError(f'EMD requires observed magnitudes in sample {i}')
        start, length = int(pos[0]), int(pos[-1] - pos[0] + 1)
        # Repeating the span preserves the sampling interval and all internal gaps.
        series = magnitude[start + np.arange(spec.steps) % length].astype(np.float64)
        observed[i] = series != 0
        try:
            _calculate(details, i, operator.emd, series, max_imf=count)
            modes, residue = operator.get_imfs_and_residue()
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            raise ValueError(f'EMD failed in sample {i}: {exc}') from exc
        if modes.shape != (len(modes), spec.steps) or len(modes) > count:
            raise ValueError(f'Unexpected EMD dimensions for sample {i}')
        out[i, :, :len(modes)] = modes.T
        out[i, :, -1] = residue
        details['first_input_step'].append(start)
        details['input_span_steps'].append(length)
        details['modes_returned'].append(len(modes))
    names = tuple(f'imf_{i + 1}' for i in range(count)) + ('residue',)
    return out, observed, names, ('mag',) * spec.width


def _scattering(name, x, details):
    from kymatio.numpy import Scattering1D

    spec = CATALOG[name]
    j = int(name.rsplit('_', 1)[1])
    operator = Scattering1D(J=j, shape=STEPS, Q=(8, 1), max_order=2)
    meta = operator.meta()
    paths = [[int(i) for i in key] for key in meta['key']]
    details.update(kymatio=version('kymatio'), paths=paths, J=j, Q=[8, 1], max_order=2,
                   stride_steps=2 ** j, first_step=int(operator.ind_start[j] * 2 ** j
                                                      - operator.pad_left))
    steps, width = _SCATTERING[j]
    values = np.empty((len(x), width) if spec.steps is None else (len(x), steps, width),
                      np.float32)
    for i, magnitude in enumerate(x[..., 0]):
        transformed = operator(magnitude)
        if transformed.shape != (width, steps):
            raise ValueError(f'Unexpected Kymatio shape for {name}: {transformed.shape}')
        values[i] = transformed.mean(1) if spec.steps is None else transformed.T
    # A scattering coefficient has no single corresponding observed magnitude.
    return values, None, tuple(f'path_{i}' for i in range(len(paths))), ('mag',) * width


_FEETS = ('Amplitude', 'AndersonDarling', 'Autocor_length', 'SlottedALength', 'Eta',
          'MaxSlope', 'MedianAbsDev', 'PeriodLS', 'Q31', 'Skew', 'SmallKurtosis', 'Std')


def _variability(name, x, details):
    if name in ('feets', 'feets_stetson_k_ac'):
        from feets import FeatureSpace
    if name == 'feets':
        # Preserve all three periods in feets 1.0.1, in library output order.
        requested = _FEETS
        features = FeatureSpace(only=list(requested), dask_options={'scheduler': 'synchronous'},
                                AstropyLombScargle={'nperiods': 3}, SlottedALength={'T': 1})
        names = _FEETS[:7] + tuple(f'PeriodLS_{i}' for i in range(3)) + _FEETS[8:]
        units = ('mag', 'unitless', 'observations', 'seconds', 'unitless', 'mag/s', 'mag',
                 'seconds', 'seconds', 'seconds', 'mag', 'unitless', 'unitless', 'mag')
        details.update(feets=version('feets'), light_curve=version('light-curve'),
                       astropy=version('astropy'), nperiods=3, slot_seconds=1)
    elif name == 'feets_stetson_k_ac':
        requested = names = ('StetsonK_AC',)
        units = ('unitless',)
        slot = details['settings']['slot_seconds']
        features = FeatureSpace(only=list(requested), dask_options={'scheduler': 'synchronous'},
                                StetsonKAC={'T': slot})
        details.update(feets=version('feets'), slot_seconds=slot)
    elif name == 'light_curve':
        import light_curve as lc
        features = lc.Extractor(lc.AndersonDarlingNormal(), lc.Kurtosis(), lc.MaximumSlope())
        names = ('AndersonDarlingNormal', 'Kurtosis', 'MaximumSlope')
        units = ('unitless', 'unitless', 'mag/s')
        details.update(light_curve=version('light-curve'))
    else:
        names = ('amplitude', 'max_slope')
        units = ('mag', 'mag/s')
        details.update(implementation='NumPy equivalent of cesium 0.12.4')

    out = np.empty((len(x), len(names)), np.float32)
    for i, sample in enumerate(x):
        pos = np.flatnonzero(sample[:, 0])
        mag = sample[pos, 0].astype(np.float64)
        time = pos / _FREQUENCY
        if len(pos) < 2 or (name != 'cesium' and not np.ptp(mag)):
            raise ValueError(f'{name} undefined for sample {i} with insufficient variability')
        try:
            if name in ('feets', 'feets_stetson_k_ac'):
                extracted = _calculate(details, i, features.extract, time=time, magnitude=mag)[0]
                out[i] = np.concatenate([np.atleast_1d(extracted[key]) for key in requested])
            elif name == 'light_curve':
                out[i] = _calculate(details, i, features, time, mag, sorted=True)
            else:
                # cesium/features/amplitude.py and common_functions.py. The
                # separate weighted dispersion needs measurement uncertainties.
                out[i] = np.ptp(mag) / 2, np.max(np.abs(np.diff(mag) / np.diff(time)))
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            raise ValueError(f'{name} failed for sample {i}: {exc}') from exc
    return out, None, names, units


def make_view(name, x, period, *, preprocessing, settings, train, sample_ids=None, evidence=None,
              groups=None, parts=None, train_labels=None):
    """Build a single complete view. Only training indices determine fold scaling."""
    validate_view(name, preprocessing, settings)
    spec = CATALOG[name]
    if spec.embedding:
        raise ValueError('Use make_embedding with an explicit training and test split')
    x, period = _inputs(x, period)
    train = _indices(train, len(x))
    details = dict(coordinates=spec.coordinates, preprocessing=preprocessing,
                   source=spec.source, settings=settings.copy(), numpy=np.__version__)
    if evidence is not None:
        evidence['definition'] = details
    if sample_ids is not None:
        details['sample_order_sha256'] = _sample_order(sample_ids, len(x))
    if 'period_to_steps' in settings:
        details['period_interpretation'] = (
            'stored period in steps, supported by matched MMT observations'
            if settings['period_to_steps'] == 1 else 'stored period in seconds, alternative')
    if spec.coordinates == _FOLD or name in ('rotations', 'yao_benchmark'):
        details['period_sha256'] = sha256(period.astype('<f8', copy=False).tobytes()).hexdigest()
    support = {}
    if name in signals.ALL:
        result = signals.calculate(name, x, period, train, preprocessing, settings, details,
                                   groups, parts, train_labels, support)
    elif name.startswith(('fourier_', 'harmonics_', 'morlet_')):
        result = _fourier(name, x, period, settings, details)
    elif name == 'emd':
        result = _empirical_modes(x, settings, details)
    elif name.startswith('scattering_'):
        result = _scattering(name, x, details)
    elif name in ('light_curve', 'feets', 'feets_stetson_k_ac', 'cesium'):
        result = _variability(name, x, details)
    elif spec.steps is None:
        result = _summary(name, x, period, details)
    else:
        scaled = (x if name in ('phase_residual', 'minmax')
                  else _scaled(x, preprocessing, train, details))
        result = _chronological(name, scaled, x != 0, period, settings, details)
    values, observed, names, units = result
    values = np.asarray(values, np.float32)
    shape = (len(x), spec.width) if spec.steps is None else (len(x), spec.steps, spec.width)
    if (values.shape != shape or len(names) != len(set(names)) or len(names) != spec.width
            or len(units) != spec.width or (observed is not None and
                (observed.shape != shape[:2] or observed.dtype.kind != 'b'))):
        raise ValueError(f'Misaligned features for {name}')
    for start in range(0, len(values), 128):
        invalid = ~np.isfinite(values[start:start + 128])
        if invalid.any():
            if invalid.ndim == 3:
                invalid = invalid.any(1)
            for c in np.flatnonzero(invalid.any(0)):
                indices = details.setdefault('nonfinite_samples', {}).setdefault(names[c], [])
                indices.extend((np.flatnonzero(invalid[:, c]) + start).tolist())
    if 'nonfinite_samples' in details:
        feature, indices = next(iter(details['nonfinite_samples'].items()))
        raise ValueError(f'Nonfinite {name} feature {feature} in sample {indices[0]}')
    if observed is not None:
        counts = observed.sum(1)
        first = np.argmax(observed, axis=1)
        last = spec.steps - 1 - np.argmax(observed[:, ::-1], axis=1)
        details.update(observed_steps_per_sample=counts.tolist(),
                       first_observed_step=[int(i) if n else None for i, n in zip(first, counts)],
                       last_observed_step=[int(i) if n else None for i, n in zip(last, counts)])
    suffix = f".period_x{settings['period_to_steps']}" if 'period_to_steps' in settings else ''
    names = tuple(f'{name}{suffix}.{key}' for key in names)
    return View(values, names, tuple(units), details, observed, support)


def check_alignment(views):
    """Require matching sample identities, time coordinates and any fold assignments."""
    if not views:
        raise ValueError('Expected at least one view')
    first = views[0]
    digest = first.details.get('sample_order_sha256')
    if digest is None:
        raise ValueError('Expected RoBo6 sample IDs before combining views')
    for other in views[1:]:
        if other.details.get('sample_order_sha256') != digest:
            raise ValueError('RoBo6 views require matching sample IDs in the same order')
        if (other.values.shape[:-1] != first.values.shape[:-1] or
                other.details['coordinates'] != first.details['coordinates'] or
                other.details.get('period_sha256') != first.details.get('period_sha256') or
                (first.values.ndim == 3 and first.details['coordinates'] ==
                 CATALOG['rotations'].coordinates and
                 other.details['settings'] != first.details['settings'])):
            raise ValueError('RoBo6 views require matching sample and time coordinates')
