"""One UCR Crop view at a time. Fit on the supplied training samples only."""
from copy import deepcopy
from functools import lru_cache
from itertools import product
import json
import math

import numpy as np


STEPS = 46
_HARMONICS = (2, 3)
_WINDOWS = (11, 23)
_LEVELS = (0.3, 0.5)
_DIFF = ('diff1', 'diff2')
_NONLINEAR = ('asymmetric_gaussian', 'double_logistic')
_SMOOTH = ('savgol', 'fourier', 'whittaker', *_NONLINEAR)
_SEASONS = ('phenology', 'phenology_b11', 'phenology_multiple')
_PROTOTYPES = ('ed_mean', 'dtw_mean', 'ed_medoid', 'dtw_medoid', 'dtw_barycenter')
_DISTANCES = (*_PROTOTYPES, 'ed_training', 'dtw_training')
_FREQUENCY = ('fourier_coefficients', 'periodogram', 'power', 'harmonic2', 'harmonic3')
AUGMENTATION = frozenset()
WORDS = frozenset(('boss', 'cboss', 'tde', 'weasel', 'muse', 'weasel2', 'weasel2_shared'))

_INTERVALS = dict(n_intervals=50, min_interval_length=3, metric='fisher',
                  randomised_split_point=True)
_MULTIROCKET = dict(n_kernels=6250, n_features_per_kernel=4, max_dilations_per_kernel=32)
_HYDRA = dict(n_groups=64, n_kernels=8)
_WEASEL = dict(anova=True, bigrams=True, window_inc=2, alphabet_size=4, p_threshold=0.05)
_WEASEL2 = dict(min_window=4, word_lengths=[7, 8], use_first_differences=[True, False],
               max_feature_count=30000)
_WORD_SEARCH = dict(min_window=10, n_parameter_samples=250, max_ensemble_size=50)

# Values from the Crop comparison, KIRBy and aeon 1.3.0. No fit is selected here.
_VECTOR = {
    'tsf_set': {},
    'signatures': dict(depth=4, window_depth=3),
    'quant': dict(interval_depth=6, quantile_divisor=4),
    'tsfresh_all': dict(parameters='comprehensive'),
    'tsfresh_selected': dict(parameters='comprehensive'),
    'catch24': dict(undefined='training_median'),
    'random_intervals': dict(n_intervals=100, min_interval_length=3),
    'supervised_intervals': _INTERVALS,
    'rstsf': _INTERVALS,
    'rocket': dict(n_kernels=10000),
    'minirocket': dict(n_kernels=10000, max_dilations_per_kernel=32),
    'hydra': _HYDRA,
    'multirocket_hydra': dict(multirocket=_MULTIROCKET, hydra=_HYDRA),
    'shapelets': dict(n_shapelet_samples=10000, min_shapelet_length=3),
    'rdst': dict(max_shapelets=10000, proba_normalization=0.8, alpha_similarity=0.5),
    'boss': dict(min_window=10, alphabet_size=4, threshold=0.92, max_ensemble_size=500),
    'cboss': _WORD_SEARCH,
    'tde': dict(**_WORD_SEARCH, randomly_selected_params=50),
    'weasel': _WEASEL,
    'muse': dict(**_WEASEL, use_first_order_differences=True),
    'weasel2': _WEASEL2,
    'weasel2_shared': _WEASEL2,
}


def _kind(kind):
    if kind not in ('sequence', 'vector'):
        raise ValueError('Crop expects sequence or vector input')


def channels(name):
    """The ledger checks native widths by view name, including learned views."""
    from . import crop_embeddings, crop_signals
    if name in crop_embeddings.VIEWS:
        return crop_embeddings.channels(name)
    if name in _DIFF:
        return 2
    if name in ('raw', 'z_normalized', *_SMOOTH):
        return 1
    return crop_signals.width(name)


def vector_width(name, settings):
    """Width of a complete Crop vector or 'fitted' for a training-dependent width."""
    if name in ('raw', 'minmax', 'z_normalized', 'fourier_coefficients', *_SMOOTH):
        return STEPS
    if name in _DIFF:
        return STEPS - int(name[-1])
    if name in _PROTOTYPES:
        return 24
    if name == 'hants':
        return 2 * settings['harmonics'] + 1
    if name == 'quant':
        # See the twelve Crop QUANT measurements in crop_views.md. At 46
        # positions increasing the requested depth beyond six adds no intervals.
        counts = (513, 286, 163, 120) if settings['interval_depth'] == 4 else (793, 491, 368, 325)
        return counts[(2, 4, 8, 16).index(settings['quantile_divisor'])]
    if name == 'multirocket':
        return settings['n_kernels'] // 84 * 84 * 2 * settings['n_features_per_kernel']
    if name in ('mantis', 'mantisv2'):
        return 512 if settings['reduction'] == 'combined' else 256
    if name in WORDS or name in ('ed_training', 'dtw_training', 'tsfresh_selected', 'tsfresh_all',
                                 'random_intervals', 'supervised_intervals', 'rstsf', 'tsf_random',
                                 'cif', 'drcif', 'shapelets', 'rdst'):
        return 'fitted'
    fixed = dict(periodogram=23, power=23, harmonic2=5, harmonic3=7,
                 phenology=13, phenology_b11=13, phenology_multiple=28,
                 cycle_statistics=6, beck_parameters=8, tsf_set=21, signatures=450,
                 catch22=22, catch24=24, catch22_plus=38, rocket=20000, minirocket=9996,
                 hydra=3072, multirocket_hydra=52800, t_loss=320, ts_tcc=320, ts2vec=320,
                 tnc=320, tst=320, inceptiontime=640, moment=1024, chronos2=768,
                 tirex=512, nutime=128, tivit_h=1280, ticonvnext=1536)
    if name not in fixed:
        raise ValueError(f'Unknown Crop vector width for {name}')
    return fixed[name]


def candidates(kind):
    """Yield complete proposals. open_settings gives the remaining inputs."""
    _kind(kind)
    yield 'raw', {}
    for ddof in (0, 1):
        yield 'z_normalized', dict(ddof=ddof, constant='zero')
    for window in _WINDOWS:
        yield 'savgol', dict(window=window)
    for count in _HARMONICS:
        yield 'fourier', dict(harmonics=count)
    from . import crop_signals
    yield from crop_signals.candidates(kind)
    if kind == 'sequence':
        for name in _DIFF:
            yield name, dict(boundary=0)
        return
    for name in (*_DIFF, *_FREQUENCY, 'ed_training', 'dtw_training'):
        yield name, {}
    yield 'tsfresh_all', dict(parameters='comprehensive', undefined='training_median')
    yield 'tsfresh_selected', dict(parameters='efficient')
    for depth, divisor in product((4, 6, 8), (2, 4, 8, 16)):
        if (depth, divisor) != (6, 4):
            yield 'quant', dict(interval_depth=depth, quantile_divisor=divisor)
    for name, values in _VECTOR.items():
        yield name, deepcopy(values)
    for count in (1250, 2500, 6250, 12500):
        yield 'multirocket', dict(_MULTIROCKET, n_kernels=count)
    for policy in ('nan', 'training_median'):
        yield 'catch22', dict(undefined=policy)
    for count in (200, 500):
        for minimum in (1, 3):
            yield 'tsf_random', dict(n_estimators=count, min_interval_length=minimum)
        for maximum in (0.5, 1.0):
            yield 'cif', dict(n_estimators=count, max_interval_length=maximum)
        yield 'drcif', dict(n_estimators=count)
    for window, level in product(_WINDOWS, _LEVELS):
        yield 'phenology_b11', dict(window=window, level=level)
        for periodic in (False, True):
            yield 'phenology', dict(smoother='savgol', smoothing=dict(window=window),
                                    periodic=periodic, level=level)
    for count, level, periodic in product(_HARMONICS, _LEVELS, (False, True)):
        yield 'phenology', dict(smoother='fourier', smoothing=dict(harmonics=count),
                                periodic=periodic, level=level)


def open_settings(kind):
    """Inputs that lack a complete list of candidate values."""
    _kind(kind)
    fields = {
        'whittaker': ('lambda',),
        **{n: ('initial', 'lower', 'upper', 'max_nfev') for n in _NONLINEAR},
    }
    if kind == 'sequence':
        fields.update({name: ('boundary',) for name in _DIFF})
    else:
        fields.update({
            'ed_mean': ('inner_folds', 'inner_seed'),
            'dtw_mean': ('inner_folds', 'inner_seed'),
            'hants': ('harmonics', 'reject', 'tolerance', 'max_rejections',
                      'overdetermination', 'delta'),
            'ed_medoid': ('inner_folds', 'inner_seed'),
            'dtw_medoid': ('inner_folds', 'inner_seed'),
            'dtw_barycenter': ('inner_folds', 'inner_seed', 'init_barycenter', 'max_iters', 'tol'),
            'catch22_plus': ('boundaries', 'ddof', 'pycatch22'),
            'phenology_multiple': ('smoother', 'smoothing', 'periodic', 'level',
                                   'seasonality', 'order'),
        })
    from . import crop_signals
    return dict(fields, **crop_signals.open_settings(kind))


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _positive_int(value):
    return type(value) is int and value > 0


def _valid_open(kind, name, s):
    if name == 'phenology' or name == 'phenology_multiple':
        if name == 'phenology_multiple':
            if not (_number(s['seasonality']) and 0 <= s['seasonality'] <= 1
                    and s['order'] in ('chronological', 'amplitude')):
                return False
        if s['smoother'] not in _SMOOTH:
            return False
        validate('sequence', s['smoother'], s['smoothing'])
        return type(s['periodic']) is bool and s['level'] in _LEVELS
    if name == 'whittaker':
        return _number(s['lambda']) and s['lambda'] > 0
    if name in _DIFF:
        return kind == 'sequence' and _number(s['boundary'])
    if name in _NONLINEAR:
        initial, lo, hi = s['initial'], s['lower'], s['upper']
        size = 5 if name == 'asymmetric_gaussian' else 4
        if not all(type(a) is list and len(a) == size and all(map(_number, a))
                   for a in (initial, lo, hi)):
            return False
        if not all(l < h and l <= x <= h for x, l, h in zip(initial, lo, hi)):
            return False
        if not (_positive_int(s['max_nfev']) and lo[1] > 0 and lo[3] > 0):
            return False
        if size == 5:
            return lo[2] > 2 and lo[4] > 2
        return initial[0] < initial[2]
    if name == 'hants':
        k = s['harmonics']
        return (type(k) is int and k in _HARMONICS and s['reject'] in ('low', 'high')
                and _number(s['tolerance']) and s['tolerance'] >= 0
                and type(s['max_rejections']) is int and s['max_rejections'] >= 0
                and type(s['overdetermination']) is int
                and 0 <= s['overdetermination'] <= STEPS - (2 * k + 1)
                and _number(s['delta']) and s['delta'] >= 0)
    if name in _PROTOTYPES:
        if not (type(s['inner_folds']) is int and s['inner_folds'] >= 2
                and type(s['inner_seed']) is int and 0 <= s['inner_seed'] < 2**32):
            return False
        if name != 'dtw_barycenter':
            return True
        return (s['init_barycenter'] in ('mean', 'medoids', 'random')
                and _positive_int(s['max_iters']) and _number(s['tol']) and s['tol'] >= 0)
    if name == 'catch22_plus':
        b = s['boundaries']
        return (type(b) is list and len(b) == 9 and all(type(i) is int for i in b)
                and b[0] == 0 and b[-1] == STEPS and type(s['ddof']) is int
                and s['ddof'] in (0, 1)
                and all(j - i > s['ddof'] for i, j in zip(b, b[1:]))
                and s['pycatch22'] == '0.4.5')
    return False


@lru_cache(maxsize=2)
def _proposals(kind):
    return frozenset((name, json.dumps(settings, sort_keys=True))
                     for name, settings in candidates(kind))


def validate(kind, name, settings):
    """Check an explicit view before ledger planning or any data access."""
    _kind(kind)
    if not isinstance(name, str) or type(settings) is not dict:
        raise ValueError('Supply a Crop view name and its settings')
    try:
        encoded = json.dumps(settings, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError('Expected finite JSON view settings') from error
    if (name, encoded) in _proposals(kind):
        return
    from . import crop_signals
    if crop_signals.supports(kind, name):
        crop_signals.validate(kind, name, settings)
        return
    required = open_settings(kind)
    if kind == 'vector' and name == 'phenology':
        required[name] = ('smoother', 'smoothing', 'periodic', 'level')
    if name in required and settings.keys() == set(required[name]):
        if _valid_open(kind, name, settings):
            return
    raise ValueError(f'Unsupported Crop {kind} view or settings for {name}: {settings}')


def _frequency(x, name):
    if name in ('harmonic2', 'harmonic3'):
        from experiments.benchmarks.b11_ucr_crop_views import harmonic
        k = int(name[-1])
        return harmonic(x, k), _harmonic_names(k)
    if name == 'fourier_coefficients':
        spectrum = np.fft.rfft(x)
        names = [f'real_{i}' for i in range(24)] + [f'imag_{i}' for i in range(1, 23)]
        return np.column_stack((spectrum.real, spectrum.imag[:, 1:-1])), names
    magnitude = np.abs(np.fft.rfft(x - x.mean(1, keepdims=True)))[:, 1:]
    return (magnitude if name == 'periodogram' else magnitude**2,
            [f'frequency_{i}' for i in range(1, 24)])


def _harmonic_names(count):
    return ['intercept'] + [f'{fn}_{i}' for i in range(1, count + 1) for fn in ('cos', 'sin')]


def _distance_view(name, s, train, y, test, seed, groups, evidence, *, alignment=None):
    from scipy.spatial.distance import cdist
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    from experiments.benchmarks.b11_ucr_crop_views import dtw

    def distances(x, reference):
        return cdist(x, reference, metric='euclidean') if name.startswith('ed_') else dtw(x, reference)

    if name.endswith('_training'):
        names = [f'training_{i}' for i in range(len(train))]
        return distances(train, train), distances(test, train), names

    def prototypes(indices):
        if not np.array_equal(np.unique(y[indices]), np.arange(24)):
            raise ValueError(f'{name} needs a training sequence in each of the 24 classes')
        reference, positions = [], []
        for code in range(24):
            subset = indices[y[indices] == code]
            x = train[subset]
            if name.endswith('_mean'):
                reference.append(x.mean(axis=0))
            elif name == 'dtw_barycenter' and len(x) > 1:
                from aeon.clustering.averaging import elastic_barycenter_average
                centre = elastic_barycenter_average(x[:, None, :], distance='dtw',
                                                    method='petitjean', random_state=seed,
                                                    init_barycenter=s['init_barycenter'],
                                                    max_iters=s['max_iters'], tol=s['tol'])
                reference.append(np.asarray(centre).reshape(STEPS))
            else:
                # Supplied positions follow archive order. argmin keeps the first tie.
                closest = np.argmin(distances(x, x).sum(1))
                positions.append(int(subset[closest]))
                reference.append(x[closest])
        return np.stack(reference), positions

    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != y.shape or len(np.unique(groups)) < s['inner_folds']:
            raise ValueError('Insufficient Crop groups for the inner folds')
    cls = StratifiedKFold if groups is None else StratifiedGroupKFold
    splitter = cls(n_splits=s['inner_folds'], shuffle=True, random_state=s['inner_seed'])
    assignment = np.full(len(y), -1)
    if alignment is None:
        extract = distances
        names = [f'archive_class_{i}' for i in range(1, 25)]
        a = np.empty((len(train), 24))
    else:
        from .crop_alignment import aligned, feature_names
        names = feature_names(alignment['output'])
        a = np.empty((len(train), STEPS, len(names)))
        def extract(x, reference):
            return aligned(x, reference, alignment['output'], alignment['window'])
    inner_positions = []
    for fold, (fit, predict) in enumerate(splitter.split(train, y, groups)):
        if (not len(predict) or np.any(assignment[predict] != -1)
                or (groups is not None and np.intersect1d(groups[fit], groups[predict]).size)):
            raise ValueError('Invalid Crop prototype split')
        reference, positions = prototypes(fit)
        a[predict] = extract(train[predict], reference)
        assignment[predict] = fold
        inner_positions.append(positions)
    if np.any(assignment == -1):
        raise ValueError('Incomplete out-of-fold Crop distances')
    reference, positions = prototypes(np.arange(len(y)))
    evidence['inner_fold_by_training_sample'] = assignment.tolist()
    if name.endswith('medoid'):
        evidence['inner_medoid_indices'] = inner_positions
        evidence['heldout_medoid_indices'] = positions
    return a, extract(test, reference), names


def _replace_undefined(train, test, names, policy, evidence, *, save_mask=False):
    """Save undefined counts before applying a training-only replacement."""
    missing = ~np.isfinite(train), ~np.isfinite(test)
    evidence['undefined'] = {
        split: {str(feature): int(n) for feature, n in zip(names, mask.sum(0)) if n}
        for split, mask in zip(('train', 'heldout'), missing)
    }
    evidence['undefined_policy'] = policy
    if save_mask:
        evidence['undefined_mask_hex_little_endian'] = {
            split: {str(feature): np.packbits(values, bitorder='little').tobytes().hex()
                    for feature, values in zip(names, mask.T) if values.any()}
            for split, mask in zip(('train', 'heldout'), missing)
        }
    if not any(mask.any() for mask in missing):
        return train, test
    train, test = train.copy(), test.copy()
    valid = np.ma.masked_invalid(train)
    median = np.ma.median(valid, axis=0).filled(0.0)
    for matrix, mask in zip((train, test), missing):
        if policy == 'nan':
            matrix[mask] = np.nan
        else:
            if policy == 'tsfresh':
                np.copyto(matrix, valid.max(0).filled(0.0), where=np.isposinf(matrix))
                np.copyto(matrix, valid.min(0).filled(0.0), where=np.isneginf(matrix))
            np.copyto(matrix, median, where=~np.isfinite(matrix))
    return train, test


def _tsfresh(train, y, test, settings, selected, evidence):
    import pandas as pd
    from tsfresh import extract_features
    from tsfresh.feature_extraction import ComprehensiveFCParameters, EfficientFCParameters
    parameters = (EfficientFCParameters if settings['parameters'] == 'efficient'
                  else ComprehensiveFCParameters)

    def extract(x):
        # Bound the intermediate long-form data. Every training sample still enters
        # the same imputer and, where requested, the same feature selector.
        for i in range(0, len(x), 128):
            part = x[i:i + 128]
            ids = np.arange(i, i + len(part))
            data = pd.DataFrame(dict(sample=np.repeat(ids, STEPS),
                                     step=np.tile(np.arange(STEPS), len(ids)), NDVI=part.ravel()))
            matrix = extract_features(data, column_id='sample', column_sort='step',
                                      column_value='NDVI', impute_function=None,
                                      default_fc_parameters=parameters(),
                                      n_jobs=0, disable_progressbar=True)
            if i == 0:
                names = list(matrix.keys())
                values = np.empty((len(x), len(names)))
            if list(matrix.keys()) != names:
                raise ValueError('tsfresh returned different features across batches')
            values[i:i + len(part)] = matrix.loc[ids, names].to_numpy(float)
        return values, names

    a, names = extract(train)
    b, other = extract(test)
    if other != names:
        raise ValueError('tsfresh returned different feature names at prediction')
    policy = settings.get('undefined', 'tsfresh')
    a, b = _replace_undefined(a, b, names, policy, evidence)
    if selected:
        from tsfresh.transformers.feature_selector import FeatureSelector
        selector = FeatureSelector(ml_task='classification', n_jobs=0).fit(a, y)
        keep = selector.relevant_features
        a, b, names = a[:, keep], b[:, keep], [names[i] for i in keep]
    return a, b, names


def _catch(name, s, train, test, evidence):
    if name == 'catch22':
        from aeon.transformations.collection.feature_based import Catch22
        transform = Catch22(n_jobs=1)
        a = transform.fit_transform(train[:, None, :])
        b = transform.transform(test[:, None, :])
        names = transform.get_features_arguments
        policy = s['undefined']
    else:
        import pycatch22
        from importlib.metadata import version
        evidence['pycatch22'] = version('pycatch22')
        if name == 'catch22_plus' and evidence['pycatch22'] != s['pycatch22']:
            raise ValueError('The Catch22+ source requires pycatch22 0.4.5')

        def extract(x):
            results = [pycatch22.catch22_all(v.tolist(), catch24=name == 'catch24') for v in x]
            return np.asarray([r['values'] for r in results]), list(results[0]['names'])

        a, names = extract(train)
        b, _ = extract(test)
        policy = 'training_median'
        if name == 'catch22_plus':
            pairs = list(zip(s['boundaries'], s['boundaries'][1:]))
            names += [f'{stat}_{i}_{j}' for i, j in pairs for stat in ('mean', 'sd')]

            def patches(x):
                return np.column_stack([v for i, j in pairs for v in
                                        (x[:, i:j].mean(1), x[:, i:j].std(1, ddof=s['ddof']))])

            a, b = np.c_[a, patches(train)], np.c_[b, patches(test)]
    a, b = _replace_undefined(a, b, names, policy, evidence)
    return a, b, names


def _vector(name, s, train, y, test, seed, evidence, groups, check):
    if name in _FREQUENCY:
        a, names = _frequency(train, name)
        return a, _frequency(test, name)[0], names
    if name in _DISTANCES:
        check(24 if name in _PROTOTYPES else len(train))
        return _distance_view(name, s, train, y, test, seed, groups, evidence)
    if name == 'hants':
        from .crop_phenology import hants
        a, b = hants(train, s), hants(test, s)
        return a, b, _harmonic_names(s['harmonics'])
    if name in _SEASONS:
        from .crop_phenology import seasons
        a, names = seasons(name, s, train)
        b, _ = seasons(name, s, test)
        a, b = _replace_undefined(a, b, names, 'training_median', evidence, save_mask=True)
        return a, b, names
    if name.startswith('catch'):
        return _catch(name, s, train, test, evidence)
    if name.startswith('tsfresh'):
        return _tsfresh(train, y, test, s, name == 'tsfresh_selected', evidence)
    train, test = train[:, None, :], test[:, None, :]
    if name == 'tsf_set':
        from kirby.timeseries.transform_kernels import (
            tsf_bounds_whole_halves_quarters, tsf_set, tsf_statistic_names)
        bounds = tsf_bounds_whole_halves_quarters(STEPS)
        return tsf_set(train, bounds), tsf_set(test, bounds), tsf_statistic_names(['NDVI'], bounds)
    if name == 'signatures':
        from kirby.timeseries.transform_kernels import signatures_numpy
        names = [f'window_{i * 47 // 2**d}_{(i + 1) * 47 // 2**d}_{"_".join(word)}'
                 for d in range(s['window_depth'] + 1) for i in range(2**d)
                 for k in range(1, s['depth'] + 1)
                 for word in product(('time', 'NDVI'), repeat=k)]
        return signatures_numpy(train, **s), signatures_numpy(test, **s), names
    if name in WORDS:
        from .crop_words import histograms
        return histograms(name, s, train, y, test, seed)
    from .crop_intervals import transform_aeon
    return transform_aeon(name, s, train, y, test, seed, check)


def transform(kind, name, settings, X_train, y_train, X_test, seed, *, groups=None,
              max_feature_matrix_gb=None, fitted=None):
    """Return the two matrices in supplied order, feature names and fit evidence."""
    validate(kind, name, settings)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Expected a Crop seed in the unsigned 32-bit range')
    train, test = np.asarray(X_train), np.asarray(X_test)
    for x in (train, test):
        if (x.shape[1:] != (STEPS, 1) or not len(x)
                or x.dtype.kind not in 'iuf' or not np.isfinite(x).all()):
            raise ValueError('Crop needs finite samples with 46 steps and one feature')
    y = np.asarray(y_train)
    if y.shape != (len(train),) or y.dtype.kind not in 'iu' or (y < 0).any() or (y >= 24).any():
        raise ValueError('Supply one Crop class code from 0 to 23 per training sample')
    if max_feature_matrix_gb is not None and (
            not _number(max_feature_matrix_gb) or max_feature_matrix_gb <= 0):
        raise ValueError('Expected a positive Crop feature matrix limit')

    def check(width):
        if max_feature_matrix_gb is not None:
            from kirby.timeseries.transform_base import feature_matrix_gigabytes
            estimate = feature_matrix_gigabytes(width, len(train) + len(test))
            if estimate > max_feature_matrix_gb:
                raise MemoryError(f'Crop {name} with {width} features needs {estimate:g} GiB as float64')

    from . import crop_signals
    evidence = dict(augmentation=False,
                    time_unit='observation_index', first_step=0, last_step=STEPS - 1)
    if name == 'minmax':
        def rescale(x):
            values = x.astype(float)
            amplitude = np.ptp(values, axis=1, keepdims=True)
            return np.divide(values-values.min(1, keepdims=True), amplitude,
                             out=np.zeros_like(values), where=amplitude > 0)
        a, b = rescale(train), rescale(test)
        evidence['constant_samples'] = {k: int(np.sum(np.ptp(v, axis=1) == 0))
                                        for k, v in (('train', train), ('heldout', test))}
        names = ['fraction'] if kind == 'sequence' else [f'step_{i}' for i in range(STEPS)]
        if kind == 'vector':
            a, b = a[..., 0], b[..., 0]
    elif crop_signals.supports(kind, name):
        a, b, names = crop_signals.transform(name, settings, train, y, test, seed, groups, evidence,
                                             fitted=fitted)
    elif name in ('raw', 'z_normalized'):
        def values(x):
            if name == 'raw':
                return x.copy()
            data = x.astype(float)
            mean = data.mean(axis=1, keepdims=True)
            sd = data.std(axis=1, ddof=settings['ddof'], keepdims=True)
            variable = np.ptp(data, axis=1, keepdims=True) > 0
            return np.divide(data - mean, sd, out=np.zeros_like(data), where=variable)

        a, b = values(train), values(test)
        if name == 'z_normalized':
            evidence['constant_samples'] = {
                split: int(np.sum(np.ptp(x, axis=1) == 0))
                for split, x in (('train', train), ('heldout', test))
            }
        if kind == 'vector':
            a, b = a[..., 0], b[..., 0]
        names = ['NDVI'] if kind == 'sequence' else [f'step_{i}' for i in range(STEPS)]
    elif name in _DIFF:
        order = int(name[-1])

        def changes(x):
            delta = np.diff(x.astype(float), n=order, axis=1)
            if kind == 'vector':
                return delta[..., 0]
            out = np.full((len(x), STEPS, 2), settings['boundary'], dtype=float)
            out[:, order:, 0] = delta[..., 0]
            out[:, :, 1] = np.arange(STEPS) >= order
            return out

        a, b = changes(train), changes(test)
        names = (['difference', 'available'] if kind == 'sequence'
                 else [f'ending_step_{i}' for i in range(order, STEPS)])
    elif name in _SMOOTH:
        from .crop_phenology import smooth
        if name in _NONLINEAR:
            a, b, _ = crop_signals.transformed_season(
                'season', dict(family=name, fit=settings), train[..., 0].astype(float),
                test[..., 0].astype(float), evidence, fitted=fitted)
            if kind == 'vector':
                a, b = a[..., 0], b[..., 0]
        else:
            a, b = (smooth(x[..., 0].astype(float), name, settings) for x in (train, test))
            if kind == 'sequence':
                a, b = a[:, :, None], b[:, :, None]
        names = ['NDVI'] if kind == 'sequence' else [f'step_{i}' for i in range(STEPS)]
    else:
        a, b, names = _vector(name, settings, np.ascontiguousarray(train[..., 0], float), y,
                              np.ascontiguousarray(test[..., 0], float), seed, evidence, groups, check)
    if not len(names):
        raise ValueError(f'{name} returned 0 features for {len(train)} training samples')
    if kind == 'vector':
        expected = vector_width(name, settings)
        if expected != 'fitted' and expected != len(names):
            raise ValueError(f'{name} returned {len(names)} of {expected} expected Crop features')
    shape = (STEPS, channels(name)) if kind == 'sequence' else (len(names),)
    if isinstance(a, np.ndarray):
        check(math.prod(shape))
    if (a.shape != (len(train), *shape) or b.shape != (len(test), *shape)
            or shape[-1] != len(names) or len(set(names)) != len(names)):
        raise ValueError(f'Crop {name} names and shapes disagree: {len(names)}, {a.shape}, {b.shape}')
    for x in (a, b):
        values = x if isinstance(x, np.ndarray) else x.data
        if np.isinf(values).any() or (settings.get('undefined') != 'nan' and np.isnan(values).any()):
            raise ValueError(f'Crop {name} returned nonfinite features')
    return a, b, [f'{name}__ch0__{f}' for f in names], evidence
