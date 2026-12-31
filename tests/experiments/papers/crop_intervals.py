"""UCR Crop intervals, convolution features and shapelets from aeon 1.3.0."""
import numpy as np


def _quant(train, test, settings):
    from aeon.transformations.collection.interval_based import QUANTTransformer
    fitted = QUANTTransformer(**settings).fit(train)
    names = []
    for source, bounds in zip(('raw', 'smoothed_diff1', 'diff2', 'magnitude'), fitted.intervals_):
        for i, (start, stop) in enumerate(bounds.tolist()):
            n = 1 + (stop - start - 1) // settings['quantile_divisor']
            for j in range(n):
                stat = 'median' if n == 1 else f'q{j}_of_{n}' + ('_minus_mean' if j % 2 else '')
                names.append(f'{source}_{i}_{start}_{stop}_{stat}')
    return fitted.transform(train), fitted.transform(test), names


def _interval_names(selector, source):
    names = []
    for i, (start, stop, channel, feature, *dilation) in enumerate(selector.intervals_):
        attributes = (feature.get_features_arguments if hasattr(feature, 'get_features_arguments')
                      else [feature.__name__.removeprefix('row_')])
        prefix = f'{source}_{i}_ch{channel}_{start}_{stop}'
        if dilation:
            prefix += f'_dilation{dilation[0]}'
        names.extend(f'{prefix}_{stat}' for stat in attributes)
    return names


def _forest(name, s, train, y, test, seed, check):
    """Ask aeon to retain each sampled feature before fitting or pruning a tree."""
    from aeon.classification.interval_based import (
        CanonicalIntervalForestClassifier, DrCIFClassifier, TimeSeriesForestClassifier)
    from sklearn.base import BaseEstimator

    width = 0

    class KeepFeatures(BaseEstimator):
        # BaseIntervalForest._fit_estimator masks unused attributes only for actual trees.
        def fit(self, X, y):
            nonlocal width
            width += X.shape[1]
            check(width)
            return self

    cls = {'tsf_random': TimeSeriesForestClassifier, 'cif': CanonicalIntervalForestClassifier,
           'drcif': DrCIFClassifier}[name]
    if name == 'tsf_random' and s['min_interval_length'] == 1:
        # aeon otherwise raises the minimum to three during fitting.
        from .crop_models import _reference
        cls = _reference()._interval_classes()['TSF']
    forest = cls(base_estimator=KeepFeatures(), random_state=seed, n_jobs=1, **s)
    fitted = list(forest._fit_forest(train, y, save_transformed_data=True))
    a = np.empty((len(train), width), dtype=fitted[0].dtype)
    offset = 0
    for i, values in enumerate(fitted):
        a[:, offset:offset + values.shape[1]] = values
        offset += values.shape[1]
        fitted[i] = None
    sources = ('raw', 'diff1', 'periodogram')
    transformed = forest._predict_setup(test)
    b = np.empty((len(test), a.shape[1]), dtype=a.dtype)
    names = []
    for member, selectors in enumerate(forest.intervals_):
        for source, selector, view in zip(sources[:len(selectors)], selectors, transformed,
                                          strict=True):
            values = selector.transform(view)
            ids = _interval_names(selector, f'member{member}_{source}')
            if values.shape[1] != len(ids):
                raise ValueError(f'{name} interval feature count differs for member {member}')
            # The corresponding aeon classifier sets replace_nan=0 before every tree.
            b[:, len(names):len(names) + len(ids)] = np.nan_to_num(values, nan=0, posinf=0, neginf=0)
            names.extend(ids)
    return a, b, names


def _intervals(name, s, train, y, test, seed, check):
    from aeon.transformations.collection.interval_based import RandomIntervals, SupervisedIntervals
    if name == 'random_intervals':
        selector = RandomIntervals(random_state=seed, n_jobs=1, **s)
        a = selector.fit_transform(train)
        check(a.shape[1])
        return a, selector.transform(test), _interval_names(selector, 'raw')
    views = [('raw', None)]
    if name == 'rstsf':
        from aeon.transformations.collection import ARCoefficientTransformer, PeriodogramTransformer
        from aeon.utils.numba.general import first_order_differences_3d
        from sklearn.preprocessing import FunctionTransformer
        lags = int(12 * (train.shape[2] / 100.0) ** 0.25)
        views.extend([
            ('diff1', FunctionTransformer(func=first_order_differences_3d, validate=False)),
            ('periodogram', PeriodogramTransformer()),
            ('ar', ARCoefficientTransformer(order=lags, replace_nan=True)),
        ])
    names, a, fitted = [], [], []
    for source, transform in views:
        x = train if transform is None else transform.fit_transform(train)
        selector = SupervisedIntervals(random_state=seed, n_jobs=1, **s)
        a.append(selector.fit_transform(x, y))
        check(len(names) + a[-1].shape[1])
        names.extend(_interval_names(selector, source))
        fitted.append((transform, selector))
    # Finish all training transformations and interval selection before prediction.
    b = [selector.transform(test if transform is None else transform.transform(test))
         for transform, selector in fitted]
    return np.hstack(a), np.hstack(b), names


def _batched(transform, x):
    """Bound the memory for convolution outputs per call. Keep every sample."""
    for start in range(0, len(x), 256):
        part = np.asarray(transform.transform(x[start:start+256]))
        if start == 0:
            result = np.empty((len(x), part.shape[1]), dtype=part.dtype)
        result[start:start+len(part)] = part
    return result


def _kernels(name, s, train, test, seed, check):
    from aeon.transformations.collection.convolution_based import (
        HydraTransformer, MiniRocket, MultiRocket, Rocket)

    if name == 'multirocket_hydra':
        a, b, ids = _kernels('multirocket', s['multirocket'], train, test, seed, check)
        c, d, more = _kernels('hydra', s['hydra'], train, test, seed,
                              lambda width: check(width + len(ids)))
        return np.column_stack((a, c)), np.column_stack((b, d)), ids + more
    if name == 'rocket':
        check(2 * s['n_kernels'])
    elif name in ('minirocket', 'multirocket'):
        check((s['n_kernels'] // 84) * 84 * (8 if name == 'multirocket' else 1))
    cls = {'rocket': Rocket, 'minirocket': MiniRocket, 'multirocket': MultiRocket,
           'hydra': HydraTransformer}[name]
    transform = cls(random_state=seed, n_jobs=1, **s)
    transform.fit(train)
    if name == 'hydra':
        check(2 * s['n_groups'] * s['n_kernels'] * len(transform._hydra.dilations))
    a, b = _batched(transform, train), _batched(transform, test)
    if name == 'rocket':
        names = [f'rocket_{i}_{stat}' for i in range(s['n_kernels']) for stat in ('ppv', 'max')]
    elif name == 'minirocket':
        names = [f'minirocket_{i}_ppv' for i in range(a.shape[1])]
    elif name == 'multirocket':
        names = [f'multirocket_{source}_{i}_{stat}' for source in ('raw', 'diff1')
                 for stat in ('ppv', 'max_stretch', 'mean_positive', 'mean_positive_index')
                 for i in range(a.shape[1] // 8)]
    else:
        names = [f'hydra_dilation{d}_{source}_{g}_{i}_{stat}'
                 for d in transform._hydra.dilations.tolist() for source in ('raw', 'diff1')
                 for stat in ('sum_max', 'count_min') for g in range(s['n_groups'] // 2)
                 for i in range(s['n_kernels'])]
    return a, b, names


def _shapelets(name, s, train, y, test, seed, check):
    from aeon.transformations.collection.shapelet_based import (
        RandomDilatedShapeletTransform, RandomShapeletTransform)
    cls = RandomShapeletTransform if name == 'shapelets' else RandomDilatedShapeletTransform
    transform = cls(random_state=seed, n_jobs=1, **s).fit(train, y)
    if name == 'shapelets':
        names = [f'{i}_training_{sh[4]}_start_{sh[2]}_length_{sh[1]}_distance'
                 for i, sh in enumerate(transform.shapelets)]
    else:
        _, starts, lengths, dilations, *_ = transform.shapelets_
        names = [f'{i}_start_{start}_length_{length}_dilation_{dilation}_{stat}'
                 for i, (start, length, dilation) in enumerate(zip(starts, lengths, dilations))
                 for stat in ('distance', 'location', 'occurrences')]
    check(len(names))
    return _batched(transform, train), _batched(transform, test), names


def transform_aeon(name, settings, train, y, test, seed, check):
    if name == 'quant':
        return _quant(train, test, settings)
    if name in ('tsf_random', 'cif', 'drcif'):
        return _forest(name, settings, train, y, test, seed, check)
    if name in ('random_intervals', 'supervised_intervals', 'rstsf'):
        return _intervals(name, settings, train, y, test, seed, check)
    if name in ('rocket', 'minirocket', 'multirocket', 'hydra', 'multirocket_hydra'):
        return _kernels(name, settings, train, test, seed, check)
    if name in ('shapelets', 'rdst'):
        return _shapelets(name, settings, train, y, test, seed, check)
    raise ValueError(f'Unsupported Crop aeon view {name}')
