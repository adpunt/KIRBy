"""Additional classifiers for one Crop sequence view, including admitted trajectories."""
from copy import deepcopy
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from . import crop_bakeoff, crop_data, crop_models, crop_views


# Keys describe the executable, independently of the historical archive classifier.
_AEON = {
    'rocket_classifier': ('convolution_based', 'RocketClassifier', dict(n_kernels=10000)),
    'minirocket_classifier': ('convolution_based', 'MiniRocketClassifier',
                              dict(n_kernels=10000, max_dilations_per_kernel=32)),
    'arsenal': ('convolution_based', 'Arsenal',
                dict(n_kernels=2000, n_estimators=25, rocket_transform='rocket')),
    'hydra_classifier': ('convolution_based', 'HydraClassifier', dict(n_groups=64, n_kernels=8)),
    'multirocket_hydra_classifier': ('convolution_based', 'MultiRocketHydraClassifier',
                                     dict(n_groups=64, n_kernels=8)),
    'stc': ('shapelet_based', 'ShapeletTransformClassifier', dict(n_shapelet_samples=10000)),
    'rdst_classifier': ('shapelet_based', 'RDSTClassifier',
                        dict(max_shapelets=10000, proba_normalization=.8, alpha_similarity=.5)),
    'boss_classifier': ('dictionary_based', 'BOSSEnsemble',
                        dict(threshold=.92, min_window=10, max_ensemble_size=500, alphabet_size=4)),
    'cboss_classifier': ('dictionary_based', 'ContractableBOSS',
                         dict(n_parameter_samples=250, max_ensemble_size=50, min_window=10)),
    'tde_classifier': ('dictionary_based', 'TemporalDictionaryEnsemble', dict(
        n_parameter_samples=250, max_ensemble_size=50, min_window=10, randomly_selected_params=50)),
    'weasel_classifier': ('dictionary_based', 'WEASEL',
                          dict(anova=True, bigrams=True, window_inc=2, p_threshold=.05, alphabet_size=4)),
    'elastic_ensemble': ('distance_based', 'ElasticEnsemble', dict(distance_measures='all')),
    'proximity_forest': ('distance_based', 'ProximityForest', dict(n_trees=100, n_splitters=5)),
    'shape_dtw': ('distance_based', 'KNeighborsTimeSeriesClassifier', dict(
        n_neighbors=1, distance='shape_dtw', distance_params=dict(descriptor='identity', reach=15))),
    'hivecote1': ('hybrid', 'HIVECOTEV1', {}),
    'hivecote2': ('hybrid', 'HIVECOTEV2', {}),
    'rist': ('hybrid', 'RISTClassifier', dict(series_transformers='default')),
}
_RELEASE = {'rsf': 'RSF', 'mrsqm': 'MrSQM', 'grail': 'GRAIL', 'signatures_classifier': 'Signatures',
            'signatures_classifier_500': 'signatures_rf500', 'weasel2_ridge': 'WEASEL-2',
            'weasel2_logistic': 'weasel_v2_logistic'}
_SINGLE = {'boss_classifier', 'cboss_classifier', 'weasel_classifier', 'hivecote1',
           'mrsqm', 'grail', 'weasel2_ridge', 'weasel2_logistic'}
_STATS = {
    'catch22_forest': [dict(undefined='training_median', n_estimators=500)],
    'tsfresh_forest': [dict(parameters='efficient', undefined='tsfresh', n_estimators=n)
                       for n in (200, 500)],
    'freshprince': [dict(parameters='comprehensive', undefined='tsfresh', n_estimators=200)],
}
_TEMPLATES = {'nearest_average', 'nearest_medoid', 'nearest_barycenter', 'nearest_position_weighted'}
MODELS = frozenset(set(_AEON) | set(_RELEASE) | set(_STATS) | _TEMPLATES)
OPEN = {'nearest_barycenter': ('init_barycenter', 'max_iters', 'tol'),
        'nearest_position_weighted': ('steepness_per_image', 'midpoint_images')}


def candidates(kind):
    if kind == 'vector':
        return
    if kind != 'sequence':
        raise ValueError('Expected Crop sequence or vector input')
    for name, (_, cls, params) in _AEON.items():
        yield name, dict(aeon='1.3.0', classifier=cls, parameters=deepcopy(params))
    installed = dict(crop_bakeoff.candidates())
    for name, key in _RELEASE.items():
        original = key if key in crop_bakeoff._README else 'bakeoff_' + key
        yield name, dict(installed[original], input='supplied_trajectories')
    for name, variants in _STATS.items():
        for definition in variants:
            yield name, deepcopy(definition)
    for name in ('nearest_average', 'nearest_medoid'):
        for distance in ('euclidean', 'dtw'):
            yield name, dict(distance=distance, tie='numeric_class_order')


def validate(kind, name, settings):
    if kind != 'sequence' or name not in MODELS or not isinstance(settings, dict):
        raise ValueError(f'{name} needs a Crop sequence and classifier settings')
    if name in OPEN and settings.keys() == set(OPEN[name]):
        if name == 'nearest_barycenter':
            if (settings['init_barycenter'] in ('mean', 'medoids', 'random')
                    and crop_views._positive_int(settings['max_iters'])
                    and crop_views._number(settings['tol']) and settings['tol'] >= 0):
                return
            raise ValueError('Check barycenter initialization, iterations and tolerance')
        rate, midpoint = settings['steepness_per_image'], settings['midpoint_images']
        if crop_views._number(rate) and rate > 0 and crop_views._number(midpoint) and midpoint >= 0:
            return
    for key, expected in candidates(kind):
        if key == name:
            if name in _STATS and crop_views._positive_int(settings.get('n_estimators')):
                expected['n_estimators'] = settings['n_estimators']
            if json.dumps(expected, sort_keys=True) == json.dumps(settings, sort_keys=True):
                return
    raise ValueError(f'Incomplete or incompatible Crop classifier settings for {name}')


def validate_width(name, channels):
    if name in _SINGLE and channels != 1:
        raise ValueError(f'{name} accepts one Crop trajectory')


def validate_combination(kind, name, settings, view, split, seed):
    validate(kind, name, settings)
    crop_models._check_seed(seed)
    if split != 'archive' and split not in crop_data.VALIDATION_SPLITS:
        raise ValueError('Keep published Crop resamples separate from general classifiers')


def accepts_nan(name):
    return False


def needs_dense(name):
    return True


def is_source_only(name):
    return False


def _estimator(name, s, seed):
    family, classifier, _ = _AEON[name]
    if metadata.version('aeon') != s['aeon']:
        raise RuntimeError(f"Use aeon {s['aeon']} for the Crop {name} classifier")
    cls = getattr(import_module('aeon.classification.' + family), classifier)
    params = dict(s['parameters'], n_jobs=crop_models._jobs())
    if name != 'shape_dtw':
        params['random_state'] = seed
    obj = cls(**params)
    if bool(obj.get_tag('capability:multivariate')) != (name not in _SINGLE):
        raise ValueError(f'Check installed multivariate support for {name}')
    return obj


def _summaries(name, s, x, y, z):
    """Fill from training before selection. Select jointly over all supplied trajectories."""
    pairs, names, evidence = [], [], {}
    for j in range(x.shape[-1]):
        info = {}
        if name == 'catch22_forest':
            a, b, keys = crop_views._catch('catch22', s, x[:, :, j], z[:, :, j], info)
        else:
            a, b, keys = crop_views._tsfresh(x[:, :, j], y, z[:, :, j], s, False, info)
        pairs.append((a, b))
        names.extend(f'{j}__{k}' for k in keys)
        evidence[str(j)] = info
    train, test = (np.concatenate(parts, axis=1) for parts in zip(*pairs))
    if name == 'tsfresh_forest':
        from tsfresh.transformers.feature_selector import FeatureSelector
        keep = FeatureSelector(ml_task='classification', n_jobs=0).fit(train, y).relevant_features
        if len(keep) == 0:
            raise ValueError('No tsfresh feature selected in this Crop training fold')
        names = [names[i] for i in keep]
        train, test = train[:, keep], test[:, keep]
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError('Missing Crop statistics after training-only replacement')
    return train, test, dict(features=names, replacement=evidence)


def _position_distances(x, reference, s):
    """KIRBy adaptation of the twdtw logistic penalty, measured in images."""
    from scipy.special import expit
    from scipy.spatial.distance import cdist
    index = np.arange(46)
    gap = np.abs(index[:, None]-index[None])
    penalty = expit(s['steepness_per_image']*(gap-s['midpoint_images']))
    distances = np.empty((len(x), len(reference)))
    # Advance all 24 paths for a query together, with fixed first and last images.
    for n, sample in enumerate(x):
        local = cdist(sample.T, reference.transpose(0, 2, 1).reshape(-1, sample.shape[0]))
        local = local.reshape(46, len(reference), 46).transpose(0, 2, 1) + penalty[..., None]
        acc = np.full((47, 47, len(reference)), np.inf)
        acc[0, 0] = 0
        for step in range(2, 93):
            i = np.arange(max(1, step-46), min(step, 47))
            j = step-i
            acc[i, j] = local[i-1, j-1] + np.minimum(
                acc[i-1, j-1], np.minimum(acc[i-1, j], acc[i, j-1]))
        distances[n] = acc[-1, -1]
    return distances


def _nearest(name, s, x, y, z, seed):
    from scipy.spatial.distance import cdist
    from aeon.distances import dtw_pairwise_distance
    from aeon.clustering.averaging import elastic_barycenter_average

    def distance(a, b):
        if name == 'nearest_position_weighted':
            return _position_distances(a, b, s)
        if s.get('distance') == 'euclidean':
            return cdist(a.reshape(len(a), -1), b.reshape(len(b), -1))
        return dtw_pairwise_distance(a, b)

    start = perf_counter()
    classes, templates, indices = np.unique(y), [], []
    for label in classes:
        positions = np.flatnonzero(y == label)
        samples = x[positions]
        if name == 'nearest_medoid':
            best = distance(samples, samples).sum(1).argmin()
            indices.append(int(positions[best]))
            centre = samples[best]
        elif name == 'nearest_barycenter' and len(samples) > 1:
            centre = elastic_barycenter_average(samples, distance='dtw', method='petitjean',
                                                 random_state=seed, **s)
        else:
            centre = samples.mean(0)
        templates.append(centre)
    reference = np.stack(templates)
    ready = perf_counter()
    costs = distance(z, reference)
    if costs.shape != (len(z), len(classes)) or not np.isfinite(costs).all():
        raise ValueError('Invalid Crop class-template distances')
    predicted = classes[costs.argmin(1)]
    return predicted, dict(estimator=name, fit_seconds=ready-start, predict_seconds=perf_counter()-ready,
                           fitted_classes=classes.tolist(), medoid_indices=indices)


def predict(name, settings, x, y, z, seed, *, groups=None):
    validate('sequence', name, settings)
    crop_models._check_seed(seed)
    crop_models._checked_features(name, x, z)
    if x.ndim != 3:
        raise ValueError('Expected a sequence for Crop classification')
    validate_width(name, x.shape[-1])
    y = np.asarray(y)
    if (y.shape != (len(x),) or y.dtype.kind not in 'iu' or y.min() < 0
            or y.max() >= 24 or len(np.unique(y)) < 2):
        raise ValueError('Check the Crop training labels')
    if name in _STATS:
        from aeon.classification.sklearn import RotationForestClassifier
        from sklearn.ensemble import RandomForestClassifier
        start = perf_counter()
        train, test, details = _summaries(name, settings, x, y, z)
        cls = RotationForestClassifier if name == 'freshprince' else RandomForestClassifier
        obj = cls(n_estimators=settings['n_estimators'], random_state=seed, n_jobs=crop_models._jobs())
        obj.fit(train, y)
        ready = perf_counter()
        probabilities = obj.predict_proba(test)
        return crop_models._from_probabilities(probabilities, obj.classes_, len(test),
            dict(estimator=type(obj).__name__, fit_seconds=ready-start,
                 predict_seconds=perf_counter()-ready, **details))
    train, test = (np.ascontiguousarray(v.transpose(0, 2, 1), dtype=float) for v in (x, z))
    if name in _TEMPLATES:
        return _nearest(name, settings, train, y, test, seed)
    if name in _RELEASE:
        if not os.environ.get('TMPDIR'):
            raise ValueError('Set TMPDIR for the isolated Crop classifier')
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'], prefix='crop_classifier_') as tmp:
            return crop_bakeoff._python_predictions(_RELEASE[name], train, y, test, Path(tmp).resolve(),
                                                      seed, supplied_view=True)
    obj = _estimator(name, settings, seed)
    start = perf_counter()
    obj.fit(train, y)
    ready = perf_counter()
    # Several estimators implement their own voting and random tie breaking.
    # The classifier's predicted classes are authoritative.
    predicted = np.asarray(obj.predict(test))
    if (not np.array_equal(obj.classes_, np.unique(y)) or predicted.shape != (len(z),)
            or predicted.dtype.kind not in 'iu' or not np.isin(predicted, obj.classes_).all()):
        raise ValueError('Unexpected Crop classifier output or class order')
    return predicted, dict(estimator=type(obj).__name__, prediction_rule='predict',
                           fitted_classes=obj.classes_.tolist(), fit_seconds=ready-start,
                           predict_seconds=perf_counter()-ready)
