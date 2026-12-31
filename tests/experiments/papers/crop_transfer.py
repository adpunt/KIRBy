"""Crop comparisons outside the shared model list and the 2024 Bake off."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from . import crop_difftw, crop_networks


_TABULAR = {
    'tabicl': dict(package='tabicl', version='0.1.3', checkpoint='jingang/TabICL-clf',
                   revision='eaf789a9b25ee8486d6f48997ba076f850bbc30b',
                   filename='tabicl-classifier-v1.1-0506.ckpt',
                   sha256='cd0296d7eacd4f8fb502be3e3a92900a2b0071faf8a9f6cd323a13afcb641ace'),
    'tabpfn': dict(package='tabpfn', version='2.2.1', checkpoint='Prior-Labs/TabPFN-v2-clf',
                   revision='275f19d2add9c2c0de38f9ebaded3856599fa2e7',
                   filename='tabpfn-v2-classifier-finetuned-zk73skhh.ckpt',
                   sha256='cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49',
                   wrapper='ManyClassClassifier', extensions_version='0.1.6'),
}
_DISTANCES = {
    'knn1_ed': dict(distance='squared_euclidean', tie='source_position'),
    'knn1_dtw': dict(distance='dtw', window='unrestricted', tie='source_position'),
    'knn1_dtw_cv': dict(distance='dtw', window='training_leave_one_out', percent=list(range(101)),
                        radius='ceil', tie='source_position', window_tie='smallest'),
}
_ROCKET = 'multirocket_ridge'
_PUBLIC = 'multirocket_source'
_TWIESN = dict(revision=crop_networks.DL_REVISION, validation_fraction=0.2, leak=0.1,
               spectral_radii=[0.55, 0.9, 2.0, 5.0], hidden=100,
               # Connectivity, input scaling and ridge penalty in the authors' Crop branch.
               combinations=[[0.5, 1.0, 0.0], [0.5, 2.0, 0.05], [0.1, 2.0, 0.05]])
MODELS = frozenset((*_TABULAR, *_DISTANCES, 'knn1_difftw', _ROCKET, _PUBLIC, 'twiesn', *crop_networks.SETTINGS))


def candidates(kind):
    if kind == 'vector':
        yield from deepcopy(_TABULAR).items()
    elif kind == 'sequence':
        yield from deepcopy(_DISTANCES).items()
        yield from crop_difftw.candidates()
        yield from deepcopy(crop_networks.SETTINGS).items()
        yield 'twiesn', deepcopy(_TWIESN)
        # The separate authors' 128-dataset file also gives 20K at resample 0.
        for count in (10000, 20000, 50000, 100000):
            yield _ROCKET, dict(requested_features=count, n_kernels=count // 8,
                                n_features_per_kernel=4, max_dilations_per_kernel=32,
                                alphas_logspace=[-3, 3, 10], revision='aeon==1.3.0')
            source = dict(requested_features=count, n_kernels=count // 8,
                          n_features_per_kernel=4, max_dilations_per_kernel=32,
                          revision='3ccaa4f8ed11769b904af885e17018c39c89a2ac',
                          code_sha256='b356265e5f6c52f7fc950c868de6ddbe8189302e952dca8bd0482fdfa4df6c73')
            yield _PUBLIC, dict(source, classifier='ridge', alphas_logspace=[-3, 3, 10])
            yield _PUBLIC, dict(source, classifier='logistic', max_epochs=200, minibatch_size=256,
                                validation_size=2048, learning_rate=0.0001, patience_lr=5, patience=10)
    else:
        raise ValueError('Expected sequence or vector input')


def is_source_only(name):
    return name == _PUBLIC


def accepts_nan(name):
    return name == 'tabpfn'


def needs_dense(name):
    return True


def validate(kind, name, settings):
    for key, values in candidates(kind):
        if name == key and json.dumps(values, sort_keys=True) == json.dumps(settings, sort_keys=True):
            return
    raise ValueError(f'Unsupported Crop {kind} model or settings for {name}')


def validate_combination(kind, name, settings, view, split, seed):
    validate(kind, name, settings)
    if is_source_only(name) and (view != 'raw' or split not in ('archive', 'multirocket')):
        raise ValueError('The published MultiRocket script expects the archive or its numbered splits')


def validate_width(name, channels):
    if name == 'knn1_difftw' and channels != 1:
        raise ValueError('DiffTW aligns two univariate Crop signals')
    if channels == 1 and name in ('breizh_lstm', 'breizh_starrnn'):
        raise ValueError(f'{name} applies LayerNorm to a single value and loses the entire signal')
    if channels and name == 'breizh_omniscalecnn' and channels * sum((1, 2, 3, 5, 7, 11)) > 1024:
        raise ValueError('BreizhCrops OmniScaleCNN would construct convolutions with zero filters')


@lru_cache(maxsize=64)
def _training_count(split, partition):
    from . import crop_data

    if split == 'archive':
        return crop_data.FILES[0][1]
    train, _ = crop_data.indices(crop_data.load_for_split(split), split, json.loads(partition))
    return len(train)


def tabpfn_limit(view, settings, split, partition):
    """Check the published interface before extracting features. Recheck fitted widths below."""
    count = _training_count(split, json.dumps(partition, sort_keys=True))
    if count > 10000:
        return f'TabPFN 2.2.1 allows 10,000 training samples. This partition contains {count}'
    # Widths follow from the frozen encoders and the 46-step Crop views.
    # For the forests even one interval per tree exceeds the limit.
    too_wide = view in {
        'ed_training', 'dtw_training', 'tsfresh_all', 'tsf_random', 'cif', 'drcif',
        'rocket', 'minirocket', 'multirocket', 'hydra', 'multirocket_hydra',
        'moment', 'chronos2', 'tirex', 'tivit_h', 'ticonvnext', 'inceptiontime',
    }
    if view in ('mantis', 'mantisv2'):
        too_wide = settings['reduction'] == 'combined'
    if view == 'quant':
        too_wide = settings['quantile_divisor'] == 2
    if too_wide:
        return f'TabPFN 2.2.1 allows 500 features. The complete {view} view exceeds this width'
    return None


def _tabular(name, s, shape, seed):
    if name == 'tabpfn' and (shape[0] > 10000 or shape[1] > 500):
        raise ValueError(f'TabPFN 2.2.1 allows 10,000 samples and 500 features. Requested {shape}')
    if importlib.metadata.version(s['package']) != s['version']:
        raise ValueError(f"Expected {name}=={s['version']}")
    if not os.environ.get('KIRBY_CROP_WEIGHTS'):
        raise ValueError('Supply KIRBY_CROP_WEIGHTS for the tabular checkpoint')
    path = (Path(os.environ['KIRBY_CROP_WEIGHTS']) / ('models--' + s['checkpoint'].replace('/', '--'))
            / 'snapshots' / s['revision'] / s['filename'])
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != s['sha256']:
            raise ValueError(f'Unexpected checkpoint at {path}')
    if name == 'tabicl':
        from tabicl import TabICLClassifier
        return TabICLClassifier(model_path=path, allow_auto_download=False, random_state=seed)
    if importlib.metadata.version('tabpfn-extensions') != s['extensions_version']:
        raise ValueError(f"Expected tabpfn-extensions=={s['extensions_version']}")
    os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
    from tabpfn import TabPFNClassifier
    from tabpfn_extensions.many_class import ManyClassClassifier
    return ManyClassClassifier(TabPFNClassifier(model_path=path, random_state=seed), random_state=seed)


def _multirocket(s, x, y, z, seed):
    from aeon.transformations.collection.convolution_based import MultiRocket
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if importlib.metadata.version('aeon') != '1.3.0':
        raise ValueError('MultiRocket comparison requires aeon 1.3.0')
    model = make_pipeline(MultiRocket(n_kernels=s['n_kernels'], random_state=seed,
                                      n_features_per_kernel=s['n_features_per_kernel'],
                                      max_dilations_per_kernel=s['max_dilations_per_kernel']),
                          StandardScaler(), RidgeClassifierCV(alphas=np.logspace(*s['alphas_logspace'])))
    start = perf_counter()
    model.fit(x.transpose(0, 2, 1), y)
    ready = perf_counter()
    pred = model.predict(z.transpose(0, 2, 1))
    return pred, dict(fit_seconds=ready-start, predict_seconds=perf_counter()-ready,
                      n_features=int(model[1].n_features_in_))


def _published_multirocket(s, x, y, z, seed):
    """Use the published kernels with both the paper's ridge and main_ucr.py's logistic fit."""
    import numba
    import torch
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from . import crop_sources

    @numba.njit
    def seed_kernels(value):
        np.random.seed(value)

    if x.shape[-1] != 1 or z.shape[-1] != 1:
        raise ValueError('The original MultiRocket transform expects one channel')
    x, z = (np.ascontiguousarray(a[:, :, 0], dtype=np.float64) for a in (x, z))
    files = ('multirocket/logistic_regression.py', 'multirocket/multirocket.py')
    with crop_sources.modules('MultiRocket', files, s['code_sha256']) as src:
        published = src['multirocket.multirocket']
        np.random.seed(seed)
        seed_kernels(seed)
        torch.manual_seed(seed)
        start = perf_counter()
        def params(a):
            return published.fit(a, num_features=s['n_kernels'],
                                 max_dilations_per_kernel=s['max_dilations_per_kernel'])
        raw, diff = params(x), params(np.diff(x))
        def transform(a):
            return np.nan_to_num(published.transform(a, np.diff(a), raw, diff,
                                                     s['n_features_per_kernel']))
        train = transform(x)
        if s['classifier'] == 'ridge':
            # Modern scikit-learn has removed the old normalize=False argument.
            fit = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(*s['alphas_logspace'])))
        else:
            settings = {k: s[k] for k in ('max_epochs', 'minibatch_size', 'validation_size',
                                         'learning_rate', 'patience_lr', 'patience')}
            fit = published.LogisticRegression(num_features=train.shape[1], **settings)
        fit.fit(train, y)
        ready = perf_counter()
        pred = fit.predict(transform(z))
        return pred, dict(fit_seconds=ready-start, predict_seconds=perf_counter()-ready,
                          n_features=train.shape[1], classifier=s['classifier'],
                          device=str(getattr(fit, 'device', 'cpu')))


def _nearest(train, y, test, radius, *, omit_self=False, groups=None):
    """Break equal distances in source order, including in leave-one-out validation."""
    from scipy.spatial.distance import cdist

    result = np.empty(len(test), dtype=np.int64)
    for i in range(0, len(test), 128):
        query = test[i:i+128]
        if radius == 0:
            d = cdist(query.reshape(len(query), -1), train.reshape(len(train), -1), 'sqeuclidean')
        else:
            from aeon.distances import dtw_pairwise_distance
            # aeon takes the integer part of window * length. Use the integer
            # radius specified by UCR, including at percentage boundaries.
            window = None if radius >= train.shape[1] else (radius + 0.5) / train.shape[1]
            d = dtw_pairwise_distance(query.transpose(0, 2, 1), train.transpose(0, 2, 1), window=window)
        if omit_self:
            if groups is None:
                idx = np.arange(len(query))
                d[idx, i + idx] = np.inf
            else:
                d[groups[i:i+len(query), None] == groups[None, :]] = np.inf
        if not np.isfinite(d.min(axis=1)).all():
            raise ValueError('No finite training neighbor for a Crop sample')
        result[i:i+len(query)] = y[d.argmin(axis=1)]
    return result


def _distance(name, s, x, y, z, groups):
    start = perf_counter()
    radius = 0 if name == 'knn1_ed' else x.shape[1]
    info = {}
    if name == 'knn1_dtw_cv':
        scores = {}
        for percent in s['percent']:
            r = (x.shape[1] * percent + 99) // 100
            if r not in scores:
                p = _nearest(x, y, x, r, omit_self=True, groups=groups)
                scores[r] = int(np.sum(y == p))
        radius = max(scores, key=scores.get)
        info['training_correct_by_radius'] = scores
    ready = perf_counter()
    pred = _nearest(x, y, z, radius)
    return pred, dict(info, radius=radius, fit_seconds=ready-start, predict_seconds=perf_counter()-ready)


def _twiesn(s, x, y, z, seed, groups):
    """The large-dataset settings in dl-4-tsc. Retain the best validation fit."""
    from scipy import sparse
    from sklearn.linear_model import Ridge

    start = perf_counter()
    rng = np.random.RandomState(seed)
    tr, va = crop_networks.validation(y, s['validation_fraction'], seed, groups)
    size = s['hidden']
    best = -1

    def features(values, win, weights):
        state = np.zeros((len(values), size))
        states = np.empty((*values.shape[:2], size))
        for j in range(values.shape[1]):
            proposed = np.tanh(values[:, j, :] @ win.T + state @ weights.T)
            state = (1-s['leak']) * state + s['leak'] * proposed
            states[:, j] = state
        return np.concatenate([values, states], axis=2).reshape(-1, size + values.shape[-1])

    def classify(values, win, weights, estimator):
        scores = estimator.predict(features(values, win, weights))
        return scores.reshape(len(values), values.shape[1], 24).mean(1).argmax(1)

    for density, scale, alpha in s['combinations']:
        for rho in s['spectral_radii']:
            win = (rng.rand(size, x.shape[-1])-0.5) / scale
            weights = sparse.random(size, size, density=density, random_state=rng).toarray()
            weights[weights > 0] -= 0.5
            weights *= rho / np.abs(np.linalg.eigvals(weights)).max()
            model = Ridge(alpha=alpha).fit(features(x[tr], win, weights),
                                          np.repeat(np.eye(24)[y[tr]], x.shape[1], axis=0))
            correct = int(np.sum(classify(x[va], win, weights, model) == y[va]))
            if correct > best:
                chosen = win, weights, model
                choice = dict(density=density, scale=scale, alpha=alpha, rho=rho)
                best = correct
    ready = perf_counter()
    pred = classify(z, *chosen)
    return pred, dict(fit_seconds=ready-start, predict_seconds=perf_counter()-ready,
                      validation_correct=best, selected=choice)


def predict(name, settings, X_train, y_train, X_test, seed, *, groups=None):
    from .crop_models import _from_probabilities

    x, y, z, s = X_train, y_train, X_test, settings
    validate('sequence' if x.ndim == 3 else 'vector', name, s)
    validate_width(name, x.shape[-1] if x.ndim == 3 else None)
    if name in _DISTANCES:
        return _distance(name, s, x, y, z, groups)
    if name == 'knn1_difftw':
        return crop_difftw.predict(s, x, y, z, seed)
    if name == _ROCKET:
        return _multirocket(s, x, y, z, seed)
    if name == _PUBLIC:
        return _published_multirocket(s, x, y, z, seed)
    if name in _TABULAR:
        start = perf_counter()
        model = _tabular(name, s, x.shape, seed)
        model.fit(x, y)
        ready = perf_counter()
        proba = model.predict_proba(z)
        meta = dict(fit_seconds=ready-start, predict_seconds=perf_counter()-ready)
        if name == 'tabicl':
            meta['device'] = str(model.device_)
        else:
            # ManyClassClassifier discards the clones after prediction. Report
            # how the installed TabPFN resolves their device argument.
            from tabpfn.base import infer_devices
            meta['device'] = [str(d) for d in infer_devices(model.estimator.device)]
            meta['device_source'] = 'tabpfn.base.infer_devices'
        return _from_probabilities(proba, model.classes_, len(z), meta)
    if s.get('revision') in (crop_networks.DL_REVISION, crop_networks.CF_REVISION):
        x, z = (crop_networks.standardize_series(a, revision=s['revision']) for a in (x, z))
    if name == 'twiesn':
        return _twiesn(s, x, y, z, seed, groups)
    return crop_networks.predict(name, s, x, y, z, seed, groups, epochs=s['epochs'])
