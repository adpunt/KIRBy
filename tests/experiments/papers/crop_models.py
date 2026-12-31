"""UCR Crop classifiers. Each call fits a new model on one complete view.

The per-series list comes from the repository's executable settings table.
The historical Bake off classifiers have their own versions and label order.
No comparison reads a previously fitted model or a saved score.
"""
from copy import deepcopy
from functools import lru_cache
import json
import os
from time import perf_counter
from types import FunctionType
import warnings

from . import crop_bakeoff


_NAMES = {
    'DNN, flattened': 'dnn', 'MLP (Wang 2017), flattened': 'wang_mlp',
    'Attention pooling': 'attention', 'FCN': 'fcn', 'ResNet': 'resnet',
    'Gohr ResNet': 'gohr_resnet', 'Inception / InceptionTime': 'inception',
    'LITE / LITETime': 'lite', 'LSTM': 'lstm', 'GRU': 'gru',
    'Transformer': 'transformer', 'TSF': 'tsf', 'RISE': 'rise',
    'STSF': 'stsf', 'R-STSF': 'rstsf', 'CIF': 'cif', 'DrCIF': 'drcif',
    'QUANT': 'quant',
}
_INTERVALS = {'tsf': 'TSF', 'rise': 'RISE', 'stsf': 'STSF', 'rstsf': 'R-STSF',
              'cif': 'CIF', 'drcif': 'DrCIF'}
_DNN = dict(hidden_sizes=[256, 128, 64], dropout=0.2, lr=0.001,
            epochs=200, batch_size=256, patience=20)
_FLAT = ('dnn', 'wang_mlp', 'wang_mlp_tsai')
_SVM_GRID = ('ts2vec_svm', 'moment_svm')
_PENALTIES = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]
_VECTORS = (
    ('rf', dict(n_estimators=100, max_features='sqrt')),
    ('random_forest', dict(n_estimators=100, max_features='sqrt')),
    ('random_forest', dict(n_estimators=200, max_features='sqrt')),
    ('lightgbm', dict(n_estimators=100)),
    ('xgboost', dict(n_estimators=100, colsample_bytree=0.5)),
    ('svm', dict(kernel='rbf', C=1.0, gamma='scale', probability=True)),
    ('ts2vec_svm', dict(kernel='rbf', gamma='scale', cv=5, max_iter=10_000_000,
                        C=[*_PENALTIES, 'inf'], fallback_C='inf')),
    ('moment_svm', dict(kernel='rbf', gamma='scale', cv=5, max_iter=10_000_000,
                        C=_PENALTIES, fallback_C=100_000)),
    ('ridge_cv', dict(alphas_logspace=[-3, 3, 10], with_mean=False)),
    ('extra_trees', dict(n_estimators=200, max_features=0.1, criterion='entropy')),
    ('rotation_forest', dict(n_estimators=200)),
    ('logistic_regression', dict(max_iter=1000, scale=True)),
    ('logistic_regression', dict(max_iter=500, scale=True)),
    ('knn1', dict(n_neighbors=1)),
)


@lru_cache(maxsize=1)
def registered_series():
    """Store each registered estimator's actual fixed parameters in its fit identity."""
    from kirby.models import ts_defaults
    return {key: deepcopy(entry['classifier'].args[2])
            for key, entry in ts_defaults.PER_SERIES_MODELS.items()
            if entry['tier'] == 'per_series'}


def full(kind):
    """Use the current Full registry. Sample and width restrictions apply per fit."""
    if kind == 'sequence':
        from kirby.models.ts_defaults import default_models_for
        return {name: deepcopy(registered_series()[name]) for name in default_models_for('per_series')}
    _check_kind(kind)
    from kirby.find_best_hybrid import AUTO_SELECTED_TIERS, DEFAULT_MODELS
    vector = dict(_VECTORS, dnn=_DNN)
    return {key: deepcopy(vector[key]) for key, entry in DEFAULT_MODELS.items()
            if entry['tier'] in AUTO_SELECTED_TIERS}


def svm_limit(count, strategy=None):
    from kirby.find_best_hybrid import DEFAULT_MODELS, _STRATEGY_MAX_SAMPLES
    limit = DEFAULT_MODELS['svm']['_max_samples']
    limit = min(limit, _STRATEGY_MAX_SAMPLES.get(('svm', strategy), limit))
    if count > limit:
        return f'KIRBy SVM allows {limit:,} training samples. This split has {count:,}'


@lru_cache(maxsize=1)
def _reference():
    """Import the constructors without starting a run or changing worker policy."""
    # Importing the standalone script changes two environment flags and warnings.
    # Keep the caller's settings in the planner and in other experiments.
    names = ('NUMBA_DISABLE_CUDA', 'KMP_DUPLICATE_LIB_OK')
    unset = [k for k in names if k not in os.environ]
    try:
        with warnings.catch_warnings():
            from ..framework import f41_per_series_model_scores as reference
    finally:
        for key in unset:
            os.environ.pop(key, None)
    return reference


def shared_configuration(model, config):
    """Map one labelled comparison to its numeric model settings."""
    ref = _reference()
    if (not isinstance(model, str) or model not in ref.MODELS
            or not isinstance(config, dict) or config.keys() != ref.MODELS[model]['rows'].keys()):
        raise ValueError('Unknown or incomplete Crop model configuration')
    try:
        values = ref._jsonable(ref.resolve(model, config))
    except (KeyError, TypeError) as exc:
        raise ValueError(f'Unknown setting for {model}') from exc
    if ref.MODELS[model]['family'] == 'transform':
        return 'random_forest', dict(n_estimators=100, max_features='sqrt')
    name = _NAMES[model]
    if name == 'dnn':
        values = deepcopy(_DNN)
    elif name == 'quant':
        values = dict(n_estimators=values['trees (extra trees)'],
                      max_features=values['features per split'],
                      interval_depth=values['interval depth'],
                      quantile_divisor=values['quantile divisor'])
    elif name == 'fcn':
        values = dict(epochs=values['epochs'], filters=values['filters'],
                      kernels=values['kernels'], batch_size=values['batch'],
                      predict_batch_size=values['batch'],
                      learning_rate=values['optimizer']['lr'], adam_eps=values['optimizer']['eps'])
    return name, values


def _check_kind(kind):
    if kind not in ('sequence', 'vector'):
        raise ValueError('Expected a Crop sequence or vector')


def candidates(kind):
    """Yield every model and setting from the relevant tables, without choosing a fit."""
    _check_kind(kind)
    ref = _reference()
    for label, name in _NAMES.items():
        if kind == 'sequence' or name in _FLAT:
            for config in ref.expand(ref.MODELS[label]['rows'], 'cross'):
                _, settings = shared_configuration(label, config)
                yield name, deepcopy(settings) if name == 'wang_mlp' else settings
                if name == 'wang_mlp' and settings['optimizer']['name'] == 'adamw':
                    # The table labels this option as tsai Adam. Its executed
                    # PyTorch settings differ from fastai's Adam update.
                    optimizer = dict(name='fastai_adam', lr=0.001, betas=[0.9, 0.99],
                                     eps=1e-5, wd=0.01, bias_wd=0.0, schedule=None)
                    yield 'wang_mlp_tsai', dict(settings, optimizer=optimizer)
    if kind == 'vector':
        yield from deepcopy(_VECTORS)
    else:
        yield from deepcopy(registered_series()).items()
        yield from crop_bakeoff.candidates()


def is_source_only(name):
    return name in crop_bakeoff.CLASSIFIERS


def needs_dense(name):
    return name in _FLAT or name in ('logistic_regression', 'rotation_forest')


def accepts_nan(name):
    return name in ('rf', 'random_forest', 'extra_trees', 'lightgbm', 'xgboost')


def _key(name, values):
    # Explicit fit lengths can also be used for isolated crash checks.
    masked = dict(values)
    for field in ('n_estimators', 'epochs', 'trees'):
        if field in masked:
            if type(masked[field]) is not int or masked[field] <= 0:
                raise ValueError(f'{name} requires a positive integer for {field}')
            masked[field] = None
    return name, json.dumps(masked, sort_keys=True, allow_nan=False)


@lru_cache(maxsize=2)
def _supported(kind):
    return frozenset(_key(name, values) for name, values in candidates(kind))


def validate(kind, name, settings):
    """Reject missing or ineffective settings while the sweep is still closed."""
    _check_kind(kind)
    if not isinstance(name, str) or not isinstance(settings, dict) or not settings:
        raise ValueError('Supply a Crop model and all its settings')
    try:
        if (_key(name, settings) in _supported(kind)
                and json.loads(json.dumps(settings, allow_nan=False)) == settings):
            return
    except TypeError as exc:
        raise ValueError(f'Expected JSON settings for {name}') from exc
    raise ValueError(f'Unsupported {kind} model or settings for {name}')


def _check_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Supply the seed as an unsigned 32-bit integer')


def validate_combination(kind, name, settings, view, split, seed):
    validate(kind, name, settings)
    _check_seed(seed)
    if is_source_only(name):
        if view != 'raw' or not ((split == 'archive' and seed == 0)
                                 or (split == 'bakeoff' and seed in range(1, 30))):
            raise ValueError('Use the raw archive with seed 0 or the numbered Crop resample')


def _jobs():
    """Stay inside the worker allocation, including on a single-CPU check."""
    return max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))


def _vector_model(name, settings, seed, y, groups):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    parallel = dict(random_state=seed, n_jobs=_jobs())
    if name in ('rf', 'lightgbm', 'xgboost', 'svm'):
        from kirby.find_best_hybrid import _resolve_models
        if name == 'svm' and (reason := svm_limit(len(y))):
            raise ValueError(reason)
        estimator = _resolve_models([name], 'classification', n_samples=len(y))[name]
        if name in ('lightgbm', 'xgboost') and type(estimator).__name__ == 'RandomForestClassifier':
            raise ImportError(f'The Crop {name} comparison requires the named package')
        options = {'random_state': seed} if name == 'svm' else parallel
        return estimator.set_params(**settings, **options)
    if name == 'random_forest':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**settings, **parallel)
    if name == 'extra_trees':
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(**settings, **parallel)
    if name == 'rotation_forest':
        from aeon.classification.sklearn import RotationForestClassifier
        return RotationForestClassifier(**settings, **parallel)
    if name == 'logistic_regression':
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=settings['max_iter'], random_state=seed))
    if name == 'knn1':
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(**settings)
    if name == 'ridge_cv':
        import numpy as np
        from sklearn.linear_model import RidgeClassifierCV
        return make_pipeline(StandardScaler(with_mean=settings['with_mean']),
                             RidgeClassifierCV(alphas=np.logspace(*settings['alphas_logspace'])))
    if name in _SVM_GRID:
        import numpy as np
        from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
        from sklearn.svm import SVC

        fallback = settings['fallback_C']
        svm = SVC(C=np.inf if fallback == 'inf' else fallback,
                  gamma=settings['gamma'], kernel=settings['kernel'])
        if len(y) // len(np.unique(y)) < 5 or len(y) < 50:
            return svm
        # Crop's 7,200 training samples all enter the published comparison.
        # Keep every training sample on larger KIRBy folds too.
        cv = settings['cv']
        if groups is not None:
            cv = list(StratifiedGroupKFold(n_splits=cv).split(y, y, groups))
        values = [np.inf if c == 'inf' else c for c in settings['C']]
        return GridSearchCV(svm, {'C': values, 'max_iter': [settings['max_iter']]},
                            cv=cv, n_jobs=_jobs(), error_score='raise')
    raise ValueError(f'Unknown Crop vector model {name}')


def _sequence_model(name, settings, seed):
    from kirby.find_best_hybrid import _resolve_models
    # _resolve_models calls ts_defaults.build_model with these explicit values.
    params = dict(settings, random_state=seed)
    if name == 'quant' or name.startswith('quant_') or settings.get('transform'):
        params['n_jobs'] = _jobs()
    return _resolve_models([name], 'classification', input_kind='per_series',
                           model_settings=params)[name]


def _interval_model(name, settings, seed):
    import numpy as np
    from aeon.classification import interval_based as ib

    kw = dict(n_estimators=settings['trees'], random_state=seed, n_jobs=_jobs())
    if name in ('tsf', 'stsf'):
        min_len = settings['min interval']
        if min_len < 3:
            # These two constructors preserve the requested length below aeon's floor.
            cls = _reference()._interval_classes()[_INTERVALS[name]]
        else:
            cls = ib.TimeSeriesForestClassifier if name == 'tsf' else ib.SupervisedTimeSeriesForest
        return cls(min_interval_length=min_len, **kw)
    if name == 'rise':
        return ib.RandomIntervalSpectralEnsembleClassifier(
            min_interval_length=settings['min interval'], **kw)
    if name == 'rstsf':
        kind, max_features = settings['base trees']
        return _reference()._interval_classes()['RSTSF'](
            n_intervals=50, base_trees=kind, base_max_features=max_features, **kw)
    if name == 'cif':
        length = settings['max interval']
        return ib.CanonicalIntervalForestClassifier(
            max_interval_length=np.inf if length == 'inf' else length, **kw)
    if name == 'drcif':
        return ib.DrCIFClassifier(**kw)
    raise ValueError(f'Unknown Crop interval model {name}')


def _tsai_optimizer(params, options):
    """Use fastai's Adam settings on the three-layer flattened MLP."""
    from torch.optim import AdamW
    # All trainable tensors are Linear weights (2D) or biases (1D).
    weights = [p for p in params if p.ndim == 2]
    biases = [p for p in params if p.ndim == 1]
    if not weights or not biases or len(weights) + len(biases) != len(params):
        raise ValueError('The tsai optimizer requires dense MLP weights and biases')
    groups = [dict(params=weights, weight_decay=options['wd']),
              dict(params=biases, weight_decay=options['bias_wd'])]
    return AdamW(groups, lr=options['lr'], betas=tuple(options['betas']), eps=options['eps'])


def _network(settings, train, labels, test, seed, groups):
    """Use the per-series training function with a private seed and validation split."""
    import numpy as np
    from sklearn.model_selection import GroupShuffleSplit

    ref = _reference()
    train = np.ascontiguousarray(train, dtype=np.float32)
    test = np.ascontiguousarray(test, dtype=np.float32)
    # Bind per-fit settings locally. Other fits keep their original random state.
    fn = ref.fit_network
    environment = dict(fn.__globals__, SEED=seed, progress=lambda **kwargs: None)
    if settings.get('optimizer', {}).get('name') == 'fastai_adam':
        environment['_make_optimizer'] = _tsai_optimizer
    if groups is not None:
        def split(y, fraction, member_seed):
            splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=member_seed)
            return next(splitter.split(y, y, groups))
        environment['_split_val'] = split
    fit = FunctionType(fn.__code__, environment, fn.__name__, fn.__defaults__, fn.__closure__)
    device = ref._device()
    # A complete Crop fit has all 24 classes. The same helper also handles
    # selected-feature checks whose synthetic samples omit some codes.
    order, encoded = np.unique(labels, return_inverse=True)
    start = perf_counter()
    probabilities, metadata = fit(settings, train, encoded, test, len(order), settings['epochs'],
                                  float('inf'), device)
    metadata['fit_seconds'] = perf_counter() - start - metadata['predict_seconds']
    metadata['device'] = str(device)
    return _from_probabilities(probabilities, order, test.shape[0], metadata)


def _fcn_probabilities(estimator, test):
    """Match F41's softmax on the fit device in training-sized batches."""
    import numpy as np
    ref = _reference()
    size = min(estimator.predict_batch_size, estimator.training_info_['batch_used'])
    device = estimator._device()
    blocks = []
    for start in range(0, len(test), size):
        x = np.ascontiguousarray(test[start:start + size].transpose(0, 2, 1), dtype=np.float32)
        blocks.append(ref._predict_net(estimator.model_, x, False, device, bs=size))
    return np.concatenate(blocks)


def _from_probabilities(probabilities, order, n_test, metadata):
    """Keep tie breaking in the estimator's class order before returning numeric order."""
    import numpy as np
    order = np.asarray(order)
    p = np.asarray(probabilities)
    if (order.ndim != 1 or order.dtype.kind not in 'iu' or not len(order)
            or len(np.unique(order)) != len(order) or order.min() < 0 or order.max() >= 24
            or p.shape != (n_test, len(order)) or p.dtype.kind not in 'fiu'
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1)):
        raise ValueError('Invalid Crop class order or probabilities')
    aligned = np.zeros((n_test, 24), dtype=p.dtype)
    aligned[:, order] = p
    missing = np.setdiff1d(np.arange(24), order)
    metadata.update(probabilities=aligned, prediction_order=order.tolist() + missing.tolist())
    return order[p.argmax(axis=1)], metadata


def _checked_features(name, train, test):
    import numpy as np
    from scipy.sparse import issparse
    if (train.ndim not in (2, 3) or test.ndim != train.ndim
            or train.shape[1:] != test.shape[1:] or train.shape[-1] == 0
            or (train.ndim == 3 and train.shape[1] != 46)
            or not train.shape[0] or not test.shape[0]):
        raise ValueError('Expected aligned, nonempty Crop features')
    for data in (train, test):
        if issparse(data) and needs_dense(name):
            raise ValueError(f'{name} needs a dense matrix of Crop features')
        arr = data.data if issparse(data) else np.asarray(data)
        if arr.dtype.kind not in 'fiub' or np.isinf(arr).any():
            raise ValueError('Invalid Crop features')
        if np.isnan(arr).any() and (not accepts_nan(name) or issparse(data)):
            raise ValueError(f'{name} cannot use missing values in this view')


def predict(name, settings, X_train, y_train, X_test, seed, *, groups=None):
    """Return one class code per test sample, plus independent timing evidence."""
    import numpy as np
    _check_seed(seed)
    kind = 'sequence' if X_train.ndim == 3 else 'vector'
    validate(kind, name, settings)
    _checked_features(name, X_train, X_test)
    y = np.asarray(y_train)
    if (y.shape != (X_train.shape[0],) or y.dtype.kind not in 'iu'
            or y.min() < 0 or y.max() >= 24 or len(np.unique(y)) < 2):
        raise ValueError('Expected one Crop code per training sample and at least two classes')
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != y.shape or len(np.unique(groups)) < 2:
            raise ValueError('Expected at least two training groups and one group per sample')
    train, test = X_train, X_test
    if name == 'lightgbm':
        from scipy.sparse import issparse
        # The word views store integer counts. LightGBM's CSR interface
        # requires floating-point values, including for prediction.
        train, test = (a.astype(np.float64, copy=False)
                       if issparse(a) and a.dtype not in (np.float32, np.float64) else a
                       for a in (train, test))
    registered = kind == 'sequence' and name in registered_series()
    if kind == 'sequence' and not registered and name not in ('quant', 'fcn'):
        train, test = train.transpose(0, 2, 1), test.transpose(0, 2, 1)
    if is_source_only(name):
        if groups is not None:
            raise ValueError('The published Crop comparison has its own split')
        return crop_bakeoff.predict(name, train, y, test, seed)
    if name in _FLAT:
        train = train.reshape(train.shape[0], -1)
        test = test.reshape(test.shape[0], -1)
        if name != 'dnn':
            train, test = train[:, None, :], test[:, None, :]

    if name == 'dnn':
        from kirby.models.dnn import DNNClassifier
        estimator = DNNClassifier(random_state=seed, **settings)
    elif registered or name in ('fcn', 'quant'):
        estimator = _sequence_model(name, settings, seed)
    elif name in _INTERVALS:
        estimator = _interval_model(name, settings, seed)
        train, test = train.astype(np.float64), test.astype(np.float64)
    elif name in _NAMES.values() or name == 'wang_mlp_tsai':
        return _network(settings, train, y, test, seed, groups)
    else:
        estimator = _vector_model(name, settings, seed, y, groups)

    start = perf_counter()
    estimator.fit(train, y, **({'groups': groups} if name == 'dnn' or registered else {}))
    meta = dict(fit_seconds=perf_counter() - start, estimator=type(estimator).__name__)
    if registered and hasattr(estimator, 'device_'):
        meta['device'] = str(estimator.device_)
    if name == 'fcn':
        meta['training'] = estimator.training_info_
        meta['device'] = meta['predict_device'] = str(estimator._device())
    if name == 'dnn':
        # Preserve the published-split comparison's CPU predictions after fitting.
        meta['device'] = str(next(estimator.model_.parameters()).device)
        meta['predict_device'] = 'cpu'
        estimator.model_ = estimator.model_.cpu()
    if name in _SVM_GRID:
        selected = getattr(estimator, 'best_estimator_', estimator).C
        meta['C'] = selected if np.isfinite(selected) else 'inf'
    start = perf_counter()
    if hasattr(estimator, 'predict_proba'):
        p = (_fcn_probabilities(estimator, test) if name == 'fcn'
             else estimator.predict_proba(test))
        order = getattr(estimator, 'kirby_classes_', estimator.classes_)
        codes, meta = _from_probabilities(p, order, test.shape[0], meta)
    if not hasattr(estimator, 'predict_proba') or name == 'svm':
        # SVC.predict uses the classifier's votes, which may differ from argmax.
        codes = np.asarray(estimator.predict(test))
        meta['prediction_rule'] = 'predict'
    meta['predict_seconds'] = perf_counter() - start
    if (codes.shape != (test.shape[0],) or codes.dtype.kind not in 'iu'
            or not np.isin(codes, np.unique(y)).all()):
        raise ValueError('Invalid Crop predictions')
    return codes, meta
