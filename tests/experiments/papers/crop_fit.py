"""Fit one complete Crop view with or without an independently specified addition."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import signal
import sys
import tempfile
import time

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root / 'tests'), str(root / 'src')]

from experiments.papers import crop_data, crop_sweep, model_sweep


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def evidence_digests(arrays):
    """Bind each ordered array to the metadata written by this fit."""
    import numpy as np

    hashes = {}
    for name, values in arrays.items():
        if name == 'metadata':
            continue
        a = np.ascontiguousarray(values)
        h = hashlib.sha256(_json([name, a.dtype.str, a.shape]).encode())
        h.update(memoryview(a).cast('B'))
        hashes[name] = h.hexdigest()
    return hashes


def input_digests(train, heldout):
    """Hash ordered trajectory bytes in small batches, including non-contiguous views."""
    import numpy as np
    def digest(values):
        h = hashlib.sha256()
        for first in range(0, len(values), 128):
            h.update(np.ascontiguousarray(values[first:first+128]))
        return h.hexdigest()
    return dict(training=digest(train), heldout=digest(heldout))


def _versions():
    versions = dict(python=platform.python_version())
    for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'torch', 'aeon',
                 'lightgbm', 'xgboost', 'pycatch22', 'tsfresh', 'tsml-eval',
                 'mantis-tsfm', 'momentfm', 'chronos-forecasting', 'tabicl',
                 'tabpfn', 'tabpfn-extensions', 'tabpfn-common-utils', 'tensorflow',
                 'keras', 'protobuf', 'tirex-ts', 'transformers', 'timm', 'numba',
                 'statsmodels', 'joblib', 'torchvision', 'safetensors', 'open-clip-torch',
                 'einops', 'iisignature', 'esig', 'sktime', 'llvmlite'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def _peak_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == 'darwin' else rss * 1024


def _runtime():
    """Record the executable files in this process, even for an uncommitted checkout."""
    shared = {'experiments.dataset_policy', 'experiments.papers.model_sweep',
              'experiments.framework.f41_per_series_model_scores',
              'experiments.benchmarks.b11_ucr_crop_views',
              'kirby.find_best_hybrid', 'kirby.datasets.per_series', 'kirby.models.ts_defaults',
              'kirby.models.dnn', 'kirby.models.ts_quant', 'kirby.models.ts_fcn', 'kirby.hybrid',
              'kirby.timeseries.preprocess', 'kirby.timeseries.transform_base',
              'kirby.timeseries.transform_kernels', 'kirby.timeseries.transform_per_series',
              'chronos', 'chronos.chronos2.pipeline', 'chronos.chronos2.model'}
    files = {k: mod.__file__ for k, mod in list(sys.modules.items())
             if (k in shared or k.startswith(('experiments.papers.crop_', 'kirby.models.ts_'))
                 or k == 'experiments.papers.c21_hybrid')
             and getattr(mod, '__file__', None)}
    files['experiments.papers.crop_fit'] = __file__
    environment = {name: os.environ.get(name) for name in (
        'SLURM_CLUSTER_NAME', 'SLURM_JOB_ID', 'SLURM_MEM_PER_NODE', 'SLURM_MEM_PER_CPU',
        'KIRBY_JOB_MEMORY_GB', 'KIRBY_CACHE_DIR', 'KIRBY_CROP_WEIGHTS', 'KIRBY_CROP_SOURCES',
        'KIRBY_CROP_BREIZHCROPS', 'KIRBY_CROP_RESAMPLES', 'KIRBY_CROP_BAKEOFF_PYTHON',
        'KIRBY_CROP_BAKEOFF_JARS', 'KIRBY_TS2VEC_DIR', 'HF_HUB_CACHE', 'NUMBA_CACHE_DIR',
        'NUMBA_DISABLE_JIT', 'KIRBY_DNN_DEVICE', 'CUDA_VISIBLE_DEVICES', 'TMPDIR',
        'KIRBY_CROP_CHRONOS_200', 'KIRBY_CROP_CHRONOS_231')}
    result = dict(files={k: dict(path=str(Path(v).resolve()),
                                 sha256=hashlib.sha256(Path(v).read_bytes()).hexdigest())
                         for k, v in files.items()}, environment=environment,
                  architecture=platform.machine())
    torch = sys.modules.get('torch')
    if torch and torch.cuda.is_initialized():
        result['cuda'] = dict(name=torch.cuda.get_device_name(), runtime=torch.version.cuda,
                              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return result


def _features(train, test, names, kind, n_train, n_test, allow_nan):
    import numpy as np
    from scipy.sparse import issparse

    if (train.ndim != (3 if kind == 'sequence' else 2)
            or train.shape[0] != n_train or test.shape[0] != n_test
            or train.shape[1:] != test.shape[1:] or train.shape[-1] == 0
            or (kind == 'sequence' and train.shape[1] != crop_data.N_STEPS)
            or len(names) != train.shape[-1] or len(set(names)) != len(names)
            or not all(isinstance(key, str) and key.strip() for key in names)):
        raise ValueError(f'Invalid Crop {kind} view or feature names: {train.shape}, {test.shape}')
    for values in (train, test):
        if issparse(values):
            values = values.data
        if (values.dtype.kind not in 'buif' or np.isinf(values).any()
                or (not allow_nan and np.isnan(values).any())):
            raise ValueError('Invalid Crop features')


def _check_proba(probabilities, predicted, model_info):
    import numpy as np

    p = np.asarray(probabilities)
    if (p.shape != (len(predicted), crop_data.N_CLASSES)
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1)):
        raise ValueError('Expected 24 finite Crop probabilities summing to one per sample')
    order = np.asarray(model_info.get('prediction_order', np.arange(crop_data.N_CLASSES)))
    if order.dtype.kind not in 'iu' or not np.array_equal(np.sort(order), np.arange(crop_data.N_CLASSES)):
        raise ValueError('Incorrect Crop class order')
    if model_info.get('probability_source'):
        # The Java exports can have ties after rounding the probabilities.
        agrees = np.array_equal(p[np.arange(len(p)), predicted], p.max(axis=1))
    elif model_info.get('prediction_rule') == 'predict' and model_info.get('estimator') == 'SVC':
        return
    else:
        agrees = np.array_equal(order[p[:, order].argmax(axis=1)], predicted)
    if not agrees:
        raise ValueError('Crop predictions disagree with class probabilities')


def _prepare(spec, data, train, test):
    """Fit the Crop rule once on training samples before extracting a view."""
    original = data.X_source if spec['comparison']['dtype'] == 'float64' else data.X
    x, z = original[train], original[test]
    if spec['preprocessing'] == 'identity':
        return x, z, {}
    from kirby.timeseries.preprocess import preprocessing_for

    rule = preprocessing_for('ucr_crop').fit(x)
    return (rule.transform(x), rule.transform(z),
            dict(mean=rule.mean_.tolist(), sd=rule.scale_.tolist()))


def view_identity(spec):
    """Keep the split, data, input precision, view seed and any encoder in the identity."""
    config = spec['configuration']
    version = crop_sweep.ADAPTERS[spec['task']].VERSION
    definition = (version, spec['task'], spec['comparison']['archive_sha256'], spec['split'],
                  config['partition'], spec['preprocessing'], spec['comparison'],
                  spec['view_seed'], spec['view'], config['view'])
    if 'augmentation' in config:
        definition += (config['augmentation'],)
    if 'view_device' in config:
        definition += (config['view_device'],)
    return hashlib.sha256(_json(definition).encode()).hexdigest()


class FoldView:
    """One complete view. The caller supplies the labels for the training indices only."""

    def __init__(self, spec, data, limits):
        comparison = spec['comparison']
        expected = (comparison['training_sha256'] if spec['split'] == crop_data.TRAIN_SPLIT
                    and data.digest == crop_data.TRAIN_DIGEST else comparison['archive_sha256'])
        if data.digest != expected:
            raise ValueError('Crop source files changed after planning')
        self.spec, self.data, self.limits = spec, data, limits
        self.rep_factories_id = view_identity(spec)

    def __call__(self, train_idx, val_idx, train_labels):
        import numpy as np
        from experiments.papers import crop_embeddings
        from kirby.find_best_hybrid import check_input_kind

        spec, data = self.spec, self.data
        kind = spec['comparison']['input']
        name, settings = spec['view'], spec['configuration']['view']
        _, views = crop_sweep.implementation(kind, spec['model'], name)
        train, test, y = map(np.asarray, (train_idx, val_idx, train_labels))
        self.names = self.info = self.scaling = None
        if (any(i.ndim != 1 or not i.size or i.dtype.kind not in 'iu'
                or i.min() < 0 or i.max() >= len(data.X) or len(np.unique(i)) != len(i)
                for i in (train, test)) or np.intersect1d(train, test).size
                or y.shape != train.shape):
            raise ValueError('Expected disjoint Crop indices and one label per training sample')
        groups = data.groups[train] if spec['comparison'].get('inner_groups') else None
        if spec['split'] == crop_data.TRAIN_SPLIT and (
                not data.train[train].all() or not data.train[test].all()):
            raise ValueError('Archive test samples cannot enter Crop training or validation')
        if spec['split'] in crop_data.GROUPED_SPLITS:
            groups = data.groups[train]
            if np.intersect1d(groups, data.groups[test]).size:
                raise ValueError('An identical Crop sequence crossed a grouped fold')
        x, z, scaling = _prepare(spec, data, train, test)
        check_input_kind('per_series', {'raw': x}, y, where=spec['task'])
        kwargs = {}
        kwargs['groups'] = groups
        fitted = None
        if 'augmentation' in spec['configuration'] and views is not crop_embeddings:
            donor, = spec['configuration']['augmentation']['donors']
            fitted = dict(addition=donor['view']['name'])
            kwargs['fitted'] = fitted
        if kind == 'vector' and views is not crop_embeddings:
            kwargs['max_feature_matrix_gb'] = self.limits['max_feature_matrix_gb']
        self.ready = time.monotonic()
        result = views.transform(kind, name, settings, x, y, z, spec['view_seed'], **kwargs)
        if spec['comparison'].get('trajectory_dtype') == 'float32':
            a, b, names, info = result
            result = a.astype('f', copy=False), b.astype('f', copy=False), names, info
        if 'augmentation' in spec['configuration']:
            from experiments.papers.crop_additions import combine
            raw = data.X_source[train, :, 0], data.X_source[test, :, 0]
            # A supervised donor uses its own standalone inner grouping even
            # when the starting view has no learned features.
            donor, = spec['configuration']['augmentation']['donors']
            donor_groups = (data.groups[train] if donor['view']['name'].startswith('tempcnn_pca_')
                            else groups)
            result = combine(name, settings, result, x, y, z, raw, scaling, spec['view_seed'],
                             donor_groups, spec['configuration']['augmentation'], fitted=fitted)
        a, b, names, info = result
        self.extracted = time.monotonic()
        _features(a, b, names, kind, len(train), len(test), settings.get('undefined') == 'nan')
        check_input_kind('per_series', {name: a}, y, where=spec['task'],
                         tabular_transformation=kind == 'vector')
        self.names, self.info, self.scaling = names, info, scaling
        return a, b


def _check_device(spec):
    """Refuse an unfulfilled hardware request before fitting a single sample."""
    from experiments.papers import sweep_resources
    if sweep_resources.device(spec) != 'gpu':
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('The requested Crop CUDA fit has no visible GPU')
    from experiments.papers import crop_networks, crop_signals
    config = spec['configuration']
    keras = spec['model'] in crop_networks.SETTINGS and not spec['model'].startswith('breizh_')
    if (keras or spec['view'] in crop_signals.CONVOLUTIONS or crop_signals.components(spec['view'])
            or any(crop_signals.components(d['view']['name'])
                   for d in config.get('augmentation', {}).get('donors', []))):
        import tensorflow as tf
        if not tf.config.list_physical_devices('GPU'):
            raise RuntimeError('The Crop Keras process cannot see its requested GPU')


def _confirm_cuda(role, info):
    """Check reported PyTorch devices or the locations of the Keras weights."""
    declared = info.get('device')
    devices = declared if isinstance(declared, list) else [declared]
    if not devices or not all(isinstance(value, str) and (
            value in ('gpu', 'cuda') or value.startswith('cuda:') or '/device:GPU:' in value)
            for value in devices):
        raise ValueError(f'Crop {role} did not confirm CUDA execution')


def fit(spec):
    """Return a score and the evidence needed to recompute the score independently."""
    import numpy as np
    from scipy.sparse import issparse
    from experiments import dataset_policy
    from experiments.papers import crop_embeddings, crop_transfer
    from kirby.timeseries.transform_base import feature_matrix_gigabytes

    _check_device(spec)
    kind = spec['comparison']['input']
    model, view, seed = spec['model'], spec['view'], spec['seed']
    models, views = crop_sweep.implementation(kind, model, view)
    config = spec['configuration']
    start = time.monotonic()
    data = crop_data.load_for_split(spec['split'])
    train, test = crop_data.indices(data, spec['split'], config['partition'])
    groups = data.groups[train] if spec['split'] in crop_data.GROUPED_SPLITS else None
    y = data.y[train]
    if not np.array_equal(np.unique(y), np.arange(crop_data.N_CLASSES)):
        raise ValueError('Crop training samples do not include all 24 classes')
    limits = dataset_policy.transformation_settings(spec['task'], data=vars(data))
    projected = {}
    if kind == 'sequence' and (views is crop_embeddings or views.channels(view) > 2
                               or 'augmentation' in config):
        from experiments.papers import crop_additions
        count = views.channels(view)
        if 'augmentation' in config:
            donor, = config['augmentation']['donors']
            count += crop_additions.width(view, config['view'], donor['view']['name'],
                                          donor['view']['settings'])
        projected[view] = crop_data.N_STEPS * count
    if models is crop_transfer and model in ('multirocket_source', 'multirocket_ridge'):
        projected[model] = config['model']['n_kernels'] // 84 * 84 * 8
    if projected and limits is None:
        # Direct sequences do not have the automatic vector transformation
        # setting. Use the same allocation check before a wide intermediate.
        from kirby.timeseries.transform_base import size_limit_for_job_memory
        memory = dataset_policy.job_memory_gb()
        if memory is None:
            raise ValueError('Supply KIRBY_JOB_MEMORY_GB outside a Slurm allocation')
        limits = dict(max_feature_matrix_gb=size_limit_for_job_memory(memory))
    for name, width in projected.items():
        estimate = feature_matrix_gigabytes(width, len(train) + len(test))
        if limits and estimate > limits['max_feature_matrix_gb']:
            raise MemoryError(f'Crop {name} with {width} features needs {estimate:g} GiB as float64')
    build = FoldView(spec, data, limits)
    a, b = build(train, test, y)
    estimate = feature_matrix_gigabytes(math.prod(a.shape[1:]), len(train) + len(test))
    dense = not issparse(a) or models.needs_dense(model)
    if limits and dense and estimate > limits['max_feature_matrix_gb']:
        raise MemoryError(f'Crop {view} with {a.shape[-1]} features needs {estimate:g} GiB as float64')
    if issparse(a) and dense:
        a, b = a.toarray(), b.toarray()
    if (config['view'].get('undefined') == 'nan' and not models.accepts_nan(model)
            and (np.isnan(a).any() or np.isnan(b).any())):
        raise ValueError(f'{model} requires finite features. {view} retained undefined values')
    if kind == 'sequence' and spec['split'] in crop_data.VALIDATION_SPLITS:
        build.info['input_sha256'] = input_digests(a, b)
    pred, model_info = models.predict(model, config['model'], a, y, b, seed, groups=groups)
    if config.get('view_device') == 'cuda':
        _confirm_cuda('encoder', build.info)
    if config.get('device') == 'cuda':
        _confirm_cuda('classifier', model_info)
    if model_info.get('heldout_imputation') != config['model'].get('heldout_imputation'):
        raise ValueError('Unexpected Crop imputation during prediction')
    score = crop_data.accuracy(data.y[test], pred)
    if any(not math.isfinite(model_info[k]) or model_info[k] < 0
           for k in ('fit_seconds', 'predict_seconds')):
        raise ValueError('Missing or invalid Crop fit or prediction time')
    evidence = dict(train_ids=data.ids[train], test_ids=data.ids[test],
                    y_true=data.y[test], y_pred=pred, feature_names=np.asarray(build.names))
    probabilities = model_info.pop('probabilities', None)
    if probabilities is not None:
        _check_proba(probabilities, pred, model_info)
        evidence['probabilities'] = probabilities
    version = crop_sweep.ADAPTERS[spec['task']].VERSION
    meta = dict(spec=spec, adapter=version, versions=_versions(), executable=sys.executable,
                host=platform.node(), platform=platform.platform(), cwd=os.getcwd(),
                threads={k: os.environ.get(k) for k in (
                    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS',
                    'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS', 'VECLIB_MAXIMUM_THREADS',
                    'SLURM_CPUS_PER_TASK')},
                archive_root=os.environ.get('KIRBY_BENCHMARKS_DIR'),
                rep_factories_id=build.rep_factories_id, evidence_sha256=evidence_digests(evidence),
                preprocessing=build.scaling, classes=list(range(1, 25)), model=model_info, view=build.info,
                train_shape=a.shape, test_shape=b.shape, dense_float64_gib=estimate,
                peak_rss_bytes=_peak_bytes(), prepare_seconds=build.ready-start,
                projected_features=projected, runtime=_runtime(),
                extraction_seconds=build.extracted-build.ready, correct=int(np.sum(pred == data.y[test])),
                repeats_in_training=int(np.isin(data.groups[test], data.groups[train]).sum()))
    evidence['metadata'] = _json(meta)
    return score, evidence


def _publish(output, writer):
    """A worker interruption can leave a temporary file, never a partial result."""
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.stem + '.',
                                     suffix='.part', delete=False) as handle:
        writer(handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(handle.name, output)


def _timeout(*_):
    raise TimeoutError('Crop fit exceeded fit_limit_seconds')


def _verify_key(output, task, spec):
    """Check both ledger identities without editing the coordinating registry."""
    version = crop_sweep.ADAPTERS[task].VERSION
    def key(fields):
        return 'fit__' + hashlib.sha256(model_sweep._json(fields).encode()).hexdigest()
    normal = key([model_sweep.SCHEMA, task, version, spec])
    smoke = key([model_sweep.SMOKE, task, normal])
    if output.stem not in (normal, smoke):
        raise ValueError('Crop unit does not match the requested comparison')


def main(task, encoded, destination):
    output = Path(destination)
    spec = json.loads(encoded)
    if (not isinstance(spec, dict) or not crop_sweep.REQUEST.issubset(spec)
            or not re.fullmatch(r'fit__[0-9a-f]{64}\.json', output.name)
            or output.parent.name != task or output.parent.parent.name != model_sweep.STEP):
        raise ValueError('Expected a planned Crop fit and ledger destination')
    expected = crop_sweep.specification(task, {k: spec[k] for k in crop_sweep.REQUEST})
    if _json(spec) != _json(expected):
        raise ValueError('Crop settings differ from the requested comparison')
    _verify_key(output, task, spec)
    sidecar = output.with_suffix('.npz')
    lock = output.with_suffix('.lock')
    if any(p.is_symlink() for p in (output, output.parent, output.parent.parent, sidecar, lock)):
        raise ValueError('Crop results cannot link to another fit')
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        limit = spec['fit_limit_seconds']
        start = time.monotonic()
        previous = signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, limit)
        try:
            import numpy as np
            score, evidence = fit(spec)
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('Invalid Crop accuracy')
            _publish(sidecar, lambda fp: np.savez_compressed(fp, **evidence))
            elapsed = time.monotonic() - start
            if elapsed > limit:
                _timeout()
            record = dict(result_schema=model_sweep.SCHEMA, result_status='ok',
                          task=task, unit=output.stem, spec=spec,
                          heldout_score=score, seconds=elapsed)
            model_sweep._check(record, task, output.stem, expected)
            _publish(output, lambda fp: fp.write(_json(record).encode()))
        except Exception as exc:
            signal.setitimer(signal.ITIMER_REAL, 0)
            failure = dict(spec=spec, elapsed_seconds=time.monotonic()-start,
                           peak_rss_bytes=_peak_bytes(), error=f'{type(exc).__name__}: {exc}')
            path = output.with_suffix(f'.{time.time_ns()}.failure')
            _publish(path, lambda fp: fp.write(_json(failure).encode()))
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


if __name__ == '__main__':
    from experiments.papers import sweep_resources
    if sweep_resources.device(json.loads(sys.argv[2])) == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ['KIRBY_DNN_DEVICE'] = 'cpu'
    else:
        os.environ['KIRBY_DNN_DEVICE'] = 'cuda'
    main(*sys.argv[1:])
