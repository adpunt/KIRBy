"""The authors' Crop classifiers on the archive and their 29 further resamples.

The Python classifier runs under a separate interpreter. Only the training
labels accompany the sequences. The Java programs read the authors' ARFF
files, so their predictions must match the archive identities on return.
"""
from copy import deepcopy
import csv
import hashlib
from importlib import metadata, util
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
from time import perf_counter


_PYTHON = (
    '1NN-DTW', 'ShapeDTW', 'GRAIL', 'Catch22', 'FreshPRINCE', 'TSFresh',
    'Signatures', 'STC', 'RDST', 'RSF', 'MrSQM', 'R-STSF', 'RISE', 'TSF',
    'CIF', 'STSF', 'DrCIF', 'QUANT', 'BOSS', 'cBOSS', 'TDE', 'WEASEL-1',
    'WEASEL-2', 'ROCKET', 'MiniROCKET', 'MR', 'Arsenal', 'Hydra', 'MR-Hydra',
    'CNN', 'ResNet', 'InceptionTime', 'H-InceptionTime', 'LITETime',
    'HC1', 'HC2', 'RIST',
)
_ALIASES = {'WEASEL-1': 'weasel v1', 'WEASEL-2': 'weasel v2', 'MR': 'multirocket'}
# The published table and the release constructors disagree in four places.
# Keep the table settings separately, each using the same installed version.
_README = {
    'weasel_v2_logistic': ('WEASEL-2', dict(support_probabilities=True)),
    'cif_500_half': ('CIF', dict(n_estimators=500, max_interval_length=0.5)),
    'tsfresh_rf500': ('TSFresh', dict(estimator=dict(n_estimators=500))),
    'signatures_rf500': ('Signatures', dict(estimator=dict(n_estimators=500))),
}
_REQUIREMENTS = {'tsml-eval': '0.2.1', 'tsml': '0.3.0', 'aeon': '0.6.0',
                 'scikit-learn': '1.3.2', 'numpy': '1.26.4', 'scipy': '1.12.0',
                 'numba': '0.59.0', 'pandas': '2.0.3'}
_EXTRA = {
    'GRAIL': {'grailts': '0.1.0', 'tslearn': '0.6.3', 'stumpy': '1.12.0'},
    'RSF': {'wildboar': '1.1.3'},
    'Signatures': {'esig': '0.9.8.2'},
    'R-STSF': {'statsmodels': '0.14.1', 'pyFFTW': '0.13.1'},
    'RIST': {'pycatch22': '0.4.2', 'pyFFTW': '0.13.1', 'statsmodels': '0.14.1'},
    # The published package list omits mrsqm. This is a test proposal.
    'MrSQM': {'mrsqm': '0.0.7'},
    **{label: {'tsfresh': '0.20.2', 'stumpy': '1.12.0', 'statsmodels': '0.14.1'}
       for label in ('FreshPRINCE', 'TSFresh')},
    **{label: {'torch': '2.2.0'} for label in ('QUANT', 'Hydra', 'MR-Hydra')},
    **{label: {'tensorflow': '2.15.0', 'keras': '2.15.0'}
       for label in ('CNN', 'ResNet', 'InceptionTime', 'H-InceptionTime', 'LITETime')},
}
_CONSTRUCTOR = 'tsml_eval/publications/y2023/tsc_bakeoff/set_bakeoff_classifier.py'
_CONSTRUCTOR_SHA256 = 'c8aa694b88428ec1f86d23f71109a129b960021fe3514e5343dfe07e016e8dce'
_FOREST = '1oXxpSa5PT9sBuVAbt57TLMANv4TMEejI'
_DIGESTS = {
    'tsml-ee.jar': 'a719030f85a35fcd65b3fd8d40eaad7ed0fb4856d81ba26548b69cb633c803e6',
    'tsml-forest.jar': '01ded6db799350ef43f2f70ed92f63965b4d5ba98cde9a28d754643e7d411bff',
}
_JAVA = {
    'EE': ('FastEE', 'tsml-ee.jar', '1Vmgg5u7SE2jmsakHVlxPxvT_AfaZ151e'),
    'PF': ('ProximityForest', 'tsml-forest.jar', _FOREST),
    'TS-CHIEF': ('TS-CHIEF', 'tsml-forest.jar', _FOREST),
    # This is a separate comparison from the MultiRocket report.
    'S-BOSS': ('S-BOSS', 'tsml-forest.jar', _FOREST),
}
CLASSIFIERS = {'bakeoff_' + label: label for label in (*_PYTHON, 'EE', 'PF', 'TS-CHIEF')}
CLASSIFIERS['spatial_boss'] = 'S-BOSS'
CLASSIFIERS.update({name: label for name, (label, _) in _README.items()})
_BATCH_IMPUTATION = {'FreshPRINCE', 'TSFresh'}
_ORIGINAL_IMPUTER = 'tsfresh_impute_on_each_transform_batch'


def candidates():
    for name, label in CLASSIFIERS.items():
        if label in _JAVA:
            classifier, jar, revision = _JAVA[label]
            yield name, dict(classifier=classifier, jar=jar, source_id=revision,
                             jar_sha256=_DIGESTS[jar])
        else:
            settings = dict(classifier=_ALIASES.get(label, label),
                            requirements={**_REQUIREMENTS, **_EXTRA.get(label, {})},
                            constructor_sha256=_CONSTRUCTOR_SHA256)
            if label in _BATCH_IMPUTATION:
                settings['heldout_imputation'] = _ORIGINAL_IMPUTER
            if name in _README:
                settings['overrides'] = deepcopy(_README[name][1])
            elif label == 'WEASEL-2':
                settings['prediction_rule'] = 'predict'
            yield name, settings


def _verify_versions(label=None):
    if sys.version_info[:2] not in ((3, 9), (3, 10)):
        raise RuntimeError('The published Crop environment requires Python 3.9 or 3.10')
    required = {**_REQUIREMENTS, **_EXTRA.get(label, {})}
    installed = {k: metadata.version(k) for k in required}
    # A platform build can include a local identifier, e.g. torch 2.2.0+cpu.
    if {k: v.split('+')[0] for k, v in installed.items()} != required:
        raise RuntimeError(f'Expected {required}, found {installed}')
    return installed


def _load_constructor():
    """Avoid loading unrelated experiment runners from the publication package."""
    path = Path(metadata.distribution('tsml-eval').locate_file(_CONSTRUCTOR))
    if hashlib.sha256(path.read_bytes()).hexdigest() != _CONSTRUCTOR_SHA256:
        raise ValueError('The Bake off classifier constructor differs from tsml-eval 0.2.1')
    spec = util.spec_from_file_location('set_bakeoff_classifier', path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_release(command, folder, expected, env=None):
    """Include errors from the isolated release in the worker's failure record."""
    with (folder / 'classifier.log').open('w+b') as log:
        result = subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not expected.is_file():
            log.seek(max(0, log.tell() - 4096))
            detail = log.read().decode(errors='replace').strip()
            raise RuntimeError(f'Crop classifier exit {result.returncode}, '
                               f'expected {expected.name}. {detail}')
    # Production workers fit one model in one subprocess. This is the maximum
    # of any completed child, separate from the worker's own high-water mark.
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return rss if sys.platform == 'darwin' else rss * 1024


def _classifier(module, key, resample):
    label, overrides = _README.get(key, (key, {}))
    kwargs = deepcopy(overrides)
    if 'estimator' in kwargs:
        from sklearn.ensemble import RandomForestClassifier
        kwargs['estimator'] = RandomForestClassifier(**kwargs['estimator'])
    return module._set_bakeoff_classifier(
        _ALIASES.get(label, label), random_state=resample, n_jobs=1, **kwargs)


def _run_python_classifier(key, resample, mode='published'):
    """Called only in the historical interpreter, in a fresh working directory."""
    label = _README[key][0] if key in _README else key
    if label not in _PYTHON:
        raise ValueError('Unknown Bake off classifier')
    installed = _verify_versions(label)
    import numpy as np
    from sklearn.preprocessing import LabelEncoder

    module = _load_constructor()
    resample = int(resample)
    if mode == 'view':
        if (key not in ('RSF', 'GRAIL', 'MrSQM', 'Signatures', 'signatures_rf500',
                        'WEASEL-2', 'weasel_v2_logistic') or not 0 <= resample < 2**32):
            raise ValueError('Unsupported Crop input for the isolated classifier')
        # Some of these constructors use the global generator for internal fits.
        import random
        random.seed(resample)
        np.random.seed(resample)
    elif mode != 'published' or resample not in range(30):
        raise ValueError('Invalid Crop resample')
    clf = _classifier(module, key, resample)
    parameters = str(clf.get_params(deep=False))
    with np.load('input.npz', allow_pickle=False) as data:
        train, y, test = data['train'], data['labels'], data['test']
    # aeon 0.6.0 reads the original labels as strings. tsml-eval then fits
    # LabelEncoder, so for example 10 precedes 2 when probabilities tie.
    encoder = LabelEncoder()
    encoded = encoder.fit_transform((y + 1).astype(str))
    start = perf_counter()
    clf.fit(train, encoded)
    fit_time = perf_counter() - start
    start = perf_counter()
    if key == 'WEASEL-2':
        # aeon 0.6.0 fits RidgeClassifierCV and raises on predict_proba.
        # Keep the release classifier and expose its class predictions.
        predicted = np.asarray(clf.predict(test))
        if (predicted.shape != (len(test),) or predicted.dtype.kind not in 'iu'
                or not np.isin(predicted, clf.classes_).all()):
            raise ValueError('Invalid WEASEL-2 predictions')
        output = dict(predictions=encoder.inverse_transform(predicted).astype(int) - 1)
    else:
        output = dict(probabilities=clf.predict_proba(test))
    predict_time = perf_counter() - start
    order = encoder.inverse_transform(np.asarray(clf.classes_)).astype(int) - 1
    info = dict(fit_seconds=fit_time, predict_seconds=predict_time,
                estimator=type(clf).__name__, classifier_module=type(clf).__module__,
                constructor_file=module.__file__, python=sys.executable,
                python_version=sys.version.split()[0], resample=resample,
                constructor_sha256=_CONSTRUCTOR_SHA256, parameters=parameters,
                installed_versions=installed,
                versions={k: v.split('+')[0] for k, v in installed.items()})
    if label in _BATCH_IMPUTATION:
        # Preserve the published procedure only for this source comparison.
        info['heldout_imputation'] = _ORIGINAL_IMPUTER
    if label in ('CNN', 'ResNet', 'InceptionTime', 'H-InceptionTime', 'LITETime'):
        # aeon 0.6.0 stores the InceptionTime and LITETime members in classifers_.
        members = getattr(clf, 'classifers_', [clf])
        info['device'] = sorted({w.handle.device for m in members
                                 for w in m.model_.trainable_weights})
    if mode == 'view':
        info['seed'] = info.pop('resample')
        info['input'] = 'supplied_trajectories'
    np.savez('predictions.npz', **output, order=order, info=json.dumps(info, allow_nan=False))


def _python_predictions(key, train, y, test, folder, resample, *, supplied_view=False):
    import numpy as np
    from .crop_models import _from_probabilities

    value = os.environ.get('KIRBY_CROP_BAKEOFF_PYTHON')
    if not value or not Path(value).is_absolute() or not Path(value).is_file():
        raise FileNotFoundError('Set KIRBY_CROP_BAKEOFF_PYTHON to the Python 3.9 or 3.10 '
                                'interpreter with tsml-eval 0.2.1 and aeon 0.6.0')
    np.savez(folder / 'input.npz', train=train, labels=y, test=test)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               TF_NUM_INTEROP_THREADS='1', TF_NUM_INTRAOP_THREADS='1', PYTHONNOUSERSITE='1')
    env.pop('PYTHONPATH', None)
    path = folder / 'predictions.npz'
    command = [value, '-B', str(Path(__file__).resolve()), key, str(resample)]
    if supplied_view:
        command.append('view')
    peak = _run_release(command, folder, path, env)
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data['info']))
        info['child_peak_rss_bytes'] = peak
        if not np.array_equal(np.sort(data['order']), np.arange(24)):
            raise ValueError('The historical classifier must learn all 24 Crop classes')
        if key == 'WEASEL-2':
            info['prediction_rule'] = 'predict'
            return data['predictions'], info
        return _from_probabilities(data['probabilities'], data['order'], len(test), info)


def _archive_labels(path, X, y=None):
    """Check the Java files against the same ordered archive consumed by KIRBy."""
    import numpy as np
    with path.open() as f:
        fields = []
        for line in f:
            if line.strip().lower() == '@data':
                break
            if line.lower().startswith('@attribute'):
                fields.append(line.strip())
        class_names = ','.join(str(i) for i in range(1, 25))
        if len(fields) != 47 or not fields[-1].replace(' ', '').endswith('{' + class_names + '}'):
            raise ValueError(f'Unexpected Crop class order in {path}')
        observations = np.loadtxt(f, delimiter=',')
    if (observations.shape != (len(X), 47) or not np.array_equal(observations[:, :-1], X[:, 0])
            or not np.isin(observations[:, -1], np.arange(1, 25)).all()):
        raise ValueError(f'Crop sample order or values differ in {path}')
    labels = observations[:, -1].astype(int) - 1
    if y is not None and not np.array_equal(labels, y):
        raise ValueError(f'Crop labels differ in {path}')
    return labels


def _read_java_result(path, classifier, labels, resample, elapsed=None):
    """Accept only the published split, complete sample order and usable times."""
    import numpy as np
    with path.open(newline='') as f:
        records = csv.reader(f)
        header, params, summary = (next(records, []) for _ in range(3))
        if (len(header) < 5 or header[:2] != ['Crop', classifier]
                or header[2].lower() != 'test' or header[3] != str(resample)
                or len(summary) < 6 or int(summary[5]) != 24):
            raise ValueError('Java comparison did not return predictions for this Crop resample')
        scale = {'NANOSECONDS': 1e-9, 'MICROSECONDS': 1e-6, 'MILLISECONDS': 1e-3, 'SECONDS': 1}
        if header[4] not in scale:
            raise ValueError('Missing Java timing units')
        fit, predict = (float(x) * scale[header[4]] for x in summary[1:3])
        if not all(math.isfinite(x) and x >= 0 for x in (fit, predict)):
            raise ValueError('Missing Java fit or prediction time')
        actual, predicted, probabilities, times = [], [], [], []
        for record in records:
            if len(record) < 27 or record[2] != '':
                raise ValueError('Incomplete Java predictions')
            actual.append(float(record[0]))
            predicted.append(float(record[1]))
            probabilities.append([float(x) for x in record[3:27]])
            if len(record) > 28 and record[28]:
                times.append(int(record[28]))
    timing = dict(java_time_unit=header[4], java_fit=summary[1], java_predict=summary[2])
    if times and (len(times) != len(labels) or min(times) < 0):
        raise ValueError('Invalid Java prediction timings')
    if classifier == 'FastEE' and not predict:
        # The released jar writes zero as the total but times every call to
        # distributionForInstance with System.nanoTime in SingleTestSetEvaluator.
        if not times or header[4] != 'NANOSECONDS':
            raise ValueError('Missing FastEE prediction timings')
        predict = sum(times) * 1e-9
        timing['predict_time_source'] = 'sum of Java prediction times'
    if classifier == 'S-BOSS':
        # SpatialBOSS stores a nanoTime difference in a ClassifierResults
        # marked MILLISECONDS. Experiments converts this to nanoseconds again.
        exported = int(summary[1])
        if header[4] != 'NANOSECONDS':
            raise ValueError('Unknown SpatialBOSS timing format')
        if exported == 2**63 - 1 and elapsed is not None:
            # TimeUnit.convert saturates after 9,223.37 seconds of training.
            fit = elapsed - predict
            timing['fit_time_source'] = 'upper bound from child wall time minus prediction'
            timing['fit_is_upper_bound'] = True
        elif exported % 1_000_000 == 0:
            fit = (exported // 1_000_000) * 1e-9
            timing['fit_time_source'] = 'SpatialBOSS nanoseconds before unit conversion'
        else:
            raise ValueError('Invalid SpatialBOSS timing conversion')
    if elapsed is not None:
        if fit < 0 or fit + predict > elapsed + 0.01:
            raise ValueError('Java timings exceed elapsed wall time')
        timing['child_wall_seconds'] = elapsed
    probs = np.asarray(probabilities)
    # Both published binaries round each exported probability to six places.
    if (not len(labels) or not np.array_equal(actual, labels)
            or not np.isin(predicted, np.arange(24)).all()
            or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any()
            or not np.allclose(probs.sum(axis=1), 1, rtol=0, atol=24 * 5e-7 + 1e-12)
            or not math.isclose(float(summary[0]), float(np.mean(np.equal(predicted, labels))))):
        raise ValueError('Java labels, probabilities or accuracy differ from the archive')
    if not np.array_equal(probs[np.arange(len(labels)), np.asarray(predicted, dtype=int)],
                          probs.max(axis=1)):
        raise ValueError('Java predictions differ from the exported class probabilities')
    # Java resolves ties before rounding. Keep its prediction and record the
    # normalisation applied to the exported probabilities.
    return np.asarray(predicted, dtype=int), dict(
        fit_seconds=fit, predict_seconds=predict, prediction_rule='predict',
        probabilities=probs / probs.sum(axis=1, keepdims=True), estimator=classifier,
        probability_source='Java six decimal places, normalised after export',
        parameters=params, resample=resample, **timing)


def _java_files(train, y, test, folder, resample):
    """Use only numbered ARFF files so neither jar draws a second resample."""
    from . import crop_data

    data = crop_data.load()
    if resample:
        train_ids, test_ids = crop_data.indices(data, 'bakeoff', {'resample': resample})
    else:
        train_ids, test_ids = crop_data.indices(data, 'archive', {})
    source = Path(os.environ['KIRBY_BENCHMARKS_DIR']).resolve() / 'ucr_crop/raw/Crop'
    directory = folder / 'data/Crop'
    directory.mkdir(parents=True)
    records, headers = [], {}
    for part, count in (('TRAIN', 7200), ('TEST', 16800)):
        lines = (source / f'Crop_{part}.arff').read_text().splitlines(keepends=True)
        boundary = next(i + 1 for i, line in enumerate(lines) if line.strip().lower() == '@data')
        headers[part] = lines[:boundary]
        samples = [line.rstrip() + '\n' for line in lines[boundary:] if line.strip()]
        if len(samples) != count:
            raise ValueError(f'Unexpected {part} ARFF sample count')
        records.extend(samples)
    for part, indices, X in (('TRAIN', train_ids, train), ('TEST', test_ids, test)):
        path = directory / f'Crop{resample}_{part}.arff'
        with path.open('w') as f:
            f.writelines(headers[part])
            f.writelines(records[i] for i in indices)
        _archive_labels(path, X, y if part == 'TRAIN' else data.y[indices])
    return data.y[test_ids]


def _java_predictions(label, train, y, test, folder, resample):
    classifier, filename, revision = _JAVA[label]
    base = os.environ.get('KIRBY_CROP_BAKEOFF_JARS')
    if not base or not Path(base).is_absolute() or not (Path(base) / filename).is_file():
        raise FileNotFoundError(f'KIRBY_CROP_BAKEOFF_JARS needs {filename} from {revision}')
    jar = (Path(base) / filename).resolve()
    with jar.open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != _DIGESTS[filename]:
        raise ValueError(f'Unexpected SHA-256 for {filename}')
    labels = _java_files(train, y, test, folder, resample)
    # The released binaries accept zero-based fold numbers. The contemporary
    # tsml-java source uses a different interface and cannot replace these.
    command = ['java', '-Djava.io.tmpdir=' + str(folder), '-XX:-UsePerfData',
               '-Djava.awt.headless=true', '-Duser.language=en', '-Duser.country=US',
               '-jar', str(jar), '-dp=data/', '-rp=results/', '-cn=' + classifier,
               '-dn=Crop', f'-f={resample}']
    path = folder / 'results' / classifier / 'Predictions/Crop' / f'testFold{resample}.csv'
    start = perf_counter()
    peak = _run_release(command, folder, path)
    elapsed = perf_counter() - start
    codes, info = _read_java_result(path, classifier, labels, resample, elapsed)
    info.update(jar=str(jar), jar_sha256=digest.hexdigest(), command_fold=resample,
                child_peak_rss_bytes=peak)
    return codes, info


def predict(name, train, y, test, resample):
    import numpy as np
    if (type(resample) is not int or resample not in range(30)
            or train.shape != (7200, 1, 46) or test.shape != (16800, 1, 46)
            or train.dtype != np.float64 or test.dtype != np.float64
            or not np.array_equal(np.unique(y), np.arange(24))):
        raise ValueError('Use the complete unscaled Crop archive at source precision')
    if not os.environ.get('TMPDIR'):
        raise ValueError('Set TMPDIR to an isolated location for the historical comparison')
    label = name if name in _README else CLASSIFIERS[name]
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'], prefix='crop_') as scratch:
        predict_fn = _java_predictions if label in _JAVA else _python_predictions
        return predict_fn(label, train, y, test, Path(scratch).resolve(), resample)


if __name__ == '__main__':
    _run_python_classifier(*sys.argv[1:])
