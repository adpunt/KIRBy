"""Bounded Crop model checks. Synthetic fits have no benchmark interpretation."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pytest


BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / 'tests'), str(BASE / 'src')]
from experiments.papers import crop_bakeoff as historical
from experiments.papers import crop_models as models


def example(kind, name, **match):
    settings = next(s for n, s in models.candidates(kind) if n == name
                    and all(s[k] == v for k, v in match.items()))
    for field in ('n_estimators', 'epochs', 'trees'):
        if field in settings:
            settings[field] = 1 if field == 'epochs' else 2
    return settings


@pytest.fixture(scope='module')
def samples():
    y = np.tile(np.arange(24), 3)
    data = np.random.default_rng(81).normal(size=(len(y) + 3, 46, 3)).astype(np.float32)
    return data[:-3], y, data[-3:]


def test_enumeration_and_model_contract():
    sequence = list(models.candidates('sequence'))
    vector = list(models.candidates('vector'))
    by_model = Counter(name for name, _ in sequence if not models.is_source_only(name))
    assert by_model == dict(dnn=1, wang_mlp=24, wang_mlp_tsai=8, attention=4, fcn=4, resnet=16,
                            gohr_resnet=6, inception=64, lite=3, lstm=108, gru=108,
                            transformer=144, tsf=4, rise=4, stsf=4, rstsf=8,
                            cif=4, drcif=2, quant=108, quant_386=1, quant_383=1, gru_70=1,
                            gru_84=1, quantiles_rf_620=1, resnet_453=1, tsfresh_selected_rf_622=1,
                            litetime_195=1)
    assert Counter(name for name, _ in vector) == dict(
        dnn=1, wang_mlp=24, wang_mlp_tsai=8, random_forest=2, rf=1, xgboost=1, lightgbm=1, svm=1,
        ts2vec_svm=1, moment_svm=1, ridge_cv=1, extra_trees=1,
        rotation_forest=1, logistic_regression=2, knn1=1)
    assert len([name for name in historical.CLASSIFIERS if name.startswith('bakeoff_')]) == 40
    assert len(historical._PYTHON) == 37
    assert {name for name in historical.CLASSIFIERS if not name.startswith('bakeoff_')} == {
        'spatial_boss', 'weasel_v2_logistic', 'cif_500_half', 'tsfresh_rf500', 'signatures_rf500'}
    assert len(sequence) == 677 and len(vector) == 47
    for kind, options in [('sequence', sequence), ('vector', vector)]:
        assert len(options) == len({json.dumps(pair, sort_keys=True) for pair in options})
        for name, settings in options:
            models.validate_combination(kind, name, settings, 'raw', 'archive', 0)
            assert json.loads(json.dumps(settings, allow_nan=False)) == settings
            with pytest.raises(ValueError):
                models.validate(kind, name, dict(settings, ignored=0))
            if models.is_source_only(name):
                for seed in (1, 29):
                    models.validate_combination(kind, name, settings, 'raw', 'bakeoff', seed)
                for args in [('raw', 'individual', 0), ('savgol', 'archive', 0),
                             ('raw', 'archive', 42), ('raw', 'bakeoff', 0),
                             ('raw', 'bakeoff', 30)]:
                    with pytest.raises(ValueError, match='raw archive'):
                        models.validate_combination(kind, name, settings, *args)
    assert sorted(s['networks in ensemble'] for n, s in sequence if n == 'lite') == [1, 5, 7]
    settings = example('vector', 'random_forest')
    for value in (False, None, 0, -1, 1.5):
        with pytest.raises(ValueError):
            models.validate('vector', 'random_forest', dict(settings, n_estimators=value))
    with pytest.raises(ValueError):
        models.validate('sequence', 'random_forest', settings)
    with pytest.raises(ValueError):
        models.validate('vector', 'fcn', example('sequence', 'fcn'))
    with pytest.raises(ValueError):
        models.validate('vector', 'dnn', dict(example('vector', 'dnn'),
                                               hidden_sizes=(256, 128, 64)))
    with pytest.raises(ValueError):
        models.shared_configuration('LSTM', {})


def test_all_settings_from_the_registered_table():
    reference = models._reference()
    count = 0
    for label, spec in reference.MODELS.items():
        for config in reference.expand(spec['rows'], 'cross'):
            name, settings = models.shared_configuration(label, config)
            kind = 'vector' if spec['family'] == 'transform' else 'sequence'
            models.validate(kind, name, settings)
            if kind == 'vector':
                assert (name, settings) == ('random_forest', dict(n_estimators=100, max_features='sqrt'))
            count += 1
    assert count == 622


def test_full_names_and_limits():
    assert list(models.full('sequence')) == [
        'quant_386', 'gru_84', 'quantiles_rf_620', 'resnet_453', 'tsfresh_selected_rf_622', 'litetime_195']
    assert set(models.full('vector')) == {'rf', 'lightgbm', 'dnn', 'svm', 'xgboost'}
    assert not models.svm_limit(10000) and models.svm_limit(10001)
    assert not models.svm_limit(5000, 'uncapped') and models.svm_limit(5001, 'uncapped')
    from experiments.papers import crop_sweep
    from test_papers_crop_sweep import request, VECTOR
    fit = request('svm', models.full('vector')['svm'], split='individual')
    with pytest.raises(ValueError, match='10,000'):
        crop_sweep.specification(VECTOR, fit)


@pytest.mark.parametrize('name', ['rf', 'lightgbm', 'xgboost', 'dnn', 'svm', 'quant_386',
                                  'quant_383', 'gru_70', 'gru_84', 'quantiles_rf_620',
                                  'resnet_453', 'litetime_195'])
def test_registry_prediction(name, samples):
    x, y, z = samples
    kind = 'sequence' if name in models.registered_series() else 'vector'
    if kind == 'vector':
        x, z = x[..., 0], z[..., 0]
    settings = example(kind, name)
    p, info = models.predict(name, settings, x, y, z, 41, groups=np.arange(len(x)))
    check_codes(p, info, len(z))
    if name in ('rf', 'lightgbm', 'xgboost', 'svm'):
        from kirby.find_best_hybrid import DEFAULT_MODELS
        baseline = DEFAULT_MODELS[name]['classifier']()
        assert info['estimator'] == type(baseline).__name__
        for k, value in models.full(kind)[name].items():
            assert baseline.get_params()[k] == value


def test_crop_replacement_in_features_and_predictions(monkeypatch):
    from experiments.papers import crop_data
    from kirby.models.ts_series import _SelectedTSFresh
    from kirby.models.ts_quant import to_aeon_collection

    # The fixture guarantees a relevant undefined measurement, even on releases
    # where the selected features of the flat held-out sequence are all finite.
    y = np.repeat([2, 19], 36)
    x = np.random.default_rng(82).normal(size=(len(y), 46, 1)).astype('f') + y[:, None, None]
    flat = np.ones((1, 46, 1), 'f')
    other = (crop_data.load().X[[7200, 7310]] if os.getenv('KIRBY_BENCHMARKS_DIR') else x[:2])
    z = np.concatenate((flat, other), axis=0)
    name = 'tsfresh_selected_rf_622'
    settings = models.full('sequence')[name]
    factory = models._sequence_model
    captured = []
    def spy(*args):
        obj = factory(*args)
        captured.append(obj)
        return obj
    monkeypatch.setattr(models, '_sequence_model', spy)
    p, info = models.predict(name, settings, x, y, z, 4)
    check_codes(p, info, len(z))
    fitted, = captured
    extractor = fitted.transformer_
    assert isinstance(extractor, _SelectedTSFresh)
    single = fitted._features(flat)
    full = fitted._features(z)
    np.testing.assert_array_equal(single[0], full[0])
    np.testing.assert_array_equal(p[:1], fitted.predict(flat))
    np.testing.assert_array_equal(fitted.predict_proba(flat), fitted.predict_proba(z)[:1])
    raw = extractor._extract(to_aeon_collection(flat, dtype=np.float32, who=name))
    missing = ~np.isfinite(raw.to_numpy()[0])
    assert missing.any()
    imputed = extractor._impute(raw.copy())
    assert np.isfinite(imputed).all()
    for j in np.flatnonzero(missing):
        value = raw.iloc[0, j]
        idx = 2 if np.isnan(value) else (0 if value > 0 else 1)
        assert imputed[0, j] == extractor.training_range_[idx][raw.columns[j]]
    # Also force one of the selected statistics to be undefined, with a finite
    # value in the other held-out samples that must never supply its replacement.
    original = extractor._extract
    selected = extractor.feature_names_[int(extractor.names_[0])]
    def missing_selected(a):
        frame = original(a)
        frame.loc[0, selected] = np.nan
        return frame
    monkeypatch.setattr(extractor, '_extract', missing_selected)
    one = fitted._features(flat)
    mixed = fitted._features(z)
    assert one[0, 0] == extractor.training_range_[2][selected]
    np.testing.assert_array_equal(one[0], mixed[0])
    np.testing.assert_array_equal(fitted.predict(flat), fitted.predict(z)[:1])


def check_codes(codes, info, n_test):
    from experiments.papers.crop_fit import _check_proba
    assert codes.shape == (n_test,) and np.isin(codes, np.arange(24)).all()
    assert info['fit_seconds'] >= 0 and info['predict_seconds'] >= 0
    if 'probabilities' in info:
        _check_proba(info.pop('probabilities'), codes, info)
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize('name', [
    'dnn', 'wang_mlp', 'wang_mlp_tsai', 'random_forest', 'lightgbm', 'xgboost', 'svm',
    'ts2vec_svm', 'moment_svm',
    'ridge_cv', 'extra_trees', 'rotation_forest', 'logistic_regression', 'knn1',
])
def test_vector_models(samples, name):
    from scipy.sparse import csr_matrix
    X, y, test = samples
    X, test = X[:, 0], test[:, 0]
    if name in ('ts2vec_svm', 'moment_svm'):
        # The authors' small-sample fallback has C=infinity and no iteration
        # limit. Keep this synthetic case separable. Check the grid below.
        y = np.tile([2, 8, 20], 4)
        X = y[:, None] + X[:len(y)] * 0.01
    settings = example('vector', name)
    for selected in ([0], [0, 1, 2], [2, 0]):
        train, heldout = X[:, selected], test[:, selected]
        if len(selected) == 2 and not models.needs_dense(name):
            train, heldout = csr_matrix(train), csr_matrix(heldout)
        codes, meta = models.predict(name, settings, train, y, heldout, 3)
        if name in ('ts2vec_svm', 'moment_svm'):
            assert meta['C'] == settings['fallback_C']
        check_codes(codes, meta, len(test))


def test_sparse_word_counts_lightgbm(samples, monkeypatch):
    from scipy.sparse import csr_matrix, isspmatrix_csr
    from lightgbm import LGBMClassifier

    _, y, test = samples
    train = csr_matrix(np.eye(24, dtype=np.uint32)[y])
    heldout = train[:len(test)]
    seen = []
    for method in ('fit', 'predict_proba'):
        original = getattr(LGBMClassifier, method)
        def checked(self, x, *args, method=method, original=original, **kwargs):
            assert isspmatrix_csr(x) and x.dtype == np.float64
            seen.append(method)
            return original(self, x, *args, **kwargs)
        monkeypatch.setattr(LGBMClassifier, method, checked)
    codes, info = models.predict('lightgbm', example('vector', 'lightgbm'), train, y, heldout, 3)
    check_codes(codes, info, len(test))
    assert seen == ['fit', 'predict_proba']
    assert train.dtype == heldout.dtype == np.uint32


@pytest.mark.parametrize('name', [
    'dnn', 'wang_mlp', 'wang_mlp_tsai', 'attention', 'fcn', 'resnet', 'gohr_resnet',
    'inception', 'lite', 'lstm', 'gru', 'transformer', 'quant',
])
def test_sequence_models(samples, name):
    X, y, test = samples
    settings = example('sequence', name)
    for selected in ([0], [0, 1, 2], [2, 0]):
        groups = np.arange(len(y)) // 3 if len(selected) == 2 else None
        codes, meta = models.predict(name, settings, X[:, :, selected], y,
                                     test[:1, :, selected], 3, groups=groups)
        check_codes(codes, meta, 1)
        if name == 'gohr_resnet':
            assert meta['loss'] == 'cross_entropy'
        if name == 'transformer':
            assert 'training-set mean' in meta['input_scaling']


@pytest.mark.parametrize('name, members', [('inception', 5), ('lite', 5), ('lite', 7)])
def test_ensembles(samples, name, members):
    X, y, test = samples
    settings = example('sequence', name, **{'networks in ensemble': members})
    codes, meta = models.predict(name, settings, X[:, :, :1], y, test[:, :, :1], 11)
    check_codes(codes, meta, len(test))
    assert meta['epochs_run'] == [1] * members


@pytest.mark.parametrize('name', ['tsf', 'rise', 'stsf', 'rstsf', 'cif', 'drcif'])
def test_interval_classifiers(samples, name):
    X, y, test = samples
    variants = [dict(settings, trees=2) for n, settings in models.candidates('sequence')
                if n == name and settings['trees'] == 500]
    for i, settings in enumerate(variants + [variants[0], variants[0]]):
        selected = ([0], [0, 1, 2], [2, 0])[i % 3]
        codes, info = models.predict(name, settings, X[:, :, selected], y,
                                     test[:, :, selected], 42)
        check_codes(codes, info, len(test))


@pytest.mark.parametrize('model', ['QUANT', 'FCN', 'DNN, flattened', 'Transformer', 'LITE / LITETime'])
def test_same_predictions_as_reference(samples, monkeypatch, model):
    ref = models._reference()
    X, y, test = samples
    X, test = X[:, :, :1], test[:, :, :1]
    labels = ref.MODELS[model]['rows']
    config = ref.expand(labels, 'cross')[0]
    values = ref.resolve(model, config)
    name, settings = models.shared_configuration(model, config)
    train = np.ascontiguousarray(X.transpose(0, 2, 1))
    heldout = np.ascontiguousarray(test.transpose(0, 2, 1))
    if model == 'QUANT':
        monkeypatch.setattr(ref, 'NCPU', 1)
        original = ref.make_interval(model, values, trees_override=2)
        original.fit(train.astype(np.float64), y)
        proba = original.predict_proba(heldout.astype(np.float64))
        settings['n_estimators'] = 2
    elif name == 'dnn':
        settings['epochs'] = 1
        monkeypatch.setattr(sys, 'path', list(sys.path))
        monkeypatch.setattr(ref, 'progress', lambda **kwargs: None)
        proba, *_ = ref.fit_kirby_dnn(train, y, heldout, 24, 1)
    else:
        settings['epochs'] = 1
        proba, _ = ref.fit_network(values, train, y, heldout, 24, 1,
                                   float('inf'), ref._device())
    codes, info = models.predict(name, settings, X, y, test, 42)
    assert np.array_equal(codes, proba.argmax(1))
    np.testing.assert_allclose(info['probabilities'], proba, rtol=1e-6, atol=1e-8)


def test_same_random_forest_as_reference(samples):
    from sklearn.ensemble import RandomForestClassifier
    ref = models._reference()
    X, y, test = samples
    train, heldout = X[:, :, 0].copy(), test[:, :, 0].copy()
    train[7, 8] = heldout[0, 1] = np.nan
    name, settings = models.shared_configuration('catch22 + random forest', {})
    clf = RandomForestClassifier(n_estimators=100, max_features='sqrt', random_state=42, n_jobs=1)
    clf.fit(ref._clean(train), y)
    p = ref._align_proba(clf.predict_proba(ref._clean(heldout)), clf.classes_, 24)
    codes, info = models.predict(name, settings, train, y, heldout, 42)
    np.testing.assert_array_equal(codes, p.argmax(axis=1))
    np.testing.assert_allclose(info['probabilities'], p)


def test_order_missing_classes_and_bad_predictions(samples):
    from experiments.papers.crop_fit import _check_proba
    p = np.array([[0.5, 0.5]])
    codes, info = models._from_probabilities(p, np.array([9, 1]), 1, {})
    assert codes.tolist() == [9]
    _check_proba(info['probabilities'], codes, info)
    for bad in (np.array([[np.nan, 1.]]), np.array([[1., 1.]]), np.array([[-1., 2.]])):
        with pytest.raises(ValueError):
            models._from_probabilities(bad, np.array([9, 1]), 1, {})
    with pytest.raises(ValueError):
        models._from_probabilities(p, np.array([9, 9]), 1, {})
    X, _, test = samples
    y = np.tile([2, 8, 20], len(X) // 3)
    for name in ('random_forest', 'xgboost', 'quant', 'attention', 'fcn', 'dnn'):
        kind = 'sequence' if name in ('quant', 'attention', 'fcn') else 'vector'
        a, b = (X, test) if kind == 'sequence' else (X[:, 0], test[:, 0])
        codes, info = models.predict(name, example(kind, name), a, y, b, 42)
        assert np.isin(codes, [2, 8, 20]).all()
        assert (info['probabilities'][:, 12] == 0).all()
        check_codes(codes, info, len(test))


def test_invalid_and_nan_features(samples):
    X, y, test = samples
    train = X[:, 0].copy()
    train[:, 1] = np.nan
    test = test[:, 0]
    for name in ('random_forest', 'extra_trees', 'lightgbm', 'xgboost'):
        settings = example('vector', name)
        codes, info = models.predict(name, settings, train, y, test, 1)
        check_codes(codes, info, len(test))
    with pytest.raises(ValueError, match='missing values'):
        models.predict('svm', example('vector', 'svm'), train, y, test, 1)
    train[0, 1] = np.inf
    with pytest.raises(ValueError):
        models.predict('dnn', example('vector', 'dnn'), train, y, test, 1)
    with pytest.raises(ValueError):
        models.predict('quant', example('sequence', 'quant'), X[:, :-1], y, X[:, :-1], 1)


def test_tsai_optimizer_and_mantis_logistic(samples):
    import torch
    options = example('vector', 'wang_mlp_tsai')['optimizer']
    weight = torch.nn.Parameter(torch.ones((2, 3), dtype=torch.float64))
    bias = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    optimizer = models._tsai_optimizer([weight, bias], options)
    for p in (weight, bias):
        p.grad = torch.full_like(p, 0.5)
    optimizer.step()
    delta = 0.001 * 0.5 / (0.5 + 1e-5)
    np.testing.assert_allclose(weight.detach().numpy(), 1 - 0.001 * 0.01 - delta)
    np.testing.assert_allclose(bias.detach().numpy(), 1 - delta)
    assert optimizer.param_groups[0]['betas'] == (0.9, 0.99)
    X, y, test = samples
    settings = example('vector', 'logistic_regression', max_iter=500)
    estimator = models._vector_model('logistic_regression', settings, 0, y, None)
    assert estimator[-1].max_iter == 500 and estimator[-1].solver == 'lbfgs'
    codes, info = models.predict('logistic_regression', settings, X[:, 0], y, test[:, 0], 0)
    check_codes(codes, info, len(test))


@pytest.mark.parametrize('name, count', [('ts2vec_svm', 10), ('moment_svm', 9)])
def test_svm_training_validation(samples, name, count):
    X, y, test = samples
    y = y % 3
    features = y[:, None] + X[:, 0] * 0.01
    groups = np.arange(len(y)) // 3
    settings = example('vector', name)
    cv = models._vector_model(name, settings, 42, y, groups)
    assert len(cv.cv) == 5 and len(cv.param_grid['C']) == count
    assert (np.inf in cv.param_grid['C']) == (name == 'ts2vec_svm')
    for train, val in cv.cv:
        assert not np.intersect1d(groups[train], groups[val]).size
    codes, info = models.predict(name, settings, features, y, test[:, 0], 42, groups=groups)
    check_codes(codes, info, len(test))


def test_java_output_requires_archive_order_and_times(tmp_path):
    path = tmp_path / 'testFold0.csv'
    lines = ['Crop,FastEE,test,0,MILLISECONDS,PREDICTIONS,', 'params', '0.5,2000,15,0,0,24']
    for label in (1, 4):
        lines.append(f'{label},1,,' + ','.join(str(int(i == 1)) for i in range(24)))
    path.write_text('\n'.join(lines))
    pred, info = historical._read_java_result(path, 'FastEE', [1, 4], 0)
    assert pred.tolist() == [1, 1] and info['predict_seconds'] == 0.015
    with pytest.raises(ValueError):
        historical._read_java_result(path, 'FastEE', [4, 1], 0)
    lines[0] = lines[0].replace('test,0', 'test,1')
    path.write_text('\n'.join(lines))
    with pytest.raises(ValueError):
        historical._read_java_result(path, 'FastEE', [1, 4], 0)
    pred, info = historical._read_java_result(path, 'FastEE', [1, 4], 1)
    assert info['resample'] == 1 and pred.tolist() == [1, 1]
    for invalid in ('0.5,-1,15,0,0,24', '0.5,2,15,0,0,13', '0.25,2,15,0,0,24'):
        lines[2] = invalid
        path.write_text('\n'.join(lines))
        with pytest.raises(ValueError):
            historical._read_java_result(path, 'FastEE', [1, 4], 1)


def test_java_binary_time_units(tmp_path):
    path = tmp_path / 'testFold0.csv'
    probs = ','.join(str(int(i == 1)) for i in range(24))

    def parse(classifier, fit, predict, elapsed):
        path.write_text(f'Crop,{classifier},test,0,NANOSECONDS,PREDICTIONS,\n'
                        f'params\n0.5,{fit},{predict},0,0,24\n'
                        f'1,1,,{probs},,10000000,,\n4,1,,{probs},,20000000,,\n')
        return historical._read_java_result(path, classifier, [1, 4], 0, elapsed)[1]

    spatial = parse('S-BOSS', 1_154_978_920_000_000, 30_000_000, 2.4)
    assert spatial['fit_seconds'] == pytest.approx(1.15497892)
    assert spatial['java_fit'] == '1154978920000000'
    assert spatial['child_wall_seconds'] == 2.4
    saturated = parse('S-BOSS', 2**63 - 1, 30_000_000, 10_000)
    assert saturated['fit_is_upper_bound'] and saturated['fit_seconds'] == 9_999.97
    fast = parse('FastEE', 2_000_000_000, 0, 2.25)
    assert fast['predict_seconds'] == pytest.approx(0.03) and fast['java_predict'] == '0'
    with pytest.raises(ValueError, match='elapsed wall time'):
        parse('FastEE', 2_000_000_000, 0, 1.9)
    with pytest.raises(ValueError, match='timing conversion'):
        parse('S-BOSS', 123, 30_000_000, 2.4)


def test_release_errors_and_digests(tmp_path, monkeypatch):
    broken = [sys.executable, '-B', '-c', 'raise ImportError("missing release dependency")']
    with pytest.raises(RuntimeError, match='missing release dependency'):
        historical._run_release(broken, tmp_path, tmp_path / 'predictions.npz')
    monkeypatch.setenv('KIRBY_CROP_BAKEOFF_JARS', str(tmp_path))
    (tmp_path / 'tsml-forest.jar').write_bytes(b'wrong release')
    with pytest.raises(ValueError, match='SHA-256'):
        historical._java_predictions('PF', None, None, None, tmp_path, 0)
    monkeypatch.delenv('KIRBY_CROP_BAKEOFF_PYTHON', raising=False)
    with pytest.raises(FileNotFoundError, match='KIRBY_CROP_BAKEOFF_PYTHON'):
        historical._python_predictions('1NN-DTW', None, None, None, tmp_path, 0)


def test_weasel_vote_and_table_arguments(tmp_path, samples, monkeypatch):
    class Vote:
        def __init__(self, name, random_state, n_jobs, **kwargs):
            self.kwargs = kwargs
            assert n_jobs == 1 and random_state == 17

        def get_params(self, deep):
            return self.kwargs

        def fit(self, train, labels):
            self.classes_ = np.unique(labels)

        def predict(self, test):
            return np.arange(len(test))

        def predict_proba(self, test):
            assert self.kwargs == {'support_probabilities': True}
            return np.eye(24)[self.predict(test)]

    class Module:
        __file__ = 'synthetic'
        _set_bakeoff_classifier = Vote

    monkeypatch.setattr(historical, '_load_constructor', lambda: Module)
    monkeypatch.setattr(historical, '_verify_versions', lambda label: {})
    monkeypatch.chdir(tmp_path)
    train, y, test = samples
    np.savez('input.npz', train=train.transpose(0, 2, 1), labels=y, test=test.transpose(0, 2, 1))
    historical._run_python_classifier('WEASEL-2', 17)
    with np.load('predictions.npz', allow_pickle=False) as data:
        assert data['predictions'].tolist() == [0, 9, 10]
        assert 'probabilities' not in data
    historical._run_python_classifier('weasel_v2_logistic', 17)
    with np.load('predictions.npz', allow_pickle=False) as data:
        assert data['probabilities'].shape == (3, 24)
    for name in ('signatures_rf500', 'tsfresh_rf500'):
        assert historical._classifier(Module, name, 17).kwargs['estimator'].n_estimators == 500
    assert historical._classifier(Module, 'cif_500_half', 17).kwargs == {
        'n_estimators': 500, 'max_interval_length': 0.5}


@pytest.mark.skipif(not os.getenv('KIRBY_BENCHMARKS_DIR'), reason='Needs Crop archive')
def test_archive_arff():
    from experiments.papers import crop_data
    data = crop_data.load()
    folder = Path(os.environ['KIRBY_BENCHMARKS_DIR']) / 'ucr_crop/raw/Crop'
    for part, mask in [('TRAIN', data.train), ('TEST', ~data.train)]:
        labels = historical._archive_labels(folder / f'Crop_{part}.arff',
                                            data.X_source[mask].transpose(0, 2, 1))
        np.testing.assert_array_equal(data.y[mask], labels)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_BAKEOFF_PYTHON'), reason='Needs published environment')
def test_isolated_historical_interpreter(tmp_path, samples):
    X, y, test = samples
    pred, info = historical._python_predictions(
        '1NN-DTW', X[:, :, :1].transpose(0, 2, 1).astype(float), y,
        test[:, :, :1].transpose(0, 2, 1).astype(float), tmp_path, 17)
    assert info['versions'] == historical._REQUIREMENTS
    assert info['resample'] == 17
    assert info['child_peak_rss_bytes'] > 0
    assert info['prediction_order'][:3] == [0, 9, 10]
    check_codes(pred, info, len(test))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_BAKEOFF_PYTHON'), reason='Needs published environment')
@pytest.mark.parametrize('key', [
    'WEASEL-2', 'weasel_v2_logistic', 'CIF', 'cif_500_half',
    'TSFresh', 'tsfresh_rf500', 'Signatures', 'signatures_rf500', 'MrSQM',
])
def test_isolated_source_settings(tmp_path, samples, key):
    """Exercise each disagreement with both the release and the listed settings."""
    X, y, test = samples
    # Give tsfresh a real training signal for its internal feature selection.
    train = X[:, None, :, 0].astype(float) * 0.01 + y[:, None, None]
    heldout = test[:, None, :, 0].astype(float) * 0.01 + np.array([0, 23, 4])[:, None, None]
    pred, info = historical._python_predictions(key, train, y, heldout, tmp_path, 17)
    assert info['resample'] == 17
    if key in ('TSFresh', 'tsfresh_rf500'):
        assert info['heldout_imputation'] == historical._ORIGINAL_IMPUTER
    else:
        assert 'heldout_imputation' not in info
    if key == 'WEASEL-2':
        assert 'probabilities' not in info and info['prediction_rule'] == 'predict'
    else:
        assert info['prediction_order'][:3] == [0, 9, 10]
        assert info['probabilities'].shape == (3, 24)
    check_codes(pred, info, len(test))


def _historical_check(tmp_path, script, *names):
    preamble = """
import sys
sys.path.insert(0, sys.argv[1])
from experiments.papers import crop_bakeoff as release
module = release._load_constructor()
"""
    env = dict(os.environ, PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='',
               TF_NUM_INTEROP_THREADS='1', TF_NUM_INTRAOP_THREADS='1')
    env.pop('PYTHONPATH', None)
    subprocess.run([env['KIRBY_CROP_BAKEOFF_PYTHON'], '-B', '-u', '-c',
                    preamble + script, str(BASE / 'tests'), *names],
                   cwd=tmp_path, env=env, check=True)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_QUANT_REPLAY'), reason='Needs the historical worker output')
def test_isolated_quant_release_runner():
    """Compare the original runner reading .ts files with the saved Crop worker."""
    root = Path(tempfile.mkdtemp(prefix='quant_release_', dir=os.environ['KIRBY_CROP_CHECK_DIR']))
    print(root, flush=True)
    _historical_check(root, """
import json
import os
from pathlib import Path
import numpy as np
from tsml_eval.experiments.experiments import load_and_run_classification_experiment
from tsml_eval.utils.experiments import load_experiment_data

print(release._verify_versions('QUANT'))
source = str(Path(os.environ['KIRBY_BENCHMARKS_DIR']) / 'ucr_crop/raw')
training, y, test, t, resample = load_experiment_data(source, 'Crop', 0, False)
assert not resample
for split, values, labels in [('TRAIN', training, y), ('TEST', test, t)]:
    raw = np.loadtxt(Path(source) / 'Crop' / f'Crop_{split}.txt')
    assert np.array_equal(values[:, 0, :], raw[:, 1:])
    assert np.array_equal(labels, raw[:, 0].astype(int).astype(str))
clf = release._classifier(module, 'QUANT', 0)
load_and_run_classification_experiment(source, str(Path.cwd()), 'Crop', clf,
                                       classifier_name='QUANT', resample_id=0)
path = Path('QUANT/Predictions/Crop/testResample0.csv')
with path.open() as stream:
    print(stream.readline().strip())
    print(stream.readline().strip())
    score = float(stream.readline().split(',')[0])
    output = np.loadtxt(stream, delimiter=',', usecols=[0, 1, *range(3, 27)])
assert output.shape == (16800, 26)
order = np.unique(y).astype(int) - 1
truth, predicted = order[output[:, :2].astype(int)].T
proba = output[:, 2:][:, np.argsort(order)]
with np.load(os.environ['KIRBY_CROP_QUANT_REPLAY'], allow_pickle=False) as arrays:
    spec = json.loads(str(arrays['metadata']))['spec']
    assert spec['split'] == 'archive' and spec['seed'] == 0 and spec['model'] == 'bakeoff_QUANT'
    assert np.array_equal(truth, arrays['y_true'])
    assert score == np.mean(predicted == truth)
    different = (predicted != arrays['y_pred'])
    print(json.dumps(dict(accuracy=score, correct=int(np.sum(predicted == truth)),
                          changed=int(different.sum()), ties=int(np.sum(
                              (proba == proba.max(1, keepdims=True)).sum(1) > 1)),
                          maximum=float(np.max(abs(proba-arrays['probabilities']))))))
    np.testing.assert_array_equal(predicted, arrays['y_pred'])
    np.testing.assert_array_equal(proba, arrays['probabilities'])
""")


def test_source_batch_imputation_classified_separately():
    affected = {name for name, config in historical.candidates()
                if config.get('heldout_imputation') == historical._ORIGINAL_IMPUTER}
    assert affected == {'bakeoff_FreshPRINCE', 'bakeoff_TSFresh', 'tsfresh_rf500'}
    for name in affected:
        assert models.is_source_only(name)
        for split in ('individual', 'unique_sequence'):
            with pytest.raises(ValueError):
                models.validate_combination('sequence', name, example('sequence', name), 'raw', split, 0)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_BAKEOFF_PYTHON'), reason='Needs published environment')
def test_isolated_source_imputation(tmp_path):
    """With the authors' imputer the same flat sample depends on the other test samples."""
    _historical_check(tmp_path, """
import numpy as np
from aeon.transformations.collection.feature_based import TSFreshFeatureExtractor
release._verify_versions('FreshPRINCE')
tr = TSFreshFeatureExtractor(default_fc_parameters={'autocorrelation': [{'lag': 1}]}, n_jobs=1)
ramp = np.arange(46, dtype=float)
x = np.stack([np.zeros(46), ramp, (-1.) ** ramp])[:, None, :]
tr.fit(x[1:])
alone, alongside, changed = [np.asarray(tr.transform(x[idx]))[:, 0] for idx in ([0], [0, 1], [0, 2])]
assert alone[0] == 0 and alongside[0] == alongside[1] > 0 and changed[0] == changed[1] < 0
print('Original imputation for the flat sample', alone[0], alongside[0], changed[0])
""")


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_BAKEOFF_PYTHON'), reason='Needs published environment')
def test_published_classifier_constructors(tmp_path):
    # Test all optional dependencies inside the separate release interpreter.
    _historical_check(tmp_path, """
failed = {}
for label in (*release._PYTHON, *release._README):
    try:
        base = release._README[label][0] if label in release._README else label
        release._verify_versions(base)
        classifier = release._classifier(module, label, 13)
        assert callable(classifier.fit) and callable(classifier.predict_proba)
        if hasattr(classifier, 'random_state'):
            assert classifier.random_state in (None, 13)
        if label in ('TSF', 'STSF', 'R-STSF', 'RISE', 'DrCIF'):
            assert classifier.n_estimators == 500
        if label == 'CIF':
            assert classifier.n_estimators == 200
        if label == 'cif_500_half':
            assert classifier.n_estimators == 500 and classifier.max_interval_length == 0.5
        if label in ('tsfresh_rf500', 'signatures_rf500'):
            assert classifier.estimator.n_estimators == 500
        if label in ('WEASEL-2', 'weasel_v2_logistic'):
            assert classifier.support_probabilities == (label == 'weasel_v2_logistic')
        if label == 'RISE':
            assert classifier.min_interval_length == 16
        if label in ('InceptionTime', 'H-InceptionTime'):
            assert classifier.n_epochs == 1500 and classifier.n_classifiers == 5
            assert classifier.use_custom_filters == (label == 'H-InceptionTime')
        print(label, type(classifier).__name__)
    except Exception as exc:
        failed[label] = str(exc)
if failed:
    raise RuntimeError(failed)
""")


_SHORT = {
    'statistics': ('ShapeDTW', 'GRAIL', 'Catch22', 'FreshPRINCE', 'RSF'),
    'interval': ('R-STSF', 'RISE', 'TSF', 'STSF', 'DrCIF'),
    'words': ('BOSS', 'cBOSS', 'TDE', 'WEASEL-1'),
    'shapelets': ('STC', 'RDST', 'RIST'),
    'kernels': ('QUANT', 'ROCKET', 'MiniROCKET', 'MR', 'Arsenal', 'Hydra', 'MR-Hydra'),
    'networks': ('CNN', 'ResNet', 'InceptionTime', 'H-InceptionTime', 'LITETime'),
    'hybrids': ('HC1', 'HC2'),
}


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_BAKEOFF_PYTHON'), reason='Needs published environment')
@pytest.mark.parametrize('family', _SHORT)
def test_isolated_short_fits(tmp_path, family):
    """Exercise the optional fit dependencies without changing any sweep settings."""
    full = {'1NN-DTW', 'MrSQM'} | {label for label, _ in historical._README.values()}
    assert full | set().union(*_SHORT.values()) == set(historical._PYTHON)
    _historical_check(tmp_path, """
import time
import traceback
import numpy as np

y = np.tile(np.arange(3), 8)
rng = np.random.default_rng(102)
pattern = np.sin(np.arange(1, 4)[:, None, None] * np.arange(46) * 0.12)
train = pattern[y] + rng.normal(scale=0.1, size=(24, 1, 46))
test = pattern + rng.normal(scale=0.1, size=(3, 1, 46))
limits = dict(n_epochs=1, n_classifiers=1, n_estimators=2, num_kernels=168,
              n_parameter_samples=4, max_ensemble_size=3, randomly_selected_params=2,
              n_shapelet_samples=30, max_shapelets=20)
failed = {}
for label in sys.argv[2:]:
    try:
        start = time.monotonic()
        print('Checking', label)
        release._verify_versions(label)
        clf = release._classifier(module, label, 17)
        params = clf.get_params(deep=False)
        options = {k: v for k, v in limits.items() if k in params}
        if label in ('HC1', 'HC2'):
            options = clf.get_test_params()
        if label == 'STC':
            from aeon.classification.sklearn import RotationForestClassifier
            options['estimator'] = RotationForestClassifier(n_estimators=2)
        if label == 'RIST':
            options.update(n_intervals=2, n_shapelets=4)
        if label in ('Catch22', 'RIST'):
            options['estimator'] = params['estimator'].set_params(n_estimators=2)
        clf.set_params(**options)
        clf.fit(train.copy(), y.copy())
        p = np.asarray(clf.predict_proba(test.copy()))
        assert np.array_equal(clf.classes_, np.arange(3)) and p.shape == (3, 3)
        assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
        assert np.allclose(p.sum(axis=1), 1)
        print('Passed', label, options, time.monotonic() - start)
    except Exception as exc:
        traceback.print_exc()
        failed[label] = str(exc)
if failed:
    raise RuntimeError(failed)
""", *_SHORT[family])


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_RESAMPLES'), reason='Needs original Java indices')
@pytest.mark.parametrize('resample', [0, 29])
def test_java_files(tmp_path, resample):
    from experiments.papers import crop_data
    data = crop_data.load()
    train, test = next(crop_data.published_indices(
        data, Path(os.environ['KIRBY_CROP_RESAMPLES']), [resample]))
    labels = historical._java_files(data.X_source[train].transpose(0, 2, 1), data.y[train],
                                    data.X_source[test].transpose(0, 2, 1), tmp_path, resample)
    np.testing.assert_array_equal(labels, data.y[test])
    assert sorted(p.name for p in (tmp_path / 'data/Crop').iterdir()) == [
        f'Crop{resample}_TEST.arff', f'Crop{resample}_TRAIN.arff']


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_RESAMPLES'), reason='Needs original Java indices')
def test_java_published_spatial_results():
    """Compare the authors' 2019 labels, probabilities and accuracy in the given order."""
    from experiments.papers import crop_data
    indices = Path(os.environ['KIRBY_CROP_RESAMPLES'])
    source = indices.with_name('HC2_Crop_SBOSS.zip')
    if not source.exists():
        pytest.skip('Needs the 60 published S-BOSS files for Crop')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        'b4b357fc6c25c75a675feee744db565fdaa4704bd753e7e9caf6362356520c8f')
    data = crop_data.load()
    scores, ties = [], []
    with zipfile.ZipFile(source) as z:
        prefix = 'FullUnivariateResults/S-BOSS/Predictions/Crop/'
        for number, (train, test) in enumerate(crop_data.published_indices(data, indices, range(30))):
            lines = z.read(f'{prefix}trainFold{number}.csv').splitlines()
            y = [int(s.split(b',', 1)[0]) for s in lines[3:]]
            np.testing.assert_array_equal(y, data.y[train])
            path = zipfile.Path(z, f'{prefix}testFold{number}.csv')
            codes, info = historical._read_java_result(path, 'SpatialBOSS', data.y[test], number)
            scores.append(crop_data.accuracy(data.y[test], codes))
            p = info['probabilities']
            np.testing.assert_array_equal(p.argmax(axis=1), codes)
            ties.append(int(np.sum((p == p.max(axis=1, keepdims=True)).sum(axis=1) > 1)))
    assert scores[0] == 11927 / 16800
    assert sum(scores) / 30 == pytest.approx(0.7077857142857144, abs=1e-15)
    assert ties[0] == 922 and sum(ties) == 28467


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_BAKEOFF_JARS'), reason='Needs published Java jars')
@pytest.mark.parametrize('label,resample', [('S-BOSS', 0), ('EE', 1), ('PF', 2), ('TS-CHIEF', 3)])
def test_isolated_java_classifier(tmp_path, samples, monkeypatch, label, resample):
    """Exercise the original command and result parser using synthetic sequences."""
    X, y, test = samples
    expected = np.array([2, 19, 7])

    def fixture(train, labels, heldout, folder, number):
        target = folder / 'data/Crop'
        target.mkdir(parents=True)
        header = ['@relation Crop', *(f'@attribute att{i} numeric' for i in range(46)),
                  '@attribute target {' + ','.join(str(i) for i in range(1, 25)) + '}', '@data']
        for part, values, codes in [('TRAIN', train, labels), ('TEST', heldout, expected)]:
            path = target / f'Crop{number}_{part}.arff'
            np.savetxt(path, np.column_stack([values[:, 0, :], codes + 1]), delimiter=',',
                       fmt=['%.6f'] * 46 + ['%d'], header='\n'.join(header), comments='')
        return expected

    monkeypatch.setattr(historical, '_java_files', fixture)
    monkeypatch.setenv('JAVA_TOOL_OPTIONS', f'-Xmx768m -Duser.home={tmp_path}')
    codes, info = historical._java_predictions(
        label, X.transpose(0, 2, 1), y, test.transpose(0, 2, 1), tmp_path, resample)
    assert info['resample'] == info['command_fold'] == resample
    assert 0 < info['fit_seconds'] < info['child_wall_seconds']
    assert 0 < info['predict_seconds'] < info['child_wall_seconds']
    check_codes(codes, info, len(test))
