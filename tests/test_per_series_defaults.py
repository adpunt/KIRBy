"""Compare the selected estimators directly with F41 on synthetic series."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from kirby.models.ts_defaults import FAST_PER_SERIES_MODELS, DEFAULT_PER_SERIES_MODELS
from kirby.find_best_hybrid import _resolve_models


@pytest.fixture(scope='module')
def series():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(48, 24, 2)).astype(np.float32)
    y = np.arange(len(x)) % 3
    x[:, :, 0] += 5 * y[:, None]
    return x, y


def test_fast_models_have_identical_full_settings():
    fast, full = (
        _resolve_models(None, 'classification', speed=speed, input_kind='per_series')
        for speed in ('fast', 'full')
    )
    assert fast.keys() < full.keys()
    for name, model in fast.items():
        assert type(model) is type(full[name])
        assert model.get_params() == full[name].get_params()


@pytest.mark.parametrize(
    'speed,names', [('fast', FAST_PER_SERIES_MODELS), ('full', DEFAULT_PER_SERIES_MODELS)]
)
def test_series_search_defaults(speed, names):
    models = _resolve_models(None, 'classification', speed=speed, input_kind='per_series')
    assert list(models) == names
    for name, model in models.items():
        if hasattr(model, 'epochs'):
            assert (
                model.epochs
                == {'gru_84': 250, 'resnet_453': 1500, 'litetime_195': 1500}[name]
            )


@pytest.mark.parametrize(
    'name', list(dict.fromkeys(FAST_PER_SERIES_MODELS + DEFAULT_PER_SERIES_MODELS))
)
def test_matches_f41(name, series, monkeypatch):
    import torch
    from kirby.models.ts_defaults import build_model

    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'experiments' / 'framework'))
    import f41_per_series_model_scores as f41

    monkeypatch.setattr(f41, 'NCPU', 1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    options = sorted(
        (k, f41.config_id(r))
        for k, spec in f41.MODELS.items()
        for r in f41.expand(spec['rows'], 'cross')
    )
    model, cfg = options[int(name.split('_')[-1]) - 1]
    v = f41.resolve(model, json.loads(cfg))
    x, y = series
    train = np.ascontiguousarray(x[:-6].transpose(0, 2, 1))
    test = np.ascontiguousarray(x[-6:].transpose(0, 2, 1))
    labels = y[:-6]
    m = clone(build_model(name, 'classification', epochs=1))
    m.fit(x[:-6], 3 + 2 * labels)
    if 'arch' in v:
        expected, _ = f41.fit_network(v, train, labels, test, 3, 1, float('inf'), 'cpu')
        assert len(m.networks_) == v.get('networks in ensemble', 1)
    elif model == 'QUANT':
        reference = f41.make_interval(model, v, None)
        reference.fit(train.astype(float), labels)
        expected = reference.predict_proba(test.astype(float))
    else:
        fit, transform, _ = f41.make_transform(
            v['transform'], v, SimpleNamespace(tsfresh_selected_features='efficient')
        )
        rf = RandomForestClassifier(n_estimators=100, max_features='sqrt', random_state=42)
        rf.fit(f41._clean(fit(train, labels)), labels)
        expected = rf.predict_proba(f41._clean(transform(test)))
    np.testing.assert_allclose(m.predict_proba(x[-6:]), expected, atol=1e-6)
    np.testing.assert_array_equal(m.predict(x[-6:]), 3 + 2 * expected.argmax(1))


def test_per_series_internal_evaluators(series, monkeypatch):
    from kirby import hybrid
    from kirby.models.ts_defaults import default_internal_evaluators_for

    monkeypatch.setattr(hybrid, '_TS_EVALUATOR_SETTINGS', {'epochs': 1})
    x, y = series
    for speed, expected in [
        ('fast', FAST_PER_SERIES_MODELS),
        ('full', DEFAULT_PER_SERIES_MODELS),
    ]:
        assert default_internal_evaluators_for('per_series', speed) == expected
    for name in dict.fromkeys(FAST_PER_SERIES_MODELS + DEFAULT_PER_SERIES_MODELS):
        score = hybrid._evaluate_allocation(
            x[:-6], x[-6:], y[:-6], y[-6:], internal_evaluator=name, is_clf=True
        )
        assert np.isfinite(score), name


@pytest.mark.parametrize('mode', ['decided', 'fast', 'full'])
def test_experiment_defaults_follow_the_selected_tier(mode, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from experiments.decided_grid import decided_search

    monkeypatch.setenv('KIRBY_SEARCH_SPACE', mode)
    grid = decided_search('lsst')
    expected = FAST_PER_SERIES_MODELS if mode == 'fast' else DEFAULT_PER_SERIES_MODELS
    assert grid['models'] == grid['internal_evaluators'] == expected
    assert all(method.startswith('ts_') for method in grid['importance_methods'])
