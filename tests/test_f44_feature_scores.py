"""Use the registered importance methods with synthetic views and no fitted models."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE / 'experiments' / 'framework')]
import f44_feature_scores as f44

COMMON = {
    'ts_saliency_abs', 'ts_saliency_signed', 'ts_input_x_gradient',
    'ts_smoothgrad', 'ts_smoothgrad_sq', 'ts_vargrad',
    'ts_gradientshap_5', 'ts_gradientshap_50', 'ts_deepliftshap',
    'ts_guided_backprop', 'ts_deconvolution', 'ts_timing_3', 'ts_timing_50',
} | {f'ts_{method}_{baseline}' for method in ('integrated_gradients', 'deeplift')
     for baseline in ('zeros', 'train_mean', 'uniform01', 'real_series')}
FLAT = {'ts_flat_lightgbm_gain', 'ts_flat_treeshap', 'ts_flat_deeplift'}


@pytest.mark.parametrize('kind', ['per_series', 'per_time_step'])
def test_candidate_names(kind):
    if kind == 'per_series':
        expected = {f'{name}@{net}' for name in COMMON | {'ts_lrp_epsilon', 'ts_lrp_gamma'}
                    for net in ('fcn_placeholder', 'fcn_dec02')}
        expected.update(('ts_gradcam_xcm@xcm', 'ts_gradcam_mtex_cnn@mtex_cnn'))
    else:
        expected = {f'{name}@{net}' for name in COMMON
                    for net in ('lstm_placeholder', 'causal_fcn_dec02')}
    names = f44.candidates(kind)
    assert len(names) == len(set(names)) == (51 if kind == 'per_series' else 45)
    assert set(names) == expected | FLAT


def training(kind='per_time_step'):
    return dict(views={'a': np.ones((4, 3, 2)), 'b': np.zeros((4, 3, 1))},
                labels=np.arange(4), groups=np.arange(4),
                input_kind=kind, task_type='regression', network_timeout_seconds=2700,
                importance_epochs={k: i + 7 for i, k in enumerate(f44.networks(kind))},
                label_horizon=2 if kind == 'per_time_step' else None)


@pytest.fixture
def stubs(monkeypatch):
    from kirby.importance import ts_networks, ts_attribution
    calls = SimpleNamespace(training=[], scoring=[], now=0., seconds=0., answer=None)

    def fake_training(name, view, labels, **settings):
        calls.training.append((name, view, labels, settings))
        calls.now += 4.
        return SimpleNamespace(name=name, seconds=4.)

    def fake_importance(X, labels, **settings):
        calls.scoring.append(settings)
        calls.now += calls.seconds
        if calls.answer:
            return calls.answer(X, settings)
        return np.ones(X.shape[-1])

    monkeypatch.setattr(ts_networks, 'train_ts_network', fake_training)
    monkeypatch.setattr(ts_attribution, 'ts_feature_importance', fake_importance)
    monkeypatch.setattr(f44, 'perf_counter', lambda: calls.now)
    return calls


@pytest.mark.parametrize('kind,networks', [('per_series', 4), ('per_time_step', 2)])
def test_all_candidates_share_networks_only_on_same_split(kind, networks, stubs):
    inputs = training(kind)
    split = f44.FeatureScores(**inputs)
    names = f44.candidates(kind)
    for method in names:
        result = split.score(method)
        assert set(result) == set(inputs['views'])
        assert all(len(result[k]) == v.shape[-1] for k, v in inputs['views'].items())
        assert result is split.score(method)
        call = stubs.scoring[-1]
        assert call['groups'] is inputs['groups']
        assert call['epochs'] == inputs['importance_epochs'].get(call['network'])
        assert call['label_horizon'] == inputs['label_horizon']
        if method in FLAT:
            assert call['network'] is call['trained'] is None
            assert split.network_seconds_for(method) == 0
        else:
            assert call['trained'].name == call['network'] == method.split('@')[1]
            assert split.network_seconds_for(method) == 8.
    assert len(stubs.scoring) == 2 * len(names)
    assert len(stubs.training) == 2 * networks
    for network, _, _, settings in stubs.training:
        assert settings['epochs'] == inputs['importance_epochs'][network]
        assert settings['timeout_seconds'] == 2700
    assert split.network_seconds == 8. * networks
    f44.FeatureScores(**inputs).score(names[0])
    assert len(stubs.training) == 2 * networks + 2


@pytest.mark.parametrize('method', ['ts_saliency_abs@lstm_placeholder', 'ts_flat_lightgbm_gain'])
def test_twenty_minutes_cover_all_views_and_failure_is_remembered(stubs, method):
    split = f44.FeatureScores(**training())
    stubs.seconds = 601.
    for _ in range(2):
        with pytest.raises(TimeoutError, match='on b'):
            split.score(method)
    assert [c['timeout_seconds'] for c in stubs.scoring] == [1200, 599.]
    stubs.seconds = 1.
    assert set(split.score('ts_saliency_abs@causal_fcn_dec02')) == {'a', 'b'}


@pytest.mark.parametrize('bad', [None, np.array([np.inf]), np.array([np.nan]),
                                 np.ones(2), np.ones((1, 1))])
def test_invalid_second_view_rejects_entire_method(stubs, bad):
    split = f44.FeatureScores(**training())
    stubs.answer = lambda X, settings: np.ones(2) if settings['view'] == 'a' else bad
    for _ in range(2):
        with pytest.raises(ValueError, match='finite feature scores'):
            split.score('ts_flat_treeshap')
    assert len(stubs.scoring) == 2


def test_raised_timeout_and_invalid_method(stubs):
    from kirby.importance.ts_deadline import ImportanceTimeout
    split = f44.FeatureScores(**training())

    def expire(X, settings):
        raise ImportanceTimeout('test timeout')

    stubs.answer = expire
    with pytest.raises(ValueError, match='Unexpected importance'):
        split.score('ts_lrp_gamma@lstm_placeholder')
    for _ in range(2):
        with pytest.raises(TimeoutError, match='test timeout'):
            split.score('ts_flat_deeplift')
    assert len(stubs.scoring) == 1 and not stubs.training
