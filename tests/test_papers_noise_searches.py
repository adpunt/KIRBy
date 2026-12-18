"""A failed search or missing estimator must stop Papers noise fits."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared, decided_grid
from experiments.noise import d_vs_dprime, noise_helpers


@pytest.fixture
def data():
    return dict(labels=np.arange(10, dtype=float), reps={'x': np.arange(20).reshape(10, 2)})


def test_papers_requires_every_configuration_for_noisy_labels(monkeypatch, data):
    def search(*args, **kwargs):
        if kwargs.get('require_complete_search'):
            raise RuntimeError('configuration failed')
        return {}

    monkeypatch.setattr(_shared, 'fold_neighbour_space_recipes', search)
    args = dict(fold_i=0, train_idx=np.arange(8), n_folds=5)
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    assert noise_helpers.fold_configurations(data, 'logd', **args) == {}
    monkeypatch.setenv('KIRBY_PAPERS_RUN', '1')
    with pytest.raises(RuntimeError, match='configuration failed'):
        noise_helpers.fold_configurations(data, 'logd', **args)


@pytest.mark.parametrize('selected', [True, False])
def test_noise_dnn_requires_complete_search_on_either_grid(monkeypatch, data, selected):
    from experiments.noise import n09_lnl_survey as n09

    def search(*args, **kwargs):
        assert ('fixed_grid' in kwargs) is not selected
        models = kwargs.get('fixed_grid', kwargs)['models']
        assert isinstance(models['dnn'], n09._BaselineDNN)
        if kwargs.get('require_complete_search'):
            raise RuntimeError('configuration failed')
        return {}

    monkeypatch.setattr(decided_grid, 'decided_models',
                        lambda *a: ['svm', 'dnn' if selected else 'rf'])
    monkeypatch.setattr(decided_grid, 'fast_model_search_kwargs', lambda *a: ({}, []))
    monkeypatch.setattr(_shared, 'search_on_fold', search)
    monkeypatch.setattr(n09, '_DNN_ENTRY_MEMO', {})
    args = dict(fold_i=0, train_idx=np.arange(8), val_idx=np.arange(8, 10), n_folds=5,
                y_search_train=data['labels'][:8], is_clf=False, classes_=None,
                task_type='regression', metric=('rmse', None, True))
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    assert 'failed' in n09._dnn_fold_entry(data, 'logd', **args)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', '1')
    with pytest.raises(RuntimeError, match='configuration failed'):
        n09._dnn_fold_entry(data, 'logd', **args)


def test_papers_reports_missing_model_and_training_size(monkeypatch, data):
    monkeypatch.setattr(_shared, 'get_model_factories', lambda *a, **kw: {})
    x, y = data['reps']['x'], data['labels']
    args = ('logd', None, x[:8], y[:8], x[8:], y[8:])
    kwargs = dict(metric=('rmse', None, True), task_type='regression', models=['svm'])
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    assert d_vs_dprime.score_d_dprime(*args, **kwargs) == {}
    monkeypatch.setenv('KIRBY_PAPERS_RUN', '1')
    with pytest.raises(ValueError, match='logd: no factory for svm at 8 training samples'):
        d_vs_dprime.score_d_dprime(*args, **kwargs)
