"""A failed Papers fit must never score a view with a different evaluator."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn import ensemble

from experiments.papers import ledger, worker
from kirby import hybrid


X_TRAIN = np.arange(8.0).reshape(4, 2)
X_VAL = np.arange(4.0).reshape(2, 2)
Y_TRAIN = np.array([0, 1, 1, 0])
Y_VAL = np.array([0, 1])


@pytest.fixture
def models(monkeypatch):
    """Only the evaluator dispatch and the scoring code are real."""
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    monkeypatch.setattr(hybrid, '_EVALUATOR_FALLBACKS_SEEN', set())
    monkeypatch.setattr(hybrid, 'warn_once', Mock())
    models = {}
    for name in ('dnn', 'cnn', 'bnn'):
        model = models[name] = Mock()
        model.return_value.fit.side_effect = RuntimeError(f'{name} synthetic fit failure')
        module = SimpleNamespace(**{name.upper() + kind: model
                                    for kind in ('Classifier', 'Regressor')})
        monkeypatch.setitem(sys.modules, f'kirby.models.{name}', module)
    forest = models['rf'] = Mock()
    forest.return_value.predict.return_value = Y_VAL
    monkeypatch.setattr(ensemble, 'RandomForestRegressor', forest)
    monkeypatch.setattr(ensemble, 'RandomForestClassifier', forest)
    return models


def evaluate(name, is_clf=False):
    return hybrid._evaluate_allocation(
        X_TRAIN, X_VAL, Y_TRAIN, Y_VAL, internal_evaluator=name, is_clf=is_clf)


@pytest.mark.parametrize('name', ['dnn', 'dnn_small', 'dnn_wide', 'cnn', 'bnn'])
@pytest.mark.parametrize('is_clf', [False, True])
def test_papers_stops_before_any_substitution(models, monkeypatch, tmp_path, name, is_clf):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    requested = name.split('_')[0]
    substitute = 'rf' if requested == 'dnn' else 'dnn'
    with pytest.raises(SystemExit, match='synthetic fit failure') as caught:
        evaluate(name, is_clf)
    assert caught.value.__cause__ is models[requested].return_value.fit.side_effect
    assert f'internal_evaluator={name!r}' in str(caught.value)
    assert repr(substitute) in str(caught.value)
    models[substitute].assert_not_called()
    models['rf'].assert_not_called()
    hybrid.warn_once.assert_not_called()
    assert not hybrid._EVALUATOR_FALLBACKS_SEEN


@pytest.mark.parametrize('step', ['search_pruned', 'search_fast', 'search_reps_excluded'])
def test_worker_refuses_even_after_an_earlier_warning(models, monkeypatch, tmp_path, step):
    # Outside Papers, both calls still use the forest and warn just once.
    assert evaluate('dnn') == evaluate('dnn') == 1.0
    assert models['rf'].call_count == 2
    hybrid.warn_once.assert_called_once()
    settings = ledger.default_settings(tmp_path / 'cache', None)
    monkeypatch.setattr(worker, 'read_settings', lambda root: settings)
    row = dict(kind='dataset', dataset='logd')
    _, env, _ = worker.command_for('logd', row, step, 'search_f0', tmp_path)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', env['KIRBY_PAPERS_RUN'])
    with pytest.raises(SystemExit, match='dnn synthetic fit failure'):
        evaluate('dnn')
    assert models['rf'].call_count == 2


@pytest.mark.parametrize('context', ['unit', 'process_pool', 'thread_pool'])
def test_prediction_in_a_blend_propagates_failure(models, monkeypatch, tmp_path, context):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    if context == 'process_pool':
        monkeypatch.setattr('multiprocessing.current_process',
                            lambda: SimpleNamespace(name='ForkPoolWorker-1'))
    elif context == 'thread_pool':
        monkeypatch.setattr('threading.main_thread', lambda: object())
    expected = SystemExit if context == 'unit' else hybrid.PapersEvaluatorError
    with pytest.raises(expected) as caught:
        hybrid._score_component(
            hybrid.OBJECTIVE_PREDICTIVE, X_VAL, Y_VAL, None, False,
            X_train_raw=X_TRAIN, X_val_raw=X_VAL, y_train=Y_TRAIN,
            internal_evaluator='dnn')
    assert caught.value.__cause__ is models['dnn'].return_value.fit.side_effect
    models['rf'].assert_not_called()


def test_papers_still_uses_a_successful_dnn(models, monkeypatch, tmp_path):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    network = models['dnn'].return_value
    network.fit.side_effect = None
    network.predict.return_value = Y_VAL
    assert evaluate('dnn') == 1.0
    network.fit.assert_called_once()
    network.predict.assert_called_once()
    models['rf'].assert_not_called()
