"""C16, C17 and C18 use validated probabilities for binary AUROC in Papers."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.complexity import c16_feature_selection_as_regularization as c16
from experiments.complexity import c17_information_theoretic_decomposition as c17
from experiments.complexity import c18_diversity_vs_depth as c18
from kirby._ranking import AUROCError
from kirby.find_best_hybrid import BUILTIN_METRICS


X = np.arange(8).reshape(4, 2)
Y = np.array([0, 1, 0, 1])


class _Labels:
    def predict(self, x):
        return np.ones(len(x), dtype=int)


class _Probabilities(_Labels):
    classes_ = np.array([1, 0])

    def __init__(self, problem=None):
        self.problem = problem
        self.calls = 0

    def predict_proba(self, x):
        self.calls += 1
        if self.calls == 1:
            if self.problem == 'exception':
                raise ValueError('failed probability calculation')
            if self.problem == 'invalid':
                return np.full((len(x), 2), .8)
        p = np.array([.1, .9, .2, .8])
        return np.stack([p, 1 - p], axis=1)


@pytest.fixture(params=[c16, c17, c18], ids=['c16', 'c17', 'c18'])
def score(request, monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    module = request.param

    def evaluate(model, metric='auc'):
        fn = BUILTIN_METRICS[metric][0]
        if module is c17:
            return fn(Y, c17._c17_predict(model, X, fn))
        return module._score_prediction(model, X, Y, fn, 'classification')

    return evaluate


def test_positive_class_follows_the_fitted_model(score):
    model = _Probabilities()
    assert score(model) == 1.0
    assert model.calls == 1


@pytest.mark.parametrize('problem', ['exception', 'invalid'])
def test_auroc_cannot_retry_a_failed_prediction(score, problem):
    model = _Probabilities(problem)
    with pytest.raises(AUROCError):
        score(model)
    assert model.calls == 1


def test_class_labels_are_still_valid_for_accuracy(score, monkeypatch):
    model = _Labels()
    assert score(model, 'accuracy') == .5
    with pytest.raises(AUROCError):
        score(model)
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert score(model) == .5
