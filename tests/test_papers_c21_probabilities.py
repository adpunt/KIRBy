"""Synthetic classification checks for the C21 held-out and training scores."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.complexity import c21_single_rep_augmentation as c21
from kirby import hybrid
from kirby._ranking import AUROCError
from kirby.find_best_hybrid import BUILTIN_METRICS


Y = np.arange(12) % 2
X = np.column_stack((Y, np.arange(12))).astype(float)
TRAIN, TEST = np.arange(8), np.arange(8, 12)
AUC = BUILTIN_METRICS['auc'][0]


@pytest.fixture(autouse=True)
def _papers(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setattr(hybrid, 'internal_holdout_split', lambda *args: (TRAIN, TEST))


class _Classifier:
    classes_ = np.array([1, 0])

    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.zeros(len(x), dtype=int)

    def predict_proba(self, x):
        # Both probabilities for class 1 are below the decision threshold.
        positive = np.where(x[:, 0] > .5, .4, .1)
        return np.column_stack((positive, 1 - positive))


class _Broken(_Classifier):
    def predict_proba(self, x):
        raise ValueError('probability failure')


def _base(model, metric=AUC, y=Y):
    return c21._baseline_fold_scores(X, y, [(TRAIN, TEST)], model, metric, 2)


def test_fold_scores_follow_probability_order_and_reject_failed_seeds():
    assert _base(_Classifier) == [1.]
    factories = iter((_Classifier(), _Broken()))
    with pytest.raises(AUROCError, match='probability failure'):
        _base(lambda: next(factories))
    wrong = _Classifier()
    wrong.classes_ = np.array([2, 0])
    with pytest.raises(AUROCError):
        _base(lambda: wrong)


@pytest.mark.parametrize('rows', [TRAIN, TEST])
def test_auroc_needs_both_classes_in_each_split(rows):
    y = Y.copy()
    y[rows] = 0
    with pytest.raises(AUROCError, match='both classes'):
        _base(_Classifier, y=y)


def test_preserve_class_labels_for_accuracy_and_existing_non_papers_scores(monkeypatch):
    assert _base(_Broken, BUILTIN_METRICS['accuracy'][0]) == [.5]
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert _base(_Broken) == [.5]


def _rank(evaluator, metric='auc'):
    return c21._fold_rank_scores(
        {'view': X}, Y, None, evaluator, _Classifier, metric,
        BUILTIN_METRICS[metric][0], False, task_type='classification')


def test_internal_evaluator_needs_classification_and_actual_auroc_scores(monkeypatch):
    def evaluate(*args, is_clf, graded_out, **kwargs):
        assert is_clf and graded_out == {'require_auc': True}
        graded_out['y'] = np.array([-2., -1., -2., -1.])
        return .5, np.zeros(len(TEST))

    monkeypatch.setattr(hybrid, '_evaluate_allocation', evaluate)
    assert _rank('svm') == {'view': 1.}
    monkeypatch.setattr(hybrid, '_evaluate_allocation', lambda *a, **k: (.5, np.zeros(len(TEST))))
    with pytest.raises(AUROCError, match='missing AUROC'):
        _rank('svm')


def test_non_ranking_classification_keeps_label_scoring(monkeypatch):
    def evaluate(*args, is_clf, graded_out, **kwargs):
        assert is_clf and not graded_out
        graded_out['y'] = np.full(len(TEST), .25)
        return .5, np.zeros(len(TEST))

    monkeypatch.setattr(hybrid, '_evaluate_allocation', evaluate)
    assert _rank('rf', 'accuracy') == {'view': .5}


def test_matching_evaluator_scores_the_downstream_classifier():
    assert _rank('match') == {'view': 1.}


def test_hybrid_auroc_failure_does_not_become_a_partial_mean(monkeypatch):
    def build(tr, va, *args, **kwargs):
        return tr['a'], va['a'], {}

    monkeypatch.setattr(c21, 'build_fold_hybrid', build)
    recipe = dict(importance_methods='lightgbm_gain', allocation_methods='weighted_global',
                  internal_evaluators='match', budgets=[2])
    with pytest.raises(AUROCError, match='probability failure'):
        c21._score_hybrid_condition(
            'H0_hybrid', {'a': X, 'b': X}, None, 'none', Y, None, {'model': _Broken},
            AUC, False, [(TRAIN, TEST)], recipe, 'classification', 'auc')


def test_augmented_view_propagates_a_failed_probability_call(monkeypatch):
    data = dict(task_type='classification', labels=Y, reps={'view': X},
                augmentations={'donor': X})
    recipe = dict(importance_methods='lightgbm_gain', allocation_methods='weighted_global',
                  internal_evaluators='match', budgets=[2], rep_count=None, replaced_from_file={})
    monkeypatch.setenv('KIRBY_PAPER2_TASK', 'synthetic')
    monkeypatch.setenv('KIRBY_C21_STRATEGIES', 'uncapped')
    monkeypatch.delenv('KIRBY_LOCAL_REPS', raising=False)
    monkeypatch.setitem(c21.DATASET_REPS, 'synthetic', {'general': ['view'], 'augmentation': ['donor']})
    monkeypatch.setattr(c21, 'get_domain_metric', lambda _: ('auc', AUC, False))
    monkeypatch.setattr(c21, 'decided_models', lambda *a: ['model'])
    monkeypatch.setattr(c21, 'nested_cv_outer_folds', lambda *a: [(TRAIN, TEST)])
    monkeypatch.setattr(c21, 'get_model_factories', lambda *a, **k: {'model': _Broken})
    monkeypatch.setattr(c21, '_hybrid_ref_recipe', lambda *a: recipe)
    monkeypatch.setattr(c21, '_single_rep_recipe', lambda *a: recipe)
    monkeypatch.setattr(c21, '_build_conditions', lambda *a, **k: {'donors': ({'donor': X}, None)})
    monkeypatch.setattr(c21, '_baseline_fold_scores', lambda *a: [1.])
    monkeypatch.setattr(c21, 'build_fold_hybrid', lambda *a, **k: (X[TRAIN], X[TEST], {}))
    with pytest.raises(AUROCError, match='probability failure'):
        c21.run(data, {'n_splits': 1}, None, 'synthetic', base_reps=['view'],
                strategies=['uncapped'], with_decoys=False)
