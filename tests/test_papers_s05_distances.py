"""Small checks for the additional Paper 3 kNN distances."""
import numpy as np
import pytest

import _papers_similarity_fixture as example
from experiments.papers import s05_distances as distances, similarity_scores
from experiments.similarity import s05_knn_prediction as s05
from experiments.similarity import s09_cross_dataset_summary as s09
from experiments.similarity.similarity_helpers import knn_lists
from experiments.similarity_metrics import simeval


def test_training_and_query_distances_match_the_square_definitions():
    train = np.array([[0., 0.], [0., 0.], [2., 0.], [1., 0.], [2., 1.]])
    held = np.array([[1., 0.], [2., 1.], [0., 0.]])
    for metric, expected in [('tanimoto', 1/3), ('dice', 1/5), ('soergel', 1/2)]:
        matrix = simeval.COUNT_COEFFS[metric](np.vstack([train, held]))
        query = distances.distance(held, train, metric)
        np.testing.assert_allclose(query, matrix[len(train):, :len(train)])
        assert query[0, 2] == pytest.approx(expected)
        assert query[2, 0] == (0 if metric == 'soergel' else 1)
        assert not matrix.diagonal().any()
        idx, _ = knn_lists(train, metric=metric, k_max=4, distance_fn=distances.distance)
        assert not np.any(idx == np.arange(len(train))[:, None])
    raw = np.ones((2001, 2))
    raw[-1, -1] = -.5
    assert distances.feature_kind(raw) == 'continuous'
    raw[-1, -1] = np.nan
    with pytest.raises(ValueError, match='finite'):
        distances.feature_kind(raw)


def test_s05_raw_values_training_only_and_summary(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    models, task = ['dnn'], 'logd'
    x = np.arange(8.)
    counts = np.column_stack((x, x[::-1]))
    bits = counts % 2
    bits[6, 0] = 3  # A held-out count cannot add Soergel to the training grid.
    matrices = {'distance': counts, 'similarity': bits, 'dnn': counts - .5}
    data = dict(reps=dict(first=counts, second=bits), labels=x)
    axes = dict(metrics=['manhattan'], ks=[5], schemes=['rank'], k_max=5)
    monkeypatch.setattr(s05, 'fold_similarity_selection',
                        lambda *a, **kw: example.selection(models, data['reps']))
    monkeypatch.setattr(s05, 'build_fold_entry', lambda data, entry, **kw:
                        (matrices[entry['label']][:6], matrices[entry['label']][6:], {}))
    monkeypatch.setattr(s05, 'compute_feature_importance',
                        lambda reps, *a, **kw: {k: np.array([.4, .7]) for k in reps})
    monkeypatch.setattr(s05, 'flatten_fold_weights', lambda info: np.array([.4, .7]))
    fold, failed = s05._run_fold(
        data, task, 0, 2, np.arange(6), np.arange(6, 8), models=models, axes=axes,
        factories={}, imp_method='treeshap', metric_name='rmse', is_clf=False,
        metric_fn=lambda y, pred: np.sqrt(np.mean((y - pred)**2)),
        lower_is_better=True, selection='training')
    assert not failed
    for arm, kind in [('distance_hybrid', 'count'), ('single_knn1', 'count'),
                      ('similarity_hybrid', 'binary'), ('single_knn2', 'binary'),
                      ('general_dnn_1', 'continuous')]:
        assert fold['arms'][arm]['training_feature_kind'] == kind
    similarity_scores.s05_fold(task, fold, 0, models, axes, 'training')
    result = dict(per_fold={0: fold, 1: dict(fold, fold=1)}, metric='rmse',
                  n_outer_folds=2, lower_is_better=True, selection='training')
    s05._summarise(result, 2, axes, True, 'rmse', quiet=True)
    rows, extras, _ = s09._read_s05(result)
    assert {r['distance'] for r in rows} == {'manhattan', 'tanimoto', 'dice', 'soergel'}
    assert extras['knn_delta_heldout']['option_counts'][0] == dict(fold=0, hybrid=16, single=7)
    assert result['selected_comparison'][0]['option_counts'] == dict(hybrid=16, single=14)
    result.update(selection='equal', options=['distance_hybrid', 'general_dnn_1'])
    assert 'unequal' in s05._selected_comparison(result, True)[0]['unavailable']
    row = fold['arms']['distance_hybrid']['conditions']['importance_weighted']['training'].pop()
    assert row['distance'] == 'soergel'
    with pytest.raises(ValueError, match='kNN'):
        similarity_scores.s05_fold(task, fold, 0, models, axes, 'training')
