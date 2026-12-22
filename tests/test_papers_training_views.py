"""Small synthetic checks for views using the samples in each training split."""
from copy import deepcopy

import numpy as np
import pytest

from experiments.papers import search_inputs, training_views
from kirby.find_best_hybrid import _training_split, nested_cv_outer_folds
from kirby.representations.reaction import ReactionComponentTable, create_onehot_components


def _reactions():
    return [dict(additive=name, base='X') for name in ('C', 'A', 'B', 'A', 'B', 'A')]


def test_reaction_features_keep_all_samples_and_fit_inside_each_split():
    components = _reactions()
    table = ReactionComponentTable(components)
    x = create_onehot_components(components)
    np.testing.assert_array_equal(x, [[0, 0, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1],
                                      [1, 0, 0, 1], [0, 1, 0, 1], [1, 0, 0, 1]])
    train = np.array([5, 4, 1, 2, 3])
    assert table.vocabulary(train) == (('additive', 'A'), ('additive', 'B'), ('base', 'X'))
    data = dict(reps={'onehot_components': x}, components=components,
                labels=np.arange(len(x)), groups=np.arange(len(x)))
    record = search_inputs.record('buchwald_hartwig', data, train, [0], fold=0, n=5, seed=42, suffix=None)
    assert record['widths']['onehot_components'] == 3
    outer = data['reps']['onehot_components']
    np.testing.assert_array_equal(outer[0], [0, 0, 1])
    subset = training_views.training_subset(data['reps'], train)['onehot_components']
    inner_tr, inner_val = _training_split(subset, [0, 2, 4], [3, 1])
    np.testing.assert_array_equal(inner_tr, [[1, 1]] * 3)
    np.testing.assert_array_equal(inner_val, [[0, 1]] * 2)
    np.testing.assert_array_equal(_training_split(subset, [3, 1], [0])[1], [[0, 1]])
    assert _training_split(subset, [3, 2, 0])[0].shape == (3, 3)
    assert outer.shape == (6, 3)
    assert not hasattr(outer[train], 'kirby_training_split')
    with pytest.raises(ValueError, match='different training split'):
        training_views.training_subset(data['reps'], train[::-1])


@pytest.mark.parametrize('name', list(training_views.RULES))
def test_static_view_cannot_be_used_as_a_training_view(name):
    with pytest.raises(ValueError, match='original inputs'):
        training_views.for_fold({name: np.zeros((3, 4))}, [0, 1])
    with pytest.raises(ValueError, match='training views'):
        training_views.check({}, [name], 'test')
    with pytest.raises(ValueError, match='training view'):
        training_views.check({'training_views': {name: {'rule': 'all'}}}, [name], 'test')


def test_graph_training_matrix_is_fitted_again_in_inner_folds():
    smiles = ['NN', 'CO', 'CO', 'CO', 'CO', 'CC', 'ClCl']
    data = dict(reps={'graph_kernel': np.full((7, 2), -999.)}, smiles=smiles,
                labels=np.arange(7.), groups=np.arange(7))
    train = np.array([5, 4, 0, 1, 2, 3])
    record = search_inputs.record('herg_ki', data, train, [6], fold=0, n=5, seed=42, suffix=None)
    graph = data['reps']['graph_kernel']
    np.testing.assert_array_equal(graph[6], 0)
    x = graph.training(train)
    tr, va = _training_split(x, [5, 1, 3, 4], [0, 2])
    assert tr.shape[1] < graph.shape[1]
    np.testing.assert_array_equal(va[1], 0)
    assert np.count_nonzero(va[0]) > 0
    assert np.isfinite(tr).all()
    check = search_inputs.record('herg_ki', data, train, [6], fold=0, n=5, seed=42, suffix=None)
    assert check == record
    other = search_inputs.record('herg_ki', data, [1, 2, 3, 4, 5], [0, 6],
                                 fold=1, n=5, seed=42, suffix=None)
    assert other['views_sha256'] == record['views_sha256']
    assert other['widths'] != record['widths']
    assert other['training_views'] != record['training_views']
    search_inputs.check_view_order_and_distance(record, record['widths'], 'task')
    old = deepcopy(record)
    del old['training_views']
    with pytest.raises(ValueError, match='training views'):
        search_inputs.check_view_order_and_distance(old, record['widths'], 'task')


def test_first_view_can_be_deferred_before_the_outer_split():
    table = ReactionComponentTable(_reactions())
    x = training_views.TrainingView('onehot_components', table, table.components, (6, 4))
    folds = nested_cv_outer_folds({'onehot_components': x}, np.arange(6.), np.arange(6),
                                  5, 42, 'regression')
    assert len(folds) == 5
    with pytest.raises(ValueError, match='training indices'):
        np.asarray(x)
