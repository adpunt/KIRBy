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


def test_paper2_resume_checks_sources_and_both_excluded_folds(monkeypatch):
    from itertools import combinations
    from experiments.papers import paper2_views

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    table = ReactionComponentTable(_reactions())
    x = training_views.TrainingView('onehot_components', table, table.components, (6, 4))
    views = {'onehot_components': x}
    data = dict(reps=views, labels=np.arange(6.), groups=np.arange(6), task_type='regression')
    folds = nested_cv_outer_folds(views, data['labels'], data['groups'], 3, 42, 'regression')
    rows = [dict(fold=i, **paper2_views.details(paper2_views.fit(views, tr)))
            for i, (tr, _) in enumerate(folds)]
    records = {}
    for a, b in combinations(range(3), 2):
        tr = np.intersect1d(folds[a][0], folds[b][0])
        records[f'{a}->{b}'] = records[f'{b}->{a}'] = paper2_views.details(paper2_views.fit(views, tr))
    result = dict(per_fold=rows, by_model={'dnn': dict(cell_recipe_provenance=records)})
    paper2_views.check_loaded(result, 'c24', data, 3)
    records['1->0'] = dict(records['1->0'], training_view_sources={})
    with pytest.raises(ValueError, match='Different features'):
        paper2_views.check_loaded(result, 'c24', data, 3)
    # Identical widths and outer matrices do not guarantee identical inner inputs.
    rows[1]['training_view_sources'] = {'onehot_components': '0' * 64}
    with pytest.raises(ValueError, match='fold 1'):
        paper2_views.check_loaded(result, 'c22', data, 3)


def test_c16_compares_at_the_same_budget_only_where_it_selects_a_subset():
    from experiments._shared import FULL_BUDGETS
    from experiments.papers import paper2, paper2_views

    budgets = sorted(FULL_BUDGETS)
    limit = budgets[-1]
    table = ReactionComponentTable(_reactions())
    name = 'onehot_components'
    x = training_views.TrainingView(name, table, table.components, (6, 4))
    widths = {'a': limit - 3, name: 4}
    from experiments.papers import regularization_results

    def scores(width):
        return {str(setting): {'val': .5, 'train': .6, 'width': width}
                for setting in regularization_results.FIXED['rf']}

    data = dict(searched_budgets=budgets, budgets=budgets, width_per_rep=widths,
                result_identity=regularization_results.IDENTITY, total_dim=limit + 1,
                per_fold=[], families_run={'RF': 'rf'}, paper2_sweeps={})
    for k, train in enumerate(([1, 2, 3, 4, 5], [0, 2, 3, 4, 5])):
        available = limit + k
        selection = {str(b): {'rf': dict(
            base=['a', name], hybrids=[dict(budget=b, aug_condition='none', n_features=1,
                                            features_by_rep={'a': 1}, feature_signature=[['a', [0]]],
                                            training_rows_score=.5)])} for b in budgets}
        base1 = dict(rep='a', settings=scores(widths['a']))
        base2 = dict(rep=name, settings=scores(available - widths['a']))
        row = dict(fold=k, selection=selection, base_cells={'RF': dict(base1=base1, base2=base2)},
                   excluded_budgets=paper2_views.c16_exclusions(budgets, available),
                   cells={'RF': {str(b): scores(1) for b in budgets if b < available}},
                   **training_views.fold_details({name: x.fit_split(train)}))
        data['per_fold'].append(row)
    paper2._check_c16(data, ['rf'], {})
    assert str(limit) in data['per_fold'][0]['excluded_budgets']
    data['per_fold'][1]['cells']['RF'].pop(str(limit))
    with pytest.raises(ValueError, match='Incomplete c16 sweep'):
        paper2._check_c16(data, ['rf'], {})


def test_nested_evaluator_fits_both_outer_and_inner_feature_lists():
    table = ReactionComponentTable(_reactions())
    x = training_views.TrainingView('onehot_components', table, table.components, (6, 4))
    train = np.array([1, 2, 3, 4, 5])
    training, test = _training_split(x, train, [0])
    assert training.shape == (5, 3) and test.shape == (1, 3)
    nested, validation = _training_split(training, [0, 2, 4], [1, 3])
    assert nested.shape == (3, 2)
    np.testing.assert_array_equal(validation, [[0, 1], [0, 1]])
