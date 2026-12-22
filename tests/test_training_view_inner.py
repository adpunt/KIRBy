"""Inner folds must use the graph columns selected on their training rows."""
from importlib import import_module

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor


engine = import_module('kirby.find_best_hybrid')


class TrainingView(np.ndarray):
    kirby_training_id = 'training-columns-v1'

    def __new__(cls):
        # The outer matrix is deliberately different from every inner split.
        view = np.full((12, 5), -1.).view(cls)
        view.calls = []
        return view

    def kirby_training_split(self, train_idx, val_idx):
        self.calls.append((train_idx, val_idx))
        width = 2 if 0 in train_idx else 3
        rows = np.arange(12.)[:, None] + np.arange(width)[None, :]
        return rows[train_idx], None if val_idx is None else rows[val_idx]


def test_lazy_views_keep_row_indexing():
    class Lazy:
        def __getitem__(self, idx):
            return idx

    train, val = [3, 1], [0, 2]
    assert engine._training_split(Lazy(), train) == (train, None)
    assert engine._training_split(Lazy(), train, val) == (train, val)
    view = TrainingView()
    rows, other = engine._training_split(view, train)
    assert other is None
    np.testing.assert_array_equal(rows, [[3, 4, 5], [1, 2, 3]])


def test_validation_must_use_matching_training_columns():
    class BadView:
        def kirby_training_split(self, train, val):
            return np.ones((len(train), 3)), np.ones((len(val), 2))

    with pytest.raises(ValueError, match='training columns'):
        engine._training_split(BadView(), [0, 1, 2], [3, 4])


def test_checkpoint_distinguishes_training_rule_for_same_outer_matrix():
    def meta(x):
        return engine._make_search_meta(
            'synthetic', 'general', 'none', {'graph_kernel': x}, np.arange(12.),
            None, ['dummy'], 'rmse', 'regression', 2, 42, [10])

    view = TrainingView()
    assert 'training_view_ids' not in meta(np.asarray(view))
    assert meta(view)['training_view_ids'] == (('graph_kernel', 'training-columns-v1'),)
    assert 'training_view_ids' in engine._OPT_IN_META_KEYS
    view.kirby_training_id = ''
    with pytest.raises(ValueError, match='kirby_training_id'):
        meta(view)


@pytest.mark.parametrize('objective', [engine.OBJECTIVE_PREDICTIVE,
                                       engine.OBJECTIVE_SIMILARITY])
def test_baseline_uses_training_columns_and_checks_id(tmp_path, monkeypatch, objective):
    view = TrainingView()
    path = tmp_path / 'baseline.pkl'
    monkeypatch.setattr(engine, '_baseline_cache_path', lambda **kw: path)
    monkeypatch.setattr(engine, '_model_cache_name', lambda *args: 'dummy')
    monkeypatch.setattr(engine, '_readacross_objective_score', lambda *a, **kw: 0.5)

    def evaluate(x):
        return engine._evaluate_baselines(
            {'graph_kernel': x}, np.arange(12.), {'dummy': DummyRegressor()},
            groups=np.arange(12), n_folds=2, metric_fn=lambda a, b: np.mean((a - b) ** 2),
            dataset_name='synthetic', metric_name='mse', task_type='regression',
            objective=objective, verbose=False)

    ordinary = evaluate(np.asarray(view))
    fitted = evaluate(view)
    assert len(view.calls) == 2
    for train, val in view.calls:
        assert set(train).isdisjoint(val)
        assert sorted([*train, *val]) == list(range(12))
    assert evaluate(view) == fitted
    assert len(view.calls) == 2
    view.kirby_training_id = 'training-columns-v2'
    evaluate(view)
    assert len(view.calls) == 4
    assert evaluate(np.asarray(view)) == ordinary
    evaluate(view)
    assert len(view.calls) == 6


@pytest.mark.parametrize('indices', [None, [1]])
def test_hybrid_uses_fold_columns_for_training_and_validation(monkeypatch, indices):
    hybrid = import_module('kirby.hybrid')
    view = TrainingView()
    folds = [(np.arange(6, 12), np.arange(6)), (np.arange(6), np.arange(6, 12))]
    checked = []

    def build(reps, y, **kwargs):
        width = 2 if 0 in y else 3
        np.testing.assert_array_equal(reps['graph_kernel'], y[:, None] + np.arange(width))
        return reps['graph_kernel'], {'graph_kernel': {'selected_indices': np.arange(width)}}

    def apply(reps, info, **kwargs):
        train, val = view.calls[-1]
        width = len(info['graph_kernel']['selected_indices'])
        np.testing.assert_array_equal(reps['graph_kernel'], val[:, None] + np.arange(width))
        checked.append(width)
        return reps['graph_kernel']

    monkeypatch.setattr(hybrid, 'create_hybrid', build)
    monkeypatch.setattr(hybrid, 'apply_feature_selection', apply)
    engine._evaluate_hybrid_config(
        {'graph_kernel': view}, np.arange(12.), 'uniform', 5, 'variance',
        DummyRegressor(), 'dummy', n_folds=2, precomputed_folds=folds,
        task_type='regression', metric_name='rmse', metric_fn=lambda a, b: 1.,
        fold_indices=indices)
    assert checked == ([3, 2] if indices is None else [2])
