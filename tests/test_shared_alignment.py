"""Shared code changed for HANDOFF_EXPERIMENT_ALIGNMENT.md chat 1 (2026-10-05):
the 0/1 scaling rule, the decided grid in every config, no start-up searches,
and the identical-features check."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault('KIRBY_CACHE_DIR', '/tmp')
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))


def test_feature_scaler_leaves_01_features():
    from sklearn.preprocessing import StandardScaler
    from kirby.scaling import FeatureScaler, binary_feature_mask
    r = np.random.RandomState(0)
    X = np.c_[r.randn(40, 3), (r.rand(40, 4) < 0.2)].astype(np.float32)
    sc = FeatureScaler().fit(X)
    assert binary_feature_mask(X).tolist() == [False] * 3 + [True] * 4
    Z = sc.transform(X)
    assert np.array_equal(Z[:, 3:], X[:, 3:])
    assert np.array_equal(Z[:, :3], StandardScaler().fit_transform(X)[:, :3])
    # decided on the training rows: a 2 in a validation row passes through
    V = X[:2].copy()
    V[0, 4] = 2.0
    assert sc.transform(V)[0, 4] == 2.0


def test_similarity_standardise_leaves_01_features():
    from kirby.similarity.preprocessing import standardise
    X = np.c_[np.arange(10.0), np.r_[np.ones(3), np.zeros(7)]]
    Z, mu, sd = standardise(X)
    assert np.array_equal(Z[:, 1], X[:, 1]) and mu[1] == 0 and sd[1] == 1
    Zv, _, _ = standardise(X[:2], mu, sd)
    assert np.array_equal(Zv, Z[:2])


def test_decided_config_replaces_five_models():
    from experiments._shared import decided_config
    from experiments.decided_grid import decided_search, UndecidedSearch
    cfg = decided_config({'models': ['rf', 'xgboost', 'svm', 'dnn', 'lightgbm'],
                          'budgets': [10, 25]}, 'herg_ki', verbose=False)
    g = decided_search('herg_ki')
    assert cfg['models'] == g['models'] and cfg['budgets'] == g['budgets']
    assert cfg['distance_models'] is not None
    with pytest.raises(UndecidedSearch):
        decided_config({}, 'not_a_dataset', verbose=False)


def test_own_search_kwargs_needs_the_dataset():
    from experiments._shared import own_search_kwargs
    with pytest.raises(ValueError):
        own_search_kwargs(100)
    kw = own_search_kwargs(100, dataset_name='herg_ki')
    assert kw['models'] == ['svm', 'dnn'] or set(kw['models']) == {'svm', 'dnn'}
    assert kw['adaptive_pruning_schedule'] is None
    assert kw['model_pruning_aggressiveness'] is None
    kw = own_search_kwargs(100, dataset_name='herg_ki', models=['rf', 'svm'])
    assert kw['models'] == ['svm']


def _loaded_per_time_step_stub():
    """A result dict of the shape a per-time-step loader returns.

    Only the one key the two label-and-date rows are built from is filled; the
    windows, the labels and the folds are not what this test is about.
    """
    from kirby.datasets.per_time_step import LAGGED_AND_CALENDAR_INPUTS
    return {
        'dataset_name': 'corporate_bonds__nextretexcwins',
        'input_kind': 'per_time_step',
        'label_horizon': 1,
        LAGGED_AND_CALENDAR_INPUTS: {'panel': 'corporate_bonds', 'n_lags': 12},
    }


def test_the_loaded_dataset_carries_the_two_label_and_date_rows(monkeypatch):
    """Her lagged-targets row and her calendar-variables row are computed from
    the panel's labelled cells and its own time axis, which the windows do not
    carry. `transformation_settings` puts the loader's own dict into the
    settings as `meta` when it is given the loaded dataset."""
    from dataset_policy import transformation_settings
    monkeypatch.setenv('KIRBY_JOB_MEMORY_GB', '128')
    without = transformation_settings('corporate_bonds_tabular')
    assert without == {'max_feature_matrix_gb': 128.0}
    with_data = transformation_settings('corporate_bonds_tabular',
                                        data=_loaded_per_time_step_stub())
    assert with_data['max_feature_matrix_gb'] == 128.0
    assert with_data['meta']['panel'] == 'corporate_bonds'
    assert with_data['meta']['n_lags'] == 12
    # A vector row still gets no settings at all.
    assert transformation_settings('herg_ki') is None


def test_search_input_kwargs_passes_the_loaded_dataset_through(monkeypatch):
    """A call with a dataset name alone still works and carries no `meta`, so
    the two rows are recorded as not built; a call with the loaded dataset
    carries it."""
    from experiments._shared import search_input_kwargs
    monkeypatch.setenv('KIRBY_JOB_MEMORY_GB', '128')
    by_name = search_input_kwargs(dataset_name='corporate_bonds_tabular')
    assert by_name['tabular_transformation'] is True
    assert 'meta' not in by_name['transformation_settings']
    with_data = search_input_kwargs(_loaded_per_time_step_stub(),
                                    dataset_name='corporate_bonds_tabular')
    assert with_data['input_kind'] == 'per_time_step'
    assert with_data['transformation_settings']['meta']['n_lags'] == 12


def test_no_startup_searches_leaves_stores_empty():
    from experiments._shared import no_startup_searches
    d = {}
    no_startup_searches(d, 'aggressive_pruning', 'test')
    assert d['precomputed_searches'] == {} and d['precomputed_searches_distance'] == {}


def test_feature_signature_ignores_order_and_names_donors():
    from experiments._shared import hybrid_feature_signature
    a = {'ecfp4': {'selected_indices': np.array([3, 1])},
         'pdv': {'selected_indices': np.array([0])}, 'allocation': {'ecfp4': 2}}
    b = {'pdv': {'selected_indices': np.array([0])},
         'ecfp4': {'selected_indices': np.array([1, 3])}}
    c = dict(b, augmentation={'maccs': {'selected_indices': np.array([5])}})
    assert hybrid_feature_signature(a) == hybrid_feature_signature(b)
    assert hybrid_feature_signature(c) != hybrid_feature_signature(b)


def test_distinct_feature_hybrids_skips_a_duplicate(monkeypatch):
    from experiments import _shared as sh
    sigs = {'A': {'r': {'selected_indices': np.array([0, 1])}},
            'B': {'r': {'selected_indices': np.array([1, 0])}},   # same as A
            'C': {'r': {'selected_indices': np.array([2])}}}

    def fake_build(train_reps, val_reps, y, bp, **kw):
        return None, None, sigs[bp]
    monkeypatch.setattr(sh, 'build_fold_hybrid', fake_build)
    monkeypatch.setattr(sh, 'fold_hybrid_scoring_kwargs', lambda bp, **kw: {})
    pooled = [{'label': k, 'blueprint': k, 'score_mean': i, 'aug_condition': 'none'}
              for i, k in enumerate('ABC')]
    X = np.random.RandomState(0).randn(20, 3)
    chosen, skipped = sh._distinct_feature_hybrids(
        pooled, 2, reps={'r': X}, labels=np.random.RandomState(1).randn(20),
        groups=None, train_idx=np.arange(15), augmentations=None, model='svm',
        dataset_name='herg_ki', task_type='regression', metric='rmse',
        domain='molecular', lower_is_better=True)
    assert [c['label'] for c in chosen] == ['A', 'C']
    assert skipped[0]['label'] == 'B' and skipped[0]['same_features_as'] == 'A'


def test_rebuild_scores_follow_the_recipes_evaluator():
    """Two recipes differing only in evaluator get different budget-split
    scores: their evaluator's mean over the search's inner folds."""
    from types import SimpleNamespace
    from experiments._shared import _attach_evaluator_rep_scores
    from kirby.find_best_hybrid import Blueprint
    mk = lambda ev: Blueprint(reps=['a', 'b'], allocation_method='performance_weighted',
                              budget=10, importance_method='lightgbm_gain',
                              internal_evaluator=ev, rep_scores={'a': 9.0, 'b': 9.0})
    b1, b2 = mk('svm'), mk('lightgbm')
    search = SimpleNamespace(
        metric_name='rmse',
        alloc_cache={(0, 'svm', 'rmse'): {'a': 1.0, 'b': 3.0},
                     (1, 'svm', 'rmse'): {'a': 3.0, 'b': 5.0},
                     (0, 'lightgbm', 'rmse'): {'a': 7.0, 'b': 1.0},
                     (0, 'lightgbm'): {'a': 0.0, 'b': 0.0}},
        all_results=[{'blueprint': b1}, {'blueprint': b2}])
    _attach_evaluator_rep_scores(search)
    assert b1.rep_scores == {'a': 2.0, 'b': 4.0}
    assert b2.rep_scores == {'a': 7.0, 'b': 1.0}
    assert b1.rep_scores_best_over_models == {'a': 9.0, 'b': 9.0}
