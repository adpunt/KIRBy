"""Check the actual training and held-out features in C21 single-view fits."""
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.base import BaseEstimator

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.complexity import c21_single_rep_augmentation as c21
from kirby import hybrid


def _comparison(monkeypatch, method, *, useful):
    # Binary features pass through FeatureScaler unchanged. The builder keeps
    # features 2, 3, 0 in that order and drops feature 1 for zero importance.
    index = np.arange(40)
    y = (index % 2).astype(np.float32)
    view = np.column_stack((1 - y, index // 2 % 2, index // 4 % 2,
                            np.where(index < 20, y, index // 8 % 2))).astype(np.float32)
    donor = np.column_stack((index // 3 % 2, y if useful else 1 - y,
                             index // 5 % 2)).astype(np.float32)
    folds = [(index[:20], index[20:]), (index[20:], index[:20])]
    fits = []

    class LastFeature(BaseEstimator):
        def __init__(self, random_state=None):
            self.random_state = random_state

        def fit(self, x, labels):
            self.train = x.copy()
            return self

        def predict(self, x):
            if self.random_state is not None:
                fits.append((self.random_state, self.train, x.copy()))
            return x[:, -1]

    class Importance:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, labels):
            self.feature_importances_ = np.arange(x.shape[1], 0, -1, dtype=float)
            return self

    # Keep the real donor admission, scaling and seed averaging. During
    # admission the last selected original feature predicts 1 - y. A donor
    # predicting 1 - y ties, so capped and uncapped both retain zero additions.
    task = 'synthetic'
    monkeypatch.delenv('KIRBY_LOCAL_REPS', raising=False)
    monkeypatch.delenv('KIRBY_FILL_ZERO_GAIN', raising=False)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', task)
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    monkeypatch.setenv('KIRBY_C21_STRATEGIES', method)
    monkeypatch.setitem(c21.DATASET_REPS, task, dict(general=['view'], augmentation=['donor']))
    monkeypatch.setattr(c21, 'decided_aug_conditions', lambda *a: ['none'])
    monkeypatch.setattr(c21, 'decided_models', lambda *a: ['model'])
    monkeypatch.setattr(c21, 'decided_search', lambda *a: dict(
        allocation_methods=['performance_weighted'], importance_methods=['lightgbm_gain'],
        internal_evaluators=['match'], rep_counts=[None], budgets=[4]))
    monkeypatch.setattr(c21, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(c21, 'get_domain_metric', lambda _: ('rmse', *c21.BUILTIN_METRICS['rmse']))
    monkeypatch.setattr(c21, 'get_model_factories', lambda *a, **kw: {'model': LastFeature})
    monkeypatch.setattr(hybrid, 'compute_feature_importance',
                        lambda *a, **kw: {'view': np.array([1., 0., 3., 2.])})
    monkeypatch.setattr(hybrid, 'RandomForestRegressor', Importance)
    data = dict(reps={'view': view}, augmentations={'donor': donor},
                labels=y, groups=index, task_type='regression')
    result = c21.run(data, {'n_splits': 2}, None, task, base_reps=['view'],
                     strategies=[method], candidate_ranking='rf_importance',
                     max_candidates=2, augmentation_budget=2, n_seeds=2, with_decoys=False)
    baseline, augmented = result['rep_results']
    assert augmented['condition'] == 'B_aug' and augmented['aug_status'] == 'ok'
    assert augmented['base_scores'] == baseline['base_scores']
    assert baseline['base_scores'][0] != baseline['base_scores'][1]
    assert augmented['recipe']['budget_features'] == view.shape[1]

    def check_fits(expected):
        for train, held in folds:
            for seed in (42, 43):
                actual_seed, x_train, x_held = fits.pop(0)
                assert actual_seed == seed
                np.testing.assert_array_equal(x_train, expected[train])
                np.testing.assert_array_equal(x_held, expected[held])

    check_fits(view)
    if useful:
        original = view[:, [2, 3]] if method == 'capped' else view
        check_fits(np.hstack((original, donor[:, :2])))
    assert not fits
    return augmented


@pytest.mark.parametrize('method', ['uncapped', 'capped'])
def test_zero_additions_reuse_the_full_view_for_each_fold(monkeypatch, method):
    result = _comparison(monkeypatch, method, useful=False)
    assert result['aug_scores'] == result['base_scores']
    assert result['delta'] == result['relative_improvement'] == 0
    assert result['n_base_kept_per_fold'] == [4, 4]
    assert result['n_base_removed_per_fold'] == result['n_added_per_fold'] == [0, 0]
    for fold in result['per_fold']:
        assert fold['aug_heldout_score'] == fold['base_heldout_score']
        assert fold['n_added'] == fold['n_base_removed'] == fold['n_base_displaced'] == 0
        assert fold['n_base_kept'] == fold['final_dim'] == 4
        assert fold['kept_detail'] == {}


@pytest.mark.parametrize('method', ['uncapped', 'all', 'capped'])
def test_admitted_features_are_scored_and_capped_replacements_survive(monkeypatch, method):
    result = _comparison(monkeypatch, method, useful=True)
    assert result['aug_scores'] == [0., 0.]
    for fold in result['per_fold']:
        assert fold['kept_detail'] == {'donor': 2} and fold['n_added'] == 2
        assert fold['n_base_kept'] == (2 if method == 'capped' else 4)
        assert fold['n_base_removed'] == (2 if method == 'capped' else 0)
        assert fold['n_base_displaced'] == (1 if method == 'capped' else 0)
        assert fold['final_dim'] == (4 if method == 'capped' else 6)
