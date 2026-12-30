"""Augmentation must predict each training sample from other groups."""
import numpy as np
import pytest
from sklearn import model_selection
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

from kirby import hybrid


@pytest.fixture(autouse=True)
def papers(monkeypatch, tmp_path):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setattr(hybrid, '_last_residual_state', [])


def test_two_groups_predict_one_another():
    # The two group sizes on Ginkgo HIC and AC-SINS, outer and inner fold 0.
    group = np.repeat([1, 3], [48, 44])
    order = np.random.default_rng(122).permutation(len(group))
    group = group[order]
    y = group.astype(float)
    x = np.stack((y, np.arange(len(y))), axis=1)
    residuals = hybrid._oof_base_residuals(x, y, False, group)
    np.testing.assert_array_equal(y - residuals, 4 - y)
    assert hybrid._last_residual_state == ['out_of_fold']


@pytest.mark.parametrize('classification', [False, True])
@pytest.mark.parametrize('sizes, expected', [
    ((48, 44), 2), ((6, 6), 2), ((6, 6, 6), 3), ((9, 9, 9, 9), 3),
])
def test_group_limit_preserves_coverage_and_existing_splits(
        monkeypatch, classification, sizes, expected):
    groups = np.repeat(np.arange(len(sizes)), sizes)
    rng = np.random.default_rng(123)
    x = rng.normal(size=(len(groups), 2))
    y = np.arange(len(groups)) % 2 if classification else x[:, 0]
    predict = model_selection.cross_val_predict
    inspected = []

    def check(estimator, X, target, *, groups, cv, **kwargs):
        splits = list(cv.split(X, target, groups))
        assert len(splits) == expected
        for train, valid in splits:
            assert len(train) and len(valid)
            assert set(groups[train]).isdisjoint(groups[valid])
        assert sorted(i for _, v in splits for i in v) == list(range(len(y)))
        if len(sizes) >= 3:
            reference = (model_selection.StratifiedGroupKFold(3, shuffle=True, random_state=42)
                         if classification else model_selection.GroupKFold(3))
            for split, original in zip(splits, reference.split(X, target, groups)):
                np.testing.assert_array_equal(split[1], original[1])
        inspected.append(len(splits))
        return predict(estimator, X, target, groups=groups, cv=cv, **kwargs)

    monkeypatch.setattr(model_selection, 'cross_val_predict', check)
    actual = hybrid._oof_base_residuals(x, y, classification, groups)
    assert actual.shape == y.shape and np.isfinite(actual).all()
    assert inspected == [expected]
    assert hybrid._last_residual_state == ['out_of_fold']


@pytest.mark.parametrize('groups', [np.zeros(92), np.arange(91), np.repeat([0, 1], [48, 43])])
def test_impossible_grouping_will_not_split_samples_at_random(monkeypatch, groups):
    def unexpected(*args, **kwargs):
        pytest.fail('No predictions are valid for these groups')

    monkeypatch.setattr(model_selection, 'cross_val_predict', unexpected)
    with pytest.raises(hybrid.PapersEvaluatorError, match='keep groups together'):
        hybrid._oof_base_residuals(np.arange(184).reshape(92, 2), np.arange(92), False, groups)
    assert not hybrid._last_residual_state


@pytest.mark.parametrize('method', ['capped', 'uncapped'])
def test_both_methods_rank_donors_on_the_two_remaining_groups(method):
    rng = np.random.default_rng(124)
    x = rng.normal(size=(140, 6))
    donor = rng.normal(size=(140, 6))
    y = x[:, 0] + 2 * donor[:, 1]
    options = dict(X_base_train=x[:92], X_base_val=x[92:],
                   augmentations_train={'d': donor[:92]}, augmentations_val={'d': donor[92:]},
                   y_train=y[:92], y_val=y[92:], model=Ridge(), metric_fn=mean_squared_error,
                   lower_is_better=True, groups_train=np.repeat([1, 3], [48, 44]))
    if method == 'capped':
        options.update(total_budget=6, base_feature_info={'a': {'selected_indices': np.arange(6)}})
    result = getattr(hybrid, 'augment_' + method)(**options)
    assert hybrid._last_residual_state == ['out_of_fold']
    assert np.isfinite(result['baseline_score']) and np.isfinite(result['final_score'])
    assert result['n_added'] > 0
