"""Confirm the feature budget on each inner fold of a Papers search."""
import json

import pytest

from experiments.papers import matched_searches
from experiments.reduced_search import clean_tier
from kirby import result_cache


def example():
    return dict(tier=clean_tier('logd'), model='dnn', objective='predictive',
                allocation_method='equal', rep_subset='all', tune='', budget=10,
                aug_strategy='uncapped', score_mean=.25, score_std=0.,
                metric='rmse', ranking_metric='rmse', time_seconds=.5,
                fold_scores=[.25] * 5, features_by_fold=[10, 11, 10, 10, 10],
                n_features=10, metrics={'rmse': {'mean': .25}})


def report(path):
    return matched_searches._measurements(path, 'logd', 'dnn', 'uncapped', 10, .25, True)


def test_measured_counts_survive_save_and_read(tmp_path):
    fit = example()
    with result_cache.ResultCache('example', cache_dir=tmp_path) as db:
        db.upsert_rows([fit])
        saved, = db.fetch_rows(fit)
        assert saved['features_by_fold'] == fit['features_by_fold']
        assert saved['metrics'] == fit['metrics'] == {'rmse': {'mean': .25}}
        db.upsert_rows([dict(fit, allocation_method='other', n_features=9,
                             features_by_fold=[8, 9, 10, 10, 10])])
    data = report(db.path)
    line = matched_searches._line('full', .25, 0, data)
    assert '8 to 11 | 2 | 1.00 | per inner fold' in line


def test_older_tie_does_not_imply_every_fold_was_measured(tmp_path):
    fit = example()
    old = dict(fit, allocation_method='other')
    del old['features_by_fold']
    with result_cache.ResultCache('example', cache_dir=tmp_path) as db:
        db.upsert_rows([fit, old])
    data = report(db.path)
    assert '10 | 2 | 1.00 | saved mean rounded down' in matched_searches._line('full', .25, 0, data)


def test_capped_fit_over_budget_despite_mean_rounded_to_ten(tmp_path):
    fit = dict(example(), aug_strategy='capped')
    with result_cache.ResultCache('example', cache_dir=tmp_path) as db:
        with pytest.raises(ValueError, match='exceeded'):
            db.upsert_rows([fit])
        db.upsert_rows([dict(fit, features_by_fold=[10] * 5)])
        db.conn.execute('UPDATE results SET metrics_json=?',
                        (json.dumps({result_cache._FOLD_WIDTHS: fit['features_by_fold']}),))
        with pytest.raises(ValueError, match='exceeded'):
            db.fetch_rows(fit)
        raw, = db.conn.execute('SELECT * FROM results')
        with pytest.raises(ValueError, match='exceeded'):
            result_cache.feature_counts(raw, 5)


@pytest.mark.parametrize('counts', [[10] * 4, [9] * 5, [10] * 4 + [True], [0, 11, 13, 13, 13]])
def test_inconsistent_feature_counts_are_rejected(counts):
    with pytest.raises(ValueError, match='Inconsistent'):
        result_cache.feature_counts(dict(example(), features_by_fold=counts), 5)


@pytest.mark.parametrize('difference', ['score', 'count', 'legacy', 'last_digit'])
def test_shared_settings_need_the_same_inner_folds(tmp_path, difference):
    # Changing the order preserves the mean, spread and range. The affected
    # configuration is shared, even though another one wins both searches.
    best = example()
    other = dict(best, allocation_method='other', score_mean=.5,
                 fold_scores=[.25, .75, .5, .5, .5], score_std=(.125 / 5) ** .5)
    changed = dict(other)
    if difference == 'score':
        changed['fold_scores'] = other['fold_scores'][::-1]
    elif difference == 'last_digit':
        from math import nextafter
        changed['fold_scores'] = [nextafter(.25, 1.), .75, .5, .5, .5]
    elif difference == 'count':
        changed['features_by_fold'] = other['features_by_fold'][::-1]
    else:
        changed.pop('features_by_fold')
    with result_cache.ResultCache('full', cache_dir=tmp_path) as full_db:
        full_db.upsert_rows([best, other])
    with result_cache.ResultCache('fast', cache_dir=tmp_path) as fast_db:
        fast_db.upsert_rows([best, changed])
    full = dict(prediction_task='logd', model='dnn', fold=0, metric='rmse', db=full_db.path,
                by_condition={'10': {'uncapped': .25}}, lower_is_better=True, budget=10)
    pairs = [dict(condition='uncapped', mode='fast', score=.25, loss=0.)]
    measured = []
    output = matched_searches.report({}, full, {'db': fast_db.path}, None, pairs, comparisons=measured)
    if difference == 'legacy':
        assert len(measured) == 1
        assert not any(line.startswith('Check |') for line in output)
    else:
        assert measured == []
        line, = [message for message in output if message.startswith('Check |')]
        assert 'same best score' in line and 'excluded from the summary' in line
        if difference == 'count':
            assert 'different feature counts for 1 shared configuration |' in line and 'largest difference 1' in line
        else:
            assert 'different scores for 1 shared configuration |' in line and 'and 0 in the means' in line
            expected = '0.25' if difference == 'score' else '5.55112e-17'
            assert f'largest rmse difference {expected} on individual inner folds' in line


def test_recorded_shares_count_selected_features_not_allotted_places(tmp_path, monkeypatch):
    from importlib import import_module
    import numpy as np
    engine = import_module('kirby.find_best_hybrid')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv('KIRBY_FILL_ZERO_GAIN', raising=False)
    rng = np.random.default_rng(17)
    views = {k: rng.normal(size=(36, 8)) for k in ('a', 'b')}
    y = views['a'][:, 0] - views['b'][:, 1]
    imp = {'a': np.array([1.] + [0.] * 7), 'b': np.array([2., 1.] + [0.] * 6)}
    metric, lower = engine.BUILTIN_METRICS['rmse']
    data = engine._evaluate_hybrid_config(
        views, y, 'fixed', 10, 'lightgbm_gain', engine.get_model('svm', 'regression'), 'svm',
        internal_evaluator='lightgbm', groups=np.repeat(np.arange(6), 6), n_folds=5,
        metric_fn=metric, metric_name='rmse', lower_is_better=lower,
        augmentation_strategy='none', precomputed_folds=[(np.arange(24), np.arange(24, 36))],
        importance_cache={(0, 'lightgbm_gain'): imp}, fold_indices=[0], task_type='regression',
        dataset_name='example', require_complete_search=True, use_hybrid_eval_cache=False)
    assert data['features_by_fold'] == [3]
    doc = json.loads(json.dumps(data['blueprint'].to_dict()))
    bp = engine.Blueprint.from_dict(doc)
    assert bp.allocation_is_selected and bp.allocation_per_fold == {0: {'a': 1, 'b': 2}}
    del doc['allocation_is_selected']
    assert not engine.Blueprint.from_dict(doc).allocation_is_selected


def test_score_reuse_preserves_original_and_donor_order():
    from kirby.find_best_hybrid import _hash_feature_selection as key
    from kirby.hybrid import apply_augmentation_selection
    import numpy as np

    donors = dict(a={'selected_indices': np.array([0, 1])}, b={'selected_indices': np.array([1])})
    swapped = dict(reversed(list(donors.items())))
    arrays = dict(a=np.array([[1., 2.]]), b=np.array([[3., 4.]]))
    assert not np.array_equal(apply_augmentation_selection(arrays, donors),
                              apply_augmentation_selection(arrays, swapped))
    assert key(donors) != key(swapped)
    original = dict(augmentation_info=donors)
    assert key(original) == key(dict(augmentation_info=donors.copy()))
    assert key(original) != key(dict(augmentation_info=swapped))
    assert key(original) != key(dict(augmentation_info=dict(donors, a={'selected_indices': [1, 0]})))
    assert key(original) != key(dict(original, demoted_reps={'a': [3, 6]}))
    assert key({'aug_a': donors['a']}) != key(dict(augmentation_info={'a': donors['a']}))
