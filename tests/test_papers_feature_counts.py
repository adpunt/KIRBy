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
