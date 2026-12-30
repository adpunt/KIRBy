"""Check that a restart keeps the requested number of views for each score."""

from types import SimpleNamespace

from kirby.find_best_hybrid import _db_row_to_result, _result_to_db_row
from kirby.result_cache import ResultCache


def test_warm_search_keeps_distinct_view_counts_at_the_same_budget(tmp_path):
    identity = dict(tier='general', n_folds=5, seed=42)
    scores = {2: .46, 3: .43, 5: .45, None: .52}
    original = []
    for count, score in scores.items():
        result = dict(allocation_method='power_2', importance_method='lightgbm_gain',
                      model='svm', internal_evaluator='svm', budget=100,
                      rep_count=count, blueprint=SimpleNamespace(rep_count=count),
                      score_mean=score, fold_scores=[score] * 5)
        original.append(_result_to_db_row(identity, result, 'rmse'))
    with ResultCache('resume__ocv5f1s42', cache_dir=tmp_path) as cache:
        cache.upsert_rows(original)
    with ResultCache('resume__ocv5f1s42', cache_dir=tmp_path) as cache:
        restored = [_db_row_to_result(row) for row in cache.fetch_rows(identity)]
    assert len(restored) == len(original)
    assert {r['rep_count']: r['score_mean'] for r in restored} == scores
    assert all(r['rep_count'] == r['blueprint'].rep_count for r in restored)


def test_missing_count_does_not_override_an_older_blueprint():
    old = dict(blueprint=SimpleNamespace(rep_count=3), budget='100')
    result = _db_row_to_result(old)
    assert 'rep_count' not in result
    assert result['blueprint'].rep_count == 3
