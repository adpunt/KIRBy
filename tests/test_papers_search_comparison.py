"""Check the meaning and coverage of the short search comparison."""
import pytest

from experiments.papers import matched_searches, search_report


def test_higher_auc_and_different_budgets(monkeypatch):
    def measurements(path, task, model, method, budget, best, lower):
        assert not lower
        return dict(scores={'a': .75, 'b': .875} if path == 'full' else {'a': .75},
                    per_fold={'a': [.75] * 5, 'b': [.875] * 5}, feature_counts={},
                    widths=[budget], by_fold=True, seconds=3 if path == 'full' else 1)

    monkeypatch.setattr(matched_searches, '_measurements', measurements)
    monkeypatch.setattr(matched_searches.pruned_winners, '_database', lambda *args: 'short')
    results = []
    for fold, budget in enumerate([10, 50]):
        full = dict(prediction_task='herg', model='dnn', fold=fold, metric='auc', db='full',
                    by_condition={str(budget): {'uncapped': .875, 'capped': .875}},
                    lower_is_better=False, budget=budget)
        selected = dict(budgets={str(budget): {'score': .75,
                                                'by_condition': {'uncapped': .75, 'capped': .75}}})
        fast = dict(db='short', by_condition={str(budget): {'uncapped': .75}})
        pairs = list(search_report._matched(selected, full, fast, None))
        matched_searches.report({}, full, fast, None, pairs, comparisons=results)
    lines = matched_searches.summary(results, 5)
    assert any('fast uncapped | 2/5 folds | worse 2 | mean loss +0.125 auc '
               '| largest loss 0.125 auc | scoring 2.00 s vs 6.00 s' in line for line in lines)
    assert any('fast uncapped' in line and 'mean auc 0.75 vs 0.875' in line for line in lines)
    assert any('winning features 10 to 50 vs 10 to 50 across inner folds' in line for line in lines)
    assert not any('fast capped' in line for line in lines)
    assert any('Full capped vs full uncapped | 2/5 folds | better 0 | tied 2 | worse 0'
               in line for line in lines)
    with pytest.raises(ValueError, match='repeated fold'):
        matched_searches.summary(results + [results[0]], 5)


def test_missing_time_keeps_scores_and_never_becomes_zero_seconds():
    result = dict(task='logd', model='dnn', metric='rmse', condition='uncapped', fold=0,
                  mode='reduced', loss=.5, seconds=None, reference_seconds=3)
    lines = matched_searches.summary([result, dict(result, model='svm', loss=0, seconds=1)], 5)
    assert 'worse 1' in lines[1] and 'scoring time unavailable' in lines[1]
    assert 'worse 0' in lines[3] and 'scoring 1.00 s vs 3.00 s' in lines[3]


def test_missing_clocks_on_opposite_sides_never_pair_two_different_folds():
    saved = dict(task='logd', model='dnn', metric='rmse', condition='full', mode='cap', fold=2,
                 score=.32, reference=.31, loss=.01, seconds=3, reference_seconds=5,
                 widths=[8, 10], reference_widths=[11, 12])
    entries = [saved, dict(saved, fold=1, score=.27, reference=.30, loss=-.03, seconds=None),
               dict(saved, fold=3, score=.25, reference=.26, loss=-.01, reference_seconds=None)]
    line = matched_searches.summary(entries, 5)[1]
    assert '3/5 folds | better 2 | tied 0 | worse 1' in line
    assert 'mean rmse 0.28 vs 0.29' in line
    assert 'scoring 3.00 s vs 5.00 s | 2.00 s saved | timed on 1/3 pairs (fold 2)' in line
    assert 'winning features 8 to 10 vs 11 to 12 across inner folds' in line
    assert 'scoring time unavailable' in matched_searches.summary(entries[1:], 5)[1]
    entries[1]['widths'] = None
    assert 'exact feature counts unavailable' in matched_searches.summary(entries, 5)[1]


def test_compare_pruned_with_full_includes_discarded_votes_once(tmp_path, monkeypatch):
    import json
    from kirby.find_best_hybrid import DEFAULT_PRUNING_SCHEDULE
    from experiments.reduced_search import clean_tier

    task = 'herg_ic50'
    tier = clean_tier(task)
    path = tmp_path / 'result_db' / 'example.db'
    marker = matched_searches.audit._pruning_path(path, tier, tier.split('__cond-')[1], 'uncapped')
    marker.parent.mkdir()
    payload = dict(search=marker.name.removesuffix('.pruning.json'), schedule=DEFAULT_PRUNING_SCHEDULE,
                   vote_folds=list(range(DEFAULT_PRUNING_SCHEDULE['vote_folds'])), configs_before=8)
    monkeypatch.setattr(matched_searches.pruned_winners, '_database', lambda *args: path)

    def measurements(database, *_):
        return dict(scores={'a': .5, 'b': .75} if database == 'full' else {'a': .5},
                    per_fold={'a': [.5] * 5, 'b': [.75] * 5}, feature_counts={},
                    widths=[10], by_fold=True, seconds=3. if database == 'full' else 1.)

    monkeypatch.setattr(matched_searches, '_measurements', measurements)
    full = dict(prediction_task=task, model='dnn', fold=0, metric='rmse', db='full',
                by_condition={'10': {'uncapped': .5}}, lower_is_better=True, budget=10)
    pairs = [dict(condition='uncapped', mode='pruned', budget=10, metric='rmse', score=.5, loss=0.)]

    def read():
        marker.write_text(json.dumps(payload))
        results = []
        lines = matched_searches.report({}, full, None, None, pairs, comparisons=results)
        assert results[0]['score'] == .5
        return '\n'.join(lines + matched_searches.summary(results, 5))

    old = read()
    assert 'older pruning record' in old and 'scoring time unavailable' in old
    # Reproduce a saved file changing within a single filesystem clock tick.
    monkeypatch.setattr(matched_searches.audit, '_stamp', lambda p: (1, 2, p.stat().st_size, 3, 4))
    entry = {'timed': 1, 'evaluated': 2, 'seconds': None}
    payload['early_scoring'] = {'dnn': {'10': entry, '1000': dict(timed=4, evaluated=4, seconds=1000.)}}
    missing = read()
    assert 'times for 1 of 2' in missing and 'scoring time unavailable' in missing
    entry.update(timed=2, seconds=2.5)
    final = read()
    assert '2.50 s for 2 early evaluations and 1.00 s for 1 evaluation on all inner folds' in final
    assert 'scoring 3.50 s vs 3.00 s | 0.50 s more' in final
    matched_searches.audit._checked_pruning_record(marker, 'general', cached=True)
    # Three early evaluations cannot come from this budget's two possible settings.
    entry.update(timed=3, evaluated=3)
    with pytest.raises(ValueError, match='early scoring time'):
        read()
    entry.update(timed=2, evaluated=2)
    for bad in (-1., float('nan'), True, None):
        entry['seconds'] = bad
        with pytest.raises(ValueError, match='early scoring time'):
            read()
