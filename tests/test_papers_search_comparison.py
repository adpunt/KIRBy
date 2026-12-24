"""Check the meaning and coverage of the short search comparison."""
import pytest

from experiments.papers import matched_searches, search_report


def test_higher_auc_and_different_budgets(monkeypatch):
    def measurements(path, task, model, method, budget, best, lower):
        assert not lower
        return dict(scores={'a': .75, 'b': .875} if path == 'full' else {'a': .75},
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
