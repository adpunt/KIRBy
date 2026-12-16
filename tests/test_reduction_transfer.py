"""Withhold a score from pruning and selection, then measure reachability."""
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'experiments'), str(HERE.parent / 'src')]
from experiments.framework.compare_reduction_rules import assess, fold_scores
from experiments.framework import noisy_hybrid_reachability as noisy
from experiments.reduced_search import Search, Score, setting_evidence


def search():
    def score(method, folds):
        return Score('svm', 10, (method, 'power_2', 'rf', None),
                     sum(folds) / len(folds), folds, 15.)
    return Search({'metric': 'rmse'}, [
        score('deeplift', (.1, .9, .5)),
        score('treeshap', (.4, .2, .6)),
        score('lightgbm_gain', (.7, .1, .8))], 0)


def grid():
    return dict(models=['svm'], budgets=[10], rep_counts=[None],
                importance_methods=['deeplift', 'treeshap', 'lightgbm_gain'],
                allocation_methods=['power_2'], internal_evaluators=['rf'])


def test_withheld_score_changes_reachable_winner():
    full = search()
    training = fold_scores(full, 1, True)
    held = fold_scores(full, 1, False)
    assert [s.mean for s in training.scores] == pytest.approx([.3, .5, .75])
    assert [s.mean for s in held.scores] == pytest.approx([.9, .2, .1])
    assert [s.seconds for s in held.scores] == pytest.approx([5., 5., 5.])
    pruned = Search(training.identity, training.scores[:2], 0)
    _, protected = setting_evidence([pruned], grid())
    assert ('importance_method', 'deeplift') in protected
    assert ('importance_method', 'treeshap') not in protected
    lists = {k: v for k, v in grid().items() if k not in ('models', 'budgets')}
    lists['importance_methods'] = ['deeplift']
    result = assess(held, pruned, grid(), {'svm': .5})(lists)['svm']
    assert result['best'] == .1
    assert result['source_best'] == .2
    assert result['reduced'] == .9
    assert result['advantage'] == 'advantage lost'
    assert result['full_seconds'] == 15.
    assert result['seconds'] == 5.


def test_withheld_score_does_not_influence_training_choice():
    full = search()
    from dataclasses import replace
    changed = replace(full, scores=[replace(s, folds=(s.folds[0], -s.folds[1], s.folds[2]))
                                    for s in full.scores])
    assert (setting_evidence([fold_scores(full, 1, True)], grid()) ==
            setting_evidence([fold_scores(changed, 1, True)], grid()))


@pytest.fixture
def n15(tmp_path, monkeypatch):
    monkeypatch.setattr(noisy, '_table', lambda: {'example': {'general': grid()}})
    selected = [dict(aug_condition='none', budget=10, importance_method=method,
                     internal_evaluator='rf', rep_count=None, allocation_method='power_2',
                     score_mean=.99) for method in ('deeplift', 'treeshap')]
    slots = ('base_1', 'base_2', 'hybrid', 'hybrid__general2')
    by_slot = {slot: dict(noisy_arm_score=value, clean_arm_score=.88)
               for slot, value in zip(slots, (.6, .4, .3, .7))}
    entry = dict(candidate_counts_match=True, noisy_arm=dict(hybrids=selected), by_slot=by_slot)
    draw = dict(condition='gaussian', level=1., draw=3, models={'svm': entry})
    data = dict(metric='rmse', lower_is_better=True, models=['svm'],
                per_fold={'2': dict(draws={'x': draw})})

    def read():
        (tmp_path / 'example.json').write_text(json.dumps(data))
        return noisy.noisy_cases('example', tmp_path)
    return data, entry, read


@pytest.mark.parametrize('lower,base', [(True, .4), (False, .6)])
def test_noisy_reachability_uses_held_scores(n15, lower, base):
    data, _, read = n15
    data.update(lower_is_better=lower, metric='rmse' if lower else 'auc')
    case, = read()
    assert (case['fold'], case['repetition'], case['level']) == (2, 3, 1.)
    assert case['base'] == base
    assert [(s.mean, slot) for s, slot in case['hybrids']] == [
        (.3, 'hybrid'), (.7, 'hybrid__general2')]


def test_noisy_reachability_requires_complete_comparison(n15):
    _, entry, read = n15
    del entry['by_slot']['hybrid__general2']
    assert read() == []


def test_noisy_reachability_rejects_incompatible_search(n15):
    data, entry, read = n15
    entry['noisy_arm']['hybrids'][0]['importance_method'] = 'unknown'
    with pytest.raises(ValueError, match='unsupported'):
        read()
    data['models'] = ['other']
    with pytest.raises(ValueError, match='models differ'):
        read()


def test_family_cutoffs_and_match_alias():
    from experiments.framework.reduction_families import Trial, choose, family
    assert family('herg') == family('herg_ki')
    assert family('flab_binding_adams') == family('flab_expression_koenig')
    from dataclasses import replace
    ref = search()
    ref = replace(ref, scores=[replace(s, values=(*s.values[:2], 'svm', None))
                               for s in ref.scores])
    full = dict(grid(), internal_evaluators=['match'])
    trial = Trial('example','calibrated',full,ref,ref,ref,{},None,[])
    assert trial.minimum('internal_evaluator',1) == 1
    for separate in [True,False]:
        rule = choose([trial],separate)
        lists = trial.lists(rule)
        assert all(s.inside(lists) for s in trial.required)
        assert trial.evaluate(lists)['svm']['kept'] == 1


def test_tolerance_cannot_override_lost_advantage():
    from experiments.framework.reduction_families import Trial
    ref = search()
    train, test = fold_scores(ref,1,True), fold_scores(ref,1,False)
    trial = Trial('example','partial',grid(),ref,train,test,{'svm':.15},1,[])
    assert not trial.passes(1,2,10)
    assert trial.threshold(1,10) == 3
    trial = Trial('example','partial',grid(),ref,train,test,{'svm':.5},1,[])
    assert trial.threshold(1,0) == 3
    assert trial.threshold(1,1.1) == 2
    trial.entries = trial.scaled
    assert trial.threshold(1,1.1) == pytest.approx(1)
    assert trial.threshold(2,1.1) == float('inf')
    trial.entries = trial.guarded
    assert trial.threshold(2,0) == 1
    assert trial.lists([(2,1)]*4)['importance_methods'] == grid()['importance_methods']
