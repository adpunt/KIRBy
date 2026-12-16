"""Withhold a score from pruning and selection, then measure reachability."""
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'experiments'), str(HERE.parent / 'src')]
from experiments.framework.compare_reduction_rules import assess, fold_scores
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
