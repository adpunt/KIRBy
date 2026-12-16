from dataclasses import replace
from pathlib import Path
from statistics import fmean
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.framework import selected_reduction_scores as replay
from experiments.reduced_search import Score, Search


@pytest.mark.parametrize('metric,sign', [('rmse', 1), ('r2', -1)])
def test_selection_excludes_held_scores_and_can_restore_pruned_choices(monkeypatch, metric, sign):
    def score(method, train, held):
        folds = (train * sign, held * sign, train * sign)
        return Score('svm', 10, (method, 'power_2', 'rf', None), fmean(folds), folds, None)
    rows = [score('treeshap', .3, .1), score('deeplift', .2, .6),
            score('lightgbm_gain', .1, .9)]
    ref = Search({'metric': metric}, rows, 0)
    grid = dict(models=['svm'], budgets=[10], rep_counts=[None], internal_evaluators=['rf'],
                allocation_methods=['power_2'], importance_methods=[s.values[0] for s in rows])
    lists = dict(grid, importance_methods=['treeshap', 'deeplift'])

    def prune(train, settings):
        assert settings == grid
        assert [s.folds for s in train.scores] == [(s.folds[0], s.folds[2]) for s in rows]
        assert all(s.mean == s.folds[0] for s in train.scores)
        return replace(train, scores=train.scores[:1])
    monkeypatch.setattr(replay, 'calibrated', prune)
    result = replay.selected_scores(ref, 1, lists, grid, {'svm': .5})
    assert result['svm'] == dict(full=.9 * sign, pruned=.1 * sign, reduced=.6 * sign, single=.5)


def test_ties_are_independent_of_storage_order(monkeypatch):
    monkeypatch.setattr(replay, 'calibrated', lambda train, grid: train)
    rows = [Score('rf', b, ('treeshap', 'power_2', 'rf', None), fmean(fs), fs, None)
            for b, fs in [(10, (.5, .2, .5)), (5, (.5, .8, .5))]]
    grid = dict(models=['rf'], budgets=[5, 10], rep_counts=[None], internal_evaluators=['match'],
                allocation_methods=['power_2'], importance_methods=['treeshap'])
    for order in (rows, rows[::-1]):
        ref = Search({'metric': 'rmse'}, order, 0)
        assert replay.selected_scores(ref, 1, grid, grid, {})['rf'] == dict(
            full=.8, pruned=.8, reduced=.8, single=None)


def test_single_choice_also_excludes_held_score_and_requires_all_views():
    ref = Search({'metric': 'rmse', 'rep_pool': "{'a': 2, 'b': 3}"}, [], 0)
    matched = {'svm': {'a': (.4, .1, .4), 'b': (.3, .9, .3)}, 'rf': {'a': (.2, .1, .2)}}
    assert replay.selected_singles(ref, 1, matched) == {'svm': .9}
