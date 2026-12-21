"""Similarity settings checks without building views, running fits or contacting Slurm."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers.similarity_settings import issues


@pytest.mark.parametrize('unit', ['hybrid_metric_scores', 'hybrid_metric_recovery'])
def test_metric_comparison_lists_both_missing_counts(unit):
    assert issues({}, unit, unit) == [
        'paper3.metric_folds is unset',
        'paper3.metric_repetitions is unset',
    ]
    assert issues({'metric_folds': 5, 'metric_repetitions': 1}, unit, unit) == []
    assert issues({'metric_folds': 3, 'metric_repetitions': 2}, unit, unit) == []


@pytest.mark.parametrize('bad', [0, -1, False, True, 2.0, '5', [], {'task': 5}])
def test_metric_counts_are_positive_integers_shared_by_all_tasks(bad):
    problems = issues(dict(metric_folds=bad, metric_repetitions=bad),
                      'task', 'hybrid_metric_scores')
    assert len(problems) == 2
    assert 'paper3.metric_folds' in problems[0]
    assert 'paper3.metric_repetitions' in problems[1]


def test_s05_resolves_each_task_and_only_equal_needs_options():
    options = {'s05_selection': {'a': 'equal', 'b': 'training'},
               's05_options': {'b': ['unused']}}
    assert issues(options, 'c', 's05') == ['paper3.s05_selection is unset']
    assert issues(options, 'b', 's05') == []
    assert issues(options, 'a', 's05') == ['paper3.s05_options is unset']
    options['s05_options']['a'] = 'distance_hybrid, similarity_hybrid'
    assert issues(options, 'a', 's05') == []
    assert issues(dict(s05_selection='unknown'), 'a', 's05')[0].startswith('paper3.s05_selection')


@pytest.mark.parametrize('bad', [
    '', [], True, 2, ['distance_hybrid', 3], 'distance_hybrid,',
    ['distance_hybrid', ' distance_hybrid '], 'distance_hybrid,similarity_hybrid,extra',
    ['single_knn1', 'distance_hybrid'], ['first', 'second'],
])
def test_s05_equal_requires_two_distinct_hybrid_names(bad):
    assert issues(dict(s05_selection='equal', s05_options=bad),
                  'task', 's05')[0].startswith('paper3.s05_options')


def test_s05_general_hybrids_must_match_the_requested_task(monkeypatch):
    from experiments.papers import plan

    monkeypatch.setattr(plan, '_registered_models',
                        lambda task: {'a': ('model_one', 'knn'), 'b': ('model_two',)}[task])
    options = dict(s05_selection='equal', s05_options=['general_model_one_1', 'general_model_one_2'])
    assert issues(options, 'a', 's05') == []
    assert 'general_model_one_1' in issues(options, 'b', 's05')[0]
    for unavailable in ('general_knn_1', 'general_model_one_3'):
        options['s05_options'][1] = unavailable
        assert unavailable in issues(options, 'a', 's05')[0]


def test_s10_all_missing_and_invalid_settings_are_reported_in_order():
    options = dict(importance_exponent={'a': 0, 'b': -1}, weight_convention={'a': 'raw', 'b': 'other'})
    assert issues(options, 'a', 's10') == []
    assert issues(options, 'c', 's10') == [
        'paper3.importance_exponent is unset',
        'paper3.weight_convention is unset',
    ]
    problems = issues(options, 'b', 's10')
    assert len(problems) == 2
    assert 'paper3.importance_exponent' in problems[0]
    assert 'paper3.weight_convention' in problems[1]


@pytest.mark.parametrize('exponent', [False, True, [], '', 'bad', '-0.1', 'inf', float('nan')])
def test_s10_requires_a_finite_nonnegative_exponent(exponent):
    problems = issues(dict(importance_exponent=exponent, weight_convention='mean1'), 'task', 's10')
    assert len(problems) == 1 and 'paper3.importance_exponent' in problems[0]


@pytest.mark.parametrize('convention', ['mean1', 'sum1', 'raw'])
def test_s10_supports_exponents_passed_as_text(convention):
    assert issues(dict(importance_exponent='0.5', weight_convention=convention), 'task', 's10') == []


def test_settings_for_other_units_do_not_hold_work():
    assert issues({'importance_exponent': -1}, 'task', 's01') == []
    assert issues({}, 'task', 'n44__gaussian') == []
    assert issues({}, 'task', 'cliff_aware_cleanup') == []
