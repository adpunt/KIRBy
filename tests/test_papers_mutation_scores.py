"""Check HER2 predictions by number of mutations using synthetic samples."""
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from experiments.papers import paper2


def test_small_check_keeps_the_mutation_count_of_each_retained_sample(monkeypatch):
    from experiments._shared import _smoke_subsample
    monkeypatch.setenv('KIRBY_SMOKE_N', '3')
    data = dict(labels=np.arange(9), edit_distances=np.arange(9)[::-1],
                sample_ids=list(range(9)), groups=np.arange(9))
    out = _smoke_subsample(data)
    assert out['sample_ids'] == [0, 4, 8]
    np.testing.assert_array_equal(out['edit_distances'], 8 - out['labels'])


@pytest.mark.parametrize('task', paper2.TZ)
def test_c02_same_total_cannot_hide_different_test_groups_across_fits(task):
    from test_paper2_vector import c02
    result = c02(task)
    paper2.validate(result, task, 'c02', {})
    fold = result['per_fold'][1]
    item = fold['standard_selection'][result['models'][-1]]['hybrids'][0]
    item['by_mutation_count']['1']['n_samples'] -= 1
    item['by_mutation_count']['2']['n_samples'] += 1
    with pytest.raises(ValueError, match='mutation'):
        paper2.validate(result, task, 'c02', {})


def test_binary_auroc_uses_scores_and_accounts_for_undefined_group():
    result = paper2.task_metrics('tz_her2_binary', np.array([1, 0, 1, 1]),
                                 np.array([.4, .2, .8, .1]), roc_auc_score,
                                 np.array([1, 1, 0, 0]))['by_mutation_count']
    assert result['1'] == {'n_samples': 2, 'heldout_score': 1.0}
    assert result['0']['n_samples'] == 2
    assert result['0']['heldout_score'] is None and result['0']['reason']


def test_three_classes_weighted_f1_per_mutation_count():
    def metric(y, pred):
        return f1_score(y, pred, average='weighted')
    result = paper2.task_metrics('tz_her2_multiclass', [2, 2, 1, 0, 1],
                                 [2, 1, 1, 0, 1], metric, [1, 1, 1, 3, 3])
    counts = result['by_mutation_count']
    assert counts['1'] == {'n_samples': 3, 'heldout_score': pytest.approx(2 / 3)}
    assert counts['3'] == {'n_samples': 2, 'heldout_score': 1.0}


@pytest.mark.parametrize('bad', [
    dict(mutations=[1, 1]), dict(mutations=[0, 1, -1]),
    dict(mutations=[0, 1.25, 1]), dict(mutations=[[1], [2], [1]]),
    dict(mutations=np.ma.array([1, 2, 1], mask=[False, True, False])),
    dict(predictions=[.9, .7]), dict(predictions=[.2, np.nan, .7]),
    dict(labels=[0, 1, np.inf]),
])
def test_bad_inputs_cannot_pass_as_an_undefined_subgroup(bad):
    inputs = dict(labels=np.array([0, 1, 1]), predictions=np.array([.1, .7, .6]),
                  mutations=np.array([1, 1, 2]), metric_fn=roc_auc_score)
    with pytest.raises(ValueError, match='HER2'):
        paper2.task_metrics('tz_her2_binary', **dict(inputs, **bad))


@pytest.mark.parametrize('bad', [
    {}, {'1': {'n_samples': True, 'heldout_score': .5}},
    {'1': {'n_samples': 1, 'heldout_score': True}},
    {'1': {'n_samples': 1, 'heldout_score': float('nan')}},
    {'1': {'n_samples': 1, 'heldout_score': 1.01}},
    {'1': {'n_samples': 1, 'heldout_score': None, 'reason': ' '}},
    {'1': {'n_samples': 1, 'heldout_score': None, 'reason': 'undefined', 'error': 'bad fit'}},
    {'1': {'n_samples': 1, 'heldout_score': .5, 'reason': 'undefined'}},
    {'1': {'n_samples': 1, 'reason': 'undefined'}},
    {'00': {'n_samples': 1, 'heldout_score': .8}},
    {'-1': {'n_samples': 1, 'heldout_score': .8}},
])
def test_recorded_groups_must_have_valid_counts_and_scores(bad):
    with pytest.raises(ValueError, match='HER2'):
        paper2.check_mutation_scores(bad, 1)


def test_reference_groups_come_from_held_out_samples():
    mutations = np.array([1, 3, 2, 1, 1, 2])
    sizes = paper2.mutation_sizes(mutations[[1, 2, 5]], 3)
    assert sizes == {'2': 2, '3': 1}
    assert paper2.mutation_sizes(np.array([3., 2., 2.]), 3) == sizes
    values = {'1': dict(n_samples=2, heldout_score=.5),
              '3': dict(n_samples=1, heldout_score=None, reason='one class')}
    with pytest.raises(ValueError, match='mutation'):
        paper2.check_mutation_scores(values, 3, expected=sizes)


@pytest.mark.parametrize('task', paper2.TZ)
def test_scoring_error_on_mixed_labels_is_never_a_missing_metric(task):
    def failed(y, pred):
        raise ValueError('scoring failed')
    with pytest.raises(ValueError, match='scoring failed'):
        paper2.task_metrics(task, [0, 1], [0, 1], failed, [1, 1])
    with pytest.raises(ValueError, match='Invalid HER2 score'):
        paper2.task_metrics(task, [0, 1], [0, 1], lambda y, pred: np.nan, [1, 1])
