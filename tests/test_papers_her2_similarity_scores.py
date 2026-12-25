"""Check the held-out HER2 comparisons with no model fitting."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _papers_similarity_fixture as examples
from experiments.dataset_policy import similarity_objective_undefined
from experiments.papers import her2_results as her2, similarity_scores as scores
from kirby.find_best_hybrid import BUILTIN_METRICS

TASK = 'tz_her2_binary'
MULTI = 'tz_her2_multiclass'
AXES = dict(metrics=['euclidean'], ks=[1], schemes=['uniform'])
MODELS = ['lightgbm', 'xgboost']
CONDITIONS = ['unweighted', 'importance_weighted']
CHANGES = np.array([3, 3, 0, 2, 0, 0, 2, 2])
LABELS = np.array([1, 1, 0, 0, 0, 1, 1, 1])
POSITIVE = np.array([.2, .3, .1, .2, .2, .4, .1, .1])
PROBS = np.stack([1 - POSITIVE, POSITIVE], axis=1)
SIZES = {'0': 3, '2': 3, '3': 2}


def measured(entry, field, predicted=PROBS):
    metric = BUILTIN_METRICS['auc'][0]
    return scores.measured(entry, field, float(metric(LABELS, POSITIVE)), LABELS,
                           predicted, 'auc', mutation_info=(TASK, CHANGES, metric))


@pytest.mark.parametrize('probs', [POSITIVE, PROBS])
def test_ranking_uses_class_shares_and_keeps_one_class_group(probs):
    entry = {}
    entry['score'] = measured(entry, 'score', probs)
    groups = entry['by_mutation_count']['score']
    assert groups['0'] == dict(heldout_score=1., n_samples=3)
    assert groups['2'] == dict(heldout_score=0., n_samples=3)
    assert groups['3']['n_samples'] == 2 and groups['3']['heldout_score'] is None
    assert groups['3']['reason']
    scores._prediction(entry, 'score', 'auc', groups=SIZES)
    with pytest.raises(ValueError, match='HER2'):
        scores._prediction(entry, 'score', 'auc')
    for key, value in [('heldout_score', -1), ('n_samples', True), ('n_samples', 2)]:
        bad = deepcopy(entry)
        bad['by_mutation_count']['score']['0'][key] = value
        with pytest.raises(ValueError, match='HER2'):
            scores._prediction(bad, 'score', 'auc', groups=SIZES)


def test_weighted_f1_uses_class_predictions():
    labels = np.array([0, 2, 1, 2, 2, 0, 1, 1])
    pred = np.array([0, 0, 1, 2, 0, 1, 1, 1])
    metric = BUILTIN_METRICS['f1_weighted'][0]
    entry = {}
    entry['held_out_score'] = scores.measured(
        entry, 'held_out_score', float(metric(labels, pred)), labels, pred, 'f1_weighted',
        mutation_info=(MULTI, CHANGES, metric))
    scores._prediction(entry, 'held_out_score', 'f1_weighted', groups=SIZES)
    for key, group in entry['by_mutation_count']['held_out_score'].items():
        mask = CHANGES == int(key)
        assert group['heldout_score'] == pytest.approx(metric(labels[mask], pred[mask]))


@pytest.mark.parametrize('bad', [PROBS[:, :1], PROBS / 2, np.full_like(PROBS, np.nan),
                                 np.ma.masked_greater(PROBS, .8)])
def test_bad_class_shares_never_produce_scores(bad):
    entry = {}
    with pytest.raises(ValueError, match='HER2'):
        measured(entry, 'score', bad)
    assert not entry


def _fold(record):
    why = similarity_objective_undefined(TASK)
    if why:
        record['unavailable'] = {'similarity_hybrid': why}
        if 'arms' in record:
            record['arms'].pop('similarity_hybrid')
            record['arms_missing']['similarity_hybrid'] = why
        else:
            record['similarity_family'] = {'unavailable': why}
        record.get('selection', record)['similarity_hybrid'] = None
    record[her2.FIELD] = her2.held_out(CHANGES, np.arange(len(LABELS)))
    record['metric'] = 'auc'
    return record


def test_her2_rejects_a_different_metric_or_an_invalid_count():
    record = dict(metric='auc', n_val=len(LABELS))
    record[her2.FIELD] = her2.held_out(CHANGES, np.arange(len(CHANGES)))
    assert scores._mutation_sizes(TASK, record) == SIZES
    with pytest.raises(ValueError, match='HER2'):
        scores._mutation_sizes(MULTI, record)
    groups = record[her2.FIELD]['sizes']
    groups['02'] = groups.pop('2')
    with pytest.raises(ValueError, match='HER2'):
        scores._mutation_sizes(TASK, record)


def test_s05_training_scores_never_receive_test_groups():
    record = _fold(examples.neighbours(MODELS, AXES, ['first', 'second']))
    for comp in record['arms'].values():
        for result in comp['conditions'].values():
            fit = result['rows'][0]
            fit['score'] = measured(fit, 'score')
    check = lambda: scores.s05_fold(TASK, record, 0, MODELS, AXES, 'training')
    check()
    result['training'][0]['by_mutation_count'] = fit['by_mutation_count']
    with pytest.raises(ValueError, match='HER2'):
        check()
    del result['training'][0]['by_mutation_count']
    record[her2.FIELD]['sample_mutations_sha256'] = 'missing'
    with pytest.raises(ValueError, match='HER2'):
        check()


def test_s08_handles_both_direct_prediction_and_neighbours():
    record = _fold(examples.dimensions(fold_i=0, train_idx=range(32), val_idx=range(8),
                                        models=MODELS, gen_budgets=[10], axes=AXES))
    for model in MODELS:
        for item in [*record['prediction_base'][model],
                     *record['prediction'][model]['10']['hybrids']]:
            item['held_out_score'] = measured(item, 'held_out_score')
    # This artificial example shares neighbour results across all settings.
    fit = record['neighbour_base'][0]['neighbour']['knn_rows'][0]
    fit['score'] = measured(fit, 'score')
    check = lambda: scores.s08_fold(TASK, record, 0, MODELS, [10], AXES)
    check()
    for result in (item, fit):
        keep = result.pop('by_mutation_count')
        with pytest.raises(ValueError, match='HER2'):
            check()
        result['by_mutation_count'] = keep
    evidence = record['distance_family']['10']['neighbour']['by_distance']['euclidean']
    weight_score = evidence.pop('sac_weighted')
    with pytest.raises(ValueError, match='sac_weighted'):
        check()
    evidence['sac_weighted'] = weight_score
    record['n_held_out'] += 1
    with pytest.raises(ValueError, match='HER2'):
        check()


def test_s10_uses_both_models_for_the_test_comparison_only():
    q = examples.qrasar(axes=AXES, factories=MODELS)
    for model in MODELS:
        q['base_only'][model] = measured(q, model)
        for row in q['rows']:
            row['scores'][model] = measured(row, model)
    check = lambda: scores._qrasar(q, MODELS, AXES, 32, 3, CONDITIONS, 'auc', groups=SIZES)
    check()
    for record in (q, *q['rows']):
        keep = record['by_mutation_count'].pop(MODELS[0])
        with pytest.raises(ValueError, match='HER2'):
            check()
        record['by_mutation_count'][MODELS[0]] = keep
    q['screen'][CONDITIONS[0]]['table'][0]['by_mutation_count'] = {}
    with pytest.raises(ValueError, match='HER2'):
        check()
