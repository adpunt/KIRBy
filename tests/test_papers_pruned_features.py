"""Check the inner fits separately from the score and the final rebuild."""
import json
from pathlib import Path
import pickle
import sqlite3

import pytest

from experiments.papers import pruned_features
from kirby.find_best_hybrid import Blueprint
from kirby import result_cache
from slurm_scripts import papers_saved_scores as reader


def sample(method='capped'):
    info = dict(task='herg_ki', inner_folds=2, seed=42, metric='rmse',
                view_order=['a', 'b', 'c'], widths={'a': 11, 'b': 7, 'c': 11},
                augmentation=dict(method=method, widths={'d': 4}), labels_hash='1', groups_hash='2')
    bp = Blueprint(info['view_order'], 'power_2', 'lightgbm_gain', 10, internal_evaluator='lightgbm',
                   seed=42, metric='rmse', augmentation_strategy=method, n_folds=2, rep_count=2,
                   allocation_per_fold={0: {'a': 6, 'b': 2}, 1: {'b': 1, 'c': 8}},
                   kept_augmentations={0: {'d': [1, 3]}}, allocation_is_selected=True)
    record = dict(aug_strategy=method, budget='10', rep_count='2', metric='rmse', labels_hash='1',
                  groups_hash='2', objective='predictive', allocation_method='power_2',
                  importance_method='lightgbm_gain', internal_evaluator='lightgbm', n_features=9,
                  metrics_json=json.dumps({result_cache._FOLD_WIDTHS: [10, 9]}))
    return bp, info, record


def test_different_subsets_and_unused_additions_are_distinct():
    bp, info, record = sample()
    counts = pruned_features.counts(dict(record, blueprint=pickle.dumps(bp)), info, 'capped')
    assert counts == [dict(original=8, added=2), dict(original=9, added=0)]
    bp.kept_augmentations = None
    record.update(metrics_json=None, n_features=8, blueprint=pickle.dumps(bp))
    assert [s['added'] for s in pruned_features.counts(record, info, 'capped')] == [0, 0]


@pytest.mark.parametrize('method', ['capped', 'uncapped'])
def test_only_uncapped_can_exceed_the_request_on_an_individual_fold(method):
    bp, info, record = sample(method)
    bp.allocation_per_fold[0]['a'] = 7
    record.update(metrics_json=json.dumps({result_cache._FOLD_WIDTHS: [11, 9]}),
                  blueprint=pickle.dumps(bp), n_features=10)
    if method == 'capped':
        with pytest.raises(ValueError, match='budget'):
            pruned_features.counts(record, info, method)
    else:
        assert pruned_features.counts(record, info, method)[0] == dict(original=9, added=2)


@pytest.mark.parametrize('error', ['quota', 'missing', 'extra', 'subset', 'widths', 'duplicate',
                                   'position', 'donor', 'source', 'count', 'bool', 'groups', 'labels',
                                   'settings', 'mean', 'inverted', 'trailing', 'unknown_class'])
def test_inconsistent_evidence_is_not_a_count_of_zero(error):
    bp, info, record = sample()
    if error == 'quota':
        bp.allocation_is_selected = False
    elif error == 'missing':
        del bp.allocation_per_fold[1]
    elif error == 'extra':
        bp.kept_augmentations[2] = {'d': [1]}
    elif error == 'subset':
        bp.allocation_per_fold[1] = {'a': 9}
    elif error == 'widths':
        info['widths']['b'] = 1
    elif error == 'duplicate':
        bp.kept_augmentations[0] = {'d': [1, 1]}
    elif error == 'position':
        bp.kept_augmentations[0] = {'d': [1, 4]}
    elif error == 'donor':
        bp.kept_augmentations[0] = {'b': [1, 2]}
    elif error == 'source':
        bp.allocation_per_fold[1] = {'d': 1, 'a': 8}
    elif error == 'count':
        record['rep_count'] = ''
    elif error == 'bool':
        bp.kept_augmentations[0] = {'d': [True, 3]}
    elif error in ('groups', 'labels'):
        record[error + '_hash'] = '3'
    elif error == 'settings':
        record['importance_method'] = 'treeshap'
    elif error == 'mean':
        record.update(metrics_json=None, n_features=10)
    elif error == 'inverted':
        record['metrics_json'] = json.dumps({result_cache._FOLD_WIDTHS: [9, 10]})
    record['blueprint'] = pickle.dumps(bp if error != 'unknown_class' else Path('x'))
    if error == 'trailing':
        record['blueprint'] += b'.'
    with pytest.raises(ValueError):
        pruned_features.counts(record, info, 'capped')


def test_read_all_ties_skip_other_scores_and_keep_missing_evidence_visible(tmp_path, capsys):
    bp, info, record = sample()
    db = tmp_path / 'results.db'
    from experiments.reduced_search import clean_tier
    record.update(tier=clean_tier('herg_ki'), rep_subset='all', tune='', model='svm',
                  score_mean=.25, blueprint=pickle.dumps(bp))
    winners = []
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE results (' + ','.join(record) + ')')
        for evaluator, score in [('lightgbm', .25), ('dnn', .25), ('svm', .3)]:
            if evaluator != 'lightgbm':
                record.update(blueprint=b'not a saved blueprint', internal_evaluator=evaluator, score_mean=score)
            conn.execute('INSERT INTO results VALUES (' + ','.join('?' for k in record) + ')', tuple(record.values()))
            if score == .25:
                winners.append(dict(allocation_method='power_2', importance_method='lightgbm_gain',
                                    internal_evaluator=evaluator, rep_count=2))
    conn.close()
    source = dict(task='herg_ki', input_record=info, models={'svm': dict(
        top_budgets=[10], score=.25, budgets={'10': dict(winners=winners, score=.25)})})
    before = db.read_bytes()
    found = pruned_features.winners(db, source, 'capped')
    assert len(found) == 2 and sum('unavailable' in w for w in found) == 1
    reader._added_features([dict(method='capped', winning_features=found)], 'capped')
    text = capsys.readouterr().out
    assert '1 of 2 checked inner fits' in text and 'unavailable counts for 1' in text
    assert db.read_bytes() == before
    winners.pop()
    with pytest.raises(ValueError, match='Unexpected'):
        pruned_features.winners(db, source, 'capped')
