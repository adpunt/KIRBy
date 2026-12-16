"""Exercise replay and the ledger's per-fold search without fitting models."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'experiments'), str(HERE.parent / 'src')]
from experiments import reduced_search as rs
from experiments.framework import reduced_search as replay
from kirby.result_cache import ResultCache
from experiments.decided_grid import decided_search


def store(root, fold=0, *, full=False, incomplete=False):
    models = ['dnn', 'svm']
    budgets = decided_search('logd')['budgets']
    ds = f'logd__ocv5f{fold}s42'
    entries = []
    for m in models:
        for b in budgets:
            if incomplete and m == 'svm' and b == budgets[-1]:
                continue
            for method, mean in [('deeplift', 1.), ('treeshap', .5 if full or fold else 1.25)]:
                r = dict(tier='general', objective='predictive', aug_strategy='none',
                         rep_subset='all', model=m, budget=b, metric='rmse', n_folds=2, seed=42,
                         importance_method=method, allocation_method='power_2',
                         internal_evaluator=m, rep_count=2, time_seconds=6.,
                         score_mean=mean, fold_scores=[mean-.125, mean+.125])
                entries.append(r)
            for change in [dict(tune='tuned5'), dict(tier='general__cond-alt'),
                           dict(objective='similarity'), dict(aug_strategy='uncapped'),
                           dict(rep_subset='__prunedf0__all')]:
                entries.append(dict(r, score_mean=0., fold_scores=[0., 0.], **change))
    with ResultCache(ds, cache_dir=root) as db:
        db.upsert_rows(entries)
        return db.path


@pytest.fixture
def grid(monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    return decided_search('logd')


def test_replay(tmp_path, grid, monkeypatch, capsys):
    models = grid['models']
    paths = [store(tmp_path / 'manual'), store(tmp_path / 'full', full=True)]
    source, full = [rs.read_search(p, models, tier='general') for p in paths]
    assert len(source.scores) == 2 * len(models) * len(grid['budgets'])
    single = dict.fromkeys(models, 1.5)
    results = list(replay.compare(source, full, grid, models, single, None))
    tight = results[0]
    assert tight['status'] == 'best score changed' and tight['lost'] == len(grid['budgets'])
    assert (tight['best'], tight['reduced'], tight['drop']) == (.5, 1., .5)
    assert tight['gain_kept_percent'] == tight['compute_percent'] == 50
    assert tight['seconds_saved_per_inner_fold'] == 3 * len(grid['budgets'])
    assert tight['untested']['importance_methods'] == ['lightgbm_gain']
    assert tight['deleted']['importance_methods'] == ['treeshap']
    assert results[2]['cutoff'] == .25 and results[2]['lost'] == 0
    assert results[2]['status'] == 'trivial'
    assert results[-1]['scope'] == 'one'
    data = tmp_path / 'inputs.json'
    data.write_text(json.dumps([dict(dataset='logd', fold=0, source=str(paths[0]),
                                     full=str(paths[1]), single=single)]))
    monkeypatch.setattr(sys, 'argv', ['replay', str(data)])
    replay.main()
    report = capsys.readouterr()
    assert 'advantage retained' in report.out and 'No acceptable loss' in report.err
    assert tight['against_single'] == 'advantage retained'
    assert tight['worst_drop'] == .5 and tight['budgets_losing_advantage'] == 0
    assert 'treeshap' in report.out


def test_fold_search(tmp_path, grid, monkeypatch):
    from experiments._shared import search_on_fold
    store(tmp_path)
    store(tmp_path, 1)
    for i in range(2,5):
        store(tmp_path,i)
    request = dict(cache=str(tmp_path), datasets=['logd'], n=5,
                   folds=list(range(5)), rule='conditional_3_v1')
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps(request))
    engine = importlib.import_module('kirby.find_best_hybrid')
    monkeypatch.setattr(engine, 'find_best_hybrid', lambda **kw: kw)
    def run(i, **kwargs):
        return search_on_fold({'x': np.ones((8, 2))}, np.arange(8.), None,
                              train_idx=np.arange(6), fold_i=i, n_outer_folds=5,
                              dataset_name='logd', task_type='regression', **kwargs)['none']
    first = run(0)
    assert first['budgets'] == grid['budgets'] and first['models'] == grid['models']
    assert first['cache_namespace'].startswith('reduced_')
    assert first['cache_namespace'].endswith('_ocv5f0s42')
    second = run(1)
    for field in rs.FIELDS:
        assert first[field + 's'] == second[field + 's']
    assert first['importance_methods'] == ['deeplift','treeshap']
    assert first['allocation_methods'] == ['power_2']
    assert first['rep_counts'] == [2]
    assert run(0, tier='general_distance')['internal_evaluators'] == ['knn']
    monkeypatch.delenv('KIRBY_REDUCED_SEARCH')
    assert run(0)['cache_namespace'] == 'ocv5f0s42'


def test_missing_budget(tmp_path, grid):
    store(tmp_path, incomplete=True)
    with pytest.raises(ValueError, match='every registered model'):
        rs.pruned_gaps(str(tmp_path), 'logd', 5, 0)


def test_maximum_and_ties(grid):
    def score(m, name, v):
        return rs.Score(m, 10, (name, 'power_2', m, None), v, (v, v), 1.)
    s = rs.Search({'metric': 'auc'}, [score('svm', 'treeshap', .75),
                                     score('svm', 'deeplift', .75),
                                     score('dnn', 'deeplift', .5),
                                     score('dnn', 'treeshap', .75)], 0)
    observed = rs.gaps(s, grid['models'], grid)
    assert observed['importance_methods']['deeplift'] == 0
    assert observed['internal_evaluators']['match'] == 0
    result = list(replay.compare(s, None, grid, grid['models'], {}, [0]))
    assert result[0]['status'] == 'no independent comparison'
    assert result[0]['separation'][0]['separated'] == 1
    assert result[2]['deleted']['importance_methods'] == ['deeplift']
    for v in [None, True, -1, float('nan')]:
        with pytest.raises(ValueError):
            rs.retained(grid, observed, v)


def test_untested_and_mixed_searches(tmp_path, grid):
    path = store(tmp_path)
    with ResultCache(path.stem, cache_dir=tmp_path) as db:
        db.upsert_rows([dict(tier='general', objective='predictive', aug_strategy='none',
                             rep_subset='all', model='svm', budget=10, metric='rmse',
                             labels_hash='other', fold_scores=[1., 1.], score_mean=1.)])
    with pytest.raises(ValueError, match='mixed searches'):
        rs.read_search(path, grid['models'], tier='general')
    original = rs.read_search(path, grid['models'], tier='general', filters={'labels_hash': ''})
    assert original.metric == 'rmse'
    with pytest.raises(ValueError, match='labels_hash'):
        list(replay.compare(original, rs.Search(dict(original.identity, labels_hash='b'),
                                                original.scores, 0),
                            grid, grid['models'], {}, [0]))


def test_independent_winner_and_repeated_cutoffs(grid):
    def make(name, allocation, value):
        return rs.Score('svm', 10, (name, allocation, 'svm', None),
                        value, (value, value), None)
    source = rs.Search({'metric': 'auc'}, [
        make('deeplift', 'power_2', .75), make('treeshap', 'power_2', .5),
        make('deeplift', 'softmax_T1', .25)], 0)
    full = rs.Search(source.identity, source.scores + [
        make('deeplift', 'performance_weighted', 1.)], 0)
    sweep = list(replay.compare(source, full, dict(grid, budgets=[10]), ['svm'],
                                {}, [0., .1, .25, .5]))
    assert sweep[0]['status'] == 'preserved'
    assert sweep[1]['cutoff'] == .1 and sweep[1]['reduced'] == 1.
    assert sweep[0]['compute_percent'] is None
    assert sweep[3]['status'] == 'trivial'


def test_framework_shares_settings_across_folds(tmp_path, grid, monkeypatch, capsys):
    import csv
    data = tmp_path / 'inputs.json'
    data.write_text(json.dumps([
        dict(dataset='logd', fold=i, source=str(store(tmp_path, i)))
        for i in (0, 1)]))
    monkeypatch.setattr(sys, 'argv', ['replay', str(data), '--cutoffs', '0'])
    replay.main()
    report = capsys.readouterr().out.splitlines()
    header = next(i for i, line in enumerate(report) if line.startswith('dataset\t'))
    records = list(csv.DictReader(report[header:], delimiter='\t'))
    assert {r['fold'] for r in records} == {'0', '1'}
    for r in records:
        assert json.loads(r['details'])['deleted']['importance_methods'] == []


def test_hand_cuts_preserve_coverage_label(grid):
    from experiments.framework.reduced_search import replay_hand_cuts
    scores = [rs.Score('svm', b, ('deeplift', 'power_2', 'svm', None), .5,
                       (.5, .5), 1.) for b in grid['budgets']]
    reference = rs.Search(dict(rep_pool="(('a', 1), ('b', 2))"), scores, 0)
    subset, complete = replay_hand_cuts(reference, dict(grid, budgets=[10]), grid)
    assert not complete and len(subset.scores) == 1
    across, complete = replay_hand_cuts(reference, grid, grid)
    assert not complete and across.scores == scores


@pytest.mark.parametrize('direction', [-1, 1])
def test_loss_of_single_view_advantage(direction):
    best = .5 + direction * .001
    check = replay.against_single
    assert check(best, .5, .5, direction) == 'advantage lost'
    assert check(best, None, .5, direction) == 'advantage lost'
    assert check(best, .5 + direction * .0001, .5, direction) == 'advantage retained'
    assert check(.5, .5, .5, direction) == 'no original advantage'
    assert check(best, .5, None, direction) == 'unknown'


def test_budget_loss_can_leave_overall_advantage_intact(grid):
    def score(b, name, value):
        return rs.Score('svm', b, (name, 'power_2', 'svm', None), value, (value,), 1.)
    source = rs.Search({'metric': 'rmse'}, [score(10, 'deeplift', .5),
                                           score(25, 'deeplift', .4),
                                           score(25, 'treeshap', .6)], 0)
    full = rs.Search(source.identity, source.scores + [score(10, 'treeshap', .45)], 0)
    result = next(replay.compare(source, full, dict(grid, budgets=[10, 25]), ['svm'],
                                 {'svm': .48}, [0]))
    assert result['drop'] == 0 and result['worst_drop'] == pytest.approx(.05)
    assert result['against_single'] == 'advantage retained'
    assert result['budgets_losing_advantage'] == 1
    assert result['worst_budget'] == 10


def test_missing_incomplete_and_changed_clean_results(tmp_path,grid):
    from experiments.reduction_record import reduced_record, RULE, _prepare
    import sqlite3
    req = dict(rule=RULE,cache=str(tmp_path),datasets=['logd'],n=5,folds=list(range(5)))
    with pytest.raises(ValueError,match='all standard'):
        reduced_record('logd',dict(req,folds=[0]))
    for i in range(4):
        store(tmp_path,i)
    with pytest.raises(FileNotFoundError):
        reduced_record('logd',req)
    store(tmp_path,4,incomplete=True)
    with pytest.raises(ValueError,match='every registered model'):
        reduced_record('logd',req)
    assert not (tmp_path/'reduced_search').exists()
    path = store(tmp_path,4)
    rec = reduced_record('logd',req)
    _prepare.cache_clear()
    assert reduced_record('logd',req)['id']==rec['id']
    with sqlite3.connect(path) as db:
        db.execute("update results set fold_scores_json='[0,0]' where importance_method='deeplift'")
    with pytest.raises(ValueError,match='changed after dispatch'):
        reduced_record('logd',dict(req,records={'logd':rec['id']}))
    assert reduced_record('logd',req)['id']!=rec['id']
    with sqlite3.connect(path) as db:
        db.execute("update results set fold_scores_json='[null,1]' where importance_method='deeplift'")
    with pytest.raises(ValueError,match='incomplete'):
        reduced_record('logd',req)


def test_three_model_source_includes_every_registered_winner(tmp_path,grid):
    from experiments.reduction_record import reduced_record, RULE, standard_grid
    ds = 'chembl_qsar_fxa'
    current = standard_grid(ds)
    assert len(current['models'])==3
    for i in range(2):
        with ResultCache(f'{ds}__ocv2f{i}s42',cache_dir=tmp_path) as db:
            db.upsert_rows([dict(tier='general',objective='predictive',aug_strategy='none',
                                 rep_subset='all',model=model,budget=b,metric='rmse',
                                 n_folds=5,seed=42,importance_method=method,
                                 allocation_method='power_2',internal_evaluator=model,
                                 rep_count=2,score_mean=.5,fold_scores=[.4,.6])
                            for model,method in zip(current['models'],current['importance_methods'])
                            for b in current['budgets']])
    record = reduced_record(ds,dict(rule=RULE,cache=str(tmp_path),datasets=[ds],n=2,folds=[0,1]))
    assert record['lists']['importance_methods']==current['importance_methods']
    assert set(record['planned_per_fold'])==set(current['models'])


def test_actual_dispatch_expands_to_three_when_a_method_is_unseen(tmp_path,grid):
    from experiments.reduction_record import reduced_record, RULE
    from itertools import product
    entries = []
    for m,b,method,alloc,count in product(grid['models'],grid['budgets'],
            grid['importance_methods'][:2], grid['allocation_methods'],grid['rep_counts']):
        # Top three differ in allocation only. Earlier pruning removed a method.
        mean = 1. + grid['allocation_methods'].index(alloc)
        if method!=grid['importance_methods'][0] or count!=2:
            mean += 10.
        entries.append(dict(tier='general',objective='predictive',aug_strategy='none',
                            rep_subset='all',model=m,budget=b,metric='rmse',n_folds=2,
                            seed=42,importance_method=method,allocation_method=alloc,
                            internal_evaluator=m,rep_count=count,score_mean=mean,
                            fold_scores=[mean,mean]))
    for i in range(2):
        with ResultCache(f'logd__ocv2f{i}s42',cache_dir=tmp_path) as db:
            db.upsert_rows(entries)
    request = dict(cache=str(tmp_path),rule=RULE,datasets=['logd'],n=2,folds=[0,1])
    record = reduced_record('logd',request)
    # The winner and the never-observed method survive. The observed runner-up
    # method was absent from all three highest scoring combinations.
    assert record['lists']['importance_methods']==grid['importance_methods'][::2]
    assert record['lists']['allocation_methods']==grid['allocation_methods'][:3]
    assert record['lists']['rep_counts']==[2]
    assert all(size < len(entries)/len(grid['models']) for size in record['planned_per_fold'].values())
