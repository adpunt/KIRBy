"""Synthetic f44 results. No datasets or fitting."""
from itertools import product
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'experiments' / 'framework'))
import f44_analyse as analysis


@pytest.fixture
def run(tmp_path):
    settings = dict(dataset='synthetic', input_kind='per_series', n_outer_folds=2,
                    allocation_methods=['fake'], internal_evaluators=['fake'],
                    views=['a', 'b'], methods=['m@net', 'n'], models=['x', 'y'], budgets=[2, 3])
    manifest = dict(settings=settings, run_id='example', lower_is_better=True, metric='rmse')
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    for fold in range(2):
        folder = tmp_path / f'fold_{fold}'
        folder.mkdir()
        for i, method in enumerate(settings['methods']):
            scores = []
            for model, budget in product(settings['models'], settings['budgets']):
                single = (10 if model == 'x' else 20) + fold
                scores.append(dict(model=model, budget=budget, features=budget,
                                   hybrid=single - budget + i + fold, best_single_score=single,
                                   best_single_view=settings['views'][fold],
                                   internal_evaluator='fake', allocation_method='fake'))
            result = dict(status='ok', method=method, run_id='example', fold=fold,
                          seconds=5 + fold, importance_seconds=2, scores=scores,
                          importance={'a': [0, 0, 1, 2] if i else [0, 2, 1, 0], 'b': [1, 1, 1]})
            if i == 0:
                result['network_seconds'] = 1
            (folder / f'{method}.json').write_text(json.dumps(result))
    return tmp_path


def test_scores_and_times(run):
    report = analysis.report(run)
    assert report['issues'] == []
    assert report['metric'] == 'rmse'
    by_key = {(p['method'], p['model'], p['budget']): p for p in report['performance']}
    assert len(by_key) == 8
    p = by_key['m@net', 'x', 2]
    assert [s['best_single_view'] for s in p['per_fold']] == ['a', 'b']
    assert [s['hybrid'] for s in p['per_fold']] == [8, 10]
    assert [s['difference'] for s in p['per_fold']] == [2, 1]
    assert p['mean_difference'] == 1.5
    assert by_key['n', 'y', 3]['mean_best_single_score'] == 20.5
    assert by_key['m@net', 'y', 3]['mean_difference'] == 2.5
    a, b = report['timings']
    assert a['seconds'] == 11
    assert a['importance_seconds'] == 4
    assert a['network_seconds'] == 2
    assert b['network_seconds'] is None


def test_cli_higher_better(run, capsys, monkeypatch):
    path = run / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest.update(metric='accuracy', lower_is_better=False)
    manifest['settings']['input_kind'] = 'per_time_step'
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, 'argv', ['f44_analyse.py', '--run', str(run)])
    analysis.main()
    report = json.loads(capsys.readouterr().out)
    assert report['input_kind'] == 'per_time_step'
    assert report['performance'][0]['mean_difference'] == -1.5


def test_agreement_with_tied_zeros_and_constant_features(run):
    a, b = analysis.report(run)['agreement']
    assert a['view'] == 'a'
    assert a['per_fold'][0]['all_features']['features'] == 4
    assert a['per_fold'][0]['nonzero_union']['features'] == 3
    assert a['nonzero_union']['mean_spearman'] == pytest.approx(-1)
    assert a['all_features']['mean_spearman'] == pytest.approx(-7 / 18)
    assert b['all_features']['defined_folds'] == 0
    assert b['all_features']['mean_spearman'] is None
    assert b['per_fold'][0]['all_features']['reason'] == 'Constant feature scores'


def test_missing_failed_timeout_and_corrupt_results(run):
    (run / 'fold_0/n.json').unlink()
    (run / 'fold_1/n.json').write_text('{')
    for fold, status in enumerate(['timeout', 'failed']):
        path = run / f'fold_{fold}/m@net.json'
        path.write_text(json.dumps(dict(json.loads(path.read_text()), status=status, error='test')))
    report = analysis.report(run)
    assert {i['status'] for i in report['issues']} == {'missing', 'invalid', 'timeout', 'failed'}
    assert all(p['paired_folds'] == 0 and p['mean_difference'] is None
               for p in report['performance'])
    assert all(t['seconds'] is None for t in report['timings'])
    assert all(a['per_fold'] == [] for a in report['agreement'])


@pytest.mark.parametrize('key,value', [('run_id', 'old'), ('fold', 1), ('method', 'z'),
                                       ('scores', []), ('seconds', -1), ('importance', {})])
def test_wrong_identity_or_partial_results(run, key, value):
    path = run / 'fold_0/m@net.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), key: value}))
    report = analysis.report(run)
    assert len(report['issues']) == 1
    assert report['issues'][0]['status'] == 'invalid'
    assert report['performance'][0]['paired_folds'] == 1
    assert report['timings'][0]['seconds'] == 6
    assert report['agreement'][0]['nonzero_union']['defined_folds'] == 1


@pytest.mark.parametrize('key,value', [('features', True), ('features', 3),
                                       ('internal_evaluator', 'other'), ('allocation_method', 'other')])
def test_unrequested_settings_are_never_scored(run, key, value):
    path = run / 'fold_0/n.json'
    data = json.loads(path.read_text())
    data['scores'][0][key] = value
    path.write_text(json.dumps(data))
    report = analysis.report(run)
    assert [issue['status'] for issue in report['issues']] == ['invalid']
    assert report['timings'][1]['completed_folds'] == 1


@pytest.mark.parametrize('key,value', [('best_single_score', 9), ('best_single_view', 'b')])
def test_mismatched_targets_and_feature_counts(run, key, value):
    path = run / 'fold_0/n.json'
    result = json.loads(path.read_text())
    result['scores'][0][key] = value
    result['importance']['a'] = [1, 2, 3]
    path.write_text(json.dumps(result))
    report = analysis.report(run)
    assert {i['status'] for i in report['issues']} == {'unpaired', 'unmatched'}
    for p in report['performance']:
        if (p['model'], p['budget']) == ('x', 2):
            assert p['paired_folds'] == 1
            assert p['per_fold'][0]['difference'] is None
        else:
            assert p['paired_folds'] == 2
    assert report['agreement'][0]['per_fold'][0]['feature_counts'] == [4, 3]
