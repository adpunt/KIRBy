"""Exercise the December score reader with the worker's actual SQLite files."""
import csv
import json

import pytest

from _papers_search_fixture import write_scores
from experiments.papers import ledger, main_augmentation as aug, plan
from slurm_scripts import papers_saved_scores as reader


@pytest.fixture
def run(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    cfg = ledger.default_settings(tmp_path / 'cache', None)
    cfg['experiments_search'] = 'pruned'
    cfg['searches']['pruned']['augmentation'] = list(aug.METHODS)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    current = ledger.PapersLedger(root)
    tasks = ['logd', 'ddg_combined', 'abagym_EGFR']
    state = dict(kind='papers', root=str(root), rows={t: plan.build_row(t, settings=cfg) for t in tasks})

    def store(task='logd', method='none', fold=0, score=0.2, width=8, seconds=1.5, ended='2026-12-30T22:01:41'):
        path = write_scores(root, task, 'pruned', fold, method=method, winners=True, n_features=width,
                            time_seconds=seconds, score_mean=score, fold_scores=[score] * 5)
        work = current.stage_of(state['rows'][task], 'search_pruned')['units'][aug.key(fold, method)]
        work.update(status='ok', seconds=90., attempts=2, ended=ended)
        current.path.write_text(json.dumps(state))
        return path

    return current, store


def test_verified_methods_not_combined_across_folds(run, tmp_path, capsys):
    current, store = run
    store(ended='2026-12-29T08:00:00')
    store(method='capped', score=0.15)
    store(method='uncapped', fold=1, width=25)
    store('abagym_EGFR')
    original = {f: f.stat().st_mtime_ns for f in tmp_path.rglob('*') if f.is_file()}
    target = tmp_path / 'evidence'
    target.mkdir()
    assert reader.report(current, target) == 0
    message = capsys.readouterr().out
    assert '4 of 4 recorded searches verified' in message and '1 fold with all' in message
    assert 'logd fold 0 | original' not in message and 'logd fold 0 | capped' in message
    assert 'best across all methods' not in message
    data = json.loads((target / 'scores.json').read_text())
    assert data['compared'][0]['task'] == 'abagym_EGFR'
    assert len(data['checked']) == 4
    with (target / 'budget_times.tsv').open() as tsv:
        table = list(csv.DictReader(tsv, delimiter='\t'))
    assert {r['method'] for r in table} == {'original', 'capped', 'uncapped'}
    assert any(r['method'] == 'uncapped' and r['min_features'] == '25' and r['budget'] == '10' for r in table)
    times = (target / 'model_times.txt').read_text()
    assert times.count('Budget times |') == 3 and 'Budget times | uncapped Pruned' in times
    assert '2/2 pairs timed | seconds 3.00 to 3.00' in times
    assert all(f.stat().st_mtime_ns == mtime for f, mtime in original.items())


@pytest.mark.parametrize('task,expected', [('logd', ['capped', 'uncapped']), ('ddg_combined', ['original'])])
def test_method_ties_and_score_direction(run, task, expected):
    current, store = run
    for method in ('none', 'capped', 'uncapped'):
        store(task, method, score=0.3 if method == 'none' else 0.2)
    data, costs = reader.read(current)
    assert data['errors'] == [] and len(data['checked']) == 3
    result, = data['compared']
    assert result['winning_methods'] == expected
    assert result['at_2000'] == 'tied'
    assert all(row['latest_attempt_seconds'] == 90. for row in costs)
    assert {row['timed_pairs'] for row in costs if row['budget'] == 2000} == {2}
    assert {row['current_seconds'] for row in costs if row['budget'] == 2000} == {3.}


def test_missing_feature_records_leave_the_verified_scores_intact(run, tmp_path, capsys):
    current, store = run
    for method, score in (('none', .3), ('capped', .2), ('uncapped', .1)):
        store(method=method, score=score)
    assert reader.report(current, tmp_path, features=True) == 0
    output = capsys.readouterr().out
    assert 'Pruned | logd fold 0 | original 0.3 | capped 0.2 | uncapped 0.1' in output
    assert output.count('no complete feature counts') == 2
    assert 'added features in 0' not in output
    data = json.loads((tmp_path / 'scores.json').read_text())
    assert data['compared'][0]['winning_methods'] == ['uncapped']
    details = [w for r in data['checked'] for w in r.get('winning_features', ())]
    assert details and all('unavailable' in w and 'inner_folds' not in w for w in details)


def test_wrong_search_or_invalid_width_cannot_supply_a_comparison(run):
    current, store = run
    store()
    store(method='uncapped', width=15, seconds=None)
    store(method='capped', width=15)
    data, costs = reader.read(current)
    assert len(data['errors']) == 1 and 'capped' in data['errors'][0]
    assert not data['compared'] and len(data['checked']) == 2
    assert all(t['timed_pairs'] == 0 and t['current_seconds'] is None
               for t in costs if t['method'] == 'uncapped')


def test_failed_verification_does_not_hide_independent_folds(run, tmp_path, capsys):
    current, store = run
    file = store()
    store(fold=1)
    file.write_bytes(b'incomplete')
    assert reader.report(current, tmp_path) == 1
    message = capsys.readouterr().out
    assert '1 of 2 recorded searches verified' in message and 'Check saved result | logd fold 0' in message
    data = json.loads((tmp_path / 'scores.json').read_text())
    assert [item['fold'] for item in data['checked']] == [1]


@pytest.mark.parametrize('change', ['settings', 'attempt', 'database', 'finish'])
def test_read_while_jobs_advance(run, tmp_path, monkeypatch, change):
    current, store = run
    path = store()
    real = reader._check

    def concurrent(*args):
        result = real(*args)
        if change == 'settings':
            cfg = current.settings()
            cfg['open']['search_pruned'] = not cfg['open']['search_pruned']
            (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
        elif change == 'attempt':
            state = json.loads(current.path.read_text())
            current.stage_of(state['rows']['logd'], 'search_pruned')['units']['search_f0']['attempts'] += 1
            current.path.write_text(json.dumps(state))
        elif change == 'database':
            path.write_bytes(b'changed')
        else:
            store(fold=1)
        return result

    monkeypatch.setattr(reader, '_check', concurrent)
    if change == 'finish':
        result, _ = reader.read(current)
        assert result['new_finishes'] == 1 and len(result['checked']) == 1
    else:
        with pytest.raises(ValueError, match='changed'):
            reader.report(current, tmp_path)
        assert not (tmp_path / 'scores.json').exists() and not (tmp_path / 'budget_times.tsv').exists()
