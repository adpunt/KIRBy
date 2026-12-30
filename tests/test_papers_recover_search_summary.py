"""Read actual private score files in a synthetic Papers run. No jobs or fits."""
from copy import deepcopy
import sqlite3

import pytest

from _papers_search_fixture import write_scores, write_views
from experiments.orchestrate import runner
from experiments.papers import ledger, plan, pruned_winners, recover_search_summary as recover

TASK = 'cdr_flexibility_h3'
KEY = 'search_f0'


def step(current):
    return current.stage_of(current.row(TASK), recover.STEP)


@pytest.fixture
def example(tmp_path):
    root = tmp_path.resolve() / 'run'
    st = ledger.default_settings(root / 'cache', None)
    st['open'][recover.STEP] = True
    st['experiments_search'] = 'pruned'
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows(datasets=[TASK]), st, pointer=False)
    write_views(st, TASK)
    db = write_scores(root, TASK, 'pruned', 0, winners=True)
    log = runner.log_path(root, TASK, recover.STEP, KEY)
    log.parent.mkdir(exist_ok=True)
    error = recover._error(TASK, KEY)
    log.write_text(f"=== 2026-12-25 01:00:00 /env/bin/python3 -u /repo/tests/experiments/orchestrate/search_unit.py {TASK} --fold 0 --n-folds 5\n"
                   f"{TASK} fold 0: searches stored in 7s; models ['lightgbm', 'xgboost']; failed []\n"
                   + "extra output\n" * 5400 + "Traceback (most recent call last):\n" + error + "\n")
    with current.locked():
        reps = current.stage_of(current.row(TASK), 'reps')
        reps['units']['reps']['status'] = 'ok'
        current.close_stage_if_done(TASK, reps)
        step(current)['units'][KEY].update(status='failed', error=error, attempts=1, rc=0,
                                           ended='2026-12-25 01:00:07', seconds=7,
                                           job='arc:123:host:5', log=str(log))
        step(current)['units']['search_f1'].update(status='failed', attempts=1,
                                                     rc=1, error='No finite score')
    return current, db, log


def test_recovery_preserves_attempts_settings_and_unrelated_failures(example, capsys):
    current, db, log = example
    before = deepcopy(step(current)['units'])
    files = [current.root / ledger.SETTINGS_NAME, log, db, pruned_winners._file(current.root, TASK, 0)]
    same = [p.read_bytes() for p in files]
    original = current.path.read_bytes()
    token = recover.review(current.root, TASK)
    assert 'verified inner AUROC' in capsys.readouterr().out
    assert current.path.read_bytes() == original
    with pytest.raises(ValueError, match='preview'):
        recover.review(current.root, TASK, 'other')
    assert current.path.read_bytes() == original
    recover.review(current.root, TASK, token)
    current.load()
    now = deepcopy(step(current)['units'])
    old = before[KEY]
    assert now[KEY].pop('summary_recovery') == dict(error=old['error'], preview=token)
    assert now[KEY]['status'] == 'ok' and now[KEY]['error'] is None
    old.update(status='ok', error=None)
    assert now == before
    assert [p.read_bytes() for p in files] == same
    again = current.path.read_bytes()
    assert recover.review(current.root, TASK, token) is None
    assert current.path.read_bytes() == again


@pytest.mark.parametrize('case', ['scores', 'new_attempt', 'winner', 'log', 'rc', 'wrong_fold', 'claim', 'short'])
def test_no_recovery_with_incomplete_evidence(example, case):
    current, db, log = example
    if case == 'scores':
        with sqlite3.connect(db) as conn:
            conn.execute('UPDATE results SET score_std=4 WHERE rowid=(SELECT min(rowid) FROM results)')
    elif case == 'new_attempt':
        log.write_text(log.read_text().replace('Traceback', log.read_text().splitlines()[0] + '\nTraceback'))
    elif case == 'winner':
        pruned_winners._file(current.root, TASK, 0).write_text('{}')
    elif case == 'log':
        log.write_text(log.read_text() + 'A later error\n')
    elif case == 'wrong_fold':
        log.write_text(log.read_text().replace('--fold 0', '--fold 1'))
    elif case == 'short':
        log.write_text(log.read_text().replace('extra output\n', ''))
    elif case == 'claim':
        with current.locked():
            current.row(TASK)['claim'] = 'another job'
    else:
        with current.locked():
            step(current)['units'][KEY]['rc'] = 1
    original = current.path.read_bytes()
    with pytest.raises(ValueError):
        recover.review(current.root, TASK)
    assert current.path.read_bytes() == original


def test_four_attempts_preserve_a_correct_fold_and_close_the_task(example, capsys):
    current, _, first = example
    root = current.root
    sizes = [68585, 72744, 63445, 68036, 72666]
    data = first.read_text()
    with current.locked():
        units = step(current)['units']
        for fold, distance in enumerate(sizes):
            key = f'search_f{fold}'
            log = runner.log_path(root, TASK, recover.STEP, key)
            if fold:
                write_scores(root, TASK, 'pruned', fold, winners=True)
            header, summary, _ = data.split('\n', 2)
            summary = summary.replace('fold 0', f'fold {fold}') + '\n'
            text = header.replace('--fold 0', f'--fold {fold}') + '\n' + summary
            text += 'x' * (distance - len(summary) - 1) + '\n'
            work = units[key]
            work.update(deepcopy(units[KEY]), log=str(log))
            if fold == 2:
                work.update(status='ok', error=None)
                control = deepcopy(work)
            else:
                work['error'] = recover._error(TASK, key)
                text += 'Traceback (most recent call last):\n' + work['error'] + '\n'
            log.write_text(text)
    token = recover.review(root, TASK)
    printed = capsys.readouterr().out
    assert '4 verified folds' in printed
    assert str(sizes[2]) not in printed
    assert all(f'summary {d} bytes' in printed for i, d in enumerate(sizes) if i != 2)
    recover.review(root, TASK, token)
    current.load()
    assert step(current)['status'] == 'done'
    assert step(current)['seconds'] == 35
    assert step(current)['units']['search_f2'] == control
    assert all(w['status'] == 'ok' and w['attempts'] == 1 for w in step(current)['units'].values())


def test_recheck_changes_under_lock(example, monkeypatch):
    current, db, log = example
    token = recover.review(current.root, TASK)
    original = current.path.read_bytes()
    real = recover._verify

    def replace_log(*args):
        real(*args)
        log.write_text('new attempt\n')

    monkeypatch.setattr(recover, '_verify', replace_log)
    with pytest.raises(ValueError, match='changed during verification'):
        recover.review(current.root, TASK, token)
    assert current.path.read_bytes() == original


@pytest.fixture
def mixed_code(tmp_path):
    task = 'herg_ki'
    root = tmp_path.resolve() / 'papers'
    cfg = ledger.default_settings(root / 'cache', None)
    cfg['open'][recover.STEP] = True
    cfg['experiments_search'] = 'pruned'
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows(datasets=[task]), cfg, pointer=False)
    write_views(cfg, task)
    db = write_scores(root, task, 'pruned', 3, winners=False)
    log = runner.log_path(root, task, recover.STEP, 'search_f3')
    log.parent.mkdir(exist_ok=True)
    log.write_text(
        "=== 2026-12-26 03:30:00 /env/python -u /repo/tests/experiments/orchestrate/search_unit.py "
        "herg_ki --fold 3 --n-folds 5\n"
        "herg_ki fold 3: searches stored in 29962s; models ['dnn', 'svm']; failed []\n"
        "  a warning about a feature budget\nTraceback (most recent call last):\n"
        '  File "/repo/tests/experiments/orchestrate/search_unit.py", line 217, in main\n'
        '  File "/repo/tests/experiments/papers/pruned_winners.py", line 250, in save\n'
        '    pruning = audit.pruning_revisions(db, task, method)\n' + recover.WINNER_ERROR + '\n')
    with current.locked():
        row = current.row(task)
        reps = current.stage_of(row, 'reps')
        reps['units']['reps']['status'] = 'ok'
        current.close_stage_if_done(task, reps)
        units = current.stage_of(row, recover.STEP)['units']
        units['search_f3'].update(status='failed', error='A feature budget warning', attempts=1, rc=1,
                                  ended='2026-12-26 11:49:30', seconds=29970,
                                  job='arc:14381211:host:5', log=str(log))
    return current, db, log, pruned_winners._file(root, task, 3)


def test_missing_winner_preserves_scores_attempts_and_other_searches(mixed_code, capsys):
    current, db, log, path = mixed_code
    original = current.path.read_bytes()
    cfg = current.settings(False)
    before = deepcopy(current.stage_of(current.row('herg_ki'), recover.STEP)['units'])
    files = (db, log, current.root / ledger.SETTINGS_NAME)
    saved = [p.read_bytes() for p in files]
    token = recover.missing_winner(current.root, 'herg_ki', 3)
    assert not path.exists() and current.path.read_bytes() == original
    assert 'verified inner rmse' in capsys.readouterr().out
    with pytest.raises(ValueError, match='preview'):
        recover.missing_winner(current.root, 'herg_ki', 3, 'other')
    assert not path.exists() and current.path.read_bytes() == original
    recover.main(['--run', str(current.root), '--dataset', 'herg_ki', '--missing-winner', '3',
                  '--apply', token])
    assert path.is_file() and path.stat().st_nlink == 1
    current.load()
    result = pruned_winners.load(current.root, cfg, 'herg_ki', 3, method='none', verify=True)
    assert set(result['models']) == {'dnn', 'svm'}
    recover.worker.verify_search(current.root, 'herg_ki', recover.STEP, 'search_f3', log)
    after = deepcopy(current.stage_of(current.row('herg_ki'), recover.STEP)['units'])
    prior = before['search_f3']
    assert after['search_f3'].pop('summary_recovery') == dict(error=prior['error'],
                                                             cause=recover.WINNER_ERROR, preview=token)
    prior.update(status='ok', error=None)
    assert after == before and [p.read_bytes() for p in files] == saved


def test_preview_can_run_during_another_fold_but_apply_must_wait(mixed_code):
    current, db, log, path = mixed_code
    with current.locked():
        current.stage_of(current.row('herg_ki'), recover.STEP)['units']['search_f4']['status'] = 'running'
    token = recover.missing_winner(current.root, 'herg_ki', 3)
    with pytest.raises(ValueError, match='active claim'):
        recover.missing_winner(current.root, 'herg_ki', 3, token)
    assert not path.exists()


@pytest.mark.parametrize('case', ['existing', 'incomplete', 'scored', 'attempt', 'old_trace',
                                  'wrong_fold', 'wrong_function', 'wrong_models', 'later_error', 'inputs'])
def test_missing_report_requires_matching_evidence(mixed_code, case):
    current, db, log, path = mixed_code
    if case == 'existing':
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'keep')
    elif case in ('incomplete', 'scored'):
        with sqlite3.connect(db) as conn:
            if case == 'incomplete':
                conn.execute("DELETE FROM results WHERE model='knn'")
            else:
                conn.execute("UPDATE results SET score_mean=0.25 WHERE model='dnn'")
    elif case == 'inputs':
        _, inputs = recover.search_inputs._paths(current.settings(False), 'herg_ki', 'pruned', 3)
        inputs.write_text(inputs.read_text().replace('labels_sha256', 'old_labels_sha256'))
    else:
        old = log.read_text()
        header = old.splitlines()[0]
        log.write_text({
            'attempt': old + header + '\n' + recover.WINNER_ERROR + '\n',
            'old_trace': old + header + '\n' + old.splitlines()[1] + '\n',
            'wrong_fold': old.replace('--fold 3', '--fold 4'),
            'wrong_function': old.replace('in save', 'in record'),
            'wrong_models': old.replace("'dnn', 'svm'", "'svm'"),
            'later_error': old + 'ValueError: something else\n',
        }[case])
    before = current.path.read_bytes()
    with pytest.raises((ValueError, OSError)):
        recover.missing_winner(current.root, 'herg_ki', 3)
    assert current.path.read_bytes() == before
    assert path.read_bytes() == b'keep' if case == 'existing' else not path.exists()


def test_another_writer_cannot_be_overwritten(mixed_code, monkeypatch):
    current, db, log, path = mixed_code
    token = recover.missing_winner(current.root, 'herg_ki', 3)
    before = current.path.read_bytes()
    real = pruned_winners._publish

    def moved(*args, **kwargs):
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'keep')
        real(*args, **kwargs)

    monkeypatch.setattr(pruned_winners, '_publish', moved)
    with pytest.raises(FileExistsError):
        recover.missing_winner(current.root, 'herg_ki', 3, token)
    assert path.read_bytes() == b'keep' and current.path.read_bytes() == before
