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
