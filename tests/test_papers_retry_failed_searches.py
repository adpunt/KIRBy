"""Use artificial antibody inputs and a private ledger. Never start a fit or contact Slurm."""
from copy import deepcopy
import json

import pytest

from _papers_search_fixture import write_scores, write_views
from experiments.papers import antibody_diagnostic as diag, ledger, plan, search_inputs, search_start
from experiments.papers import retry_failed_searches as retry
from slurm_scripts import papers_tonight as tonight

TASK = 'abcov_kd'
KEY = 'search_f1'
CHECK = 'check_ginkgo_example'


def _step(current):
    return current.stage_of(current.row(TASK), retry.STEP)


def _file(root):
    return root / 'logs' / CHECK / 'check.log'


@pytest.fixture
def example(tmp_path):
    root = tmp_path.resolve() / 'run'
    current = ledger.PapersLedger(root)
    settings = ledger.default_settings(root / 'cache', None)
    settings['open'][retry.STEP] = True
    settings['experiments_search'] = 'pruned'
    settings[search_start.TASKS] = [TASK]
    current.init(plan.build_rows(datasets=[TASK]), settings, pointer=False)
    write_views(settings, TASK)
    write_scores(root, TASK, 'pruned', 1, budgets=[10], distance=False, similarity=False)
    with current.locked():
        reps = current.stage_of(current.row(TASK), 'reps')
        reps['units']['reps']['status'] = 'ok'
        current.close_stage_if_done(TASK, reps)
        units = _step(current)['units']
        for f in range(5):
            units[f'search_f{f}'].update(status='failed', attempts=2, error='No finite score',
                                         job=f'arc:{30 + f}:node:1', seconds=14, rc=1)
        current.close_stage_if_done(TASK, _step(current))
        assert _step(current)['status'] == 'done_with_failures'
    inputs, _ = search_inputs._saved(settings, TASK, 'pruned', 1)
    digest = diag.evidence(root, TASK, 1, units[KEY], inputs)
    log = _file(root)
    log.parent.mkdir(parents=True)
    spec = 'lightgbm/wglobal_power2/deeplift/b=10/ev=rf'
    (root / 'logs' / f'{TASK}__search_pruned__{KEY}.log').write_text(
        f'RuntimeError: Incomplete search at {spec}: No finite score for {spec}\n')
    log.write_text(f'{diag.BEGIN}{diag.TASKS[TASK]}\n'
                   f'{diag.IDENTITY}{TASK} | {diag.attempts(units)}\n'
                   "Outer fold 1 | checked 80 training samples | all inner folds | "
                   "lightgbm ('wglobal_power2', 10, 'deeplift', 'rf')\n"
                   '  Inner fold 0 | 64 training samples | 16 validation samples\n'
                   f'  Check | previous selection | representation count 2 | No finite score for {spec}\n'
                   '  Representation count 2 | highest scoring views | Spearman 0.61\n'
                   '  Current selection | 1/1 fits with finite Spearman\n'
                   f'{diag.RECOVERED}{TASK} | 1 | {digest}\n'
                   f'{diag.TASKS[TASK]} | current fit still fails on outer folds 0, 2, 3, 4\n'
                   f'{diag.FINISH}\n')
    return current


def test_review_only_opens_the_proven_fold_once(example, monkeypatch, capsys):
    current = example
    settings = current.root / ledger.SETTINGS_NAME
    db, path = search_inputs._paths(current.settings(), TASK, 'pruned', 1)
    files = (db, path, settings, _file(current.root))
    before = [p.read_bytes() for p in files]
    before_ledger = current.path.read_bytes()
    failures = deepcopy(_step(current)['units'])
    token = retry.review(current.root, CHECK)
    assert token and current.path.read_bytes() == before_ledger
    with pytest.raises(ValueError, match='Review'):
        retry.review(current.root, CHECK, 'x')
    retry.review(current.root, CHECK, token)
    assert retry.review(current.root, CHECK, token) is None
    current.load()
    work = _step(current)['units'][KEY]
    assert diag.attempts(_step(current)['units']) == diag.attempts(failures)
    assert {k: v for k, v in work.items() if k != diag.REVIEW} == failures[KEY]
    assert not ledger.L_mod.Ledger.unit_runnable(current, work)
    assert current.runnable_units(current.row(TASK), _step(current)) == [KEY]
    for name, original in failures.items():
        if name != KEY:
            assert _step(current)['units'][name] == original
    tonight._counts(current, [], [(current.row(TASK), _step(current), KEY)])
    assert 'reviewed retry ready' in capsys.readouterr().out
    current.worker_device = 'cpu'
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *_: True)
    with current.locked():
        assert current.start_unit(TASK, retry.STEP, KEY, 'arc:61', 'node')
        assert not current.start_unit(TASK, retry.STEP, KEY, 'arc:62', 'node')
        work = _step(current)['units'][KEY]
        assert work['attempts'] == 3 and work['seconds'] is None and diag.REVIEW not in work
        prior, = work['previous_failures']
        assert prior['error'] == 'No finite score' and prior['seconds'] == 14
        assert prior['job'] == 'arc:31:node:1' and prior['attempts'] == 2 and prior[diag.REVIEW]
        current.finish_unit(TASK, retry.STEP, KEY, 'failed', error='A different failure')
        assert not current.unit_runnable(work)
    with pytest.raises(ValueError):
        retry.review(current.root, CHECK, token)
    assert [p.read_bytes() for p in files] == before


@pytest.mark.parametrize('bad', ['identity', 'input', 'truncated', 'unrelated', 'duplicate',
                                  'active', 'linked', 'replaced', 'unconfirmed', 'isolated'])
def test_changed_evidence_cannot_spend_an_attempt(example, bad):
    root = example.root
    log = _file(root)
    token = retry.review(root, CHECK)
    if bad == 'input':
        _, path = search_inputs._paths(example.settings(), TASK, 'pruned', 1)
        path.write_text(json.dumps(dict(json.loads(path.read_text()), labels_sha256='1' * 64)))
    elif bad in ('identity', 'active', 'replaced'):
        with example.locked():
            work = _step(example)['units'][KEY]
            if bad == 'identity':
                work['job'] = 'arc:200:node:1'
            elif bad == 'active':
                work.update(status='running', attempts=1)
            else:
                work['status'] = 'ok'
    elif bad == 'isolated':
        settings = root / ledger.SETTINGS_NAME
        settings.write_text(json.dumps(dict(example.settings(), worker_smoke=True)))
    elif bad == 'linked':
        other = log.rename(log.with_name('original'))
        log.symlink_to(other)
    elif bad == 'duplicate':
        line = next(text for text in log.read_text().splitlines() if text.startswith(diag.RECOVERED))
        log.write_text(log.read_text().replace(line, line + '\n' + line))
    elif bad == 'truncated':
        log.write_text(log.read_text().split(diag.FINISH)[0])
    elif bad == 'unrelated':
        log.write_text(log.read_text().replace(' | 1 | ', ' | 2 | '))
    elif bad == 'unconfirmed':
        log.write_text(f'{diag.BEGIN}{diag.TASKS[TASK]}\n{diag.FINISH}\n')
    before = example.path.read_bytes()
    if bad == 'unconfirmed':
        assert retry.review(root, CHECK, token) is None
    else:
        with pytest.raises(ValueError):
            retry.review(root, CHECK, token)
    assert example.path.read_bytes() == before


@pytest.mark.parametrize('original,replacement', [
    ('No finite score for', 'Unrelated problem'),
    ('No finite score for', 'not one of the 2 representations could be scored'),
    ('No finite score for lightgbm/', 'No finite score for gp/'),
    ('Spearman 0.61', 'Spearman nan'),
    ('1/1 fits with finite Spearman', '1/2 fits with finite Spearman'),
    ('count 2 | highest', 'count 3 | highest'),
])
def test_earlier_report_needs_the_same_error_and_the_paired_score(example, original, replacement):
    path = _file(example.root)
    before = example.path.read_bytes()
    path.write_text(path.read_text().replace(original, replacement))
    assert retry.review(example.root, CHECK) is None
    assert example.path.read_bytes() == before


def test_paused_task_stays_paused_and_changed_input_blocks_claim(example):
    token = retry.review(example.root, CHECK)
    search_start.start(example.root, pause_task=[TASK], apply=True)
    retry.review(example.root, CHECK, token)
    example.load()
    assert not example.runnable_units(example.row(TASK), _step(example))
    search_start.start(example.root, resume_task=[TASK], apply=True)
    assert example.runnable_units(example.row(TASK), _step(example)) == [KEY]
    _, path = search_inputs._paths(example.settings(), TASK, 'pruned', 1)
    path.write_text(json.dumps(dict(json.loads(path.read_text()), groups_sha256='2' * 64)))
    assert not example.runnable_units(example.row(TASK), _step(example))
    assert not example.start_unit(TASK, retry.STEP, KEY, 'arc:41', 'node')
    assert _step(example)['units'][KEY]['attempts'] == 2


def test_reconnect_just_prints_the_preview(example, capsys):
    from slurm_scripts import papers_early_checks

    log = _file(example.root)
    before = example.path.read_bytes()
    papers_early_checks._review_line(example.root, log)
    line = capsys.readouterr().out
    assert f'--check {CHECK}' in line and 'retry_failed_searches.py' in line
    assert '--apply' not in line and example.path.read_bytes() == before
    log.write_text(log.read_text().split(diag.FINISH)[0])
    papers_early_checks._review_line(example.root, log)
    assert capsys.readouterr().out == ''
