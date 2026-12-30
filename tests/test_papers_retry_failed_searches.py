"""Use artificial antibody inputs and a private ledger. Never start a fit or contact Slurm."""
from copy import deepcopy
from io import BytesIO
import json

import pytest

from _papers_search_fixture import write_scores, write_views
from experiments.papers import antibody_diagnostic as diag, ledger, plan, search_inputs, search_start
from experiments.papers import retry_failed_searches as retry
from slurm_scripts import papers_install, papers_tonight as tonight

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
    fits = []
    for i in range(5):
        fits.append(f'  Inner fold {i} | 64 training samples | 16 validation samples')
        for count in (2, 3, 5, 'all'):
            if not i and count == 2:
                fits.extend([f'  Check | previous selection | representation count 2 | No finite score for {spec}',
                             '  Representation count 2 | highest scoring views | Spearman 0.61',
                             '  Representation count 2 | only the earlier selection failed on inner fold 0.'])
            elif not i and count == 3:
                fits.extend(['  Representation count 3 | previous selection | Spearman 0.45',
                             '  Representation count 3 | highest scoring views | Spearman 0.56'])
            else:
                fits.append(f'  Representation count {count} | same views | Spearman 0.52')
    report = '\n'.join(fits)
    log.write_text(f'{diag.BEGIN}{diag.TASKS[TASK]}\n'
                   f'{diag.IDENTITY}{TASK} | {diag.attempts(units)}\n'
                   "Outer fold 1 | checked 80 training samples | all inner folds | "
                   "lightgbm ('wglobal_power2', 10, 'deeplift', 'rf')\n"
                   f'{report}\n'
                   '  Current selection | 20/20 fits with finite Spearman\n'
                   f'{diag.RECOVERED}{TASK} | 1 | {digest}\n'
                   f'{diag.TASKS[TASK]} | current fit still fails on outer folds 0, 2, 3, 4\n'
                   f'{diag.FINISH}\n')
    return current


@pytest.fixture
def matching_worker(monkeypatch):
    locks = []

    def protect(repo):
        locks.append(BytesIO())
        return locks[-1]

    def jobs(*, strict):
        assert strict
        return []

    monkeypatch.setattr(papers_install, 'protect_worker', protect)
    monkeypatch.setattr(papers_install, 'head', lambda *_: '1' * 40)
    monkeypatch.setattr(papers_install, 'verify', lambda *_: 9)
    monkeypatch.setattr(tonight.queue, 'my_jobs', jobs)
    monkeypatch.setattr(tonight.job_status, '_checked_claims', lambda state: [])
    monkeypatch.setattr(tonight, '_worker_code', lambda *args: True)
    return locks


def test_review_only_opens_the_proven_fold_once(example, monkeypatch, capsys, matching_worker):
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
    assert len(matching_worker) == 1 and matching_worker[0].closed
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
                                  'active', 'linked', 'replaced', 'unconfirmed', 'isolated',
                                  'new_checkpoints', 'later_allocation', 'changed_scores'])
def test_changed_evidence_cannot_spend_an_attempt(example, bad):
    root = example.root
    log = _file(root)
    token = retry.review(root, CHECK)
    if bad == 'input':
        _, path = search_inputs._paths(example.settings(), TASK, 'pruned', 1)
        path.write_text(json.dumps(dict(json.loads(path.read_text()), labels_sha256='1' * 64)))
    elif bad in ('new_checkpoints', 'later_allocation', 'changed_scores'):
        from experiments.papers import audit
        from experiments.reduced_search import clean_tier
        db, _ = search_inputs._paths(example.settings(), TASK, 'pruned', 1)
        inputs, _ = search_inputs._saved(example.settings(), TASK, 'pruned', 1)
        if bad == 'new_checkpoints':
            report = audit._pruning_path(db, clean_tier(TASK), inputs['condition'])
            report.with_name(report.name.removesuffix('.pruning.json') + '.ckpt.pkl').write_bytes(b'new')
        if bad == 'later_allocation':
            folder = db.parent.parent / 'fold_scores' / db.stem
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'alloc__f0__rf__earlier.pkl').write_bytes(b'changed')
        if bad == 'changed_scores':
            db.write_bytes(db.read_bytes() + b'changed')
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
    ('20/20 fits with finite Spearman', '19/20 fits with finite Spearman'),
    ('20/20 fits with finite Spearman', '19/19 fits with finite Spearman'),
    ('count 3 | previous selection', 'count 5 | previous selection'),
    ('count 3 | highest scoring views', 'count 3 | same views'),
    ('count 5 | same views', 'count 9 | same views'),
    ('count all | same views', 'count 3 | same views'),
    ('same views | Spearman 0.52', 'same views | Spearman nan'),
    ('  Representation count 5 | same views | Spearman 0.52\n', ''),
    ('  Representation count 3 | previous selection | Spearman 0.45\n', ''),
    ('  Inner fold 4 |', '  Inner fold 5 |'),
    ('count 2 | highest', 'count 3 | highest'),
])
def test_earlier_report_needs_the_same_error_and_the_paired_score(example, original, replacement):
    path = _file(example.root)
    before = example.path.read_bytes()
    path.write_text(path.read_text().replace(original, replacement))
    assert retry.review(example.root, CHECK) is None
    assert example.path.read_bytes() == before


def test_one_good_result_cannot_release_a_whole_search(example):
    log = _file(example.root)
    text = log.read_text()
    start = text.index('  Representation count 3 |')
    end = text.index('  Current selection |')
    log.write_text((text[:start] + text[end:]).replace('20/20', '1/1'))
    assert retry.review(example.root, CHECK) is None


@pytest.mark.parametrize('inner,ok', [(1, False), (2, True), (3, False), (5, False)])
def test_require_exact_folds_used_for_pruning(example, inner, ok):
    log = _file(example.root)
    text = log.read_text().replace('all inner folds', 'pruning folds')
    if inner != 5:
        text = text[:text.index(f'  Inner fold {inner} |')] + text[text.index('  Current selection |'):]
    log.write_text(text.replace('20/20', f'{4 * inner}/{4 * inner}'))
    spec = 'lightgbm/wglobal_power2/deeplift/b=10/ev=rf'
    (example.root / 'logs' / f'{TASK}__search_pruned__{KEY}.log').write_text(
        f'!! fold-0 eval FAILED [{spec}]: ValueError: No finite score for {spec}\n')
    assert bool(retry.review(example.root, CHECK)) == ok


def test_paused_task_stays_paused_and_changed_input_blocks_claim(example, matching_worker):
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
    script = papers_early_checks.papers_first_checks.PAPERS / 'retry_failed_searches.py'
    assert f'--check {CHECK}' in line and str(script) in line
    assert f'PYTHONPATH={script.parents[3] / "src"}' in line
    assert '--apply' not in line and example.path.read_bytes() == before
    log.write_text(log.read_text().split(diag.FINISH)[0])
    papers_early_checks._review_line(example.root, log)
    assert capsys.readouterr().out == ''



def constant_example(current, *, counts=(2,), badfold=3):
    path = _file(current.root)
    report = path.read_text()
    initial = report[:report.index('  Inner fold 0 |')]
    original = report.split(diag.RECOVERED)[1]
    digest = original.splitlines()[0].split(' | ')[-1]
    parts = []
    for i in range(5):
        parts.append(f'  Inner fold {i} | 64 training samples | 16 validation samples | '
                     '11 distinct validation labels')
        for count in (2, 3, 5, 'all'):
            if count in counts and i == badfold:
                parts.append(
                    f'{diag.UNDEFINED}{count} | No finite score for '
                    f'lightgbm/wglobal_power2/deeplift/b=10/ev=rf | {TASK}__ocv5f1s42 inner fold {i} | '
                    f'representation count {count} | spearman | 11 distinct finite labels '
                    '(16 of 16 finite), 1 distinct finite predictions (16 of 16 finite), '
                    '0 LightGBM splits using 0 of 10 features')
            else:
                parts.append(f'  Representation count {count} | same views | Spearman -0.32')
    parts.append(f'  Current selection | {20 - len(counts)}/20 fits with finite Spearman | '
                 f'{len(counts)} with constant predictions')
    parts.extend([f'{diag.CONSTANTS}{TASK} | 1 | {diag.CONSTANT_VERSION}{digest}',
                  f'{diag.TASKS[TASK]} | checked 5 of 5 failed outer folds', diag.FINISH])
    path.write_text(initial + '\n'.join(parts) + '\n')
    return path


def test_finished_check_can_preview_abcov_when_acsins_cannot_allocate(example, capsys):
    from slurm_scripts import papers_early_checks as early

    log = constant_example(example)
    unfinished = (f'{diag.BEGIN}Ginkgo AC-SINS\n'
                  'Outer fold 0 | checked 189 training samples | pruning folds\n'
                  'Cannot check outer fold 0 | No usable gp allocation scores on pruning fold 0\n'
                  'Ginkgo AC-SINS | checked 1 of 5 failed outer folds\n'
                  'Ginkgo AC-SINS | incomplete check on outer folds 0, 1, 2, 4\n')
    log.write_text(unfinished + log.read_text())
    before = (example.path.read_bytes(), log.read_bytes())
    assert set(retry._proofs(example.root, CHECK)) == {(TASK, "1")}
    early.progress(example.root, example.settings())
    text = capsys.readouterr().out
    assert 'incomplete diagnostic' in text
    assert 'Cannot check outer fold 0' in text
    assert f'--check {CHECK}' in text and '--apply' not in text
    assert 'AbCoV KD | outer fold 1' in text
    assert (example.path.read_bytes(), log.read_bytes()) == before
    log.write_text(log.read_text().split(diag.FINISH)[0])
    early.progress(example.root, example.settings())
    assert '--check' not in capsys.readouterr().out


def test_constant_retry_needs_a_review_and_does_not_release_other_folds(example, capsys, matching_worker):
    current = example
    report = constant_example(current, counts=(2, 3))
    lines, ok = diag.read(report.read_text().splitlines())
    assert ok and any('2 fits | constant predictions, no LightGBM splits' in line for line in lines)
    before = current.path.read_bytes()
    token = retry.review(current.root, CHECK)
    assert token and current.path.read_bytes() == before
    text = capsys.readouterr().out
    assert 'constant predictions confirmed' in text and 'changed fit had finite' not in text
    retry.review(current.root, CHECK, token)
    current.load()
    work = _step(current)['units'][KEY]
    assert work[diag.REVIEW].startswith(diag.CONSTANT_VERSION)
    assert work['attempts'] == 2 and work['status'] == 'failed'
    assert retry.approved(work) and current.runnable_units(current.row(TASK), _step(current)) == [KEY]
    assert not ledger.L_mod.Ledger.unit_runnable(current, work)
    assert not retry.approved(dict(work, **{diag.REVIEW: 'other-' + work[diag.REVIEW]}))
    work['error'] = 'different'
    assert retry.hold(current.root, current.settings(), TASK, retry.STEP, KEY, work)
    assert not current.runnable_units(current.row(TASK), _step(current))


@pytest.mark.parametrize(('old', 'new'), [
    ('inner fold 3', 'inner fold 2'),
    ('s42 inner fold', 's123 inner fold'),
    ('16 of 16 finite), 1', '15 of 16 finite), 1'),
    ('11 distinct finite labels', '10 distinct finite labels'),
    ('1 distinct finite predictions', '2 distinct finite predictions'),
    ('1 distinct finite predictions (16', '1 distinct finite predictions (15'),
    ('  Undefined Spearman |', '  Check |'),
    ('  Undefined Spearman |', '  Ignored fit |'),
    ('Undefined Spearman | same views', 'Undefined Spearman | highest scoring views'),
    ('representation count 2 | spearman', 'representation count 3 | spearman'),
    ('  Inner fold 3 |', '  Inner fold 4 |'),
    ('19/20 fits', '20/20 fits'),
    ('1 with constant predictions', '2 with constant predictions'),
    ('  Representation count 3 | same views', '  Representation count 2 | same views'),
    ('64 training samples', '65 training samples'),
    ('11 distinct validation labels', '1 distinct validation labels'),
    ('Spearman -0.32', 'Spearman nan'),
    ('b=10/ev=rf', 'b=100/ev=rf'),
])
def test_constant_retry_requires_complete_matching_evidence(example, old, new):
    path = constant_example(example)
    report = path.read_text()
    assert old in report
    path.write_text(report.replace(old, new, 1))
    before = example.path.read_bytes()
    assert retry.review(example.root, CHECK) is None
    assert example.path.read_bytes() == before


def test_no_reinterpretation_of_an_earlier_check(example):
    path = constant_example(example)
    report = path.read_text()
    for old, new in [(diag.CONSTANTS, diag.RECOVERED), (diag.CONSTANT_VERSION, '')]:
        path.write_text(report.replace(old, new))
        with pytest.raises(ValueError, match='kind of failure'):
            retry.review(example.root, CHECK)
    constant_example_from_original = report.replace(diag.UNDEFINED, '  Check | same views | representation count ')
    path.write_text(constant_example_from_original.replace(diag.CONSTANTS + TASK, 'Review later | ' + TASK))
    assert retry.review(example.root, CHECK) is None


def test_constant_report_has_no_finite_alternative(example):
    constant_example(example, counts=(2, 3, 5, 'all'))
    assert retry.review(example.root, CHECK) is None


def ang2_failure(root, *, attempts=2):
    from experiments.papers import check_ginkgo as check
    task, key = 'abagym_Ang2', 'search_f4'
    current = ledger.PapersLedger(root)
    settings = ledger.default_settings(root / 'cache', None)
    settings['open'][retry.STEP] = True
    settings['experiments_search'] = 'pruned'
    settings[search_start.TASKS] = [task]
    current.init(plan.build_rows(datasets=[task]), settings, pointer=False)
    write_views(settings, task)
    write_scores(root, task, 'pruned', 4, budgets=[10], distance=False, similarity=False)
    with current.locked():
        reps = current.stage_of(current.row(task), 'reps')
        reps['units']['reps']['status'] = 'ok'
        current.close_stage_if_done(task, reps)
        step = current.stage_of(current.row(task), retry.STEP)
        units = step['units']
        for f in range(4):
            units[f'search_f{f}']['status'] = 'ok'
        units[key].update(status='failed', attempts=attempts, error='No finite score',
                          job='arc:47:node:1', seconds=12, rc=1)
        current.close_stage_if_done(task, step)
    inputs, _ = search_inputs._saved(settings, task, 'pruned', 4)
    log = _file(root)
    log.parent.mkdir(parents=True)
    spec = 'gp/performance_weighted/deeplift/b=10/ev=gp'
    source = root / 'logs' / f'{task}__search_pruned__{key}.log'
    source.write_text(f'!! fold-0 eval FAILED [{spec}]: ValueError: No finite score for {spec}\n')
    details, pruning, expected = check.recorded_failure(root, task, 4, inputs)
    assert pruning and expected == 'score'
    model, choice, counts = check._configuration(details, inputs['general'], inputs['view_order'])
    n = check.inner_count(inputs, pruning)
    total = n * len(counts)
    assert len(counts) > 1
    proof = diag.evidence(root, task, 4, units[key], inputs)
    title = diag.CHECKS[task]
    lines = [diag.BEGIN + title, f'{diag.IDENTITY}{task} | {diag.attempts(units)}',
             f'Outer fold 4 | checked 80 training samples | pruning folds | {model} {choice}']
    for i in range(n):
        lines.append(f'  Inner fold {i} | 64 training samples | 16 validation samples | '
                     '11 distinct validation labels')
        for count in counts:
            if i == 0 and count == 2:
                lines.append(f'{diag.UNDEFINED}2 | No finite score for {spec} | '
                             f'{task}__ocv5f4s42 inner fold 0 | representation count 2 | spearman | '
                             '11 distinct finite labels (16 of 16 finite), '
                             '1 distinct finite predictions (16 of 16 finite)')
            else:
                lines.append(f'  Representation count {count or "all"} | same views | Spearman 0.25')
    lines.extend([f'  Current selection | {total-1}/{total} fits with finite Spearman | '
                  '1 with constant predictions',
                  f'{diag.CONSTANTS}{task} | 4 | {diag.CONSTANT_VERSION}{proof}',
                  f'{title} | checked 1 of 1 failed outer folds', diag.FINISH])
    log.write_text('\n'.join(lines) + '\n')
    return current, source


def test_ang2_reviews_its_own_constant_predictions_once(tmp_path, capsys, monkeypatch, matching_worker):
    from slurm_scripts import papers_early_checks as early, papers_update_check as update

    current, log = ang2_failure(tmp_path.resolve() / 'run')
    root, task = current.root, diag.ANG2
    before, failed = current.path.read_bytes(), log.read_bytes()
    capsys.readouterr()
    early._review_line(root, _file(root))
    assert 'Preview available | AbAgym Ang2 | outer fold 4' in capsys.readouterr().out
    token = retry.review(root, CHECK)
    assert token and current.path.read_bytes() == before
    assert '1 reviewed retry |' in capsys.readouterr().out
    waiting = update.worker_queue.pending(root, []), update.worker_queue.pending(root, [], large=True)
    selected = update._reviewed_work(current, [CHECK], {}, [], waiting, current.settings())
    assert set(selected) == {(task, 'search_f4')}
    report = capsys.readouterr().out
    assert 'AbAgym Ang2 | 1 matched | 1 ready after review' in report
    assert '1 ready | waiting ARC jobs 0 | 1 beyond waiting jobs' in report
    assert current.path.read_bytes() == before
    retry.review(root, CHECK, token)
    current.load()
    step = current.stage_of(current.row(task), retry.STEP)
    assert current.runnable_units(current.row(task), step) == ['search_f4']
    assert retry.review(root, CHECK, token) is None
    current.worker_device = 'cpu'
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *_: True)
    with current.locked():
        assert current.start_unit(task, retry.STEP, 'search_f4', 'arc:61', 'node')
        assert not current.start_unit(task, retry.STEP, 'search_f4', 'arc:62', 'node')
        work = current.stage_of(current.row(task), retry.STEP)['units']['search_f4']
        assert work['attempts'] == 3 and diag.REVIEW not in work
        previous, = work['previous_failures']
        assert previous['attempts'] == 2 and previous[diag.REVIEW].startswith(diag.CONSTANT_VERSION)
    assert log.read_bytes() == failed


@pytest.mark.parametrize('change', ['first', 'changed', 'later', 'running', 'marker'])
def test_ang2_requires_fresh_evidence_after_automatic_retries(tmp_path, change):
    import os

    current, failure = ang2_failure(tmp_path.resolve() / 'run', attempts=1 if change == 'first' else 2)
    check = _file(current.root)
    if change == 'changed':
        failure.write_text(failure.read_text() + 'New output after the diagnostic.\n')
    elif change == 'later':
        new = check.parent.parent / 'check_ginkgo_newer' / 'check.log'
        new.parent.mkdir()
        new.write_text(diag.BEGIN + diag.CHECKS[diag.ANG2] + '\n')
        os.utime(new, (check.stat().st_mtime + 1,) * 2)
    elif change == 'running':
        with current.locked():
            step = current.stage_of(current.row(diag.ANG2), retry.STEP)
            step['units']['search_f4']['status'] = 'running'
    elif change == 'marker':
        check.write_text(check.read_text().replace(diag.CONSTANTS, diag.RECOVERED)
                         .replace(diag.CONSTANT_VERSION, ''))
    before = current.path.read_bytes()
    with pytest.raises(ValueError, match='reviewed attempt|Changed failure|latest antibody|Unexpected'):
        retry.review(current.root, CHECK)
    assert current.path.read_bytes() == before


def test_ang2_worker_checks_production_log_again(tmp_path, matching_worker):
    current, log = ang2_failure(tmp_path.resolve() / 'run')
    token = retry.review(current.root, CHECK)
    retry.review(current.root, CHECK, token)
    log.write_text(log.read_text() + 'Changed failure.\n')
    current.load()
    row = current.row(diag.ANG2)
    stage = current.stage_of(row, retry.STEP)
    assert not current.runnable_units(row, stage)
    with current.locked():
        assert not current.start_unit(diag.ANG2, retry.STEP, 'search_f4', 'arc:61', 'node')
        work = current.stage_of(current.row(diag.ANG2), retry.STEP)['units']['search_f4']
        assert work['status'] == 'failed' and work['attempts'] == 2


@pytest.mark.parametrize('failure', [
    'detached', 'queue', 'unconfirmed', 'launch', 'different', 'changed', 'report', 'other_checkout'
])
def test_retry_needs_verified_workers_and_the_same_saved_fit(example, matching_worker, monkeypatch,
                                                              capsys, failure):
    current = example
    original = _file(current.root)
    if failure == 'detached':
        def detached(*_):
            raise ValueError('Check the production branch')
        monkeypatch.setattr(papers_install, 'verify', detached)
    if failure == 'queue':
        def unavailable(*, strict):
            raise OSError('Cannot read queue')
        monkeypatch.setattr(tonight.queue, 'my_jobs', unavailable)
    if failure == 'unconfirmed':
        monkeypatch.setattr(tonight.job_status, '_checked_claims',
                            lambda state: [('arc', retry.STEP, 'other', 'search_f0', {}, 'unconfirmed')])
    if failure == 'launch':
        monkeypatch.setattr(tonight, '_active_code', lambda *a: False)
    if failure == 'different':
        monkeypatch.setattr(tonight, '_worker_code', lambda *a: False)
    if failure == 'changed':
        versions = iter(['1' * 40, '2' * 40])
        monkeypatch.setattr(papers_install, 'head', lambda *_: next(versions))
    if failure == 'other_checkout':
        monkeypatch.setattr(tonight, 'TESTS', current.root / 'tests')
    if failure == 'report':
        def changed(*args):
            original.write_text(original.read_text() + '\n')
            return True
        monkeypatch.setattr(tonight, '_active_code', changed)

    paths = (current.path, current.root / ledger.SETTINGS_NAME, current.events, current.md)
    before = {p: p.read_bytes() if p.is_file() else None for p in paths}
    cmd = ['--run', str(current.root), '--check', CHECK]
    retry.main(cmd)
    token = capsys.readouterr().out.split('--apply ')[1].splitlines()[0]
    assert not matching_worker
    with pytest.raises(SystemExit) as refusal:
        retry.main([*cmd, '--apply', token])
    assert refusal.value.code == 2
    assert len(matching_worker) == 1 and matching_worker[0].closed
    assert {p: p.read_bytes() if p.is_file() else None for p in paths} == before


@pytest.mark.parametrize('extra', [
    ['--run', '/other'], ['--apply', 'first', '--apply', 'second'], ['--app', 'first']
])
def test_no_ambiguous_retry_commands(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(retry, 'review', lambda *args: pytest.fail('No valid request'))
    with pytest.raises(SystemExit) as stopped:
        retry.main(['--run', str(tmp_path), '--check', CHECK, *extra])
    assert stopped.value.code == 2
