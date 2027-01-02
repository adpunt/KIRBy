"""Reproduce the split error with artificial features and a private Papers run."""
from copy import deepcopy
import json

import numpy as np
import pytest

from _papers_search_fixture import plan_all_methods, write_views
from experiments.orchestrate import runner
from experiments.papers import (antibody_diagnostic as diag, augmentation_groups as groups,
                                full_search_audit, ledger, main_augmentation as aug, plan,
                                retry_failed_searches as retry, search_inputs, search_start)
from test_papers_retry_failed_searches import matching_worker  # noqa: F401

TASK = 'ginkgo_acsins'
KEY = 'search_f0__capped'
ERROR = (f'ValueError: {TASK}__ocv5f0s42 inner fold 0 failed to build a hybrid with '
         'representation count 2, internal evaluator dnn. Cannot rank augmentation features. '
         'Out-of-fold predictions failed. ValueError: Cannot keep groups together in 3 folds '
         'for 92 training samples')
HEADER = f'=== 2026-12-30 08:34:12 /bin/python -u /lib/search_unit.py {TASK} --fold 0 --n-folds 5\n'


def _adams_log(root, fold, method, size):
    task = 'flab_binding_adams'
    key = aug.key(fold, method)
    path = runner.log_path(root, task, groups.STEP, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = HEADER.replace(TASK, task).replace('--fold 0', f'--fold {fold}')
    error = ERROR.replace(TASK, task).replace('f0s42', f'f{fold}s42__auc1').replace(
        '92 training', f'{size} training')
    path.write_text(header + error + '\n')
    return path


def test_adams_binding_matches_all_ten_reported_names_and_sizes(tmp_path):
    root = tmp_path.resolve()
    task = 'flab_binding_adams'
    for fold, count in enumerate([1999, 1999, 2000, 1999, 1999]):
        for method in ('capped', 'uncapped'):
            path = _adams_log(root, fold, method, count)
            work = dict(log=str(path), job='arc:45:host:68', rc=1)
            assert groups._failure(root, task, aug.key(fold, method), work, fold) == (0, count)


@pytest.mark.parametrize('wrong', ['s42', 's42__auc2', 's42__auc1__auc1', 's17__auc1'])
def test_mismatched_adams_binding_name_rejects_earlier_correct_trace(tmp_path, wrong):
    root = tmp_path.resolve()
    path = _adams_log(root, 0, 'capped', 1999)
    work = dict(log=str(path), job='arc:45:host:68', rc=1)
    earlier = path.read_text()
    path.write_text(earlier + earlier.replace('s42__auc1', wrong))
    assert groups._failure(root, 'flab_binding_adams', KEY, work, 0) is None


@pytest.mark.parametrize('task', [TASK, 'flab_expression_adams'])
def test_regression_rejects_an_auroc_suffix(tmp_path, task):
    root = tmp_path.resolve()
    path = runner.log_path(root, task, groups.STEP, KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    plain = (HEADER + ERROR).replace(TASK, task)
    work = dict(log=str(path), job='arc:45:host:68', rc=1)
    path.write_text(plain)
    assert groups._failure(root, task, KEY, work, 0) == (0, 92)
    path.write_text(plain.replace('s42', 's42__auc1'))
    assert groups._failure(root, task, KEY, work, 0) is None


def test_adams_review_replays_group_predictions_and_retains_attempts(
        tmp_path, monkeypatch, capsys, matching_worker):
    from experiments.noise import noise_helpers
    from kirby.find_best_hybrid import nested_cv_outer_folds

    task = 'flab_binding_adams'
    run = ledger.PapersLedger(tmp_path.resolve() / 'run')
    cfg = ledger.default_settings(run.root / 'cache', None)
    cfg['open'][groups.STEP] = True
    cfg['experiments_search'] = 'pruned'
    cfg[search_start.TASKS] = [task]
    run.init(plan.build_rows(datasets=[task]), cfg, pointer=False)
    write_views(cfg, task)
    plan_all_methods(run)
    cfg = run.settings()
    rng = np.random.default_rng(42)
    data = dict(labels=np.arange(100) % 2, groups=np.repeat(np.arange(5), 20),
                reps={v: rng.normal(size=(100, 2)) for v in full_search_audit._representations(task)},
                augmentations={v: rng.normal(size=(100, 2)) for v in aug.donors(task)})
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda name: (deepcopy(data), []))
    folds = nested_cv_outer_folds(data['reps'], data['labels'], data['groups'], 5, 42, 'classification')
    with run.locked():
        row = run.row(task)
        reps = run.stage_of(row, 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(task, reps)
        units = run.stage_of(row, groups.STEP)['units']
        for fold, (train, held) in enumerate(folds):
            for method in ('capped', 'uncapped'):
                log = _adams_log(run.root, fold, method, 40)
                with monkeypatch.context() as patch:
                    for k, v in ledger.settings_env(cfg, 'pruned').items():
                        patch.setenv(k, v)
                    patch.setenv('KIRBY_STANDARD_PRUNED', '1')
                    patch.setenv('KIRBY_TUNE', '0')
                    patch.setenv('KIRBY_PAPERS_RUN', str(run.root))
                    patch.setenv(aug.VARIABLE, method)
                    record = search_inputs.record(task, deepcopy(data), train, held, fold=fold,
                                                  n=5, seed=42, suffix=None, method=method)
                _, inputs = search_inputs._paths(cfg, task, 'pruned', fold, method)
                assert inputs.stem == f'{task}__ocv5f{fold}s42__auc1'
                inputs.parent.mkdir(exist_ok=True, parents=True)
                inputs.write_text(json.dumps(record))
                units[aug.key(fold, method)].update(
                    status='failed', attempts=2 if fold < 2 else 1, seconds=14, rc=1,
                    job='arc:45:host:68', log=str(log), error='Cannot rank augmentation features.')
    before = run.path.read_bytes()
    token = groups.review(run.root)
    assert token and run.path.read_bytes() == before
    out = capsys.readouterr().out
    assert out.count('40 out-of-fold predictions verified') == 10
    assert 'Group split failures matched | 10 | automatic retries 6 | need a reviewed retry 4' in out
    assert 'other augmentation failures 0' in out
    groups.review(run.root, token)
    run.load()
    assert run.settings() == cfg
    for key, work in run.stage_of(run.row(task), groups.STEP)['units'].items():
        fold, method = aug.parse(cfg, task, groups.STEP, key)
        if method == 'none':
            assert diag.REVIEW not in work and work['status'] == 'pending'
        else:
            assert work['attempts'] == (2 if fold < 2 else 1)
            assert (diag.REVIEW in work) == (fold < 2)
            if fold < 2:
                assert retry.hold(run.root, cfg, task, groups.STEP, key, work) is None


def _step(run):
    return run.stage_of(run.row(TASK), groups.STEP)


def _failed(run, method, attempts, data, monkeypatch):
    from kirby.find_best_hybrid import nested_cv_outer_folds

    cfg = run.settings()
    key = aug.key(0, method)
    path = runner.log_path(run.root, TASK, groups.STEP, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + 'Traceback (most recent call last):\n' + ERROR + '\n')
    tr, held = nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                     5, 42, 'regression')[0]
    with monkeypatch.context() as patch:
        for k, v in ledger.settings_env(cfg, 'pruned').items():
            patch.setenv(k, v)
        patch.setenv('KIRBY_STANDARD_PRUNED', '1')
        patch.setenv('KIRBY_TUNE', '0')
        patch.setenv('KIRBY_PAPERS_RUN', str(run.root))
        patch.setenv(aug.VARIABLE, method)
        record = search_inputs.record(TASK, deepcopy(data), tr, held, fold=0, n=5, seed=42,
                                      suffix=None, method=method)
    _, inputs = search_inputs._paths(cfg, TASK, 'pruned', 0, method)
    inputs.parent.mkdir(exist_ok=True, parents=True)
    inputs.write_text(json.dumps(record))
    with run.locked():
        unit = _step(run)['units'][key]
        unit.update(status='failed', attempts=attempts, seconds=14, rc=1, job='arc:45:host:68',
                    log=str(path), error=ERROR[:140])
        run.close_stage_if_done(TASK, _step(run))
    return path


@pytest.fixture
def failure(tmp_path, monkeypatch):
    from experiments.noise import noise_helpers

    root = tmp_path.resolve() / 'run'
    run = ledger.PapersLedger(root)
    settings = ledger.default_settings(root / 'cache', None)
    settings['open'][groups.STEP] = True
    settings['experiments_search'] = 'pruned'
    settings[search_start.TASKS] = [TASK]
    run.init(plan.build_rows(datasets=[TASK]), settings, pointer=False)
    write_views(settings, TASK)
    plan_all_methods(run)
    with run.locked():
        reps = run.stage_of(run.row(TASK), 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(TASK, reps)
        for unit in _step(run)['units'].values():
            unit.update(status='failed', attempts=2, rc=1, error='unrelated failure')
    rng = np.random.default_rng(30)
    data = dict(labels=rng.normal(size=242), groups=np.repeat(np.arange(5), [53, 48, 48, 44, 49]),
                reps={v: rng.normal(size=(242, 2)) for v in full_search_audit._representations(TASK)},
                augmentations={v: rng.normal(size=(242, 2)) for v in aug.donors(TASK)})
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda task: (deepcopy(data), []))
    path = _failed(run, 'capped', 2, data, monkeypatch)
    return run, path, data


def test_checked_attempt_once_only_and_original_untouched(failure, matching_worker, monkeypatch):
    run, log, _ = failure
    before = deepcopy(_step(run)['units'])
    settings = run.settings()
    assert _step(run)['status'] == 'done_with_failures'
    files = run.path, run.root / ledger.SETTINGS_NAME, log
    saved = [p.read_bytes() for p in files]
    token = groups.review(run.root)
    assert token and saved == [p.read_bytes() for p in files]
    groups.review(run.root, token)
    assert len(matching_worker) == 1 and matching_worker[0].closed
    run.load()
    step = _step(run)
    assert step['status'] == 'running' and run.settings() == settings
    assert run.runnable_units(run.row(TASK), step) == [KEY]
    for key, unit in step['units'].items():
        assert {k: v for k, v in unit.items() if k != diag.REVIEW} == before[key]
    proof = step['units'][KEY][diag.REVIEW]
    for key in ('search_f0', 'search_f0__uncapped'):
        moved = dict(step['units'][key], **{diag.REVIEW: proof})
        assert retry.hold(run.root, settings, TASK, groups.STEP, key, moved)
    run.worker_device = 'cpu'
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *_: True)
    with run.locked():
        assert run.start_unit(TASK, groups.STEP, KEY, 'arc:80', 'node')
        assert not run.start_unit(TASK, groups.STEP, KEY, 'arc:81', 'node')
        work = _step(run)['units'][KEY]
        assert work['attempts'] == 3 and diag.REVIEW not in work
        assert work['previous_failures'][-1]['job'] == 'arc:45:host:68'
        run.finish_unit(TASK, groups.STEP, KEY, 'failed', rc=1, error=ERROR, log=str(log))
    assert groups.review(run.root) is None


def test_first_attempt_and_paused_task_are_preserved(failure, matching_worker, monkeypatch, capsys):
    run, _, data = failure
    _failed(run, 'uncapped', 1, data, monkeypatch)
    search_start.start(run.root, pause_task=[TASK], apply=True)
    token = groups.review(run.root)
    output = capsys.readouterr().out
    assert 'automatic retries 1' in output
    assert ('Failed | ginkgo_acsins | original 5 | capped 5 | uncapped 5 | split verified 2 | '
            'already reviewed 0 | other augmentation failures 8') in output
    groups.review(run.root, token)
    assert groups.review(run.root) is None
    assert 'split verified 1 | already reviewed 1 | other augmentation failures 8' in capsys.readouterr().out
    run.load()
    assert run.settings()[search_start.PAUSED] == [TASK]
    assert not run.runnable_units(run.row(TASK), _step(run))
    auto = _step(run)['units']['search_f0__uncapped']
    assert auto['attempts'] == 1 and diag.REVIEW not in auto
    search_start.start(run.root, resume_task=[TASK], apply=True)
    run.load()
    run.settings()
    assert set(run.runnable_units(run.row(TASK), _step(run))) == {KEY, 'search_f0__uncapped'}


@pytest.mark.parametrize('change', ['task', 'fold', 'latest', 'later', 'rc', 'linked', 'log'])
def test_wrong_attempt_is_never_released(failure, change):
    run, path, _ = failure
    if change in ('task', 'fold'):
        path.write_text(HEADER + ERROR.replace(TASK, 'ginkgo_hic')
                        if change == 'task' else HEADER + ERROR.replace('f0s', 'f2s'))
    elif change == 'latest':
        path.write_text(path.read_text() + HEADER + 'Timeout\n')
    elif change == 'later':
        path.write_text(path.read_text() + 'RuntimeError: broken input\n')
    elif change == 'linked':
        other = path.with_suffix('.saved')
        path.rename(other)
        path.symlink_to(other)
    else:
        with run.locked():
            _step(run)['units'][KEY][change] = 0 if change == 'rc' else 'different'
    if change == 'linked':
        with pytest.raises(ValueError):
            groups.review(run.root)
    else:
        assert groups.review(run.root) is None


@pytest.mark.parametrize('change', ['attempt', 'input', 'size', 'log', 'claim', 'scores'])
def test_stale_review_cannot_release_search(failure, matching_worker, change):
    run, path, data = failure
    token = groups.review(run.root)
    if change == 'input':
        data['labels'][0] += 1
    elif change == 'size':
        path.write_text(HEADER + ERROR.replace('92 training', '88 training'))
        with pytest.raises(ValueError, match='training groups'):
            groups.review(run.root)
    elif change == 'log':
        path.write_text(path.read_text() + 'More output\n')
    elif change == 'scores':
        db, _ = search_inputs._paths(run.settings(), TASK, 'pruned', 0, 'capped')
        db.parent.mkdir(parents=True, exist_ok=True)
        db.write_bytes(b'changed')
    else:
        with run.locked():
            if change == 'claim':
                run.row(TASK)['claim'] = {'job': 'arc:45'}
            else:
                _step(run)['units'][KEY]['job'] = 'arc:89'
    with pytest.raises(ValueError):
        groups.review(run.root, token)
    run.load()
    assert diag.REVIEW not in _step(run)['units'][KEY]


@pytest.mark.parametrize('change', ['log', 'scores'])
def test_evidence_checked_again_at_dispatch(failure, matching_worker, change):
    run, path, _ = failure
    groups.review(run.root, groups.review(run.root))
    run.load()
    assert KEY in run.runnable_units(run.row(TASK), _step(run))
    if change == 'log':
        path.write_text(path.read_text() + 'More output\n')
    else:
        db, _ = search_inputs._paths(run.settings(), TASK, 'pruned', 0, 'capped')
        db.parent.mkdir(parents=True, exist_ok=True)
        db.write_bytes(b'changed')
    with run.locked():
        assert KEY not in run.runnable_units(run.row(TASK), _step(run))
        assert not run.start_unit(TASK, groups.STEP, KEY, 'arc:81', 'node')
