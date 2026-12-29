"""Synthetic one-unit checks. Never start a worker or query Slurm."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent / 'slurm_scripts'))
import papers_smoke as smoke
from experiments.papers import full_check, ledger, plan, search_inputs


def write(path, data):
    path.write_text(json.dumps(data))


def change(root, **fields):
    path = root / 'ledger.json'
    state = json.loads(path.read_text())
    row = state['rows']['logd']
    for key, value in fields.items():
        if key == 'reps':
            row['stages'][0]['units']['reps'].update(value)
        elif key == 'finished':
            if value == 'reps':
                from _papers_search_fixture import write_views
                write_views(ledger.read_settings(root), 'logd')
            stage = next(s for s in row['stages'] if s['name'] == value)
            stage['status'] = 'done'
            for work in stage['units'].values():
                work.update(status='ok', rc=0)
        else:
            row[key] = value
    write(path, state)


@pytest.fixture
def root(tmp_path, monkeypatch):
    path = tmp_path / 'smoke'
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'CURRENT_PAPERS')
    monkeypatch.delenv('KW_RUNNER_CMD', raising=False)
    monkeypatch.setattr(plan, 'model_hold', lambda ds: None)
    monkeypatch.setattr(plan, '_registered_models', lambda ds: ['dnn'])
    def resume(settings, task, search, fold, *, method='none'):
        assert method == 'none'
        return None

    monkeypatch.setattr(search_inputs, 'resume_hold', resume)
    monkeypatch.setattr(smoke.checks, 'verify_cached', lambda *args: None)
    monkeypatch.setattr(smoke.checks, 'worker_call', lambda *args: pytest.fail('Unexpected worker'))
    settings = ledger.default_settings(path / 'cache', None)
    settings.update(worker_smoke=True)
    settings['open'].update(search_fast=True, search_pruned=True, full_check=True)
    ledger._smoke_caches(settings, path, ['logd'], plan.SEARCHES)
    write(path / ledger.SETTINGS_NAME, settings)
    stages = [plan.OP._stage('reps', ['reps'])]
    stages.extend(plan.OP._stage(step, [f'search_f{i}' for i in range(5)])
                  for step in plan.ACTIVE_SEARCH_STEPS)
    stages.append(plan.OP._stage('full_check', plan.full_check_units('logd', 5)))
    row = dict(kind='dataset', dataset='logd', mem='small', claim=None, stages=stages)
    write(path / 'ledger.json', dict(kind='papers', root=str(path), rows={'logd': row}))
    return path


def request(root, step='reps', unit='reps', seconds=600, mem=64):
    return smoke.preflight(root, 'logd', step, unit, seconds, mem)


def test_all_paper3_tasks_use_the_same_isolated_fold_zero_plan(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    pointer = tmp_path / 'CURRENT_PAPERS'
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', pointer)
    pointer.write_text(str(source))
    cfg = ledger.default_settings(source / 'cache', None)
    cfg['experiments_search'] = 'pruned'
    write(source / ledger.SETTINGS_NAME, cfg)
    root = tmp_path / 'paper3'
    ledger.make_smoke(source, root)
    before = {p: p.read_bytes() for p in (pointer, source / ledger.SETTINGS_NAME,
                                          root / 'ledger.json', root / ledger.SETTINGS_NAME)}
    current = ledger.check_paper3_smoke(root)
    tasks = {name for name, row in current.state['rows'].items() if row['kind'] == 'dataset'}
    assert tasks == set(plan.PAPER3_DATASETS) and len(tasks) == 30
    assert all('cross:' + name in current.state['rows'] for name in plan.MOLECULEACE_CHECKS)
    for task in tasks:
        steps = {s['name']: s for s in current.row(task)['stages']}
        assert steps.keys() == {'reps', 'search_pruned', 'paper3'}
        assert steps['search_pruned']['units'].keys() == {'search_f0'}
        assert all(u['status'] == 'pending' and not u['attempts']
                   for step in steps.values() for u in step['units'].values())
    assert {p: p.read_bytes() for p in before} == before


def test_preflight_reads_only_and_matches_worker_wall(root):
    def files():
        return {p: p.read_bytes() if p.is_file() else None for p in root.rglob('*')}
    before = files()
    assert request(root) == 600
    with pytest.raises(ValueError, match='representations'):
        request(root, 'search_pruned', 'search_f0')
    assert files() == before
    change(root, finished='reps')
    state = json.loads((root / 'ledger.json').read_text())
    stage = next(s for s in state['rows']['logd']['stages'] if s['name'] == 'search_pruned')
    stage['units']['search_f1'].update(status='ok', seconds=1000)
    write(root / 'ledger.json', state)
    assert request(root, 'search_pruned', 'search_f0') == 1200
    assert request(root, 'search_fast', 'search_f0') == 600
    with pytest.raises(ValueError, match='not open'):
        request(root, 'search_reps_excluded', 'search_f0')


def test_comparison_requires_verified_source_and_representations(root, monkeypatch):
    change(root, finished='reps')
    with pytest.raises(ValueError, match='standard pruned'):
        request(root, 'full_check', 'full__dnn__f0')
    change(root, finished='search_pruned')
    monkeypatch.setattr(full_check, 'hold', lambda *args: 'Stale source')
    with pytest.raises(ValueError, match='Stale source'):
        request(root, 'full_check', 'full__dnn__f0')
    monkeypatch.setattr(full_check, 'hold', lambda *args: None)
    assert request(root, 'full_check', 'full__dnn__f0') == 600
    change(root, reps={'status': 'failed'})
    with pytest.raises(ValueError, match='Representation check'):
        request(root, 'full_check', 'full__dnn__f0')


@pytest.mark.parametrize('issue', ['live', 'production', 'paper3', 'malformed', 'settings',
                                   'output', 'cache', 'views', 'report', 'runner'])
def test_isolation(root, issue, monkeypatch):
    settings = ledger.read_settings(root)
    if issue == 'live':
        ledger.CURRENT_PAPERS_FILE.write_text(str(root))
    elif issue == 'production':
        settings.pop('worker_smoke')
    elif issue == 'paper3':
        settings['paper3_smoke'] = True
    elif issue == 'malformed':
        settings.pop('open')
    elif issue == 'settings':
        settings['searches']['pruned']['pruning'] = None
    elif issue == 'output':
        (root / 'cache_fast/result_db').symlink_to(root / 'cache')
    elif issue == 'cache':
        settings['cache_dir'] = str(root.parent)
    elif issue == 'views':
        link = root / 'cache_fast/rep_cache'
        link.rename(link.with_name('prior'))
        link.symlink_to(root / 'cache')
    elif issue == 'report':
        (root / 'seen_reps.jsonl').symlink_to(root.parent / 'other')
    elif issue == 'runner':
        monkeypatch.setenv('KW_RUNNER_CMD', 'stub')
    write(root / ledger.SETTINGS_NAME, settings)
    with pytest.raises(ValueError):
        request(root)


@pytest.mark.parametrize('status', ['running', 'failed', 'skipped', 'ok', 'unknown'])
def test_no_reclaim_or_automatic_retry(root, status):
    change(root, reps={'status': status})
    with pytest.raises(ValueError, match='unattempted|claimed'):
        request(root)


def test_exact_selection_and_memory(root):
    for step, unit in [('search_full', 'search_f0'), ('paper3', 'n43'), ('reps', ''),
                       ('search_pruned', 'search_f5'), ('full_check', 'full__other__f0')]:
        with pytest.raises(ValueError):
            request(root, step, unit)
    for value in (None, 0, -1, True, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            request(root, seconds=value)
        with pytest.raises(ValueError):
            request(root, mem=value)
    change(root, mem='big')
    with pytest.raises(ValueError, match='64 GB'):
        request(root)
    assert request(root, mem=128) == 600
    change(root, claim={'job': 'another'})
    with pytest.raises(ValueError, match='claimed'):
        request(root, mem=128)


def _queue(root, monkeypatch, *, pending=False, fail=None, before_submit=None):
    import queue_ledgers as queue
    from datetime import datetime

    calls = []
    def jobs(*, strict=False):
        if fail == 'incomplete_jobs' and strict:
            raise ValueError('Incomplete job listing')
        if pending and calls:
            name = next(arg.partition('=')[2] for arg in calls[0] if arg.startswith('--job-name='))
            return [dict(name=name, id='234', cluster='htc')]
        return []

    def fake_run(cmd, *, env, timeout=None):
        assert cmd[0] == 'sbatch'
        assert ('--exclude=htc-g011' in cmd) == ('--clusters=htc' in cmd)
        assert not any(x.startswith(('--nodelist', '-w')) for x in cmd)
        assert not any(x.startswith('--account') for x in cmd)
        assert env['KIRBY_REPO'] == str(queue.REPO)
        assert not any(k.startswith(('KW_', 'SBATCH_')) for k in env)
        assert 'KIRBY_PAPERS_RUN' not in env
        calls.append(cmd)
        if cmd[1] == fail:
            return 1, 'invalid request'
        if cmd[1] == '--test-only':
            if before_submit:
                before_submit()
            return 0, 'Job 1 to start at 2026-12-17T03:10:30'
        if fail == 'unconfirmed':
            raise subprocess.TimeoutExpired(cmd, timeout)
        if fail == 'empty':
            return 0, ''
        return 0, '234;htc' if '--clusters=htc' in cmd else '234;arc'

    # The earliest verified wall is too short. Of the two good options, HTC
    # starts first even though ARC appears first in the returned list.
    def options(*, wall, gpu=False, clusters=None):
        assert clusters == (('htc',) if gpu else ('arc',))
        return [dict(cluster=cluster, partition=part, wall=duration,
                     start=datetime(2026, 12, 17, hour) if hour else None)
                for cluster, part, duration, hour in [
                    ('arc', 'medium', '23:59:00', 8), ('arc', 'short', '00:14:59', 1),
                    ('htc', 'short', '00:59:00', 3), ('htc', 'long', '47:59:00', None)]
                if wall is None or wall == duration]

    monkeypatch.setattr(queue, 'run', fake_run)
    monkeypatch.setattr(queue, 'my_jobs', jobs)
    monkeypatch.setattr(queue, 'probe', options)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'unrelated')
    monkeypatch.setenv('SBATCH_PARTITION', 'unrelated')
    monkeypatch.setenv('KW_SLEEP', '3600')
    args = ['smoke', '--run', str(root), '--dataset', 'logd', '--step', 'reps',
            '--unit', 'reps', '--timeout', '600']
    return queue, args, calls


@pytest.mark.parametrize('fail', ['unconfirmed', 'empty'])
def test_unknown_smoke_request_never_repeats(root, monkeypatch, fail):
    queue, args, calls = _queue(root, monkeypatch, fail=fail)
    with pytest.raises(SystemExit, match='Slurm confirmed 0 jobs.*Unconfirmed submission for kp_'):
        queue.main([*args, '--submit'])
    assert sum('--parsable' in cmd for cmd in calls) == 1


def test_incomplete_queue_cannot_clear_an_existing_smoke_job(root, monkeypatch):
    queue, args, calls = _queue(root, monkeypatch, fail='incomplete_jobs')
    with pytest.raises(SystemExit, match='Incomplete job listing'):
        queue.main([*args, '--submit'])
    assert not calls


@pytest.mark.parametrize('fail', ['timeout', 'interrupt', 'missing', 'two_ids', 'signal', 'socket'])
def test_generic_batch_stops_on_the_first_unknown_job(tmp_path, monkeypatch, capsys, fail):
    from datetime import datetime
    from types import SimpleNamespace
    import queue_ledgers as queue

    attempts = []
    monkeypatch.setattr(queue, 'REPO', tmp_path)
    def available(path, *, large=False):
        assert not large and path == tmp_path / 'new'
        return [0, 0, 0], 0

    monkeypatch.setattr(queue, 'papers_available', available)
    monkeypatch.setattr(queue, 'my_jobs', lambda **kwargs: [])
    (tmp_path / 'new').mkdir()
    monkeypatch.setattr(queue, 'probe', lambda **kwargs: [
        dict(cluster='arc', partition='short', wall='11:59:00', start=datetime(2026, 12, 18, 9))])

    def submit(cmd, *, timeout, **kwargs):
        assert cmd[0] == 'sbatch' and '--clusters=arc' in cmd
        if '--test-only' in cmd:
            return SimpleNamespace(returncode=0, stdout='Job 1 to start at 2026-12-18T09:00:20', stderr='')
        assert '--parsable' in cmd
        attempts.append(timeout)
        if len(attempts) == 1:
            return SimpleNamespace(returncode=0, stdout='101;arc', stderr='warning')
        if fail == 'timeout':
            raise subprocess.TimeoutExpired(cmd, timeout)
        if fail == 'interrupt':
            raise KeyboardInterrupt
        if fail == 'signal':
            return SimpleNamespace(returncode=-9, stdout='', stderr='')
        if fail == 'socket':
            return SimpleNamespace(returncode=1, stdout='', stderr='Socket timed out')
        reply = '' if fail == 'missing' else '102;arc\n103;arc'
        return SimpleNamespace(returncode=0, stdout=reply, stderr='')

    monkeypatch.setattr(queue.subprocess, 'run', submit)
    args = SimpleNamespace(n=3, run=tmp_path / 'new', papers_only=True, long=False, dry_run=False)
    with pytest.raises(SystemExit, match='Slurm confirmed 1 job.*Unconfirmed submission for kp'):
        queue.cmd_submit(args)
    assert attempts == [30, 30]
    assert '101;arc' in capsys.readouterr().out


def test_batch_preview_and_submit_use_verified_arc_job(root, monkeypatch, capsys):
    queue, args, calls = _queue(root, monkeypatch)
    before = (root / 'ledger.json').read_bytes()
    queue.main(args)
    assert len(calls) == 1 and calls[0][1] == '--test-only'
    out = capsys.readouterr().out
    assert 'Preview only' in out and 'arc medium' in out
    queue.main([*args, '--submit'])
    assert 'Submitted 234;arc' in capsys.readouterr().out
    assert len(calls) == 3 and calls[1] == calls[0]
    assert calls[2][1] == '--parsable' and calls[2][2:] == calls[0][2:]
    assert '--time=23:59:00' in calls[2] and '--clusters=arc' in calls[2]
    assert calls[2][-6].endswith('/papers_smoke.sh')
    assert calls[2][-5:] == [str(root), 'logd', 'reps', 'reps', '600']
    assert before == (root / 'ledger.json').read_bytes()


@pytest.mark.parametrize('gpu', [True, False])
@pytest.mark.parametrize('during_estimate', [True, False])
def test_broken_link_never_reserves_a_worker(root, monkeypatch, gpu, during_estimate):
    from experiments.papers import representation_cache as views, resources

    folder = root / 'cache' / 'rep_cache' / views.folder_name('logd')
    folder.mkdir(exist_ok=True)
    write(folder / '_identity.json', dict(n_rows=2, sha1='a' * 40,
                                          stamped_by='the run that built the arrays'))
    view = next(name for name in views.required_views('logd') if name in resources.CUDA_VIEWS)
    path = folder / f'{view}.npy'

    def damage():
        path.symlink_to(root / 'unavailable.npy')

    if not during_estimate:
        damage()
    queue, args, calls = _queue(root, monkeypatch, before_submit=damage if during_estimate else None)
    with pytest.raises(SystemExit, match='Missing or invalid view'):
        queue.main([*args, *(['--gpu'] if gpu else []), '--submit'])
    assert len(calls) == int(during_estimate)
    assert all('--test-only' in cmd for cmd in calls)
    assert path.is_symlink() and not path.exists()


def test_smoke_gpu_only_for_an_uncached_neural_view(root, monkeypatch):
    from experiments.papers import resources

    queue, args, calls = _queue(root, monkeypatch)
    queue.main([*args, '--gpu', '--submit'])
    assert len(calls) == 2 and calls[0][2:] == calls[1][2:]
    assert all('--clusters=htc' in cmd and '--gres=gpu:1' in cmd and '--exclude=htc-g011' in cmd
               and '--export=ALL,KIRBY_PAPERS_GPU=1' in cmd for cmd in calls)
    monkeypatch.setattr(resources, 'missing_cuda_views', lambda *a: ())
    with pytest.raises(SystemExit, match='No missing neural views'):
        queue.main([*args, '--gpu', '--submit'])
    assert len(calls) == 2


def _qm9_checks(root):
    state = json.loads((root / 'ledger.json').read_text())
    for task in ('qm9', 'qm9_mu', 'qm9_alpha'):
        state['rows'][task] = dict(kind='dataset', dataset=task, mem='small', claim=None,
                                   stages=[plan.OP._stage('reps', ['reps'])])
    write(root / 'ledger.json', state)
    return state


@pytest.mark.parametrize('gpu', [False, True])
def test_pending_smoke_check_reserves_shared_views(root, monkeypatch, gpu):
    _qm9_checks(root)
    queue, args, calls = _queue(root, monkeypatch, pending=True)
    args[args.index('--dataset') + 1] = 'qm9'
    queue.main(args)
    args[args.index('--dataset') + 1] = 'qm9_mu'
    with pytest.raises(SystemExit, match='Already queued'):
        queue.main([*args, '--submit', *(['--gpu'] if gpu else [])])
    assert len(calls) == 1 and calls[0][1] == '--test-only'


def test_gpu_preview_and_dispatch_reject_shared_retry(root, monkeypatch):
    state = _qm9_checks(root)
    state['rows']['qm9']['stages'][0]['units']['reps'].update(status='failed', attempts=1)
    write(root / 'ledger.json', state)
    queue, args, calls = _queue(root, monkeypatch)
    args[args.index('--dataset') + 1] = 'qm9_mu'
    with pytest.raises(SystemExit, match='first GPU check'):
        queue.main([*args, '--gpu', '--submit'])
    assert not calls
    monkeypatch.setenv('KIRBY_PAPERS_GPU', '1')
    monkeypatch.setenv('SLURM_JOB_ID', 'synthetic')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '65536')
    monkeypatch.setattr(smoke, 'remaining_wall_s', lambda: 3600)
    monkeypatch.setattr(smoke.checks, 'main', lambda *a: pytest.fail('GPU retry started'))
    with pytest.raises(SystemExit):
        smoke.main([str(root), 'qm9_mu', 'reps', 'reps', '600'])
    assert smoke.preflight(root, 'qm9_mu', 'reps', 'reps', 600, 64) == 600


def test_smoke_peer_claim_during_probe_prevents_submission(root, monkeypatch):
    state = _qm9_checks(root)

    def claim_peer():
        state['rows']['qm9_alpha']['claim'] = {'job': 'arc:515'}
        write(root / 'ledger.json', state)

    queue, args, calls = _queue(root, monkeypatch, before_submit=claim_peer)
    args[args.index('--dataset') + 1] = 'qm9'
    with pytest.raises(SystemExit, match='shared qm9 views'):
        queue.main([*args, '--submit'])
    assert len(calls) == 1 and calls[0][1] == '--test-only'


def test_isolated_arc_check_omits_the_htc_node(root, monkeypatch):
    queue, args, calls = _queue(root, monkeypatch)
    queue.main([*args, '--time', '23:59:00', '--submit'])
    assert len(calls) == 2 and calls[0][2:] == calls[1][2:]
    assert all('--clusters=arc' in cmd and '--exclude=htc-g011' not in cmd for cmd in calls)


def test_pending_check_blocks_a_second_fold_on_the_same_task(root, monkeypatch):
    change(root, finished='reps')
    queue, args, calls = _queue(root, monkeypatch, pending=True)
    args[args.index('--step') + 1] = 'search_pruned'
    args[args.index('--unit') + 1] = 'search_f0'
    queue.main(args)
    args[args.index('--unit') + 1] = 'search_f1'
    with pytest.raises(SystemExit, match='Already queued'):
        queue.main([*args, '--submit'])
    assert len(calls) == 1 and calls[0][1] == '--test-only'


def test_explicit_retry_checks_one_timeout_and_rechecks_output(root, monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', 'synthetic')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '65536')
    change(root, finished='reps')
    state = json.loads((root / 'ledger.json').read_text())
    step = next(s for s in state['rows']['logd']['stages'] if s['name'] == 'search_pruned')
    work = step['units']['search_f0']
    log = smoke.runner.log_path(root, 'logd', 'search_pruned', 'search_f0')
    log.parent.mkdir(exist_ok=True)
    message = 'Timed check ended after 600 seconds'
    log.write_text(message + '\n')
    work.update(status='failed', attempts=1, rc=124, seconds=600, job='arc:123',
                log=str(log), error=message, started='2026-12-17T02:00:00', ended='2026-12-17T02:10:00')
    step['status'] = 'running'
    write(root / 'ledger.json', state)
    args = ['searches', '--run', str(root), '--dataset', 'logd', '--search', 'pruned',
            '--unit', 'search_f0', '--unit-timeout', '900']
    calls = []

    def worker(run, program, job, seconds, log, *, expected_retry):
        assert len(expected_retry) == 64
        calls.append((job, seconds))
        assert work['attempts'] == 1 and work['rc'] == 124
        work.update(status='ok', attempts=2, rc=0)
        write(root / 'ledger.json', state)
        return 0

    monkeypatch.setattr(smoke.checks, 'worker_call', worker)
    assert smoke.checks.main(args) == 1
    monkeypatch.setattr(smoke, 'remaining_wall_s', lambda: 900)
    assert smoke.checks.main([*args, '--retry-timeout']) == 1
    assert not calls
    monkeypatch.setattr(smoke, 'remaining_wall_s', lambda: 901)
    assert smoke.checks.main([*args, '--retry-timeout']) == 0
    assert smoke.checks.main(args) == 0
    assert calls == [(('logd', 'search_pruned', 'search_f0'), 900)]
    assert step['units']['search_f1']['attempts'] == 0


@pytest.mark.parametrize('status, attempts, rc', [
    ('pending', 0, None), ('failed', 1, 1), ('failed', 2, 124), ('running', 1, None)])
def test_timeout_retry_refuses_other_work(root, status, attempts, rc):
    change(root, finished='reps')
    state = json.loads((root / 'ledger.json').read_text())
    step = next(s for s in state['rows']['logd']['stages'] if s['name'] == 'search_pruned')
    step['units']['search_f0'].update(status=status, attempts=attempts, rc=rc)
    write(root / 'ledger.json', state)
    with pytest.raises(ValueError, match='timeout|claimed'):
        smoke.preflight(root, 'logd', 'search_pruned', 'search_f0', 900, 64, retry_timeout=True)


@pytest.mark.parametrize('case', ['duplicate', 'live', 'started', 'short', 'estimate', 'rejected'])
def test_smoke_refuses_repeated_changed_or_unverified_checks(root, monkeypatch, case):
    def update():
        if case == 'started':
            change(root, claim={'job': 'abc'})

    queue, args, calls = _queue(root, monkeypatch, pending=case == 'duplicate', before_submit=update,
                               fail={'estimate': '--test-only', 'rejected': '--parsable'}.get(case))
    if case == 'live':
        ledger.CURRENT_PAPERS_FILE.write_text(str(root))
    if case == 'short':
        args.extend(['--time', '00:14:59'])
    with pytest.raises(SystemExit) as error:
        queue.main([*args, '--submit'])
    assert ('Nothing submitted' in str(error.value) or 'rejected' in str(error.value))
    assert sum(c[1] == '--parsable' for c in calls) == int(case == 'rejected')
    if case in ('live', 'short'):
        assert calls == []


def test_dispatch_rechecks_allocation_and_passes_one_exact_unit(root, monkeypatch):
    calls = []
    monkeypatch.setattr(smoke.checks, 'main', lambda args: calls.append(args) or 1)
    change(root, finished='reps')
    args = [str(root), 'logd', 'search_pruned', 'search_f0', '600']
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    with pytest.raises(SystemExit):
        smoke.main(args)
    monkeypatch.setenv('SLURM_JOB_ID', 'synthetic')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '65536')
    for remaining in (None, 600):
        monkeypatch.setattr(smoke, 'remaining_wall_s', lambda: remaining)
        with pytest.raises(SystemExit):
            smoke.main(args)
    assert not calls
    monkeypatch.setattr(smoke, 'remaining_wall_s', lambda: 900)
    assert smoke.main(args) == 1
    assert calls == [['searches', '--search', 'pruned', '--run', str(root),
                      '--dataset', 'logd', '--unit', 'search_f0', '--unit-timeout', '600.0']]
    change(root, claim={'job': 'another'})
    with pytest.raises(SystemExit):
        smoke.main(args)
    assert len(calls) == 1


def test_batch_shell_clears_overrides_and_keeps_the_exact_request(tmp_path):
    script = Path(smoke.__file__).with_suffix('.sh')
    (tmp_path / 'setup.sh').write_text(
        '[[ "$KIRBY_LEDGER_MANAGED" == 1 && "$KIRBY_SKIP_INSTALLS" == 1 ]] || return 1\n'
        '[[ -z "${KIRBY_SEARCH_BUDGETS:-}${KW_RUNNER_CMD:-}" ]] || return 1\n'
        'git() { echo synthetic-commit; }\n')
    fake = tmp_path / 'python'
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$KIRBY_PAPERS_RUN" "$@"\n')
    fake.chmod(0o755)
    env = dict(PATH=f'{tmp_path}:/usr/bin:/bin', KIRBY_REPO=str(tmp_path),
               KW_RUNNER_CMD='fake', KIRBY_SEARCH_BUDGETS='stale', SLURM_JOB_ID='123')
    args = [str(tmp_path / 'isolated folder'), 'logd', 'reps', 'reps', '600']
    result = subprocess.run(['bash', str(script), *args], env=env, cwd=tmp_path,
                            capture_output=True, check=True, text=True)
    assert 'commit synthetic-commit' in result.stdout
    assert result.stdout.splitlines()[-8:] == [
        args[0], '-u', 'tests/slurm_scripts/papers_smoke.py', *args]
