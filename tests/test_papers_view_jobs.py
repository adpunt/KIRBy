"""Representation jobs against a synthetic Papers run and a fake scheduler."""
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import ledger, plan
from test_queue_ledgers import FAKE_SBATCH, REPO, fake


GPU_NODES = """#!/bin/bash
case "$*" in *--clusters=htc*%G*) ;; *) exit 1 ;; esac
echo "medium|up|2-00:00:00|htc-g012|16|131072|mix|gpu:a100:2"
"""


def make_run(root):
    settings = ledger.default_settings(root / 'cache', None)
    (root / 'cache/rep_cache').mkdir(parents=True)
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    rows = plan.build_rows(['caco2', 'logd'])
    # Reverse both alphabetical and insertion order in this synthetic ledger.
    rows['logd']['priority'], rows['caco2']['priority'] = 1, 2
    ledger.PapersLedger(root).init(rows, settings, pointer=False)
    return root


@pytest.fixture
def root(tmp_path, monkeypatch):
    scripts = tmp_path / 'tests/slurm_scripts'
    scripts.mkdir(parents=True)
    for name in ('papers_worker.sh', 'papers_views.py'):
        shutil.copy2(REPO / 'tests/slurm_scripts' / name, scripts)
    shutil.copy2(REPO / 'setup.sh', tmp_path)
    (tmp_path / 'tests/experiments').symlink_to(REPO / 'tests/experiments', target_is_directory=True)
    pointer = tmp_path / 'tests/results/CURRENT_PAPERS'
    pointer.parent.mkdir()
    pointer.write_text('tests/results/earlier\n')
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', pointer)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(pointer.parent / 'earlier'))
    return make_run(tmp_path.resolve() / 'new')


def args(root, count=2, cluster='arc', wall='11:59:00'):
    return ['submit', str(count), '--papers-only', '--run', str(root), '--step', 'reps',
            '--cluster', cluster, '--time', wall]


@pytest.mark.parametrize('cluster', ['arc', 'htc'])
def test_first_build_cli_imports_papers_with_setup_environment(tmp_path, cluster):
    # Stop on the setup allowance, before the ledger or scheduler is read.
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    script = REPO / 'tests/slurm_scripts/queue_ledgers.py'
    command = args(tmp_path / 'new', count=1, cluster=cluster, wall='00:05:00')
    if cluster == 'htc':
        command.append('--gpu')
    result = subprocess.run([sys.executable, '-B', str(script), *command, '--dry-run'],
                            text=True, env=env, cwd=tmp_path, capture_output=True, timeout=15)
    assert result.returncode == 1
    assert 'more than 300 seconds' in result.stdout + result.stderr
    assert not (tmp_path / 'new').exists()


def snapshot(root):
    files = [ledger.CURRENT_PAPERS_FILE, root / 'ledger.json', root / ledger.SETTINGS_NAME,
             root / 'PAPERS.md', root / 'events.jsonl']
    return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in files}


def submitted(calls):
    return [line for line in calls if '--test-only' not in line]


def job_name(line):
    return re.search(r'--job-name=(kpv_[0-9a-f]{12})(?: |$)', line)[1]


@pytest.mark.parametrize('gpu', [False, True])
def test_only_spare_first_build_can_be_reserved(root, monkeypatch, capsys, gpu):
    from experiments.papers import worker_queue
    from slurm_scripts import papers_views, queue_ledgers as queue

    general = dict(id='8', name=worker_queue.prefix(root) + '3600',
                   cluster='arc', state='PD', reason='Priority')
    jobs = [general, dict(general, id='9', reason='JobHeldUser'), dict(general, id='10', state='R'),
            dict(general, id='11', name=worker_queue.prefix(root / 'earlier') + '3600')]
    monkeypatch.setattr(queue, 'my_jobs', lambda strict: jobs)
    before = snapshot(root)
    with pytest.raises(ValueError, match='1 first builds available'):
        papers_views._requests(queue, root, 2, gpu=gpu)
    assert papers_views._requests(queue, root, 1, gpu=gpu)[0][0] == 'logd'
    papers_views.report(queue, root, jobs)
    out = capsys.readouterr().out
    assert '1 available on ARC CPU' in out and '1 of the available builds' in out
    jobs.append(dict(general, id='12', state='CF'))
    with pytest.raises(ValueError, match='0 first builds available'):
        papers_views._requests(queue, root, 1, gpu=gpu)
    assert before == snapshot(root)


def test_waiting_worker_needs_a_build_only_if_other_work_cannot_fit(root, monkeypatch):
    from experiments.papers import worker_queue
    from slurm_scripts import papers_views, queue_ledgers as queue

    jobs = [dict(id='8', name=worker_queue.prefix(root) + '3600', cluster='arc', state='PD')]
    current, settings, pending = papers_views._snapshot(queue, root)
    work = [(current.row('logd'), dict(name='search_pruned'), 'search_f0')]
    monkeypatch.setattr(queue, 'papers_candidates', lambda *args: work)
    for seconds, needed in [(3600, 1), (3599, 1), (3300, 1), (3299, 0)]:
        monkeypatch.setattr(current, 'required_wall', lambda *args: seconds)
        available, reserved = papers_views._available(queue, current, settings, pending, jobs)
        assert available == ['logd', 'caco2'] and reserved == needed
    jobs[0]['name'] = worker_queue.prefix(root) + '300'
    assert papers_views._available(queue, current, settings, pending, jobs)[1] == 0


def test_reservation_cannot_use_the_setup_allowance(root, monkeypatch):
    from slurm_scripts import queue_ledgers as queue

    monkeypatch.setattr(queue, 'run', lambda *a, **kw: pytest.fail('Unexpected Slurm call'))
    with pytest.raises(SystemExit, match='more than 300 seconds'):
        queue.main(args(root, 1, wall='00:05:00'))


def test_named_reservation_waits_for_a_general_batch(root, monkeypatch):
    from experiments.papers import resources
    from slurm_scripts import papers_views, queue_ledgers as queue

    monkeypatch.setattr(papers_views, '_checked_commands', lambda *a: ([], []))
    monkeypatch.setattr(queue, 'run', lambda *a, **kw: pytest.fail('Unexpected Slurm call'))
    with resources.worker_submissions(root) as acquired:
        assert acquired
        with pytest.raises(SystemExit, match='Another batch'):
            queue.main(args(root, 1))


@pytest.mark.parametrize('gpu', [False, True])
def test_repeating_the_preview_cannot_submit_the_next_task(root, monkeypatch, capsys, gpu):
    from slurm_scripts import queue_ledgers as queue

    cluster = 'htc' if gpu else 'arc'
    jobs = []
    monkeypatch.setattr(queue, 'probe', lambda **kw: [])
    monkeypatch.setattr(queue, 'choose', lambda _: {cluster: dict(partition='medium')})
    monkeypatch.setattr(queue, 'my_jobs', lambda **kw: jobs)

    def scheduler(cmd, **kwargs):
        assert cmd[0] == 'sbatch'
        if '--test-only' in cmd:
            return 0, 'Job 1 to start at 2026-12-18T12:00:00'
        assert '--parsable' in cmd
        jobs.append(dict(name=job_name(' '.join(cmd)), id='8', cluster=cluster, state='PD'))
        return 0, f'8;{cluster}'

    monkeypatch.setattr(queue, 'run', scheduler)
    queue.main(args(root, 1, cluster) + ['--dry-run'] + (['--gpu'] if gpu else []))
    line, = [line for line in capsys.readouterr().out.splitlines() if line.startswith('python3 ')]
    command = shlex.split(line)[2:]
    assert '--preview-id' in command and ('--gpu' in command) == gpu
    with pytest.raises(SystemExit, match='differ from the preview'):
        queue.main(['00:59:00' if arg == '11:59:00' else arg for arg in command])
    assert not jobs
    queue.main(command)
    assert len(jobs) == 1
    with pytest.raises(SystemExit, match='differ from the preview'):
        queue.main(command)
    assert len(jobs) == 1


def test_worker_claims_are_blocked_only_for_final_check_and_submission(root, monkeypatch):
    import fcntl
    from types import SimpleNamespace
    from slurm_scripts import papers_views, queue_ledgers

    observed = []

    def check(point):
        with (root / 'view_claims.lock').open('a+b') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                observed.append((point, 'held'))
            else:
                observed.append((point, 'free'))

    def jobs(*, strict):
        assert strict
        check('jobs')
        return []

    def fake_submit(command, **kwargs):
        assert command[0] == 'sbatch'
        check(command[1])
        if command[1] == '--parsable':
            assert kwargs['timeout'] == 30
            return 0, '81;arc'
        return 0, 'Job 81 to start at 2026-12-18T00:00:01'

    monkeypatch.setattr(queue_ledgers, 'my_jobs', jobs)
    monkeypatch.setattr(queue_ledgers, 'run', fake_submit)
    monkeypatch.setattr(queue_ledgers, 'probe', lambda **kw: [])
    monkeypatch.setattr(queue_ledgers, 'choose', lambda _: {'arc': {'partition': 'short'}})
    options = SimpleNamespace(run=root, n=1, gpu=False, cluster='arc', time='00:59:00', dry_run=False)
    before = snapshot(root)
    papers_views.submit(options, queue_ledgers)
    assert snapshot(root) == before
    assert observed == [('jobs', 'free'), ('--test-only', 'free'),
                        ('jobs', 'held'), ('--parsable', 'held')]


@pytest.mark.parametrize('cluster,expected', [('arc', 1), ('htc', 2)])
def test_generic_count_respects_the_cluster_of_a_live_claim(root, monkeypatch, cluster, expected):
    from slurm_scripts import queue_ledgers

    current = ledger.PapersLedger(root)
    with current.locked():
        current.row('logd')['claim'] = {'job': 'arc:101:node:17'}
    monkeypatch.setattr(queue_ledgers, 'run', lambda *a, **kw: pytest.fail('Unexpected Slurm call'))
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda strict: [
        dict(name='kp', cluster=cluster, id='101', state='R')])
    assert queue_ledgers.papers_available(root) == ([0] * expected, 0)


@pytest.mark.parametrize('second', ['timeout', 'empty', 'wrong_cluster'])
def test_slow_scheduler_cannot_hide_an_unconfirmed_submission(root, monkeypatch, capsys, second):
    import subprocess
    from types import SimpleNamespace
    from experiments.papers.resources import view_reservations
    from slurm_scripts import papers_views, queue_ledgers

    def stall(cmd, *, timeout, **kwargs):
        assert timeout == 30
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(queue_ledgers.subprocess, 'run', stall)
    for command in (['squeue'], ['sinfo'], ['sbatch', '--test-only']):
        rc, reply = queue_ledgers.run(command)
        assert rc and '30 seconds' in reply
    options = SimpleNamespace(run=root, n=2, gpu=False, dry_run=False)
    tasks = [('logd', 'a'), ('caco2', 'b')]
    commands = [(['sbatch', '--parsable', '--clusters=arc', task], {}, task) for task, _ in tasks]
    monkeypatch.setattr(papers_views, '_checked_commands', lambda *args: (tasks, commands))
    monkeypatch.setattr(papers_views, '_requests', lambda *args, **kwargs: tasks)

    def slow_second_job(cmd, **kwargs):
        if cmd[-1] == 'logd':
            return SimpleNamespace(returncode=0, stdout='101;arc', stderr='')
        if second != 'timeout':
            reply = '' if second == 'empty' else '102;htc'
            return SimpleNamespace(returncode=0, stdout=reply, stderr='')
        return stall(cmd, **kwargs)

    monkeypatch.setattr(queue_ledgers.subprocess, 'run', slow_second_job)
    with pytest.raises(SystemExit, match='Slurm confirmed 1 job.*Unconfirmed submission for caco2'):
        papers_views.submit(options, queue_ledgers)
    assert 'Submitted 101;arc' in capsys.readouterr().out
    with view_reservations(root) as acquired:
        assert acquired


def test_each_view_job_checks_one_named_task_before_any_submission(tmp_path, root):
    before = snapshot(root)
    _, preview = fake(tmp_path, *args(root), '--dry-run')
    assert not submitted(preview)
    assert snapshot(root) == before
    assert not (root / 'view_claims.lock').exists()
    _, calls = fake(tmp_path, *args(root))
    jobs = submitted(calls)
    assert len(jobs) == 2 and len(set(map(job_name, jobs))) == 2
    checked = calls[:calls.index(jobs[0])]
    for task, job in zip(('logd', 'caco2'), jobs):
        assert '--clusters=arc -p short --time=11:59:00' in job
        assert f'papers_worker.sh --run {root}' in job
        for option in (f'--dataset {task}', '--stage reps', '--unit reps', '--max-units 1', '--no-sync'):
            assert option in job
        probe = job.replace('--parsable', '--test-only', 1)
        assert probe in preview and probe in checked
    assert snapshot(root) == before
    assert ledger.CURRENT_PAPERS_FILE.read_text() == 'tests/results/earlier\n'


@pytest.mark.parametrize('cluster,state', [('arc', 'R'), ('htc', 'PD')])
def test_jobs_on_either_cluster_reserve_only_the_matching_task_and_run(tmp_path, root, cluster, state):
    _, calls = fake(tmp_path, *args(root, 1))
    first = job_name(submitted(calls)[0])
    occupied = f'''#!/bin/bash
case "$*" in *clusters={cluster}*) echo "70|{first}|{state}|Priority|64G|(null)|short|stat-ecr" ;; esac
'''
    _, calls = fake(tmp_path, *args(root), squeue=occupied, expect=1)
    assert not submitted(calls)
    _, calls = fake(tmp_path, *args(root, 1), squeue=occupied)
    assert len(submitted(calls)) == 1 and '--dataset caco2' in submitted(calls)[0]
    other = make_run(tmp_path.resolve() / 'another')
    _, calls = fake(tmp_path, *args(other, 1, 'htc', '23:59:00'), '--gpu',
                    sinfo=GPU_NODES, squeue=occupied)
    job, = submitted(calls)
    assert '--clusters=htc' in job and '--time=23:59:00' in job and '--gres=gpu:1' in job
    assert 'KIRBY_PAPERS_GPU=1' in job and '--exclude=htc-g011' in job
    assert '--dataset logd' in job and job_name(job) != first


def test_no_partial_batch_if_second_worker_has_no_start(tmp_path, root):
    batch = FAKE_SBATCH.replace('case "$*" in', '''case "$*" in
    *--test-only*papers_worker.sh*--dataset*caco2*) echo "no estimate"; exit 0 ;;
''', 1)
    _, calls = fake(tmp_path, *args(root), sbatch=batch, expect=1)
    assert any('papers_worker.sh' in line and '--dataset caco2' in line for line in calls)
    assert not submitted(calls)


def test_no_extra_jobs_or_fallback_to_another_cluster(tmp_path, root):
    _, calls = fake(tmp_path, *args(root, 3), expect=1)
    assert not submitted(calls)
    batch = FAKE_SBATCH.replace('case "$*" in', 'case "$*" in *clusters=arc*) exit 1 ;;', 1)
    _, calls = fake(tmp_path, *args(root), sbatch=batch, expect=1)
    assert not submitted(calls)


def test_unavailable_job_listing_on_other_cluster_blocks_submission(tmp_path, root):
    queue = '#!/bin/bash\ncase "$*" in *clusters=htc*) exit 1 ;; esac\n'
    _, calls = fake(tmp_path, *args(root), squeue=queue, expect=1)
    assert not submitted(calls)


def test_job_appearing_while_probing_prevents_duplicate_batch(tmp_path, root):
    queue = r'''#!/bin/bash
case "$*" in *clusters=htc*)
  name=$(sed -n 's/.*--job-name=\(kpv_[0-9a-f]*\) .*--dataset logd .*/\1/p' "$CALLS")
  if [ -n "$name" ]; then
    echo "70|$name|PD|Priority|64G|(null)|short|stat-ecr"
  fi ;;
esac
'''
    _, calls = fake(tmp_path, *args(root), squeue=queue, expect=1)
    assert any('papers_worker.sh' in line and '--dataset logd' in line for line in calls)
    assert not submitted(calls)


def test_delayed_worker_rechecks_the_named_unit_without_spending_an_attempt(tmp_path, root, monkeypatch):
    from slurm_scripts import papers_views, queue_ledgers

    _, calls = fake(tmp_path, *args(root, 1))
    job, = submitted(calls)
    key = re.search(r'KIRBY_VIEW_REQUEST=([0-9a-f]{64})', job)[1]
    command = papers_views.worker_args(root, 'logd')
    monkeypatch.setattr(queue_ledgers, 'REPO', tmp_path)
    monkeypatch.setattr(queue_ledgers, 'run', lambda *a, **k: pytest.fail('Unexpected scheduler query'))
    papers_views.check_on_allocation(command, queue_ledgers, key)
    with pytest.raises(ValueError):
        papers_views.check_on_allocation(papers_views.worker_args(root, 'caco2'), queue_ledgers, key)
    path = root / 'ledger.json'
    saved = json.loads(path.read_text())
    step = ledger.PapersLedger.stage_of(saved['rows']['logd'], 'reps')
    step['units']['reps']['attempts'] = 1
    path.write_text(json.dumps(saved))
    before = snapshot(root)
    with pytest.raises(ValueError):
        papers_views.check_on_allocation(command, queue_ledgers, key)
    assert snapshot(root) == before


@pytest.mark.parametrize('status', ['pending', 'failed', 'running'])
def test_new_jobs_cannot_spend_a_second_attempt(tmp_path, root, status):
    path = root / 'ledger.json'
    saved = json.loads(path.read_text())
    step = ledger.PapersLedger.stage_of(saved['rows']['logd'], 'reps')
    step['status'] = 'running'
    step['units']['reps'].update(status=status, attempts=1, job='htc:88:host:1',
                                 started='2026-11-07T22:20:04')
    path.write_text(json.dumps(saved))
    before = snapshot(root)
    history = '#!/bin/bash\necho "88|TIMEOUT|short|2026-11-07T22:00:00|2026-11-08T08:00:00"\n'
    _, calls = fake(tmp_path, *args(root, 1), sacct=history)
    job, = submitted(calls)
    assert '--dataset caco2' in job
    assert snapshot(root) == before


@pytest.mark.parametrize('damage', ['missing', 'shared', 'missing_link', 'foreign_link'])
def test_no_jobs_with_missing_or_foreign_view_cache(tmp_path, root, damage):
    target = root / ('cache_pruned/rep_cache' if damage.endswith('link') else 'cache/rep_cache')
    target.rename(root / 'original')
    if damage in ('shared', 'foreign_link'):
        earlier = tmp_path / 'earlier/rep_cache'
        earlier.mkdir(parents=True)
        target.symlink_to(earlier, target_is_directory=True)
    before = snapshot(root)
    _, calls = fake(tmp_path, *args(root), expect=1)
    assert not submitted(calls)
    assert snapshot(root) == before


@pytest.mark.parametrize('flag', ['worker_smoke', 'paper3_smoke'])
def test_production_jobs_cannot_use_a_smoke_run(tmp_path, root, flag):
    path = root / ledger.SETTINGS_NAME
    settings = json.loads(path.read_text())
    settings[flag] = True
    path.write_text(json.dumps(settings))
    before = snapshot(root)
    _, calls = fake(tmp_path, *args(root), expect=1)
    assert not submitted(calls)
    assert snapshot(root) == before


@pytest.mark.parametrize('missing', ['--papers-only', '--run', '--step', '--time'])
def test_explicit_scope_and_resources_required(tmp_path, root, missing):
    command = args(root)
    i = command.index(missing)
    del command[i:i + (1 if missing == '--papers-only' else 2)]
    _, calls = fake(tmp_path, *command, expect=2)
    assert not calls


@pytest.mark.parametrize('wall', ['00:00:00', '11:60:00'])
def test_positive_valid_wall_required(tmp_path, root, wall):
    _, calls = fake(tmp_path, *args(root, wall=wall), expect=2)
    assert not calls


@pytest.mark.parametrize('change', ['prior_attempt', 'other_claim', 'wrong_task', 'revised_views',
                                    'smoke_run', 'prior_log', 'generic_worker', 'wrong_step'])
def test_first_build_checked_again_under_ledger_lock(root, monkeypatch, change):
    from experiments.papers import representation_cache as views

    current = ledger.PapersLedger(root)
    settings = current.settings()
    key = views.first_build_request(root, settings, 'logd')
    monkeypatch.setenv('KIRBY_VIEW_REQUEST', key)
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *a: pytest.fail('Checked another job'))
    task, step = 'logd', 'reps'
    with current.locked():
        row = current.row(task)
        work = current.stage_of(row, 'reps')['units']['reps']
        if change == 'prior_attempt':
            work['attempts'] = 1
        elif change == 'other_claim':
            row['claim'] = {'job': 'htc:42'}
        elif change == 'wrong_task':
            task = 'caco2'
        elif change == 'revised_views':
            monkeypatch.setattr(views, 'required_views', lambda task: ['changed'])
        elif change == 'smoke_run':
            (root / ledger.SETTINGS_NAME).write_text(json.dumps(dict(settings, worker_smoke=True)))
        elif change == 'prior_log':
            work['log'] = 'earlier.log'
        elif change == 'generic_worker':
            task = None
        elif change == 'wrong_step':
            step = 'search_pruned'
        before = json.dumps(current.state, sort_keys=True)
        assert current.claim('arc:44', 'host', task, 64, step, 'reps') is None
        assert json.dumps(current.state, sort_keys=True) == before


def test_first_build_cannot_retry_or_reclaim_an_unrelated_worker(root, monkeypatch):
    from experiments.papers import representation_cache as views

    current = ledger.PapersLedger(root)
    key = views.first_build_request(root, current.settings(), 'logd')
    monkeypatch.setenv('KIRBY_VIEW_REQUEST', key)
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *a: pytest.fail('Checked another job'))
    with current.locked():
        other = current.stage_of(current.row('caco2'), 'reps')['units']['reps']
        other.update(status='running', attempts=ledger.L_mod.MAX_ATTEMPTS_STALE, job='htc:42')
        assert current.claim('arc:44', 'host', 'logd', 64, 'reps', 'reps') == 'logd'
        assert other['status'] == 'running'
    with current.locked():
        row = current.row('logd')
        stage, units = current.work_stage(row, 64, 'reps', 'reps')
        assert units == ['reps']
        # A competing job starts and fails between the claim and the start.
        stage['units']['reps'].update(status='failed', attempts=1, job='htc:43')
        assert not current.work_stage(row, 64, 'reps', 'reps')[1]
        assert stage['units']['reps']['attempts'] == 1


def test_malformed_job_listing_stops_the_batch(tmp_path, root):
    out, calls = fake(tmp_path, *args(root), squeue='#!/bin/bash\necho "70|kpv_shortened|PD"\n', expect=1)
    assert 'Incomplete job listing' in out and not submitted(calls)


def test_view_check_separates_queued_tasks_and_gpu_candidates_without_submitting(tmp_path, root):
    from experiments.papers.resources import view_job_name
    from _papers_search_fixture import write_views

    check = ['check', '--views', '--summary', '--run', str(root)]
    before = snapshot(root)
    out, calls = fake(tmp_path, *check)
    assert '2 available on ARC CPU' in out and '2 of the available builds' in out
    assert 'logd | missing GPU-capable views |' in out
    assert 'ecfp4' not in out
    assert not submitted(calls)
    write_views(ledger.read_settings(root), 'caco2')
    job = view_job_name(root, 'logd')
    queue = f'#!/bin/bash\necho "70|{job}|PD|Priority|64G|(null)|short|stat-ecr"\n'
    out, calls = fake(tmp_path, *check, '--gpu', sinfo=GPU_NODES, squeue=queue)
    assert '1 available on ARC CPU | 1 already queued | 0 of the available builds' in out
    assert not submitted(calls)
    assert snapshot(root) == before


def test_use_arc_by_default_and_htc_gpu_only_for_missing_neural_views(tmp_path, root):
    from _papers_search_fixture import write_views

    command = args(root, 1, wall='23:59:00')
    i = command.index('--cluster')
    del command[i:i+2]
    _, calls = fake(tmp_path, *command)
    assert all('--clusters=arc' in c and '--gres' not in c for c in calls)
    settings = ledger.read_settings(root)
    for task in ('logd', 'caco2'):
        write_views(settings, task)
        if task == 'logd':
            _, calls = fake(tmp_path, *command, '--gpu', sinfo=GPU_NODES)
            job, = submitted(calls)
            assert '--dataset caco2' in job and 'KIRBY_PAPERS_GPU=1' in job
            assert job.replace('--parsable', '--test-only') in calls
            assert all('--clusters=htc' in c and '--gres=gpu:1' in c for c in calls)
        else:
            _, calls = fake(tmp_path, *command, '--gpu', sinfo=GPU_NODES, expect=1)
            assert not submitted(calls)
    for more in (['--cluster', 'arc', '--gpu'], ['--cluster', 'htc']):
        _, calls = fake(tmp_path, *command, *more, expect=2)
        assert not calls
