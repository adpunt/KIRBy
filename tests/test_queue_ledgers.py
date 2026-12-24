"""queue_ledgers.py and the setup.sh redirect, against a fake sbatch, squeue and scontrol.

Run: python -m pytest tests/test_queue_ledgers.py -q
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / 'tests/slurm_scripts/queue_ledgers.py'

FAKE_SINFO = r'''#!/bin/bash
case "$*" in
  *"%c %m %N"*) echo "16 131072 a1" ;;
  *"%N %c %m %e %t %C"*) echo "a1 16 131072 N/A idle 0/16/0/16" ;;
  *) echo "short*|up|12:00:00|a1|16|131072|idle"
     echo "medium|up|2-00:00:00|a2|16|131072|mix"
     echo "long|up|30-00:00:00|a3|64|262144|alloc"
     echo "interactive|up|04:00:00|a4|16|131072|idle"
     echo "devel|up|00:10:00|a5|16|131072|idle" ;;
esac
'''
FAKE_SBATCH = r'''#!/bin/bash
echo "sbatch $*" >> "$CALLS"
case "$*" in
  *--test-only*)
    case "$*" in
      *interactive*|*devel*) d=2026-11-06T06:00:00 ;;
      *"-p long "*) d=2026-11-08T08:00:00 ;;
      *clusters=arc*medium*47:59:00*) d=2026-11-07T10:00:00 ;;
      *clusters=arc*medium*23:59:00*) d=2026-11-07T08:00:00 ;;
      *clusters=arc*short*11:59:00*)                d=2026-11-06T10:00:00 ;;
      *clusters=htc*medium*47:59:00*) d=2026-11-06T09:00:00 ;;
      *clusters=htc*medium*23:59:00*) d=2026-11-06T08:00:00 ;;
      *clusters=htc*short*)                echo "sbatch: error: invalid partition" >&2; exit 1 ;;
    esac
    echo "sbatch: Job 1 to start at $d using 8 processors on nodes n1 in partition p" >&2 ;;
  *) echo 555 ;;
esac
'''
FAKE_SQUEUE = r'''#!/bin/bash
case "$*" in
  *clusters=arc*)
    echo "CLUSTER: arc"
    echo "101|x_complexity_qm9|PD|JobHeldUser|128G|(null)|short"
    echo "102|opig_ginkgo|PD|JobHeldUser|64G|afterany:101(unfulfilled)|medium"
    echo "103|x_similarity_logd|PD|JobHeldUser|128G|(null)|short"
    echo "104|x_complexity_logd|PD|Priority|128G|(null)|short"
    echo "105|bash|R|None|32G|(null)|short" ;;
  *) echo "CLUSTER: htc"; echo "201|kp_qm9|PD|Priority|64G|(null)|long" ;;
esac
'''
FAKE_SCONTROL = '#!/bin/bash\necho "scontrol $*" >> "$CALLS"\n'


def fake(tmp_path, *args, sinfo=FAKE_SINFO, sbatch=FAKE_SBATCH, scontrol=FAKE_SCONTROL,
         squeue=FAKE_SQUEUE, sacct='#!/bin/bash\nexit 1', shell=False, papers=False, expect=0):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir(exist_ok=True)
    for name, body in (('sbatch', sbatch), ('squeue', squeue), ('sacct', sacct), ('scontrol', scontrol),
                       ('sinfo', sinfo), ('sshare', '#!/bin/bash\nexit 0'),
                       ('sacctmgr', '#!/bin/bash\nexit 0')):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    calls = tmp_path / 'calls'
    calls.write_text('')
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", CALLS=str(calls), USER='me')
    scripts = tmp_path / 'tests/slurm_scripts'
    scripts.mkdir(parents=True, exist_ok=True)
    for path in (SCRIPT, SCRIPT.with_name('where_to_submit.sh'), SCRIPT.with_name('submit_papers_workers.sh')):
        (scripts / path.name).write_text(path.read_text())
    cmd = ['bash', str(scripts / 'where_to_submit.sh')] if shell else [sys.executable, str(scripts / SCRIPT.name)]
    if papers:
        env['DRY'] = '0'
        cmd = ['bash', str(scripts / 'submit_papers_workers.sh')]
    r = subprocess.run([*cmd, *args], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == expect, r.stderr
    logged = calls.read_text().splitlines()
    for request in logged + r.stdout.splitlines():
        if not request.startswith(('sbatch ', 'srun ')):
            continue
        parts = request.split()
        assert ('--clusters=arc' in parts) != ('--clusters=htc' in parts)
        assert request.count('htc-g011') == int('--clusters=htc' in parts)
        assert not any(k.startswith(('--account', '--nodelist', '-w')) for k in parts)
    return r.stdout + r.stderr, logged


def test_check_submits_nothing_and_shows_estimates(tmp_path):
    out, calls = fake(tmp_path, 'check')
    assert calls and all('--test-only' in c for c in calls)
    assert 'htc long job 201 kp_qm9 PD Priority' in out
    assert '2026-11-06 10:00:00' in out and 'invalid partition' in out
    assert 'arc: 1 running, 1 waiting, 3 held' in out


def test_short_account_report_has_no_effect_on_job_selection(tmp_path):
    queue = '''#!/bin/bash
case "$*" in *"%P|%a"*) ;; *) exit 3 ;; esac
case "$*" in
*clusters=htc*)
    echo "201|kp_1|PD|Priority|64G|(null)|short|stat-ecr"
    echo "202|kp_2|PD|Priority|64G|(null)|short|stat-ecr"
    echo "203|something|R|None|64G|(null)|long|stat-cadd";;
esac
'''
    out, calls = fake(tmp_path, 'check', '--summary', squeue=queue)
    assert 'htc stat-ecr short PD Priority 2 jobs' in out
    assert 'htc stat-cadd long R None 1 job' in out
    assert 'kp_1' not in out
    assert out.count('takes this') == 1 and 'comparison' in out
    full, normal = fake(tmp_path, 'check', squeue=queue)
    assert 'kp_1 PD Priority account stat-ecr' in full
    assert calls == normal
    assert calls and all('--test-only' in c and '--account' not in c for c in calls)


def test_probes_and_jobs_ignore_inherited_batch_requests(tmp_path, monkeypatch):
    monkeypatch.setenv('SBATCH_ACCOUNT', 'other')
    monkeypatch.setenv('SBATCH_HOLD', '1')
    monkeypatch.setenv('SBATCH_CONSTRAINT', 'other')
    sbatch = FAKE_SBATCH.replace('case "$*" in', '''
        [ -z "${SBATCH_ACCOUNT:-}${SBATCH_HOLD:-}${SBATCH_CONSTRAINT:-}" ] || exit 1
        case "$*" in''', 1)
    out, calls = fake(tmp_path, 'submit', '1', sbatch=sbatch)
    assert 'submitted 555' in out
    assert any('--test-only' in c for c in calls)
    assert len([c for c in calls if '--test-only' not in c]) == 1


def test_papers_only_dry_run_exclusion_and_association(tmp_path):
    script = SCRIPT.with_name('submit_papers_workers.sh')
    env = dict(os.environ, DRY='1')
    for cluster in ('arc', 'htc'):
        cmd = ['bash', str(script), '2', '--dataset', 'logd', '--', f'--clusters={cluster}']
        for extra in ([], ['--exclude=htc-g011'], ['--exclude', 'other'], ['-xother'],
                      ['--exclude=other,htc-g011'], ['-xhtc-g011,other']):
            result = subprocess.run(cmd + extra, env=env, cwd=tmp_path, text=True,
                                    capture_output=True, check=True)
            lines = result.stdout.splitlines()
            assert len(lines) == 2
            for line in lines:
                assert line.count('htc-g011') == int(cluster == 'htc')
                assert '--account' not in line
                excluded = ['htc-g011'] if cluster == 'htc' else []
                if 'other' in ' '.join(extra):
                    excluded.append('other')
                assert [k for k in line.split() if k.startswith('--exclude')] == (
                    ['--exclude=' + ','.join(excluded)] if excluded else [])
        for flag in ('--account=test', '-Atest'):
            blocked = subprocess.run(cmd + [flag], env=env, cwd=tmp_path, text=True,
                                     capture_output=True)
            assert blocked.returncode == 2 and not blocked.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('arguments, cluster', [
    (['-Mhtc'], 'htc'), (['--clusters', 'arc'], 'arc'), (['-M', 'htc'], 'htc'),
    ([], 'arc'),
])
def test_papers_launcher_uses_only_the_selected_cluster(tmp_path, monkeypatch, arguments, cluster):
    monkeypatch.delenv('SLURM_CLUSTERS', raising=False)
    monkeypatch.delenv('SLURM_CLUSTER_NAME', raising=False)
    monkeypatch.setenv('SBATCH_NODELIST', 'old_node')
    monkeypatch.setenv('SBATCH_EXCLUDE', 'htc-g011')
    sbatch = FAKE_SBATCH.replace('case "$*" in', '''
        [ -z "${SBATCH_NODELIST:-}${SBATCH_EXCLUDE:-}" ] || exit 1
        case "$*" in''', 1)
    out, calls = fake(tmp_path, '1', '--', *arguments, '-p', 'medium', papers=True,
                      scontrol='#!/bin/bash\necho "ClusterName = arc"', sbatch=sbatch)
    assert 'submitted 555' in out
    assert len(calls) == 2
    assert all(f'--clusters={cluster}' in c for c in calls)
    assert calls[0].replace('--test-only', '--parsable') == calls[1]


def test_secondary_launcher_prefers_arc_and_reserves_htc_for_gpu_requests(tmp_path, monkeypatch):
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'htc')
    monkeypatch.setenv('SLURM_CLUSTERS', 'htc')
    _, calls = fake(tmp_path, '1', '--', '-p', 'medium', papers=True)
    assert calls and all('clusters=arc' in c for c in calls)
    for args in (['--gres=gpu:1'], ['--gres', 'gpu:1'], ['--gpus', '1']):
        _, calls = fake(tmp_path, '1', '--', '-p', 'medium', *args, papers=True)
        assert calls and all('clusters=htc' in c and 'htc-g011' in c for c in calls)
        _, calls = fake(tmp_path, '1', '--', '-p', 'medium', '--clusters=arc', *args,
                        papers=True, expect=2)
        assert not calls


def test_cpu_jobs_use_arc_even_when_htc_would_start_earlier(tmp_path):
    _, calls = fake(tmp_path, 'submit', '5')
    jobs = [c for c in calls if '--test-only' not in c]
    assert len(jobs) == 5
    arc = [c for c in jobs if 'clusters=arc' in c]
    htc = [c for c in jobs if 'clusters=htc' in c]
    assert len(arc) == 5 and not htc
    # arc: short starts 24 hours sooner than the full wall, so short.
    assert all('-p short --time=11:59:00' in c for c in arc)
    assert all('htc-g011' not in c for c in arc)
    for c in jobs:
        assert '--account' not in c and '--dataset' not in c
        assert '--cpus-per-task=8' in c and '--mem=64G' in c and '--job-name=kl' in c
        assert c.endswith('ledgers_worker.sh')


def papers_fixture(tmp_path, gates):
    sys.path.insert(0, str(REPO / 'tests'))
    from experiments.papers import plan, ledger

    root = tmp_path / 'tests/results/live'
    root.mkdir(parents=True, exist_ok=True)
    # The standalone launcher lives in a temporary checkout with a private pointer.
    source = tmp_path / 'tests/experiments'
    if not source.exists():
        source.symlink_to(REPO / 'tests/experiments', target_is_directory=True)
    (root.parent / 'CURRENT_PAPERS').write_text('tests/results/live\n')
    settings = ledger.default_settings(root / 'cache', None)
    from _papers_search_fixture import write_views
    write_views(settings, 'logd')
    settings['open'].update(gates)
    (root / 'RUN_SETTINGS.json').write_text(json.dumps(settings))
    rows = plan.build_rows(['logd'])
    steps = {s['name']: s for s in rows['logd']['stages']}
    steps['reps']['status'] = 'done'
    steps['reps']['units']['reps']['status'] = 'ok'
    rows['logd']['stages'].append(plan.OP._stage('search_full', ['search_f0']))
    for i, status, attempts in [(1, 'running', 3), (2, 'failed', 1),
                                (3, 'failed', 2), (4, 'running', 4)]:
        steps['search_pruned']['units'][f'search_f{i}'].update(status=status, attempts=attempts)
    (root / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows=rows)))
    return root


def test_named_run_never_falls_back_to_older_pointer(tmp_path):
    root = papers_fixture(tmp_path, {'search_pruned': True})
    pointer = root.parent / 'CURRENT_PAPERS'
    pointer.write_text('does-not-exist\n')
    before = {p: p.read_bytes() for p in (pointer, root / 'ledger.json', root / 'RUN_SETTINGS.json')}
    args = ('--run', str(root))
    out, calls = fake(tmp_path, 'submit', '1', '--papers-only', *args, '--dry-run')
    assert f'papers_worker.sh --run {root}' in out
    assert calls and all('--test-only' in c for c in calls)
    out, _ = fake(tmp_path, 'check', *args, '--summary')
    assert str(root) in out and 'could not read' not in out
    out, calls = fake(tmp_path, 'estimate', *args)
    assert 'search_pruned' in out and str(root) in out and 'screening ledger' not in out and not calls
    assert before == {p: p.read_bytes() for p in before}
    pointer.write_text('tests/results/live\n')
    for command, code in [(('submit', '1', *args), 2), (('submit', '1', '--papers-only', '--run', ''), 2),
                          (('submit', '1', '--papers-only', '--run', 'missing'), 1),
                          (('estimate', '--run', 'missing'), 1), (('check', '--run', 'missing'), 1)]:
        _, calls = fake(tmp_path, *command, expect=code)
        assert not calls


def test_papers_only_uses_measured_starts_without_sleep(tmp_path):
    root = papers_fixture(tmp_path, {'search_pruned': True, 'search_full': True})
    out, calls = fake(tmp_path, 'submit', '4', '--papers-only')
    assert '4 jobs requested for 2 eligible units' in out
    assert 'Excluded 2 units marked running' in out and 'audit --jobs' in out
    assert all(('htc-g011' in c) == ('--clusters=htc' in c) for c in calls)
    jobs = [c for c in calls if '--test-only' not in c]
    assert len(jobs) == 4
    for index, job in enumerate(jobs):
        assert job.endswith(f'papers_worker.sh --run {root}')
        assert 'KW_SLEEP=0' in job and 'ledgers_worker.sh' not in job
        assert ('--begin=' not in job if not index else f'--begin=now+{10 * index}seconds' in job)
        assert '--clusters=arc -p short --time=11:59:00' in job


def test_papers_only_no_work_or_unverified_delay_submits_nothing(tmp_path):
    args = ('submit', '2', '--papers-only', '--long')
    root = papers_fixture(tmp_path, {'search_pruned': 1, 'search_full': True})
    out, calls = fake(tmp_path, *args, expect=1)
    assert 'No eligible' in out and not calls
    papers_fixture(tmp_path, {'full_check': True, 'paper3': True})
    out, calls = fake(tmp_path, *args, expect=1)
    assert 'No eligible' in out and not calls
    papers_fixture(tmp_path, {'search_pruned': True, 'full_check': True, 'paper3': True})
    out, calls = fake(tmp_path, *args, '--dry-run')
    assert '2 eligible units' in out and f'papers_worker.sh --run {root}' in out
    assert calls and all('--test-only' in c for c in calls)
    assert not (tmp_path / 'logs').exists()
    rejected = FAKE_SBATCH.replace('*--test-only*)', '*--begin=*) exit 1 ;;\n  *--test-only*)')
    out, calls = fake(tmp_path, *args, sbatch=rejected, expect=1)
    assert 'Cannot verify delayed starts' in out and all('--test-only' in c for c in calls)
    _, calls = fake(tmp_path, *args, '--paper3-smoke', str(root), expect=2)
    assert not calls


def test_queue_reads_running_plan_before_reduced_comparisons(tmp_path):
    root = papers_fixture(tmp_path, {'search_pruned': True})
    files = root / 'RUN_SETTINGS.json', root / 'ledger.json'
    settings, state = (json.loads(f.read_text()) for f in files)
    del settings['open']['reduced_check']
    files[0].write_text(json.dumps(settings))
    # A partly updated plan must still fail the same check.
    out, calls = fake(tmp_path, 'status', '--run', str(root), expect=1)
    assert 'Outdated Papers settings' in out and not calls
    task = state['rows']['logd']
    task['stages'] = [s for s in task['stages'] if s['name'] != 'reduced_check']
    files[1].write_text(json.dumps(state))
    saved = [f.read_bytes() for f in files]
    out, calls = fake(tmp_path, 'status', '--run', str(root))
    assert 'search_pruned | 0 | 2 | 2 | 0 | 1' in out and not calls
    assert [f.read_bytes() for f in files] == saved
    del settings['open']['paper2']
    files[0].write_text(json.dumps(settings))
    out, calls = fake(tmp_path, 'status', '--run', str(root), expect=1)
    assert 'Outdated Papers settings' in out and not calls


def test_papers_only_rejects_ineligible_or_outdated_runs_before_slurm(tmp_path):
    root = papers_fixture(tmp_path, {'search_pruned': True})
    path = root / 'ledger.json'
    original = path.read_text()
    for change in ('memory', 'running', 'missing', 'unknown', 'old'):
        state = json.loads(original)
        row = state['rows']['logd']
        if change == 'memory':
            row['mem'] = 'big'
        elif change == 'running':
            units = next(s for s in row['stages'] if s['name'] == 'search_pruned')['units']
            for u in units.values():
                u.update(status='running', attempts=1)
        elif change == 'missing':
            row['stages'] = [s for s in row['stages'] if s['name'] != 'full_check']
        elif change == 'unknown':
            state['rows']['unknown'] = None
        else:
            del row['claim']
        path.write_text(json.dumps(state))
        before = path.read_bytes()
        out, calls = fake(tmp_path, 'submit', '2', '--papers-only', expect=1)
        assert 'Nothing submitted' in out and not calls and path.read_bytes() == before
        if change == 'running':
            assert 'Excluded 5 units marked running' in out and 'audit --jobs' in out
        if change == 'unknown':
            assert 'Unregistered Papers' in out


def test_papers_only_matches_measured_walls_to_successful_folds(tmp_path):
    root = papers_fixture(tmp_path, {'search_pruned': True})
    path = root / 'ledger.json'
    state = json.loads(path.read_text())
    steps = {s['name']: s['units'] for s in state['rows']['logd']['stages']}
    search = steps['search_pruned']
    # A different search and a failed attempt must have no effect on wall selection.
    search['search_f2'].update(seconds=999999)
    steps['search_full']['search_f0'].update(status='ok', seconds=999999)
    args = ('submit', '2', '--papers-only')
    path.write_text(json.dumps(state))
    _, calls = fake(tmp_path, *args)
    jobs = [c for c in calls if '--test-only' not in c]
    assert len(jobs) == 2 and '--time=11:59:00' in jobs[0]

    # The existing 20% allowance for 11 hours excludes the earlier short partition.
    search['search_f1'].update(status='ok', seconds=11 * 3600)
    path.write_text(json.dumps(state))
    _, calls = fake(tmp_path, *args)
    jobs = [c for c in calls if '--test-only' not in c]
    assert len(jobs) == 2 and all('-p medium' in c for c in jobs)

    # The longest successful fold requires at least 48 hours, above the requested wall.
    search['search_f4'].update(status='ok', seconds=40 * 3600)
    path.write_text(json.dumps(state))
    out, calls = fake(tmp_path, *args, '--long', expect=1)
    assert 'No requested wall' in out and calls and all('--test-only' in c for c in calls)


def test_papers_only_can_retry_confirmed_timeouts_without_releasing_claims(tmp_path):
    root = papers_fixture(tmp_path, {'search_pruned': True, 'search_full': True})
    path = root / 'ledger.json'
    state = json.loads(path.read_text())
    steps = {s['name']: s['units'] for s in state['rows']['logd']['stages']}
    for i, unit in enumerate(steps['search_pruned'].values()):
        unit.update(status='running', attempts=4 if i == 4 else 1, job=f'htc:{100+i}',
                    started='2026-11-07T22:20:04')
    steps['search_full']['search_f0'].update(
        status='running', attempts=1, job='htc:105', started='2026-11-07T22:20:04')
    path.write_text(json.dumps(state))
    original = path.read_bytes()
    args = 'submit', '1', '--papers-only', '--dry-run'
    queue = '''#!/bin/bash
case "$*" in
  *--jobs=*) echo "101|RUNNING|long|2026-11-06T00:00:00" ;;
  *clusters=htc*) echo "101|kp|R|None|64G|(null)|long|stat-ecr" ;;
esac
'''
    history = ('#!/bin/bash\n' + ''.join(
        f'echo "{job}|{reason}|long|2026-11-06T00:00:00|2026-11-08T00:00:00"\n'
        for job, reason in [(100, 'TIMEOUT'), (102, 'FAILED'), (104, 'TIMEOUT'), (105, 'TIMEOUT')]))
    out, calls = fake(tmp_path, *args, squeue=queue, expect=1)
    assert 'No eligible' in out and not calls
    out, calls = fake(tmp_path, *args, squeue=queue, sacct=history)
    assert '1 eligible' in out and 'confirmed timeouts' in out
    assert 'logd | search_pruned | search_f0 | 5996 seconds from unit start to timeout on htc:100' in out
    assert 'Excluded 5 units marked running' in out
    assert calls and all('--test-only' in c for c in calls)
    assert path.read_bytes() == original


def test_one_short_search_cannot_justify_two_short_jobs(tmp_path):
    root = papers_fixture(tmp_path, {'search_pruned': True, 'search_fast': True})
    path = root / 'ledger.json'
    state = json.loads(path.read_text())
    steps = {s['name']: s['units'] for s in state['rows']['logd']['stages']}
    steps['search_pruned']['search_f4'].update(status='ok', seconds=13 * 3600)
    for i in range(4):
        steps['search_fast'][f'search_f{i}'].update(status='ok', seconds=3600)
    path.write_text(json.dumps(state))
    before = path.read_bytes()
    args = 'submit', '3', '--papers-only'
    out, calls = fake(tmp_path, *args)
    jobs = [c for c in calls if '--test-only' not in c]
    assert len(jobs) == 3 and '3 eligible units' in out
    assert sum('--time=11:59:00' in c for c in jobs) == 1
    assert sum('--clusters=arc -p medium --time=47:59:00' in c for c in jobs) == 2
    assert '--begin=now+20seconds' in jobs[-1]
    # A single cluster can supply distinct, measured walls.
    arc_only = FAKE_SBATCH.replace('*--test-only*)', '*clusters=htc*) exit 1 ;;\n  *--test-only*)')
    _, calls = fake(tmp_path, *args, sbatch=arc_only)
    jobs = [c for c in calls if '--test-only' not in c]
    assert len(jobs) == 3 and all('clusters=arc' in c for c in jobs)
    assert sum('-p short' in c for c in jobs) == 1 and sum('-p medium' in c for c in jobs) == 2
    short_only = arc_only.replace('*--test-only*)',
                                    '*medium*|*long*) exit 1 ;;\n  *--test-only*)')
    out, calls = fake(tmp_path, *args, sbatch=short_only, expect=1)
    assert 'only 1 of 3 Papers jobs' in out
    assert calls and all('--test-only' in c for c in calls)
    assert path.read_bytes() == before


def test_release_takes_only_the_number_asked_and_touches_only_old_names(tmp_path):
    _, calls = fake(tmp_path, 'release', '2')
    cmds = [c for c in calls if c.startswith('scontrol')]
    assert sorted(c for c in cmds if ' release ' in c) == ['scontrol -M arc release 101', 'scontrol -M arc release 102']
    assert 'scontrol -M arc update JobId=101 MinMemoryNode=65536' in cmds
    assert 'scontrol -M arc update JobId=102 Dependency=' in cmds
    assert not any('JobId=102 MinMemoryNode' in c for c in cmds)    # already 64G
    assert not any('103' in c for c in cmds)                        # not taken
    assert not any('104' in c for c in cmds)    # released earlier
    assert not any(re.search(r'\b(105|201)\b', c) for c in cmds)    # srun shell, other cluster's kp job


def test_release_dry_run_changes_nothing(tmp_path):
    out, calls = fake(tmp_path, 'release', 'all', '--dry-run')
    assert not any(c.startswith('scontrol') for c in calls)
    assert 'scontrol -M arc release 103' in out


def test_release_zero_never_changes_pending_jobs(tmp_path):
    _, calls = fake(tmp_path, 'release', '0')
    assert not calls


def test_release_stops_on_failed_update_or_release(tmp_path):
    for action in ('update', 'release'):
        control = FAKE_SCONTROL + f'if [[ "$*" == *"{action}"* ]]; then echo denied >&2; exit 1; fi\n'
        out, calls = fake(tmp_path, 'release', '2', scontrol=control, expect=1)
        assert 'denied' in out and 'FAILED' in out
        assert action in calls[-1]
        assert not any(' release 102' in c for c in calls)
        if action == 'update':
            assert not any(' release ' in c for c in calls)


def test_papers_launcher_verifies_requested_wall_and_reports_rejection(tmp_path):
    args = ('2', '--dataset', 'logd', '--', '--clusters=arc', '-p', 'medium', '-t', '47:59:00')
    _, calls = fake(tmp_path, *args, papers=True)
    assert len(calls) == 3
    assert calls[0].replace('--test-only', '--parsable') == calls[1]
    assert all('-t 47:59:00' in c and '--time=' not in c and '--exclude' not in c for c in calls)
    unknown = FAKE_SBATCH.replace('to start at', 'no estimate')
    out, calls = fake(tmp_path, *args, papers=True, sbatch=unknown, expect=1)
    assert 'Nothing submitted' in out and len(calls) == 1 and '--test-only' in calls[0]
    rejected = FAKE_SBATCH.replace('*) echo 555 ;;', '*) echo denied >&2; exit 1 ;;')
    out, calls = fake(tmp_path, *args, papers=True, sbatch=rejected, expect=1)
    assert 'denied' in out and 'FAILED' in out and len(calls) == 2


def redirect(tmp_path, job_name, **env):
    """Run only setup.sh's redirect function, with a stand-in for ledgers_worker.sh."""
    text = (REPO / 'setup.sh').read_text()
    fn = re.search(r'^_kirby_ledger_redirect\(\) \{.*?^\}$', text, re.S | re.M).group(0)
    worker = tmp_path / 'tests/slurm_scripts/ledgers_worker.sh'
    worker.parent.mkdir(parents=True, exist_ok=True)
    worker.write_text('echo WORKER_RAN\n')
    script = f'SCRIPT_DIR={tmp_path}\n{fn}\n_kirby_ledger_redirect\necho FROZEN_BODY_RAN\n'
    full = {k: v for k, v in os.environ.items() if not k.startswith('KIRBY_')}
    full.update(SLURM_JOB_NAME=job_name, SLURM_JOB_ID='7', **env)
    return subprocess.run(['bash', '-c', script], capture_output=True, text=True, env=full).stdout


def test_old_names_run_the_two_ledgers_and_never_their_frozen_body(tmp_path):
    for name in ('x_complexity_qm9', 'opig_ginkgo', 'pc_qm9_2'):
        out = redirect(tmp_path, name)
        assert 'WORKER_RAN' in out and 'FROZEN_BODY_RAN' not in out


def test_other_jobs_and_managed_jobs_are_not_redirected(tmp_path):
    assert 'WORKER_RAN' not in redirect(tmp_path, 'bash')
    assert 'WORKER_RAN' not in redirect(tmp_path, 'kl')
    assert 'WORKER_RAN' not in redirect(tmp_path, 'x_complexity_qm9', KIRBY_LEDGER_MANAGED='1')


def test_job_script_drops_stale_settings_and_runs_both_ledgers(tmp_path):
    scripts = tmp_path / 'tests/slurm_scripts'
    scripts.mkdir(parents=True)
    src = (REPO / 'tests/slurm_scripts/ledgers_worker.sh').read_text()
    (scripts / 'ledgers_worker.sh').write_text(src)
    for ledger in ('papers', 'screen'):
        (scripts / f'{ledger}_worker.sh').write_text(
            f'echo RAN_{ledger} stale=${{KIRBY_SEARCH_REVERSE:-none}} managed=$KIRBY_LEDGER_MANAGED\n')
    env = dict(os.environ, KIRBY_REPO=str(tmp_path), KIRBY_SEARCH_REVERSE='1', SLURM_JOB_ID='8', SLURM_JOB_NAME='x_a')
    out = subprocess.run(['bash', str(scripts / 'ledgers_worker.sh')], capture_output=True, text=True, env=env).stdout
    assert out.index('RAN_papers') < out.index('RAN_screen')
    assert 'stale=none managed=1' in out and 'stale=1' not in out
    env['SLURM_JOB_ID'] = '9'
    out = subprocess.run(['bash', str(scripts / 'ledgers_worker.sh')], capture_output=True, text=True, env=env).stdout
    assert out.index('RAN_screen') < out.index('RAN_papers')
    (scripts / 'screen_worker.sh').write_text('echo RAN_screen\nexit 7\n')
    attempt = subprocess.run(['bash', str(scripts / 'ledgers_worker.sh')],
                             capture_output=True, text=True, env=env)
    assert attempt.returncode == 7 and 'RAN_papers' in attempt.stdout


def ledger_row(stage, **units):
    return {'stages': [{'name': stage, 'units': {
        k: {'status': v[0], 'seconds': v[1]} for k, v in units.items()}}]}


def test_estimate_prefers_this_run_then_the_old_run_and_ignores_other_datasets():
    sys.path.insert(0, str(SCRIPT.parent))
    import queue_ledgers as Q
    rows = {'a': ledger_row('search_pruned', search_f0=('ok', 3600), search_f1=('pending', None)),
            'b': ledger_row('search_pruned', search_f0=('pending', None)),
            'c': ledger_row('paper2', c01=('pending', None), c02=('pending', None), c03=('skipped', None))}
    old = {'b': ledger_row('complexity', search_f0=('ok', 7200)),
           'c': ledger_row('complexity', c01=('ok', 1800)),
           'other': ledger_row('complexity', c02=('ok', 999999))}
    steps = Q.estimate_steps(rows, old)
    # Only a has a matching successful pruned fold. The old search had different settings.
    assert steps['search_pruned'] == {'left': 2, 'seconds': 3600.0, 'no_time': 1, 'longest': 3600}
    # c01 from the old run, c02 only ran on a dataset not in this ledger, c03 is done.
    assert steps['paper2'] == {'left': 2, 'seconds': 1800.0, 'no_time': 1, 'longest': 1800}


def test_full_check_uses_only_successful_folds_of_the_same_task_and_model():
    sys.path.insert(0, str(SCRIPT.parent))
    import queue_ledgers as Q
    rows = {
        'a': ledger_row('full_check', full__svm__f0=('ok', 1800), full__svm__f1=('ok', 5400),
                        full__svm__f2=('pending', None), full__rf__f0=('pending', None),
                        full__rf__f1=('failed', 200), full__dnn_small__f0=('ok', 120),
                        full__dnn_small__f1=('pending', None)),
        'b': ledger_row('full_check', full__svm__f0=('pending', None), full__rf__f1=('ok', 180)),
        'c': ledger_row('search_full', search_f0=('ok', 90000), search_f1=('pending', None)),
    }
    old = {'b': ledger_row('complexity', full__svm__f0=('ok', 36000))}
    assert Q.estimate_steps(rows, old) == {
        'full_check': {'left': 4, 'seconds': 3720, 'no_time': 2, 'longest': 5400}}
    assert Q.estimate_group('search_full', {'open': {'search_full': True}}) == 'historical'


def test_estimate_reports_history_separately_even_when_previously_open(tmp_path):
    root = papers_fixture(tmp_path, {'search_full': True, 'full_check': True})
    row = ledger_row('search_full', search_f0=('ok', 72000), search_f1=('pending', None),
                     search_f2=('failed', 3600))
    row['stages'].extend(ledger_row('full_check', full__rf__f0=('ok', 3600),
                                    full__rf__f1=('pending', None))['stages'])
    (root / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows={'task': row})))
    out, calls = fake(tmp_path, 'estimate')
    assert not calls
    assert 'Historical search_full units excluded from estimates. 1 failed, 1 ok, 1 pending' in out
    assert 'full_check task rf  fold 0 took 3600 seconds' in out
    assert 'open steps have 1.0 estimated hours' in out
    assert '21.0 estimated hours' not in out


def test_submit_long_uses_measured_starts_and_excludes_node_on_htc_only(tmp_path):
    _, calls = fake(tmp_path, 'submit', '4', '--long')
    probes = [c for c in calls if '--test-only' in c]
    jobs = [c for c in calls if '--test-only' not in c]
    assert len(probes) == 2 and len(jobs) == 4
    assert all('--time=47:59:00' in c for c in calls)
    assert all('-p medium ' in c for c in jobs)
    assert all('clusters=arc' in c for c in jobs)


def test_submit_refuses_unknown_capacity_or_missing_start(tmp_path):
    for args in ((), ('--long',)):
        out, calls = fake(tmp_path, 'submit', '4', *args, sinfo='#!/bin/bash\nexit 1', expect=1)
        assert not calls and 'Nothing submitted' in out
        out, calls = fake(tmp_path, 'submit', '4', *args,
                          sbatch='#!/bin/bash\necho "sbatch $*" >> "$CALLS"\nexit 1', expect=1)
        assert calls and all('--test-only' in c for c in calls)
        assert 'Nothing submitted' in out


def test_interactive_shell_uses_a_measured_start_and_requests_identical_resources(tmp_path):
    out, calls = fake(tmp_path, '--interactive', '12', '96G', '01:30:00', shell=True)
    printed = [line for line in out.splitlines() if line.startswith('srun ')]
    assert len(printed) == 1 and printed[0].endswith('--pty /bin/bash')
    requested = printed[0].split('srun ')[1].split(' --pty')[0]
    assert any(f'--test-only {requested} --wrap' in c for c in calls)
    assert all('-p interactive --time=01:30:00 --cpus-per-task=12 --mem=96G' in c
               and '--test-only' in c and '--account' not in c for c in calls)
    out, calls = fake(tmp_path, '--interactive', '12', '256G', '01:30:00', shell=True)
    assert not calls and 'srun ' not in out


def test_gpu_start_must_match_a_usable_htc_gpu_and_the_session(tmp_path):
    sinfo = '''#!/bin/bash
case "$*" in
  *--clusters=htc*%G*) ;;
  *) exit 1 ;;
esac
echo "interactive|up|04:00:00|cpu|16|131072|idle|(null)"
echo "interactive|up|04:00:00|htc-g011|16|131072|idle|gpu:4"
echo "long|up|2-00:00:00|g1|16|131072|maint|gpu:2"
echo "short|up|12:00:00|g2|16|131072|mix|gpu:a100:2(S:0-1)"
echo "medium|up|2-00:00:00|g3|16|131072|alloc|gpu:1"
'''
    args = ['check', '--gpu', '--interactive', '--time', '01:30:00']
    out, calls = fake(tmp_path, *args, sinfo=sinfo)
    assert len(calls) == 2 and 'srun ' not in out
    out, calls = fake(tmp_path, *args, sinfo=sinfo,
                      sbatch=FAKE_SBATCH.replace('htc*medium*23:59:00', 'htc*medium*01:30:00'))
    commands = [s for s in out.splitlines() if s.startswith('srun ')]
    assert len(commands) == 1 and commands[0].endswith(' --pty /bin/bash')
    request = commands[0].removeprefix('srun ').removesuffix(' --pty /bin/bash')
    assert '-p medium ' in request
    assert len(calls) == 2
    assert all('--clusters=htc' in c and '--gres=gpu:1' in c and '--exclude=htc-g011' in c
               and '--test-only' in c and '--account' not in c for c in calls)
    assert any(f'--test-only {request} --wrap' in c for c in calls)
    out, calls = fake(tmp_path, *args)
    assert not calls and 'srun ' not in out


def test_fits_does_not_guess_memory(tmp_path):
    out, calls = fake(tmp_path, '--fits', '8', '64G', shell=True)
    assert not calls and '0 / 1' in out and 'unknown nodes omitted' in out
    out, calls = fake(tmp_path, '--fits', '20', '128G', '24:00:00', shell=True)
    assert calls and all('-p long --time=24:00:00 --cpus-per-task=20 --mem=128G' in c for c in calls)


def test_estimate_distinguishes_missing_and_closed_steps_and_retries():
    sys.path.insert(0, str(SCRIPT.parent))
    import queue_ledgers as Q
    rows = {'a': ledger_row('paper3', n43__flip=('ok', 1000), n45__flip=('pending', None),
                            b=('failed', 300), c=('skipped', 200), d=('held', 500), e=('running', 40))}
    assert not Q.done_seconds(rows)
    assert Q.estimate_steps(rows, {})['paper3'] == {'left': 1, 'seconds': 0, 'longest': 0, 'no_time': 1}
    assert Q.estimate_group('paper3', None) == 'unknown settings'
    assert Q.estimate_group('paper3_noise_rest', {}) == 'closed'
    settings = {'open': {'paper3': True}}
    assert Q.estimate_group('paper3', settings) == 'search unset'
    settings['experiments_search'] = 'full'
    assert Q.estimate_group('paper3_noise_rest', settings) == 'historical search'
    settings['experiments_search'] = 'pruned'
    assert Q.estimate_group('paper3_noise_rest', settings) == 'after fold 0'


def test_every_kind_is_listed_once_builds_first_and_a_running_unit_is_preferred():
    sys.path.insert(0, str(SCRIPT.parent))
    import see_every_kind as K
    def row(**stages):
        return {'stages': [{'name': n, 'units': {k: {'status': v} for k, v in us.items()}}
                           for n, us in stages.items()]}
    rows = {'reactions': row(
        evaluate={'cgr__rf__suzuki': 'skipped', 'cgr__rf__herg': 'pending', 'cgr__rf__logd': 'running', 'cgr__svm__herg': 'pending'},
        build={'chemprop__build__suzuki__f0': 'failed', 'chemprop__build__suzuki__f1': 'failed', 'done__build__x': 'ok'},
        summarise={'summary': 'pending'})}
    kinds = K.screen_kinds(rows)
    assert [(k[2], k[3], k[4]) for k in kinds] == [
        ('build', 'chemprop__build__suzuki__f0', 'failed'),
        ('evaluate', 'cgr__rf__logd', 'running'),
        ('evaluate', 'cgr__svm__herg', 'pending'),
        ('summarise', 'summary', 'pending')]


def test_live_limits_and_wait(monkeypatch):
    sys.path.insert(0, str(SCRIPT.parent))
    import queue_ledgers as Q
    monkeypatch.setattr(Q, 'run', lambda cmd: (0, 'long*|up|5-00:00:00|n1|32|131072|idle\n'
                                           'short|down|12:00:00|n2|32|131072|idle\n'
                                           'short|up|12:00:00|htc-g011|32|131072|idle\n'
                                           'medium|up|12:00:00|n3|32|131072|maint\n'
                                           'medium|up|12:00:00|n4|32|N/A|idle'))
    options = Q.cluster_options('arc')
    assert ('long', '5-00:00:00') in options
    assert all(p == 'long' and Q.wall_seconds(t) <= 120 * 3600 for p, t in options)


def paper3_smoke_fixture(tmp_path):
    source = papers_fixture(tmp_path, {'search_pruned': True, 'paper3': True})
    from experiments.papers import ledger

    settings = ledger.read_settings(source)
    settings['experiments_search'] = 'pruned'
    (source / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    root = tmp_path / 'smoke'
    ledger.make_smoke(source, root, ['logd'])
    return root


def test_smoke_submission_uses_isolated_run(tmp_path, monkeypatch):
    root = paper3_smoke_fixture(tmp_path)
    monkeypatch.setenv('KIRBY_REPO', 'wrong')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'wrong')
    monkeypatch.setenv('KW_RUNNER_CMD', 'wrong')
    sbatch = FAKE_SBATCH.replace('*) echo 555 ;;', '''*)
        [ "$KIRBY_REPO" = "$PWD" ] && [ "$KIRBY_PAPERS_RUN" = "$PWD/smoke" ] &&
          [ -z "${KW_RUNNER_CMD:-}" ] || exit 1
        echo 555 ;;''')
    _, calls = fake(tmp_path, 'submit', '1', '--paper3-smoke', str(root), '--timeout', '120',
                    sbatch=sbatch)
    jobs = [c for c in calls if '--test-only' not in c]
    assert len(jobs) == 1
    assert jobs[0].endswith(f'papers_worker.sh --run {root} --require-paper3-smoke '
                            '--no-sync --unit-timeout 120')


def test_fold_zero_smoke_checks_isolation_and_work_before_probing(tmp_path):
    root = paper3_smoke_fixture(tmp_path)
    settings = root / 'RUN_SETTINGS.json'
    old = settings.read_text()
    saved = json.loads(old)
    saved['cache_dir'] = str(tmp_path / 'tests/results/live/cache')
    settings.write_text(json.dumps(saved))
    args = ['submit', '1', '--paper3-smoke', str(root), '--timeout', '120']
    out, calls = fake(tmp_path, *args, expect=1)
    assert 'isolated Paper 3' in out and not calls
    settings.write_text(old)
    path = root / 'ledger.json'
    state = json.loads(path.read_text())
    steps = {s['name']: s for s in state['rows']['logd']['stages']}
    steps['search_pruned']['units']['search_f1'] = steps['search_pruned']['units']['search_f0']
    path.write_text(json.dumps(state))
    out, calls = fake(tmp_path, *args, expect=1)
    assert 'fold 0 plan' in out and not calls
    del steps['search_pruned']['units']['search_f1']
    state['rows']['logd']['claim'] = {'job': 'existing'}
    path.write_text(json.dumps(state))
    out, calls = fake(tmp_path, *args, expect=1)
    assert 'No eligible' in out and not calls


def test_fold_zero_worker_rechecks_the_allocated_run(tmp_path, monkeypatch):
    root = paper3_smoke_fixture(tmp_path)
    from experiments.papers import ledger, worker

    ledger.check_paper3_smoke(root)
    path = root / ledger.SETTINGS_NAME
    settings = ledger.read_settings(root)
    settings['open']['paper2'] = True
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(ledger.PapersLedger, 'scan_disk', lambda *args: pytest.fail('Unexpected sync'))
    monkeypatch.setattr(ledger.PapersLedger, 'claim', lambda *args: pytest.fail('Unexpected claim'))
    with pytest.raises(ValueError, match='Unexpected open steps'):
        worker.main(['--run', str(root), '--require-paper3-smoke', '--unit-timeout', '120'])


def test_smoke_refuses_live_pointer_before_probing(tmp_path):
    root = tmp_path / 'tests/results/live'
    root.mkdir(parents=True)
    (root / 'RUN_SETTINGS.json').write_text('{"paper3_smoke":true}')
    (root / 'ledger.json').write_text('{}')
    alias = tmp_path / 'alias'
    alias.symlink_to(root, target_is_directory=True)
    for target in (str(root), 'tests/results/live'):
        (root.parent / 'CURRENT_PAPERS').write_text(target + '\n')
        out, calls = fake(tmp_path, 'submit', '1', '--paper3-smoke', str(alias), '--timeout', '120', expect=1)
        assert 'CURRENT_PAPERS' in out and not calls
    out, calls = fake(tmp_path, 'submit', '1', '--timeout', '120', expect=2)
    assert '--timeout requires --paper3-smoke' in out and not calls


def test_no_silent_redirect_to_htc_when_arc_cannot_estimate_a_start(tmp_path):
    sbatch = FAKE_SBATCH.replace('*interactive*|*devel*)',
                                 '*clusters=arc*) exit 1 ;;\n      *interactive*|*devel*)')
    sbatch = sbatch.replace('2026-11-08', '2026-11-05')
    out, calls = fake(tmp_path, 'submit', '3', '--long', sbatch=sbatch, expect=1)
    assert 'Nothing submitted' in out
    assert calls and all('--test-only' in c and '--clusters=arc' in c for c in calls)


def test_submission_rejection_is_reported_without_resubmitting(tmp_path):
    sbatch = FAKE_SBATCH.replace('*) echo 555 ;;', '*) echo rejected >&2; exit 1 ;;')
    out, calls = fake(tmp_path, 'submit', '1', '--long', sbatch=sbatch, expect=1)
    assert 'Slurm rejected 1 of 1 submissions' in out
    assert sum('--test-only' not in c for c in calls) == 1


def test_default_where_to_submit_is_read_only(tmp_path):
    out, calls = fake(tmp_path, shell=True)
    assert 'srun --clusters=arc -p interactive --time=04:00:00' in out
    assert 'pending jobs across users by partition' in out
    assert calls and all('--test-only' in c for c in calls)
    assert '--account' not in out


def test_reduced_times_require_same_search_task_and_model():
    sys.path.insert(0, str(SCRIPT.parent))
    import queue_ledgers as Q
    rows = {
        'a': ledger_row('reduced_check', reduced__svm__f0=('ok', 10),
                        reduced__svm__f1=('pending', None), reduced__rf__f1=('pending', None)),
        'b': ledger_row('reduced_check', reduced__svm__f0=('pending', None)),
    }
    rows['a']['stages'] += ledger_row('full_check', full__rf__f0=('ok', 300))['stages']
    assert Q.estimate_steps(rows, rows)['reduced_check'] == {
        'left': 3, 'seconds': 10, 'no_time': 2, 'longest': 10}
