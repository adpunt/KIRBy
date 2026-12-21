"""The separate launcher reserves the same first GPU build as the Papers queue."""
import json
import os
from pathlib import Path
import re
import shlex
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import ledger
from slurm_scripts import papers_views, queue_ledgers
from test_papers_view_jobs import job_name, root, snapshot, submitted
from test_queue_ledgers import FAKE_SBATCH, fake


@pytest.fixture(autouse=True)
def interpreter(monkeypatch):
    monkeypatch.setenv('PATH', str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])


def launch(root, *worker, count='1', flags=(), **kwargs):
    return fake(root.parent, count, *worker, '--', '-p', 'medium', '--gres=gpu:1',
                *flags, papers=True, **kwargs)


@pytest.mark.parametrize('option', [
    ['--dataset', 'caco2'], ['--dataset=caco2'], ['--da=caco2'], ['--data', 'caco2'],
])
def test_named_job_preserves_task_and_exact_request(root, monkeypatch, option):
    before = snapshot(root)
    monkeypatch.setenv('KIRBY_VIEW_REQUEST', 'stale')
    flags = ['--exclude=other', '-t', '23:59:00', '-c12', '--mem=128G', '-o', 'job_%j.out']
    _, calls = launch(root, '--ru', str(root), *option, '--sta=reps', '--no-sync', flags=flags)
    estimate, job = calls
    assert estimate == job.replace('--parsable', '--test-only')
    assert job_name(job) == papers_views.job_name(root, 'caco2')
    assert '--clusters=htc -p medium --gres=gpu:1 -t 23:59:00 -c12 --mem=128G -o job_%j.out' in job
    assert '--output=' not in job and '--exclude=htc-g011,other' in job
    assert re.search('KIRBY_VIEW_REQUEST=[0-9a-f]{64},KIRBY_PAPERS_GPU=1', job)
    assert job.endswith('papers_worker.sh ' + ' '.join(papers_views.worker_args(root, 'caco2')))
    assert snapshot(root) == before


@pytest.mark.parametrize('pointer', [True, False])
def test_implicit_run_is_bound_at_submission(root, monkeypatch, pointer):
    if pointer:
        monkeypatch.delenv('KIRBY_PAPERS_RUN')
        ledger.CURRENT_PAPERS_FILE.write_text('new\n')
    else:
        monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    _, calls = launch(root, '--dataset', 'logd')
    job, = submitted(calls)
    assert f'--run {root} --dataset logd' in job
    assert job_name(job) == papers_views.job_name(root, 'logd')


@pytest.mark.parametrize('count,flags', [
    ('2', []), ('1', ['--array=0-2']), ('1', ['-a', '0,1']), ('1', ['-a0-9']),
    ('1', ['--job-name=other']), ('1', ['-Jother']), ('1', ['--export=NONE']),
    ('1', ['-w', 'a_node']),
])
def test_request_cannot_duplicate_or_hide_a_build(root, count, flags):
    _, calls = launch(root, '--run', str(root), '--da=logd', flags=flags, count=count, expect=2)
    assert not calls


@pytest.mark.parametrize('cluster,late', [('arc', False), ('htc', False), ('arc', True)])
def test_reserved_named_job_never_switches_to_another_task(root, cluster, late):
    name = papers_views.job_name(root, 'logd')
    queue = f'''#!/bin/bash
case "$*" in *clusters={cluster}*)
    if [ "{late}" = False ] || grep -q -- --test-only "$CALLS"; then
        echo "70|{name}|PD|Priority|64G|(null)|short|stat-ecr"
    fi ;;
esac
'''
    _, calls = launch(root, '--run', str(root), '--dat=logd', squeue=queue, expect=1)
    assert len(calls) == int(late) and not submitted(calls)


def test_one_checked_estimate_required_before_reserving(root):
    bad = FAKE_SBATCH.replace('to start at', 'no estimate')
    _, calls = launch(root, '--run', str(root), '--dataset=logd', sbatch=bad, expect=1)
    assert len(calls) == 1 and '--test-only' in calls[0]
    assert not (root / 'view_claims.lock').exists()


def test_short_wall_syntax_uses_slurm_minutes_without_changing_the_request(root):
    estimate = FAKE_SBATCH.replace('medium*47:59:00*', 'medium*-t60*')
    _, calls = launch(root, '--run', str(root), '--dataset=logd', flags=['-t60'], sbatch=estimate)
    probe, job = calls
    assert probe == job.replace('--parsable', '--test-only')
    assert '-t60 ' in job and '--time=' not in job
    _, calls = launch(root, '--run', str(root), '--dataset=logd', flags=['-t5'], expect=1)
    assert not calls


@pytest.mark.parametrize('worker,flags,expected', [
    (['--unit-timeout=300'], ['-t10'], 1),
    (['--sleep', '300', '--unit-timeout=600'], ['--time=00:20:00'], 1),
    (['--mem-gb=128'], ['--mem=64G'], 2),
    (['--mem-gb=64'], ['-c4', '--mem-per-cpu=8G'], 2),
])
def test_worker_request_must_fit_the_selected_allocation(root, worker, flags, expected):
    _, calls = launch(root, '--run', str(root), '--dataset=logd', *worker, flags=flags, expect=expected)
    assert not calls


def test_gpu_build_cannot_take_a_cached_task_or_another_attempt(root, monkeypatch):
    from _papers_search_fixture import write_views

    args = ['--run', str(root), '--dataset', 'logd', '--unit-t=600', '--sleep', '0', '--mem-gb=64']
    _, calls = launch(root, *args)
    job, = submitted(calls)
    key = re.search(r'KIRBY_VIEW_REQUEST=([0-9a-f]{64})', job)[1]
    command = shlex.split(job.split('papers_worker.sh ', 1)[1])
    assert command == papers_views.worker_args(root, 'logd') + [
        '--sleep=0.0', '--mem-gb=64.0', '--unit-timeout=600.0']
    monkeypatch.setattr(queue_ledgers, 'REPO', root.parent)
    monkeypatch.setattr(queue_ledgers, 'run', lambda *a, **kw: pytest.fail('Unexpected Slurm call'))
    monkeypatch.setenv('KIRBY_PAPERS_GPU', '1')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '32768')
    with pytest.raises(ValueError, match='memory exceeds'):
        papers_views.check_on_allocation(command, queue_ledgers, key)
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '65536')
    papers_views.check_on_allocation(command, queue_ledgers, key)
    path = root / 'ledger.json'
    saved = json.loads(path.read_text())
    unit = ledger.PapersLedger.stage_of(saved['rows']['logd'], 'reps')['units']['reps']
    unit['attempts'] = 1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='No work claimed'):
        papers_views.check_on_allocation(command, queue_ledgers, key)
    _, calls = launch(root, *args, expect=1)
    assert not calls
    unit['attempts'] = 0
    path.write_text(json.dumps(saved))
    write_views(ledger.read_settings(root), 'logd')
    _, calls = launch(root, *args, expect=1)
    assert not calls
