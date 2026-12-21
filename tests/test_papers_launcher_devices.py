"""Dry submissions for the separate Papers worker launcher."""
import os
from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parent / 'slurm_scripts' / 'submit_papers_workers.sh'


def preview(tmp_path, worker, request):
    # A previous GPU session must not change the current request.
    env = dict(os.environ, DRY='1', KIRBY_PAPERS_GPU='1', SBATCH_GRES='gpu:1',
               SBATCH_CLUSTERS='htc', SBATCH_NODELIST='old_node')
    result = subprocess.run(['bash', str(SCRIPT), '1', *worker, '--', *request],
                            capture_output=True, text=True, cwd=tmp_path, env=env)
    assert not list(tmp_path.iterdir())
    return result


@pytest.mark.parametrize('worker,request_flags', [
    (['--stage', 'pretraining'], ['--gres=gpu:1']),
    (['--stage=search_reps_excluded'], ['--gres', 'gpu:1']),
    (['--st', 'search_pruned'], ['--gpus', '1']),
    (['--sta=paper2'], ['--gpus=1']),
    (['--stag', 'paper3'], ['--gpus-per-node=1']),
    (['--stage', 'reps', '--unit=search_f0'], ['-G1']),
    (['--unit', 'chembl_activity__f0'], ['--gres=gpu:1']),
    (['--stage'], ['--gres=gpu:1']),
    (['--unit='], ['--gres=gpu:1']),
    (['--s=reps'], ['--gres=gpu:1']),
    (['--u', 'reps'], ['--gres=gpu:1']),
    (['--un=search_f0'], ['--gres=gpu:1']),
    (['--uni', 'search_f0'], ['--gres=gpu:1']),
])
def test_unsupported_gpu_worker_never_proposes_a_job(tmp_path, worker, request_flags):
    result = preview(tmp_path, worker, request_flags)
    assert result.returncode == 2
    assert not result.stdout
    assert 'GPU worker' in result.stderr


@pytest.mark.parametrize('worker', [
    [], ['--dataset', 'logd'], ['--stage', 'reps', '--unit=reps'],
    ['--stage=reps', '--unit', 'reps'], ['--unit', 'reps'],
    ['--st=reps', '--unit-timeout', '600'], ['--sta', 'reps', '--max-units', '1'],
    ['--stag=reps', '--unit-t=600', '--sleep', '0'],
])
def test_general_and_reps_gpu_requests_keep_htc_exclusion(tmp_path, worker):
    result = preview(tmp_path, worker, ['--gres=gpu:1', '--exclude=other,htc-g011'])
    assert result.returncode == 0, result.stderr
    assert '--clusters=htc' in result.stdout and '--gres=gpu:1' in result.stdout
    assert '--exclude=htc-g011,other' in result.stdout and result.stdout.count('htc-g011') == 1
    assert result.stdout.strip().endswith(' '.join(['papers_worker.sh', *worker]))


@pytest.mark.parametrize('request_flags,cluster', [
    ([], 'arc'), (['--clusters=arc'], 'arc'), (['--clusters', 'htc'], 'htc'),
])
def test_cpu_pretraining_respects_explicit_cluster(tmp_path, request_flags, cluster):
    result = preview(tmp_path, ['--stage=pretraining', '--unit', 'chembl_activity__f0'], request_flags)
    assert result.returncode == 0, result.stderr
    assert f'--clusters={cluster}' in result.stdout
    assert result.stdout.count('htc-g011') == int(cluster == 'htc')
    assert '--gres' not in result.stdout and 'old_node' not in result.stdout
