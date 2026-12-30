"""Exercise the ARC preview and the independent experiments with local stand-ins."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture
def checkout(tmp_path):
    repo = tmp_path / 'checkout with spaces'
    scripts = repo / 'tests/slurm_scripts'
    scripts.mkdir(parents=True)
    path = scripts / 'papers_first_experiments.sh'
    shutil.copyfile(Path(__file__).parent / 'slurm_scripts' / path.name, path)
    (repo / 'setup.sh').write_text(r'''
[[ "$KIRBY_SKIP_INSTALLS" == 1 ]] || return 2
python3() {
    echo "$*" >> "$PWD/calls"
    if [[ -n "$FAIL_ON" && "$*" == *"$FAIL_ON"* ]]; then
        echo 'simulated interruption' >&2
        return 1
    fi
    if [[ "$2" == tests/slurm_scripts/papers_first_experiments.py ]]; then
        echo "Checked the selection"
        return
    fi
    echo 'Failed | ginkgo_hic | search_pruned | search_f0 (2 of 2 attempts, no automatic retry)'
    echo '  Saved error | search_f0 | old diagnostic'
    echo 'Failed | cdr_flexibility_h3 | search_pruned | search_f1 (1 of 2 attempts, eligible for retry)'
    echo '  Saved error | search_f1 | check these labels'
    echo 'Check arc 3 | logd search_pruned search_f0 | TIMEOUT | retry included in ready work'
    echo 'Check arc 7 | logd search_pruned search_f1 | CANCELLED | check saved work'
    echo 'Paper 2 | c01 | 1 of 39 calculations missing from this plan | first missing qm9 c01'
    echo 'Paper 3 | 1 saved calculation outside the current plan | first logd paper3 extra'
    echo 'Now | 14 ready | waiting ARC jobs 10 | 4 beyond waiting jobs'
    echo 'PRODUCTION_PREVIEW=example'
    echo 'full result details'
}
''')
    run, check = tmp_path / 'live test', tmp_path / 'isolated'
    for folder in (run, check):
        (folder / 'logs').mkdir(parents=True)
        (folder / 'RUN_SETTINGS.json').write_text('{}')

    def invoke(*options, fail_on='', isolated=check):
        extra = [isolated.name] if isolated else []
        return subprocess.run(['bash', str(path), run.name, *extra, *options],
                              cwd=tmp_path, env=dict(os.environ, FAIL_ON=fail_on),
                              text=True, capture_output=True, timeout=10)

    return repo, run, check, invoke


def test_search_report_remains_read_only(checkout):
    repo, run, check, invoke = checkout
    result = invoke()
    assert result.returncode == 0, result.stderr
    calls = (repo / 'calls').read_text().splitlines()
    assert calls == [
        f'-Bu tests/slurm_scripts/papers_tonight.py --run {run.resolve()} --worker-repo '
        f'{repo.resolve()} --check {check.resolve()} --fast-uncapped --scores --track',
    ]
    assert 'old diagnostic' not in result.stdout
    assert 'Failed | ginkgo_hic' in result.stdout
    assert 'cdr_flexibility_h3 search_pruned' in result.stdout
    assert 'check these labels' in result.stdout
    assert 'Earlier jobs at their time limit | 1' in result.stdout
    assert 'CANCELLED' in result.stdout
    assert 'first missing qm9 c01' in result.stdout
    assert 'first logd paper3 extra' in result.stdout
    assert 'Now | 14 ready' in result.stdout
    assert 'PRODUCTION_PREVIEW=example' in result.stdout
    assert 'full result details' not in result.stdout
    report, = (run / 'logs').glob('first_experiments_*')
    full = report.read_text()
    assert all(s in full for s in ('full result details', 'old diagnostic', 'TIMEOUT'))


def test_report_without_apply_and_invalid_arguments(checkout):
    repo, run, check, invoke = checkout
    assert invoke('--apply', isolated=run).returncode != 0
    assert invoke('--appyl').returncode != 0
    assert invoke('--apply').returncode != 0
    assert invoke('--only', isolated=None).returncode != 0
    assert invoke('--apply', isolated=None).returncode != 0
    assert not (repo / 'calls').exists()
    assert invoke().returncode == 0
    call, = (repo / 'calls').read_text().splitlines()
    assert 'papers_tonight.py' in call and '--apply' not in call


@pytest.mark.parametrize('options', [
    ('--only', 'c04'), ('--only', 's01', '--apply'),
    ('--only', 'c04', 's01', 'opig_moleculeace_cliff_check', '--moleculeace-check', 'private example'),
    ('--only', 'c04', 's01', '--apply'), ('--only', 'c01', '--apply'),
])
def test_only_explicit_experiments_and_one_request(checkout, options):
    repo, run, _, invoke = checkout
    result = invoke(*options, isolated=None)
    assert result.returncode == 0, result.stderr
    assert 'Checked the selection' in result.stdout
    assert (repo / 'calls').read_text().splitlines() == [
        f'-Bu tests/slurm_scripts/papers_first_experiments.py --run {run.resolve()} ' + ' '.join(options)
    ]


@pytest.mark.parametrize('failed', ['papers_first_experiments.py', 'papers_tonight.py'])
def test_error_reaches_the_terminal_and_does_not_overwrite_the_first_report(checkout, failed):
    repo, run, check, invoke = checkout
    independent = failed == 'papers_first_experiments.py'
    args = ('--only', 'c04', 's01', '--apply') if independent else ()
    isolated = None if independent else check
    result = invoke(*args, isolated=isolated, fail_on=failed)
    assert result.returncode != 0 and 'simulated interruption' in result.stdout + result.stderr
    assert len((repo / 'calls').read_text().splitlines()) == 1
    assert 'PRODUCTION_PREVIEW=' not in result.stdout
    first, = (run / 'logs').glob('first_experiments_*')
    before = first.read_bytes()
    assert b'simulated interruption' in before
    assert invoke(*args, isolated=isolated).returncode == 0
    assert len(list((run / 'logs').glob('first_experiments_*'))) == 2
    assert first.read_bytes() == before
