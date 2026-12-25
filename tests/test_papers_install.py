"""Exercise the install procedure using two local revisions and a fake report."""
import os
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).parent / 'slurm_scripts/papers_install.sh'


@pytest.fixture
def installation(tmp_path):
    base = tmp_path.resolve()
    scratch = base / 'local git'
    scratch.mkdir()
    run = base / 'run with spaces'
    (run / 'logs').mkdir(parents=True)
    (run / 'RUN_SETTINGS.json').write_text('{}')
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1',
               GIT_AUTHOR_NAME='Local test', GIT_COMMITTER_NAME='Local test',
               GIT_AUTHOR_EMAIL='test@localhost', GIT_COMMITTER_EMAIL='test@localhost')

    def git(*args):
        return subprocess.run(['git', *args], check=True, text=True, capture_output=True,
                              cwd=scratch, timeout=6, env=env).stdout.strip()

    git('init', '-q')
    git('checkout', '-q', '-b', 'similarity-metrics-study')
    (scratch / 'setup.sh').write_text('return 1\n')
    git('add', 'setup.sh')
    git('commit', '-qm', 'old')
    start = git('rev-parse', 'HEAD')
    git('checkout', '-q', '-b', 'candidate')
    (scratch / 'setup.sh').write_text(r'''
[[ "$KIRBY_SKIP_INSTALLS" == 1 ]] || return 2
python3() {
    [[ "$*" == *"papers_tonight.py --run $EXPECTED_RUN --worker-repo $EXPECTED_REPO --original-folds --details" ]] || return 4
    [[ "$*" != *"--apply"* ]] || return 5
    [[ "$PWD" != "$EXPECTED_REPO" ]] || return 6
    echo 'Original pruned folds | 1 prediction task × 5 folds | 3 of 5 verified | 2 outstanding'
    echo 'Ready for a first attempt | 1'
    echo '  example | folds 2'
    echo 'Failed, no automatic retry | 1'
    echo '  failed_task | folds 4'
    if [[ "$CASE" == error ]]; then echo 'read error'; return 1; fi
    if [[ "$CASE" == short ]]; then return 0; fi
    if [[ "$CASE" == concurrent ]]; then echo 'added outside installer' >> "$EXPECTED_REPO/setup.sh"; fi
    echo 'Preview only. No settings, results or jobs changed.'
}
''')
    git('commit', '-qam', 'updated')
    target = git('rev-parse', 'HEAD')
    git('checkout', '-q', 'similarity-metrics-study')
    git('fetch', '-q', '.', 'candidate')

    def install(case='ok'):
        proc = subprocess.run(['bash', '-s', '--', '--install', target, str(run)],
                              cwd=scratch, text=True, input=SCRIPT.read_text(),
                              capture_output=True, timeout=10,
                              env=dict(env, CASE=case, EXPECTED_RUN=str(run), EXPECTED_REPO=str(scratch)))
        assert (run / 'RUN_SETTINGS.json').read_text() == '{}'
        return proc

    return scratch, start, target, git, install


def test_check_before_install_and_repeat(installation):
    scratch, _, target, git, install = installation
    for _ in range(2):
        result = install()
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert f'Installed | {target[:8]}' in result.stdout
        assert 'example |' not in result.stdout and 'failed_task |' in result.stdout
        assert git('rev-parse', 'HEAD') == target
        assert git('status', '--porcelain') == ''
        report = Path(result.stdout.split('Full report ')[1].splitlines()[0])
        assert 'example | folds 2' in report.read_text()


@pytest.mark.parametrize('case', ['error', 'short', 'dirty', 'concurrent', 'different_branch', 'preview'])
def test_stop_without_changing_production(installation, case):
    scratch, start, target, git, install = installation
    if case == 'dirty':
        (scratch / 'setup.sh').write_text('local edits')
    if case == 'different_branch':
        git('checkout', '-q', '-b', 'other')
    if case == 'preview':
        (scratch.parent / f'preview_{target}').mkdir()
    result = install(case)
    assert result.returncode != 0 and 'Stopped |' in result.stderr
    assert git('rev-parse', 'HEAD') == start
    if case == 'dirty':
        assert (scratch / 'setup.sh').read_text() == 'local edits'
    if case == 'concurrent':
        assert 'added outside installer' in (scratch / 'setup.sh').read_text()
