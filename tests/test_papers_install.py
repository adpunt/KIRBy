"""Exercise the install procedure using two local revisions and a fake report."""
import json
import os
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).parent / 'slurm_scripts/papers_install.sh'
HELPER = 'tests/slurm_scripts/papers_install.py'
LOCAL = ['scripts/build_pretraining_molecule_list.py'] + [
    f'tests/experiments/papers/{name}.py' for name in
    ('pretraining', 'pretraining_features', 'pretraining_files',
     'pretraining_inputs', 'pretraining_ready')]


@pytest.fixture
def installation(tmp_path, request):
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
    for name in LOCAL:
        path = scratch / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('a = 1\n')
    for index in range(getattr(request, 'param', 0)):
        (scratch / f'slurm-{index}.out').write_text('old output\n')
    git('add', '.')
    git('commit', '-qm', 'old')
    start = git('rev-parse', 'HEAD')
    git('checkout', '-q', '-b', 'candidate')
    (scratch / HELPER).parent.mkdir(exist_ok=True, parents=True)
    (scratch / HELPER).write_bytes(SCRIPT.with_suffix('.py').read_bytes())
    git('add', HELPER)
    if getattr(request, 'param', 0) == -1:
        (scratch / LOCAL[0]).write_text('a = 2\n')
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
    if [[ "$CASE" == local_* ]]; then
        for name in scripts/build_pretraining_molecule_list.py tests/experiments/papers/pretraining*.py; do
            cmp "$name" "$EXPECTED_REPO/$name" || return 7
        done
        if [[ "$CASE" == local_production ]]; then echo 'a = 3' >> "$EXPECTED_REPO/scripts/build_pretraining_molecule_list.py"; fi
        if [[ "$CASE" == local_preview ]]; then echo 'a = 3' >> scripts/build_pretraining_molecule_list.py; fi
    fi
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


@pytest.mark.parametrize('installation', [122], indirect=True)
def test_keep_local_pretraining_and_slurm_deletions(installation, monkeypatch):
    from slurm_scripts import papers_install, papers_tonight

    scratch, start, target, git, install = installation
    run = scratch.parent / 'run with spaces'
    (run / 'logs' / 'install_check_earlier').write_text('old report')
    monkeypatch.setattr(papers_tonight, 'TESTS', scratch / 'tests')
    for i, name in enumerate(LOCAL):
        (scratch / name).write_text(f'a = {i + 20}\n')
    (scratch / LOCAL[0]).chmod(0o755)
    for path in scratch.glob('slurm-*.out'):
        path.unlink()
    before = papers_install.changes(scratch)
    assert len(before['files']) == 6 and len(before['deleted']) == 122
    for base in (start, target):
        result = install('local_edits')
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert 'Keeping 122 Slurm logs deleted' in result.stdout
        assert git('rev-parse', 'HEAD') == target
        assert papers_install.changes(scratch) == before
        log = Path(result.stdout.split('Full report ')[1].splitlines()[0]).parent
        assert json.loads((log / 'before.json').read_text())['revision'] == base
        assert json.loads((log / 'installed.json').read_text())['local'] == before
        for name in LOCAL:
            assert (log / 'preserved' / name).read_bytes() == (scratch / name).read_bytes()
        assert papers_install.verify(scratch, run, target) == 6
        assert papers_tonight._worker_code(scratch, run)
    (scratch / LOCAL[0]).write_text('a = 77\n')
    with pytest.raises(ValueError, match='matching installation'):
        papers_install.verify(scratch, run, target)
    assert not papers_tonight._worker_code(scratch, run)


@pytest.mark.parametrize('case', ['local_production', 'local_preview', 'staged', 'syntax_error'])
def test_local_files_must_stay_unchanged(installation, case):
    scratch, start, _, git, install = installation
    path = scratch / LOCAL[0]
    original = 'a = 5\n' if case != 'syntax_error' else 'a = (\n'
    path.write_text(original)
    if case == 'staged':
        git('add', LOCAL[0])
    result = install(case)
    assert result.returncode != 0 and 'Stopped |' in result.stderr
    assert git('rev-parse', 'HEAD') == start
    assert path.read_text() == (original + 'a = 3\n' if case == 'local_production' else original)
    if case == 'syntax_error':
        assert 'SyntaxError' in result.stdout


@pytest.mark.parametrize('installation', [-1], indirect=True)
def test_stop_if_update_overlaps_pretraining_edit(installation):
    scratch, start, _, git, install = installation
    path = scratch / LOCAL[0]
    path.write_text('a = 4\n')
    result = install('local_edits')
    assert result.returncode != 0 and 'would touch a locally changed file' in result.stderr
    assert git('rev-parse', 'HEAD') == start
    assert path.read_text() == 'a = 4\n'
