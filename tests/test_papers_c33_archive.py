"""The ARC preview reads a separate code copy. These tests use a local fake repository."""
import os
from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parent / 'slurm_scripts/papers_c33.sh'


@pytest.mark.parametrize('names', [[], ['abagym_EGFR', 'logd'], ['--budget-times'],
                                   ['--budget-times', 'logd', 'herg']])
def test_preview_from_git_uses_only_the_requested_files_and_leaves_the_run_unchanged(tmp_path, names):
    work = tmp_path / 'repository'
    work.mkdir()
    command = SCRIPT.read_text()
    run = tmp_path / 'run'
    run.mkdir()
    for name in ('RUN_SETTINGS.json', 'ledger.json'):
        (run / name).write_text('{}')
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in run.iterdir()}
    files = {
        'setup.sh': ('test "$KIRBY_SKIP_INSTALLS" = 1 && test "$KIRBY_NO_REDIRECT" = 1 '
                     '&& test -z "$KIRBY_CACHE_DIR" && test -z "$KIRBY_C33_EXTRA_BUDGETS" || return 1\n'),
        'src/kirby/__init__.py': '',
        'tests/experiments/decided_grid.json': '{}',
        'tests/experiments/cliffs/CLIFF_SETTINGS.json': '{}',
        'tests/experiments/blueprint_transfer_pairs.txt': '',
        'tests/slurm_scripts/papers_first_checks.py': '',
        'tests/experiments/papers/preview_c33.py': (
            'import sys, os\n'
            'from pathlib import Path\n'
            'assert Path.cwd() == Path(os.environ["TMPDIR"])\n'
            'assert Path(__file__).resolve().is_relative_to(Path.cwd())\n'
            'assert os.environ["PYTHONPATH"].split(":")[0] == str(Path.cwd() / "src")\n'
            'assert set(p.name for p in Path.cwd().iterdir()).isdisjoint({"ignored", "cache"})\n'
            'print(" ".join(sys.argv[1:]))\n'
            'sys.exit(2 if "error" in sys.argv else 0)\n')
    }
    for name, content in files.items():
        path = work / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(content)
    env = dict(os.environ, KIRBY_CACHE_DIR=str(work), KIRBY_C33_EXTRA_BUDGETS='1',
               SLURM_JOB_PARTITION='interactive', SLURM_CLUSTER_NAME='arc', SLURM_JOB_ID='121',
               GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
               GIT_AUTHOR_NAME='Preview', GIT_AUTHOR_EMAIL='preview@example.invalid',
               GIT_COMMITTER_NAME='Preview', GIT_COMMITTER_EMAIL='preview@example.invalid')

    def git(*args):
        return subprocess.check_output(['git', '--no-pager', *args], cwd=work, env=env, text=True).strip()

    git('init', '-q')
    git('add', '--', *files)
    git('commit', '-qm', 'Local test data')
    revision = git('rev-parse', 'HEAD')
    (work / 'ignored').write_text('extra')
    (work / 'tests/experiments/papers/preview_c33.py').write_text('raise AssertionError\n')
    original = git('status', '--short')

    def check(*tasks):
        return subprocess.run(['bash', '-s', '--', revision, str(run), *tasks],
                              cwd=work, input=command, text=True, capture_output=True, env=env,
                              timeout=12)

    result = check(*names)
    assert result.returncode == 0, result.stderr
    times = names[:1] == ['--budget-times']
    tasks = names[1:] if times else names
    expected = '--task ' + ' '.join(tasks) if tasks else '--all'
    if times:
        expected = '--budget-times ' + expected
    assert f'--run {run.resolve()} {expected}' in result.stdout
    report, = tmp_path.glob('c33_preview.*/report.log')
    assert report.read_text().strip() == f'--run {run.resolve()} {expected}'
    assert check('error').returncode == 2
    env['SLURM_JOB_PARTITION'] = 'medium'
    closed = check(*names)
    assert closed.returncode and 'interactive allocation' in closed.stderr
    assert len(list(tmp_path.glob('c33_preview.*'))) == 2
    assert git('status', '--short') == original
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in run.iterdir()}
