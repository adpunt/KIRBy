"""The short controls are separate from the Papers workers and submissions."""
import os
from pathlib import Path
import signal
import subprocess

import pytest

from experiments.papers import ledger
from slurm_scripts import papers_first_checks as checks


def _make(tmp_path, name='fresh'):
    run = tmp_path / name
    shared = tmp_path / 'shared'
    shared.mkdir()
    ledger.main(['init', '--run', str(run), '--no-pointer', '--shared-cache', str(shared),
                 '--datasets', 'logd'])
    return run


def test_wrong_shell_cannot_change_a_recorded_check(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, '_validate', lambda _: pytest.fail('Unexpected ledger access'))
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setattr(checks.socket, 'gethostname', lambda: 'arc-login02.arc.ox.ac.uk')
    with pytest.raises(ValueError, match='allocated session'):
        checks.check(tmp_path, record=True, reaction_only=True)
    monkeypatch.setattr(checks.socket, 'gethostname', lambda: 'arc-c297')
    monkeypatch.setattr(checks.sys, 'prefix', '/opt/base')
    with pytest.raises(ValueError, match='source ./setup.sh'):
        checks.check(tmp_path, record=True, reaction_only=True)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(checks.sys, 'prefix', '/data/stat-cadd/scat9264/py311-kirby')
    monkeypatch.setattr(checks.sys, 'version_info', (3, 11, 3))
    checks._check_session()


def test_reaction_timeout_holds_only_dependent_builds_until_recorded_success(tmp_path, monkeypatch, capsys):
    from experiments.papers import resources

    root, shared = tmp_path / 'new', tmp_path / 'shared'
    shared.mkdir()
    tasks = ('buchwald_hartwig', 'bh_doyle_plates', 'logd')
    ledger.main(['init', '--run', str(root), '--no-pointer', '--shared-cache', str(shared),
                 '--datasets', *tasks])
    current = ledger.PapersLedger(root)
    original = current.load()
    args = ['--run', str(root), '--reaction-only']
    statuses = iter([None, 0, 0])

    def probe(name, seconds, argv, log, env):
        assert name == 'check_reaction' and seconds == 600
        log.write_text('Timeout (0:01:30)!\n  File "old.py", line 1 in startup\n'
                       'RXNMapper | import | 146.2 seconds\n'
                       'Timeout (0:01:30)!\n  File "rxnmapper.py", line 16 in load\n')
        return next(statuses)

    def held():
        return [t for t in tasks if current.hold_reason(
            current.row(t), current.stage_of(current.row(t), 'reps'))]

    monkeypatch.setattr(checks, '_run', probe)
    assert checks.main([*args, '--record']) == 1
    output = capsys.readouterr().out
    assert 'rxnmapper.py' in output and 'old.py' not in output
    assert 'RXNMapper | import | 146.2 seconds' in output
    assert held() == list(tasks[:2])
    assert not resources.first_cuda_views(current, current.settings(), tasks[0])
    assert checks.main(args) == 0 and held() == list(tasks[:2])
    assert checks.main([*args, '--record']) == 0 and held() == []
    assert current.load() == original


def test_record_only_on_the_two_surveys(tmp_path, monkeypatch, capsys):
    run = _make(tmp_path)
    paths = [run / name for name in ('ledger.json', 'RUN_SETTINGS.json', 'events.jsonl', 'PAPERS.md')]
    initial = {path: path.read_bytes() for path in paths}
    seen = {}

    def run_check(name, seconds, args, log, env):
        assert log.parent.parent == run / 'logs'
        assert not log.exists()
        assert env['KIRBY_CACHE_DIR'] == str(run / 'cache')
        assert env['KIRBY_PAPERS_GPU'] == '0' and env['CUDA_VISIBLE_DEVICES'] == ''
        assert 'KIRBY_PAPERS_RUN' not in env and 'PYTHONPATH' not in env
        assert env['TMPDIR'] == str(log.parent)
        seen[name] = seconds, args
        log.write_text('one line\n')
        return 0

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'old')
    monkeypatch.setenv('KIRBY_PAPERS_GPU', '1')
    monkeypatch.setattr(checks, '_run', run_check)
    assert checks.main(['--run', str(run), '--record', '--moleculeace-dir', str(tmp_path)]) == 0
    dest = ['--run', str(run)]
    assert seen == {
        'check_numbering': (60, []), 'check_reaction': (600, dest),
        'check_molecular_views': (180, [*dest, '--record']),
        'check_antibody_views': (180, [*dest, '--record']),
        'search_start': (180, dest), 'check_pretraining_encoders': (180, []),
        'check_paper3_dependencies': (180, ['--data-dir', str(tmp_path)])}
    assert {path: path.read_bytes() for path in paths} == initial
    assert os.environ['KIRBY_PAPERS_RUN'] == 'old'
    assert 'No worker started.' in capsys.readouterr().out


def test_early_native_crash_reports_the_signal_and_first_frames(tmp_path, monkeypatch, capsys):
    run = _make(tmp_path)

    def crash(name, seconds, args, log, env):
        log.write_text('Caught signal 4\n/path/extension.so(+0x14)\n' +
                       'libpython3.11.so(PyImport_ImportModuleLevelObject)\n' * 500 +
                       '  File "loading.py", line 17 in read\n')
        return -signal.SIGILL

    monkeypatch.setattr(checks, '_run', crash)
    assert checks.check(run, reaction_only=True) == 1
    output = capsys.readouterr().out
    assert 'check_reaction | signal 4' in output
    assert 'extension.so' in output and 'loading.py' in output
    assert output.count('PyImport_ImportModuleLevelObject') == 1


def test_independent_probes_keep_their_logs_after_a_failure_and_a_timeout(tmp_path, monkeypatch, capsys):
    run = _make(tmp_path)
    completed = []

    def run_check(name, seconds, args, log, env):
        assert '--record' not in args and '--apply' not in args
        completed.append(name)
        if name == 'check_paper3_dependencies':
            assert args == ['--noise-only']
        log.write_text('task | check required | order changed\n' if name == 'check_molecular_views'
                       else 'normal output\n')
        return {'check_molecular_views': 1, 'check_reaction': None}.get(name, 0)

    monkeypatch.setattr(checks, '_run', run_check)
    for _ in range(2):
        assert checks.check(run) == 1
        out = capsys.readouterr().out
        assert 'task | check required | order changed' in out
        assert 'check_reaction | timeout' in out
        assert 'MoleculeACE and mmpdb unchecked' in out
        assert completed[-1] == 'check_paper3_dependencies'
    saved = list((run / 'logs').glob('first_checks_*/check_molecular_views.log'))
    assert len(saved) == 2


@pytest.mark.parametrize('problem', ['old', 'linked', 'linked_logs', 'worker_smoke', 'shared_views'])
def test_unsafe_folder_stops_before_a_log_or_probe(tmp_path, monkeypatch, problem):
    run = _make(tmp_path, 'run_2026_11_03' if problem == 'old' else 'new')
    if problem == 'linked':
        link = tmp_path / 'alias'
        link.symlink_to(run, target_is_directory=True)
        run = link
    elif problem == 'linked_logs':
        (run / 'logs').rename(run / 'real')
        (run / 'logs').symlink_to(run / 'real', target_is_directory=True)
    elif problem == 'worker_smoke':
        import json
        path = run / 'RUN_SETTINGS.json'
        path.write_text(json.dumps(dict(json.loads(path.read_text()), worker_smoke=True)))
    elif problem == 'shared_views':
        reps = run / 'cache' / 'rep_cache'
        reps.rename(run / 'private')
        reps.symlink_to(run / 'private', target_is_directory=True)
    monkeypatch.setattr(checks, '_run', lambda *args: pytest.fail('unexpected control'))
    with pytest.raises(ValueError):
        checks.check(str(run), record=True)
    assert not list((run / 'logs').iterdir())


def test_real_child_release_and_timeout_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, 'PAPERS', tmp_path)
    script = tmp_path / 'probe.py'
    script.write_text("print('a complete log')\n")
    log = tmp_path / 'ok.log'
    assert checks._run('probe', 10, [], log, dict(os.environ)) == 0
    assert log.read_text().strip() == 'a complete log'
    with pytest.raises(FileExistsError):
        checks._run('probe', 10, [], log, dict(os.environ))
    calls = []

    class Interrupted:
        returncode = None
        pid = 123

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired('probe', timeout)
            calls.append('wait')

    def start(cmd, **kw):
        assert Path(cmd[2]) == script
        assert kw['start_new_session'] is True and kw['stdin'] == subprocess.DEVNULL
        return Interrupted()

    monkeypatch.setattr(checks.subprocess, 'Popen', start)
    monkeypatch.setattr(checks.os, 'killpg', lambda pid, sig: calls.append((pid, sig)))
    assert checks._run('probe', 10, [], tmp_path / 'timeout.log', dict(os.environ)) is None
    assert calls == [(123, signal.SIGKILL), 'wait']


def test_summary_retains_missing_view_counts_and_ignores_progress(tmp_path, capsys):
    log = tmp_path / 'log'
    log.write_text('one | missing independent copies 2 | first, second\n'
                   'two | missing ordered copies 0 | none\nthree | missing ordered copies 1 | third\n'
                   'Survey names saved for scheduling only | 3 prediction tasks\n')
    checks._summary('check_antibody_views', log, False)
    assert '3 views | 2 prediction tasks' in capsys.readouterr().out
    log.write_text('rxnfp: 0% | progress\nRXNFP | 3 control reactions | 256 finite features\n')
    checks._summary('check_reaction', log, False)
    assert capsys.readouterr().out.strip() == 'RXNFP | 3 control reactions | 256 finite features'


def test_augmentation_child_gets_a_deadline_without_changing_the_parent(tmp_path, monkeypatch):
    import time

    monkeypatch.setattr(checks, 'PAPERS', tmp_path)
    (tmp_path / 'one.py').write_text("import os\nprint(os.environ['KIRBY_PAPERS_TIMEOUT_AT'])\n")
    log = tmp_path / 'one.log'
    env = dict(os.environ, KIRBY_PAPERS_RUN=str(tmp_path))
    env.pop('KIRBY_PAPERS_TIMEOUT_AT', None)
    start = time.time()
    assert checks._run('one', 10, [], log, env) == 0
    assert int(start + 10) <= int(log.read_text()) <= int(time.time() + 10)
    assert 'KIRBY_PAPERS_TIMEOUT_AT' not in env
