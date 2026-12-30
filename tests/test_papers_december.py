"""Exercise December commands with private ledgers and fixed Slurm replies."""
import hashlib
import json
import shlex
import subprocess

import pytest

from experiments.papers import enable_augmentation, plan, retry_failed_searches as retry
from slurm_scripts import papers_december as arc, papers_first_experiments as first
from test_papers_checked_experiments import checked  # noqa: F401
from test_papers_paper2_start import december  # noqa: F401
from test_papers_retry_failed_searches import CHECK, KEY, TASK, example, matching_worker  # noqa: F401


def extend(root):
    methods = ['capped', 'uncapped']
    token = enable_augmentation.change(root, methods)
    enable_augmentation.change(root, methods, token)


def test_original_hybrid_and_c04_use_the_same_example_after_adding_searches(checked):
    live = checked.live
    root = live.root
    private = first.checks.prepare(root, existing=True)
    (root / 'cache' / 'rep_cache').mkdir(exist_ok=True, parents=True)
    extend(root)
    settings = live.settings()
    live.load()
    assert settings['searches']['pruned']['augmentation'] == ['capped', 'uncapped']
    assert private == first.checks.prepare(root, existing=True)
    searches = live.stage_of(live.row(checked.task), 'search_pruned')['units']
    assert len(searches) == 15 and searches['search_f3']['status'] == 'ok'
    first.open_checked(root, ['c04'])
    assert checked.live.settings() == settings
    first.open_checked(root, ['c04'], apply=True)
    assert live.settings() == {**settings, 'early_experiments': {'paper2': ['c04']}}
    assert not live.settings()['open']['paper3']
    assert first.checks.prepare(root, existing=True) == private
    first.open_checked(root, ['c04'], apply=True)
    assert live.settings() == {**settings, 'early_experiments': {'paper2': ['c04']}}


def test_retry_after_both_searches_keeps_earlier_failures(example, matching_worker):
    current = example
    # AbCoV KD has no donor views. A second task needs both added searches.
    with current.locked():
        current.state['rows']['herg_ki'] = plan.build_rows(['herg_ki'])['herg_ki']
    step = current.stage_of(current.row(TASK), retry.STEP)
    records = {k: dict(v) for k, v in step['units'].items()}
    token = retry.review(current.root, CHECK)
    extend(current.root)
    assert token == retry.review(current.root, CHECK)
    retry.review(current.root, CHECK, token)
    current.load()
    step = current.stage_of(current.row(TASK), retry.STEP)
    assert KEY in current.runnable_units(current.row(TASK), step)
    for key, original in records.items():
        unit = step['units'][key]
        assert all(unit[k] == v for k, v in original.items())
        assert retry.approved(unit) == (key == KEY)


@pytest.fixture
def shell(tmp_path, monkeypatch):
    saved = tmp_path / 'run'
    saved.mkdir()
    (saved / 'RUN_SETTINGS.json').write_text(json.dumps({'searches': {'pruned': {}}}))
    (saved / 'ledger.json').write_text('{}')
    queue = tmp_path / 'reader.pyz'
    queue.write_bytes(b'reader')
    monkeypatch.setattr(arc, 'RUN', saved)
    monkeypatch.setattr(arc, 'QUEUE', queue)
    monkeypatch.setattr(arc, 'QUEUE_DIGEST', hashlib.sha256(queue.read_bytes()).hexdigest())
    monkeypatch.setattr(arc, 'REPO', tmp_path / 'KIRBy')
    monkeypatch.setattr(arc, 'HERE', tmp_path / 'reviewed file.py')
    for name in ('SLURM_JOB_ID', 'SLURM_JOB_PARTITION', 'SLURM_CLUSTER_NAME'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(arc, 'git', lambda *args: 'similarity-metrics-study' if args[0] == 'branch' else arc.OLD)
    calls = []

    def refuse(*args, **kwargs):
        pytest.fail(f'Unexpected subprocess {args}')

    monkeypatch.setattr(subprocess, 'run', refuse)

    def fake(args, **kwargs):
        calls.append(args)
        if 'status' in args or '--status' in args:
            return 'Remaining | 13 confirmed active | 103 ready | 3,618 cannot start now\n'
        if '--ahead' in args:
            return 'Preview only | 17 additional ARC jobs | --preview-id 1234567890abcdef\n'
        if '--methods' in args:
            return ('Main pruned search | 31 tasks with augmentation features | original plus capped and uncapped\n'
                    'Additional searches | 310 | original scores and attempts retained\n'
                    'Preview only | 11112222333344445555 | no changes or submissions\n')
        if '--check' in args:
            return 'Preview only | 16 reviewed retries | --apply aaaaaaaaaaaaaaaaaaaa\n'
        assert '--only' in args

    monkeypatch.setattr(arc, 'run', fake)
    return calls


def session(monkeypatch):
    for name, value in [('CLUSTER_NAME', 'arc'), ('JOB_PARTITION', 'interactive'), ('JOB_ID', '123')]:
        monkeypatch.setenv('SLURM_' + name, value)


def test_active_status_and_apply_are_separate(shell, capsys):
    arc.main([])
    output = capsys.readouterr().out
    assert 'searches 11112222333344445555' in output
    assert 'install' not in output and 'unchanged' in output
    assert len(shell) == 2
    assert not any('--apply' in args for args in shell)
    arc.main(['searches', '11112222333344445555'])
    assert shell[-1][-5:] == ['--methods', 'capped', 'uncapped', '--apply', '11112222333344445555']
    assert not any('--ahead' in args for args in shell)


@pytest.mark.parametrize('active', [True, False])
def test_install_requires_an_idle_run_in_an_interactive_allocation(shell, monkeypatch, active):
    if active:
        session(monkeypatch)
    with pytest.raises(ValueError, match='unchanged|interactive'):
        arc.main(['install'])


@pytest.mark.parametrize('text', ['Missing claims', 'Remaining | 1 confirmed active |',
                                  'Remaining | 0 confirmed active |\nRemaining | 0 confirmed active |'])
def test_unclear_status_is_not_permission_to_install(text):
    assert not arc.idle(text)


@pytest.mark.parametrize('version', [arc.OLD, arc.WORKER])
def test_queue_prints_one_command_for_the_current_request_only(shell, monkeypatch, version, capsys):
    monkeypatch.setattr(arc, 'revision', lambda: version)
    arc.main(['queue'])
    out = capsys.readouterr().out
    assert out.count('--preview-id') == 1
    line, = (s for s in out.splitlines() if '--preview-id' in s)
    assert '--dry-run' not in line
    assert '--ahead 0' in line and line.endswith('--preview-id 1234567890abcdef')
    assert 'source ./setup.sh' in line
    assert len(shell) == 1 and '--preview-id' not in shell[0]
    assert ('--dry-run' in shell[0]) == (version == arc.WORKER)
    assert str(arc.RUN) in line or str(arc.QUEUE) in line


def test_changed_queue_reader_refused_before_launch(shell):
    arc.QUEUE.write_bytes(b'changed')
    with pytest.raises(ValueError, match='queue reader'):
        arc.main(['queue'])
    assert not shell


@pytest.mark.parametrize('args', [['review'], ['retries', 'f' * 20], ['c04']])
def test_older_checkout_cannot_activate_new_work(shell, monkeypatch, args):
    session(monkeypatch)
    with pytest.raises(ValueError, match='reviewed worker'):
        arc.main(args)
    assert not shell


def test_two_independent_checks_before_release(shell, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    session(monkeypatch)
    arc.main(['review'])
    assert len(shell) == 2 and not any('--apply' in args for args in shell)
    assert shell[0].count('--check') == 3 and shell[1][-2:] == ['--only', 'c04']
    lines = [s for s in capsys.readouterr().out.splitlines() if s.startswith('python3 ')]
    assert len(lines) == 2
    for label in lines:
        argv = shlex.split(label)
        assert argv[:3] == ['python3', '-B', str(arc.HERE)]
        arc.main(argv[3:])
    assert shell[2][-2:] == ['--apply', 'a' * 20]
    assert shell[3][-3:] == ['--only', 'c04', '--apply']
    assert not any('paper3' in args or '--preview-id' in args for args in shell)


def test_one_unavailable_review_does_not_suppress_the_other(shell, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    session(monkeypatch)
    def fail():
        raise ValueError('different attempts')
    monkeypatch.setattr(arc, 'retries', fail)
    with pytest.raises(ValueError, match='No changes'):
        arc.main(['review'])
    assert shell[-1][-2:] == ['--only', 'c04']
    assert ' c04' in capsys.readouterr().out


def test_install_uses_only_the_pinned_revision_after_an_idle_check(shell, monkeypatch, capsys):
    session(monkeypatch)
    version = arc.OLD

    def fake_git(*args):
        if args[0] == 'branch':
            return 'similarity-metrics-study'
        if args[0] == 'rev-parse':
            return version
        if args[0] == 'merge-base':
            assert args == ('merge-base', '--is-ancestor', arc.WORKER, 'FETCH_HEAD')
            return ''
        assert args == ('show', arc.WORKER + ':tests/slurm_scripts/papers_install.sh')
        return '# reviewed installer'

    def install(args, *, cwd, input, text, check):
        nonlocal version
        assert args == ['bash', '-s', '--', '--install', arc.WORKER, str(arc.RUN)]
        assert input == '# reviewed installer\n' and cwd == arc.REPO and text and check
        version = arc.WORKER

    monkeypatch.setattr(arc, 'git', fake_git)
    monkeypatch.setattr(arc, 'run', lambda *args, **kw: 'Remaining | 0 confirmed active | 100 ready | 0 closed\n')
    monkeypatch.setattr(subprocess, 'run', install)
    arc.main(['install'])
    assert version == arc.WORKER
    assert arc.command('review') in capsys.readouterr().out


def test_wrong_revision_and_malformed_preview_do_not_write(shell, monkeypatch):
    monkeypatch.setattr(arc, 'git', lambda *args: 'similarity-metrics-study' if args[0] == 'branch' else 'f' * 40)
    with pytest.raises(ValueError, match='revision'):
        arc.main(['searches', '1' * 20])
    for args in (['searches', '0' * 16], ['retries'], ['c04', '0' * 20], ['queue', '0' * 20]):
        with pytest.raises(SystemExit):
            arc.main(args)
    assert not shell


def test_no_demand_does_not_print_a_submission_command(shell, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'run', lambda *args, **kw: 'Enough waiting jobs for all ready work.\n')
    arc.main(['queue'])
    out = capsys.readouterr().out
    assert '--preview-id' not in out and 'Enough waiting jobs' in out


def test_underlying_reader_gets_the_project_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'REPO', tmp_path)
    (tmp_path / 'setup.sh').write_text('test "$KIRBY_SKIP_INSTALLS" = 1 && export TEST_PAPERS_SETUP=ready\n')
    out = arc.run(['bash', '-c', 'echo "$TEST_PAPERS_SETUP/$1"', 'worker', 'argument with spaces'], capture=True)
    assert out == capsys.readouterr().out == 'ready/argument with spaces\n'
