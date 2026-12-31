"""Exercise the install procedure using two local revisions and a fake report."""
import fcntl
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).parent / 'slurm_scripts/papers_install.sh'
HELPER = 'tests/slurm_scripts/papers_install.py'
PLAN = 'tests/experiments/papers/plan.py'
ORIGINAL = ("BACK_OF_QUEUE = (NOISE_REST_STEP, PRETRAINING_COMPARISON, "
            "f'search_{REPS_EXCLUDED_SEARCH}', PRETRAINING_STEP)\n")
REVIEWED = ORIGINAL.replace('PRETRAINING_COMPARISON, ', '')
LOCAL = ['scripts/build_pretraining_molecule_list.py'] + [
    f'tests/experiments/papers/{name}.py' for name in
    ('pretraining', 'pretraining_features', 'pretraining_files',
     'pretraining_inputs', 'pretraining_ready', 'pretraining_encoders')]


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
    (scratch / PLAN).write_text(ORIGINAL)
    for index in range(getattr(request, 'param', 0)):
        (scratch / f'slurm-{index}.out').write_text('old output\n')
    git('add', '.')
    git('commit', '-qm', 'old')
    start = git('rev-parse', 'HEAD')
    git('checkout', '-q', '-b', 'candidate')
    (scratch / HELPER).parent.mkdir(exist_ok=True, parents=True)
    (scratch / HELPER).write_bytes(SCRIPT.with_suffix('.py').read_bytes())
    git('add', HELPER)
    if getattr(request, 'param', 0) == -3:
        (scratch / PLAN).write_text(ORIGINAL + 'another = 2\n')
    if getattr(request, 'param', 0) in (-1, -2):
        overlap = LOCAL[-1] if request.param == -2 else LOCAL[0]
        (scratch / overlap).write_text('a = 2\n')
    (scratch / 'setup.sh').write_text(r'''
[[ "$KIRBY_SKIP_INSTALLS" == 1 ]] || return 2
python3() {
    [[ "$*" == *"papers_tonight.py --run $EXPECTED_RUN --worker-repo $EXPECTED_REPO --original-folds --details"* ]] || return 4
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
    if [[ "$CASE" == plan_* ]]; then
        cmp tests/experiments/papers/plan.py "$EXPECTED_REPO/tests/experiments/papers/plan.py" || return 7
        if [[ "$CASE" == plan_during ]]; then echo 'another = 3' >> "$EXPECTED_REPO/tests/experiments/papers/plan.py"; fi
    fi
    if [[ "$CASE" == local_* ]]; then
        for name in scripts/build_pretraining_molecule_list.py tests/experiments/papers/pretraining*.py; do
            cmp "$name" "$EXPECTED_REPO/$name" || return 7
        done
        if [[ "$CASE" == local_production ]]; then echo 'a = 3' >> "$EXPECTED_REPO/scripts/build_pretraining_molecule_list.py"; fi
        if [[ "$CASE" == local_preview ]]; then echo 'a = 3' >> scripts/build_pretraining_molecule_list.py; fi
    fi
    echo 'Preview only. No settings, results or jobs changed.'
    if [[ "$*" == *--before-install ]]; then
        if [[ "$CASE" == busy ]]; then echo 'Papers job 14381211 active'; return 1; fi
        if [[ "$CASE" == unchecked ]]; then return 0; fi
        echo 'Installation check | No active or unconfirmed Papers jobs for this run.'
    fi
}
''')
    git('commit', '-qam', 'updated')
    target = git('rev-parse', 'HEAD')
    git('checkout', '-q', 'similarity-metrics-study')
    git('fetch', '-q', '.', 'candidate')

    def install(case='ok', *, revision=target):
        proc = subprocess.run(['bash', '-s', '--', '--install', revision, str(run)],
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


@pytest.mark.parametrize('case', ['error', 'short', 'dirty', 'concurrent', 'different_branch', 'preview',
                                  'busy', 'unchecked'])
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
    if case == 'busy':
        assert '14381211 active' in result.stdout
    if case == 'dirty':
        assert (scratch / 'setup.sh').read_text() == 'local edits'
    if case == 'concurrent':
        assert 'added outside installer' in (scratch / 'setup.sh').read_text()


@pytest.mark.parametrize('installation', [122], indirect=True)
@pytest.mark.parametrize('edited', [LOCAL[:-1], LOCAL], ids=['six', 'with_encoders'])
def test_keep_local_pretraining_and_slurm_deletions(installation, monkeypatch, edited):
    from slurm_scripts import papers_install, papers_tonight

    scratch, start, target, git, install = installation
    run = scratch.parent / 'run with spaces'
    (run / 'logs' / 'install_check_earlier').write_text('old report')
    monkeypatch.setattr(papers_tonight, 'TESTS', scratch / 'tests')
    for i, name in enumerate(edited):
        (scratch / name).write_text(f'a = {i + 20}\n')
    (scratch / LOCAL[0]).chmod(0o755)
    for path in scratch.glob('slurm-*.out'):
        path.unlink()
    before = papers_install.changes(scratch)
    assert set(before['files']) == set(edited) and len(before['deleted']) == 122
    for base in (start, target):
        result = install('local_edits')
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert 'Keeping 122 Slurm logs deleted' in result.stdout
        assert git('rev-parse', 'HEAD') == target
        assert papers_install.changes(scratch) == before
        log = Path(result.stdout.split('Full report ')[1].splitlines()[0]).parent
        assert json.loads((log / 'before.json').read_text())['revision'] == base
        assert json.loads((log / 'installed.json').read_text())['local'] == before
        for name in edited:
            assert (log / 'preserved' / name).read_bytes() == (scratch / name).read_bytes()
        assert papers_install.verify(scratch, run, target) == len(edited)
        assert papers_tonight._worker_code(scratch, run)
    (scratch / edited[-1]).write_text('a = 77\n')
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


@pytest.mark.parametrize('installation,overlap', [(-1, LOCAL[0]), (-2, LOCAL[-1])], indirect=['installation'])
def test_stop_if_update_overlaps_pretraining_edit(installation, overlap):
    scratch, start, _, git, install = installation
    path = scratch / overlap
    path.write_text('a = 4\n')
    result = install('local_edits')
    assert result.returncode != 0 and 'would touch a locally changed file' in result.stderr
    assert git('rev-parse', 'HEAD') == start
    assert path.read_text() == 'a = 4\n'


def test_preserve_only_the_reviewed_queue_change(installation, monkeypatch):
    from slurm_scripts import papers_install, papers_tonight

    scratch, start, target, git, install = installation
    run = scratch.parent / 'run with spaces'
    monkeypatch.setattr(papers_tonight, 'TESTS', scratch / 'tests')
    for path in LOCAL:
        (scratch / path).write_text('a = 7\n')
    before = papers_install.changes(scratch)
    (scratch / PLAN).write_text(REVIEWED)
    with pytest.raises(ValueError, match='changed'):
        papers_install._check_production(scratch, start, before)
    assert not papers_tonight._worker_code(scratch, run)
    saved = papers_install.changes(scratch)
    assert set(saved['files']) == {*LOCAL, PLAN}
    for _ in range(2):
        result = install('plan_ok')
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert git('rev-parse', 'HEAD') == target
        assert papers_install.changes(scratch) == saved
        assert papers_install.verify(scratch, run, target) == 8
        assert papers_tonight._worker_code(scratch, run)
        log = Path(result.stdout.split('Full report ')[1].splitlines()[0]).parent
        assert (log / 'preserved' / PLAN).read_text() == REVIEWED
    (scratch / PLAN).write_text(REVIEWED + 'unreviewed = 1\n')
    assert not papers_tonight._worker_code(scratch, run)


@pytest.mark.parametrize('edit', [REVIEWED + 'new = 1\n', REVIEWED.replace('PRETRAINING_STEP', 'other'),
                                  ORIGINAL + '# unrelated\n', ''])
def test_refuse_other_plan_changes(installation, edit):
    scratch, start, _, git, install = installation
    (scratch / PLAN).write_text(edit)
    result = install()
    assert result.returncode and 'reviewed queue edit' in result.stderr
    assert git('rev-parse', 'HEAD') == start and (scratch / PLAN).read_text() == edit


@pytest.mark.parametrize('installation', [-3], indirect=True)
def test_preserved_plan_cannot_hide_updates(installation):
    scratch, start, _, git, install = installation
    (scratch / PLAN).write_text(REVIEWED)
    result = install()
    assert result.returncode and 'would touch a locally changed file' in result.stderr
    assert git('rev-parse', 'HEAD') == start and (scratch / PLAN).read_text() == REVIEWED


def test_late_edit_to_reviewed_queue_stops_install(installation):
    scratch, start, _, git, install = installation
    (scratch / PLAN).write_text(REVIEWED)
    result = install('plan_during')
    assert result.returncode and 'reviewed queue edit' in result.stderr
    assert git('rev-parse', 'HEAD') == start
    assert (scratch / PLAN).read_text() == REVIEWED + 'another = 3\n'


def test_worker_detected_after_queue_check(installation):
    """An active worker between claims still needs the checkout."""
    from slurm_scripts import papers_install

    scratch, start, target, git, install = installation
    # The first preview creates the file even when an earlier job is still running.
    assert install('busy').returncode != 0
    with papers_install.protect_worker(scratch), papers_install.protect_worker(scratch):
        result = install()
        assert result.returncode and 'worker is using this checkout' in result.stderr
        assert git('rev-parse', 'HEAD') == start
    assert install().returncode == 0
    assert git('rev-parse', 'HEAD') == target
    with papers_install.protect_worker(scratch):
        # Rechecking identical code does not replace any worker files.
        assert install('busy').returncode == 0
    assert git('status', '--porcelain') == ''


@pytest.mark.parametrize('name', [
    'tests/experiments/papers/qm9_structures.tsv.gz',
    'tests/experiments/cliffs/CLIFF_SETTINGS.json',
    'tests/experiments/blueprint_transfer_pairs.txt',
    'tests/experiments/framework/f18_distance_metric_sweep.py',
    'tests/experiments/beans/fit.py',
])
def test_worker_reads_inputs_even_when_its_own_code_is_unchanged(installation, name):
    from slurm_scripts import papers_install, papers_tonight

    scratch, _, target, git, install = installation
    assert install().returncode == 0
    # Change just the reference file in the test repository.
    git('checkout', '-q', 'candidate')
    path = scratch / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('new version')
    git('add', name)
    git('commit', '-qm', 'change only one input')
    changed = git('rev-parse', 'HEAD')
    git('checkout', '-q', 'similarity-metrics-study')
    git('fetch', '-q', '.', 'candidate')

    busy = install('busy', revision=changed)
    assert busy.returncode and '14381211 active' in busy.stdout
    assert git('rev-parse', 'HEAD') == target and not path.exists()
    with papers_install.protect_worker(scratch):
        blocked = install(revision=changed)
        assert blocked.returncode and 'worker is using this checkout' in blocked.stderr
        assert git('rev-parse', 'HEAD') == target and not path.exists()
    assert install(revision=changed).returncode == 0
    assert path.read_text() == 'new version'
    assert git('diff', '--name-only', target, 'HEAD', '--', *papers_tonight._worker_paths()) == name


def test_worker_starting_during_update_reloads_entry_point(installation):
    from slurm_scripts import papers_install

    scratch, _, _, _, _ = installation
    launch = scratch.parent / 'worker.py'
    launch.write_text("""
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from slurm_scripts import papers_install
entry = 'earlier'
original = papers_install.fcntl.flock
def observed(file, mode):
    try:
        original(file, mode)
    except BlockingIOError:
        print('waiting for update', flush=True)
        raise
papers_install.fcntl.flock = observed
with papers_install.protect_worker(Path(sys.argv[2])):
    print(entry, sys.argv[3], sys.dont_write_bytecode)
""")
    with papers_install._lock_path(scratch).open('a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        proc = subprocess.Popen([sys.executable, '-B', str(launch), str(SCRIPT.parents[1]), str(scratch),
                                 'outer fold 3'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=6)
            assert proc.stdout.readline().strip() == 'waiting for update'
            launch.write_text(launch.read_text().replace("entry = 'earlier'", "entry = 'updated'"))
            fcntl.flock(handle, fcntl.LOCK_UN)
            stdout, stderr = proc.communicate(timeout=6)
            assert (proc.returncode, stdout.strip(), stderr) == (0, 'updated outer fold 3 True', '')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


@pytest.mark.parametrize('ignored', [False, True])
def test_extra_worker_module_blocks_installation_and_a_false_match(installation, monkeypatch, ignored, capsys):
    from slurm_scripts import papers_install, papers_tonight

    scratch, start, target, git, install = installation
    run = scratch.parent / 'run with spaces'
    monkeypatch.setattr(papers_tonight, 'TESTS', scratch / 'tests')
    module = 'tests/experiments/papers/pretraining_helpers.py'
    extra = scratch / module
    extra.write_text('VERSION = 42')
    if ignored:
        (scratch / '.git/info/exclude').write_text(module + '\n')
    match = papers_tonight._worker_code(scratch, run)
    result = install()
    assert not match, 'The worker has an extra module outside the reviewed revision'
    assert module in capsys.readouterr().out
    assert result.returncode != 0 and module in result.stderr
    assert git('rev-parse', 'HEAD') == start
    assert extra.read_text() == 'VERSION = 42'
    with pytest.raises(ValueError, match='pretraining_helpers'):
        papers_install.verify(scratch, run, start)


def test_extra_module_only_in_review_copy_blocks_install(installation):
    scratch, start, target, git, install = installation
    preview = scratch.parent / f'preview_{target}'
    git('worktree', 'add', '--detach', str(preview), target)
    module = preview / 'src/kirby/models/custom.py'
    module.parent.mkdir(parents=True)
    module.write_text('EXAMPLE = 1')
    result = install()
    assert result.returncode != 0 and 'src/kirby/models/custom.py' in result.stderr
    assert git('rev-parse', 'HEAD') == start
    assert module.read_text() == 'EXAMPLE = 1'


def test_local_notes_and_results_are_outside_worker_code_checks(installation, monkeypatch):
    from slurm_scripts import papers_tonight

    scratch, _, target, git, install = installation
    notes = scratch / 'tests/experiments/papers/check.log'
    notes.write_text('private check')
    (scratch / 'elsewhere.py').write_text('EXAMPLE = 1')
    monkeypatch.setattr(papers_tonight, 'TESTS', scratch / 'tests')
    assert papers_tonight._worker_code(scratch)
    assert install().returncode == 0
    assert git('rev-parse', 'HEAD') == target
    assert notes.read_text() == 'private check'


def test_untracked_pretraining_module_checked_in_both_copies(installation, monkeypatch):
    from hashlib import sha256
    from slurm_scripts import papers_install as api, papers_tonight

    scratch, start, target, git, _ = installation
    run = scratch.parent / 'run with spaces'
    name = 'tests/experiments/papers/pretraining_selformer.py'
    content = b'DIAGNOSTIC = 1\n'
    monkeypatch.setitem(api.REVIEWED_NEW, name, sha256(content).hexdigest())
    monkeypatch.setattr(papers_tonight, 'TESTS', scratch / 'tests')
    path = scratch / name
    path.write_bytes(content)
    path.chmod(0o640)
    source_mode = path.stat().st_mode & 0o777
    (scratch / PLAN).write_text(REVIEWED)
    before = api.changes(scratch)
    assert set(before['files']) == {PLAN, name}
    assert before['files'][name] == {'sha256': sha256(content).hexdigest(),
                                     'mode': source_mode, 'untracked': True}
    assert not papers_tonight._worker_code(scratch, run)
    calls = []

    def report(repo, preview, current, _report, files, *, check_workers):
        assert current == run and check_workers and files == before['files']
        assert (preview / name).read_bytes() == content
        assert (preview / name).stat().st_mode & 0o777 == source_mode
        assert api.changes(preview) == before
        calls.append(preview)

    monkeypatch.setattr(api, '_report', report)
    api.install(scratch, run, target)
    assert git('rev-parse', 'HEAD') == target != start and len(calls) == 1
    assert git('ls-files', '--others', '--', name) == name
    assert path.read_bytes() == content and path.stat().st_mode & 0o777 == source_mode
    assert (next((run / 'logs').glob('install_check_*')) / 'preserved' / name).read_bytes() == content
    assert api.verify(scratch, run, target) == 2
    assert papers_tonight._worker_code(scratch, run)
    path.write_bytes(content + b'# changed\n')
    with pytest.raises(ValueError, match='changed worker file'):
        api.verify(scratch, run, target)
    assert not papers_tonight._worker_code(scratch, run)


@pytest.mark.parametrize('fault', ['other_bytes', 'symlink', 'hard_link', 'ignored', 'other_name'])
def test_unreviewed_pretraining_module_never_installed(installation, fault, monkeypatch):
    from slurm_scripts import papers_install as api
    scratch, start, _, git, install = installation
    name = 'tests/experiments/papers/pretraining_selformer.py'
    assert api.REVIEWED_NEW[name] == '1f59e22d534340bced8f3f5c9c8ce94d0a8ebb2bf6caba8da69434f4b4b085ee'
    if fault == 'other_name':
        name = name.replace('_selformer', '_new')
    path = scratch / name
    original = (scratch / PLAN).read_bytes()
    if fault == 'symlink':
        path.symlink_to(scratch / PLAN)
    elif fault == 'hard_link':
        # Check the link count even on external drives that cannot create a hard link.
        import stat
        from hashlib import sha256
        path.write_bytes(b'MODULE = 1\n')
        monkeypatch.setitem(api.REVIEWED_NEW, name, sha256(path.read_bytes()).hexdigest())
        original_stat = Path.stat

        def linked(item, *args, **kwargs):
            record = original_stat(item, *args, **kwargs)
            if item != path:
                return record
            fields = list(record)
            fields[stat.ST_NLINK] = 2
            return os.stat_result(fields)

        monkeypatch.setattr(Path, 'stat', linked)
        with pytest.raises(ValueError, match='extra worker file'):
            api.changes(scratch)
    else:
        path.write_bytes(b'NEW = 1\n')
    if fault == 'ignored':
        (scratch / '.git/info/exclude').write_text(name + '\n')
    before = path.read_bytes()
    result = install()
    assert result.returncode != 0 and name in result.stderr
    assert git('rev-parse', 'HEAD') == start and path.read_bytes() == before
    assert original == (scratch / PLAN).read_bytes()


@pytest.mark.parametrize('fault', ['existing', 'broken_link', 'changed', 'different_module'])
def test_private_copy_requires_an_unused_path_and_the_exact_review(tmp_path, monkeypatch, fault):
    from hashlib import sha256
    from slurm_scripts import papers_install as api
    name = 'tests/experiments/papers/pretraining_selformer.py'
    content = b'DIAGNOSTIC = 2\n'
    data = {'sha256': sha256(content).hexdigest(), 'untracked': True, 'mode': 0o640}
    monkeypatch.setitem(api.REVIEWED_NEW, name, data['sha256'])
    if fault == 'different_module':
        name = name.replace('_selformer', '_other')
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    if fault == 'broken_link':
        path.symlink_to(tmp_path / 'missing')
    elif fault == 'existing':
        path.write_bytes(b'keep')
    elif fault == 'changed':
        content += b'# changed\n'
    with pytest.raises(ValueError):
        api.preserve_in_copy(tmp_path, name, data, content)
    if fault == 'existing':
        assert path.read_bytes() == b'keep'
    else:
        assert not path.exists() and path.is_symlink() == (fault == 'broken_link')


def test_private_check_uses_reviewed_files_while_workers_run(installation):
    import fcntl
    from slurm_scripts import papers_install as api

    repo, start, version, git, _ = installation
    root = repo.parent / 'run with spaces'
    (root / 'ledger.json').write_text('{"status": "running"}')
    (repo / PLAN).write_text(REVIEWED)
    before = {p: p.read_bytes() for p in (root / 'ledger.json', root / 'RUN_SETTINGS.json', repo / PLAN)}
    with api._lock_path(repo).open('a+b') as worker:
        fcntl.flock(worker, fcntl.LOCK_SH)
        first = api.prepare_check(repo, root, version)
        assert first == api.prepare_check(repo, root, version)
        assert first.parent == root.parent and api.head(first) == version
        assert (first / PLAN).read_text() == REVIEWED
        assert api.head(repo) == start and not list((root / 'logs').iterdir())
        assert all(p.read_bytes() == contents for p, contents in before.items())
    with api._lock_path(repo).open('a+b') as installing:
        fcntl.flock(installing, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            api.prepare_check(repo, root, version)
    (first / PLAN).write_text(ORIGINAL)
    with pytest.raises(ValueError, match='separate copy'):
        api.prepare_check(repo, root, version)
    assert git('rev-parse', 'HEAD') == start and (repo / PLAN).read_text() == REVIEWED


@pytest.mark.parametrize('installation', [-3], indirect=True)
def test_private_check_cannot_cover_a_local_queue_edit(installation):
    from slurm_scripts import papers_install as api
    repo, start, version, _, _ = installation
    root = repo.parent / 'run with spaces'
    (root / 'ledger.json').write_text('{}')
    (repo / PLAN).write_text(REVIEWED)
    with pytest.raises(ValueError, match='overlaps'):
        api.prepare_check(repo, root, version)
    assert api.head(repo) == start and (repo / PLAN).read_text() == REVIEWED
