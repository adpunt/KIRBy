"""Check the Papers worker code with the local ARC pretraining files in place."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


PRETRAINING = {'scripts/build_pretraining_molecule_list.py'} | {
    f'tests/experiments/papers/{name}.py' for name in (
        'pretraining', 'pretraining_features', 'pretraining_files',
        'pretraining_inputs', 'pretraining_ready', 'pretraining_encoders')
}
# The December checkout has this module outside Git. Keep its exact reviewed
# contents and file mode in the private copy without adding it to the index.
REVIEWED_NEW = {
    'tests/experiments/papers/pretraining_selformer.py':
        '1f59e22d534340bced8f3f5c9c8ce94d0a8ebb2bf6caba8da69434f4b4b085ee',
}
QUEUE_PLAN = 'tests/experiments/papers/plan.py'
BRANCH = 'similarity-metrics-study'


def git(repo, *args):
    return subprocess.run(['git', '--no-pager', *args], cwd=repo, check=True,
                          stdout=subprocess.PIPE).stdout


def worker_paths():
    """Cover code and reference files the same job can read on a later calculation."""
    return ('setup.sh', 'tests/precompute_reps.py', 'scripts/build_pretraining_molecule_list.py',
             'tests/slurm_scripts/papers_worker.sh', 'tests/slurm_scripts/ledgers_worker.sh',
             'tests/slurm_scripts/papers_install.py', 'tests/slurm_scripts/papers_views.py',
             'tests/slurm_scripts/queue_ledgers.py', 'tests/slurm_scripts/see_every_kind.py',
             'tests/slurm_scripts/papers_interactive.py', 'tests/slurm_scripts/papers_early_checks.py',
             'tests/slurm_scripts/papers_first_checks.py', 'tests/slurm_scripts/papers_tonight.py',
             'tests/slurm_scripts/papers_first_experiments.py',
             'tests/slurm_scripts/papers_first_experiments.sh',
             'tests/experiments/decided_grid.json', ':(glob)tests/experiments/*.py',
             'tests/experiments/blueprint_transfer_pairs.txt',
             'tests/experiments/papers/qm9_structures.tsv.gz',
             'tests/experiments/cliffs/CLIFF_SETTINGS.json',
             'tests/experiments/framework/f18_distance_metric_sweep.py',
             'tests/experiments/fi2010/*.py', 'tests/experiments/lsst/*.py', 'tests/experiments/beans/*.py',
             'tests/experiments/benchmarks/b11_ucr_crop_views.py',
             'tests/experiments/framework/f41_per_series_model_scores.py',
             'tests/experiments/framework/f41_per_time_step_model_scores.py',
             'tests/experiments/papers/*.py', 'tests/experiments/orchestrate/*.py',
             'tests/experiments/pretrain_rep/*.py', 'tests/experiments/feature_selectors/*.py',
             'tests/experiments/complexity/*.py', 'tests/experiments/similarity/*.py',
             'tests/experiments/similarity_metrics/*.py',
             'tests/experiments/noise/*.py', 'tests/experiments/cliffs/*.py',
             'src/kirby/*.py', 'src/noise_inject/*.py')


def _lock_path(repo):
    # A linked worktree has its own Git directory and can run independent checks.
    directory = os.fsdecode(git(repo, 'rev-parse', '--absolute-git-dir')).strip()
    return Path(directory) / 'kirby-papers.lock'


def protect_worker(repo):
    """Keep this worker's code available until its last calculation finishes."""
    if not (repo / '.git').exists():
        return None
    try:
        handle = _lock_path(repo).open('rb')
    except FileNotFoundError:
        # The installer creates the lock before its first check of older workers.
        return None
    try:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        # Reload the entry point too if the installer was replacing files at launch.
        fcntl.flock(handle, fcntl.LOCK_SH)
        args = getattr(sys, 'orig_argv', [sys.executable, *sys.argv])
        os.execv(sys.executable, [sys.executable, *args[1:]])
    return handle


def head(repo):
    return git(repo, 'rev-parse', 'HEAD').decode().strip()


def _clean_index(repo):
    if git(repo, 'diff', '--cached', '--name-only', 'HEAD', '--'):
        raise ValueError('Staged changes in ' + str(repo) + '. Keep them and check the files.')


def _reviewed_queue_edit(repo, content):
    """Only allow the change to when pretraining comparisons can start."""
    if git(repo, 'diff', '--no-ext-diff', '--summary', 'HEAD', '--', QUEUE_PLAN):
        return False
    original = git(repo, 'cat-file', 'blob', 'HEAD:' + QUEUE_PLAN)
    before = (b"BACK_OF_QUEUE = (NOISE_REST_STEP, PRETRAINING_COMPARISON, "
              b"f'search_{REPS_EXCLUDED_SEARCH}', PRETRAINING_STEP)\n")
    after = before.replace(b'PRETRAINING_COMPARISON, ', b'')
    lines = original.splitlines(keepends=True)
    if lines.count(before) != 1:
        return False
    lines[lines.index(before)] = after
    return content == b''.join(lines)


def reviewed_extra_files(repo, names):
    """Inspect ignored files too. A recognised name alone never permits an extra file."""
    saved = {}
    for raw in names:
        if not raw:
            continue
        name = os.fsdecode(raw)
        path = repo / name
        if (name not in REVIEWED_NEW or not path.is_file() or path.resolve() != path
                or path.stat().st_nlink != 1):
            raise ValueError(f'Keep the extra worker file {name} and review it before installing.')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != REVIEWED_NEW[name]:
            raise ValueError(f'Keep the changed worker file {name} and review it before installing.')
        saved[name] = {'sha256': digest, 'mode': path.stat().st_mode & 0o777, 'untracked': True}
    return saved


def changes(repo):
    """Keep the known pretraining files and the reviewed queue edit. Check them again before installation."""
    _clean_index(repo)
    extras = git(repo, 'ls-files', '--others', '-z', '--', *worker_paths())
    saved = reviewed_extra_files(repo, extras.split(b'\0'))
    diff = git(repo, 'diff', '--no-ext-diff', '--no-renames', '--name-status',
               '-z', 'HEAD', '--').decode().split('\0')[:-1]
    deleted = []
    for status, name in zip(diff[::2], diff[1::2]):
        if status == 'D' and re.fullmatch(r'slurm-[0-9]+\.out', name):
            deleted.append(name)
            continue
        path = repo / name
        if (status != 'M' or name not in PRETRAINING | {QUEUE_PLAN} or path.resolve() != path
                or not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError(f'Keep the local change to {name} and review it before installing.')
        content = path.read_bytes()
        mode = path.stat().st_mode & 0o777
        if name == QUEUE_PLAN and not _reviewed_queue_edit(repo, content):
            raise ValueError(f'Keep the local change to {name}. Only the reviewed queue edit can be preserved.')
        saved[name] = {'sha256': hashlib.sha256(content).hexdigest(), 'mode': mode}
    return {'files': saved, 'deleted': deleted}


def _check_production(repo, revision, local):
    if (git(repo, 'branch', '--show-current').decode().strip() != BRANCH
            or head(repo) != revision or changes(repo) != local):
        raise ValueError('The production branch, revision or local edits changed. Repeat the check.')


def _check_preview(preview, version, local):
    expected = dict(files=local['files'], deleted=[])
    if (preview.is_symlink() or Path(os.fsdecode(git(preview, 'rev-parse', '--show-toplevel')).strip()) != preview
            or head(preview) != version or changes(preview) != expected):
        raise ValueError(f'Check the separate copy at {preview}')


def _receipt(repo, version, local):
    return {'checkout': str(repo), 'revision': version, 'local': local}


def verify(repo, run, version):
    """Recognise only the local edits checked with this exact installation."""
    if (git(repo, 'branch', '--show-current').decode().strip() != BRANCH
            or not (run / 'RUN_SETTINGS.json').is_file()):
        raise ValueError('Check the production branch and Papers run.')
    current = head(repo)
    if current != version:
        git(repo, 'merge-base', '--is-ancestor', version, current)
        git(repo, 'diff', '--quiet', version, current, '--', '.', ':(exclude)*.md')
    local = changes(repo)
    if local['files']:
        expected = _receipt(repo, current, local)
        for folder in (run / 'logs').glob('install_check_*'):
            path = folder / 'installed.json'
            if (folder.is_dir() and not folder.is_symlink() and path.is_file()
                    and not path.is_symlink() and json.loads(path.read_text()) == expected):
                break
        else:
            raise ValueError('The local edits have no matching installation report.')
    return len(local['files'])


def preserve_in_copy(root, name, data, content):
    """Write only to the isolated checkout. New modules must have an unused path."""
    dst = root / name
    if dst.resolve() != dst or hashlib.sha256(content).hexdigest() != data['sha256']:
        raise ValueError(f'Check the saved local file {dst}')
    if data.get('untracked'):
        if REVIEWED_NEW.get(name) != data['sha256'] or dst.exists():
            raise ValueError(f'Check the separate worker file at {dst}')
        with dst.open('xb') as stream:
            stream.write(content)
    else:
        if (name not in PRETRAINING | {QUEUE_PLAN} or not dst.is_file()
                or dst.stat().st_nlink != 1):
            raise ValueError(f'Check {dst}')
        dst.write_bytes(content)
    dst.chmod(data['mode'])


def _preview(repo, run, version, local, log):
    files = local['files']
    suffix = ''
    if files:
        suffix = '_' + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:20]
        for name in files:
            copy = log / 'preserved' / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            content = (repo / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != files[name]['sha256']:
                raise ValueError(f'{name} changed while copying. Repeat the check.')
            copy.write_bytes(content)
            copy.chmod(files[name]['mode'])
    path = run.parent / f'preview_{version}{suffix}'
    if not path.is_symlink() and not path.exists():
        git(repo, 'worktree', 'add', '-q', '--detach', str(path), version)
        for name, data in files.items():
            preserve_in_copy(path, name, data, (log / 'preserved' / name).read_bytes())
    _check_preview(path, version, local)
    return path


def _report(repo, preview, run, report, files, *, check_workers):
    script = """
        export KIRBY_SKIP_INSTALLS=1
        source ./setup.sh || exit 1
        options=()
        if [[ "$3" == check ]]; then options+=(--before-install); fi
        if (( $# > 3 )); then
            command python3 -I -B -c '
from pathlib import Path
import sys
for name in sys.argv[1:]:
    compile(Path(name).read_bytes(), name, "exec")
' "${@:4}" || exit 1
        fi
        export PYTHONPATH="$PWD/src:$PWD/tests"
        python3 -Bu tests/slurm_scripts/papers_tonight.py --run "$1" --worker-repo "$2" \
            --original-folds --details "${options[@]}"
    """
    with report.open('x') as fh:
        proc = subprocess.run(['bash', '-c', script, 'check', str(run), str(repo),
                               'check' if check_workers else 'verify', *files],
                              cwd=preview, stdout=fh, stderr=subprocess.STDOUT)
    complete = summary = details = False
    checked = not check_workers
    with report.open(errors='replace') as fh:
        for line in fh:
            if line.startswith('  ') and not details:
                continue
            if not line.startswith('  '):
                details = line.startswith(('Failed, no automatic retry |', 'Check saved results |',
                                           'Missing from plan |', 'Job status unconfirmed |',
                                           'Waiting for other requirements |'))
            checked |= line.strip() == 'Installation check | No active or unconfirmed Papers jobs for this run.'
            summary |= line.startswith('Original pruned folds | ')
            complete |= line.strip() == 'Preview only. No settings, results or jobs changed.'
            print(line, end='')
    if proc.returncode or not complete or not summary or not checked:
        raise ValueError(f'Incomplete or failed verification. Production is unchanged. See {report}')


def install(repo, run, version):
    if not (run / 'RUN_SETTINGS.json').is_file() or not (run / 'logs').is_dir():
        raise ValueError('Check the production Papers run')
    if Path(os.fsdecode(git(repo, 'rev-parse', '--show-toplevel')).strip()) != repo:
        raise ValueError('Run from the top of the production checkout')
    start = head(repo)
    local = changes(repo)
    _check_production(repo, start, local)
    if git(repo, 'merge-base', start, version).decode().strip() == start:
        target = version
    else:
        git(repo, 'merge-base', '--is-ancestor', version, start)
        git(repo, 'diff', '--quiet', version, start, '--', '.', ':(exclude)*.md')
        target = start
    paths = sorted(local['files']) + local['deleted']
    if paths and git(repo, 'diff', '--no-renames', '--name-only', start, target, '--', *paths):
        raise ValueError('The update would touch a locally changed file. No changes made.')
    log = Path(tempfile.mkdtemp(prefix='install_check_', dir=run / 'logs'))
    report = log / 'report.txt'
    print(f'Production {start[:8]} | checking {version[:8]}\nFull report {report}', flush=True)
    (log / 'before.json').write_text(json.dumps(_receipt(repo, start, local), indent=2))
    preview = _preview(repo, run, version, local, log)
    print(f"Checking with {len(local['files'])} locally edited files. "
          f"Keeping {len(local['deleted'])} Slurm logs deleted.", flush=True)
    if local['files']:
        print('Copies of local edits saved in', log / 'preserved', flush=True)
    changing = target != start and bool(git(repo, 'diff', '--no-ext-diff', '--name-only',
                                             start, target, '--', *worker_paths()))
    with _lock_path(repo).open('a+b') as lock:
        _report(repo, preview, run, report, local['files'], check_workers=changing)
        if changing:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError('A Papers worker is using this checkout. Production is unchanged.') from exc
        _check_preview(preview, version, local)
        _check_production(repo, start, local)
        if target != start:
            git(repo, 'merge', '--ff-only', '--no-overwrite-ignore', '-q', target)
        _check_production(repo, target, local)
    (log / 'installed.json').write_text(json.dumps(_receipt(repo, target, local), indent=2))
    print(f'Installed | {target[:8]} | {repo}')
    print('Waiting jobs will read this checkout. Existing jobs may still use earlier code.')
    print('No jobs submitted. Experiment settings and results unchanged.')


def prepare_check(repo, run, version):
    """Make the same isolated copy as the installer while existing jobs keep their code."""
    if (not (run / 'RUN_SETTINGS.json').is_file() or not (run / 'ledger.json').is_file()
            or not (run / 'logs').is_dir() or (run / 'logs').is_symlink()
            or Path(os.fsdecode(git(repo, 'rev-parse', '--show-toplevel')).strip()) != repo):
        raise ValueError('Check the production checkout and run before the private check')
    git(repo, 'merge-base', '--is-ancestor', version, 'FETCH_HEAD')
    with _lock_path(repo).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        start = head(repo)
        git(repo, 'merge-base', '--is-ancestor', start, version)
        local = changes(repo)
        _check_production(repo, start, local)
        paths = sorted(local['files']) + local['deleted']
        if paths and git(repo, 'diff', '--no-renames', '--name-only', start, version, '--', *paths):
            raise ValueError('The proposed code overlaps a local edit. Keep both copies for review.')
        # A check can run alongside other workers. Only the preparation of
        # the shared private checkout needs to be serialised.
        folder = Path(tempfile.mkdtemp(prefix='papers_check_', dir=run.parent))
        with _lock_path(repo).with_suffix('.preview.lock').open('a+b') as preparing:
            fcntl.flock(preparing, fcntl.LOCK_EX)
            preview = _preview(repo, run, version, local, folder)
        _check_production(repo, start, local)
        return preview


def main(args):
    modes = ('--install', '--verify', '--prepare-check')
    if len(args) != 3 or args[0] not in modes or not re.fullmatch('[a-f0-9]{40}', args[1]):
        raise ValueError('Expected --install, --verify or --prepare-check, COMMIT and RUN')
    mode, version, root = args
    repo, run = Path.cwd(), Path(root).resolve(strict=True)
    if mode == '--install':
        git(repo, 'merge-base', '--is-ancestor', version, 'FETCH_HEAD')
        install(repo, run, version)
    elif mode == '--prepare-check':
        print(prepare_check(repo, run, version))
    else:
        count = verify(repo, run, version)
        print(f'Checked {head(repo)[:8]} with {count} preserved local files.')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f'Stopped | {exc}')
