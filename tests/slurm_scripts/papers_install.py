"""Check the Papers worker code with the local ARC pretraining files in place."""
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
        'pretraining_inputs', 'pretraining_ready')
}
BRANCH = 'similarity-metrics-study'


def git(repo, *args):
    return subprocess.run(['git', '--no-pager', *args], cwd=repo, check=True,
                          stdout=subprocess.PIPE).stdout


def head(repo):
    return git(repo, 'rev-parse', 'HEAD').decode().strip()


def _clean_index(repo):
    if git(repo, 'diff', '--cached', '--name-only', 'HEAD', '--'):
        raise ValueError('Staged changes in ' + str(repo) + '. Keep them and check the files.')


def changes(repo):
    """Read only the six known edits. Preserve deleted Slurm output by name."""
    _clean_index(repo)
    diff = git(repo, 'diff', '--no-ext-diff', '--no-renames', '--name-status',
               '-z', 'HEAD', '--').decode().split('\0')[:-1]
    saved, deleted = {}, []
    for status, name in zip(diff[::2], diff[1::2]):
        if status == 'D' and re.fullmatch(r'slurm-[0-9]+\.out', name):
            deleted.append(name)
            continue
        path = repo / name
        if (status != 'M' or name not in PRETRAINING or path.resolve() != path
                or not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError(f'Keep the local change to {name} and review it before installing.')
        saved[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'mode': path.stat().st_mode & 0o777}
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
    """Recognise only the pretraining edits checked with this exact installation."""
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
            raise ValueError('The local pretraining edits have no matching installation report.')
    return len(local['files'])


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
            dst = path / name
            if (dst.resolve() != dst or not dst.is_file() or dst.stat().st_nlink != 1):
                raise ValueError(f'Check {dst}')
            dst.write_bytes((log / 'preserved' / name).read_bytes())
            dst.chmod(data['mode'])
    _check_preview(path, version, local)
    return path


def _report(repo, preview, run, report, files):
    script = """
        export KIRBY_SKIP_INSTALLS=1
        source ./setup.sh || exit 1
        if (( $# > 2 )); then
            command python3 -I -B -c '
from pathlib import Path
import sys
for name in sys.argv[1:]:
    compile(Path(name).read_bytes(), name, "exec")
' "${@:3}" || exit 1
        fi
        export PYTHONPATH="$PWD/src:$PWD/tests"
        python3 -Bu tests/slurm_scripts/papers_tonight.py --run "$1" --worker-repo "$2" \
            --original-folds --details
    """
    with report.open('x') as fh:
        proc = subprocess.run(['bash', '-c', script, 'check', str(run), str(repo), *files],
                              cwd=preview, stdout=fh, stderr=subprocess.STDOUT)
    complete = summary = details = False
    with report.open(errors='replace') as fh:
        for line in fh:
            if line.startswith('  ') and not details:
                continue
            if not line.startswith('  '):
                details = line.startswith(('Failed, no automatic retry |', 'Check saved results |',
                                           'Missing from plan |', 'Job status unconfirmed |',
                                           'Waiting for other requirements |'))
            summary |= line.startswith('Original pruned folds | ')
            complete |= line.strip() == 'Preview only. No settings, results or jobs changed.'
            print(line, end='')
    if proc.returncode or not complete or not summary:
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
    print(f"Checking with {len(local['files'])} local pretraining files. "
          f"Keeping {len(local['deleted'])} Slurm logs deleted.", flush=True)
    if local['files']:
        print('Pretraining copies saved in', log / 'preserved', flush=True)
    _report(repo, preview, run, report, local['files'])
    _check_preview(preview, version, local)
    _check_production(repo, start, local)
    if target != start:
        git(repo, 'merge', '--ff-only', '--no-overwrite-ignore', '-q', target)
    _check_production(repo, target, local)
    (log / 'installed.json').write_text(json.dumps(_receipt(repo, target, local), indent=2))
    print(f'Installed | {target[:8]} | {repo}')
    print('Waiting jobs will read this checkout. Existing jobs may still use earlier code.')
    print('No jobs submitted. Experiment settings and results unchanged.')


def main(args):
    if len(args) != 3 or args[0] not in ('--install', '--verify') or not re.fullmatch('[a-f0-9]{40}', args[1]):
        raise ValueError('Expected --install or --verify, COMMIT and RUN')
    mode, version, root = args
    repo, run = Path.cwd(), Path(root).resolve(strict=True)
    if mode == '--install':
        git(repo, 'merge-base', '--is-ancestor', version, 'FETCH_HEAD')
        install(repo, run, version)
    else:
        count = verify(repo, run, version)
        print(f'Checked {head(repo)[:8]} with {count} preserved pretraining files.')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f'Stopped | {exc}')
