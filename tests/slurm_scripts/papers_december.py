"""December ARC commands. Run the installed readers and print the next exact command.

Extract this file outside the active checkout. Changing switches requires a
separate command. Only the queue program can submit a reviewed job request.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HOME = Path('/data/stat-ecr/scat9264')
REPO = HOME / 'KIRBy'
RUN = HOME / 'papers/run_2026_12_18_72fe9ec7'
QUEUE = RUN.parent / 'papers_queue_9438890b11b8.pyz'
QUEUE_DIGEST = '9438890b11b86ffb44b64ad3abb5edf2be59cb2ebd090bbc0146f6739c1c5f3d'
OLD = '1e8bd14559717c4e88b7d63679e9d6ff23ed1131'
WORKER = '6d4614bd7c1a8be4fe2c902a37757a73da754806'
CHECKS = ('check_ginkgo_skxs5fq5', 'check_ginkgo_onhw6mzk', 'check_ginkgo_1x400jp2')
SCRIPTS = Path('tests/slurm_scripts')
PAPERS = Path('tests/experiments/papers')
HERE = Path(__file__).resolve()
PY = ['python3', '-Bu']
SESSION = 'srun --clusters=arc -p interactive --time=04:00:00 --cpus-per-task=8 --mem=64G --pty /bin/bash'


def command(*args):
    return shlex.join(['python3', '-B', str(HERE), *args])


def git(*args):
    return subprocess.check_output(['git', '--no-pager', *args], cwd=REPO, text=True).strip()


def revision():
    if REPO.resolve() != REPO or RUN.resolve() != RUN:
        raise ValueError('Check the production folder and December run.')
    if not (RUN / 'RUN_SETTINGS.json').is_file() or not (RUN / 'ledger.json').is_file():
        raise ValueError('Check the December run directory.')
    if git('branch', '--show-current') != 'similarity-metrics-study':
        raise ValueError('Check the production branch.')
    head = git('rev-parse', 'HEAD')
    if head not in (OLD, WORKER):
        raise ValueError(f'Check the new ARC revision {head[:12]} before using the December commands.')
    return head


def run(args, *, capture=False, silent=False):
    """Use the same environment as the workers. Never evaluate pasted output."""
    setup = ('export KIRBY_SKIP_INSTALLS=1\n'
             'source ./setup.sh >&2 || exit 1\n'
             'export PYTHONPATH="$PWD/src:$PWD/tests"\n'
             'exec "$@"')
    p = subprocess.run(['bash', '-c', setup, 'papers', *args], cwd=REPO,
                       stdout=subprocess.PIPE if capture else None, text=True)
    if p.stdout and (not silent or p.returncode):
        print(p.stdout, end='', flush=True)
    p.check_returncode()
    return p.stdout


def queue_args(head, *, status):
    if head == OLD:
        if QUEUE.is_symlink() or hashlib.sha256(QUEUE.read_bytes()).hexdigest() != QUEUE_DIGEST:
            raise ValueError('Check the ARC queue reader from 28 December.')
        base = [*PY, str(QUEUE)]
        if status:
            return [*base, '--status', '--track']
    else:
        base = [*PY, str(SCRIPTS / 'queue_ledgers.py')]
        if status:
            return [*base, 'status', '--run', str(RUN), '--summary', '--track']
        base += ['submit', 'ready', '--papers-only', '--run', str(RUN), '--dry-run']
    return [*base, '--ahead', '0', '--time', '2-00:00:00', '--longer', '3-00:00:00']


def queue_preview(head):
    args = queue_args(head, status=False)
    message = run(args, capture=True, silent=True)
    # Include the project environment when printing a command for another shell.
    for line in message.splitlines():
        if not line.startswith(('sbatch ', 'No submission yet.', 'python3 -Bu ', 'Preview only | ')):
            print(line)
    ids = re.findall(r'^Preview only \| ([1-9]\d*) additional ARC jobs \| --preview-id ([0-9a-f]{16})$',
                     message, re.M)
    if len(ids) == 1:
        count, token = ids[0]
        args = [arg for arg in args if arg != '--dry-run']
        print(f'ARC login | to request the {count} additional jobs shown above')
        print('cd ' + str(REPO) + ' && export KIRBY_SKIP_INSTALLS=1 && source ./setup.sh && '
              + shlex.join([*args, '--preview-id', token]))
    print('If the queue changes, get a fresh preview with')
    print(command('queue'))


def searches(token=None):
    args = [*PY, str(PAPERS / 'enable_augmentation.py'), '--run', str(RUN),
            '--methods', 'capped', 'uncapped']
    if token:
        args += ['--apply', token]
    out = run(args, capture=True)
    if not token:
        ids = re.findall(r'^Preview only \| ([0-9a-f]{20}) \| no changes or submissions$', out, re.M)
        if ids:
            if len(ids) != 1 or 'Additional searches | 310 |' not in out or '31 tasks with augmentation features' not in out:
                raise ValueError('The preview differs from the 31 reviewed tasks. Check before adding searches.')
            print('To keep the originals and add both methods, run')
            print(command('searches', ids[0]))
            return
    print('Check job coverage on ARC login with')
    print(command('queue'))


def interactive():
    env = os.environ
    if (env.get('SLURM_CLUSTER_NAME') != 'arc' or env.get('SLURM_JOB_PARTITION') != 'interactive'
            or not env.get('SLURM_JOB_ID', '').isdigit()):
        raise ValueError('Run inside an ARC interactive allocation. From ARC login use\n' + SESSION)


def idle(message):
    return (len(re.findall(r'^Remaining \|', message, re.M)) == 1
            and bool(re.search(r'^Remaining \| 0 confirmed active \|', message, re.M)))


def install(head):
    interactive()
    if head == OLD and not idle(run(queue_args(head, status=True), capture=True)):
        raise ValueError('Leave the active worker unchanged. Check the queue again with\n' + command())
    # The installer checks the original local edits, the separate copy, all
    # saved original folds and current claims before a fast-forward.
    git('merge-base', '--is-ancestor', WORKER, 'FETCH_HEAD')
    source = git('show', WORKER + ':tests/slurm_scripts/papers_install.sh')
    subprocess.run(['bash', '-s', '--', '--install', WORKER, str(RUN)],
                   cwd=REPO, input=source + '\n', text=True, check=True)
    if revision() != WORKER:
        raise ValueError('Check the installed revision before opening experiments.')
    print('Review the 16 antibody retries and C04 with')
    print(command('review'))


def retries(token=None):
    args = [*PY, str(PAPERS / 'retry_failed_searches.py'), '--run', str(RUN)]
    for check in CHECKS:
        args += ['--check', check]
    if token:
        args += ['--apply', token]
    out = run(args, capture=True)
    if not token:
        ids = re.findall(r'^Preview only \| 16 reviewed retries \| --apply ([0-9a-f]{20})$', out, re.M)
        if len(ids) == 1:
            print('To permit one more attempt on each of the 16 reviewed folds, run')
            print(command('retries', ids[0]))


def c04(apply=False):
    args = [*PY, str(SCRIPTS / 'papers_first_experiments.py'), '--run', str(RUN), '--only', 'c04']
    if apply:
        args.append('--apply')
    run(args)
    if not apply and 'c04' not in selected():
        print('To open only C04 from Paper 2, run')
        print(command('c04'))
    elif apply and selected() == {'c04'}:
        print('To run one fresh C04 calculation inside a free ARC interactive allocation')
        print('cd ' + str(REPO) + ' && bash tests/slurm_scripts/papers_worker.sh --run '
              + str(RUN) + ' --interactive-distances start')


def selected():
    cfg = json.loads((RUN / 'RUN_SETTINGS.json').read_text())
    return {name for keys in cfg.get('early_experiments', {}).values() for name in keys}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('action', nargs='?', default='status',
                   choices=['status', 'searches', 'queue', 'install', 'review', 'retries', 'c04'])
    p.add_argument('id', nargs='?')
    a = p.parse_args(argv)
    if a.id is not None and (a.action not in ('searches', 'retries') or not re.fullmatch('[0-9a-f]{20}', a.id)):
        p.error('Only searches and retries take their reviewed preview ID.')
    if a.action == 'retries' and not a.id:
        p.error('Check the current failed searches with the review command first.')
    head = revision()
    if a.action == 'queue':
        try:
            queue_preview(head)
        except subprocess.CalledProcessError:
            print('No submission by this preview. To check the latest demand use', file=sys.stderr)
            print(command('queue'), file=sys.stderr)
            raise
    elif a.action == 'searches':
        searches(a.id)
    elif a.action == 'status':
        message = run(queue_args(head, status=True), capture=True)
        cfg = json.loads((RUN / 'RUN_SETTINGS.json').read_text())
        print('To repeat this check at any time')
        print(command())
        if not cfg['searches']['pruned'].get('augmentation'):
            searches()
        else:
            print('Check current job coverage on ARC login with')
            print(command('queue'))
        if head == OLD:
            if idle(message):
                print('If needed, request one interactive session from ARC login and wait for a node')
                print(SESSION)
                print('Inside the session, verify and install the reviewed worker with')
                print(command('install'))
            else:
                print('Leave the active checkout unchanged. Repeat the check when the current workers finish.')
        else:
            print('Inside the interactive allocation, check C04 and the antibody retries')
            print(command('review'))
    elif a.action == 'install':
        install(head)
    else:
        if head != WORKER:
            raise ValueError('Wait for the reviewed worker. Check the current run with\n' + command())
        interactive()
        if a.action == 'review':
            failures = []
            for check in (retries, c04):
                try:
                    check()
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    failures.append(check.__name__)
                    print(f'{check.__name__} | check failed | {exc}', file=sys.stderr)
            if failures:
                raise ValueError('No changes from this review. Check ' + ', '.join(failures))
        else:
            if a.action == 'retries':
                retries(a.id)
            else:
                c04(apply=True)
            print('After the requested changes, check the queue on ARC login')
            print(command('queue'))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Stopped | {exc}')
