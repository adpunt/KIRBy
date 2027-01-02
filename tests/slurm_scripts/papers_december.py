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
import socket
import subprocess
import sys
import tempfile
import time

HOME = Path('/data/stat-ecr/scat9264')
REPO = HOME / 'KIRBy'
RUN = HOME / 'papers/run_2026_12_18_72fe9ec7'
QUEUE = RUN.parent / 'papers_queue_9438890b11b8.pyz'
QUEUE_DIGEST = '9438890b11b86ffb44b64ad3abb5edf2be59cb2ebd090bbc0146f6739c1c5f3d'
OLD = '1e8bd14559717c4e88b7d63679e9d6ff23ed1131'
PREVIOUS = '6d4614bd7c1a8be4fe2c902a37757a73da754806'
BEFORE_GROUPS = '736ad34ed6dfee354c1a64ed0609b63c8cfd4488'
BEFORE_SERIAL_CHECK = 'f7c4936af48dba04d57957b40d79a90c07357daa'
BEFORE_MEMORY_CHECK = 'd3ae8fcd81f91d66e831f8cfe7cc930a5f1b1e04'
WORKER = 'c9547b2583a91ce9dcc743997d6ec72b9fd46394'
C01_CHECK = '666c8dd84d10052a03f131e46c04e0abcce600a7'
CROP_CHECK = '86bad4130e2e4ee9937630d6a002ff457b9d6699'
CROP_RELEASE = '7a050fbd11f17d940eacf4badde3dfd5d20c826b'
CROP_STATUS = '4d274f9dbb48ca1d067f68a5b79558956af5bcf5'
BEANS_CHECK = '4fbaa0cc11f26daad8a3b807b6e718618bbb3538'
CROP_FIT = 'fit__e000c114b15b7f254766576e919fcc05e264d3b4335754a86ed5844f697288b7'
SCORES = '4f5283f3b85f864a40f38e30d1a97b9ca934b87c'
GROUP_READER = 'df15d140a823f0ef0cddc42355750e716cafce20'
CHECKED_WORKERS = (WORKER, CROP_CHECK)
CROP_FILES = Path('PAPERS_LEDGER_REVIEW/crop_arc')
CROP_SESSION = 'srun --clusters=arc -p interactive --time=04:00:00 --cpus-per-task=4 --mem=16G --pty /bin/bash'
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
    if head not in (OLD, PREVIOUS, BEFORE_GROUPS, BEFORE_SERIAL_CHECK, BEFORE_MEMORY_CHECK, *CHECKED_WORKERS):
        raise ValueError(f'Check the new ARC revision {head[:12]} before using the December commands.')
    return head


def _group_input(args):
    """Read the exact group check without replacing files used by running workers."""
    path = str(PAPERS / 'augmentation_groups.py')
    if args[:5] != [*PY, path, '--run', str(RUN)] or (args[5:] and
            (len(args) != 7 or args[5] != '--apply' or not re.fullmatch('[0-9a-f]{20}', args[6]))):
        raise ValueError('Check the group review command.')
    # Use the verified worker imports in PYTHONPATH. The check arrives on
    # standard input, so there is no script directory to add to sys.path.
    source = git('show', f'{GROUP_READER}:{path}')
    return [*PY, '-', *args[3:]], "__package__ = 'experiments.papers'\n" + source + '\n'


def run(args, *, capture=False, silent=False, folder=None, read_error=False, log=None,
        group_reader=False):
    """Use the same environment as the workers. Never evaluate pasted output."""
    setup = ('export KIRBY_SKIP_INSTALLS=1\n'
             'source ./setup.sh >&2 || exit 1\n'
             'export PYTHONPATH="$PWD/src:$PWD/tests"\n'
             'exec "$@"')
    if group_reader:
        if not (capture and silent and read_error and folder and log is None):
            raise ValueError('Use a private report for the group check.')
        command_line, source = _group_input(args)
        result = subprocess.run(['bash', '-c', setup, 'papers', *command_line],
                                cwd=folder, input=source, text=True, capture_output=True)
        if result.returncode:
            with tempfile.NamedTemporaryFile(mode='w', prefix='groups_', suffix='.log',
                                             dir=RUN.parent, delete=False) as report:
                report.write(result.stdout + '\n' + result.stderr)
            print(f'Group check stopped. Full report | {report.name}', file=sys.stderr)
            result.check_returncode()
        return result.stdout
    if log is not None:
        return subprocess.run(['bash', '-c', setup, 'papers', *args], cwd=folder or REPO,
                              stderr=subprocess.STDOUT, stdout=log, check=True)
    p = subprocess.run(['bash', '-c', setup, 'papers', *args], cwd=folder or REPO,
                       stderr=subprocess.PIPE if read_error else None,
                       stdout=subprocess.PIPE if capture else None, text=True)
    # Never send a failed queue check's raw output to the terminal.
    if silent and ('--status' in args or 'status' in args or '--ahead' in args):
        if p.returncode:
            print(f'Queue check stopped with exit code {p.returncode}. No submission requested.',
                  file=sys.stderr)
        p.check_returncode()
        return p.stdout
    if p.stderr and silent and read_error and not p.returncode:
        for line in p.stderr.splitlines():
            if not line.startswith(('Activated venv:', '[setup.sh]', '    splitter, grouped = ',
                                    '    cv, grouped = ')) and 'Reducing to 4-fold GroupKFold' not in line:
                print(line, file=sys.stderr, flush=True)
    elif p.stderr:
        print(p.stderr, file=sys.stderr, end='', flush=True)
    if p.stdout and (not silent or p.returncode):
        print(p.stdout, end='', flush=True)
    p.check_returncode()
    return p.stdout


def queue_args(head, *, status, ahead=0):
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
    return [*base, '--ahead', str(ahead), '--time', '2-00:00:00', '--longer', '3-00:00:00']


def queue_preview(head, *, ahead=0):
    args = queue_args(head, status=False, ahead=ahead)
    repeat = ['queue', '--ahead', str(ahead)] if ahead else ['queue']
    message = run(args, capture=True, silent=True, read_error=True)
    # One count and at most one estimate per wall time. Never echo commands or pending IDs.
    displayed = set()
    for line in message.splitlines():
        if len(line) > 165 or not line.isprintable():
            continue
        estimate = re.fullmatch(r'\d+ jobs? on arc (long|medium), [0-9:-]+, \d+ CPUs, '
                                r'\d+G, estimated start [A-Za-z0-9 :+.-]+', line)
        if estimate:
            key = estimate[1]
        elif re.fullmatch(r'\d+ waiting ARC jobs \| \d+ ready calculations \| \d+ uncovered \| '
                          r'longer jobs needed \d+ \| \d+ without matching times', line):
            key = 'waiting'
        elif ahead and re.fullmatch(
                rf'Advance jobs of at least 2-00:00:00 \| {ahead} requested \| '
                r'\d+ already waiting beyond ready work \| \d+ to add', line):
            key = 'advance'
        elif ahead and line == 'Advance jobs can start before the next work opens and leave without a calculation.':
            key = 'early'
        elif line in ('Nothing to submit. No jobs held or released.',
                      'Enough waiting jobs for all ready work.',
                      'No additional jobs requested. Nothing submitted.'):
            key = 'covered'
        else:
            continue
        if key not in displayed:
            print(line)
            displayed.add(key)
    ids = re.findall(r'^Preview only \| ([1-9]\d*) additional ARC jobs \| --preview-id ([0-9a-f]{16})$',
                     message, re.M)
    if len(ids) == 1:
        count, token = ids[0]
        print(f'ARC login | to request the {count} additional jobs shown above')
        print(command(*repeat, '--preview-id', token))
    elif 'covered' not in displayed and 'waiting' not in displayed:
        print('No confirmed request from the queue preview. Nothing submitted.')
    print('If the queue changes, get a fresh preview with')
    print(command(*repeat))


def request_jobs(head, token, *, ahead=0):
    """Run only the reviewed request. Leave receipts on ARC even after a partial submission."""
    if os.environ.get('SLURM_JOB_ID') or not re.fullmatch(r'arc-login\d+', socket.gethostname().split('.')[0]):
        raise ValueError('Use ARC login for the reviewed request.')
    args = [x for x in queue_args(head, status=False, ahead=ahead) if x != '--dry-run']
    with tempfile.NamedTemporaryFile(mode='w+', prefix='queue_', suffix='.log',
                                     dir=RUN.parent, delete=False) as log:
        print(f'ARC submission log | {log.name}', flush=True)
        try:
            run([*args, '--preview-id', token], log=log)
        except subprocess.CalledProcessError:
            failed = True
        else:
            failed = False
        log.seek(0)
        confirmed, rejected = set(), 0
        for line in log:
            match = re.fullmatch(r'submitted ([0-9]+)(?:;arc)?', line.strip())
            if match:
                confirmed.add(match[1])
            elif line.startswith('FAILED:'):
                rejected += 1
    print(f'ARC jobs confirmed | {len(confirmed)} | failures reported | {rejected}')
    if failed or rejected or not confirmed:
        raise ValueError('Check current coverage before requesting more jobs with\n' + command('counts'))
    print('Check current coverage with')
    print(command('counts'))


def queue_advice(message, head):
    """Use the live matching by wall time. A longer calculation can still lack a job."""
    lines = [line for line in message.splitlines() if line.startswith('Now | 64G |')]
    matched = len(lines) == 1 and re.fullmatch(
        r'Now \| 64G \| ([\d,]+) calculations? \| ([\d,]+) waiting ARC jobs? \| '
        r'([\d,]+) matched \| ([\d,]+) uncovered \| ([\d,]+) without measured times', lines[0])
    if 'changed during' in message.lower():
        matched = False
    if matched and all(re.fullmatch(r'\d{1,3}(?:,\d{3})*', n) for n in matched.groups()):
        ready, waiting, assigned, gap, unknown = (int(n.replace(',', '')) for n in matched.groups())
        if assigned + gap == ready and assigned <= waiting and unknown <= ready:
            if not gap:
                print(f'No more 64G jobs needed for current work | {ready:,} ready | {waiting:,} waiting')
                return
            print(f'Check the queue | {gap:,} of {ready:,} calculations still need a matching 64G job')
            if (not os.environ.get('SLURM_JOB_ID')
                    and re.fullmatch(r'arc-login\d+', socket.gethostname().split('.')[0])):
                try:
                    queue_preview(head)
                    return
                except subprocess.CalledProcessError:
                    print('The preview stopped. No jobs submitted by this check.')
    print('Check current job coverage on ARC login with')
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


# Checksums from the six archived sequence datasets using the December worker.
# Compare saved inputs and splits only. No inference about the success of a fit.
CHROMOSOMES = {
    ('nt_H3K27me3', 1): dict(
        labels='5fee6a3490049c5986c99bfd7288d361cd3c9738473e7de370e9e9a0b8af2315',
        groups='07b60da2751218bde30761e267e4c63bcb83821c97a420c62acb4fe8c86ebad7',
        train='30ca38617d4f55b634116a78e9004e915e98a36c9e57d47c940d3c20448f5966',
        heldout='c385a8b828f2918a4c0a47b2ea85ead050cbc7c15c2354ba518faac01a54ef48',
        inner_splits='d51fe039251bcc890df438660d76fad11a0d9ac0c121389f7d88e21ef0500a74'),
    ('nt_promoter_tata', 2): dict(
        labels='737b5a52ef8e5cf3bb4fe787dc0c4ab3753a75ba1ad26d4a468f805a2cc6ffec',
        groups='25435f49e5d2203b6fb49828613548ea080332aa2661e2d162ef9117c6089608',
        train='3796f559ebb1f7b480214cc4339e92c44d942e5591eac23192ff834c42955718',
        heldout='c4ec182ec4c304e6cc4669ba87b9e993dbe0e142cc9499ab932501c53b2f2a13',
        inner_splits='0fc3e7720e97bf0ed1b9b669d6bbdd5b109d244f393d8da1e634733c946cf28e'),
}


# Registered originals on the same ordered 5,000 samples used in the Mac split check.
CHROMOSOME_INPUTS = {
    'nt_H3K27me3': {
        'mistral_dna': (768, '2652541c96fcf27fce920580a069800de346fd2773d56fc568d4c82b471074bc'),
        'grover_dna': (768, '53f1291ddd2d07c34edb631c1c64e4d0ab984e57535c12c382148c3a0367b1b8'),
        'hyenadna': (256, 'd96d1305cb880077341d36333d2dda40ad3419216b93ce9c5516f14419a2efda'),
        'nt_v2_250m': (768, '87e161adfdc9fcb09d98e784eed691acdec99b2d46ce47bf7264db0698117325'),
        'nt_v2_500m': (1024, '9857128353d67ad31bfd82bb0eab2313371cb64e2500182998f71ab3cff649fc'),
        'tnf_canonical': (136, '8acea145e06a6cd2bc187c72898716d764d711feaf1c80c7dc1725e6a26003db'),
        'kmer3': (64, '4a9f45e4fc66e7bed36024d749d15fc103ff8abcc9446c4c90f2bbd8c3cf0c15'),
        'kmer5': (1024, '8549282b25227831e99e469ab6afdee2d41d92735e78f4aa9b5f23a642b98002'),
        'tetranuc_freq': (256, '0c200ec75724cb8d355ae2b63fd9265ed848903efdd4c98a4f42b060899866d4'),
        'kmer6': (4096, '35180607f4a1d2769c162b8672b4d0c669c4e5bbfd4a8539e20f5d70655da371'),
    },
    'nt_promoter_tata': {
        'mistral_dna': (768, 'b8a6a30b3ba3938ab18e38ec069f7810b46cb2b131ef1f1ee17d01e92842c882'),
        'grover_dna': (768, 'c15284f83298b921825f543460a68c27396d3c94c44123aa0ee2d557d5cc4d26'),
        'hyenadna': (256, 'c81a6e3aff0e4eef510ab5c0cf3f2edfc5cb4987439233a512b51985072fbe45'),
        'kmer6': (4096, '10285f7249db06d02c9bf632c202b54cd0d4877167f190e88858e76f0db59483'),
        'kmer5': (1024, 'e3a912583cd92c13b44fe0bbdae48a624284310215f4b218d0412ac064566928'),
        'tnf_canonical': (136, 'c5d3fcb63703eefe6fa21e8cac0cc8650200c4408ef41074a617358ccf63226c'),
        'kmer4': (256, '87261d7507d85a73c20c6a098d65deab76935db03827cce7d852b01ce79978a3'),
        'nt_v2_500m': (1024, '52169f21a9918d8f918bbed5f321835d290b04cc41c4f6557df0f0e1be936c9e'),
        'nt_v2_250m': (768, 'dc7e02b9b1c47b97e2eb29bc5bf78751a2987c827fd96313bd209ca5ce70d0ef'),
    },
}


def _matrix_check(task, record):
    """Read the saved matrix digests only. This does not load features on a login node."""
    expected = CHROMOSOME_INPUTS[task]
    order = record.get('view_order')
    widths = record.get('widths')
    digests = record.get('views_sha256')
    if not (isinstance(order, list) and isinstance(widths, dict) and isinstance(digests, dict)):
        return 'incomplete feature record'
    if (not all(isinstance(v, str) for v in order) or len(order) != len(expected)
            or set(order) != expected.keys() or widths.keys() != expected.keys() or digests.keys() != expected.keys()):
        return 'different set of representations'
    changed = [k for k, (n, digest) in expected.items()
               if type(widths[k]) is not int or widths[k] != n or digests[k] != digest]
    if changed:
        return 'different width or feature values for ' + ', '.join(changed)
    if order != list(expected):
        return 'feature values agree but representation order differs'
    return f'{len(expected)} ordered feature arrays match the saved Mac digests'


def _unique_fields(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError('duplicate field')
    return data


def _split_check(path, task, fold, expected):
    if any(p.is_symlink() for p in (path.parent.parent, path.parent, path)):
        return 'linked input record'
    if not path.exists():
        return 'no saved input record'
    if not path.is_file() or path.stat().st_size > 2 ** 20:
        return 'unexpected input record'
    record = json.loads(path.read_text(), object_pairs_hook=_unique_fields)
    fields = dict(task=task, fold=fold, metric='mcc', n_outer_folds=5, seed=42, inner_folds=5,
                  space='full', pruning='calibrated')
    if not isinstance(record, dict) or 'augmentation' in record or any(
            type(record.get(k)) is not type(v) or record[k] != v for k, v in fields.items()):
        return 'different search settings'
    changed = [name for name, value in expected.items() if record.get(name + '_sha256') != value]
    if changed:
        return 'missing or different ' + ', '.join(changed)
    return 'labels, groups and both sets of folds match the Mac | ' + _matrix_check(task, record)


def chromosome_inputs(cfg):
    """Read the two original MCC input records without importing models on a login node."""
    if not cfg.get('cache_dir'):
        return
    cache = Path(f"{cfg['cache_dir']}_pruned")
    for (task, fold), expected in CHROMOSOMES.items():
        # These two original searches use the ordinary MCC file name.
        path = cache / 'papers_inputs' / f'{task}__ocv5f{fold}s42.json'
        try:
            result = _split_check(path, task, fold, expected) if cache.is_absolute() else 'check cache path'
        except (OSError, ValueError, RecursionError):
            result = 'cannot verify saved input record'
        print(f'{task} | original fold {fold} | {result}')


# Alphabetically sorted names, presence of pretraining comparisons and availability of donors in
# PAPERS_LEDGER_REVIEW/tasks.tsv. No import of any dataset on the login node.
TASKS_SHA256 = 'f6cd4ca694ffa95526adec74b8e17214824637fd4cbd3e3ffa48dc58bf28d025'


def _recorded(cfg, saved):
    """Count an outer fold only when each method for that fold is recorded complete."""
    added = cfg['searches']['pruned'].get('augmentation', [])
    if (saved['kind'] != 'papers' or saved['root'] != str(RUN) or cfg['n_outer_folds'] != 5
            or not isinstance(added, list) or sorted(added) not in ([], ['capped', 'uncapped'])):
        raise ValueError
    tasks = []
    methods = {'original': [0, 0]}
    totals = {}
    complete = folds = 0
    names = {f'search_f{f}' for f in range(5)}
    for task, record in saved['rows'].items():
        steps = {s['name']: s['units'] for s in record['stages']}
        if len(steps) != len(record['stages']):
            raise ValueError
        for label, entries in steps.items():
            if not isinstance(entries, dict):
                raise ValueError
            total = totals.setdefault(label, [0, 0])
            total[1] += len(entries)
            total[0] += sum(item['status'] == 'ok' for item in entries.values())
        if record['kind'] != 'dataset':
            if steps.keys() & {'reps', 'search_pruned', 'pretraining_searches'}:
                raise ValueError
            continue
        search = steps['search_pruned']
        pretrain = 'pretraining_searches' in steps
        if (record['dataset'] != task or set(steps['reps']) != {'reps'}
                or pretrain and set(steps['pretraining_searches']) != names):
            raise ValueError
        extra = set(search) != names
        tasks.append((task, pretrain, extra))
        conditions = {'original': ''}
        if extra:
            conditions.update((m, '__' + m) for m in sorted(added))
        if set(search) != {k + s for k in names for s in conditions.values()}:
            raise ValueError
        done = names.copy()
        for method, suffix in conditions.items():
            finished = {k for k in names if search[k + suffix]['status'] == 'ok'}
            counts = methods.setdefault(method, [0, 0])
            counts[0] += len(finished)
            counts[1] += len(names)
            done &= finished
        folds += len(done)
        complete += done == names
    if len(tasks) != 39 or totals['pretraining_searches'][1] != 55:
        raise ValueError
    if added:
        identity = json.dumps(sorted(tasks), separators=(',', ':')).encode()
        if hashlib.sha256(identity).hexdigest() != TASKS_SHA256:
            raise ValueError

    def count(*labels):
        ok, planned = (sum(totals[k][i] for k in labels) for i in (0, 1))
        return f'{ok:,} of {planned:,}'

    return (
        'Recorded complete | builds ' + count('reps') + ' | pretraining searches ' + count('pretraining_searches')
        + ' | Paper 2 ' + count('paper2') + ' | Paper 3 including later noise ' + count('paper3', 'paper3_noise_rest'),
        'Pruned recorded complete | ' + ' | '.join(f'{m} {a} of {b}' for m, (a, b) in methods.items()),
        f'All required Pruned methods recorded complete | {folds} of 195 folds | {complete} of 39 tasks'
        ' | scores unchecked',
    )


def recorded_progress(cfg):
    """Report one ledger snapshot separately from Slurm and saved score verification."""
    try:
        saved = json.loads((RUN / 'ledger.json').read_text(), object_pairs_hook=_unique_fields)
        lines = _recorded(cfg, saved)
        if cfg != json.loads((RUN / 'RUN_SETTINGS.json').read_text(), object_pairs_hook=_unique_fields):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        print('Pruned counts unavailable | check the saved plan and settings')
        return
    print(*lines, sep='\n')
    return True


def interactive(session=SESSION):
    env = os.environ
    if (env.get('SLURM_CLUSTER_NAME') != 'arc' or env.get('SLURM_JOB_PARTITION') != 'interactive'
            or not re.fullmatch('[1-9][0-9]*', env.get('SLURM_JOB_ID', ''))):
        raise ValueError('Run inside an ARC interactive allocation. From ARC login use\n' + session)


def idle(message):
    """Only let the installer recheck a stable report with no live or unknown workers."""
    if (len(re.findall(r'^Remaining \|', message, re.M)) != 1
            or not re.search(r'^Remaining \| 0 confirmed active \|', message, re.M)
            or 'changed during' in message.lower()
            or re.search(r'\b[1-9][\d,]* (?:other or )?unconfirmed\b', message.lower())):
        return False
    # A Slurm FAILED job leaves a running entry until another worker checks
    # the saved attempt. The summary counts it under "other claims to check".
    # Only the separate breakdown distinguishes a final job from an unknown one.
    other = re.findall(r'\b([1-9][\d,]*) other claims? to check\b', message)
    rows = re.findall(r'^Claims \| (.*)$', message, re.M)
    if not rows:
        return not other
    if len(rows) != 1 or len(other) > 1:
        return False
    row = rows[0]
    if row.endswith(' | 0 other or unconfirmed'):
        return not other
    counts = re.fullmatch(r'([\d,]+) recorded running \| 0 confirmed active \| (.+)'
                          r' \| eligible retries already counted above', row)
    if not counts:
        return False
    ended = {}
    for part in counts[2].split(' | '):
        match = re.fullmatch(r'(other final|timeout) ([1-9][\d,]*)', part)
        if not match or match[1] in ended:
            return False
        ended[match[1]] = int(match[2].replace(',', ''))
    total = sum(ended.values())
    return (counts[1] == f'{total:,}'
            and (not other or int(other[0].replace(',', '')) <= total))


def install(head, *, target=WORKER):
    interactive()
    if target not in CHECKED_WORKERS:
        raise ValueError('Check the requested worker revision.')
    if head == CROP_CHECK and target != CROP_CHECK:
        print('The installed worker already includes the search fixes. Keep the Crop code.')
        return
    if head != target and not idle(queue_counts(head, track=True)):
        raise ValueError('Leave the active worker unchanged. Check the queue again with\n' + command())
    # The installer checks the original local edits, the separate copy, all
    # saved original folds and current claims before a fast-forward.
    git('merge-base', '--is-ancestor', target, 'FETCH_HEAD')
    source = git('show', target + ':tests/slurm_scripts/papers_install.sh')
    # The installer checks every running claim and can print a long failure report.
    with tempfile.NamedTemporaryFile(mode='w', prefix='install_', suffix='.log',
                                     dir=RUN.parent, delete=False) as report:
        print(f'Worker verification log | {report.name}', flush=True)
        try:
            subprocess.run(['bash', '-s', '--', '--install', target, str(RUN)],
                           cwd=REPO, input=source + '\n', text=True, check=True,
                           stdout=report, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as exc:
            raise ValueError(f'Worker update stopped with exit code {exc.returncode}. '
                             f'Check {report.name} before continuing.') from None
    if revision() != target:
        raise ValueError('Check the installed revision before opening experiments.')
    print(f'Worker verified | {target[:12]}')
    if target == CROP_CHECK:
        return
    print('Check capped and uncapped failures with')
    print(command('groups'))
    print('Review the separate original antibody retries, C04 and C01 with')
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
        print('Queued CPU workers can take C04. For an optional interactive calculation use 8 CPUs and 64G.')
        print('cd ' + str(REPO) + ' && bash tests/slurm_scripts/papers_worker.sh --run '
              + str(RUN) + ' --interactive-distances start')


def selected():
    cfg = json.loads((RUN / 'RUN_SETTINGS.json').read_text())
    early = cfg.get('early_experiments', {})
    names = {key for paper in ('paper2', 'paper3') for key in early.get(paper, ())}
    return names | ({'c01'} if early.get('c01_tasks') else set())


def queue_counts(head, *, track=False, quiet=False):
    """Keep the complete response for checks. Print only totals, even for older readers."""
    args = queue_args(head, status=True)
    if not track:
        args.remove('--track')
    message = run(args, capture=True, silent=True, read_error=True)
    if quiet:
        return message
    if track and re.search(r'^Progress \| \d+ active \| [1-9]\d* needing attention$', message, re.M):
        again = run([arg for arg in args if arg != '--track'], capture=True, silent=True, read_error=True)
        if re.search(r'^Progress \| \d+ active \| 0 needing attention$', again, re.M):
            print('Warnings cleared on the second reading.')
        message = again
    totals, warnings = {}, {}
    for line in message.splitlines():
        # The brief Slurm report can still include every affected job ID on one line.
        warning = re.fullmatch(r'(CHECK CPU|CHECK JOB|CHECK LOG|CHECK PROGRESS|FAILED FIT|'
                               r'QUIET|SLOW|WALL RISK) \| (\d{1,9}) affected(?: \| .*)?', line)
        if warning:
            warnings[warning[1]] = warning[2]
        elif len(line) < 160 and re.fullmatch(
                r'Remaining \| [\d,]+ confirmed active \| [\d,]+ ready \| [\d,]+ cannot start now'
                r'|Now \| 64G \| [\d,]+ calculations? \| [\d,]+ waiting ARC jobs?'
                r'(?: \| [\d,]+ matched \| [\d,]+ uncovered \| [\d,]+ without measured times)?'
                r'|Progress \| [\d,]+ active \| [\d,]+ needing attention', line):
            key = line.partition(' | ')[0]
            if key in totals:
                raise ValueError('More than one queue reading. Check again.')
            totals[key] = line
    for line in totals.values():
        print(line)
    if warnings:
        print(' · '.join(f'{name} | {count} affected' for name, count in warnings.items()))
    if 'changed during' in message.lower():
        print('Work changed during the check. Repeat the count before requesting more jobs.')
    if not totals:
        print('No queue totals available. Check the December run.')
    return message


def allocation():
    """Show the resources of the current interactive shell only."""
    job = os.environ.get('SLURM_JOB_ID', '')
    if (not re.fullmatch('[1-9][0-9]*', job) or os.environ.get('SLURM_CLUSTER_NAME') != 'arc'
            or os.environ.get('SLURM_JOB_PARTITION') != 'interactive'):
        print('No ARC interactive allocation confirmed in this shell.')
        return
    try:
        result = subprocess.check_output(
            ['squeue', '-h', '-j', job, '-o', '%i|%P|%T|%L|%C|%m|%N'],
            text=True, stderr=subprocess.PIPE, timeout=30)
    except (OSError, subprocess.SubprocessError):
        raise ValueError('Cannot check the current ARC allocation.') from None
    fields = result.strip().split('|')
    if (len(fields) != 7 or fields[:3] != [job, 'interactive', 'RUNNING']
            or not re.fullmatch('[0-9:-]{4,16}', fields[3])
            or not re.fullmatch('[1-9][0-9]{0,5}', fields[4])
            or not re.fullmatch('[0-9]{1,12}[MGT]?', fields[5])
            or fields[6].split('.')[0] != socket.gethostname().split('.')[0]
            or not re.fullmatch(r'arc-c[0-9]+(?:\.[a-zA-Z0-9.-]+)?', fields[6])):
        raise ValueError('Cannot verify one running allocation on this ARC node.')
    print(f'Current ARC session | {fields[3]} left | {fields[4]} CPUs | {fields[5]} memory')
    return fields


def private_copy(version=WORKER):
    """Use the installer’s checked copy without updating the production checkout."""
    git('merge-base', '--is-ancestor', version, 'FETCH_HEAD')
    source = git('show', version + ':tests/slurm_scripts/papers_install.py')
    output = subprocess.check_output(
        [sys.executable, '-I', '-B', '-', '--prepare-check', version, str(RUN)],
        cwd=REPO, input=source + '\n', text=True)
    folder = Path(output.strip())
    if (folder.parent != RUN.parent or folder.resolve() != folder or not folder.is_dir()
            or not re.fullmatch('preview_' + version + '(?:_[a-f0-9]{20})?', folder.name)):
        raise ValueError('Check the location of the private checkout.')
    return folder


GINKGO = ('ginkgo_hic', 'ginkgo_acsins', 'ginkgo_colloidal', 'ginkgo_titer')


def ginkgo_tasks(*, paused):
    cfg = json.loads((RUN / 'RUN_SETTINGS.json').read_text())
    names = cfg.get('paused_search_tasks' if paused else 'open_search_tasks', [])
    return [name for name in GINKGO if name in names]


def ginkgo_command(names, *, resume):
    """Print the exact list. Keep any different or unrelated pause unchanged."""
    return ('cd ' + shlex.quote(str(REPO)) + ' && export KIRBY_SKIP_INSTALLS=1 && source ./setup.sh && '
            + shlex.join([*PY, str(PAPERS / 'search_start.py'), '--run', str(RUN),
                          '--resume-task' if resume else '--pause-task', *names, '--apply']))


def group_check(head, token=None):
    """A private copy can verify predictions while the earlier worker is busy."""
    interactive()
    if token and head not in CHECKED_WORKERS:
        raise ValueError('Use the installed worker for retries. No changes made.')
    folder = REPO if head in CHECKED_WORKERS else private_copy()
    args = [*PY, str(PAPERS / 'augmentation_groups.py'), '--run', str(RUN)]
    if token:
        args += ['--apply', token]
    try:
        output = run(args, capture=True, silent=True, folder=folder, read_error=True,
                     group_reader=True)
    except subprocess.CalledProcessError:
        if not token:
            queue_counts(head)
        raise
    previews = re.findall(r'^Preview only \| (\d+) group retries \| --apply ([0-9a-f]{20})$', output, re.M)
    summary = any(line.startswith('Failed | ') for line in output.splitlines())
    other = set()
    for line in output.splitlines():
        if line.startswith('Failed | '):
            task = line.split(' | ')[1]
            if not line.endswith(' | other augmentation failures 0'):
                other.add(task)
        if (line.startswith(('Group split failures matched |', 'ARC interactive job ',
                             'Failed | ', 'Approved one retry'))
                or (not summary and 'out-of-fold predictions verified' in line)):
            print(line)
    if output.count('Group split failures matched |') != 1:
        raise ValueError('The split check did not finish. Review the output before retrying.')
    if head not in CHECKED_WORKERS:
        print(f'Private check only. ARC still uses {head[:8]}. No changes to the ledger or jobs.')
        status = queue_counts(head)
        if idle(status):
            print('To verify and install the corrected worker and check the failures again')
            print(command('install') + ' && ' + command('groups'))
        else:
            names = ginkgo_tasks(paused=False)
            if names:
                print('To pause new Ginkgo searches while earlier jobs finish')
                print(ginkgo_command(names, resume=False))
            print('Keep the current jobs. When the earlier workers finish, check again with')
            print(command('groups'))
        return
    if previews:
        if token or len(previews) != 1:
            raise ValueError('Check the failed searches again.')
        count, preview = previews[0]
        print(f'To allow one more attempt on each of {count} checked searches')
        print(command('groups', preview))
        return
    if 'No extra attempts needed' not in output and 'Approved one retry' not in output:
        raise ValueError('Check the failed searches again before lifting any pause.')
    names = ginkgo_tasks(paused=True)
    if other.intersection(names):
        print('Check other augmentation failures before resuming | ' + ', '.join(sorted(other.intersection(names))))
        names = [name for name in names if name not in other]
        if not names:
            return
    if names:
        run([*PY, str(SCRIPTS / 'papers_install.py'), '--verify', head, str(RUN)], capture=True)
        print('To resume the paused Ginkgo searches with the corrected worker')
        print(ginkgo_command(names, resume=True))
    else:
        print('No Ginkgo pause to lift. Workers can take eligible retries.')


def c01(*, apply=False):
    args = [*PY, str(SCRIPTS / 'papers_first_experiments.py'), '--run', str(RUN),
            '--only', 'c01', '--without-dnn']
    if apply:
        args.append('--apply')
    run(args)
    if not apply and 'c01' not in selected():
        print('To open C01 on the tasks listed above with all their selected models, run')
        print(command('c01'))


def _paper2_session():
    """Check one live allocation before reading any workers or changing the run."""
    interactive(CROP_SESSION)
    fields = allocation()
    if not fields:
        raise ValueError('Could not verify the interactive session.')
    match = re.fullmatch(r'(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)', fields[3])
    if not match:
        raise ValueError('Cannot read the time left in the interactive session.')
    days, hours, minutes, seconds = (int(i or 0) for i in match.groups())
    size, unit = re.fullmatch(r'(\d+)([MGT]?)', fields[5]).groups()
    memory = int(size) * {'': 1, 'M': 1, 'G': 1024, 'T': 1024**2}[unit]
    if int(fields[4]) < 4 or memory < 16384:
        raise ValueError('Use an ARC interactive session with at least 4 CPUs and 16G.')
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def _paper2_settings():
    cfg = json.loads((RUN / 'RUN_SETTINGS.json').read_text())
    if cfg.get('open', {}).get('paper2') is not False:
        raise ValueError('Check the current Paper 2 switch before opening individual experiments.')
    early = cfg.get('early_experiments', {})
    if 'c01' in early.get('paper2', ()):
        raise ValueError('C01 is already open for all tasks. No changes requested.')
    return early


def _paper2_apply(key, folder):
    """Use the installed checks, including the saved example and the locked settings write."""
    path = folder / f'{key}.log'
    args = [*PY, str(SCRIPTS / 'papers_first_experiments.py'), '--run', str(RUN), '--only', key]
    if key == 'c01':
        args.append('--without-dnn')
    elif key != 'c04':
        raise ValueError('Expected C01 or C04.')
    with path.open('x') as report:
        try:
            run([*args, '--apply'], log=report)
        except subprocess.CalledProcessError:
            report.flush()
            reason = next((line for line in reversed(path.read_text(errors='replace').splitlines())
                           if line.startswith('Check the independent experiments. ') and 'arc:' not in line), '')
            print(f'{key.upper()} | check stopped | {reason[:160] or path}', flush=True)
            return False
    early = _paper2_settings()
    if key == 'c01':
        tasks = early.get('c01_tasks')
        confirmed = (isinstance(tasks, dict) and tasks
                     and all(isinstance(models, list) and models and 'dnn' not in models
                             for models in tasks.values()))
        scope = f'{len(tasks)} tasks without a DNN' if confirmed else ''
    else:
        confirmed = 'c04' in early.get('paper2', ())
        scope = 'regression'
    if not confirmed:
        print(f'{key.upper()} | opening unconfirmed in the saved settings | {path}', flush=True)
        return False
    estimates = re.findall(rf'^{key.upper()} \| ready now \d+ \| after opening (\d+)$',
                           path.read_text(errors='replace'), re.M)
    count = f' | {estimates[0]} ready in the preview' if len(estimates) == 1 else ''
    print(f'{key.upper()} | open in the December ledger | {scope}{count}', flush=True)
    return True


def open_paper2(head, *, wait=False):
    """Open the two independent comparisons in the general ledger. Never submit jobs."""
    remaining = _paper2_session()
    _paper2_settings()
    if head not in CHECKED_WORKERS:
        deadline = time.monotonic() + remaining
        waiting = False
        while True:
            status = queue_counts(head, quiet=waiting)
            if idle(status):
                break
            if not wait or deadline - time.monotonic() < 1800:
                print('Worker unchanged. No Paper 2 switch changed. Retry in a free ARC session with')
                print(command('open-paper2', '--wait'))
                return
            if not waiting:
                print('Waiting for the current workers to finish. Leave this terminal open.', flush=True)
                waiting = True
            time.sleep(300)
            if revision() != head:
                raise ValueError('The installed version changed. Check again with\n' + command('open-paper2'))
        install(head, target=CROP_CHECK)
        head = revision()
        if head != CROP_CHECK:
            raise ValueError('Check the installed revision before opening experiments.')
    folder = Path(tempfile.mkdtemp(prefix='paper2_open_', dir=RUN.parent))
    print(f'Paper 2 reports | {folder}', flush=True)
    failed = []
    for key in ('c01', 'c04'):
        if not _paper2_apply(key, folder):
            failed.append(key.upper())
    print('General ledger workers take available work. No Slurm jobs changed.', flush=True)
    queue_advice(queue_counts(head), head)
    if failed:
        raise ValueError(f'Check {", ".join(failed)} in {folder}. Any verified opening is preserved.')


def _crop_files(folder, version=CROP_CHECK):
    names = ('check.py', 'first.py', 'ordinary.py', 'requests.json')
    if version == CROP_STATUS:
        names += ('availability.py', 'coverage.py')
    for name in names:
        path = folder / CROP_FILES / name
        if (path.resolve() != path or not path.is_file()
                or git('hash-object', '--no-filters', str(path)) != git('rev-parse', f'{version}:{CROP_FILES / name}')):
            raise ValueError(f'Check the private Crop file {name}. No fit started.')


def crop_advice(head, cfg, *, together=False):
    """Show the next check for Crop. A private fit never counts towards the live sweep."""
    step, task = 'model_sweep', 'ucr_crop'
    if step not in cfg and step not in cfg.get('open', {}):
        return False
    store = RUN.parent / ('checked_crop_' + CROP_CHECK)
    try:
        def snapshot():
            ledger = json.loads((RUN / 'ledger.json').read_text())
            entries = ledger['rows']
            if (ledger['kind'] != 'papers' or ledger['root'] != str(RUN)
                    or type(cfg['open'][step]) is not bool or not isinstance(cfg[step], dict)
                    or cfg.get('worker_smoke') or cfg.get('paper3_smoke') or 'model_sweep_smoke' in cfg):
                raise ValueError
            return {k: r for k, r in entries.items() if k.startswith('sweep:') or r.get('kind') == step}

        planned = snapshot()
        if cfg != json.loads((RUN / 'RUN_SETTINGS.json').read_text()) or planned != snapshot():
            raise ValueError
        if set(planned) != {'sweep:' + name for name in cfg[step]}:
            raise ValueError
        opened = cfg['open'][step]
        has_proof = (store / 'passed.json').is_file()
        if not planned and not opened:
            print('Crop | 0 fits in the December ledger')
            if has_proof:
                print('Check the saved ARC result in an interactive session before opening Crop')
                print(command('crop'))
            elif together:
                print('Check Crop, C01 and Pruned scores together in one fresh four-hour ARC session')
                print('From ARC login, if needed')
                print(CROP_SESSION)
                print('Inside the session')
                print(command('checks'))
            else:
                print('Check one private Crop fit in a fresh four-hour ARC session with 4 CPUs and 16G')
                print(command('crop-check'))
            return has_proof and head not in CHECKED_WORKERS
        if set(planned) == {'sweep:' + task} and head == CROP_CHECK and opened and has_proof:
            item = planned['sweep:' + task]
            planned_step, = item['stages']
            if (item['dataset'] == task and item['kind'] == step and planned_step['name'] == step
                    and list(planned_step['units']) == [CROP_FIT]):
                fit = planned_step['units'][CROP_FIT]
                state = fit['status']
                if state not in ('pending', 'running', 'ok', 'failed', 'skipped'):
                    raise ValueError
                if state == 'failed' and fit.get('fit_limit_reached') is True:
                    state = 'timed out'
                print(f'Crop | 1 fit in the December ledger | recorded {state}')
                if state not in ('running', 'pending'):
                    print('Read the saved attempt in an interactive session')
                    print(command('crop'))
                return False
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        pass
    print('Check initial fits in a free ARC interactive session before changing Crop')
    print(command('crop-status'))
    return False


def check_scores():
    """Verify each saved method in an isolated checkout with the reviewed local edits."""
    interactive(CROP_SESSION)
    folder = private_copy(SCORES)
    run([*PY, '-m', 'slurm_scripts.papers_saved_scores', '--run', str(RUN)], folder=folder, read_error=True)


def check_beans():
    """Check seven diagnostic fits. A live worker cannot claim the isolated keys."""
    interactive(CROP_SESSION)
    folder = private_copy(BEANS_CHECK)
    checker = Path('PAPERS_LEDGER_REVIEW/beans_arc.py')
    path = folder / checker
    if (path.resolve() != path or not path.is_file()
            or git('hash-object', '--no-filters', str(path)) != git('rev-parse', f'{BEANS_CHECK}:{checker}')):
        raise ValueError('Check the private BEANS file. No fit started.')
    library = [folder / name for name in ('tests', 'src', 'src/noise_inject')]
    library.append(Path('/data/stat-cadd/scat9264/grid_pkgs'))
    run(['env', 'PYTHONPATH=' + os.pathsep.join(map(str, library)), *PY, str(checker), BEANS_CHECK],
        folder=folder, read_error=True)


def crop_status():
    """Read fits and check imports privately. Keep the full report off the terminal."""
    interactive(CROP_SESSION)
    with tempfile.NamedTemporaryFile('w', prefix='crop_status_', suffix='.log',
                                     dir=RUN.parent, delete=False) as log:
        path = Path(log.name)
        print('Read-only Crop check. No jobs will change.', flush=True)
        print('Private report |', path, flush=True)
        try:
            folder = private_copy(CROP_STATUS)
            _crop_files(folder, CROP_STATUS)
            print('Reading saved fits and checking packages', flush=True)
            run([*PY, '-m', 'PAPERS_LEDGER_REVIEW.crop_arc.availability', CROP_STATUS],
                folder=folder, log=log)
        except KeyboardInterrupt:
            raise ValueError('Crop check interrupted. No jobs or ledger settings changed.') from None
        except subprocess.CalledProcessError as exc:
            if exc.returncode in (-2, 130):
                raise ValueError('Crop check interrupted. No jobs or ledger settings changed.') from None
            raise ValueError(f'Crop check incomplete. See {path}. No jobs or ledger settings changed.') from None
    summary = {}
    markers = ('Crop sequences |', 'Whole additions to review ', 'Other Crop fits in this run ',
               'Proposed CPU requests |', 'Imports passed |')
    with path.open(errors='replace') as report:
        for line in report:
            for marker in markers:
                if line.startswith(marker):
                    summary[marker] = line.strip()[:160]
    if not all(k in summary for k in ('Crop sequences |', 'Whole additions to review ', 'Imports passed |')):
        raise ValueError(f'Incomplete Crop report. See {path}. No jobs or ledger settings changed.')
    for marker in markers:
        if marker in summary:
            print(summary[marker])
    print('Crop check complete. No jobs or ledger settings changed.')


def check_crop():
    """Test the ordinary request alongside the original 39 tasks, entirely in the private copy."""
    interactive(CROP_SESSION)
    folder = private_copy(CROP_CHECK)
    _crop_files(folder)
    run([*PY, str(CROP_FILES / 'ordinary.py'), CROP_CHECK], folder=folder, read_error=True)
    print('Check readiness for the first fit with')
    print(command('crop'))


def crop_request(head, token=None, *, update=False):
    """Check the ordinary ARC fit, then offer just that request on the checked worker."""
    interactive(CROP_SESSION)
    if token and head != CROP_CHECK:
        raise ValueError('Check the installed worker before adding Crop. No request released.')
    if not (RUN.parent / ('checked_crop_' + CROP_CHECK) / 'passed.json').is_file():
        if update or token:
            raise ValueError('No verified ordinary Crop fit. No request released.')
        print('Check the first ordinary Crop fit in a free interactive session')
        print(command('crop-check'))
        return
    git('merge-base', '--is-ancestor', CROP_RELEASE, 'FETCH_HEAD')
    source = git('show', CROP_RELEASE + ':' + str(CROP_FILES / 'enrol.py'))
    if head != CROP_CHECK:
        folder = private_copy(CROP_CHECK)
        _crop_files(folder)
        result = _run_crop(source, folder, '--verify-only')
        if len(re.findall(r'^Checked Crop job \d+ and one proposed CPU fit\. No changes or submissions\.$',
                          result, re.M)) != 1:
            raise ValueError('Check the private report before installing the Crop worker')
        status = queue_counts(head)
        if not idle(status):
            print('Keep the current workers. Check again after they finish with')
            print(command('crop'))
            return
        if not update:
            print('In a free interactive session, install the checked worker and preview one Crop fit')
            print(command('crop-install'))
            return
        install(head, target=CROP_CHECK)
    _crop_files(REPO)
    result = _run_crop(source, REPO, *([token] if token else []))
    if token:
        print('On ARC login, check waiting jobs and the remaining experiments with')
        print(command())
        return
    ids = re.findall(r'^Preview only \| ([a-f0-9]{20}) \| no changes or submissions$', result, re.M)
    if len(ids) == 1:
        print('To add one pending fit and let the ledger allocate it to a general worker')
        print(command('crop', ids[0]))


def _run_crop(source, folder, *args):
    try:
        return run([*PY, '-c', source, *args], folder=folder, capture=not args or args == ('--verify-only',),
                   read_error=True)
    except subprocess.CalledProcessError as exc:
        # Do not print the Python source as part of a failed command.
        raise ValueError(f'Crop check stopped with exit code {exc.returncode}. See the message above.') from None


def check_c01(head, token):
    interactive()
    folder = private_copy(CROP_CHECK if head == CROP_CHECK else C01_CHECK)
    args = [*PY, str(SCRIPTS / 'papers_first_experiments.py'), '--run', str(RUN),
            '--only', 'c01', '--without-dnn', '--check-c01']
    if token:
        args += ['--resume', token]
    try:
        run(args, folder=folder, read_error=True)
    except subprocess.CalledProcessError as exc:
        ids = re.findall(r'C01_RESUME=([0-9a-f]{64})$', exc.stderr or '', re.M)
        if len(ids) == 1:
            print('After checking this timed-out attempt, use a free interactive session')
            print(command('c01-check', ids[0]))
        raise
    if head in CHECKED_WORKERS:
        c01()
    else:
        print('Keep the private result. The production worker is unchanged.')
        print(command())


def _c01_ranges(output, path):
    """Summarise the printed five-fold means without selecting a view on the held-out data."""
    headers = [s for s in output if s.startswith('Private C01 | ')]
    match = re.fullmatch(r'Private C01 \| (lightgbm, xgboost|xgboost, lightgbm) \| ([1-9]\d*) views \| 5 folds',
                         headers[0]) if len(headers) == 1 else None
    fallback = f'C01 | Check the individual scores in {path}'
    if not match:
        return fallback
    models = match[1].split(', ')
    scores = {}
    for line in output[output.index(headers[0]) + 1:]:
        if ' | mean held-out ' not in line:
            continue
        view, sep, values = line.strip().partition(' | mean held-out auc | ')
        if not sep or not view or view in scores:
            return fallback
        try:
            pairs = [item.split() for item in values.split(', ')]
            row = {model: float(value) for model, value in pairs}
        except ValueError:
            return fallback
        if len(pairs) != len(models) or row.keys() != set(models) or not all(0 <= v <= 1 for v in row.values()):
            return fallback
        scores[view] = row
    if str(len(scores)) != match[2]:
        return fallback
    items = [f'C01 | range of mean held-out AUROC across {len(scores)} individual views']
    for model in models:
        values = [row[model] for row in scores.values()]
        items.append(f'{model} {min(values):.6g} to {max(values):.6g}')
    return ' | '.join(items)


def private_checks(head):
    """One interactive session, three independent checks, then a read-only preview."""
    interactive(CROP_SESSION)
    folder = Path(tempfile.mkdtemp(prefix='papers_checks.', dir=RUN.parent))
    print('Private reports |', folder, flush=True)
    failed = []
    for action, title, marker, lines in (
        ('crop-check', 'Crop', 'Crop | job ', ('December ledger |', 'ucr_crop |', 'Crop | job ')),
        ('c01-check', 'C01 on CDR L3', 'Private C01 | ', ('Private C01 | ',)),
        ('scores', 'Pruned', 'Pruned | ', ('Pruned | ', 'original | ', 'capped | ', 'uncapped | ',
                                          'all methods together | ', 'Scores and matched times | ')),
    ):
        # Each reader verifies the allocation, original files and private checkout
        # again. No preview IDs, automatic retries or live actions are passed on.
        path = folder / (action + '.log')
        print('Checking', title, flush=True)
        with path.open('x') as log:
            result = subprocess.run([sys.executable, '-Bu', str(HERE), action],
                                    stdout=log, stderr=subprocess.STDOUT)
        output = path.read_text(errors='replace').splitlines()
        if result.returncode < 0 or result.returncode in (130, 143):
            raise ValueError(f'{title} interrupted. Check {path} before continuing.')
        if action == 'c01-check':
            # The directory is printed before the first view is fitted.
            output = [s for s in output if not s.startswith(marker) or s.endswith(' views | 5 folds')]
        if result.returncode or not any(s.startswith(marker) for s in output):
            failed.append(title)
            reason = next((s for s in reversed(output)
                           if s.startswith(('ValueError:', 'Check ', 'RuntimeError:', 'ImportError:',
                                            'ModuleNotFoundError:', 'FileNotFoundError:'))), '')
            print(f'{title} needs checking | {path}', flush=True)
            if reason:
                print(reason[:240], flush=True)
            if action == 'c01-check':
                resume = [s for s in output if re.fullmatch(
                    re.escape(command('c01-check')) + r' [0-9a-f]{64}', s)]
                if len(resume) == 1:
                    print('After reviewing the C01 timeout, resume only with')
                    print(resume[0], flush=True)
            continue
        for line in output:
            if line.startswith(lines) or ' further finishes during verification.' in line:
                print(line, flush=True)
        if action == 'c01-check':
            print(_c01_ranges(output, path), flush=True)
    if failed:
        if 'Crop' not in failed and revision() == head:
            print('To check the successful Crop fit separately without changing settings')
            print(command('crop'), flush=True)
        raise ValueError('Check ' + ', '.join(failed) + '. No settings changed or jobs submitted.')
    if revision() != head:
        raise ValueError('The checkout changed during the checks. Read the reports before continuing.')
    print('Private checks passed. No settings changed or jobs submitted.', flush=True)
    crop_request(head)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('action', nargs='?', default='status',
                   choices=['status', 'counts', 'allocation', 'details', 'checks', 'scores', 'searches', 'queue', 'install', 'review',
                            'retries', 'c04', 'c01-check', 'c01', 'open-paper2', 'groups',
                            'crop-status', 'crop-check', 'crop', 'crop-install', 'beans-check'])
    p.add_argument('id', nargs='?')
    p.add_argument('--ahead', help='queue only, allow this many waiting jobs beyond ready work')
    p.add_argument('--preview-id', help='request the additional jobs printed by queue')
    p.add_argument('--details', action='store_true', help='show queue counts only')
    p.add_argument('--wait', action='store_true', help='wait in this interactive shell for earlier workers')
    a = p.parse_args(argv)
    if a.wait and a.action != 'open-paper2':
        p.error('Use --wait only with open-paper2.')
    if a.ahead is not None and (a.action != 'queue' or not re.fullmatch('[0-9]+', a.ahead)):
        p.error('Use --ahead with queue and a nonnegative whole number.')
    ahead = int(a.ahead or 0)
    if a.preview_id is not None and (a.action != 'queue' or a.id is not None
                                     or not re.fullmatch('[0-9a-f]{16}', a.preview_id)):
        p.error('Use only the preview ID printed by the queue check.')
    if a.details:
        if a.action != 'status' or a.id is not None:
            p.error('Use --details alone to check running jobs.')
        a.action = 'details'
    if a.action == 'c01-check':
        if a.id is not None and not re.fullmatch('[0-9a-f]{64}', a.id):
            p.error('Use the timeout ID printed by the private C01 check.')
    elif a.id is not None and (a.action not in ('searches', 'retries', 'groups', 'crop')
                               or not re.fullmatch('[0-9a-f]{20}', a.id)):
        p.error('Only searches, retries, groups and crop take a reviewed preview ID.')
    if a.action == 'retries' and not a.id:
        p.error('Check the current failed searches with the review command first.')
    if a.action == 'allocation':
        return allocation()
    head = revision()
    if a.action == 'open-paper2':
        return open_paper2(head, wait=a.wait)
    if a.action == 'queue':
        if a.preview_id:
            return request_jobs(head, a.preview_id, ahead=ahead)
        try:
            queue_preview(head, ahead=ahead)
        except subprocess.CalledProcessError:
            print('No submission by this preview. To check the latest demand use', file=sys.stderr)
            print(command('queue', '--ahead', str(ahead)) if ahead else command('queue'), file=sys.stderr)
            raise
    elif a.action == 'groups':
        group_check(head, a.id)
    elif a.action in ('counts', 'details'):
        queue_counts(head)
    elif a.action == 'checks':
        private_checks(head)
    elif a.action == 'scores':
        check_scores()
    elif a.action == 'c01-check':
        check_c01(head, a.id)
    elif a.action == 'beans-check':
        check_beans()
    elif a.action == 'crop-status':
        crop_status()
    elif a.action == 'crop-check':
        check_crop()
    elif a.action in ('crop', 'crop-install'):
        crop_request(head, a.id, update=a.action == 'crop-install')
    elif a.action == 'searches':
        searches(a.id)
    elif a.action == 'status':
        message = queue_counts(head, track=True)
        cfg = json.loads((RUN / 'RUN_SETTINGS.json').read_text())
        counted = recorded_progress(cfg)
        chromosome_inputs(cfg)
        print('To repeat this check at any time')
        print(command())
        c01_pending = 'c01' not in selected() and cfg.get('open', {}).get('paper2') is not True
        together = (c01_pending and cfg.get('model_sweep') == {}
                    and cfg.get('open', {}).get('model_sweep') is False
                    and not (RUN.parent / ('checked_crop_' + CROP_CHECK) / 'passed.json').is_file())
        if not cfg['searches']['pruned'].get('augmentation'):
            searches()
        else:
            queue_advice(message, head)
            if head not in CHECKED_WORKERS and set(ginkgo_tasks(paused=True)) == set(GINKGO):
                print('Keep all four Ginkgo tasks paused until the updated worker checks the group splits.')
            elif head not in CHECKED_WORKERS or ginkgo_tasks(paused=True):
                print('Check capped and uncapped failures in a free ARC interactive allocation')
                print(command('groups'))
        if counted and not together:
            print('To check saved scores and budget times in a free interactive session')
            print(command('scores'))
        if c01_pending and not together:
            print('Check C01 on CDR L3 in a free ARC interactive session with at least 4 CPUs and 16G')
            print(command('c01-check'))
        first_crop = crop_advice(head, cfg, together=together)
        if head not in CHECKED_WORKERS:
            if idle(message) and first_crop:
                print('The Crop check above also checks the worker fixes for the earlier searches.')
            elif idle(message):
                print('If needed, request one interactive session from ARC login and wait for a node')
                print(SESSION)
                print('Inside the session, verify and install the reviewed worker with')
                print(command('install'))
            else:
                print('Leave the active checkout unchanged. Repeat the check when the current workers finish.')
        else:
            print('Inside the interactive allocation, check C04, C01 and the antibody retries')
            print(command('review'))
    elif a.action == 'install':
        install(head)
    else:
        if head not in CHECKED_WORKERS:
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
            if 'c01' not in selected():
                if any(RUN.parent.glob('check_early_cdr_flexibility_l3_*/ledger.json')):
                    try:
                        c01()
                    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                        failures.append('c01')
                        print(f'C01 | check failed | {exc}', file=sys.stderr)
                else:
                    print('To check the first C01 calculation in a free interactive session')
                    print(command('c01-check'))
            if failures:
                raise ValueError('No changes from this review. Check ' + ', '.join(failures))
        else:
            if a.action == 'retries':
                retries(a.id)
            elif a.action == 'c01':
                c01(apply=True)
            else:
                c04(apply=True)
            print('After the requested changes, check the queue on ARC login')
            print(command('queue'))


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f'Stopped | command exited with status {exc.returncode}. See the error above.')
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f'Stopped | {exc}')
