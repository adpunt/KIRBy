"""Run the short Papers checks in sequence on an allocated CPU.

Use the explicit new run after ledger.py init --no-pointer. Logs go in a new
directory on each call. Only --record writes view scheduling information.
This command never opens a step, changes a claim or contacts Slurm.
"""
import argparse
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time


TESTS = Path(__file__).resolve().parents[1]
PAPERS = TESTS / 'experiments' / 'papers'
if not __package__:
    sys.path.insert(0, str(TESTS))


def _check_session(*, run=None, memory='32G'):
    """Keep login shells and base Python from recording failed ARC checks."""
    host = socket.gethostname().split('.')[0]
    login = host.startswith(('arc-login', 'htc-login'))
    if not (login or re.fullmatch(r'(arc|htc)-[a-z]+[0-9]+', host)
            or os.environ.get('SLURM_CLUSTER_NAME') in ('arc', 'htc')):
        return
    if login or not os.environ.get('SLURM_JOB_ID'):
        target = f' --run {shlex.quote(str(run))}' if run is not None else ''
        raise ValueError(f'On {host}. No check started. Use an allocated session. '
                         'If needed, check the queue first with\n'
                         'python3 tests/slurm_scripts/queue_ledgers.py check --summary '
                         f'--interactive --cpus 8 --mem {memory} --time 00:59:00{target}')
    if Path(sys.prefix).name != 'py311-kirby' or sys.version_info[:2] != (3, 11):
        raise ValueError(f'On {host} with {sys.executable}. Run source ./setup.sh inside '
                         'the allocation to activate py311-kirby. No check recorded.')


def _validate(run):
    from experiments.papers import ledger, search_start
    from experiments.papers.check_antibody_views import _check_run

    root = Path(run).resolve()
    if (not str(run).strip() or Path(run).is_symlink() or root.name == 'run_2026_11_03'
            or (root / 'logs').is_symlink() or not (root / 'logs').is_dir()):
        raise ValueError('Use the new Papers run with a private logs directory')
    current = ledger.PapersLedger(root)
    current.load()
    settings = _check_run(current)
    # Validate the same plan and private caches as the read-only preview.
    search_start._proposal(current, settings, search_start.INITIAL)
    return root


def _commands(root, record, moleculeace):
    from experiments.papers import check_reaction

    run = ['--run', str(root)]
    survey = [*run, '--record'] if record else run
    yield 'check_numbering', 60, []
    yield 'check_reaction', check_reaction.TIMEOUT_SECONDS, run
    yield 'check_molecular_views', 180, survey
    yield 'check_antibody_views', 180, survey
    yield 'search_start', 180, run
    yield 'check_pretraining_encoders', 180, []
    pairs = ['--data-dir', str(Path(moleculeace).resolve())] if moleculeace else ['--noise-only']
    yield 'check_paper3_dependencies', 180, pairs


def _run(name, seconds, args, log, env):
    command = [sys.executable, '-Bu', str(PAPERS / f'{name}.py'), *args]
    if seconds and env.get('KIRBY_PAPERS_RUN'):
        env = dict(env, KIRBY_PAPERS_TIMEOUT_AT=str(int(time.time() + seconds)))
    with log.open('xb') as output:
        child = subprocess.Popen(command, cwd=TESTS.parent, env=env, stdin=subprocess.DEVNULL,
                                 stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return child.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            return None
        finally:
            # An interrupted control must not leave a helper using the allocation.
            if child.returncode is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()


def _summary(name, log, failed, *, crashed=False):
    progress = []
    with log.open('rb') as stream:
        if name == 'check_reaction':
            # Repeated tracebacks can push the early timings outside the tail.
            progress = [line.decode(errors='replace').strip() for line in stream
                        if line.startswith((b'Chython | ', b'RXNMapper | ', b'CGR Morgan | ', b'RXNFP | '))]
            stream.seek(0)
        if crashed:
            # A native backtrace can end with pages of Python import frames.
            # The first frames identify the library even when the log is long.
            first = stream.read(16384).decode(errors='replace').splitlines()
        stream.seek(max(0, log.stat().st_size - 16384))
        lines = [s for s in stream.read().decode(errors='replace').splitlines() if s.strip()]
    if crashed:
        frames = [s.strip() for s in first + lines if s.strip().startswith('File "')
                  and 'importlib' not in s]
        start = [s for s in first if s.strip()][:12]
        selected = list(dict.fromkeys(start + frames[:5]))
    elif failed:
        problems = [s for s in lines if ' | check required | ' in s]
        selected = problems or lines[-2:]
        if name == 'check_reaction':
            snapshots = [i for i, s in enumerate(lines) if s.startswith('Timeout (')]
            if snapshots:
                latest = lines[snapshots[-1]:]
                frames = [s.strip() for s in latest if s.strip().startswith('File "')]
                selected = [*frames[:6], *frames[-4:], *selected]
            selected = list(dict.fromkeys([*progress, *selected]))
    elif name == 'search_start':
        selected = ['Preview | ' + s for s in lines if ' would be ' in s]
    elif name == 'check_pretraining_encoders':
        selected = [s for s in lines if 'identifiable encoder files' in s]
    elif name == 'check_reaction':
        selected = progress
    elif name == 'check_paper3_dependencies':
        selected = [s for s in lines if ' | ' in s]
    elif name in ('check_molecular_views', 'check_antibody_views'):
        missing = [int(m[1]) for s in lines if (m := re.search(
            r' \| missing (?:ordered|independent) copies (\d+) \| ', s)) and int(m[1])]
        selected = lines[-1:]
        if missing:
            selected.append(f'Ordered copies missing | {sum(missing)} views | '
                            f'{len(missing)} prediction task{"s" if len(missing) != 1 else ""}')
    else:
        selected = lines[-1:]
    for line in selected:
        print('  ' + line[:320], flush=True)


def _record_reaction(root, logs, *, passed=False):
    """A failed or interrupted control leaves only dependent builds waiting."""
    from experiments.papers import ledger, representation_cache, resources
    from experiments.papers.check_antibody_views import _check_run

    current = ledger.PapersLedger(root)
    with current.locked(write=False):
        settings = _check_run(current)
        marker = resources.reaction_check_path(settings)
        token = logs.name.encode()
        if not passed:
            representation_cache._write_record(marker, token)
        elif (marker.is_symlink() or not marker.is_file() or marker.stat().st_nlink != 1
              or marker.stat().st_size != len(token) or marker.read_bytes() != token):
            raise ValueError('A newer reaction check superseded this one')
        else:
            marker.unlink()


def check(run, *, record=False, moleculeace=None, reaction_only=False):
    _check_session(run=run)
    root = _validate(run)
    logs = Path(tempfile.mkdtemp(prefix='first_checks_', dir=root / 'logs'))
    print(f'Check logs | {logs}', flush=True)
    env = dict(os.environ, KIRBY_CACHE_DIR=str(root / 'cache'), KIRBY_PAPERS_GPU='0',
               CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TMPDIR=str(logs), TEMP=str(logs), TMP=str(logs))
    for key in ('PYTHONPATH', 'KIRBY_RUN', 'KIRBY_PAPERS_RUN', 'KIRBY_DATA_DIR'):
        env.pop(key, None)
    problems = []
    for name, seconds, args in _commands(root, record, moleculeace):
        if reaction_only and name != 'check_reaction':
            continue
        if record and name == 'check_reaction':
            _record_reaction(root, logs)
        log = logs / f'{name}.log'
        start = time.monotonic()
        status = _run(name, seconds, args, log, env)
        if status != 0:
            problems.append(name)
            if record and name == 'check_reaction':
                print('Reaction builds needing CGR Morgan or RXNFP will wait. '
                      'Retry with --reaction-only --record.', flush=True)
        elif record and name == 'check_reaction':
            _record_reaction(root, logs, passed=True)
        label = 'timeout' if status is None else (f'exit code {status}' if status else 'ok')
        crashed = status is not None and status < 0
        if crashed:
            label = f'signal {-status} ({signal.strsignal(-status)})'
        print(f'{name} | {label} | {time.monotonic() - start:.1f} seconds', flush=True)
        _summary(name, log, status != 0, crashed=crashed)
    if not moleculeace and not reaction_only:
        print('MoleculeACE and mmpdb unchecked. Supply --moleculeace-dir for both checks.')
    if problems:
        print('Checks needing attention | ' + ', '.join(problems))
    print('No worker started. No settings or unit records changed.')
    return int(bool(problems))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--record', action='store_true',
                        help='Record survey keys and reaction readiness for scheduling view builds')
    parser.add_argument('--reaction-only', action='store_true',
                        help='Check CGR Morgan and RXNFP without repeating the other checks')
    parser.add_argument('--moleculeace-dir', help='Directory containing the 30 target CSV files')
    args = parser.parse_args(argv)
    try:
        return check(args.run, record=args.record, moleculeace=args.moleculeace_dir,
                     reaction_only=args.reaction_only)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    # Leave the Python stack through _run's finally block on a shell timeout.
    def _stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _stop)
    raise SystemExit(main())
