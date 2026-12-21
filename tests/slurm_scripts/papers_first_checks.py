"""Run the short Papers checks in sequence on an allocated CPU.

Use the explicit new run after ledger.py init --no-pointer. Logs go in a new
directory on each call. Only --record writes view scheduling information.
This command never opens a step, changes a claim or contacts Slurm.
"""
import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time


TESTS = Path(__file__).resolve().parents[1]
PAPERS = TESTS / 'experiments' / 'papers'
if not __package__:
    sys.path.insert(0, str(TESTS))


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
    run = ['--run', str(root)]
    survey = [*run, '--record'] if record else run
    yield 'check_numbering', 60, []
    yield 'check_reaction', 120, run
    yield 'check_molecular_views', 180, survey
    yield 'check_antibody_views', 180, survey
    yield 'search_start', 180, run
    yield 'check_pretraining_encoders', 180, []
    pairs = ['--data-dir', str(Path(moleculeace).resolve())] if moleculeace else ['--noise-only']
    yield 'check_paper3_dependencies', 180, pairs


def _run(name, seconds, args, log, env):
    command = [sys.executable, '-Bu', str(PAPERS / f'{name}.py'), *args]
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


def _summary(name, log, failed):
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size - 16384))
        lines = [s for s in stream.read().decode(errors='replace').splitlines() if s.strip()]
    if failed:
        problems = [s for s in lines if ' | check required | ' in s]
        selected = problems or lines[-2:]
    elif name == 'search_start':
        selected = ['Preview | ' + s for s in lines if ' would be ' in s]
    elif name == 'check_pretraining_encoders':
        selected = [s for s in lines if 'identifiable encoder files' in s]
    elif name == 'check_reaction':
        selected = [s for s in lines if s.startswith(('CGR Morgan | ', 'RXNFP | '))]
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


def check(run, *, record=False, moleculeace=None):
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
        log = logs / f'{name}.log'
        start = time.monotonic()
        status = _run(name, seconds, args, log, env)
        if status != 0:
            problems.append(name)
        label = 'timeout' if status is None else (f'exit code {status}' if status else 'ok')
        print(f'{name} | {label} | {time.monotonic() - start:.1f} seconds', flush=True)
        _summary(name, log, status != 0)
    if not moleculeace:
        print('MoleculeACE and mmpdb unchecked. Supply --moleculeace-dir for both checks.')
    if problems:
        print('Checks needing attention | ' + ', '.join(problems))
    print('No worker started. No settings or unit records changed.')
    return int(bool(problems))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--record', action='store_true',
                        help='Record the ordered survey keys for scheduling private view builds')
    parser.add_argument('--moleculeace-dir', help='Directory containing the 30 target CSV files')
    args = parser.parse_args(argv)
    try:
        return check(args.run, record=args.record, moleculeace=args.moleculeace_dir)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    # Leave the Python stack through _run's finally block on a shell timeout.
    def _stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _stop)
    raise SystemExit(main())
