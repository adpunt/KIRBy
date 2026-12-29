"""Run one unit as a subprocess and say how it ended.

The command for a dataset unit is the one submit_dataset.sh built
(run_dataset.py CATEGORY DATASET --experiments EXP [--noise-condition C]
--output <root>/<category>); a search unit runs search_unit.py; an OPIG row
runs runbook/opig_one.sh; a cross row runs runbook/cross_one.sh. Output goes
to <root>/logs/<row>__<stage>__<unit>.log. The exit-code table is
submit_dataset.sh's.
"""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path
_TESTS = _Path(__file__).resolve().parent.parent.parent
for _p in (_TESTS.parent / 'src', _TESTS, _TESTS / 'experiments'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from experiments.orchestrate import plan  # noqa: E402

STATUS_BY_RC = {0: 'ok', 124: 'timeout', 137: 'killed_9_oom_or_wall',
                139: 'segfault', 135: 'bus_error'}
PROGRESS_EVERY_S = 300     # a line every few minutes keeps an srun terminal alive


def common_env(run_root):
    env = dict(os.environ)
    env.update({
        'KIRBY_RUN': str(run_root),
        'KIRBY_LEDGER_MANAGED': '1',       # the worker records; run_dataset.py's hook stays quiet
        'KIRBY_SKIP_INSTALLS': env.get('KIRBY_SKIP_INSTALLS', '1'),
        'KIRBY_NO_PULL': '1',
        'KIRBY_NO_COLD_SEARCH': env.get('KIRBY_NO_COLD_SEARCH', '1'),   # whole-dataset only; per-fold never refused
        'KIRBY_LGBM_THREADS': env.get('KIRBY_LGBM_THREADS', '1'),      # same value and reasons as submit_dataset.sh
        'KIRBY_START_DELAY': '0',           # the ledger spreads jobs; opig_one.sh's own delay is not needed
        'PYTHONUNBUFFERED': '1',
        'PYTHONWARNINGS': env.get('PYTHONWARNINGS', 'ignore'),
    })
    env.pop('KIRBY_NOISE_PROMOTE', None)
    env.pop('KIRBY_NOISE_ONLY_FOLDS', None)
    return env


def command_for(row_name, row, stage_name, unit_key, run_root):
    """(argv, env, result_dir) for one unit."""
    run_root = Path(run_root)
    env = common_env(run_root)
    py = sys.executable
    if row['kind'] == 'dataset':
        ds = row['dataset']
        m = plan.SEARCH_UNIT_RE.match(unit_key)
        if m:
            argv = [py, '-u', str(plan.HERE / 'search_unit.py'), ds, '--fold', m.group(1)]
            return argv, env, None
        exp = unit_key.split('__', 1)[0]
        cond = unit_key.split('__', 1)[1] if '__' in unit_key else None
        category = 'noise' if stage_name == 'noise_full' else stage_name
        out = run_root / plan.CATEGORY_DIR[stage_name]
        argv = [py, '-u', str(plan.TESTS / 'experiments' / 'run_dataset.py'),
                category, ds, '--experiments', exp, '--output', str(out)]
        if cond:
            argv += ['--noise-condition', cond]
        if stage_name == 'noise_full':
            # Folds 1 and 2 at the screen's levels and kinds (no
            # KIRBY_NOISE_PROMOTE, which would mean all 5 folds and all four
            # levels). Results go to <run>/noise_full, never over fold 0.
            env['KIRBY_NOISE_ONLY_FOLDS'] = ','.join(str(f) for f in plan.PROMOTED_FOLDS)
        return argv, env, out
    if row['kind'] == 'opig':
        env['KIRBY_OUTPUT_DIR'] = str(run_root / 'opig')
        env['KIRBY_EXP_LOG_DIR'] = str(run_root / 'logs' / 'opig_inner')
        argv = ['bash', str(plan.REPO / 'tests/slurm_scripts/runbook/opig_one.sh'), row['dataset']]
        return argv, env, run_root / 'opig'
    if row['kind'] == 'cross':
        name = row['dataset']
        # s09 reads the similarity result files; c03 and c14 write beside the
        # complexity ones (cross_one.sh passes KIRBY_OUTPUT_DIR as both).
        sub = 'similarity' if name == 's09' else 'complexity'
        env['KIRBY_OUTPUT_DIR'] = str(run_root / sub)
        env['KIRBY_EXP_LOG_DIR'] = str(run_root / 'logs' / 'cross_inner')
        argv = ['bash', str(plan.REPO / 'tests/slurm_scripts/runbook/cross_one.sh'), name] + list(row['datasets'])
        return argv, env, run_root / sub
    raise ValueError(f'unknown row kind {row["kind"]!r}')


def log_path(run_root, row_name, stage_name, unit_key):
    safe = row_name.replace(':', '_')
    return Path(run_root) / 'logs' / f'{safe}__{stage_name}__{unit_key}.log'


def _tail(path, n=25):
    try:
        if n == 1:
            # A five-minute update needs just the end of a long search log.
            with Path(path).open('rb') as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
                lines = stream.read(65536).decode(errors='replace').splitlines()
                return lines[-1] if lines else ''
        lines = Path(path).read_text(errors='replace').splitlines()
    except OSError:
        return ''
    return '\n'.join(lines[-n:])


def _error_text(result_dir, row, unit_key, started_at, log):
    """The error run_dataset.py wrote to _errors/ for this unit, else the
    last traceback-looking lines of the log."""
    if result_dir is not None and row['kind'] == 'dataset':
        ds = row['dataset']
        exp = unit_key.split('__', 1)[0]
        cond = unit_key.split('__', 1)[1] if '__' in unit_key else None
        f = Path(result_dir) / '_errors' / f"{ds}{'__' + cond if cond else ''}__{exp}.json"
        if f.exists() and f.stat().st_mtime >= started_at - 1:
            try:
                d = json.loads(f.read_text())
                recs = d.get('failed') or d.get('experiments') or d
                if isinstance(recs, dict):
                    for k, v in recs.items():
                        if isinstance(v, dict) and v.get('error'):
                            return f"{k}: {v['error']}"[:600]
                return json.dumps(d)[:600]
            except Exception:
                pass
    # Long warnings before a traceback used to displace the exception.
    recent = []
    for line in _tail(log, 40).splitlines():
        if re.match(r'^=== \d{4}-\d{2}-\d{2} ', line):
            recent.clear()
        elif line.strip():
            recent.append(line)
    for line in reversed(recent):
        if re.match(r'^(?:[\w.]*?(?:Error|Exception)|KeyboardInterrupt|SystemExit):', line):
            return line[:600]
    lines = [ln for ln in recent if 'Error' in ln or 'error' in ln or 'Traceback' in ln]
    return ('\n'.join(lines[-5:]) or (recent[-1] if recent else ''))[-600:]


def _stop_child(proc, private_group):
    """Stop only the subprocess started for a timed check, including its children."""
    if not private_group:
        proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def papers_save_deadline(env, end):
    """Pass the earliest known end to the search without changing its time limit."""
    if end is None or not env.get('KIRBY_PAPERS_RUN'):
        return env
    old = env.get('KIRBY_PAPERS_TIMEOUT_AT', '')
    if old.isascii() and old.isdigit() and len(old) <= 16 and 0 < int(old) <= end:
        return env
    return dict(env, KIRBY_PAPERS_TIMEOUT_AT=str(int(end)))


def run_unit(row_name, row, stage_name, unit_key, run_root, heartbeat=None,
             timeout_s=None, command_builder=None):
    """Run the unit; returns dict(rc, status, seconds, error, log).

    heartbeat: callable run every PROGRESS_EVERY_S while the unit runs (the
    worker uses it to stamp the ledger and print a progress line).
    """
    build = command_builder or command_for
    argv, env, result_dir = build(row_name, row, stage_name, unit_key, run_root)
    log = log_path(run_root, row_name, stage_name, unit_key)
    log.parent.mkdir(parents=True, exist_ok=True)
    stub = os.environ.get('KW_RUNNER_CMD')        # tests: replace the real command
    if stub:
        argv = [stub] + argv
    t0 = time.time()
    print(f">>> {row_name} {stage_name} {unit_key}  start {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
          f"    {' '.join(argv)}\n    log {log}", flush=True)
    with open(log, 'a') as fh:
        fh.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(argv)}\n")
        fh.flush()
        timed_out = False
        private_group = bool(timeout_s)
        if timeout_s:
            env = papers_save_deadline(env, time.time() + timeout_s)
        proc = subprocess.Popen(argv, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, cwd=str(plan.REPO),
                                start_new_session=private_group)
        deadline = time.monotonic() + timeout_s if timeout_s else None
        last = time.time()
        while True:
            try:
                wait = 30 if deadline is None else min(30, max(0, deadline - time.monotonic()))
                rc = proc.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                pass
            if deadline is not None and time.monotonic() >= deadline:
                _stop_child(proc, private_group)
                fh.write(f'\nTimed check ended after {timeout_s:g} seconds\n')
                timed_out = True
                rc = 124
                break
            if time.time() - last >= PROGRESS_EVERY_S:
                last = time.time()
                el = (time.time() - t0) / 60
                print(f"    ... {row_name} {unit_key} {el:.0f} min: {_tail(log, 1)[:150]}", flush=True)
                if env.get('KIRBY_PAPERS_RUN') == str(run_root) and 'KIRBY_RUN' not in env:
                    # Keep progress reads and writes outside the ledger lock.
                    try:
                        from experiments.papers.progress_log import record
                        record(run_root, row_name, row, stage_name, unit_key,
                               pid=getattr(proc, 'pid', None))
                    except Exception as exc:
                        print(f'    Could not save progress for {row_name} {unit_key}. {exc}', flush=True)
                if heartbeat:
                    try:
                        keep = heartbeat()
                    except Exception as exc:
                        print(f'    heartbeat failed: {exc}', flush=True)
                        keep = True
                    if keep is False:      # the row was cut while this ran
                        print(f'    {row_name} was cut; stopping {unit_key}', flush=True)
                        _stop_child(proc, private_group)
                        rc = 143
                        break
    secs = time.time() - t0
    if rc < 0:                     # killed by signal N -> 128+N, as a shell reports it
        rc = 128 - rc
    status = STATUS_BY_RC.get(rc, 'failed')
    if timed_out:
        error = f'Timed check ended after {timeout_s:g} seconds'
    else:
        error = None if rc == 0 else _error_text(result_dir, row, unit_key, t0, log)
        if rc == 124 and timeout_s:
            status = 'failed'
            error = f'Program exited with code 124. {error}'
    print(f"<<< {row_name} {stage_name} {unit_key}  exit={rc} {status} {secs:.0f}s", flush=True)
    return {'rc': rc, 'status': 'ok' if rc == 0 else 'failed', 'kind': status,
            'seconds': secs, 'error': error, 'log': str(log)}
