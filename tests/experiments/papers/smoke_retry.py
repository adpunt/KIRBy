"""Bind an explicitly requested retry to the failed isolated search attempt."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from experiments.orchestrate import ledger as base, runner
from experiments.papers import plan


def timeout_log(root, name, step, key, work):
    # An application can itself return 124. Only the runner writes the
    # timeout message at the end of the canonical unit log.
    path = runner.log_path(root, name, step, key)
    if (work.get('log') != str(path) or path.parent.is_symlink() or path.is_symlink()
            or not path.is_file()):
        raise ValueError(f'Expected the original isolated unit log at {path}')
    with path.open('rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f'Expected a private unit log at {path}')
        stream.seek(max(info.st_size - 1024, 0))
        last = stream.read(1024).rstrip().split(b'\n')[-1].decode(errors='replace')
    match = re.fullmatch(r'Timed check ended after ([0-9.eE+-]+) seconds', last)
    if not match or work.get('error') != last or not 0 < float(match[1]) < math.inf:
        raise ValueError(f'No matching worker timeout at the end of {path}')
    return info.st_size, info.st_mtime_ns


def attempt_id(root, settings, name, step, key, work):
    """Read the failed unit and original search inputs without changing either."""
    from experiments.papers import main_augmentation as aug, search_inputs

    match = (aug.UNIT_RE if step == 'search_pruned' else plan.SEARCH_UNIT_RE).fullmatch(key)
    if (settings.get('worker_smoke') is not True or settings.get('paper3_smoke')
            or step not in plan.ACTIVE_SEARCH_STEPS or not match
            or work.get('status') != 'failed' or work.get('rc') != 124
            or type(work.get('attempts')) is not int
            or not 0 < work['attempts'] < base.MAX_ATTEMPTS_FAILED
            or not all(work.get(field) for field in ('job', 'started', 'ended'))):
        raise ValueError(f'Expected an isolated search timeout with an attempt left for {key}')
    root = Path(root).resolve()
    log = timeout_log(root, name, step, key, work)
    # The runner may have stopped before the first fit. In that case _saved
    # permits a missing input record only if there are no earlier scores.
    fold, method = aug.parse(settings, name, step, key)
    inputs, _ = search_inputs._saved(settings, name, step.removeprefix('search_'), fold, method)
    evidence = [str(root), name, step, key, work, log, settings, inputs]
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check(expected, actual):
    if expected != actual:
        raise ValueError('The isolated search attempt or inputs changed. Check the unit before retrying.')
