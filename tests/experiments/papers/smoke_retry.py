"""Bind a requested retry to the timed-out attempt in a separate check."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from experiments.orchestrate import ledger as base, runner
from experiments.papers import plan
from experiments.papers.early_experiments import SINGLE_VIEW_EXAMPLE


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


def early_check(name, step, key):
    """Recognise the fixed private examples only."""
    return (name, step, key) in {
        (SINGLE_VIEW_EXAMPLE, 'reps', 'reps'), (SINGLE_VIEW_EXAMPLE, 'paper2', 'c01'),
        ('herg_ki', 'reps', 'reps'), ('herg_ki', 'paper2', 'c01'),
        ('herg_ki', 'paper2', 'c04'), ('herg_ki', 'paper3', 's01'),
        ('opig:opig_moleculeace_cliff_check', 'paper3', 'opig_moleculeace_cliff_check')}


def _early_inputs(root, settings, name, step):
    from experiments.papers import representation_cache as views
    benchmark = name not in ('herg_ki', SINGLE_VIEW_EXAMPLE)
    expected = {'paper3'} if benchmark else {'paper2', 'paper3'}
    if name == SINGLE_VIEW_EXAMPLE:
        expected = {'paper2'}
    label = 'moleculeace' if benchmark else name
    opened = {k for k, v in settings['open'].items() if v}
    if (not re.fullmatch(f'check_early_{label}_[0-9a-f]{{16}}', root.name)
            or settings.get('n_outer_folds') != 5 or settings.get('experiments_search') != 'pruned'
            or opened != expected
            or Path(settings['cache_dir']).resolve() != root / 'cache'):
        raise ValueError('Expected a separate check with all searches closed')
    if benchmark:
        from experiments.papers import moleculeace_check
        directory = root / 'comparisons' / 'moleculeace_benchmark'
        inputs = settings['moleculeace_check']
        if not isinstance(inputs, dict):
            raise ValueError('Missing record of the checked MoleculeACE files')
        moleculeace_check.verify_private(directory, inputs)
        return inputs
    folder = root / 'cache' / 'rep_cache' / views.folder_name(name)
    if folder.resolve() != folder:
        raise ValueError(f'Expected the private {name} directory')
    if step != 'reps':
        views.check_complete(root / 'cache', name)
    return {p.name: views._stamp(p) for p in folder.glob('*.npy')} | {
        'order': views._stamp(folder / '_identity.json')}


def attempt_id(root, settings, name, step, key, work):
    """Read the failed unit and original search inputs without changing either."""
    from experiments.papers import main_augmentation as aug, search_inputs

    match = (aug.UNIT_RE if step == 'search_pruned' else plan.SEARCH_UNIT_RE).fullmatch(key)
    early = early_check(name, step, key)
    if (settings.get('worker_smoke') is not True or settings.get('paper3_smoke')
            or (not early and (step not in plan.ACTIVE_SEARCH_STEPS or not match))
            or work.get('status') != 'failed' or work.get('rc') != 124
            or type(work.get('attempts')) is not int
            or not 0 < work['attempts'] < base.MAX_ATTEMPTS_FAILED
            or not all(work.get(field) for field in ('job', 'started', 'ended'))):
        raise ValueError(f'Expected an isolated timeout with an attempt left for {key}')
    root = Path(root).resolve()
    log = timeout_log(root, name, step, key, work)
    if early:
        inputs = _early_inputs(root, settings, name, step)
    else:
        # A search can time out before its first fit. _saved accepts a missing
        # input record only when there are no earlier scores.
        fold, method = aug.parse(settings, name, step, key)
        inputs, _ = search_inputs._saved(settings, name, step.removeprefix('search_'), fold, method)
    evidence = [str(root), name, step, key, work, log, settings, inputs]
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check(expected, actual):
    if expected != actual:
        raise ValueError('The isolated attempt or inputs changed. Check the unit before retrying.')
