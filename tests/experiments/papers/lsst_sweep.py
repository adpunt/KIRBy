"""Explicit LSST archive fits for the initial Papers sweep."""
import json
from pathlib import Path
import sys


class Archive:
    VERSION = 'lsst-archive-1'
    SCRIPT = Path(__file__).resolve()

    @staticmethod
    def units(options):
        allowed = {'fits', 'mem', 'priority'}
        if set(options) - allowed or not isinstance(options.get('fits'), list):
            raise ValueError('Supply explicit LSST fits')
        for fit in options['fits']:
            if not isinstance(fit, dict) or set(fit) != {
                    'model', 'view', 'configuration', 'fit_limit_seconds'}:
                raise ValueError('Expected model, view, configuration and fit_limit_seconds')
            from .lsst_fit import validate
            spec = dict(fit, source='UEA_LSST', split='archive', preprocessing='identity',
                        metric='accuracy', lower_is_better=False,
                        comparison={'input': 'flattened_raw', 'partition': 'is_train'})
            validate(spec)
            yield spec

    @classmethod
    def command(cls, py, task, spec, output):
        return [py, '-u', str(cls.SCRIPT), task, json.dumps(spec), str(output)]


ADAPTERS = {'lsst': Archive}


def main(task, encoded, destination):
    import signal
    import time
    import os
    import tempfile
    import math

    base = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(base / 'tests'), str(base / 'src')]
    from experiments.papers import model_sweep
    spec = json.loads(encoded)
    output = Path(destination)
    if task != 'lsst' or output.exists() or output.is_symlink():
        raise ValueError('Expected a fresh LSST output')
    request = {k: spec[k] for k in ('model', 'view', 'configuration', 'fit_limit_seconds')}
    settings = {model_sweep.STEP: {task: {'fits': [request]}}}
    expected, = model_sweep.units(task, settings).values()
    if spec != expected:
        raise ValueError('Invalid LSST fit specification')

    def timeout(*_):
        raise TimeoutError('LSST fit exceeded fit_limit_seconds')

    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, spec['fit_limit_seconds'])
    start = time.monotonic()
    from experiments.papers.lsst_fit import fit
    score = float(fit(spec))
    elapsed = time.monotonic() - start
    signal.setitimer(signal.ITIMER_REAL, 0)
    if elapsed > spec['fit_limit_seconds'] or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid LSST score or elapsed time')
    result = dict(result_schema=model_sweep.SCHEMA, result_status='ok', task=task,
                  unit=output.stem, spec=spec, heldout_score=score, seconds=elapsed)
    with tempfile.NamedTemporaryFile(dir=output.parent, mode='w', delete=False) as f:
        json.dump(result, f, allow_nan=False)
    os.replace(f.name, output)


if __name__ == '__main__':
    main(*sys.argv[1:])
