"""Match an approved initial fit to the device it needs, without changing the fit key."""

from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys

from . import model_sweep


# ARC job 14441923 used these packages and the released Crop training file.
ARC_PACKAGES = Path('/data/stat-cadd/scat9264/grid_pkgs')


def crop_environment(task, env):
    """Restore the checked ARC paths for the Crop child process only."""
    if task != 'ucr_crop' or env.get('SLURM_CLUSTER_NAME') != 'arc' or not env.get('SLURM_JOB_ID'):
        return {}
    from . import crop_data
    grid, data = crop_data.arc_paths(env)
    train = data / 'ucr_crop/raw/Crop/Crop_TRAIN.txt'
    if not train.is_absolute() or not train.is_file() or not os.access(train, os.R_OK):
        raise ValueError(f'Check the Crop training file on ARC before fitting. Missing or unreadable {train}')
    paths = [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p and p != str(ARC_PACKAGES)]
    if ARC_PACKAGES.is_dir():
        paths.insert(0, str(ARC_PACKAGES))
    return dict(GRID_DATA_ROOT=str(grid), KIRBY_BENCHMARKS_DIR=str(data),
                PYTHONPATH=os.pathsep.join(paths))


def worker_requirements(fits, *, task, isolated, allocated):
    """Check the training file and the six Full models’ packages before an ARC worker takes a fit."""
    devices = requirements(fits, task=task, isolated=isolated)
    if isolated or allocated != 'cpu' or task != 'ucr_crop':
        return devices
    try:
        paths = crop_environment(task, os.environ)
    except ValueError as exc:
        return {key: str(exc) if wanted == 'cpu' else wanted for key, wanted in devices.items()}
    if paths:
        search = paths['PYTHONPATH'].split(os.pathsep) + sys.path
        for package, models in (
                ('aeon', {'quant_386', 'quantiles_rf_620', 'tsfresh_selected_rf_622'}),
                ('tsfresh', {'tsfresh_selected_rf_622'}),
                ('torch', {'gru_84', 'resnet_453', 'litetime_195'})):
            if PathFinder.find_spec(package, search) is None:
                for key, spec in fits.items():
                    if devices[key] == 'cpu' and spec['model'] in models:
                        devices[key] = f"{spec['model']} needs {package}. Check the Crop packages on ARC."
    return devices


def device(spec):
    """Read both model and feature settings. A CPU classifier can have a CUDA encoder."""
    comparison = spec['comparison']
    required = comparison.get('requires_gpu')
    if 'requires_gpu' in comparison and type(required) is not bool:
        raise ValueError('Expected a boolean GPU requirement for the initial fit')

    def devices(items):
        if isinstance(items, dict):
            for key, value in items.items():
                if key == 'device' or key.endswith('_device'):
                    if value not in ('cpu', 'cuda'):
                        raise ValueError(f'Unknown device in the initial fit at {key}={value!r}')
                    yield value
                else:
                    yield from devices(value)
        elif isinstance(items, list):
            for item in items:
                yield from devices(item)

    declared = set(devices(spec['configuration']))
    if required is False and 'cuda' in declared:
        raise ValueError('Initial fit says no GPU is required but its settings request CUDA')
    return 'gpu' if required or 'cuda' in declared else 'cpu'


WAIT_T = 'T initial sweeps are waiting for the per-time-step default models'
WAIT_KIND = 'Confirm a per-series (S) task before opening the initial sweep'


def _required(spec, task, isolated):
    """Check the label type before dispatch, even for a tabular transformation."""
    if not isolated:
        kind = spec['comparison'].get('input_kind')
        if kind in ('per_time_step', 'T'):
            raise ValueError(WAIT_T)
        # The original LSST and Crop fits predate input_kind. Keep their exact keys.
        known_series = task == 'lsst' or task in model_sweep.crop_sweep.ADAPTERS
        if kind not in ('per_series', 'S') and not (kind is None and known_series):
            raise ValueError(WAIT_KIND)
    return device(spec)


def for_fit(settings, task, key):
    spec = model_sweep.units(task, settings).get(key)
    if spec is None:
        raise ValueError(f'No initial fit for {task} {key}')
    return _required(spec, task, model_sweep.SMOKE in settings)


def requirements(fits, *, task=None, isolated=False):
    """Record the device or the reason to hold just this fit in a checked plan."""
    result = {}
    for key, spec in fits.items():
        try:
            result[key] = _required(spec, task or spec.get('task'), isolated)
        except ValueError as exc:
            result[key] = str(exc)
    return result


def hold(settings, task, key, allocated, known):
    wanted = known.get(key)
    try:
        if wanted is None:
            wanted = for_fit(settings, task, key)
        if wanted not in ('cpu', 'gpu'):
            return wanted
        check(settings, task, key, allocated, wanted=wanted)
    except ValueError as exc:
        return str(exc)
    return None


def check(settings, task, key, allocated, *, wanted=None):
    """Refuse the wrong device even when a single fit is named directly."""
    if wanted is None:
        wanted = for_fit(settings, task, key)
    if wanted == 'gpu' and model_sweep.SMOKE not in settings:
        raise ValueError('A CUDA fit needs an isolated HTC check before production')
    if wanted == 'gpu' and allocated != 'gpu':
        raise ValueError(f'{task} {key} requires an HTC GPU for its model or features')
    if wanted == 'cpu' and allocated == 'gpu':
        raise ValueError(f'{task} {key} is a CPU fit. Use ARC')


def allow_worker(settings, dataset, key, limit):
    """A GPU sweep check must name the single isolated fit and stop after it."""
    if (model_sweep.SMOKE not in settings or limit != 1 or not dataset or not key
            or not dataset.startswith(model_sweep.PREFIX)):
        raise ValueError('An HTC GPU check needs one named isolated initial fit')
    task = dataset[len(model_sweep.PREFIX):]
    check(settings, task, key, 'gpu')
