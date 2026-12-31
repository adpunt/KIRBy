"""Match an approved initial fit to the device it needs, without changing the fit key."""

import hashlib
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
    update = dict(GRID_DATA_ROOT=str(grid), KIRBY_BENCHMARKS_DIR=str(data),
                  PYTHONPATH=os.pathsep.join(paths))
    # Accept the exported Crop bundle or the source tree used in the archive checks.
    # A path supplied by the caller takes precedence, even if it needs repair.
    for variable, locations in (
            ('KIRBY_TS2VEC_DIR', (grid / 'ts2vec', data / 'opssat_ad/ext/ts2vec')),
            ('KIRBY_CROP_SOURCES', (grid / 'sources',))):
        if env.get(variable):
            update[variable] = env[variable]
        else:
            for location in locations:
                if location.is_dir():
                    update[variable] = str(location)
                    break
    return update


def _encoder_source(view):
    """Use the same file order and hashes as the Crop encoders."""
    from . import crop_embeddings, crop_self_supervised as trained

    if view == 'ts2vec':
        return ('KIRBY_TS2VEC_DIR', '', crop_embeddings.TS2VEC_FILES, crop_embeddings.TS2VEC_DIGEST)
    if view == 't_loss':
        return ('KIRBY_CROP_SOURCES', trained._TL, trained._TL_FILES, trained.SETTINGS[view]['code_sha256'])
    if view == 'tst':
        return ('KIRBY_CROP_SOURCES', 'mvts_transformer', trained._TST_FILES, trained.SETTINGS[view]['code_sha256'])
    return None


def _encoder_hold(view, paths):
    source = _encoder_source(view)
    if source is None:
        return None
    variable, name, files, expected = source
    if not paths.get(variable) or not Path(paths[variable]).is_absolute():
        return f'Crop {view} needs an absolute {variable} on ARC.'
    folder = Path(paths[variable]) / name
    digest = hashlib.sha256()
    for filename in files:
        path = folder / filename
        try:
            if not path.is_file():
                return f'Crop {view} needs {path} on ARC.'
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(chunk)
        except OSError:
            return f'Cannot read Crop {view} source {path} on ARC.'
    if digest.hexdigest() != expected:
        return f'The Crop {view} source differs at {folder}. Check {variable}.'
    return None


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
        from . import crop_embeddings

        search = paths['PYTHONPATH'].split(os.pathsep) + sys.path
        missing = {name for name in ('aeon', 'tsfresh', 'torch') if PathFinder.find_spec(name, search) is None}
        checked = {}
        for key, spec in fits.items():
            if devices[key] != 'cpu':
                continue
            model, view = spec['model'], spec.get('view')
            # Both QUANT estimators call aeon's PyTorch transformation, including on CPU.
            packages = []
            if model in ('quant_386', 'quantiles_rf_620', 'tsfresh_selected_rf_622'):
                packages.append('aeon')
            if model == 'tsfresh_selected_rf_622':
                packages.append('tsfresh')
            if (model in ('quant_386', 'quantiles_rf_620', 'gru_84', 'resnet_453', 'litetime_195')
                    or view in crop_embeddings.VIEWS):
                packages.append('torch')
            absent = next((p for p in packages if p in missing), None)
            if absent:
                devices[key] = f"{model} on {view} needs {absent}. Check the Crop packages on ARC."
            elif view in crop_embeddings.VIEWS:
                if view not in checked:
                    checked[view] = _encoder_hold(view, paths)
                if checked[view]:
                    devices[key] = checked[view]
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
        known_series = task == 'lsst' or task in model_sweep.crop_sweep.ADAPTERS or task in model_sweep.BEANS
        if kind not in ('per_series', 'S') and not (kind is None and known_series):
            raise ValueError(WAIT_KIND)
        if task in model_sweep.BEANS:
            if spec['configuration'].get('diagnostic') is not False or spec['split'] not in (
                    'released_validation', 'grouped_validation'):
                raise ValueError('Keep diagnostic BEANS fits in an isolated check')
            if spec['fit_limit_seconds'] != 10800:
                raise ValueError('Check the 10,800-second BEANS initial fit limit')
    return device(spec)


def for_fit(settings, task, key, *, allocated=None):
    spec = model_sweep.units(task, settings).get(key)
    if spec is None:
        raise ValueError(f'No initial fit for {task} {key}')
    isolated = model_sweep.SMOKE in settings
    wanted = _required(spec, task, isolated)
    if wanted == allocated == 'cpu' and task == 'ucr_crop' and not isolated:
        # The files can change between a claim and the worker building the command.
        why = worker_requirements({key: spec}, task=task, isolated=False, allocated=allocated)[key]
        if why != 'cpu':
            raise ValueError(why)
    return wanted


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
            wanted = for_fit(settings, task, key, allocated=allocated)
        if wanted not in ('cpu', 'gpu'):
            return wanted
        check(settings, task, key, allocated, wanted=wanted)
    except ValueError as exc:
        return str(exc)
    return None


def check(settings, task, key, allocated, *, wanted=None):
    """Refuse the wrong device even when a single fit is named directly."""
    if wanted is None:
        wanted = for_fit(settings, task, key, allocated=allocated)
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
