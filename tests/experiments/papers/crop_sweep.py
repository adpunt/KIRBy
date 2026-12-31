"""Standalone Crop fits and matched KIRBy additions on explicit validation folds."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from . import crop_data


INPUTS = {'ucr_crop': 'sequence', 'ucr_crop_tabular': 'vector'}
REQUEST = frozenset({'model', 'view', 'configuration', 'split', 'preprocessing',
                     'seed', 'view_seed', 'fit_limit_seconds'})


def implementation(kind, model, view):
    """Look up fixed implementations without loading weights or fitting a model."""
    from . import crop_classifiers, crop_embeddings, crop_models, crop_transfer, crop_views

    models = crop_transfer if model in crop_transfer.MODELS else crop_models
    if model in crop_classifiers.MODELS:
        models = crop_classifiers
    views = crop_embeddings if view in crop_embeddings.VIEWS else crop_views
    return models, views


def _devices(model, view, config):
    """Expose CUDA to the ledger even when only an encoder needs it."""
    from . import crop_embeddings, crop_networks, crop_signals
    from .crop_models import registered_series
    registered = registered_series().get(model, {})
    network = (model in crop_networks.SETTINGS or 'architecture' in registered
               or model in ('dnn', 'wang_mlp', 'wang_mlp_tsai', 'fcn', 'resnet', 'gohr_resnet',
                            'inception', 'lite', 'lstm', 'gru', 'attention', 'transformer',
                            'tabpfn', 'tabicl', 'knn1_difftw', 'bakeoff_CNN', 'bakeoff_ResNet',
                            'bakeoff_InceptionTime', 'bakeoff_H-InceptionTime', 'bakeoff_LITETime')
               or (model == 'multirocket_source' and config['model']['classifier'] == 'logistic'))
    encoder = (view in crop_embeddings.VIEWS - {'inceptiontime'}
               or view in crop_signals.CONVOLUTIONS or bool(crop_signals.components(view)))
    if config.get('device') == 'cuda' and not network:
        raise ValueError(f'{model} does not request a CUDA classifier')
    if config.get('view_device') == 'cuda' and not encoder:
        raise ValueError(f'{view} does not request a CUDA encoder')
    declarations = [config[key] for enabled, key in ((network, 'device'), (encoder, 'view_device'))
                    if enabled and key in config]
    admission = config.get('augmentation', {}).get('admission', {})
    if 'donor_device' in admission:
        declarations.append(admission['donor_device'])
    if len(set(declarations)) > 1:
        raise ValueError('Crop neural fits in one process must share a device')


def specification(task, fit):
    """Check one complete request, including its split and all view settings."""
    from . import crop_transfer

    if task not in INPUTS or not isinstance(fit, dict) or fit.keys() != REQUEST:
        raise ValueError(f'Expected a Crop task and exactly {sorted(REQUEST)}')
    # A caller can prepare the next comparison by changing a nested setting.
    # Never let that change a specification that already has an identity.
    fit = deepcopy(fit)
    model, view, config = fit['model'], fit['view'], fit['configuration']
    seed, limit, split = fit['seed'], fit['fit_limit_seconds'], fit['split']
    kind = INPUTS[task]
    if isinstance(config, dict) and 'augmentation' in config:
        from . import crop_additions
        prior = {k: v for k, v in config.items() if k != 'augmentation'}
        start = specification(task, dict(fit, configuration=prior))
        count = crop_additions.validate(start, config['augmentation'])
        _devices(model, view, config)
        models, views = implementation(kind, model, view)
        if hasattr(models, 'validate_width'):
            models.validate_width(model, views.channels(view) + count)
        digest = hashlib.sha256(json.dumps(start, sort_keys=True, separators=(',', ':'),
                                           allow_nan=False).encode()).hexdigest()
        return dict(start, configuration=config, comparison=dict(
            start['comparison'], augmentation='kirby_c21_admission_1', unaugmented_sha256=digest))
    if not all(isinstance(x, str) and x.strip() for x in (model, view, split)):
        raise ValueError('Supply the Crop model, view and split by name')
    if any(type(value) is not int or not 0 <= value < 2**32 for value in (seed, fit['view_seed'])):
        raise ValueError('Supply unsigned 32-bit Crop seed and view_seed')
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise ValueError('Supply positive finite fit_limit_seconds')
    devices = {'device', 'view_device'}
    if (not isinstance(config, dict) or config.keys() - devices != {'model', 'view', 'partition'}
            or any(config[k] not in ('cpu', 'cuda') for k in config.keys() & devices)
            or any(not isinstance(config[k], dict) for k in config.keys() - devices)):
        raise ValueError('Supply model, view and partition settings separately')
    crop_data.validate_split(split, config['partition'])
    expected = 'identity' if split in ('archive', 'bakeoff', 'multirocket') else 'training_mean_sd'
    if fit['preprocessing'] != expected:
        raise ValueError(f'Crop {split} requires {expected} preprocessing')
    models, views = implementation(kind, model, view)
    views.validate(kind, view, config['view'])
    models.validate_combination(kind, model, config['model'], view, split, seed)
    if config.keys() & devices:
        _devices(model, view, config)
    # A policy to preserve undefined values does not imply any are present.
    # The complete archive Catch22 view is finite. Check actual values at fit.
    channels = views.channels(view) if kind == 'sequence' else None
    if hasattr(models, 'validate_width'):
        models.validate_width(model, channels)
    source_only = models.is_source_only(model)
    source_precision = source_only or (models is crop_transfer and kind == 'sequence'
                                       and split == 'archive' and view in ('raw', 'z_normalized'))
    comparison = dict(input=kind, archive_sha256=crop_data.ARCHIVE_DIGEST,
                      dtype='float64' if source_precision else 'float32',
                      source_only=source_only,
                      augmentation=kind == 'vector' and view in views.AUGMENTATION)
    # Match the precision of KIRBy admission on both sides of each comparison.
    # Raw validation inputs already use float32. Keep their existing identifiers.
    if split == crop_data.TRAIN_SPLIT:
        comparison['training_sha256'] = crop_data.TRAIN_DIGEST
    if kind == 'sequence' and split in crop_data.VALIDATION_SPLITS and view != 'raw':
        comparison['trajectory_dtype'] = 'float32'
    if (view in ('double_logistic', 'asymmetric_gaussian')
            or config['view'].get('smoother') in ('double_logistic', 'asymmetric_gaussian')):
        comparison['failed_curve'] = 'training_median_by_feature'
    if view in ('class_alignment', 'nearest_alignment', 'class_maps', 'tempcnn_features',
                'fcn_features', 'resnet_features', 'inceptiontime', 'ed_mean', 'dtw_mean',
                'ed_medoid', 'dtw_medoid', 'dtw_barycenter') or view.startswith('tempcnn_pca_'):
        comparison['inner_groups'] = 'identical_sequences'
    spec = dict(fit, task=task, metric='accuracy', lower_is_better=False,
                source='UCR_Crop_2018', comparison=comparison)
    if split == 'bakeoff':
        if (models is crop_transfer or not source_only or view != 'raw'
                or seed != config['partition']['resample']):
            raise ValueError('Use the original Bake Off model and its resample number as seed')
        comparison['resamples_sha256'] = crop_data.RESAMPLE_DIGEST
    elif split == 'multirocket':
        if model != 'multirocket_source' or view != 'raw':
            raise ValueError('Use the MultiRocket split only with its published univariate classifier')
        comparison['resamples_sha256'] = crop_data.MULTIROCKET_DIGEST
    elif split != 'archive':
        spec['fold'] = config['partition']['fold']
    if model == 'tabpfn':
        reason = crop_transfer.tabpfn_limit(view, config['view'], split, config['partition'])
        if reason:
            raise ValueError(reason)
    if model == 'svm':
        count = crop_transfer._training_count(split, json.dumps(config['partition'], sort_keys=True))
        if reason := models.svm_limit(count):
            raise ValueError(reason)
    # Reject nonfinite settings even when called outside the ledger.
    json.dumps(spec, sort_keys=True, allow_nan=False)
    return spec


def check_aliases(views):
    """Keep older names usable without counting the same seasonal fit twice."""
    aliases = {}
    for name, definition in views:
        if name in ('double_logistic', 'asymmetric_gaussian'):
            definition = dict(family=name, fit=definition)
        elif name != 'season':
            continue
        key = json.dumps(definition, sort_keys=True, allow_nan=False)
        if aliases.setdefault(key, name) != name:
            raise ValueError('Choose one name for the same Crop seasonal fit')


class Crop:
    VERSION = 'ucr-crop-1'
    SCRIPT = Path(__file__).with_name('crop_fit.py').resolve()

    def __init__(self, task):
        self.task = task

    def units(self, options):
        if (not isinstance(options, dict) or set(options) - {'fits', 'mem', 'priority'}
                or not isinstance(options.get('fits'), list) or not options['fits']):
            raise ValueError('Supply explicit Crop fits')
        from . import sweep_pairs
        specs = [specification(self.task, fit) for fit in options['fits']]
        if self.task == 'ucr_crop':
            check_aliases((s['view'], s['configuration']['view']) for s in specs)
        if any('augmentation' in s['configuration'] for s in specs):
            sweep_pairs.pairs(dict(enumerate(specs, start=1)))
        yield from specs

    def command(self, py, task, spec, output):
        if task != self.task:
            raise ValueError('Unexpected Crop task')
        return [py, '-u', str(self.SCRIPT), task,
                json.dumps(spec, sort_keys=True, allow_nan=False), str(output)]


ADAPTERS = {task: Crop(task) for task in INPUTS}
