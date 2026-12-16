"""Verify each fold's selection and the three networks trained on those features."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re

from experiments.papers import pretraining_inputs as inputs


def fingerprint(record):
    encoded = json.dumps(record, sort_keys=True, allow_nan=False, default=float)
    return hashlib.sha256(encoded.encode()).hexdigest()


def require(valid, message):
    if not valid:
        raise ValueError(message)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def shapes(input_width, hidden_sizes, output_width):
    """Names and dimensions of the Linear layers in pretraining.build_network."""
    dimensions = [input_width, *hidden_sizes, output_width]
    return {f'{3*i}.{name}': shape for i, (a, b) in enumerate(zip(dimensions, dimensions[1:]))
            for name, shape in (('weight', (b, a)), ('bias', (b,)))}


def check_weights(state, expected):
    import torch
    digest = hashlib.sha256()
    require(isinstance(state, dict) and state.keys() == expected.keys(),
            'Missing or unexpected pretrained parameters')
    for name, shape in expected.items():
        value = state[name]
        require(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
                and value.dtype == torch.float32 and tuple(value.shape) == shape
                and torch.isfinite(value).all().item(), f'Invalid pretrained parameter {name}')
        digest.update(value.detach().contiguous().numpy())
    return digest.hexdigest()


def check_network(ckpt, identity, *, saving):
    """Only the worker examines tensors, when saving or restarting a network."""
    digest = check_weights(ckpt['state_dict'], shapes(identity['input_width'], identity['hidden_sizes'],
                                                     identity['output_width']))
    if saving:
        ckpt['weights_sha256'] = digest
    require(ckpt.get('weights_sha256') == digest, 'Pretrained weights changed')
    for name in ('feat_mean', 'feat_scale'):
        require(ckpt.get(name) == identity[name] and len(identity[name])*2 == identity['input_width']
                and all(finite(v) and (name != 'feat_scale' or v > 0) for v in identity[name]),
                f'Incorrect {name} in pretraining checkpoint')
    if identity['objective'] == 'chembl_activity':
        require(ckpt.get('y_mean') == identity['target']['mean']
                and ckpt.get('y_spread') == identity['target']['spread'],
                'Incorrect activity scaling in pretraining checkpoint')
    history = ckpt.get('history')
    require(isinstance(history, list) and 0 < len(history) == ckpt.get('epochs_run')
            <= identity['training_settings']['epochs']
            and all(step['epoch'] == i and finite(step['train_loss']) and finite(step['holdout_loss'])
                    for i, step in enumerate(history, 1))
            and min(step['holdout_loss'] for step in history) == ckpt.get('best_holdout_loss'),
            'Incomplete or invalid pretraining history')


def publish_once(temp, path):
    """Keep the first complete file if two workers finish the same work."""
    with (path.parent / '.pretraining.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(not path.is_symlink(), f'Linked pretraining file at {path}')
        if path.exists():
            temp.unlink()
        else:
            os.replace(temp, path)


def _publish(path, value):
    """Publish immutable evidence without replacing an earlier selection."""
    temp = path.with_suffix(f'.{os.getpid()}.pending')
    temp.write_text(value)
    publish_once(temp, path)
    require(not path.is_symlink() and path.read_text() == value, f'Changed selection at {path}')


def selection_path(result_path, d):
    return result_path.parent / f"{d['dataset']}__f{d['fold']}.selection.sha256"


def lock_selection(result_path, d, identity):
    """Every objective of one outer fold must use the same ordered features."""
    selection = fingerprint({k: identity[k] for k in
                             ('dataset', 'fold', 'n_outer_folds', 'seed', 'blueprint',
                              'fold_sha256', 'heldout_sha256', 'task_sha256', 'pairs')})
    _publish(selection_path(result_path, d), selection)
    return selection


def check_folder(folder):
    require(not any(p.is_symlink() for p in (folder, folder.parent, folder.parent.parent)),
            'Linked pretraining network folder')


def verify_selection(path, d, expected, pairs):
    from kirby.stored_feature_choice import feature_pairs, read_feature_choice
    require(not path.is_symlink(), 'Linked pretraining feature choice')
    info, meta = read_feature_choice(path)
    require(feature_pairs(info) == pairs and len(pairs) == d['blueprint_budget']
            and len(set(pairs)) == len(pairs) and not meta['aug_order']
            and all(name in d['blueprint_reps'] and idx >= 0 for name, idx in pairs)
            and all(meta.get(k) == v for k, v in expected.items()),
            'Saved selection differs from the current blueprint')


def verify_scores(d, fraction):
    entry = d['per_fraction'][f'{fraction:g}']
    activity = d['objective'] == 'chembl_activity'
    names = list(shapes(2*d['n_features'], d['hidden_sizes'], d['output_width']))
    carried, fresh = (names, []) if activity else (names[:-2], names[-2:])
    further = entry['trained_further']
    for result in ([further, entry['no_further_training']] if activity else [further]):
        require(result['carried_parameters'] == carried and result['parameters_left_as_initialised'] == fresh
                and result['scored'] is True and finite(result['heldout_score']),
                'Wrong parameter transfer or held-out score')
    for epochs, loss in ((entry['pretraining_epochs_run'], entry['pretraining_best_holdout_loss']),
                         (further['epochs_run'], further['best_holdout_loss'])):
        require(type(epochs) is int and 0 < epochs <= d['training_settings']['epochs']
                and finite(loss) and loss >= 0, 'Invalid training history')


def verify_result(d, result_path, *, publish=False):
    """Bind the worker's checked tensors to the result without loading torch in the ledger."""
    from experiments.papers import pretraining as pt

    require(result_path is not None, 'Missing pretraining result path')
    path = Path(result_path)
    stem = f"{d['dataset']}__{d['objective']}__f{d['fold']}"
    require(path.name == stem + '.json' and not path.is_symlink() and not path.parent.is_symlink(),
            'Wrong pretraining result path')
    for field in ('network_id', 'selection_sha256', 'pretraining_features_sha256'):
        require(re.fullmatch('[0-9a-f]{64}', d[field]), f'Invalid {field}')
    folder = path.parent / (stem + '.networks') / d['network_id']
    check_folder(folder)
    fixed = selection_path(path, d)
    require(not fixed.is_symlink() and fixed.read_text() == d['selection_sha256'],
            'Different selection for this fold')
    target, objective = d['target'], d['objective']
    n = d['n_pretraining_molecules']
    cut = int(round((1. - pt.PRETRAIN_HOLDOUT_SHARE) * n))
    require(d['seed'] == pt.SEED and d['training_settings'] == pt.training_settings()
            and d['n_pretraining_training_part'] == cut and d['n_pretraining_holdout'] == n - cut
            and d['n_train'] > 0 and d['n_heldout'] > 0
            and d['n_train'] + d['n_heldout'] == d['n_molecules']
            and d['n_features'] == d['blueprint_budget'] and finite(d['blueprint_score_mean'])
            and target['kind'] == pt.OBJECTIVES[objective] == d['objective_is']
            and target['width'] == d['output_width'] > 0, 'Wrong fold, target or training settings')
    if objective == 'chembl_activity':
        require(target['width'] == 1 and finite(target['mean']) and finite(target['spread'])
                and target['spread'] > 0, 'Invalid activity target')
    elif objective == 'hidden_features':
        require(target['width'] == d['n_features'] and target['loss_over'] == pt.HIDING_LOSS_OVER
                and target['binary_feature_handling'] == pt.HIDING_BINARY_HANDLING,
                'Invalid hidden feature target')
    else:
        require(len(target['names']) == target['width']
                and re.fullmatch('[0-9a-f]{64}', d['pretraining_target_cache']),
                'Invalid RDKit target')
        if objective == 'rdkit_descriptors':
            require(target['descriptor_list'] == pt.DESCRIPTOR_LIST
                    and target['standardize'] == pt.DESCRIPTOR_STANDARDIZE
                    and d['chemberta_limitation'] == pt.CHEMBERTA_LIMITATION,
                    'Invalid descriptor settings or missing ChemBERTa limitation')
    choice = folder / 'feature_choice.npz'
    require(Path(d['feature_choice']) == choice and not choice.is_symlink()
            and inputs.checked_digest(choice) == d['feature_choice_sha256'], 'Stored features changed')
    for fraction in inputs.FRACTIONS:
        entry = d['per_fraction'][f'{fraction:g}']
        checkpoint = folder / f'fraction_{fraction:g}.pt'
        require(Path(entry['checkpoint']) == checkpoint and not checkpoint.is_symlink()
                and inputs.checked_digest(checkpoint) == entry['checkpoint_sha256'],
                'Pretraining checkpoint changed')
        verify_scores(d, fraction)
    signature = fingerprint(d)
    proof = folder / f'verified-{signature}.sha256'
    if publish:
        _publish(proof, signature)
    require(not proof.is_symlink() and proof.read_text() == signature, 'Unverified pretraining result')
