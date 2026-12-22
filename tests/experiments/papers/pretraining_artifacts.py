"""Verify each fold's selection and the three networks trained on those features."""
import hashlib
import json
import math
import os
from pathlib import Path
import re

from experiments.papers import pretraining_inputs as inputs
from experiments.papers import pretraining_storage as storage

TASK_LABEL_SCALE = 'training_labels_only'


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
    settings = identity['training_settings']
    _verify_history(ckpt, settings['epochs'], settings['early_stop_patience'], 'Pretraining')


def publish_once(temp, path):
    """Keep the first complete file if two workers finish the same work."""
    with storage.locked(path.parent / '.pretraining.lock'):
        storage.file(temp)
        storage.file(path)
        if path.exists():
            temp.unlink()
        else:
            os.replace(temp, path)


def _publish(path, value):
    """Publish immutable evidence without replacing an earlier selection."""
    # Different objectives can reach the same fold on different nodes with
    # identical process IDs. Lock before opening the shared pending name.
    with storage.locked(path.parent / '.pretraining.lock'):
        if not storage.file(path).exists():
            temp = storage.file(path.with_suffix(f'.{os.getpid()}.pending'))
            with storage.open_file(temp, 'w') as handle:
                handle.write(value)
            os.replace(temp, path)
        require(path.read_text() == value, f'Changed selection at {path}')


def preserve_previous_result(path):
    """Keep earlier reports when a retry adds histories or changes validation."""
    previous = storage.file(path).read_bytes()
    try:
        saved = json.loads(previous)
    except ValueError:
        return
    if not isinstance(saved, dict):
        return
    settings = saved.get('training_settings')
    label_scale = saved.get('task_label_scale')
    if (saved.get('result_schema') == inputs.PREVIOUS_FINE_TUNING_SCHEMA
            or (saved.get('result_schema') in (inputs.FINE_TUNING_SCHEMA, inputs.RESULT_SCHEMA)
                and (not isinstance(settings, dict) or 'validation_loss' not in settings
                     or not isinstance(label_scale, dict) or label_scale.get('fit_on') != TASK_LABEL_SCALE))):
        archive = path.with_suffix(f'.json.{hashlib.sha256(previous).hexdigest()}.previous')
        temp = storage.file(archive.with_suffix(f'.{os.getpid()}.pending'))
        with storage.open_file(temp, 'wb') as handle:
            handle.write(previous)
        publish_once(temp, archive)
        require(archive.read_bytes() == previous, f'Changed pretraining report at {archive}')


def selection_path(result_path, d):
    return result_path.parent / f"{d['dataset']}__f{d['fold']}.selection.sha256"


def lock_selection(result_path, d, identity):
    """Every objective of one outer fold must use the same ordered features."""
    fields = ('dataset', 'fold', 'n_outer_folds', 'seed', 'blueprint',
              'fold_sha256', 'heldout_sha256', 'task_sha256', 'pairs')
    if 'encoder_sha256' in identity:
        fields += ('encoder_sha256',)
    selection = fingerprint({k: identity[k] for k in fields})
    _publish(selection_path(result_path, d), selection)
    return selection


def check_folder(folder):
    require(not any(p.is_symlink() for p in (folder, folder.parent, folder.parent.parent)),
            'Linked pretraining network folder')


def verify_selection(path, d, expected, pairs):
    from kirby.stored_feature_choice import feature_pairs, read_feature_choice
    storage.file(path)
    info, meta = read_feature_choice(path)
    require(feature_pairs(info) == pairs and type(d['blueprint_budget']) is int
            and 0 < len(pairs) == expected['width'] <= d['blueprint_budget']
            and len(set(pairs)) == len(pairs) and not meta['aug_order']
            and all(name in d['blueprint_reps'] and idx >= 0 for name, idx in pairs)
            and all(meta.get(k) == v for k, v in expected.items()),
            'Saved selection differs from the current blueprint')


def _paired_results(results):
    """Each starting point must use both rates and the same initial weights."""
    rates = inputs.FINE_TUNING_RATES
    require(isinstance(results, dict) and results.keys() == {f'{rate:g}' for rate in rates},
            'Expected both learning rates')
    paired = []
    for rate in rates:
        score = results[f'{rate:g}']
        require(isinstance(score, dict) and score.get('learning_rate') == rate
                and type(score.get('frozen_layers')) is int and score['frozen_layers'] == 0,
                'Wrong learning rate or frozen layer count')
        paired.append(score)
    split = paired[0].get('early_stopping_split')
    require(isinstance(split, str) and split and all(score.get('early_stopping_split') == split
                                                     for score in paired),
            'Inconsistent early stopping split')
    for key in ('initial_weights_sha256', 'early_stopping_split_sha256'):
        digest = paired[0].get(key)
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest)
                and all(score.get(key) == digest for score in paired),
                f'Paired training requires a shared {key}')
    return paired


def _training_results(d, entry):
    """Every fraction uses the single pair trained from scratch on this fold."""
    training = d['training_options']['further_training']
    inputs.check_further_training(training, ledger=False)
    field = 'trained_further_by_learning_rate'
    baseline = 'from_scratch_by_learning_rate'
    require(baseline not in entry and field not in d and 'trained_further' not in d,
            'Compare one training pair from scratch with fine-tuning per fraction')
    if 'learning_rates' not in training:
        score = entry.get('trained_further')
        paired_keys = {'learning_rate', 'frozen_layers', 'initial_weights_sha256', 'early_stopping_split_sha256'}
        require(field not in entry and baseline not in d
                and isinstance(score, dict) and paired_keys.isdisjoint(score),
                'Expected a single training result')
        return [score], []
    require('trained_further' not in entry, 'Unexpected single training result')
    further = _paired_results(entry.get(field))
    scratch = _paired_results(d.get(baseline))
    for key in ('early_stopping_split', 'early_stopping_split_sha256'):
        require(further[0][key] == scratch[0][key], 'Training from scratch used a different split')
    return further, scratch


def _verify_history(score, epochs, patience, phase):
    """Replay the strict improvement and stopping rules in train_network."""
    history = score.get('history')
    require(isinstance(history, list) and type(score.get('epochs_run')) is int
            and 0 < len(history) == score['epochs_run'] <= epochs,
            f'{phase} history is missing or incomplete')
    best, waited = math.inf, 0
    for epoch, step in enumerate(history, 1):
        require(waited < patience, f'{phase} continued past early stopping')
        require(isinstance(step, dict) and type(step.get('epoch')) is int and step['epoch'] == epoch
                and all(finite(step.get(k)) and step[k] >= 0 for k in ('train_loss', 'holdout_loss')),
                f'{phase} history is invalid at epoch {epoch}')
        if step['holdout_loss'] < best:
            best, waited = step['holdout_loss'], 0
        else:
            waited += 1
    require(finite(score.get('best_holdout_loss')) and best == score['best_holdout_loss'],
            f'{phase} history has a different best loss')
    require(len(history) == epochs or waited == patience, f'{phase} history ended too soon')


def verify_scores(d, fraction):
    entry = d['per_fraction'][f'{fraction:g}']
    activity = d['objective'] == 'chembl_activity'
    names = list(shapes(2*d['n_features'], d['hidden_sizes'], 1))
    carried, fresh = (names, []) if activity else (names[:-2], names[-2:])
    further, scratch = _training_results(d, entry)

    def check_score(result, carried, fresh):
        require(result.get('carried_parameters') == carried
                and result.get('parameters_left_as_initialised') == fresh
                and result.get('scored') is True and finite(result.get('heldout_score')),
                'Wrong parameter transfer or held-out score')
        require(finite(result.get('seconds')) and result['seconds'] >= 0, 'Invalid scoring duration')

    if activity:
        check_score(entry['no_further_training'], carried, fresh)
    for result in further:
        check_score(result, carried, fresh)
    for result in scratch:
        check_score(result, [], names)
    require(finite(entry.get('pretraining_seconds')) and entry['pretraining_seconds'] >= 0,
            'Invalid pretraining duration')
    histories = [(entry['pretraining_epochs_run'], entry['pretraining_best_holdout_loss'])]
    histories.extend((result.get('epochs_run'), result.get('best_holdout_loss')) for result in further + scratch)
    for epochs, loss in histories:
        require(type(epochs) is int and 0 < epochs <= d['training_settings']['epochs']
                and finite(loss) and loss >= 0, 'Invalid training history')
    # The result stores the pretraining summary. Only the worker reads the
    # history from the checkpoint. The first finite epoch always improves.
    settings = d['training_settings']
    require(entry['pretraining_epochs_run'] >= min(settings['epochs'], settings['early_stop_patience'] + 1),
            'Pretraining history ended too soon')
    if scratch:
        for result in further + scratch:
            _verify_history(result, settings['epochs'],
                            d['training_options']['further_training']['patience'], 'Task training')


def _verify_task_label_scale(d):
    record = d.get('task_label_scale')
    require(isinstance(record, dict) and record.get('fit_on') == TASK_LABEL_SCALE,
            'Task label scale must use training labels only')
    require(all(type(record.get(k)) is int and record[k] > 0 for k in ('n_training', 'n_validation'))
            and record['n_training'] + record['n_validation'] == d['n_train'],
            'Task label counts differ from the outer training fold')
    std = record.get('standard_deviation')
    require(finite(record.get('mean')) and finite(std) and std >= 0
            and finite(record.get('scale')) and record['scale'] == (std if std > 1e-8 else 1.0),
            'Invalid task label scale')
    split = record.get('early_stopping_split_sha256')
    require(isinstance(split, str) and re.fullmatch('[0-9a-f]{64}', split),
            'Missing task label split')
    if 'learning_rates' in d['training_options']['further_training']:
        # verify_scores already checks that every fit uses this same split.
        require(all(score['early_stopping_split_sha256'] == split
                    for score in d['from_scratch_by_learning_rate'].values()),
                'Task label scale and training used different splits')


def verify_result(d, result_path, *, publish=False):
    """Bind the worker's checked tensors to the result without loading torch in the ledger."""
    from experiments.papers import pretraining as pt

    require(result_path is not None, 'Missing pretraining result path')
    require(d['result_schema'] == inputs.result_schema(d['training_options']),
            'Pretraining result schema differs from training options')
    for name in ('seconds', 'feature_build_seconds'):
        require(finite(d.get(name)) and d[name] >= 0, f'Invalid duration for {name}')
    path = storage.file(Path(result_path))
    stem = f"{d['dataset']}__{d['objective']}__f{d['fold']}"
    require(path.name == stem + '.json' and not path.is_symlink() and not path.parent.is_symlink(),
            'Wrong pretraining result path')
    for field in ('network_id', 'selection_sha256', 'pretraining_features_sha256'):
        require(re.fullmatch('[0-9a-f]{64}', d[field]), f'Invalid {field}')
    folder = path.parent / (stem + '.networks') / d['network_id']
    check_folder(folder)
    fixed = storage.file(selection_path(path, d))
    require(not fixed.is_symlink() and fixed.read_text() == d['selection_sha256'],
            'Different selection for this fold')
    target, objective = d['target'], d['objective']
    n = d['n_pretraining_molecules']
    cut = pt.training_count(n)
    require(0 < cut < n, 'No pretraining samples or early stopping holdout')
    require(d['seed'] == pt.SEED and d['training_settings'] == pt.training_settings()
            and d['n_pretraining_training_part'] == cut and d['n_pretraining_holdout'] == n - cut
            and d['n_train'] > 0 and d['n_heldout'] > 0
            and d['n_train'] + d['n_heldout'] == d['n_molecules']
            and type(d['n_features']) is int and type(d['blueprint_budget']) is int
            and 0 < d['n_features'] <= d['blueprint_budget'] and finite(d['blueprint_score_mean'])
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
    choice = storage.file(folder / 'feature_choice.npz')
    require(Path(d['feature_choice']) == choice and not choice.is_symlink()
            and inputs.checked_digest(choice) == d['feature_choice_sha256'], 'Stored features changed')
    if 'learning_rates' in d['training_options']['further_training']:
        from experiments.papers.pretraining_encoders import check_record
        check_record(d, choice)
    for fraction in inputs.FRACTIONS:
        entry = d['per_fraction'][f'{fraction:g}']
        checkpoint = storage.file(folder / f'fraction_{fraction:g}.pt')
        require(Path(entry['checkpoint']) == checkpoint and not checkpoint.is_symlink()
                and inputs.checked_digest(checkpoint) == entry['checkpoint_sha256'],
                'Pretraining checkpoint changed')
        verify_scores(d, fraction)
    _verify_task_label_scale(d)
    signature = fingerprint(d)
    proof = storage.file(folder / f'verified-{signature}.sha256')
    if publish:
        _publish(proof, signature)
    require(not proof.is_symlink() and proof.read_text() == signature, 'Unverified pretraining result')
