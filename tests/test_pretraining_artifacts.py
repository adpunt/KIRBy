"""Check the saved networks and feature choices with synthetic tensors only."""
from pathlib import Path
import sys

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE)]
from experiments.papers import pretraining, pretraining_artifacts as artifacts


def _parameters(out):
    shapes = artifacts.shapes(4, [3, 2], out)
    return {name: torch.ones(shape) for name, shape in shapes.items()}


@pytest.fixture
def checkpoint():
    identity = dict(input_width=4, hidden_sizes=[3, 2], output_width=1,
                    objective='chembl_activity', target=dict(mean=1., spread=2.),
                    feat_mean=[0., 0.], feat_scale=[1., 1.],
                    training_settings=pretraining.training_settings())
    pairs = [('synthetic', 2), ('synthetic', 0)]
    epochs = 1 + identity['training_settings']['early_stop_patience']
    ckpt = dict(identity, identity=identity, fraction_hidden=.15, feature_choice=pairs,
                y_mean=1., y_spread=2., state_dict=_parameters(1),
                epochs_run=epochs, best_holdout_loss=.1, history=_history([.1] * epochs))
    pretraining.check_checkpoint(ckpt, identity, .15, pairs, saving=True)
    pretraining.check_checkpoint(ckpt, identity, .15, pairs)
    return ckpt, identity, pairs


@pytest.mark.parametrize('damage', ['wrong_width', 'wrong_layer', 'missing', 'nonfinite',
                                    'history', 'loss', 'scale', 'activity', 'order', 'value'])
def test_checkpoint_validation(checkpoint, damage):
    ckpt, identity, pairs = checkpoint
    if damage == 'wrong_width':
        ckpt['state_dict']['0.weight'] = torch.ones(3, 3)
    elif damage == 'wrong_layer':
        ckpt['state_dict']['unknown'] = torch.ones(1)
    elif damage == 'missing':
        del ckpt['state_dict']['3.bias']
    elif damage == 'nonfinite':
        ckpt['state_dict']['6.weight'][0, 1] = float('nan')
    elif damage == 'value':
        ckpt['state_dict']['6.weight'][0, 1] = .25
    elif damage == 'history':
        ckpt['history'] = []
    elif damage == 'loss':
        ckpt['best_holdout_loss'] = .2
    elif damage == 'scale':
        ckpt['feat_scale'] = [1., 2.]
    elif damage == 'activity':
        ckpt['y_mean'] = 3.
    else:
        ckpt['feature_choice'] = pairs[::-1]
    with pytest.raises(ValueError):
        pretraining.check_checkpoint(ckpt, identity, .15, pairs)


def test_only_the_output_layer_may_change_width():
    class Stub:
        def state_dict(self):
            return {name: torch.zeros_like(t) for name, t in _parameters(1).items()}
        def load_state_dict(self, state):
            self.saved = state
    net = Stub()
    carried, fresh = pretraining.carry_weights(net, _parameters(3))
    assert fresh == ['6.weight', '6.bias']
    assert all((net.saved[name] == 1).all() for name in carried)
    assert all((net.saved[name] == 0).all() for name in fresh)
    bad = _parameters(3)
    bad['0.weight'] = torch.ones(3, 5)
    with pytest.raises(ValueError):
        pretraining.carry_weights(net, bad)


def test_objectives_agree_on_the_feature_order(tmp_path):
    identity = dict(dataset='synthetic', fold=3, n_outer_folds=5, seed=42,
                    blueprint=dict(budget=2), fold_sha256='tr', heldout_sha256='va', task_sha256='task',
                    pairs=[('synthetic', 1), ('synthetic', 0)])
    path = tmp_path / 'synthetic__chembl_activity__f3.json'
    digest = artifacts.lock_selection(path, identity, dict(identity, objective='chembl_activity'))
    second = tmp_path / 'synthetic__hidden_features__f3.json'
    assert artifacts.lock_selection(second, identity, dict(identity, objective='hidden_features')) == digest
    with pytest.raises(ValueError):
        artifacts.lock_selection(second, identity, dict(identity, pairs=identity['pairs'][::-1]))
    assert artifacts.selection_path(path, identity).read_text() == digest


def _history(losses):
    return [dict(epoch=i, train_loss=.3, holdout_loss=loss) for i, loss in enumerate(losses, 1)]


@pytest.mark.parametrize('saving', [True, False], ids=['save', 'restart'])
@pytest.mark.parametrize('damage', ['one_epoch', 'short', 'past_stop', 'past_limit', 'wrong_epoch',
                                    'missing_loss', 'negative', 'nonfinite', 'float_count'])
def test_pretraining_history_requires_the_correct_stopping_epoch(checkpoint, saving, damage):
    ckpt, identity, pairs = checkpoint
    history = ckpt['history']
    if damage == 'one_epoch':
        del history[1:]
    elif damage == 'short':
        history.pop()
    elif damage == 'past_stop':
        # An improvement after patience has expired cannot start another fit.
        history = _history([.1] * len(history) + [.05] * len(history))
        ckpt['best_holdout_loss'] = .05
    elif damage == 'past_limit':
        history = _history(range(identity['training_settings']['epochs'], -1, -1))
        ckpt['best_holdout_loss'] = 0.
    elif damage == 'wrong_epoch':
        history[0]['epoch'] = True
    elif damage == 'missing_loss':
        del history[0]['train_loss']
    elif damage == 'negative':
        history[-1]['train_loss'] = -.1
    elif damage == 'nonfinite':
        history[-1]['holdout_loss'] = float('nan')
    ckpt.update(history=history, epochs_run=float(len(history)) if damage == 'float_count' else len(history))
    with pytest.raises(ValueError, match='Pretraining'):
        pretraining.check_checkpoint(ckpt, identity, .15, pairs, saving=saving)


def test_pretraining_improvement_resets_patience_and_can_reach_the_limit(checkpoint):
    ckpt, identity, pairs = checkpoint
    settings = identity['training_settings']
    patience, limit = settings['early_stop_patience'], settings['epochs']
    for losses in ([.2] * patience + [.1] * (patience + 1), range(limit - 1, -1, -1)):
        ckpt.update(history=_history(losses), epochs_run=len(losses), best_holdout_loss=min(losses))
        pretraining.check_checkpoint(ckpt, identity, .15, pairs, saving=True)
        pretraining.check_checkpoint(ckpt, identity, .15, pairs)


@pytest.fixture
def paired():
    training = dict(learning_rates=[.001, .0001], batch_size=256, patience=20,
                    frozen_layers=0, compare_from_scratch=True)
    scores = {}
    names = list(artifacts.shapes(4, [3, 2], 2))
    for rate in training['learning_rates']:
        scores[f'{rate:g}'] = dict(learning_rate=rate, scored=True, heldout_score=.43, frozen_layers=0,
                                   carried_parameters=names[:-2], parameters_left_as_initialised=names[-2:],
                                   initial_weights_sha256='a' * 64, early_stopping_split_sha256='b' * 64,
                                   early_stopping_split='group-aware on the scaffold groups',
                                   epochs_run=21, best_holdout_loss=.2, seconds=.1,
                                   history=_history([.2] * 21))
    entry = dict(pretraining_seconds=.2, pretraining_epochs_run=1 + pretraining.EARLY_STOP_PATIENCE,
                 pretraining_best_holdout_loss=.3,
                 no_further_training=dict(scored=False, reason='multiple outputs'),
                 trained_further_by_learning_rate=scores)
    scratch = {key: dict(score, history=_history([.2] * 21),
                         initial_weights_sha256='d' * 64, carried_parameters=[],
                         parameters_left_as_initialised=names, heldout_score=.33)
               for key, score in scores.items()}
    result = dict(objective='hidden_features', hidden_sizes=[3, 2], n_features=2, output_width=2,
                  from_scratch_by_learning_rate=scratch,
                  training_options=dict(further_training=training), training_settings=pretraining.training_settings(),
                  per_fraction={'0.15': entry})
    return result, entry, scores


def test_pretraining_summary_cannot_stop_before_patience(paired):
    result, entry, _ = paired
    entry['pretraining_epochs_run'] = result['training_settings']['early_stop_patience']
    with pytest.raises(ValueError, match='Pretraining history ended too soon'):
        artifacts.verify_scores(result, .15)


def test_both_rates_may_have_different_scores_and_training_times(paired):
    result, entry, scores = paired
    scores['0.001'].update(heldout_score=.12, seconds=0., epochs_run=22, best_holdout_loss=.41,
                           history=_history([.5] + [.41] * 21))
    artifacts.verify_scores(result, .15)
    assert 'trained_further' not in entry
    assert list(scores) == ['0.001', '0.0001']
    result['training_options']['further_training']['learning_rates'].reverse()
    artifacts.verify_scores(result, .15)


def test_task_training_can_reach_the_epoch_limit(paired):
    result, _, scores = paired
    limit = result['training_settings']['epochs']
    scores['0.001'].update(epochs_run=limit, best_holdout_loss=0.,
                           history=_history(range(limit - 1, -1, -1)))
    artifacts.verify_scores(result, .15)


@pytest.mark.parametrize('from_scratch', [True, False])
@pytest.mark.parametrize('damage', ['absent', 'missing_epoch', 'wrong_epoch', 'training_nan',
                                    'holdout_inf', 'negative', 'wrong_best', 'too_short', 'past_stop'])
def test_matched_task_history_requires_every_valid_epoch(paired, from_scratch, damage):
    result, _, scores = paired
    fit = result['from_scratch_by_learning_rate']['0.001'] if from_scratch else scores['0.0001']
    history = fit['history']
    if damage == 'absent':
        del fit['history']
    elif damage == 'missing_epoch':
        history.pop()
    elif damage == 'wrong_epoch':
        history[-1]['epoch'] = 1
    elif damage == 'training_nan':
        history[-1]['train_loss'] = float('nan')
    elif damage == 'holdout_inf':
        history[-1]['holdout_loss'] = float('inf')
    elif damage == 'negative':
        history[-1]['train_loss'] = -.1
    elif damage == 'wrong_best':
        fit['best_holdout_loss'] = .1
    elif damage == 'too_short':
        history.pop()
        fit['epochs_run'] -= 1
    else:
        # A later improvement cannot revive a fit which already reached patience.
        fit.update(history=_history([.2] * 21 + [.1] * 21), epochs_run=42, best_holdout_loss=.1)
    with pytest.raises(ValueError, match='[Tt]ask training'):
        artifacts.verify_scores(result, .15)


@pytest.mark.parametrize('change', [
    dict(learning_rate='0.0001'), dict(learning_rate=.001), dict(scored=False),
    dict(heldout_score=float('nan')), dict(carried_parameters=[]), dict(parameters_left_as_initialised=[]),
    dict(epochs_run=0), dict(epochs_run=6), dict(best_holdout_loss=-1.), dict(seconds=-1.),
    dict(seconds=float('inf')), dict(initial_weights_sha256='c' * 64),
    dict(early_stopping_split_sha256='c' * 64), dict(early_stopping_split='other'),
    dict(frozen_layers=False), dict(frozen_layers=1),
])
def test_second_training_result_must_be_valid_and_paired(paired, change):
    result, _, scores = paired
    scores['0.0001'].update(change)
    with pytest.raises(ValueError):
        artifacts.verify_scores(result, .15)


@pytest.mark.parametrize('field', ['initial_weights_sha256', 'early_stopping_split_sha256'])
def test_matching_invalid_digests_are_rejected(paired, field):
    result, _, scores = paired
    for score in scores.values():
        score[field] = 'z' * 64
    with pytest.raises(ValueError, match=field):
        artifacts.verify_scores(result, .15)


@pytest.mark.parametrize('extra', [None, '0.00010', '0.01'])
def test_exact_rate_keys_required(paired, extra):
    result, _, scores = paired
    score = scores.pop('0.0001')
    if extra:
        scores[extra] = score
    with pytest.raises(ValueError):
        artifacts.verify_scores(result, .15)


def test_scalar_and_paired_results_cannot_substitute_for_each_other(paired):
    result, entry, scores = paired
    entry['trained_further'] = scores['0.001']
    with pytest.raises(ValueError):
        artifacts.verify_scores(result, .15)
    training = result['training_options']['further_training']
    training['learning_rate'] = training.pop('learning_rates')[0]
    del training['frozen_layers'], training['compare_from_scratch']
    with pytest.raises(ValueError):
        artifacts.verify_scores(result, .15)
    del entry['trained_further_by_learning_rate']
    for key in ('learning_rate', 'initial_weights_sha256', 'early_stopping_split_sha256', 'frozen_layers'):
        del entry['trained_further'][key]
    with pytest.raises(ValueError):
        artifacts.verify_scores(result, .15)
    del result['from_scratch_by_learning_rate']
    artifacts.verify_scores(result, .15)


@pytest.mark.parametrize('change', [
    dict(carried_parameters=['0.weight']), dict(parameters_left_as_initialised=['0.bias']),
    dict(initial_weights_sha256='a' * 64), dict(heldout_score=float('nan')),
    dict(frozen_layers=1), dict(frozen_layers=0.), dict(learning_rate=.0001),
    dict(epochs_run=0), dict(best_holdout_loss=-.1), dict(seconds=-.1),
])
def test_from_scratch_requires_fresh_weights_and_valid_scores(paired, change):
    result, _, _ = paired
    result['from_scratch_by_learning_rate']['0.001'].update(change)
    with pytest.raises(ValueError):
        artifacts.verify_scores(result, .15)


@pytest.mark.parametrize('damage', ['missing', 'per_fraction', 'one_rate', 'missing_frozen_layers'])
def test_one_pair_from_scratch_required_per_unit(paired, damage):
    result, entry, _ = paired
    scratch = result['from_scratch_by_learning_rate']
    if damage == 'missing':
        del result['from_scratch_by_learning_rate']
    elif damage == 'per_fraction':
        entry['from_scratch_by_learning_rate'] = scratch
    elif damage == 'one_rate':
        del scratch['0.0001']
    else:
        del scratch['0.0001']['frozen_layers']
    with pytest.raises(ValueError):
        artifacts.verify_scores(result, .15)


def test_every_fraction_matches_the_same_early_stopping_split(paired):
    from copy import deepcopy

    result, entry, _ = paired
    for fraction in (.3, .6):
        result['per_fraction'][str(fraction)] = deepcopy(entry)
        artifacts.verify_scores(result, fraction)
    for score in result['per_fraction']['0.6']['trained_further_by_learning_rate'].values():
        score['early_stopping_split_sha256'] = 'e' * 64
    with pytest.raises(ValueError, match='different split'):
        artifacts.verify_scores(result, .6)
