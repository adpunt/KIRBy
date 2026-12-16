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
    ckpt = dict(identity, identity=identity, fraction_hidden=.15, feature_choice=pairs,
                y_mean=1., y_spread=2., state_dict=_parameters(1),
                epochs_run=1, best_holdout_loss=.1,
                history=[dict(epoch=1, train_loss=.2, holdout_loss=.1)])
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
