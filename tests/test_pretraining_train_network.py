"""Run the real training loop of the pretraining unit, with no fakes.

`tests/test_pretraining_worker_flow.py` replaces `train_network` with a stand-in
that checks one batch's loss and its gradients and takes no optimizer step. So
the loop itself -- Adam, the per-epoch redraw of the hidden features, the
plateau scheduler, the early stopping, and which epoch's weights come back --
runs nowhere else. It runs here, on a small synthetic matrix, for all four
objectives.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE), str(HERE / 'experiments')]
from experiments.papers import pretraining


N_MOLECULES, N_FEATURES = 64, 12
N_GROUPS = 5


def _inputs(objective):
    """A feature matrix a network can actually fit, and this objective's target.

    The features are drawn once from a seeded generator. Every target is a
    function OF those features, so a loss that does not fall is the loop's
    fault and not an unlearnable target.
    """
    rng = np.random.default_rng(11)
    X = rng.standard_normal((N_MOLECULES, N_FEATURES)).astype(np.float32)
    if objective == 'hidden_features':
        return X, X
    if objective == 'chembl_activity':
        return X, (X[:, 0] * 2.0 - X[:, 1]).astype(np.float32)
    if objective == 'rdkit_descriptors':
        return X, np.stack([X[:, 0] + X[:, 2], X[:, 1] - X[:, 3],
                            X[:, 4] * 0.5], axis=1).astype(np.float32)
    groups = (X[:, :N_GROUPS] > 0).astype(np.float32)
    return X, groups


def _net(objective, target):
    out_width = 1 if target.ndim == 1 else int(target.shape[1])
    return pretraining.build_network(2 * N_FEATURES, out_width, [16, 8]), out_width


def _split():
    order = np.random.RandomState(3).permutation(N_MOLECULES)
    return order[:48], order[48:]


@pytest.mark.parametrize('objective', sorted(pretraining.OBJECTIVES))
def test_training_loop_fits_and_returns_its_best_epoch(objective):
    X, target = _inputs(objective)
    net, out_width = _net(objective, target)
    train_rows, holdout_rows = _split()
    trained = pretraining.train_network(
        net, objective, X, target, train_rows, holdout_rows,
        fraction_hidden=0.3, epochs=40, batch_size=16, learning_rate=0.01,
        patience=40, log=lambda *a, **kw: None)

    history = trained['history']
    assert len(history) == trained['epochs_run'] == 40
    assert [h['epoch'] for h in history] == list(range(1, 41))
    assert all(np.isfinite(h['train_loss']) and np.isfinite(h['holdout_loss'])
               for h in history)

    # The loss falls. Compared over the first five epochs against the last
    # five, not epoch 1 against epoch 40, so one noisy epoch cannot decide it.
    first = float(np.mean([h['train_loss'] for h in history[:5]]))
    last = float(np.mean([h['train_loss'] for h in history[-5:]]))
    assert last < first, f'{objective}: train loss {first:.5f} -> {last:.5f}'

    # What comes back is the best holdout epoch's weights, not the last.
    assert trained['best_holdout_loss'] == pytest.approx(
        min(h['holdout_loss'] for h in history))
    assert set(trained['state_dict']) == set(net.state_dict())
    for name, tensor in net.state_dict().items():
        assert np.allclose(tensor.numpy(), trained['state_dict'][name].numpy()), name


@pytest.mark.parametrize('objective', sorted(pretraining.OBJECTIVES))
def test_the_same_seed_gives_the_same_training(objective):
    """Every draw in the loop is seeded, so two runs agree to the last decimal.

    The hidden features are redrawn per epoch from a generator seeded by the
    epoch, and the batch order from one seeded by SEED. A rerun that differs
    means something in the loop reads an unseeded generator.
    """
    X, target = _inputs(objective)
    train_rows, holdout_rows = _split()
    runs = []
    for _ in range(2):
        net, _ = _net(objective, target)
        runs.append(pretraining.train_network(
            net, objective, X, target, train_rows, holdout_rows,
            fraction_hidden=0.3, epochs=6, batch_size=16, learning_rate=0.01,
            patience=6, log=lambda *a, **kw: None))
    assert runs[0]['history'] == runs[1]['history']
    assert runs[0]['best_holdout_loss'] == runs[1]['best_holdout_loss']


def test_early_stopping_stops_and_keeps_the_best_epoch():
    """A learning rate large enough to diverge, and a patience of 2.

    The loop has to stop before the epoch count, and hand back the weights of
    the best holdout epoch rather than the diverged ones.
    """
    X, target = _inputs('chembl_activity')
    net, _ = _net('chembl_activity', target)
    train_rows, holdout_rows = _split()
    trained = pretraining.train_network(
        net, 'chembl_activity', X, target, train_rows, holdout_rows,
        fraction_hidden=0.3, epochs=60, batch_size=16, learning_rate=5.0,
        patience=2, log=lambda *a, **kw: None)
    assert trained['epochs_run'] < 60
    history = trained['history']
    assert trained['best_holdout_loss'] == pytest.approx(
        min(h['holdout_loss'] for h in history))
    # It waited exactly `patience` epochs without an improvement before it left.
    best_at = min(range(len(history)), key=lambda i: history[i]['holdout_loss'])
    assert len(history) - (best_at + 1) == 2


def test_validation_counts_each_prediction_including_the_short_last_batch(monkeypatch):
    import torch

    # Zero input and no bias keep every prediction at zero.
    net = torch.nn.Linear(2, 1, bias=False)
    X = np.zeros((258, 1), dtype=np.float32)
    y = np.ones(258, dtype=np.float32)
    y[-1] = 3.
    scheduled = []
    monkeypatch.setattr(torch.optim.lr_scheduler.ReduceLROnPlateau, 'step',
                        lambda self, loss: scheduled.append(loss))
    fit = pretraining.train_network(
        net, pretraining.MEAN_SQUARED_ERROR, X, y, np.arange(1), np.arange(1, 258),
        fraction_hidden=0., epochs=1, batch_size=256, check_losses=True)
    expected = (256 + 9) / 257
    assert scheduled == [expected]
    assert fit['history'][0]['holdout_loss'] == fit['best_holdout_loss'] == expected


def test_nothing_hidden_leaves_every_flag_at_zero():
    """`fraction_hidden=0.0` is how her own dataset's molecules are fed in.

    The second half of the input is one flag per feature, and with nothing
    hidden every flag is 0 and the first half is the features unchanged.
    """
    X, _ = _inputs('chembl_activity')
    rows = np.arange(8)
    X_in, block, index = pretraining.batch_input(
        X, rows, 0.0, np.random.default_rng(5))
    assert X_in.shape == (8, 2 * N_FEATURES)
    assert np.array_equal(block, X[rows])
    assert np.array_equal(X_in[:, :N_FEATURES], X[rows])
    assert not X_in[:, N_FEATURES:].any()
    assert not np.asarray(index).any()


@pytest.mark.parametrize('phase', ['training', 'holdout'])
@pytest.mark.parametrize('invalid', [float('nan'), float('inf')])
def test_matched_fit_rejects_bad_later_batch_before_backward_or_scheduling(monkeypatch, phase, invalid):
    import torch

    X, target = _inputs('chembl_activity')
    net, _ = _net('chembl_activity', target)
    scheduled, batches = [], []

    def batch_loss(*args):
        # One training batch and one holdout batch per epoch. The first pair
        # gives a finite best epoch which must not hide the next failure.
        fail = len(batches) == (2 if phase == 'training' else 3)
        loss = torch.tensor(invalid if fail else 1., requires_grad=True)
        batches.append(loss)
        return loss, 1

    monkeypatch.setattr(pretraining, 'batch_loss', batch_loss)
    monkeypatch.setattr(torch.optim.lr_scheduler.ReduceLROnPlateau, 'step',
                        lambda self, loss: scheduled.append(loss))
    with pytest.raises(ValueError, match=f'nonfinite {phase} loss at epoch 2, batch 1'):
        pretraining.train_network(net, pretraining.MEAN_SQUARED_ERROR, X, target, *_split(),
                                  fraction_hidden=0., check_losses=True)
    assert batches[0].grad is not None and batches[-1].grad is None
    assert scheduled == [1.]
