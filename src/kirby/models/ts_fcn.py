"""FCN, the other placeholder per-series model.

Her placeholder pair for per-series input is QUANT and FCN (02 line 215). FCN
is Wang 2017's fully convolutional network: three convolution blocks, an
average over time, one linear output.

The settings are the first value of every row of her per-series hyperparameter
table (00 lines 177-186): filters 128, 256, 128; kernel window lengths 8, 5, 3;
Adam at 0.001; 2,000 epochs; batch 16. The rest comes from f41's FCN row
(`tests/experiments/framework/f41_per_series_model_scores.py:400-404`), which
is the same table read: Keras's Adam epsilon of 1e-7, the learning rate halved
after 50 epochs without a fall of 1e-4 in the TRAINING loss down to 1e-4, the
epoch with the lowest training loss kept, Keras's weight initialisation
(Glorot-uniform weights, zero biases) and Keras's batch-norm constants
(eps 1e-3, momentum 0.01). There is no validation split and no early stopping,
so this model needs no periods and no label horizon.

Epochs are a named input, not a hidden default. Her words on the number:
"It's dataset sepcific - there is no rule, it will have to be determined for
each dataste we test" (02 line 77). Until each dataset's intake sets it, the
value is her table's 2,000.

Her kernel rule is applied in `ts_kernels.fit_kernel_windows`: each layer here
has one kernel window length and no other to fall back on, so a length longer
than the time steps per slice is cut in half rather than dropped.

`FCNNetwork` is a module-level class, where f41's is local to `build_network`;
a local class cannot be pickled. Importing this module imports torch, so the
model registry imports the module inside its factory, as it does for the vector
DNN.
"""
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from .ts_common import (INPUT_KIND_PER_SERIES, SEED, ClassCoding, WindowFeed,
                        check_finite, describe_input, forward_in_batches,
                        select_device, sequence_of_ints, train_network)
from .ts_kernels import fit_kernel_windows

__all__ = ['FCN_FILTERS', 'FCN_KERNELS', 'FCN_EPOCHS', 'FCN_BATCH',
           'FCN_LEARNING_RATE', 'FCN_ADAM_EPS', 'FCN_PLATEAU',
           'FCNNetwork', 'TSFCNClassifier', 'TSFCNRegressor']

# Her per-series table's first value in each row (00 lines 177-186).
FCN_FILTERS = (128, 256, 128)       # "128, 256, 128. Only one value"
FCN_KERNELS = (8, 5, 3)             # "8, 5, 3 (W17, R19, aeon)"
FCN_EPOCHS = 2000                   # "2,000. Only one value"
FCN_BATCH = 16                      # "16 (R19, aeon)"
FCN_LEARNING_RATE = 1e-3            # "Adam 0.001. Only one value"
# Keras's Adam epsilon and Keras's plateau schedule, as f41 reads the same
# sources (ADAM_KERAS and KERAS_PLATEAU_50, f41_per_series_model_scores.py:361).
FCN_ADAM_EPS = 1e-7
FCN_PLATEAU = dict(kind='plateau', factor=0.5, patience=50, min_lr=1e-4,
                   threshold=1e-4, threshold_mode='abs')
# Keras's BatchNormalization defaults, which f41's `bn` copies.
FCN_BN_EPS = 1e-3
FCN_BN_MOMENTUM = 0.01


def _batch_norm(channels: int) -> nn.Module:
    """f41's `bn` with its Keras constants."""
    return nn.BatchNorm1d(channels, eps=FCN_BN_EPS, momentum=FCN_BN_MOMENTUM)


def _conv_block(in_channels: int, out_channels: int, kernel: int) -> nn.Module:
    """f41's `cbr`: convolution with 'same' padding, batch norm, ReLU."""
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel, padding='same',
                  dilation=1, bias=True),
        _batch_norm(out_channels), nn.ReLU())


class FCNNetwork(nn.Module):
    """f41's FCN class (f41_per_series_model_scores.py:611-619).

    Input is (batch, features, time steps). Three convolution blocks, the mean
    over time, one linear output.
    """

    def __init__(self, n_features: int, n_out: int,
                 filters: Sequence[int] = FCN_FILTERS,
                 kernels: Sequence[int] = FCN_KERNELS):
        super().__init__()
        filters = sequence_of_ints(filters, 'filters', 3)
        kernels = sequence_of_ints(kernels, 'kernel window lengths', 3)
        self.net = nn.Sequential(
            _conv_block(int(n_features), filters[0], kernels[0]),
            _conv_block(filters[0], filters[1], kernels[1]),
            _conv_block(filters[1], filters[2], kernels[2]))
        self.out = nn.Linear(filters[2], int(n_out))
        self._keras_initialisation()

    def _keras_initialisation(self) -> None:
        """Keras's defaults: Glorot-uniform weights, zero biases
        (f41_per_series_model_scores.py:822-827)."""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)) and m.weight.requires_grad:
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.out(self.net(x).mean(-1))


class _TSFCNBase(BaseEstimator):
    """What the FCN classifier and regressor share."""

    def __init__(self, filters=FCN_FILTERS, kernels=FCN_KERNELS,
                 epochs=FCN_EPOCHS, batch_size=FCN_BATCH,
                 learning_rate=FCN_LEARNING_RATE, adam_eps=FCN_ADAM_EPS,
                 random_state=SEED, device=None,
                 predict_batch_size=2048,
                 input_kind=INPUT_KIND_PER_SERIES):
        self.filters = filters
        self.kernels = kernels
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.adam_eps = adam_eps
        self.random_state = random_state
        self.device = device
        self.predict_batch_size = predict_batch_size
        self.input_kind = input_kind

    def _build(self, X, n_out: int):
        """The network for this X, with her kernel rule applied."""
        n_samples, n_steps, n_features = describe_input(X, type(self).__name__)
        rule = fit_kernel_windows(self.kernels, n_steps, layer_default=True)
        self.kernels_used_ = list(rule.kernels)
        self.kernel_rule_note_ = rule.note()
        torch.manual_seed(self.random_state)
        net = FCNNetwork(n_features, n_out, self.filters, rule.kernels)
        self.n_parameters_ = int(sum(p.numel() for p in net.parameters()))
        return net, n_samples

    def _device(self):
        return select_device() if self.device is None else self.device

    def _train(self, net, X, y_tensor, task_type: str):
        feed = WindowFeed(X, np.arange(len(y_tensor)), y_tensor, 'NFT')
        net, info = train_network(
            net, feed, None, task_type=task_type,
            optimizer=dict(name='adam', lr=self.learning_rate,
                           eps=self.adam_eps),
            schedule=FCN_PLATEAU, epochs=self.epochs,
            batch=self.batch_size, patience=None, select='train_loss',
            seed=self.random_state, device=self._device())
        info['kernels'] = self.kernels_used_
        if self.kernel_rule_note_:
            info['kernel_rule'] = self.kernel_rule_note_
        self.model_ = net
        self.training_info_ = info
        return self

    def _forward(self, X):
        n_samples = describe_input(X, type(self).__name__)[0]
        feed = WindowFeed(X, np.arange(n_samples), torch.zeros(n_samples),
                          'NFT')
        out = forward_in_batches(self.model_, feed, self._device(),
                                 batch_size=self.predict_batch_size)
        return check_finite(out.numpy(), type(self).__name__,
                            self.training_info_)

    def _refuse_sample_weight(self, sample_weight) -> None:
        if sample_weight is not None:
            raise ValueError(
                f'{type(self).__name__}.fit was given sample_weight; the '
                f'ported training loop does not weight a sample, so the '
                f'weights would be dropped silently')


class TSFCNClassifier(_TSFCNBase, ClassifierMixin):
    """FCN as a classifier: cross entropy on classes coded 0..K-1."""

    def fit(self, X, y, groups=None, sample_weight=None):
        self._refuse_sample_weight(sample_weight)
        self.coding_ = ClassCoding(y)
        self.classes_ = self.coding_.classes_
        net, _ = self._build(X, self.coding_.n_classes)
        y_tensor = torch.from_numpy(self.coding_.encode(y))
        return self._train(net, X, y_tensor, 'classification')

    def predict_proba(self, X):
        logits = torch.from_numpy(np.asarray(self._forward(X)))
        return torch.softmax(logits, 1).numpy()

    def predict(self, X):
        return self.coding_.decode(np.argmax(self.predict_proba(X), axis=1))


class TSFCNRegressor(_TSFCNBase, RegressorMixin):
    """FCN as a regressor: mean squared error on z-scored labels.

    No per-series dataset in her 00 list is a regression task, so this exists
    so the per-series pair has a regressor at all. The label handling is f41's
    for its regression networks: the labels z-scored with the training mean and
    SD, the prediction converted back
    (`f41_per_time_step_model_scores.py:1432-1433, 1500`).
    """

    def fit(self, X, y, groups=None, sample_weight=None):
        self._refuse_sample_weight(sample_weight)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.y_mean_ = float(y.mean())
        sd = float(y.std())
        self.y_sd_ = sd if np.isfinite(sd) and sd > 0 else 1.0
        net, _ = self._build(X, 1)
        y_tensor = torch.from_numpy(
            ((y - self.y_mean_) / self.y_sd_).astype(np.float32))
        return self._train(net, X, y_tensor, 'regression')

    def predict(self, X):
        out = np.asarray(self._forward(X), dtype=np.float64).reshape(-1)
        return out * self.y_sd_ + self.y_mean_
