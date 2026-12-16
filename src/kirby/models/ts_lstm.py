"""LSTM, one of the two placeholder per-time-step models.

Her placeholder pair for per-time-step input is LightGBM and LSTM (02 line
215). The network is Qlib's, copied from Qlib 0.9.7
`contrib/model/pytorch_lstm_ts.py` `LSTMModel`: a 2-layer LSTM over the window,
read at its last time step, then one linear output.

The settings are the first value of every row of her per-time-step table
(00 lines 402-412): hidden size 64, 2 layers, learning rate 1e-3, batch 800,
200 epochs stopping after 10 without gain. Qlib's own code gives the rest, as
f41 reads it (`f41_per_time_step_model_scores.py:611-623, 952-957`): dropout 0,
Adam epsilon 1e-8 with no weight decay, gradient values clipped at 3, the
incomplete last batch dropped, the epoch with the lowest validation loss kept.
The look-back window N is the brief's per-dataset number (section 3), not the
table's window row, and it belongs to the view the model is handed, not to the
model.

Where the validation split comes from: f41 uses each source's published
validation set, which never reaches KIRBy's folds. Her decision of 2026-12-14
on the splits inside training is "yes walk forward", so the early-stopping
holdout here is the last share of the ordered periods with the label-horizon
gap, through `_es_split.early_stopping_split` -- the same carve the vector DNN
takes on this kind of input. `groups` holds each sample's period, and
`label_horizon` is the dataset's label horizon in periods. The horizon has no
default: a per-time-step fit without one is an error, as that carve states.

The label handling for regression is f41's: the labels z-scored with the mean
and SD of the samples the network fits on, the prediction converted back
(`f41_per_time_step_model_scores.py:1432-1433, 1500`).

`LSTMNetwork` is a module-level class so it can be pickled, and its forward
squeezes the LAST axis only. f41's copy ends in a bare `.squeeze()`, which
turns a batch of one sample into a 0-D tensor and breaks a classifier's shape.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from .ts_common import (INPUT_KIND_PER_TIME_STEP, SEED, ClassCoding,
                        WindowFeed, check_finite, describe_input,
                        forward_in_batches, select_device, train_network,
                        validation_rows)

__all__ = ['LSTM_HIDDEN_SIZE', 'LSTM_LAYERS', 'LSTM_DROPOUT',
           'LSTM_LEARNING_RATE', 'LSTM_BATCH', 'LSTM_EPOCHS',
           'LSTM_PATIENCE', 'LSTM_GRADIENT_CLIP', 'LSTM_VALIDATION_SPLIT',
           'LSTMNetwork', 'TSLSTMClassifier', 'TSLSTMRegressor']

# Her per-time-step table's first value in each row (00 lines 402-412).
LSTM_HIDDEN_SIZE = 64          # "64 (Q)"
LSTM_LAYERS = 2                # "2 (Q, MS)"
LSTM_LEARNING_RATE = 1e-3      # "1e-3 (Q, MS, LC24 FI-2010)"
LSTM_BATCH = 800               # "800 (Q)"
LSTM_EPOCHS = 200              # "200, stop after 10 epochs without gain (Q)"
LSTM_PATIENCE = 10             # the same row
# Qlib's own code, through f41's LSTM row and `build_t_net`.
LSTM_DROPOUT = 0.0
LSTM_ADAM_EPS = 1e-8
LSTM_WEIGHT_DECAY = 0.0
LSTM_GRADIENT_CLIP = 3.0
LSTM_DROP_LAST = True
# The share of the ordered periods the early-stopping holdout takes. 0.2 is the
# share every torch model in this package carves (`_es_split`, which calls it
# test_size).
LSTM_VALIDATION_SPLIT = 0.2


class LSTMNetwork(nn.Module):
    """Qlib 0.9.7 `LSTMModel`, with the output layer sized by the task.

    Input is (batch, time steps, features), oldest step first, which is what a
    `kirby.timeseries.WindowedView` gathers with no transpose. The prediction
    is read from the last time step's hidden state.
    """

    def __init__(self, n_features: int, n_out: int = 1,
                 hidden_size: int = LSTM_HIDDEN_SIZE,
                 num_layers: int = LSTM_LAYERS,
                 dropout: float = LSTM_DROPOUT):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=int(n_features),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout),
        )
        self.fc_out = nn.Linear(int(hidden_size), int(n_out))
        self.d_feat = int(n_features)
        self.n_out = int(n_out)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc_out(out[:, -1, :])
        # f41 and Qlib end in `.squeeze()`. Squeezing the last axis only keeps
        # a batch of one sample 1-D for regression and (1, K) for classes.
        return out.squeeze(-1) if self.n_out == 1 else out


class _TSLSTMBase(BaseEstimator):
    """What the LSTM classifier and regressor share."""

    def __init__(self, hidden_size=LSTM_HIDDEN_SIZE, num_layers=LSTM_LAYERS,
                 dropout=LSTM_DROPOUT, learning_rate=LSTM_LEARNING_RATE,
                 epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH,
                 patience=LSTM_PATIENCE, gradient_clip=LSTM_GRADIENT_CLIP,
                 drop_last=LSTM_DROP_LAST,
                 validation_split=LSTM_VALIDATION_SPLIT,
                 random_state=SEED, device=None, predict_batch_size=2048,
                 input_kind=INPUT_KIND_PER_TIME_STEP, label_horizon=None):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.gradient_clip = gradient_clip
        self.drop_last = drop_last
        self.validation_split = validation_split
        self.random_state = random_state
        self.device = device
        self.predict_batch_size = predict_batch_size
        self.input_kind = input_kind
        self.label_horizon = label_horizon

    def _device(self):
        return select_device() if self.device is None else self.device

    def _build(self, X, n_out: int):
        n_samples, n_steps, n_features = describe_input(X, type(self).__name__)
        torch.manual_seed(self.random_state)
        net = LSTMNetwork(n_features, n_out, self.hidden_size,
                          self.num_layers, self.dropout)
        self.n_parameters_ = int(sum(p.numel() for p in net.parameters()))
        self.n_steps_ = n_steps
        return net, n_samples

    def _carve(self, n_samples: int, groups):
        """The early-stopping holdout: walk-forward on per-time-step input."""
        return validation_rows(n_samples, groups,
                               input_kind=self.input_kind,
                               label_horizon=self.label_horizon,
                               validation_split=self.validation_split,
                               who=type(self).__name__,
                               random_state=self.random_state)

    def _train(self, net, X, y_tensor, train_idx, holdout_idx,
               task_type: str):
        train_feed = WindowFeed(X, train_idx, y_tensor[torch.from_numpy(
            np.asarray(train_idx, dtype=np.int64))], 'NTF')
        holdout_feed = None
        if len(holdout_idx):
            holdout_feed = WindowFeed(X, holdout_idx, y_tensor[
                torch.from_numpy(np.asarray(holdout_idx, dtype=np.int64))],
                'NTF')
        net, info = train_network(
            net, train_feed, holdout_feed, task_type=task_type,
            optimizer=dict(name='adam', lr=self.learning_rate,
                           eps=LSTM_ADAM_EPS, wd=LSTM_WEIGHT_DECAY),
            schedule=None, epochs=self.epochs, batch=self.batch_size,
            patience=self.patience, select='val_loss',
            clip=self.gradient_clip, drop_last=self.drop_last,
            seed=self.random_state, device=self._device())
        self.model_ = net
        self.training_info_ = info
        return self

    def _forward(self, X):
        n_samples = describe_input(X, type(self).__name__)[0]
        feed = WindowFeed(X, np.arange(n_samples), torch.zeros(n_samples),
                          'NTF')
        out = forward_in_batches(self.model_, feed, self._device(),
                                 batch_size=self.predict_batch_size)
        return check_finite(out.numpy(), type(self).__name__,
                            self.training_info_)

    def _refuse_sample_weight(self, sample_weight) -> None:
        if sample_weight is not None:
            raise ValueError(
                f'{type(self).__name__}.fit was given sample_weight; Qlib\'s '
                f'LSTM fits with weights of 1 and the ported loop does not '
                f'weight a sample, so the weights would be dropped silently')


class TSLSTMClassifier(_TSLSTMBase, ClassifierMixin):
    """Qlib's LSTM as a classifier: cross entropy on classes coded 0..K-1.

    f41 replaces the one-number output layer with `nn.Linear(hidden, K)` for a
    classification panel (`f41_per_time_step_model_scores.py:987-990`); this
    builds the same layer from the class count.
    """

    def fit(self, X, y, groups=None, sample_weight=None):
        self._refuse_sample_weight(sample_weight)
        self.coding_ = ClassCoding(y)
        self.classes_ = self.coding_.classes_
        net, n_samples = self._build(X, self.coding_.n_classes)
        train_idx, holdout_idx = self._carve(n_samples, groups)
        y_tensor = torch.from_numpy(self.coding_.encode(y))
        return self._train(net, X, y_tensor, train_idx, holdout_idx,
                           'classification')

    def predict_proba(self, X):
        logits = torch.from_numpy(np.asarray(self._forward(X)))
        return torch.softmax(logits, 1).numpy()

    def predict(self, X):
        return self.coding_.decode(np.argmax(self.predict_proba(X), axis=1))


class TSLSTMRegressor(_TSLSTMBase, RegressorMixin):
    """Qlib's LSTM as a regressor: mean squared error on z-scored labels.

    The mean and SD are those of the samples the network fits on, the ones left
    after the early-stopping holdout is carved out, as f41 computes them from
    its training index alone.
    """

    def fit(self, X, y, groups=None, sample_weight=None):
        self._refuse_sample_weight(sample_weight)
        y = np.asarray(y, dtype=np.float64).ravel()
        net, n_samples = self._build(X, 1)
        if len(y) != n_samples:
            raise ValueError(f'{len(y)} labels for {n_samples} samples')
        train_idx, holdout_idx = self._carve(n_samples, groups)
        fitted_on = y[np.asarray(train_idx, dtype=np.int64)]
        self.y_mean_ = float(fitted_on.mean())
        sd = float(fitted_on.std())
        self.y_sd_ = sd if np.isfinite(sd) and sd > 0 else 1.0
        y_tensor = torch.from_numpy(
            ((y - self.y_mean_) / self.y_sd_).astype(np.float32))
        return self._train(net, X, y_tensor, train_idx, holdout_idx,
                           'regression')

    def predict(self, X):
        out = np.asarray(self._forward(X), dtype=np.float64).reshape(-1)
        return out * self.y_sd_ + self.y_mean_
