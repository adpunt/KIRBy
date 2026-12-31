"""Transfer the cited classifiers to 46 time steps and 24 Crop classes."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
from time import perf_counter

import numpy as np


DL_REVISION = 'e0233efd886df8c6ca18e6f1b545d15aaf423627'
INCEPTION_REVISION = '952d115e83fb3a66d75c5858c702f8dd5eeb18b7'
CF_REVISION = 'cf4d0e55ee11b7393ae3d317cdf5f22dcc51ba3e'
_BREIZH = '6de796ed36a457c8520322d6110b8f2862fd8c25'

# Table 1 and section 4.1 of BreizhCrops. Epochs here are the authors' values.
_SOURCES = {
    'breizh_tempcnn': ('TempCNN', 11, 2.38e-4, 5.18e-5,
                       dict(kernel_size=7, hidden_dims=128, dropout=0.18, sequencelength=46),
                       'bfbbf2151d8057374bad51d838cd08746a3a304bb4559f0cfce1b5bd85190a29'),
    'breizh_msresnet': ('MSResNet', 23, 6.27e-7, 4.75e-6, dict(hidden_dims=32),
                        'eab18995429b719d7daa97fad4a9d7e2cef84a942adae58fc6ce164b394daccd'),
    'breizh_inception': ('InceptionTime', 23, 8.96e-3, 2.22e-6, dict(num_layers=3, hidden_dims=128),
                         '80fb315917b7387ccaea2fa3f1bb15e71acae99a88e9a2a0f90fc2c52a4ac351'),
    'breizh_omniscalecnn': ('OmniScaleCNN', 19, 1.06e-3, 2.25e-7, dict(sequencelength=46),
                            '010123cb71acfae5b9436be8ac2b3de405a2c2e94c06a1f99b251400eb27f68c'),
    'breizh_lstm': ('LongShortTermMemory', 17, 9.88e-3, 5.26e-7,
                    dict(hidden_dims=128, num_layers=4, dropout=0.57, bidirectional=True),
                    '829d8b7b1dacbbeccaa34f7817c40674a9239b20d483ce877576dd266b7a376e'),
    'breizh_starrnn': ('StarRNN', 17, 8.96e-3, 2.22e-6,
                       dict(num_layers=3, hidden_dims=128, bidirectional=False,
                            use_layernorm=True, use_batchnorm=False, dropout=0.5),
                       '46da6b97fc01260cc13cfb0dfc00f0d11ad868087b0b748089124761dd52734e'),
    'breizh_transformer': ('TransformerModel', 26, 1.31e-3, 5.52e-8,
                           dict(d_model=64, n_head=1, n_layers=3, d_inner=128,
                                activation='relu', dropout=0.4),
                           '4de549967f4a6a6a37bd89823eae1af51144e219fdbcc0a2687df8860f9f3493'),
}
SETTINGS = {
    name: dict(revision=_BREIZH, file=filename, sha256=digest, epochs=epochs, batch_size=1024,
               optimizer='adam', learning_rate=lr, weight_decay=wd, network=network,
               selection='final')
    for name, (filename, epochs, lr, wd, network, digest) in _SOURCES.items()
}
SETTINGS.update({
    'encoder': dict(revision=DL_REVISION, filters=[128, 256, 512], kernels=[5, 11, 21],
                    dropout=0.2, batch_size=12, epochs=100, learning_rate=1e-5, selection='loss'),
    'dl_cnn': dict(revision=DL_REVISION, filters=[6, 12], kernel=7, batch_size=16,
                   epochs=2000, learning_rate=0.001, selection='loss'),
    'dl_mcdcnn': dict(revision=DL_REVISION, filters=[8, 8], kernel=5, dense=732,
                      validation_fraction=0.33, learning_rate=0.01, decay=0.0005, momentum=0.9,
                      batch_size=16, epochs=120, selection='val_loss'),
    'dl_mlp': dict(revision=DL_REVISION, dropout=[0.1, 0.2, 0.2, 0.3], layers=[500, 500, 500],
                   learning_rate=1.0, batch_size=16, epochs=5000, selection='loss'),
    'dl_fcn': dict(revision=DL_REVISION, filters=[128, 256, 128], kernels=[8, 5, 3],
                   learning_rate=0.001, batch_size=16, epochs=2000, selection='loss'),
    'dl_resnet': dict(revision=DL_REVISION, filters=[64, 128, 128], kernels=[8, 5, 3],
                      learning_rate=0.001, batch_size=64, epochs=1500, selection='loss'),
    'dl_tlenet': dict(revision=DL_REVISION, filters=[5, 20], kernel=5, dense=500,
                      slice_ratio=0.9, warping_ratios=[1], learning_rate=0.01, decay=0.005,
                      batch_size=256, epochs=1000, selection='loss'),
    'tempcnn': dict(revision='d081da2f6eef19f36b5517549eab3bbbedd18598',
                    filters=[64, 64, 64], kernel=5, dense=256, dropout=0.5, l2=1e-6,
                    learning_rate=0.001, epsilon=1e-8, validation_fraction=0.05,
                    patience=0, batch_size=32, epochs=20, selection='val_loss'),
})

# The two original Keras releases supplied separate scores for Crop. Preserve
# their architectures and training rules separately from F41 and Bake off.
_INCEPTION = dict(filters=32, kernels=[40, 20, 10], bottleneck=32, depth=6,
                  batch_size=64, epochs=1500, learning_rate=0.001, selection='loss',
                  patience=50, factor=0.5, min_lr=0.0001,
                  member_seeds='seed_plus_index_mod_2_to_32', reduction='mean_probability')
SETTINGS.update({
    'keras_inception': dict(_INCEPTION, revision=INCEPTION_REVISION, members=1),
    'keras_inceptiontime': dict(_INCEPTION, revision=INCEPTION_REVISION, members=5),
    'cf_h_inceptiontime': dict(_INCEPTION, revision=CF_REVISION, members=5,
                               filter_lengths=[2, 4, 8, 16, 32, 64], scaling='per_series_sd'),
})


def standardize_series(a, *, revision=CF_REVISION):
    """Match the reduction order of the respective TSV readers."""
    if revision not in (DL_REVISION, CF_REVISION):
        raise ValueError('Expected the dl-4-tsc or CF-4-TSC release')
    # The homogeneous pandas frame in dl-4-tsc stores consecutive samples
    # together. CF-4-TSC loads each sequence contiguously with NumPy.
    a = np.asarray(a, dtype=np.float64, order='F' if revision == DL_REVISION else 'C')
    std = a.std(axis=1, keepdims=True)
    # A constant decimal can have nonzero floating-point SD after summation.
    return np.divide(a - a.mean(axis=1, keepdims=True), std, out=np.zeros_like(a),
                     where=(np.ptp(a, axis=1, keepdims=True) > 0) & (std > 0))


def validation(y, fraction, seed, groups):
    from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

    cls = GroupShuffleSplit if groups is not None else ShuffleSplit
    return next(cls(n_splits=1, test_size=fraction, random_state=seed).split(y, y, groups))


def breizh_path(filename):
    if not os.environ.get('KIRBY_CROP_BREIZHCROPS'):
        raise ValueError('Supply KIRBY_CROP_BREIZHCROPS for the BreizhCrops model sources')
    base = Path(os.environ['KIRBY_CROP_BREIZHCROPS'])
    path = base / 'breizhcrops' / 'models' / (filename + '.py')
    if not path.exists():
        path = base / f'breizhcrops_models_{filename}.py'
    return path


def _breizh_model(name, s, channels, device):
    """Load only the checked authors' files, without importing the imagery dataset."""
    import torch

    filename = s['file']
    path = breizh_path(filename)
    if hashlib.sha256(path.read_bytes()).hexdigest() != s['sha256']:
        raise ValueError('BreizhCrops classifier differs from ' + _BREIZH)
    spec = importlib.util.spec_from_file_location('breizh_' + filename, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, 'LSTM' if name == 'breizh_lstm' else filename)
    args = dict(s['network'])
    if name in ('breizh_starrnn', 'breizh_inception'):
        args['device'] = device
    model = cls(input_dim=channels, num_classes=24, **args)
    if name == 'breizh_inception':
        # The source stores layers in Python lists. Register the layers so
        # eval() freezes batch statistics and the optimizer sees the weights.
        model.inception_modules_list = torch.nn.ModuleList(model.inception_modules_list)
        model.shortcut_layer_list = torch.nn.ModuleList(model.shortcut_layer_list)
        for layer in model.inception_modules_list:
            layer.convolutions = torch.nn.ModuleList(layer.convolutions)
    return model.to(device)


def _breizh(name, s, x, y, z, seed, epochs):
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    model = _breizh_model(name, s, x.shape[-1], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=s['learning_rate'], weight_decay=s['weight_decay'])
    samples = torch.utils.data.TensorDataset(torch.as_tensor(x, dtype=torch.float32),
                                           torch.as_tensor(y, dtype=torch.long))
    loader = torch.utils.data.DataLoader(samples, batch_size=s['batch_size'], shuffle=True)
    start = perf_counter()
    model.train()
    for _ in range(epochs):
        for values, labels in loader:
            optimizer.zero_grad()
            pred = model(values.to(device)).reshape(len(values), 24)
            loss = torch.nn.functional.cross_entropy(pred, labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError(f'{name} returned nonfinite training loss')
            loss.backward()
            optimizer.step()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    ready = perf_counter()
    model.eval()
    with torch.no_grad():
        predictions = []
        for i in range(0, len(z), s['batch_size']):
            query = torch.as_tensor(z[i:i+s['batch_size']], device=device, dtype=torch.float32)
            predictions.append(model(query).reshape(len(query), 24).exp().cpu().numpy())
    return np.concatenate(predictions), dict(fit_seconds=ready-start, predict_seconds=perf_counter()-ready,
                                             epochs_run=epochs, device=str(device))


def _fixed_filters(lengths):
    """Increasing, decreasing and peak filters in CF-4-TSC order."""
    for sign in (-1, 1):
        for size in lengths:
            yield np.tile([sign, -sign], size // 2)
    for size in lengths[1:]:
        rising = np.linspace(0, 1, size // 4 + 1)[1:] ** 2
        profile = np.r_[rising, rising[::-1]]
        yield np.r_[-profile, 2 * profile, -profile]


def _inception(k, a, s):
    layers = k.layers

    def convolution(x, width, length):
        return layers.Conv1D(width, length, padding='same', use_bias=False)(x)

    residual = a
    for i in range(s['depth']):
        inputs = convolution(a, s['bottleneck'], 1) if a.shape[-1] > 1 else a
        branches = [convolution(inputs, s['filters'], size) for size in s['kernels']]
        maximum = layers.MaxPooling1D(3, strides=1, padding='same')(a)
        branches.append(convolution(maximum, s['filters'], 1))
        if i == 0 and 'filter_lengths' in s:
            fixed = []
            for weights in _fixed_filters(s['filter_lengths']):
                kernel = np.repeat(weights[:, None, None], int(a.shape[-1]), axis=1)
                fixed.append(layers.Conv1D(1, len(weights), padding='same', use_bias=False,
                                           kernel_initializer=k.initializers.Constant(kernel),
                                           trainable=False)(a))
            branches.append(layers.ReLU()(layers.Concatenate()(fixed)))
        a = layers.ReLU()(layers.BatchNormalization()(layers.Concatenate()(branches)))
        if i % 3 == 2:
            shortcut = layers.BatchNormalization()(convolution(residual, int(a.shape[-1]), 1))
            residual = a = layers.ReLU()(layers.Add()([shortcut, a]))
    return layers.GlobalAveragePooling1D()(a)


def _keras_model(name, s, shape):
    import tensorflow as tf

    k = tf.keras
    layers = k.layers
    inp = k.Input(shape=shape)
    a = inp
    lr = s['learning_rate']
    if 'decay' in s:
        lr = k.optimizers.schedules.InverseTimeDecay(lr, decay_steps=1, decay_rate=s['decay'])
    opt = k.optimizers.Adam(learning_rate=lr, epsilon=s.get('epsilon', 1e-7))
    loss = 'categorical_crossentropy'
    regularizer = None
    if name in ('keras_inception', 'keras_inceptiontime', 'cf_h_inceptiontime'):
        a = _inception(k, a, s)
    elif name == 'encoder':
        for i, (width, kernel) in enumerate(zip(s['filters'], s['kernels'])):
            a = layers.Conv1D(width, kernel, padding='same')(a)
            # One group per channel gives instance normalisation over time.
            a = layers.GroupNormalization(groups=width)(a)
            a = layers.PReLU(shared_axes=[1])(a)
            a = layers.Dropout(s['dropout'])(a)
            if i < 2:
                a = layers.MaxPooling1D(2)(a)
        a = layers.Multiply()([a[:, :, :256], layers.Softmax()(a[:, :, 256:])])
        a = layers.Dense(256, activation='sigmoid')(a)
        a = layers.GroupNormalization(groups=256)(a)
        a = layers.Flatten()(a)
    elif name == 'tempcnn':
        regularizer = k.regularizers.L2(s['l2'])
        params = dict(kernel_initializer='he_normal', kernel_regularizer=regularizer)
        for width in s['filters']:
            a = layers.Conv1D(width, s['kernel'], padding='same', **params)(a)
            a = layers.Dropout(s['dropout'])(layers.ReLU()(layers.BatchNormalization()(a)))
        a = layers.Dense(s['dense'], **params)(layers.Flatten()(a))
        a = layers.Dropout(s['dropout'])(layers.ReLU()(layers.BatchNormalization()(a)))
    elif name == 'dl_mlp':
        opt = k.optimizers.Adadelta(learning_rate=lr)
        a = layers.Flatten()(a)
        for width, rate in zip(s['layers'], s['dropout']):
            a = layers.Dense(width, activation='relu')(layers.Dropout(rate)(a))
        a = layers.Dropout(s['dropout'][-1])(a)
    elif name == 'dl_mcdcnn':
        opt = k.optimizers.SGD(learning_rate=lr, momentum=s['momentum'])
        parts = []
        for channel in range(shape[-1]):
            part = inp[:, :, channel:channel+1]
            for width in s['filters']:
                part = layers.Conv1D(width, s['kernel'], padding='same', activation='relu')(part)
                part = layers.MaxPooling1D(2)(part)
            parts.append(layers.Flatten()(part))
        a = parts[0] if len(parts) == 1 else layers.Concatenate()(parts)
        a = layers.Dense(s['dense'], activation='relu')(a)
    elif name == 'dl_cnn':
        loss = 'mean_squared_error'
        for width in s['filters']:
            a = layers.Conv1D(width, s['kernel'], padding='same', activation='sigmoid')(a)
            a = layers.AveragePooling1D(3)(a)
        a = layers.Flatten()(a)
    elif name == 'dl_tlenet':
        for width, stride in zip(s['filters'], (2, 4)):
            a = layers.Conv1D(width, s['kernel'], padding='same', activation='relu')(a)
            a = layers.MaxPooling1D(stride)(a)
        a = layers.Dense(s['dense'], activation='relu')(layers.Flatten()(a))
    elif name == 'dl_fcn':
        for width, kernel in zip(s['filters'], s['kernels']):
            a = layers.Conv1D(width, kernel, padding='same')(a)
            a = layers.ReLU()(layers.BatchNormalization()(a))
        a = layers.GlobalAveragePooling1D()(a)
    elif name == 'dl_resnet':
        for i, width in enumerate(s['filters']):
            previous = a
            for j, kernel in enumerate(s['kernels']):
                a = layers.BatchNormalization()(layers.Conv1D(width, kernel, padding='same')(a))
                if j < 2:
                    a = layers.ReLU()(a)
            if i < 2:
                previous = layers.Conv1D(width, 1, padding='same')(previous)
            a = layers.ReLU()(layers.Add()([a, layers.BatchNormalization()(previous)]))
        a = layers.GlobalAveragePooling1D()(a)
    else:
        raise ValueError(f'Unsupported Crop classifier {name}')
    out = layers.Dense(24, activation='sigmoid' if name == 'dl_cnn' else 'softmax',
                       kernel_regularizer=regularizer)(a)
    model = k.Model(inp, out)
    model.compile(optimizer=opt, loss=loss)
    return model


def _slices(x, length):
    windows = np.lib.stride_tricks.sliding_window_view(x, length, axis=1)
    return windows.transpose(0, 1, 3, 2).reshape(-1, length, x.shape[-1])


def _keras(name, s, x, y, z, seed, groups, epochs, *, extract=None):
    import tensorflow as tf

    k = tf.keras
    k.backend.clear_session()
    k.utils.set_random_seed(seed)
    val = None
    batch = s['batch_size']
    if name in ('dl_resnet', 'dl_fcn', 'dl_mlp', 'cf_h_inceptiontime'):
        batch = min(len(x) // 10, batch)
    if 'validation_fraction' in s:
        tr, va = validation(y, s['validation_fraction'], seed, groups)
        val = x[va], k.utils.to_categorical(y[va], num_classes=24)
        x, y = x[tr], y[tr]
    if name == 'dl_tlenet':
        length = int(s['slice_ratio'] * x.shape[1])
        per_sample = x.shape[1] - length + 1
        x, z, y = _slices(x, length), _slices(z, length), np.repeat(y, per_sample)
    model = _keras_model(name, s, x.shape[1:])
    if extract is not None:
        extract.before_training(model)

    class MinimumLoss(k.callbacks.Callback):
        best = np.inf

        def on_epoch_end(self, epoch, logs=None):
            loss = logs[s['selection']]
            if not np.isfinite(loss):
                raise ValueError(f'{name} returned nonfinite loss')
            if loss < self.best:
                self.best, self.epoch = loss, epoch
                self.weights = self.model.get_weights()

    chosen = MinimumLoss()
    callbacks = [chosen]
    if 'members' in s:
        callbacks.append(k.callbacks.ReduceLROnPlateau(
            monitor='loss', patience=s['patience'], factor=s['factor'], min_lr=s['min_lr']))
    if name in ('dl_resnet', 'dl_fcn', 'dl_mlp'):
        patience, minimum = (200, 0.1) if name == 'dl_mlp' else (50, 0.0001)
        callbacks.append(k.callbacks.ReduceLROnPlateau(monitor='loss', patience=patience,
                                                       factor=0.5, min_lr=minimum))
    if name == 'tempcnn':
        callbacks.append(k.callbacks.EarlyStopping(monitor='val_loss', patience=s['patience']))
    start = perf_counter()
    hist = model.fit(x, k.utils.to_categorical(y, num_classes=24), validation_data=val,
                     batch_size=batch, epochs=epochs, verbose=0, callbacks=callbacks)
    model.set_weights(chosen.weights)
    ready = perf_counter()
    if extract is not None:
        return extract.after_training(model, z), dict(
            devices=sorted({weight.handle.device for weight in model.trainable_weights}),
            epochs_run=len(hist.epoch), selected_epoch=chosen.epoch + 1,
            validation_samples=0 if val is None else len(val[0]))
    predictions, devices = [], set()
    for i in range(0, len(z), batch):
        tensor = model(z[i:i+batch], training=False)
        devices.add(tensor.device)
        predictions.append(tensor.numpy())
    p = np.concatenate(predictions)
    if not np.isfinite(p).all():
        raise ValueError(f'{name} returned nonfinite predictions')
    if name == 'dl_tlenet':
        votes = np.eye(24)[p.argmax(1)].reshape(-1, per_sample, 24)
        p = votes.mean(1)
    return p, dict(fit_seconds=ready-start, predict_seconds=perf_counter()-ready,
                   device=sorted({weight.handle.device for weight in model.trainable_weights}),
                   prediction_devices=sorted(devices),
                   epochs_run=len(hist.epoch), selected_epoch=chosen.epoch + 1,
                   validation_samples=0 if val is None else len(val[0]))


def predict(name, settings, x, y, z, seed, groups, *, epochs):
    from .crop_models import _from_probabilities
    if name in _SOURCES:
        p, info = _breizh(name, settings, x, y, z, seed, epochs)
    elif 'members' in settings:
        p, members = np.zeros((len(z), 24)), []
        for i in range(settings['members']):
            member_seed = (seed + i) % 2**32
            part, details = _keras(name, settings, x, y, z, member_seed, groups, epochs)
            p += part
            members.append(dict(details, seed=member_seed))
        p /= len(members)
        info = dict(members=members, epochs_run=epochs,
                    fit_seconds=sum(m['fit_seconds'] for m in members),
                    predict_seconds=sum(m['predict_seconds'] for m in members),
                    device=sorted({d for m in members for d in m['device']}),
                    prediction_devices=sorted({d for m in members for d in m['prediction_devices']}))
    else:
        p, info = _keras(name, settings, x, y, z, seed, groups, epochs)
    if name == 'dl_cnn':
        # The source uses independent sigmoid outputs and predicts by argmax.
        if p.shape != (len(z), 24) or not np.isfinite(p).all():
            raise ValueError('Expected one finite sigmoid output per Crop class')
        return p.argmax(1), dict(info, prediction_rule='sigmoid_argmax')
    return _from_probabilities(p, np.arange(24), len(z), info)
