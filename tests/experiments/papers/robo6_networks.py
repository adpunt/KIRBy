"""RoBo6 network candidates. Planning and validation do not require PyTorch.

The loader supplies a complete view in samples × time steps × features order.
The five comparison networks never scale, fold or truncate a second time.
See PAPER2_DATASETS/robo6_networks.md for sources and differences.
"""
import math
import time
from contextlib import nullcontext


# (time steps, features) after the source transforms, in class comparison order.
SOURCE_SHAPES = {
    'astroconformer': (10_000, 1),
    'resnet20': (10_000, 1),
    'yao': (200, 1),
    'furfaro': (500, 1),
    'allworth': (1_200, 2),
}
NETWORKS = (*SOURCE_SHAPES, 'tsaprailis_cnn', 'tsaprailis_lstm', 'furfaro_dense')
_ENCODER_KEYS = ['encoder_epochs', 'encoder_batch', 'encoder_learning_rate']
OPEN_REQUIRED = {
    'trummer_cnn': ['padding', 'max_width', 'learning_rate', 'epochs', 'batch'],
    'tsaprailis_attention': ['width', 'heads', 'feedforward', 'hidden', 'dropout'],
    'qashoa_lstm': ['learning_rate'],
    'kerr_cnn': _ENCODER_KEYS,
    'kerr_lstm': [*_ENCODER_KEYS, 'recurrent_widths'],
}
OPEN_NETWORKS = tuple(OPEN_REQUIRED)


def _positive(value):
    return type(value) is int and value > 0


def _dropout(value):
    return type(value) in (int, float) and 0 <= value < 1


def _rate_valid(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _check_transfer(name, params):
    if set(params) != set(OPEN_REQUIRED[name]):
        raise ValueError(f'Supply {OPEN_REQUIRED[name]} for {name}')
    if name == 'trummer_cnn':
        if (params['padding'] not in ('same', 'valid') or not _rate_valid(params['learning_rate'])
                or not all(_positive(params[k]) for k in ('max_width', 'epochs', 'batch'))):
            raise ValueError('Supply padding, max_width, learning_rate, epochs and batch for Trummer')
    elif name == 'tsaprailis_attention':
        if (not all(_positive(params[k]) for k in ('width', 'heads', 'feedforward'))
                or params['width'] % params['heads']
                or not _dropout(params['dropout'])
                or not isinstance(params['hidden'], list) or len(params['hidden']) != 2
                or not all(_positive(n) for n in params['hidden'])):
            raise ValueError('Supply width divisible by heads, feedforward, two hidden widths and dropout')
    elif name == 'qashoa_lstm':
        if not _rate_valid(params['learning_rate']):
            raise ValueError('Supply a positive learning_rate for Qashoa')
    else:
        if (not _positive(params['encoder_epochs']) or not _positive(params['encoder_batch'])
                or not _rate_valid(params['encoder_learning_rate'])):
            raise ValueError('Supply positive encoder_epochs, encoder_batch and encoder_learning_rate')
        if name == 'kerr_lstm':
            widths = params['recurrent_widths']
            if not isinstance(widths, list) or len(widths) != 2 or not all(map(_positive, widths)):
                raise ValueError('Supply two positive recurrent widths for Kerr')


def network_settings(name, *, variant='code', **architecture):
    """Return an explicit candidate for enumeration. A fit always needs its full settings."""
    if name not in NETWORKS + OPEN_NETWORKS:
        raise ValueError(f'Unknown RoBo6 network {name!r}')
    if variant != 'code' and not (variant == 'paper' and name in ('furfaro', 'astroconformer')):
        raise ValueError(f'No separate {variant!r} candidate for {name}')
    if name in OPEN_REQUIRED:
        _check_transfer(name, architecture)
    elif architecture:
        raise ValueError(f'Unexpected architecture for {name}')

    # RoBo6_Model_Comparison/configs.py and lightning_module.py. The four CNNs
    # have 702-sample test scores. The benchmark emulates two processes.
    astro = name == 'astroconformer'
    cfg = dict(variant=variant if name in SOURCE_SHAPES else 'transfer',
               epochs=50, batch=32, shuffle=True, loss='cross_entropy',
               early_stopping=False, optimizer='adam', learning_rate=0.001,
               eps=1e-8, weight_decay=0.0, schedule=None, devices=1,
               processes=2 if name in SOURCE_SHAPES and not astro else 1,
               precision=16 if astro else 32)
    if astro:
        # Table 4 requires a schedule. Keeping the fork's schedule with the
        # paper's Adam rate is a proposal. The fork itself uses AdamW.
        cfg['schedule'] = dict(total_steps=20_000, cycles=3, warmup_ratio=0.1,
                               lower_bound=0.01, before_update=True, after_epoch=True)
        if variant == 'code':
            cfg.update(optimizer='adamw', learning_rate=0.002, eps=1e-5, weight_decay=1e-4)
    elif name == 'allworth':
        cfg['batch'] = 256
    elif name == 'furfaro' and variant == 'code':
        cfg['batch'] = 128
    elif name == 'qashoa_lstm':
        cfg.update(batch=50, epochs=220)  # Qashoa thesis §2.1.5
    elif name in ('tsaprailis_cnn', 'tsaprailis_lstm'):
        cfg['dropout'] = 0.2  # Proposed transfer from Furfaro.
    cfg.update(architecture)
    return cfg


def _reference(name, settings):
    architecture = {k: settings[k] for k in OPEN_REQUIRED.get(name, ()) if k in settings}
    variant = settings.get('variant') if name in SOURCE_SHAPES else 'code'
    return network_settings(name, variant=variant, **architecture)


def _same(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            _same(actual[k], v) for k, v in expected.items())
    return actual == expected


def validate_settings(name, settings):
    """Refuse missing, ignored and incompatible settings before allocating a fit."""
    if not isinstance(settings, dict):
        raise ValueError('Expected explicit RoBo6 network settings')
    reference = _reference(name, settings)
    if reference.keys() != settings.keys():
        raise ValueError(f'Expected {sorted(reference)} for {name}')
    for k, v in reference.items():
        if k in ('batch', 'epochs'):
            valid = _positive(settings[k])
        elif k == 'processes':
            valid = _positive(settings[k]) and settings[k] in (1, v)
        elif k == 'precision':
            valid = type(settings[k]) is int and settings[k] in (32, v)
        elif k == 'dropout':
            valid = _dropout(settings[k])
        else:
            valid = _same(settings[k], v)
        if not valid:
            raise ValueError(f'Unsupported {name} setting {k}={settings[k]!r}')


def incompatible(name, steps, features, settings, *, samples=None):
    """Return a reason for rejecting a view, or None for a compatible shape."""
    validate_settings(name, settings)
    if features is not None and not _positive(features):
        return 'Expected at least one feature'
    if name == 'trummer_cnn':
        length = steps if steps is not None else features
        if length is None:
            return None  # Recheck after a training-dependent vector width is known.
        batch = settings['batch']
        singleton = batch == 1 or (samples is not None and samples % batch == 1)
        for layer in range(3):
            if settings['padding'] == 'valid':
                length -= 63
            if length <= 0:
                return 'Trummer requires three complete length-64 convolutions'
            if layer == 2 and singleton and length == 1:
                return 'Trummer BatchNorm would receive one training value per feature'
            length = math.ceil(length / settings['max_width'])
        return None
    if steps is None:
        return None if name == 'furfaro_dense' else f'{name} needs a sequence'
    if not _positive(steps):
        return 'Expected a positive sequence length'
    if name == 'astroconformer' and steps % 20:
        return 'Astroconformer needs complete patches of 20 steps'
    if name == 'tsaprailis_cnn' and steps < 8:
        return 'Three stride-2 reductions need at least eight steps'
    if name.startswith('kerr_') and (steps, features) != (10_000, 2):
        return 'Kerr requires the 10,000-step minmax magnitude and observed indicator'
    return None


def build_network(name, steps, features, **architecture):
    """Build a six-output model, including adapted first layers for selected features."""
    if name in ('tsaprailis_cnn', 'tsaprailis_lstm'):
        if set(architecture) != {'dropout'}:
            raise ValueError('Supply dropout for the Tsaprailis transfer')
        settings = dict(network_settings(name), **architecture)
    else:
        settings = network_settings(name, **architecture)
    reason = incompatible(name, steps, features, settings)
    if reason or features is None:
        raise ValueError(reason or 'Supply the feature count')
    from .robo6_torch import create
    return create(name, steps, features, architecture)


def _rate(settings, step):
    """Evaluate the fork's LambdaLR at a scheduler index, including index zero."""
    rate, cycle = settings['learning_rate'], settings['schedule']
    if cycle is None:
        return rate
    period = cycle['total_steps'] // cycle['cycles']
    index, offset = divmod(step, period)
    fraction, warmup = offset / period, cycle['warmup_ratio']
    factor = 0.5 ** index
    if fraction <= warmup:
        factor = factor * fraction / warmup
    else:
        factor *= 1 - (fraction - warmup) / (1 - warmup)
    return rate * max(cycle['lower_bound'], factor)


def _device(device, precision, seed):
    import torch
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Supply a 32-bit unsigned seed')
    target = torch.device(device)
    if target.type not in ('cuda', 'cpu') or (target.type != 'cuda' and precision != 32):
        raise ValueError('Use CUDA for 16-bit training or explicitly request 32-bit CPU')
    if target.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    return target


def _sync(target):
    import torch
    if target.type == 'cuda':
        torch.cuda.synchronize(target)


def state_digest(model):
    """Identify fitted weights and buffers, independent of device or save format."""
    from hashlib import sha256
    import json
    digest = sha256()
    for key, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().numpy()
        digest.update(json.dumps([key, array.dtype.str, array.shape]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _inputs(x):
    import numpy as np
    import torch
    if isinstance(x, np.ndarray) and any(stride < 0 for stride in x.strides):
        x = np.ascontiguousarray(x)
    result = torch.as_tensor(x, dtype=torch.float32, device='cpu')
    if (result.ndim not in (2, 3) or min(result.shape) < 1
            or not all(torch.isfinite(part).all() for part in result.split(32))):
        raise ValueError('Expected nonempty finite samples with aligned features')
    return result


def _batch_order(n, batch, processes, generator):
    """Use alternating samples from one permutation, as in the benchmark."""
    import torch
    order = torch.randperm(n, generator=generator)
    # DistributedSampler pads an odd training split with its first shuffled sample.
    if n % processes:
        order = torch.cat((order, order[:processes - n % processes]))
    yield from order.reshape(-1, processes).split(batch)


def _attention_check(name, device, details, phase, first):
    if name == 'tsaprailis_attention' and device.type == 'cuda' and first:
        from .robo6_models import check_fused
        return check_fused(details, phase)
    return nullcontext()


def _check_minmax(x):
    magnitude, observed = x.unbind(-1)
    if (not ((observed == 0) | (observed == 1)).all() or not observed.any(1).all()
            or (magnitude < 0).any() or (magnitude > observed).any()):
        raise ValueError('Expected scaled magnitude in [0, 1] with a matching observation mask')


def _train_encoder(encoder, x, mask, settings, target, generator):
    """Fit one reconstruction model within the training split."""
    import torch
    _sync(target)
    start = time.monotonic()
    opt = torch.optim.Adam(encoder.parameters(), lr=settings['learning_rate'])
    for _ in range(settings['epochs']):
        for ids in torch.randperm(len(x), generator=generator).split(settings['batch']):
            batch, observed = x[ids].to(target), mask[ids].to(target)
            opt.zero_grad(set_to_none=True)
            reconstruction = encoder(batch)
            loss = torch.nn.functional.mse_loss(reconstruction[observed], batch[..., 0][observed])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite reconstruction loss')
            loss.backward()
            opt.step()
    encoder.requires_grad_(False).eval()
    _sync(target)
    return time.monotonic() - start


def train_network(name, x_train, y_train, *, settings, seed, device):
    """Fit only on training data. No validation or test samples choose weights."""
    import numpy as np
    import torch
    from torch import nn
    validate_settings(name, settings)
    target = _device(device, settings['precision'], seed)
    x = _inputs(x_train)
    y = np.asarray(y_train)
    if (y.shape != (len(x),) or y.dtype.kind not in 'iu'
            or y.min() < 0 or y.max() >= 6):
        raise ValueError('Expected one integer class in [0, 5] per training sample')
    y = torch.as_tensor(np.ascontiguousarray(y, dtype=np.int64))
    steps = x.shape[1] if x.ndim == 3 else None
    features = x.shape[-1]
    reason = incompatible(name, steps, features, settings, samples=len(x))
    if reason:
        raise ValueError(reason)
    batch, processes = settings['batch'], settings['processes']
    per_process = math.ceil(len(x) / processes)
    if (name == 'allworth' or name.startswith('tsaprailis_')
            or (name == 'astroconformer' and steps == 20)
            or (name == 'resnet20' and steps <= 4)):
        if batch == 1 or per_process % batch == 1:
            raise ValueError('BatchNorm would receive one training value per feature')
    architecture = {k: settings[k] for k in OPEN_REQUIRED.get(name, ())}
    if name in ('tsaprailis_cnn', 'tsaprailis_lstm'):
        architecture['dropout'] = settings['dropout']
    reference = _reference(name, settings)
    details = dict(variant=settings['variant'], optimizer=settings['optimizer'],
                   base_learning_rate=settings['learning_rate'], epochs=settings['epochs'],
                   batch_per_process=batch, seed=seed, device=str(target),
                   training_samples=len(x), processes=processes,
                   devices=1, precision=settings['precision'], input_shape=list(x.shape[1:]),
                   emulated_processes=processes, repeated_samples_per_epoch=(
                       processes * per_process - len(x)),
                   changes_from_candidate={k: v for k, v in settings.items() if v != reference[k]},
                   learning_rates=[])
    if name in SOURCE_SHAPES:
        source = network_settings(name)
        details.update(source_shape=list(SOURCE_SHAPES[name]),
                       source_seed=None, validation_samples=0,
                       changes_from_code_candidate={k: v for k, v in settings.items()
                                                    if v != source[k]})
    use_amp = settings['precision'] == 16
    _sync(target)
    start = time.monotonic()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = build_network(name, steps, features, **architecture).to(target).train()
    if name.startswith('kerr_'):
        _check_minmax(x)
        encoder_settings = {k.removeprefix('encoder_'): settings[k] for k in _ENCODER_KEYS}
        details['encoder_fit_seconds'] = _train_encoder(
            model.autoencoder, x, x[..., 1].bool(), encoder_settings, target, generator)
        details['encoder_state_sha256'] = state_digest(model.autoencoder)
    optimizer_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[settings['optimizer']]
    parameters = (parameter for parameter in model.parameters() if parameter.requires_grad)
    optimizer = optimizer_cls(parameters, lr=_rate(settings, 0), eps=settings['eps'],
                              weight_decay=settings['weight_decay'])
    optimizer_steps = 0

    def count_step(*_):
        nonlocal optimizer_steps
        optimizer_steps += 1

    optimizer.register_step_post_hook(count_step)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm1d)]
    criterion = nn.CrossEntropyLoss()
    schedule_step = batches = 0
    for _ in range(settings['epochs']):
        first_rate = None
        for indices in _batch_order(len(x), batch, processes, generator):
            optimizer.zero_grad(set_to_none=True)
            for rank, ids in enumerate(indices.unbind(1)):
                # Keep the first process's running statistics. Each process still
                # normalises its own samples before contributing a gradient.
                if rank:
                    for norm in norms:
                        norm.track_running_stats = False
                with (_attention_check(name, target, details, 'training', batches == 0),
                      torch.autocast('cuda', dtype=torch.float16, enabled=use_amp)):
                    logits = model(x[ids].to(target))
                    loss = criterion(logits, y[ids].to(target)) / processes
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                scaler.scale(loss).backward()
                if rank:
                    for norm in norms:
                        norm.track_running_stats = True
            # LightningModule.training_step advances the schedule before AdamW.
            if settings['schedule']:
                schedule_step += 1
            rate = _rate(settings, schedule_step)
            if first_rate is None:
                first_rate = rate
            for group in optimizer.param_groups:
                group['lr'] = rate
            scaler.step(optimizer)
            scaler.update()
            batches += 1
        if settings['schedule']:
            schedule_step += 1
            for group in optimizer.param_groups:
                group['lr'] = _rate(settings, schedule_step)
        details['learning_rates'].append(dict(first=first_rate, last=rate,
                                              after_epoch=optimizer.param_groups[0]['lr']))
    _sync(target)
    if optimizer_steps == 0:
        raise RuntimeError('No optimizer update completed')
    details.update(fit_seconds=time.monotonic() - start, batches=batches,
                   optimizer_steps=optimizer_steps, skipped_steps=batches - optimizer_steps,
                   scheduler_steps=schedule_step)
    if name == 'astroconformer':
        details.update(attention='explicit', attention_shape=list(model.attention_shape))
    if target.type == 'cuda':
        details['peak_allocated_bytes_through_training'] = torch.cuda.max_memory_allocated(target)
    return model.eval(), details


def fit_predict(name, x_train, y_train, x_test, *, settings, seed, device):
    """Return the six logits in original sample and class order, plus timing evidence."""
    import torch
    test = _inputs(x_test)
    if tuple(test.shape[1:]) != tuple(x_train.shape[1:]):
        raise ValueError('Training and held-out features differ in shape')
    if name in ('kerr_cnn', 'kerr_lstm') and test.shape[1:] == (10_000, 2):
        _check_minmax(test)
    model, details = train_network(name, x_train, y_train, settings=settings,
                                   seed=seed, device=device)
    target = next(model.parameters()).device
    start = time.monotonic()
    batches = []
    with torch.no_grad():
        for group in test.split(settings['batch']):
            with (_attention_check(name, target, details, 'prediction', not batches),
                  torch.autocast('cuda', dtype=torch.float16, enabled=settings['precision'] == 16)):
                batches.append(model(group.to(target)).float().cpu())
    _sync(target)
    details['predict_seconds'] = time.monotonic() - start
    logits = torch.cat(batches)
    if logits.shape != (len(test), 6) or not torch.isfinite(logits).all():
        raise ValueError('Expected six finite logits per held-out sample')
    return logits.numpy(), details


def validate_badura(settings):
    if (not isinstance(settings, dict)
            or set(settings) != {'batch', 'epochs', 'learning_rate'}
            or not all(_positive(settings[k]) for k in ('batch', 'epochs'))
            or settings['learning_rate'] != 0.0001):
        raise ValueError('Supply Badura batch, epochs and learning_rate=0.0001')


def badura_embedding(x_train, x_test, *, settings, seed, device, output="mean"):
    """Train on observed magnitudes. Average embeddings over observed positions only."""
    import torch
    from .robo6_torch import Badura
    validate_badura(settings)
    target = _device(device, 32, seed)
    train, test = _inputs(x_train), _inputs(x_test)
    if (train.ndim != 3 or train.shape[-1] != 2 or train.shape[1:] != test.shape[1:]
            or not all((x[..., 0] != 0).any(1).all() for x in (train, test))):
        raise ValueError('Expected magnitude and phase observations for each sample')
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = Badura().to(target)
    elapsed = _train_encoder(model, train, train[..., 0] != 0, settings, target, generator)
    details = dict(fit_seconds=elapsed, training_samples=len(train),
                   encoder_state_sha256=state_digest(model),
                   device=str(target), width=16, aggregation='observed_mean')

    def encode(x):
        vectors = []
        for group in x.split(settings['batch']):
            group = group.to(target)
            mask = (group[..., 0] != 0).unsqueeze(-1)
            z = model.encode(group)
            if output == "mean":
                values = (z * mask).sum(1) / mask.sum(1)
            elif output == "tokens":
                values = z * mask
            elif output == "error":
                values = (group[..., :1] - model(group).unsqueeze(-1)) * mask
            else:
                raise ValueError("Unknown Badura output")
            vectors.append(values.cpu())
        result = torch.cat(vectors)
        if not torch.isfinite(result).all():
            raise ValueError('Nonfinite Badura embedding')
        return result.numpy()

    start = time.monotonic()
    with torch.no_grad():
        model.eval()
        train_z, test_z = encode(train), encode(test)
    details['predict_seconds'] = time.monotonic() - start
    if output != "mean":
        details.update(aggregation=output, width=train_z.shape[-1])
    return train_z, test_z, details
