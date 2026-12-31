"""One frozen encoder per fold. Keep every part of a track on the same side."""
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import tempfile
import time
from zipfile import ZipFile

import numpy as np

from . import robo6_networks as nets
from . import robo6_views as views


_WEIGHTS = {
    'astromer1': ('astromer1.zip', '76a204a37a0d47bfd722477f55231624c0c56cf9eea3369b5f22ff445d95158b'),
    'astromer2': ('astromer2.onnx', '1791a71414cc6e1677774369643569a537a48631e897ae2c2de18e32d41d9987'),
    'astroconformer_frozen': ('astroconformer_frozen.pt', None),
}
_WINDOW = 200
_WIDTH = 256


def embedding_variants(name):
    if name.startswith(("astromer1_", "astromer2_")):
        source, mode = name.split("_")
        variants = []
        for stride in (200, 100):
            for timing in ("days", "median_day"):
                settings = dict(weights_sha256=_WEIGHTS[source][1], stride=stride, timing=timing)
                if mode == "summary":
                    variants.append(dict(settings, reduction="max"))
                    if stride != 200 or timing != "days":
                        variants.append(dict(settings, reduction="mean"))
                elif mode in ("prediction", "error", "pair"):
                    variants.append(dict(settings, mask_stride=10))
                else:
                    variants.append(settings)
        return variants
    if name in _WEIGHTS and _WEIGHTS[name][1] is not None:
        return [{'weights_sha256': _WEIGHTS[name][1]}]
    # No external Astroconformer weights, encoder tracks or Badura training
    # length have been chosen. Each fit needs those settings explicitly.
    return []


def validate_embedding(name, settings):
    if name.startswith(("astromer1_", "astromer2_")):
        if not any(settings == v and all(type(settings[k]) is type(a) for k, a in v.items())
                   for v in embedding_variants(name)):
            raise ValueError(f"Specify verified weights and explicit window settings for {name}")
        return
    if name == "kerr_tokens":
        if settings.get("encoder_device") not in ("cpu", "cuda") or set(settings) != {
                "encoder_device", "epochs", "batch", "learning_rate"}:
            raise ValueError("Supply Kerr training settings and device")
        nets.network_settings("kerr_cnn", **{"encoder_" + k: v for k, v in settings.items()
                                            if k != "encoder_device"})
        return
    name = name.removesuffix("_tokens").removesuffix("_error")
    if (name in ('astroconformer_disjoint', 'badura')
            and settings.get('encoder_device') not in ('cpu', 'cuda')):
        raise ValueError(f'Supply encoder_device for {name}')
    if name in _WEIGHTS:
        keys = {'weights_sha256'}
        if name == 'astroconformer_frozen':
            keys.add('external_source')
            source = settings.get('external_source')
            if not isinstance(source, str) or not source.strip():
                raise ValueError('Identify the external Astroconformer training data and weights')
        digest = settings.get('weights_sha256')
        pinned = _WEIGHTS[name][1]
        if (settings.keys() != keys or not isinstance(digest, str)
                or not re.fullmatch('[a-f0-9]{64}', digest) or (pinned and digest != pinned)):
            raise ValueError(f'Supply matching {name} weights_sha256')
    elif name == 'astroconformer_disjoint':
        tracks = settings.get('encoder_tracks')
        if (settings.keys() != {'encoder_tracks', 'network', 'encoder_device'}
                or not isinstance(tracks, list) or not tracks
                or any(type(t) is not int or t < 0 for t in tracks)
                or len(set(tracks)) != len(tracks)):
            raise ValueError('Specify distinct training track IDs for the encoder and network settings')
        nets.validate_settings('astroconformer', settings['network'])
        if settings['network']['precision'] == 16 and settings['encoder_device'] != 'cuda':
            raise ValueError('16-bit Astroconformer training requires a CUDA encoder')
    elif name == 'badura':
        nets.validate_badura({k: v for k, v in settings.items() if k != 'encoder_device'})
    else:
        raise ValueError(f'Unknown RoBo6 embedding {name}')


def _weights(name, settings):
    name = name.split("_")[0] if name.startswith("astromer") else name.removesuffix("_tokens")
    directory = os.environ.get('KIRBY_ROBO6_WEIGHTS')
    if not directory:
        raise ValueError(f'Set KIRBY_ROBO6_WEIGHTS for {name}')
    path = Path(directory) / _WEIGHTS[name][0]
    with path.open('rb') as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    if digest.hexdigest() != settings['weights_sha256']:
        raise ValueError(f'{name} weights do not match weights_sha256')
    return path


def _astromer1(path, details, *, trainable=False):
    """Load the verified MACHO checkpoint without the library's auto-download."""
    import tensorflow as tf
    if tf.config.get_visible_devices('GPU'):
        tf.config.set_visible_devices([], 'GPU')
    from ASTROMER.models import SingleBandEncoder

    details.update(astromer=version('astromer'), tensorflow=tf.__version__,
                   encoder_device='cpu', mask='1 for padding')
    # Keep temporary files on the experiment volume. Read only the two
    # checkpoint files from the pinned archive, excluding the training logs.
    with ZipFile(path) as zf, tempfile.TemporaryDirectory(
            dir=os.environ.get('TMPDIR') or path.parent) as folder:
        config = json.loads(zf.read('macho/conf.json'))
        if config['max_obs'] != _WINDOW or config['head_dim'] != _WIDTH:
            raise ValueError('Unexpected MACHO window length or feature count')
        for file in ('weights.index', 'weights.data-00000-of-00001'):
            (Path(folder) / file).write_bytes(zf.read('macho/' + file))
        with tf.device('/CPU:0'):
            model = SingleBandEncoder(num_layers=config['layers'], d_model=config['head_dim'],
                                      num_heads=config['heads'], dff=config['dff'],
                                      base=config['base'], dropout=config['dropout'],
                                      maxlen=config['max_obs'])
            status = model.model.load_weights(str(Path(folder) / 'weights'))
            status.assert_existing_objects_matched()
            encoder = model.model.get_layer('encoder')
    if trainable:
        encoder.trainable = True
        return encoder

    def encode(inputs, times, valid, output="mean"):
        with tf.device('/CPU:0'):
            token = encoder({'input': inputs, 'times': times, 'mask_in': 1 - valid},
                            training=False)
            if output == "prediction":
                return model.model.get_layer("regression")(token).numpy()
            token = token.numpy()
        if token.shape != (*valid.shape[:2], _WIDTH):
            raise ValueError('Unexpected Astromer 1 sequence shape')
        if output == "tokens":
            return token
        return (token * valid).sum(1) / valid.sum(1)
    return encode


def _astromer2(path, details):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(path), sess_options=options,
                                 providers=['CPUExecutionProvider'])
    details.update(onnxruntime=ort.__version__, encoder_device='cpu',
                   mask='1 for observation')

    details["available_outputs"] = [item.name for item in model.get_outputs()]
    def encode(inputs, times, valid, output="mean"):
        # The published wrapper computes the masked mean over valid tokens.
        mean, = model.run(['sequence' if output == 'tokens' else 'mean'],
                          {'input': inputs, 'times': times, 'mask_in': valid})
        return mean
    return encode


def _windows(magnitude):
    """Non-overlapping windows of observations, retaining the final partial window."""
    positions = np.flatnonzero(magnitude)
    if not len(positions):
        raise ValueError('No observed magnitudes for Astromer')
    shape = ((len(positions) + _WINDOW - 1) // _WINDOW, _WINDOW, 1)
    inputs, times, valid = (np.zeros(shape, np.float32) for _ in range(3))
    for j, start in enumerate(range(0, len(positions), _WINDOW)):
        idx = positions[start:start + _WINDOW]
        days = idx / (10 * 86400)
        observed = magnitude[idx].astype(np.float64)
        times[j, :len(idx), 0] = days - days.mean()
        inputs[j, :len(idx), 0] = observed - observed.mean()
        valid[j, :len(idx), 0] = 1
    return inputs, times, valid


def _astromer(name, x, settings, details):
    path = _weights(name, settings)
    encode = (_astromer1 if name == 'astromer1' else _astromer2)(path, details)
    details.update(window_observations=_WINDOW, windows_per_sample=[],
                   aggregation='mean over valid tokens then equal mean over nonempty windows')
    result = np.empty((len(x), _WIDTH), np.float32)
    start = time.perf_counter()
    for i, magnitude in enumerate(x[..., 0]):
        inputs, times, valid = _windows(magnitude)
        features = encode(inputs, times, valid)
        if features.shape != (len(valid), _WIDTH) or not np.isfinite(features).all():
            raise ValueError(f'Invalid {name} embedding for sample {i}')
        result[i] = features.mean(0)
        details['windows_per_sample'].append(len(valid))
    details['embedding_seconds'] = time.perf_counter() - start
    return result


def _astroconformer(name, data, train, preprocessing, settings, seed, details):
    import torch

    tokens = name.endswith("_tokens")
    name = name.removesuffix("_tokens")
    downstream = train
    encoder = None
    if name == 'astroconformer_disjoint':
        requested = settings['encoder_tracks']
        if not np.isin(requested, data.groups[train]).all():
            raise ValueError('Every encoder track must belong to the training split')
        selected = np.isin(data.groups[train], requested)
        encoder, downstream = train[selected], train[~selected]
        if not len(downstream):
            raise ValueError('Disjoint encoding requires separate downstream training tracks')
        details['encoder_samples'] = data.ids[encoder].tolist()
    grid = views._scaled(data.x, preprocessing, train if encoder is None else encoder,
                         details)[..., :1]
    if encoder is None:
        device = 'cpu'
        precision = 32
        model = nets.build_network('astroconformer', views.STEPS, 1)
        state = torch.load(_weights(name, settings), map_location='cpu', weights_only=True)
        if not isinstance(state, dict) or any(not isinstance(k, str) for k in state):
            raise ValueError('Supply the external Astroconformer state dictionary')
        # An external training task can have a different prediction width.
        # Strictly match every encoder parameter and normalisation buffer.
        model.pred_layer = torch.nn.Identity()
        details['unused_prediction_keys'] = sorted(k for k in state if k.startswith('pred_layer.'))
        included = {k: v for k, v in state.items() if not k.startswith('pred_layer.')}
        model.load_state_dict(included, strict=True)
        model.to(device)
    else:
        device = settings['encoder_device']
        precision = settings['network']['precision']
        model, fit = nets.train_network('astroconformer', grid[encoder], data.y[encoder],
                                        settings=settings['network'], seed=seed, device=device)
        details['encoder_fit'] = fit
    model.requires_grad_(False).eval()
    details.update(torch=version('torch'), encoder_state_sha256=nets.state_digest(model),
                   encoder_device=str(device), inference_precision=precision,
                   aggregation='average over 500 tokens')
    shape = (500, 128) if tokens else (128,)
    values = np.empty((len(data.x), *shape), np.float32)
    if tokens:
        details["aggregation"] = "500 groups of 20 steps before averaging"
    start = time.perf_counter()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=precision == 16):
        for i, sample in enumerate(grid):
            x = torch.as_tensor(sample[None], device=device)
            features = model.tokens(x) if tokens else model.embedding(x)
            if features.shape != (1, *shape):
                raise ValueError('Unexpected Astroconformer feature shape')
            values[i] = features[0].float().cpu().numpy()
    details['embedding_seconds'] = time.perf_counter() - start
    return values, downstream


def make_embedding(name, data, *, preprocessing, settings, train, test, seed, device):
    """Return the complete vector view and indices eligible for downstream training."""
    views.validate_view(name, preprocessing, settings)
    spec = views.CATALOG[name]
    if not spec.embedding:
        raise ValueError(f'{name} is not an embedding')
    views._inputs(data.x, data.period)
    n = len(data.x)
    train, test = views._indices(train, n), views._indices(test, n)
    if (len(train) + len(test) != n or np.intersect1d(train, test).size
            or np.intersect1d(data.groups[train], data.groups[test]).size):
        raise ValueError('Expected a complete split with disjoint RoBo6 tracks')
    details = dict(coordinates=spec.coordinates, preprocessing=preprocessing,
                   downstream_device=device,
                   sample_order_sha256=views._sample_order(data.ids, n),
                   source=spec.source, settings=deepcopy(settings))
    downstream = train
    if name in ('astromer1', 'astromer2'):
        values = _astromer(name, data.x, settings, details)
    elif name.startswith("astromer"):
        values = _token_view(name, data, settings, train, details)
    elif name == "kerr_tokens":
        values = _kerr(data, train, settings, seed, details)
    elif name.startswith('badura'):
        params = {k: v for k, v in settings.items() if k != 'encoder_device'}
        a, b, fit = nets.badura_embedding(data.x[train], data.x[test], settings=params,
                                          seed=seed, device=settings['encoder_device'],
                                          output="mean" if name == "badura" else name.split("_")[-1])
        values = np.empty((n, *a.shape[1:]), np.float32)
        values[train], values[test] = a, b
        details.update(torch=version('torch'), encoder_fit=fit, encoder_device=settings['encoder_device'],
                       encoder_samples=data.ids[train].tolist())
    else:
        values, downstream = _astroconformer(name, data, train, preprocessing, settings,
                                             seed, details)
    details['downstream_training_samples'] = data.ids[downstream].tolist()
    shape = (n, spec.width) if spec.steps is None else (n, spec.steps, spec.width)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f'Invalid {name} features')
    names = tuple(f'{name}.{i}' for i in range(spec.width))
    units = ('unitless',) * spec.width
    if name.endswith(("_prediction", "_error", "_pair")):
        units = ("mag",) * spec.width
        if name.endswith("_pair"):
            names = (name + ".prediction", name + ".error")
    observed, support = None, {}
    if spec.steps is not None:
        size = 32 if name == "kerr_tokens" else 20 if name.startswith("astroconformer") else 1
        present = data.x[..., 0] != 0
        mask = np.pad(present, ((0, 0), (0, -present.shape[1] % size)))
        observed = mask.reshape(n, -1, size).any(2)
        support["token_valid"] = observed
        details.update(group_steps=size, supported_tokens=observed.sum(1).tolist())
    return views.View(values, names, units, details, observed, support), downstream


def observed_windows(magnitude, stride, timing, *, reconstruct=False):
    """Use one original index map for both mask conventions and overlap reduction."""
    ids = np.flatnonzero(magnitude)
    if not len(ids):
        raise ValueError("Empty Astromer sequence")
    if reconstruct and len(ids) < 2:
        raise ValueError("Masked reconstruction needs context in the same part")
    count = 1 + max(0, (len(ids)-_WINDOW+stride-1)//stride)
    steps = np.full((count, _WINDOW), -1, int)
    for j in range(count):
        block = ids[j*stride:j*stride+_WINDOW]
        if reconstruct and len(block) == 1:
            # The last target has no neighbours in its own window. Earlier
            # observations serve as context only. Do not score them twice.
            block = ids[-_WINDOW:]
        steps[j, :len(block)] = block
    scale = 10*86400 if timing == "days" else np.median(np.diff(ids))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Time rescaling requires a positive observed gap")
    mask = steps >= 0
    times = np.where(mask, steps / scale, 0)
    times = np.where(mask, times - times.sum(1, keepdims=True)/mask.sum(1, keepdims=True), 0)
    return steps, times[:, :, None].astype("f"), mask[:, :, None].astype("f")


def _masked(encode, values, times, valid, stride):
    """Batch nonempty target sets. Hide each target from the mean and encoder."""
    pred = np.zeros_like(values)
    baseline = np.zeros_like(values)
    group = np.arange(_WINDOW)[None, :, None] % stride
    windows, offsets = np.nonzero(np.stack(
        [np.any(valid.astype(bool) & (group == k), axis=(1, 2)) for k in range(stride)], 1))
    # Bound attention memory even on 10,000-reading parts with overlapping windows.
    for start in range(0, len(windows), 16):
        index = windows[start:start+16]
        hide = offsets[start:start+16, None, None]
        withheld = valid[index].astype(bool) & (group == hide)
        remaining = valid[index] * (~withheld)
        count = remaining.sum(1, keepdims=True)
        if np.any(count == 0):
            raise ValueError("Masked reconstruction has no context in a window")
        centre = (values[index]*remaining).sum(1, keepdims=True)/count
        feature = (values[index]-centre)*remaining
        result = encode(feature, times[index], remaining, output="prediction") + centre
        block, position = np.nonzero(withheld[..., 0])
        pred[index[block], position] = result[block, position]
        baseline[index[block], position] = centre[block, 0]
    return pred, baseline


def _token_view(name, data, settings, train, details):
    source, mode = name.split("_")
    path = _weights(source, settings)
    encode = (_astromer1 if source == "astromer1" else _astromer2)(path, details)
    spec = views.CATALOG[name]
    shape = (len(data.x),) if spec.steps is None else (len(data.x), spec.steps)
    result = np.zeros((*shape, spec.width), "f")
    details.update(window_observations=_WINDOW, windows_per_sample=[], overlap="mean at original observation",
                   aggregation=mode, observation_map_sha256=[])
    reconstruction = mode in ("prediction", "error", "pair")
    training = set(train)
    count = 0
    sums = np.zeros(2)
    for i, mag in enumerate(data.x[..., 0]):
        positions, times, valid = observed_windows(mag, settings["stride"], settings["timing"],
                                                  reconstruct=reconstruction)
        mask = valid[..., 0].astype(bool)
        index = positions[mask]
        details["windows_per_sample"].append(len(positions))
        details["observation_map_sha256"].append(sha256(positions.astype("<i8").tobytes()).hexdigest())
        x = np.where(mask, mag[positions], 0)[..., None].astype("f")
        if reconstruction:
            predicted, mean = _masked(encode, x, times, valid, settings["mask_stride"])
            targets = mask.copy()
            if (settings["stride"] == _WINDOW and len(mask) > 1
                    and positions[-1, 0] <= positions[-2, -1]):
                targets[-1, :-1] = False
                details.setdefault("singleton_with_previous_context", []).append(i)
            index = positions[targets]
            values = np.column_stack((predicted[targets], mean[targets]))
            merged = np.zeros((len(mag), 2))
            np.add.at(merged, index, values)
            visits = np.bincount(index, minlength=len(mag))
            ok = visits > 0
            if not np.array_equal(ok, mag != 0):
                raise ValueError("Masked reconstruction changed the observed positions")
            merged[ok] /= visits[ok, None]
            if i in training:
                sums += ((merged[ok]-mag[ok, None])**2).sum(0)
                count += int(ok.sum())
            pair = np.column_stack((merged[:, 0], mag-merged[:, 0]))
            result[i] = pair if mode == "pair" else pair[:, [int(mode == "error")]]
        else:
            x = (x - (x*valid).sum(1, keepdims=True)/valid.sum(1, keepdims=True))*valid
            token = encode(x, times, valid, output="tokens")
            if token.shape != (*mask.shape, _WIDTH):
                raise ValueError(f"Unexpected token shape {token.shape}")
            if mode == "tokens":
                np.add.at(result[i], index, token[mask])
                result[i] /= np.maximum(1, np.bincount(index, minlength=len(mag)))[:, None]
            elif mode == "concat":
                # Mean per within-window position, excluding a short final window's padding.
                result[i] = ((token*valid).sum(0)/np.maximum(valid.sum(0), 1)).reshape(-1)
                details["aggregation"] = "mean windows by position then flatten in time order"
            elif settings["reduction"] == "max":
                result[i] = token[mask].max(0)
            else:
                result[i] = ((token * valid).sum(1)/valid.sum(1)).mean(0)
    if reconstruction:
        rmse = np.sqrt(sums/count)
        details.update(reconstruction_training=dict(observations=count, masked_rmse=float(rmse[0]),
                                                    window_mean_rmse=float(rmse[1])))
    return result


def _kerr(data, train, settings, seed, details):
    import torch
    from .robo6_torch import _KerrAutoencoder

    target = nets._device(settings["encoder_device"], 32, seed)
    scaled = views.make_view("minmax", data.x, data.period, preprocessing="raw", train=train,
                             sample_ids=data.ids, settings={})
    x = nets._inputs(scaled.values)
    nets._check_minmax(x)
    torch.manual_seed(seed)
    net = _KerrAutoencoder().to(target)
    elapsed = nets._train_encoder(net, x[train], x[train, :, 1].bool(), settings, target,
                                  torch.Generator().manual_seed(seed))
    details.update(encoder_fit_seconds=elapsed, encoder_state_sha256=nets.state_digest(net),
                   encoder_samples=data.ids[train].tolist())
    with torch.no_grad():
        return torch.cat([net.encode(block.to(target)).transpose(1, 2).cpu()
                          for block in x.split(settings["batch"])]).numpy()
