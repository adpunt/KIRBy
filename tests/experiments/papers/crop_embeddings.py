"""Crop embeddings fitted inside training or read from a pinned local checkpoint."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
from copy import deepcopy

import numpy as np

from . import crop_frozen, crop_self_supervised, crop_sources


# These revisions identify the actual files used for the checks. Loading is offline.
_WEIGHTS = {
    'mantis': ('paris-noah/Mantis-8M', 'bc7d5ab40c02133386a28e2c127f35c17c86901d',
               'd5077b60438c477a627feeef0e7365588bdb351eaa5b5bcfb0b3d5fc5804f8c8'),
    'mantisv2': ('paris-noah/MantisV2', '8f6ca35cb54ab14b120618943c6fca5ddf5a76a6',
                 '49d46d9a49cccdc87c46f4e0088fa52c0a6ef7eb4c13de5cc9815426b7b17ab1'),
    'moment': ('AutonLab/MOMENT-1-large', 'ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc',
               'a56928052ac6f5d09b97c3834bea6ce3aef9f02b513b5fac98954e7377801572'),
    'chronos2': ('amazon/chronos-2', '29ec3766d36d6f73f0696f85560a422f50e8498c',
                 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'),
}
_CONFIGS = {
    'mantis': 'c9e8b1e5d9b95510c7d446d1e1ef46d5d36c3eae0c7a9b409c8d3c6c7ce7837c',
    'mantisv2': 'f28885b7aa662cedcaf5627659fc0fba9cf8ee49d5b991280522e04fa5b1ae80',
    'moment': 'b0111650e8718e31d7e89575666aa3e140747d35279ec1a7c9f6ed7616c29433',
    'chronos2': 'ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031',
}
_TS2VEC = dict(revision='b0088e14a99706c05451316dc6db8d3da9351163', output_dims=320,
               hidden_dims=64, depth=10, learning_rate=0.001, batch_size=16,
               iterations='200_if_size_at_most_100000_else_600')
TS2VEC_FILES = ('ts2vec.py', 'utils.py', 'models/__init__.py', 'models/encoder.py',
                'models/losses.py', 'models/dilated_conv.py')
TS2VEC_DIGEST = 'c00e0c9dae346473e54fb4a5d911666dd9b3fdf1aeae234949ad444bed75d59f'
_INCEPTION = dict(implementation='b11', members=5, epochs=1500, depth=6, filters=32,
                  kernel=40, bottleneck=32, reduction='global_average',
                  alignment='fixed_probe_correlation_v1')
_PRETRAINING = {
    'moment': 'Crop training split listed in the Time Series Pile. Check overlap on new folds',
    'mantis': 'Some UCR training samples included. Exact Crop IDs unavailable',
    'mantisv2': 'Synthetic pretraining. Layer selection used UCR results',
    'nutime': 'UCR training sets included. Exact Crop IDs unavailable',
    'tivit_h': 'Image and text pretraining. UCR used for model selection',
    'ticonvnext': 'Image and text pretraining. UCR used for model selection',
    'chronos2': 'Crop membership unverified. UCR used for layer selection',
    'tirex': 'Crop membership unverified. UCR used for layer selection',
}
VIEWS = frozenset((*_WEIGHTS, *crop_frozen._WEIGHTS, *crop_self_supervised.SETTINGS,
                   'ts2vec', 'inceptiontime'))
AUGMENTATION = frozenset()


def channels(name):
    if name == 't_loss':
        return crop_self_supervised.SETTINGS[name]['reduced_size']
    if name not in ('ts2vec', 'tst', 'tnc'):
        raise ValueError(f'{name} produces a vector, not a Crop sequence')
    return _TS2VEC['output_dims']


def candidates(kind):
    if kind not in ('sequence', 'vector'):
        raise ValueError('Expected a sequence or a vector')
    for batch, scaling in ((16, 'as_supplied'), (8, 'train_mean_sd')):
        yield 'ts2vec', dict(_TS2VEC, batch_size=batch, scaling=scaling,
                             encoding_window='full_series' if kind == 'vector' else None)
    yield from crop_self_supervised.candidates(kind)
    if kind == 'sequence':
        return
    for name, (repo, rev, digest) in _WEIGHTS.items():
        source = dict(checkpoint=repo, revision=rev, sha256=digest, config_sha256=_CONFIGS[name])
        if name in ('mantis', 'mantisv2'):
            # The benchmark scripts read the final class token. The authors also
            # specify layer 2 (counting from zero) with both output tokens.
            for layer, token in ((-1, 'cls_token'), (2, 'combined')):
                yield name, dict(source, length=512, resize='linear', mask='all',
                                 layer=layer, reduction=token, package='mantis-tsfm==1.1.0')
        elif name == 'moment':
            for resize, mask in (('right_zero', 'first_46'), ('linear', 'all')):
                for layer in ('final', 10, 0):
                    yield name, dict(source, length=512, resize=resize, mask=mask, layer=layer,
                                     reduction='mean', package='momentfm==0.1.4')
        else:
            for version in ('2.0.0', '2.3.1'):
                for layer in ('final', 4):
                    yield name, dict(source, length=46, resize='none', mask='all', layer=layer,
                                     reduction='mean_including_reg_and_output_patch',
                                     package='chronos-forecasting==' + version)
    yield from deepcopy(crop_frozen._WEIGHTS).items()


def open_settings(kind):
    out = {'tnc': crop_self_supervised.tnc_settings(kind)}
    if kind == 'vector':
        out['inceptiontime'] = dict(_INCEPTION, n_folds=None, split_seed=None)
    return out


def validate(kind, name, settings):
    if name == 'tnc' and isinstance(settings, dict):
        width = settings.get('window_size')
        if (type(width) is int and width in range(2, 12, 2)
                and settings == dict(crop_self_supervised.tnc_settings(kind), window_size=width)):
            return
        raise ValueError('TNC needs an even window with four times its length below 46')
    if name == 'inceptiontime' and kind == 'vector' and isinstance(settings, dict):
        count, seed = settings.get('n_folds'), settings.get('split_seed')
        if (type(count) is int and count >= 2 and type(seed) is int and 0 <= seed < 2**32
                and settings == dict(_INCEPTION, n_folds=count, split_seed=seed)):
            return
    if not any(name == n and json.dumps(s, sort_keys=True) == json.dumps(settings, sort_keys=True)
               for n, s in candidates(kind)):
        raise ValueError(f'Unsupported Crop {kind} embedding or settings for {name}')


def _chronos_version(package):
    """Select the requested Chronos installation inside this fit's process only."""
    version = package.removeprefix('chronos-forecasting==')
    variable = {'2.0.0': 'KIRBY_CROP_CHRONOS_200', '2.3.1': 'KIRBY_CROP_CHRONOS_231'}.get(version)
    if not variable or package != 'chronos-forecasting==' + version:
        raise ValueError('Unexpected Chronos package for Crop')
    directory = os.getenv(variable)
    if directory:
        root = Path(directory)
        if (not root.is_absolute() or not (root / 'chronos/__init__.py').is_file()
                or not (root / f'chronos_forecasting-{version}.dist-info/METADATA').is_file()):
            raise ValueError(f'{variable} must point to the verified {package} installation')
        if 'chronos' in sys.modules and Path(sys.modules['chronos'].__file__).resolve() != (
                root / 'chronos/__init__.py').resolve():
            raise ValueError('Use a fresh process for each Chronos installation')
        if sys.path[0:1] != [str(root)]:
            sys.path.insert(0, str(root))
    if importlib.metadata.version('chronos-forecasting') != version:
        raise ValueError(f'Install {package} separately and specify {variable}')
    import chronos
    if chronos.__version__ != version:
        raise ValueError(f'Loaded Chronos differs from {package}')
    return chronos.Chronos2Pipeline


def _checkpoint(s):
    package, version = s['package'].split('==')
    if importlib.metadata.version(package) != version:
        raise ValueError(f"Expected {s['package']} for {s['checkpoint']}")
    from huggingface_hub.constants import HF_HUB_CACHE
    directory = Path('models--' + s['checkpoint'].replace('/', '--')) / 'snapshots' / s['revision']
    roots = [os.environ.get('KIRBY_CROP_WEIGHTS'), HF_HUB_CACHE]
    for root in filter(None, roots):
        path = Path(root) / directory
        if not path.is_dir():
            continue
        crop_sources.verify(path / 'config.json', s['config_sha256'])
        crop_sources.verify(path / 'model.safetensors', s['sha256'])
        return path
    raise FileNotFoundError(f'Missing {directory} under KIRBY_CROP_WEIGHTS or HF_HUB_CACHE')


def _input(x, resize):
    """Keep both endpoints. The mask accompanies right padding, even for zeros in Crop."""
    values = x[:, :, 0]
    if resize == 'linear':
        t = np.linspace(0, 45, 512)
        z = np.asarray([np.interp(t, np.arange(46), v) for v in values], dtype=np.float32)
    elif resize == 'right_zero':
        z = np.pad(values, ((0, 0), (0, 512-46)))
    elif resize == 'none':
        z = values
    else:
        raise ValueError(resize)
    mask = np.ones(z.shape, np.int64)
    if resize == 'right_zero':
        mask[:, 46:] = 0
    return z[:, None, :].astype(np.float32, copy=False), mask


def _frozen(name, s, device):
    import torch

    if name == 'chronos2':
        Chronos2Pipeline = _chronos_version(s['package'])
    if name in _WEIGHTS:
        path = _checkpoint(s)
    if name in crop_frozen._WEIGHTS:
        encode = crop_frozen.frozen(name, s, device)
    elif name in ('mantis', 'mantisv2'):
        from mantis.architecture import MantisV1, MantisV2
        from mantis.trainer import MantisTrainer
        cls = MantisV1 if name == 'mantis' else MantisV2
        net = cls(device=device, return_transf_layer=s['layer'], output_token=s['reduction'])
        net = net.from_pretrained(str(path), local_files_only=True).eval()
        if (net.return_transf_layer, net.output_token) != (s['layer'], s['reduction']):
            raise ValueError('Mantis returned the wrong layer or token')
        trainer = MantisTrainer(device=device, network=net)

        def encode(x, mask):
            return trainer.transform(x).reshape(len(x), -1)
    elif name == 'moment':
        from momentfm import MOMENTPipeline
        net = MOMENTPipeline.from_pretrained(str(path), model_kwargs={'task_name': 'embedding'},
                                             local_files_only=True)
        net.init()
        if s['layer'] != 'final':
            net.encoder.block = net.encoder.block[:s['layer']]
        net.to(device).eval()

        def encode(x, mask):
            out = net.embed(x_enc=torch.as_tensor(x, device=device),
                            input_mask=torch.as_tensor(mask, device=device), reduction='mean')
            return out.embeddings.cpu().numpy()
    else:
        pipeline = Chronos2Pipeline.from_pretrained(str(path), device_map=device,
                                                    torch_dtype=torch.float32, local_files_only=True)
        if s['layer'] != 'final':
            pipeline.model.encoder.block = pipeline.model.encoder.block[:s['layer']]
        pipeline.model.eval()

        def encode(x, mask):
            if s['package'] == 'chronos-forecasting==2.0.0':
                # The publication version has no embed method. Capture the
                # encoder output before the model selects the forecast token.
                states = []
                handle = pipeline.model.encoder.register_forward_hook(
                    lambda _, args, output: states.append(output[0]))
                try:
                    pipeline.model(context=torch.as_tensor(x[:, 0], device=device),
                                   group_ids=torch.arange(len(x), device=device),
                                   num_output_patches=1)
                finally:
                    handle.remove()
                hidden, = states
                if hidden.shape[:2] != (len(x), 5):
                    raise ValueError('Unexpected Chronos-2 token layout for Crop')
                return hidden.cpu().float().numpy().mean(1)
            embeddings, _ = pipeline.embed(torch.as_tensor(x))
            # 46 observations in three patches of 16, plus [REG] and the output patch.
            if len(embeddings) != len(x) or any(e.shape[:2] != (1, 5) for e in embeddings):
                raise ValueError('Unexpected Chronos-2 token layout for Crop')
            return np.stack([e[0].cpu().float().numpy().mean(0) for e in embeddings])

    @torch.no_grad()
    def extract(x):
        # TiRex diverged on singleton and batched evaluations of the same signal.
        batch = s['inference_batch'] if name == 'tirex' else 64
        return np.concatenate([encode(*_input(x[i:i+batch], s['resize']))
                               for i in range(0, len(x), batch)])

    return extract


def _ts2vec_class():
    """Check the exact source before importing TS2Vec's top-level models and utils."""
    import importlib

    if not os.environ.get('KIRBY_TS2VEC_DIR'):
        raise ValueError('Supply KIRBY_TS2VEC_DIR for the TS2Vec checkout')
    path = Path(os.environ['KIRBY_TS2VEC_DIR']).resolve()
    digest = hashlib.sha256(b''.join((path / file).read_bytes() for file in TS2VEC_FILES)).hexdigest()
    if digest != TS2VEC_DIGEST:
        raise ValueError('Expected TS2Vec revision ' + _TS2VEC['revision'])
    previous = {k: v for k, v in sys.modules.items()
                if k in ('utils', 'models', 'ts2vec') or k.startswith('models.')}
    for key in previous:
        del sys.modules[key]
    sys.path.insert(0, str(path))
    try:
        return importlib.import_module('ts2vec').TS2Vec
    finally:
        sys.path.remove(str(path))
        for key in list(sys.modules):
            if key in ('models', 'ts2vec', 'utils') or key.startswith('models.'):
                sys.modules.pop(key)
        sys.modules.update(previous)


def _ts2vec(x, z, s, device, *, iterations):
    scale = {}
    if s['scaling'] == 'train_mean_sd':
        x, z, scale = crop_self_supervised.standardize(x, z)
    encoder = _ts2vec_class()(input_dims=1, output_dims=s['output_dims'], device=device,
                              hidden_dims=s['hidden_dims'], depth=s['depth'],
                              lr=s['learning_rate'], batch_size=s['batch_size'])
    encoder.fit(x.astype(np.float32), n_iters=iterations, verbose=False)
    a, b = (encoder.encode(t.astype(np.float32), encoding_window=s['encoding_window']) for t in (x, z))
    return a, b, dict(iterations=int(encoder.n_iters), scaling=scale)


def _inception(x, y, z, s, seed, groups, *, epochs):
    """Fit all five members on each training partition. Refit for held-out samples."""
    import torch
    from experiments.benchmarks.b11_ucr_crop_views import inceptiontime_net, train_inceptiontime
    from .crop_activations import match, probes
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

    splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
    cv = splitter(n_splits=s['n_folds'], shuffle=True, random_state=s['split_seed'])
    feature_count = 4 * s['filters'] * s['members']
    a = np.empty((len(x), feature_count), np.float32)
    assignment = np.full(len(x), -1, int)
    probe = torch.as_tensor(probes().transpose(0, 2, 1))
    references, fits = [], []
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for i in range(s['members']):
            torch.manual_seed((seed+i) % 2**32)
            fixed = inceptiontime_net(24).eval().embed(probe)
            references.append(fixed.cpu().numpy())

    def embed(train, query):
        if len(train) < 10 or len(np.unique(y[train])) != 24:
            raise ValueError('Each inner Crop training fold needs all 24 classes for InceptionTime')
        features, mappings = [], []
        with tempfile.TemporaryDirectory(prefix='crop_inception_') as tmp:
            for i in range(s['members']):
                net = train_inceptiontime(x[train, :, 0], y[train], 24, (seed+i) % 2**32,
                                          epochs, Path(tmp) / f'member_{i}.pt')
                net.eval()
                with torch.no_grad():
                    parts = [net.embed(torch.as_tensor(query[j:j+256].transpose(0, 2, 1),
                                                       dtype=torch.float32))
                             for j in range(0, len(query), 256)]
                    order, _, mapping = match(references[i], net.embed(probe).cpu().numpy())
                    features.append(torch.cat(parts).cpu().numpy()[:, order])
                    mappings.append(mapping)
        fits.append(mappings)
        return np.concatenate(features, axis=1)

    for i, (tr, va) in enumerate(cv.split(x, y, groups)):
        if groups is not None and np.intersect1d(groups[tr], groups[va]).size:
            raise ValueError('A Crop duplicate crossed an inner fold')
        a[va] = embed(tr, x[va])
        assignment[va] = i
    if (assignment < 0).any():
        raise ValueError('Missing out-of-fold InceptionTime features')
    heldout = embed(np.arange(len(x)), z)
    return a, heldout, dict(training_folds=assignment.tolist(), device='cpu',
                            alignment=s['alignment'], training_fits=fits[:-1], heldout_fit=fits[-1])


def transform(kind, name, settings, X_train, y_train, X_test, seed, *, groups=None):
    validate(kind, name, settings)
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'ts2vec':
        count = 200 if X_train.size <= 100000 else 600
        a, b, info = _ts2vec(X_train, X_test, settings, device, iterations=count)
    elif name == 'inceptiontime':
        a, b, info = _inception(X_train, y_train, X_test, settings, seed, groups,
                                epochs=settings['epochs'])
    elif name in crop_self_supervised.SETTINGS:
        a, b, info = crop_self_supervised.train(name, settings, X_train, X_test, device, groups, seed)
    else:
        from . import crop_encode
        info = dict(pretraining_overlap=_PRETRAINING[name])
        executable = crop_encode.interpreter(name, settings)
        if executable:
            a, b, child = crop_encode.separate(executable, name, settings, X_train, X_test, seed)
            info.update(device=child['device'], encoder=child)
        else:
            encoder = _frozen(name, settings, device)
            a, b = encoder(X_train), encoder(X_test)
        if name == 'moment' and settings['resize'] == 'right_zero':
            info.update(fully_observed_patches=5, partial_patch_length=6,
                        steps_in_normalization=46, steps_in_complete_patches=40)
    info.setdefault('device', device)
    if kind == 'vector':
        from .crop_views import vector_width
        expected = vector_width(name, settings)
        if a.shape != (len(X_train), expected) or b.shape != (len(X_test), expected):
            raise ValueError(f'{name} expected {expected} Crop features in both partitions')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f'Nonfinite {name} embeddings')
    names = ([f'{name}_member{i // 128}_feature{i % 128}' for i in range(a.shape[-1])]
             if name == 'inceptiontime' else [f'{name}_feature{i}' for i in range(a.shape[-1])])
    return a, b, names, info
