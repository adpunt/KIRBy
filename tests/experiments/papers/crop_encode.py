"""Use a separate Python installation for a frozen Crop encoder when required."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

import numpy as np


def interpreter(name, settings):
    """Only the deployment environment can supply a Python executable."""
    key = name.upper()
    if name == 'chronos2':
        key = {'chronos-forecasting==2.0.0': 'CHRONOS_200',
               'chronos-forecasting==2.3.1': 'CHRONOS_231'}[settings['package']]
    variable = 'KIRBY_CROP_' + key + '_PYTHON'
    exe = os.environ.get(variable)
    if exe and (not Path(exe).is_absolute() or not Path(exe).is_file() or not os.access(exe, os.X_OK)):
        raise ValueError(f'Supply an absolute executable path for {variable}')
    return exe


def separate(exe, name, settings, train, test, seed):
    """Give the encoder the two ordered inputs, without labels or a ledger path."""
    if not os.environ.get('TMPDIR'):
        raise ValueError('Supply an isolated TMPDIR for Crop embeddings')
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'], prefix='crop_encoder_') as folder:
        root = Path(folder)
        request = dict(name=name, settings=settings, seed=seed)
        np.savez(root / 'input.npz', train=train, test=test, request=json.dumps(request, allow_nan=False))
        command = [exe, '-I', '-B', '-u', str(Path(__file__).resolve())]
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        env.pop('PYTHONPATH', None)
        env.pop('PYTHONHOME', None)
        path = root / 'features.npz'
        with (root / 'encoder.log').open('w+b') as log:
            result = subprocess.run(command, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode or not path.is_file():
                log.seek(max(0, log.tell() - 4096))
                detail = log.read().decode(errors='replace').strip()
                raise RuntimeError(f'Crop {name} encoder exit {result.returncode}. {detail}')
        with np.load(path, allow_pickle=False) as saved:
            a, b = saved['train'], saved['test']
            info = json.loads(saved['metadata'].item())
        if (info.pop('request') != request or info['package'] != settings['package']
                or a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or a.shape[1] == 0
                or len(a) != len(train) or len(b) != len(test)):
            raise ValueError('Unexpected frozen Crop encoder result')
        return a, b, info


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.papers import crop_embeddings as emb
    import torch

    with np.load('input.npz', allow_pickle=False) as saved:
        request = json.loads(saved['request'].item())
        train, test = saved['train'], saved['test']
    name, settings = request['name'], request['settings']
    if name not in emb._WEIGHTS and name not in emb.crop_frozen._WEIGHTS:
        raise ValueError('Only frozen encoders can run separately')
    emb.validate('vector', name, settings)
    torch.manual_seed(request['seed'])
    np.random.seed(request['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encode = emb._frozen(name, settings, device)
    a, b = encode(train), encode(test)
    lib = settings['package'].split('==')[0]
    installed = {k: importlib.metadata.version(k) for k in (lib, 'numpy', 'torch')}
    for package in ('transformers', 'huggingface-hub', 'safetensors', 'timm', 'torchvision'):
        try:
            installed[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    files = {}
    for module in ('chronos', 'momentfm', 'mantis', 'tirex', 'transformers', 'timm',
                   'experiments.papers.crop_embeddings', 'experiments.papers.crop_frozen'):
        if path := getattr(sys.modules.get(module), '__file__', None):
            files[module] = dict(path=path, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    info = dict(request=request, python=sys.executable, python_version=sys.version.split()[0],
                device=device, package=lib + '==' + installed[lib], versions=installed, files=files,
                peak_rss_bytes=rss if sys.platform == 'darwin' else rss * 1024)
    if device == 'cuda':
        info['cuda'] = dict(name=torch.cuda.get_device_name(), runtime=torch.version.cuda,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved())
    np.savez('features.npz', train=a, test=b, metadata=json.dumps(info, allow_nan=False))


if __name__ == '__main__':
    main()
