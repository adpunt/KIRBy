"""Verify the pinned Crop files offline. Fetch a public weight only on explicit request."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from . import (crop_bakeoff, crop_data, crop_embeddings as emb, crop_frozen, crop_networks,
               crop_self_supervised as ssl, crop_sources, crop_transfer)


def _folder(name):
    if not os.environ.get(name) or not Path(os.environ[name]).is_absolute():
        raise ValueError(f'Supply an absolute {name}')
    return Path(os.environ[name])


def _checked(paths, digest):
    h = hashlib.sha256()
    for path in paths:
        with path.open('rb') as handle:
            while chunk := handle.read(4 << 20):
                h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f'Unexpected SHA-256 for {paths}')
    print(digest, *(str(p) for p in paths), flush=True)


def _sources():
    root = _folder('KIRBY_CROP_SOURCES')
    rocket = dict(crop_transfer.candidates('sequence'))['multirocket_source']
    for folder, files, digest in (
        (ssl._TL, ssl._TL_FILES, ssl.SETTINGS['t_loss']['code_sha256']),
        ('TS-TCC', ssl._TC_FILES, ssl.SETTINGS['ts_tcc']['code_sha256']),
        ('mvts_transformer', ssl._TST_FILES, ssl.SETTINGS['tst']['code_sha256']),
        ('NuTime', crop_frozen._NU, crop_frozen._WEIGHTS['nutime']['code_sha256']),
        ('MultiRocket', ('multirocket/logistic_regression.py', 'multirocket/multirocket.py'),
         rocket['code_sha256']),
        ('MultiRocket', ('data/indices109/Crop_INDICES_TRAIN.txt',
                         'data/indices109/Crop_INDICES_TEST.txt'), crop_data.MULTIROCKET_DIGEST),
    ):
        yield [(root / folder / f, Path('sources') / folder / f) for f in files], digest
    for name in crop_networks._SOURCES:
        s = crop_networks.SETTINGS[name]
        target = Path('BreizhCrops/breizhcrops/models') / (s['file'] + '.py')
        yield [(crop_networks.breizh_path(s['file']), target)], s['sha256']
    yield [(_folder('KIRBY_TS2VEC_DIR') / f, Path('ts2vec') / f)
           for f in emb.TS2VEC_FILES], emb.TS2VEC_DIGEST
    yield [(_folder('KIRBY_CROP_RESAMPLES'), Path('sources/JavaResampleIndices.zip'))], crop_data.RESAMPLE_DIGEST
    yield [(root / 'TiViT/src/tivit.py', Path('sources/TiViT/src/tivit.py'))], (
        '85b57cc21dbf593ace2b899bbae836feca8fb013cf02df0554ae90492ef4ad89')


def _files(name):
    if name == 'nutime':
        s = crop_frozen._WEIGHTS[name]
        path = crop_sources.root('NuTime') / s['filename']
        url = f"https://raw.githubusercontent.com/{s['checkpoint']}/{s['revision']}/{s['filename']}"
        yield path, url, s['sha256']
        return
    if name in emb._WEIGHTS:
        repo, revision, digest = emb._WEIGHTS[name]
        files = {'config.json': emb._CONFIGS[name], 'model.safetensors': digest}
    else:
        s = {**crop_frozen._WEIGHTS, **crop_transfer._TABULAR}[name]
        repo, revision = s['checkpoint'], s['revision']
        files = {**s.get('configs', {}), s['filename']: s['sha256']}
    relative = Path('models--' + repo.replace('/', '--')) / 'snapshots' / revision
    folder = _folder('KIRBY_CROP_WEIGHTS') / relative
    if name in emb._WEIGHTS and not folder.exists() and os.environ.get('HF_HUB_CACHE'):
        local = _folder('HF_HUB_CACHE') / relative
        if local.is_dir():
            folder = local
    for file, digest in files.items():
        yield folder / file, f'https://huggingface.co/{repo}/resolve/{revision}/{file}', digest


def _local_files(name):
    """Relative destinations keep paths portable between the Mac and the allocated worker."""
    if name == 'sources':
        yield from _sources()
    elif name == 'jars':
        for file, digest in crop_bakeoff._DIGESTS.items():
            yield [(_folder('KIRBY_CROP_BAKEOFF_JARS') / file, Path('sources') / file)], digest
    elif name == 'archive':
        root = Path('ucr_crop/raw/Crop')
        for suffix in ('.txt', '.ts', '.arff'):
            files = [(root / file).with_suffix(suffix) for file, _ in crop_data.FILES]
            yield [(_folder('KIRBY_BENCHMARKS_DIR') / file, Path('benchmarks_protocol') / file)
                   for file in files], crop_data.ARCHIVE_DIGEST if suffix == '.txt' else None
    else:
        for path, url, digest in _files(name):
            if name == 'nutime':
                target = Path('sources/NuTime') / crop_frozen._WEIGHTS[name]['filename']
            else:
                target = Path('weights', *path.parts[-4:])
            yield [(path, target)], digest


def _export(names, directory):
    """Copy the named public dependencies into a new transfer directory, never a live cache."""
    directory.mkdir(parents=True, exist_ok=False)
    pending = directory / 'files.sha256.part'
    with pending.open('x') as manifest:
        for name in names:
            for entries, combined in _local_files(name):
                check = hashlib.sha256()
                for source, relative in entries:
                    destination = directory / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    h = hashlib.sha256()
                    with source.open('rb') as src, destination.open('xb') as dst:
                        while chunk := src.read(4 << 20):
                            h.update(chunk)
                            check.update(chunk)
                            dst.write(chunk)
                    print(h.hexdigest(), '  ', relative, sep='', file=manifest, flush=True)
                    print(relative, destination.stat().st_size, flush=True)
                if combined and check.hexdigest() != combined:
                    raise ValueError(f'Unexpected contents for {name} at {directory}')
    pending.rename(directory / 'files.sha256')
    print('Verified source digests. Check files.sha256 after transfer.', flush=True)


def _download(path, url, digest):
    """Resume an interrupted transfer only if the server confirms the byte range."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.part')
    with path.with_name(path.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists() or path.is_symlink():
            _checked([path], digest)
            return
        if pending.is_symlink():
            raise ValueError('Unexpected link at ' + str(pending))
        start = pending.stat().st_size if pending.exists() else 0
        headers = {'Range': f'bytes={start}-'} if start else {}
        print('Fetching', url, 'from byte', start, flush=True)
        try:
            reply = urlopen(Request(url, headers=headers), timeout=35)
        except HTTPError as exc:
            # A previous transfer can have finished just before the digest check.
            if exc.code != 416 or not start:
                raise
            exc.close()
            _checked([pending], digest)
            pending.rename(path)
            return
        with reply as response:
            if response.status == 206:
                if not response.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
                    raise ValueError('Unexpected download position')
            elif start or response.status != 200:
                raise ValueError('The server did not confirm the requested range')
            with pending.open('ab' if pending.exists() else 'xb') as stream:
                while chunk := response.read(4 << 20):
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        _checked([pending], digest)
        pending.rename(path)


def main():
    names = sorted([*emb._WEIGHTS, *crop_frozen._WEIGHTS, *crop_transfer._TABULAR])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='+', choices=['sources', 'jars', 'archive', *names])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--fetch', action='store_true', help='Download missing named weights and metadata')
    mode.add_argument('--export', type=Path, help='Copy the named files to a new transfer directory')
    args = p.parse_args()
    selected = list(dict.fromkeys(args.names))
    if args.export:
        _export(selected, args.export)
        return
    for name in selected:
        if name not in names:
            for pairs, digest in _local_files(name):
                if digest:
                    _checked([p for p, _ in pairs], digest)
                else:
                    for path, _ in pairs:
                        print(path, path.stat().st_size, flush=True)
            continue
        for path, url, digest in _files(name):
            if args.fetch and not path.exists():
                _download(path, url, digest)
            else:
                _checked([path], digest)


if __name__ == '__main__':
    main()
