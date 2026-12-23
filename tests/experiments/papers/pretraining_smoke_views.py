"""Give one isolated pretraining check the original task's verified views."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from experiments.papers import plan, pretraining_storage as storage, representation_cache as views


def _locations(source, isolated):
    from experiments.papers.ledger import search_cache

    caches = [Path(st['cache_dir']) for st in (source, isolated)]
    if source.get('shared_cache') != isolated.get('shared_cache'):
        raise ValueError('Different shared caches for the pretraining check')
    shared = Path(source['shared_cache']) if source.get('shared_cache') else None
    roots = caches + ([shared] if shared else [])
    for i, root in enumerate(roots):
        if (not root.is_absolute() or '..' in root.parts or not storage.has_directory(root)
                or any(root.is_relative_to(p) or p.is_relative_to(root) for p in roots[:i])):
            raise ValueError(f'Expected separate cache directories at {root}')
    for cache, settings in zip(caches, (source, isolated)):
        excluded = Path(search_cache(settings, plan.REPS_EXCLUDED_SEARCH))
        if not storage.has_directory(cache / 'rep_cache') or not storage.has_directory(excluded):
            raise ValueError(f'Missing private representation or search cache at {cache}')
        views._check_link(cache / 'rep_cache', excluded)
    if any((caches[1] / 'rep_cache').iterdir()):
        raise ValueError('The isolated representation directory must be empty')
    return caches[0], caches[1], shared


def _record(path, limit):
    if not storage.file(path).is_file() or path.stat().st_size > limit:
        raise ValueError(f'Missing or invalid view record at {path}')
    with storage.open_file(path, 'rb') as stream:
        return stream.read(limit + 1)


def _snapshot(cache, shared, task):
    """Check the original link targets before inspecting any array headers."""
    folder = cache / 'rep_cache' / views.folder_name(task)
    identity = folder / '_identity.json'
    order = _record(identity, 65536)
    linked, private = {}, {}
    records = None
    for name in views.required_views(task):
        if not name or Path(name).name != name:
            raise ValueError(f'Invalid view name for {task}')
        path = folder / f'{name}.npy'
        if path.is_symlink():
            target = Path(os.readlink(path))
            if (not shared or name == 'pdv' or path.lstat().st_nlink != 1
                    or target != shared / 'rep_cache' / folder.name / path.name):
                raise ValueError(f'Unexpected shared view at {path}')
            storage.file(target)
            storage.file(target.parent / '_identity.json')
            if records is None:
                records = json.loads(_record(folder / '_linked_views.json', 2 ** 20))
            original, _ = views._source(path)
            if (original != target or not isinstance(records, dict)
                    or records.get(path.name) != views._source_record(target)):
                raise ValueError(f'Changed source record for {path}')
            linked[path.name] = records[path.name]
        else:
            marker = _record(path.with_suffix('.build.json'), 4096)
            private[path.name] = views._stamp(storage.file(path)), marker
    if views.check_complete(cache, task) != views._read(identity, order):
        raise ValueError(f'Changed sample order at {identity}')
    return order, linked, private


def _copy_private(source, target, identity, marker):
    import numpy as np

    with storage.open_file(source, 'rb') as src, storage.open_file(target, 'xb') as dest:
        shutil.copyfileobj(src, dest, length=1024 * 1024)
    # Hash the actual copy against the original builder's digest. Only the
    # file identity changes when publishing identical contents in another run.
    values = np.load(target, mmap_mode='r', allow_pickle=False)
    views.check_vector(target, values, identity['n_rows'])
    record = views.private_build_record(target, target, values, identity, None)
    expected = json.loads(marker)
    expected['file'] = list(views._stamp(target)[1:4])
    if json.loads(record) != expected:
        raise ValueError(f'Changed private view values or inputs at {source}')
    views.publish_private_record(target, record)


def copy_views(source_settings, isolated_settings, task):
    """Copy views for a registered pretraining prediction task."""
    if task not in plan.PRETRAINING_DATASETS:
        raise ValueError('Expected a registered pretraining prediction task')
    _copy_verified_views(source_settings, isolated_settings, task)


def _copy_verified_views(source_settings, isolated_settings, task):
    """The caller checks task eligibility. Publish only after both copies pass."""
    cache, dest, shared = _locations(source_settings, isolated_settings)
    folder = views.folder_name(task)
    source = cache / 'rep_cache' / folder
    snapshot = _snapshot(cache, shared, task)
    order, linked, private = snapshot
    identity = json.loads(order)
    with TemporaryDirectory(dir=dest, prefix='.pretraining_views_') as temp:
        stage = Path(temp)
        target = storage.directory(stage / 'rep_cache' / folder)
        views._write_record(target / '_identity.json', order)
        views._write_record(target / '_linked_views.json', json.dumps(linked, sort_keys=True).encode())
        for name, evidence in linked.items():
            (target / name).symlink_to(evidence[0])
        for name, (_, marker) in private.items():
            _copy_private(source / name, target / name, identity, marker)
        views.check_complete(stage, task)
        if (_snapshot(cache, shared, task) != snapshot
                or _locations(source_settings, isolated_settings) != (cache, dest, shared)):
            raise ValueError(f'Original views changed during the check for {task}')
        target.rename(dest / 'rep_cache' / folder)
