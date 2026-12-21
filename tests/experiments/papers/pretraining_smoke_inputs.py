"""Copy only the cached task inputs used by a pretraining worker check."""
import hashlib
import os
from pathlib import Path

from experiments.papers import ledger, molecular_cache, plan, pretraining_task_smiles
from experiments.papers import pretraining_storage as storage, representation_cache as views


def _names(task):
    if task not in plan.PRETRAINING_DATASETS:
        raise ValueError('Expected a registered pretraining prediction task')
    if task in molecular_cache.SOURCES:
        return (molecular_cache.SOURCES[task],)
    if task.startswith('adme_'):
        return ('polaris_adme_fang.csv',)
    if task == 'herg_ic50':
        from kirby.datasets.herg import HERG_IC50_TARGET
        return (f'chembl/chembl_raw_{HERG_IC50_TARGET}_IC50.csv',)
    if task.startswith('chembl_qsar_'):
        from kirby.datasets.chembl_qsar import TARGETS
        info = TARGETS[task.removeprefix('chembl_qsar_')]
        return tuple(f"chembl_qsar/{info['dir']}/{info[key]}" for key in ('compound_csv', 'mmp_csv'))
    if task == 'qm9':
        from kirby.datasets import qm9
        qm9._disable_broken_pyg_extensions()
        from torch_geometric.datasets import QM9

        # PyG declares the filename on the class. Avoid Dataset.__init__,
        # which can download structures or replace an existing processed file.
        names = object.__new__(QM9).processed_file_names
        if isinstance(names, str):
            names = [names]
        if not names or any(Path(n).name != n or not n.endswith('.pt') for n in names):
            raise ValueError('Unexpected processed QM9 filenames')
        return (*(f'QM9/processed/{name}' for name in names), 'valid_qm9_indices.pth')
    raise ValueError(f'No cached task inputs for {task}')


def _locations(settings):
    cache = Path(settings['cache_dir'])
    excluded = Path(ledger.search_cache(settings, plan.REPS_EXCLUDED_SEARCH))
    shared = Path(settings['shared_cache']) if settings.get('shared_cache') else None
    for folder in (cache / 'rep_cache', excluded, shared):
        if folder is not None and (not folder.is_absolute() or '..' in folder.parts
                                   or not storage.has_directory(folder)):
            raise ValueError(f'Expected an existing cache directory at {folder}')
    if shared and (shared.is_relative_to(cache.parent) or cache.parent.is_relative_to(shared)):
        raise ValueError('Use a separate shared cache for the pretraining check')
    views._check_link(cache / 'rep_cache', excluded)
    return cache, excluded, shared


def _files(excluded, shared, names, *, private=False):
    """Only ledger.prepare_cache's top-level link to the same shared name is valid."""
    result = {}
    for name in names:
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'Invalid cached input name {name}')
        top = excluded / rel.parts[0]
        path = excluded / rel
        if top.is_symlink():
            if (private or not shared or top.lstat().st_nlink != 1
                    or Path(os.readlink(top)) != shared / top.name):
                raise ValueError(f'Unexpected task input link at {top}')
            path = shared / rel
        elif not private and name == 'valid_qm9_indices.pth' and not path.exists():
            # Match kirby.datasets.qm9._valid_molecules. Make the fallback
            # explicit in the copy so the isolated check uses the same indices.
            from kirby.datasets import qm9
            path = Path(qm9.__file__).resolve().parents[3] / 'data' / name
        stamp = views._stamp(storage.file(path))
        if not stamp or not stamp[2]:
            raise ValueError(f'Missing or empty cached task input at {path}')
        result[name] = path, stamp
    return result


def _digest(path, out=None):
    digest = hashlib.sha256()
    with storage.open_file(path, 'rb') as src:
        while block := src.read(1024 * 1024):
            digest.update(block)
            if out is not None:
                out.write(block)
    return digest.hexdigest()


def _evidence(settings, task, *, check_order):
    names = _names(task)
    cache, excluded, shared = _locations(settings)
    private = bool(settings.get('worker_smoke'))
    files = _files(excluded, shared, names, private=private)
    if check_order:
        from experiments._shared import _rep_identity

        folder = cache / 'rep_cache' / views.folder_name(task)
        storage.file(folder / '_identity.json')
        smiles = pretraining_task_smiles.load(task, excluded)
        if views.build_order(folder, _rep_identity(smiles)) is None:
            raise ValueError(f'Missing original views for {task}')
    evidence = {name: (stamp[2], _digest(path)) for name, (path, stamp) in files.items()}
    if files != _files(excluded, shared, names, private=private):
        raise ValueError(f'Cached task inputs changed while checking {task}')
    return evidence


def snapshot(settings, task):
    """Return relative names mapped to (bytes, SHA256), and total bytes to copy."""
    evidence = _evidence(settings, task, check_order=True)
    return evidence, sum(size for size, _ in evidence.values())


def verify_files(settings, task, evidence):
    """Check the original or the isolated files without standardizing SMILES again."""
    actual = _evidence(settings, task, check_order=False)
    if (not isinstance(evidence, dict) or actual.keys() != evidence.keys()
            or any(evidence[name] not in (entry, list(entry)) for name, entry in actual.items())):
        raise ValueError(f'Changed task inputs for {task}')


def copy_inputs(original, isolated, task, evidence):
    """Give the isolated worker independent files, even when production uses links."""
    names = _names(task)
    cache, source, shared = _locations(original)
    other, target, target_shared = _locations(isolated)
    if (shared != target_shared or other.parent.is_relative_to(cache.parent)
            or cache.parent.is_relative_to(other.parent)):
        raise ValueError('Use separate runs with the same shared cache')
    if any(p.name != 'rep_cache' for p in target.iterdir()):
        raise ValueError(f'Expected an empty isolated search cache at {target}')
    files = _files(source, shared, names)
    if set(files) != set(evidence) or any(stamp[2] != evidence[name][0]
                                          for name, (_, stamp) in files.items()):
        raise ValueError(f'Different task inputs for {task}')
    for name, (path, stamp) in files.items():
        dest = target / name
        storage.directory(dest.parent)
        with storage.open_file(dest, 'xb') as out:
            digest = _digest(path, out)
        if ((stamp[2], digest) != evidence[name] or storage.file(dest).stat().st_size != stamp[2]
                or _digest(dest) != digest):
            raise ValueError(f'Task input changed during copy at {path}')
    if files != _files(source, shared, names):
        raise ValueError(f'Cached task inputs changed while copying {task}')
