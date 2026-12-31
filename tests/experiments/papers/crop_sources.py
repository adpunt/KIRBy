"""Load only the checked model files from a local, pinned source tree."""
from contextlib import contextmanager
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType


def root(name):
    if not os.environ.get('KIRBY_CROP_SOURCES'):
        raise ValueError('Supply KIRBY_CROP_SOURCES for the Crop model sources')
    return Path(os.environ['KIRBY_CROP_SOURCES']) / name


def verify(path, digest):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'Unexpected Crop file contents at {path}')


@contextmanager
def modules(folder, files, digest):
    """The publications reuse top-level module names. Restore the caller's imports."""
    paths = [root(folder) / name for name in files]
    if hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest() != digest:
        raise ValueError(f'Unexpected source files for {folder}')
    names = [name[:-3].replace('/', '.') for name in files if name.endswith('.py')]
    packages = {parent for n in names for parent in n.split('.')[:1]}
    def covered(key):
        return key.split('.')[0] in packages
    previous = {k: v for k, v in sys.modules.items() if covered(k)}
    for key in previous:
        del sys.modules[key]
    try:
        loaded = {}
        for name in names:
            parts = name.split('.')
            for i in range(1, len(parts)):
                parent = '.'.join(parts[:i])
                if parent not in sys.modules:
                    package = ModuleType(parent)
                    package.__path__ = []
                    sys.modules[parent] = package
                    if i > 1:
                        setattr(sys.modules['.'.join(parts[:i-1])], parts[i-1], package)
            path = root(folder) / (name.replace('.', '/') + '.py')
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = loaded[name] = mod
            if len(parts) > 1:
                setattr(sys.modules['.'.join(parts[:-1])], parts[-1], mod)
            spec.loader.exec_module(mod)
        yield loaded
    finally:
        for key in list(sys.modules):
            if covered(key):
                sys.modules.pop(key)
        sys.modules.update(previous)
