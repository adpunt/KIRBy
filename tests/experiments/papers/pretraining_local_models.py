"""Locate the inputs used by the local molecular encoders without importing them."""
from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys


_IMPORTS = {
    'grover': ('grover.util.utils', 'grover.data'),
    'mhg_gnn': ('mhg_model.load',),
    'mol2vec': ('mol2vec.features', 'gensim.models.word2vec'),
    'graphmvp': ('ogb.utils.features',),
}


def _first(paths, marker=None):
    # Like molecular.py, stop on the first existing path. A broken installation
    # must not silently select another set of weights.
    for path in paths:
        candidate = path / marker if marker else path
        if candidate.exists():
            if (marker and candidate.is_dir()) or (not marker and candidate.is_file()):
                return path
            raise ValueError(f'Unexpected model path {candidate}')
    raise FileNotFoundError(f'Missing encoder inputs among {paths}')


def _sources(name, location=None):
    paths = list(sys.path)
    if location is not None and str(location) not in paths:
        paths.insert(0, str(location))
    result = {}
    for module in _IMPORTS[name]:
        package = module.split('.')[0]
        search = paths
        for i, part in enumerate(module.split('.')):
            spec = PathFinder.find_spec(part, search)
            if spec is None:
                raise ImportError(f'Missing encoder module {module}')
            search = list(spec.submodule_search_locations or ())
            if len(search) > 1:
                raise ImportError(f'Ambiguous encoder package {part}')
            if i == 0:
                if not search:
                    raise ImportError(f'Missing encoder package {package}')
                root = Path(search[0]).absolute()
                if name in ('mhg_gnn', 'grover') and root.resolve() != (location / package).resolve():
                    raise ImportError(f'Different encoder package at {root}')
                if package in ('grover', 'mhg_model', 'mol2vec'):
                    for path in sorted(root.rglob('*.py')):
                        result[f'source/{package}/{path.relative_to(root)}'] = path.resolve(strict=True)
            if spec.origin:
                source = Path(spec.origin).absolute()
                if source.suffix != '.py':
                    raise ImportError(f'Expected Python source for {module}')
                result[f'source/{package}/{source.relative_to(root)}'] = source.resolve(strict=True)
        if not spec.origin:
            raise ImportError(f'Missing encoder source for {module}')
    return result


def files(name):
    """Follow the default lookup order of create_<name> in molecular.py."""
    from kirby.representations.molecular import get_models_dir

    home = Path.home()
    repos = home / 'repos'
    installed = home / 'kirby_models'
    parent = Path('..')
    location = None
    if name == 'mhg_gnn':
        root = _first([p / 'materials' for p in (repos, home, parent, Path('../..'))],
                      'models/mhg_model')
        location = root / 'models'
        weights = _first([p / 'materials.mhg-ged' / 'mhggnn_pretrained_model_0724_2023.pickle'
                          for p in (repos, home, parent)])
    elif name == 'grover':
        base = Path(get_models_dir())
        location = _first([p / 'grover' for p in (base, repos, installed, home, parent)],
                          'grover/data')
        location = Path(os.path.abspath(location))
        weights = _first([p / f'grover_{size}.pt' for p in (location, base, repos / 'grover')
                          for size in ('large', 'base')])
    elif name == 'mol2vec':
        weights = _first([p / 'model_300dim.pkl' for p in
                          (Path('.'), parent, Path('tests'), parent / 'tests', home)])
    elif name == 'graphmvp':
        root = _first([p / 'GraphMVP' for p in (Path(get_models_dir()), repos, installed, parent)],
                      'src_classification')
        # The network is defined in molecular.py. The external repository
        # supplies weights, while OGB supplies atom and bond features.
        location = Path(os.path.abspath(root)) / 'src_classification'
        other = root / 'MoleculeSTM_weights/pretrained_GraphMVP'
        weights = _first([root / 'pretrained_models/GraphMVP.pth',
                          other / 'GraphMVP_C/model.pth', other / 'GraphMVP_G/model.pth',
                          root / 'checkpoints/GraphMVP.pth'])
    else:
        raise ValueError(f'Unknown local encoder {name}')
    result = _sources(name, location)
    if name == 'mol2vec':
        for sidecar in sorted(weights.parent.glob(weights.name + '.*')):
            if sidecar.suffix == '.npy':
                result['sidecar/' + sidecar.name] = sidecar.resolve(strict=True)
    result['weights'] = weights.resolve(strict=True)
    return result


def check_loaded(name, files):
    """Verify the modules actually imported by the builder against the recorded files."""
    for module in _IMPORTS[name]:
        path = getattr(sys.modules.get(module), '__file__', None)
        role = 'source/' + module.replace('.', '/')
        if not path or Path(path).resolve() not in (files.get(role + '.py'),
                                                  files.get(role + '/__init__.py')):
            raise ImportError(f'Unexpected loaded source for {module}')
