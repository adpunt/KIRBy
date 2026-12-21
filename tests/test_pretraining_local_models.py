"""Encoder discovery on empty synthetic weights and source files that must never run."""
from importlib import invalidate_caches
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE)]
from experiments.papers import pretraining_local_models as local


def put(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("raise AssertionError('encoder imported')")
    invalidate_caches()
    return path.resolve()


@pytest.fixture
def tree(tmp_path, monkeypatch):
    from kirby.representations import molecular
    home, base, packages, cwd = (tmp_path / p for p in ('home', 'models', 'packages', 'work/job'))
    for location in (home, base, packages, cwd):
        location.mkdir(parents=True)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('KIRBY_MODELS_DIR', str(base))
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(sys, 'path', [str(packages)])
    return SimpleNamespace(home=home, base=base, packages=packages, cwd=cwd)


def test_mhg_separate_source_and_weight_order(tree, monkeypatch):
    code = tree.home / 'repos/materials/models/mhg_model'
    loaded = put(code / 'load.py')
    sibling = put(code / 'layers.py')
    put(tree.home / 'materials/models/mhg_model/load.py')
    filename = 'materials.mhg-ged/mhggnn_pretrained_model_0724_2023.pickle'
    weights = put(tree.home / filename)
    put(tree.cwd.parent / filename)
    found = local.files('mhg_gnn')
    assert found == {'weights': weights, 'source/mhg_model/load.py': loaded,
                     'source/mhg_model/layers.py': sibling}
    monkeypatch.setitem(sys.modules, 'mhg_model.load', SimpleNamespace(__file__=loaded))
    local.check_loaded('mhg_gnn', found)
    monkeypatch.setitem(sys.modules, 'mhg_model.load', SimpleNamespace(__file__=sibling))
    with pytest.raises(ImportError):
        local.check_loaded('mhg_gnn', found)


def test_grover_priority_and_shadowing(tree, monkeypatch):
    root = tree.base / 'grover'
    put(root / 'grover/__init__.py')
    put(root / 'grover/data/__init__.py')
    put(root / 'grover/util/utils.py')
    put(tree.base / 'grover_large.pt')
    base = put(root / 'grover_base.pt')
    assert local.files('grover')['weights'] == base
    large = put(root / 'grover_large.pt')
    assert local.files('grover')['weights'] == large
    put(tree.packages / 'grover/__init__.py')
    monkeypatch.setattr(sys, 'path', [str(tree.packages), str(root)])
    with pytest.raises(ImportError, match='Different encoder package'):
        local.files('grover')


def test_mol2vec_cwd_priority_and_only_matching_sidecars(tree):
    put(tree.packages / 'mol2vec/features.py')
    put(tree.packages / 'gensim/models/word2vec.py')
    put(tree.packages / 'gensim/other.py')
    put(tree.cwd / 'tests/model_300dim.pkl')
    weights = put(tree.cwd.parent / 'model_300dim.pkl')
    sidecar = put(weights.with_name(weights.name + '.wv.vectors.npy'))
    put(weights.with_name('other.pkl.wv.vectors.npy'))
    found = local.files('mol2vec')
    assert found['weights'] == weights
    assert found['sidecar/' + sidecar.name] == sidecar
    assert len(found) == 4
    first = put(tree.cwd / 'model_300dim.pkl')
    assert local.files('mol2vec')['weights'] == first
    assert sidecar not in local.files('mol2vec').values()


def test_graphmvp_lookup_and_missing_package(tree, monkeypatch):
    root = tree.home / 'repos/GraphMVP'
    put(root / 'src_classification/unused.py')
    with pytest.raises(FileNotFoundError):
        local.files('graphmvp')
    put(root / 'checkpoints/GraphMVP.pth')
    weights = put(root / 'MoleculeSTM_weights/pretrained_GraphMVP/GraphMVP_G/model.pth')
    with pytest.raises(ImportError):
        local.files('graphmvp')
    features = put(tree.packages / 'ogb/utils/features.py')
    assert local.files('graphmvp') == {'weights': weights, 'source/ogb/utils/features.py': features}
    put(tree.base / 'ogb/utils/features.py')
    monkeypatch.setattr(sys, 'path', [str(tree.packages), str(tree.base)])
    with pytest.raises(ImportError, match='Ambiguous'):
        local.files('graphmvp')
