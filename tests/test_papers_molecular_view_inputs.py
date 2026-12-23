"""Check ordered encoder inputs with synthetic molecules and no model downloads."""
import json

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import check_qm9_selfies as qm9, representation_cache as views
from kirby.representations import molecular


@pytest.mark.parametrize('explicit', [True, False])
def test_molclr_uses_atomic_numbers(explicit):
    from rdkit import Chem

    mol = Chem.MolFromSmiles('C[C@H](O)Cl')
    graph, features = molecular._molclr_atoms(mol, explicit_hydrogens=explicit)
    assert [x[0] for x in features[:4]] == [5, 5, 7, 16]
    assert features[1][1] in {1, 2}
    assert len(features) == graph.GetNumAtoms() == (9 if explicit else 4)
    assert all(x == [0, 0] for x in features[4:])
    with pytest.raises(ValueError, match='atom or chirality'):
        molecular._molclr_atoms(Chem.MolFromSmiles('*'), explicit_hydrogens=explicit)
    with pytest.raises(ValueError, match='explicit_hydrogens'):
        molecular._molclr_atoms(mol, explicit_hydrogens=None)


@pytest.mark.parametrize('values', [np.ones((1, 511)), np.full((1, 512), np.nan)])
def test_incomplete_molclr_view_fails_before_publication(values, monkeypatch):
    monkeypatch.setattr(views, 'HERG_EXPLICIT_HYDROGENS', True)
    monkeypatch.setattr(molecular, 'create_molclr', lambda *args, **kwargs: values)
    with pytest.raises(ValueError, match='Incomplete hERG'):
        views.build_molecular_view('herg', 'molclr', ['C'])


@pytest.mark.parametrize('original', [True, False])
def test_qm9_only_changes_failed_inputs_before_embedding(original, monkeypatch):
    sf = pytest.importorskip('selfies')
    smiles = ['C', '[H]C1=NC(N(=O)=O)=NO1', 'CO', '[H][N-]C1=C([H])[CH+](C([H])([H])[H])ON=N1']
    before = sf.get_semantic_constraints()
    def embed(values, failures, *, batch_size, device):
        assert sf.get_semantic_constraints() == before
        assert not failures and batch_size == 32 and device is None
        assert values[0::2] == [sf.encoder('C'), sf.encoder('CO')]
        assert values[1::2] == list(qm9.recover(smiles, [1, 3], original_smiles=original).values())
        return np.ones((4, 768))

    monkeypatch.setattr(molecular, '_embed_selformer', embed)
    assert qm9.build(smiles, original_smiles=original).shape == (4, 768)
    assert sf.get_semantic_constraints() == before


@pytest.mark.parametrize('task,name,option', [
    ('herg', 'molclr', 'HERG_EXPLICIT_HYDROGENS'),
    ('qm9', 'selformer', 'QM9_ORIGINAL_SMILES'),
])
def test_only_new_private_view_with_verified_inputs(tmp_path, monkeypatch, task, name, option):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    cache = tmp_path / 'cache' / 'rep_cache'
    monkeypatch.setattr(_shared, '_rep_cache_dir', lambda: cache)
    smiles = ['C', 'O']
    folder = cache / task
    path = folder / f'{name}.npy'
    folder.mkdir(parents=True)
    _shared._write_rep_identity_now(folder, smiles)
    old = tmp_path / path.name
    np.save(old, np.ones((2, 3)))
    path.symlink_to(old)
    (folder / '_linked_views.json').write_text(json.dumps({path.name: views._source_record(old)}))
    views.check_original_link(path)
    with pytest.raises(ValueError, match='private build'):
        views.load_view(path, _shared._rep_identity(smiles))
    path.unlink()
    monkeypatch.setattr(views, option, None)
    with pytest.raises(ValueError, match='not been chosen'):
        views.build_molecular_view(task, name, smiles)
    monkeypatch.setattr(views, option, False)
    values = np.ones((2, 768 if task == 'qm9' else 512), dtype=np.float32)
    def build(items, **kw):
        assert items == smiles and list(kw.values()) == [False]
        return values
    monkeypatch.setattr(qm9, 'build', build)
    monkeypatch.setattr(molecular, 'create_molclr', build)
    def wrong(*args):
        pytest.fail('The legacy conversion ran')
    loaded = _shared._cache_rep_dict(task, wrong, filter_names=[name],
                                     compute_subset_fn=wrong, identity=smiles)
    np.testing.assert_array_equal(loaded[name], values)
    views.check_arrays(folder, [name])
    assert not path.is_symlink()
    assert np.load(old).shape == (2, 3)
    monkeypatch.setattr(views, option, True)
    with pytest.raises(ValueError, match='molecular inputs'):
        views.check_arrays(folder, [name])
    with pytest.raises(ValueError, match='molecular inputs'):
        views.load_view(path, _shared._rep_identity(smiles))
