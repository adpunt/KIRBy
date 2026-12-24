"""Check ordered encoder inputs with synthetic molecules and no model downloads."""
import json

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import check_qm9_selfies as qm9, qm9_structures, representation_cache as views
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


def test_explicit_molclr_hydrogens_only_for_herg_blocking():
    assert views.molecular_input('herg', 'molclr') == {
        'explicit_hydrogens': True, 'atom_index': 'atomic_number_minus_one'}
    for task in ('herg_ki', 'herg_ic50', 'qm9', 'logd'):
        assert views.molecular_input(task, 'molclr') is None
    assert views.molecular_input('herg', 'graphmvp') is None


@pytest.mark.parametrize('values', [np.ones((1, 511)), np.full((1, 512), np.nan)])
def test_incomplete_molclr_view_fails_before_publication(values, monkeypatch):
    monkeypatch.setattr(molecular, 'create_molclr', lambda *args, **kwargs: values)
    with pytest.raises(ValueError, match='Incomplete hERG'):
        views.build_molecular_view('herg', 'molclr', ['C'])


def test_qm9_uses_only_verified_input_before_embedding(monkeypatch):
    sf = pytest.importorskip('selfies')
    smiles = ['C', 'C[C@H](O)F', 'CO', 'C[C@@H](O)F']
    order = _shared._rep_identity(smiles)
    monkeypatch.setattr(qm9_structures, 'ORDER', (len(smiles), order['sha1']))
    before = sf.get_semantic_constraints()

    def embed(values, failures, *, batch_size, device):
        assert sf.get_semantic_constraints() == before
        assert not failures and batch_size == 32 and device is None
        assert values == [sf.encoder(text) for text in smiles]
        return np.ones((4, 768))

    monkeypatch.setattr(molecular, '_embed_selformer', embed)
    assert qm9.build(smiles).shape == (4, 768)
    with pytest.raises(ValueError, match='ordered structures'):
        qm9.build(smiles[::-1])
    monkeypatch.setattr(molecular, '_embed_selformer', lambda *a, **kw: np.zeros((4, 768)))
    with pytest.raises(ValueError, match='Incomplete'):
        qm9.build(smiles)
    assert sf.get_semantic_constraints() == before


@pytest.mark.parametrize('task,name,option', [
    ('herg', 'molclr', 'HERG_EXPLICIT_HYDROGENS'),
    ('qm9', 'selformer', None),
])
def test_only_new_private_view_with_verified_inputs(tmp_path, monkeypatch, task, name, option):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    cache = tmp_path / 'cache' / 'rep_cache'
    monkeypatch.setattr(_shared, '_rep_cache_dir', lambda: cache)
    smiles = ['C', 'O']
    if task == 'qm9':
        monkeypatch.setattr(qm9_structures, 'ORDER', (2, _shared._rep_identity(smiles)['sha1']))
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
    if option:
        with monkeypatch.context() as unset:
            unset.setattr(views, option, None)
            with pytest.raises(ValueError, match='not been chosen'):
                views.build_molecular_view(task, name, smiles)
    values = np.ones((2, 768 if task == 'qm9' else 512), dtype=np.float32)
    def build(items, **kw):
        assert items == smiles and kw == ({'explicit_hydrogens': True} if option else {})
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
    if option:
        monkeypatch.setattr(views, option, False)
    else:
        monkeypatch.setattr(qm9_structures, 'SOURCE_SHA256', 'stale')
    with pytest.raises(ValueError, match='molecular inputs'):
        views.check_arrays(folder, [name])
    with pytest.raises(ValueError, match='molecular inputs'):
        views.load_view(path, _shared._rep_identity(smiles))
