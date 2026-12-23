"""Check the failed QM9 conversions without loading any model weights."""
import pytest

from experiments.papers import check_qm9_selfies as check

sf = pytest.importorskip('selfies')
pytest.importorskip('rdkit')
CARBON = '[H][N-]C1=C([H])[CH+](C([H])([H])[H])ON=N1'
NITROGEN = '[H]C1=NC(N(=O)=O)=NO1'


@pytest.mark.parametrize('original', [True, False])
def test_preserve_order_and_limits(original):
    before = sf.get_semantic_constraints()
    smiles = ['CO', CARBON, 'C', NITROGEN, 'O']
    ordinary, failed = check.ordinary(smiles)
    assert failed == [1, 3]
    assert ordinary == [sf.encoder('CO'), None, sf.encoder('C'), None, sf.encoder('O')]
    result = check.recover(smiles, failed, original_smiles=original)
    assert list(result) == failed and all(result.values())
    assert sf.get_semantic_constraints() == before
    assert check.ordinary(smiles) == (ordinary, failed)


def test_same_formula_different_structure_fails(monkeypatch):
    before = sf.get_semantic_constraints()
    monkeypatch.setattr(sf, 'decoder', lambda code: 'COC')
    with pytest.raises(ValueError, match='molecule index 0.*differs'):
        check.recover(['CCO'], [0], original_smiles=True)
    assert sf.get_semantic_constraints() == before


def test_unreadable_and_empty_conversions_fail(monkeypatch):
    before = sf.get_semantic_constraints()
    with pytest.raises(ValueError, match='molecule index 0'):
        check.recover([''], [0], original_smiles=True)
    assert sf.get_semantic_constraints() == before
    monkeypatch.setattr(sf, 'encoder', lambda *args, **kwargs: '')
    with pytest.raises(ValueError, match='Empty SELFIES'):
        check.ordinary(['C'])
