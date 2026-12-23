"""Check the failed QM9 conversions without loading any model weights."""
import pytest

from experiments.papers import check_qm9_selfies as check

sf = pytest.importorskip('selfies')
pytest.importorskip('rdkit')
CARBON = '[H][N-]C1=C([H])[CH+](C([H])([H])[H])ON=N1'
NITROGEN = '[H]C1=NC(N(=O)=O)=NO1'


@pytest.mark.parametrize('reason', ['libcufft.so.11: failed to map segment from shared object',
                                    'Missing processed QM9 inputs'])
def test_loader_errors_keep_the_cause(monkeypatch, tmp_path, reason):
    def fail(_):
        raise OSError(reason)
    monkeypatch.setattr(check, 'check', fail)
    with pytest.raises(SystemExit) as error:
        check.main(['--run', str(tmp_path)])
    assert reason in str(error.value)
    assert ('allocated ARC CPU' in str(error.value)) == ('libcufft' in reason)


def test_preserve_order_and_limits():
    before = sf.get_semantic_constraints()
    smiles = ['CO', CARBON, 'C', NITROGEN, 'O']
    ordinary, failed = check.ordinary(smiles)
    assert failed == [1, 3]
    assert ordinary == [sf.encoder('CO'), None, sf.encoder('C'), None, sf.encoder('O')]
    with pytest.raises(ValueError, match='Failed molecule indices'):
        check.verified(smiles)
    assert sf.get_semantic_constraints() == before
    assert check.ordinary(smiles) == (ordinary, failed)


def test_same_formula_different_structure_fails(monkeypatch):
    before = sf.get_semantic_constraints()
    monkeypatch.setattr(sf, 'decoder', lambda code: 'COC')
    with pytest.raises(ValueError, match='molecule index 0.*differs'):
        check.verified(['CCO'])
    assert sf.get_semantic_constraints() == before


def test_unreadable_and_empty_conversions_fail(monkeypatch):
    before = sf.get_semantic_constraints()
    with pytest.raises(ValueError, match=r'Failed molecule indices \[0\]'):
        check.verified([''])
    assert sf.get_semantic_constraints() == before
    monkeypatch.setattr(sf, 'encoder', lambda *args, **kwargs: '')
    with pytest.raises(ValueError, match='Empty SELFIES'):
        check.ordinary(['C'])


def test_stereochemistry_survives_a_conversion(monkeypatch):
    smiles = ['C[C@H](O)F', 'C[C@@H](O)F']
    assert check.verified(smiles) == [sf.encoder(text) for text in smiles]
    monkeypatch.setattr(sf, 'decoder', lambda code: smiles[1])
    with pytest.raises(ValueError, match='index 0.*differs'):
        check.verified(smiles)
