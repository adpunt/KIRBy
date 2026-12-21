"""Synthetic descriptor calculations. No cached arrays or real molecules."""
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from kirby.representations import molecular


FINGERPRINTS = {
    'ecfp4': 'GetMorganGenerator',
    'atom_pair': 'GetAtomPairGenerator',
    'top_torsion': 'GetTopologicalTorsionGenerator',
    'avalon': None,
}
SHAPES = {'coulomb_matrix': 50, 'usr': 12, 'usrcat': 60, 'pharmacophore3d': 49}
DESCRIPTORS = {**dict.fromkeys(FINGERPRINTS, 2048), **SHAPES}


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    # One atom before adding hydrogens, four after. Only the latter count
    # tells the USR descriptors whether they have enough atoms.
    before = SimpleNamespace(GetNumAtoms=lambda: 1)
    atom = SimpleNamespace(GetAtomicNum=lambda: 1)
    conf = SimpleNamespace(GetPositions=lambda: np.ones((4, 3)))
    after = SimpleNamespace(GetNumAtoms=lambda: 4, GetAtoms=lambda: [atom] * 4,
                            GetConformer=Mock(return_value=conf), GetNumConformers=lambda: 1)
    parse = Mock(return_value=before)
    monkeypatch.setattr(molecular.Chem, 'MolFromSmiles', parse)
    monkeypatch.setattr(molecular.Chem, 'AddHs', Mock(return_value=after))
    monkeypatch.setattr(AllChem, 'EmbedMolecule', Mock(return_value=0))
    monkeypatch.setattr(AllChem, 'MMFFOptimizeMolecule', Mock(return_value=0))
    return SimpleNamespace(before=before, after=after, parse=parse)


def _calculation(monkeypatch, name):
    fn = Mock()
    if name == 'avalon':
        from rdkit.Avalon import pyAvalonTools
        monkeypatch.setattr(pyAvalonTools, 'GetAvalonFP', fn)
    elif name in FINGERPRINTS:
        monkeypatch.setattr(molecular.rdFingerprintGenerator, FINGERPRINTS[name],
                            lambda **kwargs: SimpleNamespace(GetFingerprint=fn))
    elif name == 'pharmacophore3d':
        monkeypatch.setattr(molecular, '_PHARM_FACTORY', SimpleNamespace(GetFeaturesForMol=fn))
    elif name == 'coulomb_matrix':
        monkeypatch.setattr(molecular.np.linalg, 'eigvalsh', fn)
    else:
        monkeypatch.setattr(rdMolDescriptors, 'Get' + name.upper(), fn)
    return fn


@pytest.mark.parametrize('name', DESCRIPTORS)
def test_calculation_failure_differs_from_a_real_zero(inputs, monkeypatch, name):
    build = getattr(molecular, 'create_' + name)
    calculate = _calculation(monkeypatch, name)
    zero = [] if name == 'pharmacophore3d' else np.zeros(DESCRIPTORS[name])
    error = RuntimeError('calculation failed')
    calculate.side_effect = [zero, error]
    with pytest.raises(ValueError, match=f'{name}.*molecule index 1') as caught:
        build(['first', 'second'])
    assert caught.value.__cause__ is error

    calculate.side_effect = [zero]
    result = build(['first'])
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.zeros((1, DESCRIPTORS[name])))

    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    calculate.side_effect = [error]
    np.testing.assert_array_equal(build(['second']), result)


@pytest.mark.parametrize('name', DESCRIPTORS)
@pytest.mark.parametrize('invalid', [None, RuntimeError('parse failed'),
                                     SimpleNamespace(GetNumAtoms=lambda: 0)])
def test_invalid_or_empty_input_stops_before_calculation(inputs, monkeypatch, name, invalid):
    fn = _calculation(monkeypatch, name)
    inputs.parse.side_effect = [invalid]
    with pytest.raises(ValueError, match=f'{name}.*molecule index 0') as caught:
        getattr(molecular, 'create_' + name)(['invalid'])
    if isinstance(invalid, Exception):
        assert caught.value.__cause__ is invalid
    fn.assert_not_called()


@pytest.mark.parametrize('name', SHAPES)
def test_no_conformer_after_both_embedding_attempts(inputs, monkeypatch, name):
    fn = _calculation(monkeypatch, name)
    AllChem.EmbedMolecule.return_value = -1
    result = getattr(molecular, 'create_' + name)(['first'])
    assert AllChem.EmbedMolecule.call_args_list == [
        call(inputs.after, randomSeed=42),
        call(inputs.after, useRandomCoords=True, randomSeed=42),
    ]
    np.testing.assert_array_equal(result, np.zeros((1, SHAPES[name])))
    fn.assert_not_called()


@pytest.mark.parametrize('name', ['usr', 'usrcat'])
def test_too_small_even_with_hydrogens(inputs, monkeypatch, name):
    fn = _calculation(monkeypatch, name)
    inputs.after.GetNumAtoms = lambda: 2
    result = getattr(molecular, 'create_' + name)(['first'])
    molecular.Chem.AddHs.assert_called_once_with(inputs.before)
    np.testing.assert_array_equal(result, np.zeros((1, SHAPES[name])))
    fn.assert_not_called()


def test_optional_optimization_failure_keeps_the_usable_conformer(inputs, monkeypatch):
    AllChem.MMFFOptimizeMolecule.side_effect = RuntimeError('no parameters')
    calculate = _calculation(monkeypatch, 'usr')
    calculate.return_value = np.arange(12)
    result = molecular.create_usr(['first'])
    AllChem.MMFFOptimizeMolecule.assert_called_once_with(inputs.after, maxIters=200)
    calculate.assert_called_once_with(inputs.after)
    np.testing.assert_array_equal(result, [np.arange(12)])


def test_existing_conformer_read_error_is_not_a_missing_conformer(inputs):
    error = RuntimeError('cannot read conformer')
    inputs.after.GetConformer.side_effect = error
    with pytest.raises(ValueError, match='coulomb_matrix.*molecule index 0') as caught:
        molecular.create_coulomb_matrix(['first'])
    assert caught.value.__cause__ is error
    inputs.after.GetNumConformers = lambda: 0
    np.testing.assert_array_equal(molecular.create_coulomb_matrix(['first']), np.zeros((1, 50)))


def test_failed_builder_does_not_reach_cache_write(inputs, monkeypatch, capsys):
    import find_best_hybrid_molecular as builder

    calculate = _calculation(monkeypatch, 'atom_pair')
    calculate.side_effect = [np.zeros(2048), RuntimeError('failed to score')]
    path = Mock()
    path.exists.return_value = False
    monkeypatch.setattr(builder, '_rep_cache_path', lambda *args: path)
    save = Mock()
    monkeypatch.setattr(builder.np, 'save', save)
    with pytest.raises(ValueError, match='No representations'):
        builder.get_representations(['first', 'second'], 'atom_pair')
    assert 'atom_pair failed at molecule index 1' in capsys.readouterr().out
    save.assert_not_called()


@pytest.mark.parametrize('name', ['maccs', 'pdv'])
def test_input_error_identifies_molecule_and_legacy_keeps_zero_row(inputs, monkeypatch, name):
    inputs.parse.return_value = None
    build = getattr(molecular, 'create_' + name)
    with pytest.raises(ValueError, match=f'{name}.*molecule index 0'):
        build(['invalid'])
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    width = 167 if name == 'maccs' else len(molecular.DEFAULT_DESCRIPTOR_LIST)
    np.testing.assert_array_equal(build(['invalid']), np.zeros((1, width)))


def test_maccs_zero_is_valid_and_legacy_calculation_errors_still_propagate(inputs, monkeypatch):
    error = RuntimeError('MACCS calculation failed')
    calculate = Mock(side_effect=[np.zeros(167), error, np.zeros(167), error])
    monkeypatch.setattr(molecular.MACCSkeys, 'GenMACCSKeys', calculate)
    with pytest.raises(ValueError, match='maccs.*molecule index 1') as caught:
        molecular.create_maccs(['first', 'second'])
    assert caught.value.__cause__ is error
    np.testing.assert_array_equal(molecular.create_maccs(['first']), np.zeros((1, 167)))
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    with pytest.raises(RuntimeError, match='MACCS calculation failed'):
        molecular.create_maccs(['second'])


def test_pdv_rechecks_only_exact_rdkit_error_values_before_rounding(inputs, monkeypatch):
    values = [0, -666, 777, 776.999999, -665.999999, np.nan, np.inf, -np.inf]
    names = [f'Synthetic{i}' for i in range(len(values))]
    functions = [Mock(return_value=value) for value in values]
    for name, fn in zip(names, functions):
        monkeypatch.setattr(Descriptors, name, fn, raising=False)
    result = molecular.create_pdv(['first'], names)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, [[0, -666, 777, 777, -666, 0, 0, 0]])
    assert [fn.call_count for fn in functions] == [1, 2, 2, 1, 1, 1, 1, 1]


def test_pdv_rejects_missing_function_but_legacy_retains_rdkit_output(inputs, monkeypatch):
    with pytest.raises(ValueError, match='pdv AbsentFunction.*molecule index 0') as caught:
        molecular.create_pdv(['invalid'], ['AbsentFunction'])
    assert isinstance(caught.value.__cause__, AttributeError)
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    np.testing.assert_array_equal(molecular.create_pdv(['invalid'], ['AbsentFunction']), [[777]])


@pytest.mark.parametrize('retry', [RuntimeError('descriptor failed'), 0.75])
def test_pdv_rejects_a_suppressed_error_even_if_the_second_call_succeeds(inputs, monkeypatch, retry):
    fn = Mock(side_effect=[0.5, RuntimeError('failed'), retry, RuntimeError('failed')])
    monkeypatch.setattr(Descriptors, 'Synthetic', fn, raising=False)
    with pytest.raises(ValueError, match='pdv Synthetic.*molecule index 1'):
        molecular.create_pdv(['first', 'second'], ['Synthetic'])
    assert fn.call_count == 3
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    np.testing.assert_array_equal(molecular.create_pdv(['second'], ['Synthetic']), [[-666]])
    assert fn.call_count == 4


def _isolated(symbol):
    atom = SimpleNamespace(GetSymbol=lambda: symbol, GetIdx=lambda: 0)
    return SimpleNamespace(GetNumAtoms=lambda: 1, GetNumBonds=lambda: 0,
                           GetAtoms=lambda: [atom], GetBonds=lambda: [])


@pytest.mark.parametrize('invalid', [None, RuntimeError('parse failed')])
def test_graph_kernel_never_shifts_a_later_histogram(inputs, invalid):
    first, last = _isolated('C'), _isolated('N')
    inputs.parse.side_effect = [first, invalid, last]
    with pytest.raises(ValueError, match='graph_kernel.*molecule index 1') as caught:
        molecular.create_graph_kernel(['first', 'bad', 'last'])
    if isinstance(invalid, Exception):
        assert caught.value.__cause__ is invalid
    assert inputs.parse.call_count == 2

    # With the original order restored, both isolated atoms contribute one
    # entry per iteration, including iteration zero.
    inputs.parse.side_effect = [first, last]
    rows, vocabulary = molecular.create_graph_kernel(['first', 'last'], return_vocabulary=True)
    labels = sorted(vocabulary)
    np.testing.assert_array_equal(rows.sum(axis=1), [6, 6])
    np.testing.assert_array_equal(rows[:, labels.index('0_C')], [1, 0])
    np.testing.assert_array_equal(rows[:, labels.index('0_N')], [0, 1])


def test_graph_kernel_cannot_emit_partial_histograms_after_an_atom_error(inputs):
    bad = _isolated('O')
    bad.GetAtoms = Mock(side_effect=RuntimeError('atom read failed'))
    inputs.parse.side_effect = [_isolated('C'), bad, _isolated('N')]
    with pytest.raises(RuntimeError, match='atom read failed'):
        molecular.create_graph_kernel(['first', 'bad', 'last'])
    assert inputs.parse.call_count == 2


def test_mordred_distinguishes_parse_failure_from_undefined_descriptors(inputs, monkeypatch):
    import pandas as pd

    calc = SimpleNamespace(pandas=Mock(return_value=pd.DataFrame([[0, 'missing', np.nan, 1.5]])))
    monkeypatch.setitem(sys.modules, 'mordred', SimpleNamespace(
        Calculator=Mock(return_value=calc), descriptors=object()))
    inputs.parse.side_effect = [inputs.before, None, inputs.before]
    with pytest.raises(ValueError, match='mordred.*molecule index 1'):
        molecular.create_mordred(['first', 'invalid'])
    calc.pandas.assert_not_called()
    result = molecular.create_mordred(['first'])
    np.testing.assert_array_equal(result, [[0, 0, 0, 1.5]])


@pytest.mark.parametrize('allocated, expected', [(None, 1), ('2', 2), ('8', 3)])
def test_mordred_respects_the_papers_cpu_allocation(inputs, monkeypatch, allocated, expected):
    import pandas as pd

    if allocated is None:
        monkeypatch.delenv('SLURM_CPUS_PER_TASK', raising=False)
    else:
        monkeypatch.setenv('SLURM_CPUS_PER_TASK', allocated)
    calc = SimpleNamespace(pandas=Mock(return_value=pd.DataFrame([[1.], [2.], [3.]])))
    monkeypatch.setitem(sys.modules, 'mordred', SimpleNamespace(
        Calculator=Mock(return_value=calc), descriptors=object()))
    inputs.parse.return_value = inputs.before
    result = molecular.create_mordred(['first', 'second', 'third'])
    assert calc.pandas.call_args.kwargs == {'nproc': expected}
    np.testing.assert_array_equal(result, [[1.], [2.], [3.]])


def test_mol2vec_parse_failure_stops_before_encoding(inputs, monkeypatch):
    import pandas.io.formats.format as fmt

    monkeypatch.setattr(fmt, 'get_adjustment', Mock(), raising=False)
    encode = Mock()
    monkeypatch.setitem(sys.modules, 'mol2vec.features', SimpleNamespace(
        MolSentence=Mock(), mol2alt_sentence=encode))
    monkeypatch.setitem(sys.modules, 'gensim.models', SimpleNamespace(word2vec=Mock()))
    monkeypatch.setattr(molecular, '_MOL2VEC_MODEL', SimpleNamespace(
        wv=SimpleNamespace(vector_size=2)))
    inputs.parse.return_value = None
    with pytest.raises(ValueError, match='mol2vec.*molecule index 0'):
        molecular.create_mol2vec(['invalid'])
    encode.assert_not_called()
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    np.testing.assert_array_equal(molecular.create_mol2vec(['invalid']), [[0, 0]])


@pytest.mark.parametrize('name', ['molclr', 'graphmvp'])
def test_invalid_graph_input_stops_before_a_dummy_graph(inputs, monkeypatch, name):
    # Test conversion without loading any model, checkpoint, torch or GPU.
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(molecular, 'os', SimpleNamespace(
        path=SimpleNamespace(join=os.path.join, exists=lambda _: True), environ=os.environ))
    monkeypatch.setattr(molecular, f'_{name.upper()}_MODEL', Mock())
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    data = Mock()
    monkeypatch.setitem(sys.modules, 'torch_geometric.data', SimpleNamespace(Data=data, Batch=Mock()))
    monkeypatch.setitem(sys.modules, 'ogb.utils.features', SimpleNamespace(
        atom_to_feature_vector=Mock(), bond_to_feature_vector=Mock()))
    inputs.parse.return_value = None
    with pytest.raises(ValueError, match=f'{name}.*molecule index 0'):
        getattr(molecular, 'create_' + name)(['invalid'], device='cpu', **{f'{name}_dir': 'mock'})
    data.assert_not_called()
