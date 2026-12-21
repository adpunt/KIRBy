"""Pair extraction, fingerprints and saved scores with synthetic inputs."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMMPA

from experiments.cliffs import cliff_classifiers as classifiers
from experiments.cliffs import cliff_pairs as pairs
from experiments.cliffs import pair_checkpoints as saved


def _mol(size):
    return SimpleNamespace(GetNumAtoms=lambda: size, GetNumHeavyAtoms=lambda: size)


@pytest.mark.parametrize('bad', [None, _mol(0), RuntimeError('parse failed')])
def test_invalid_source_or_fragment_stops_pair_build(monkeypatch, bad):
    parse = Mock(side_effect=[_mol(3), bad])
    monkeypatch.setattr(Chem, 'MolFromSmiles', parse)
    cut = Mock(return_value=[('', 'core.sub')])
    monkeypatch.setattr(rdMMPA, 'FragmentMol', cut)
    with pytest.raises(ValueError, match='molecule index 1'):
        pairs.build_pairs(['small', 'invalid'], [0., 1.])
    cut.assert_not_called()
    parse.side_effect = [_mol(6), _mol(4), bad]
    with pytest.raises(ValueError, match='molecule index 0'):
        pairs.build_pairs(['source'], [0.])


def test_failed_cut_differs_from_no_cuts(monkeypatch):
    monkeypatch.setattr(Chem, 'MolFromSmiles', lambda s: _mol(6))
    error = RuntimeError('fragment calculation failed')
    cut = Mock(side_effect=[(), error, [('', 'broken')], ()])
    monkeypatch.setattr(rdMMPA, 'FragmentMol', cut)
    with pytest.raises(ValueError, match='molecule index 1') as caught:
        pairs.build_pairs(['no cuts', 'failed'], [0., 1.])
    assert caught.value.__cause__ is error
    with pytest.raises(ValueError, match='cut 0'):
        pairs.build_pairs(['broken'], [0.])
    assert pairs.build_pairs(['no cuts'], [0.])['i'].size == 0


def test_single_cuts_keep_molecule_and_fragment_order(monkeypatch):
    sizes = {'core': 4, 'sub1': 2, 'sub2': 3}
    monkeypatch.setattr(Chem, 'MolFromSmiles', lambda s: _mol(sizes.get(s, 7)))
    cut = Mock(side_effect=[[('', 'core.sub1')], [('', 'sub2.core')]])
    monkeypatch.setattr(rdMMPA, 'FragmentMol', cut)
    result = pairs.build_pairs(['first', 'second'], [3., 1.])
    assert result['core'] == ['core']
    assert result['sub_i'] == ['sub1'] and result['sub_j'] == ['sub2']
    np.testing.assert_array_equal(result['delta'], [2.])


@pytest.mark.parametrize('bad', [None, _mol(0), RuntimeError('parse failed')])
def test_invalid_fingerprint_input_differs_from_valid_zero(monkeypatch, bad):
    parse = Mock(side_effect=[_mol(1), bad, _mol(1)])
    monkeypatch.setattr(Chem, 'MolFromSmiles', parse)
    generate = Mock(return_value=np.zeros(classifiers.FRAGMENT_BITS))
    generator = SimpleNamespace(GetFingerprintAsNumPy=generate)
    monkeypatch.setattr(rdFingerprintGenerator, 'GetMorganGenerator', lambda **kw: generator)
    with pytest.raises(ValueError, match='fragment index 1'):
        classifiers.fragment_fingerprints(['good', 'bad'])
    generate.assert_called_once()
    result = classifiers.fragment_fingerprints(['good', 'good'])
    assert generate.call_count == 2
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.zeros((2, classifiers.FRAGMENT_BITS)))
    assert classifiers.fragment_fingerprints([]).shape == (0, classifiers.FRAGMENT_BITS)


@pytest.mark.parametrize('bad', [np.zeros(1), np.full(classifiers.FRAGMENT_BITS, np.nan),
                                 np.full(classifiers.FRAGMENT_BITS, 2), RuntimeError('failed')])
def test_invalid_fingerprint_output_stops_calculation(monkeypatch, bad):
    monkeypatch.setattr(Chem, 'MolFromSmiles', lambda s: _mol(1))
    generator = SimpleNamespace(GetFingerprintAsNumPy=Mock(side_effect=[bad]))
    monkeypatch.setattr(rdFingerprintGenerator, 'GetMorganGenerator', lambda **kw: generator)
    with pytest.raises(ValueError, match='fragment index 0'):
        classifiers.fragment_fingerprints(['fragment'])


def _row(labels):
    return dict(target='A', fold=0, classifier_kind='twin', model='twin_network',
                representation='synthetic', pair_input='twin', potency_cutoff_log_units=2.,
                label_rule='threshold', held_out_group='neither_seen',
                **classifiers.scores(labels, labels, threshold=.5))


def _plan(row):
    key = saved.score_key(row)
    groups = [('A', 'neither_seen', row['n_pairs'], row['n_cliff_pairs'])]
    request = dict(axes={'pair_classifier_kinds': ['twin']}, inputs={'A': 'input-a'})
    return key, {key: groups}, request


def _complete(row, expected, request):
    record = saved.sealed(dict(target='A', _identity=request, rows=[row],
                               _expected_scores={'0': saved.coverage(expected)}))
    return saved.complete(record, request, 'A', [0])


@pytest.mark.parametrize('field,value', [
    ('balanced_accuracy', None), ('matthews_correlation', None), ('auroc', None),
    ('matthews_correlation', -2.), ('balanced_accuracy', True), ('auroc', 1.1),
    ('share_cliff_pairs', .25)])
def test_reject_incomplete_scores_before_save_on_retry_and_in_report(tmp_path, field, value):
    row = _row([0, 1])
    key, expected, request = _plan(row)
    assert _complete(row, expected, request)
    missing = row.copy()
    del missing[field]
    assert not _complete(missing, expected, request)
    bad = {**row, field: value}
    assert not _complete(bad, expected, request)
    path = tmp_path / 'fits.jsonl'
    fits = saved.Fits(path, request, 'A', 0, expected)
    with pytest.raises(ValueError, match='Incomplete'):
        fits.save(key, [bad])
    saved.append(path, saved.sealed(dict(request=fits.signature, key=key, scores=[bad])))
    restored = saved.Fits(path, request, 'A', 0, expected)
    assert restored.get(key) is None
    restored.save(key, [row])
    assert saved.Fits(path, request, 'A', 0, expected).get(key) == [row]


@pytest.mark.parametrize('labels', [[], [0, 0], [1, 1]])
def test_empty_and_one_class_groups_keep_undefined_metrics(labels):
    row = _row(labels)
    _, expected, request = _plan(row)
    assert _complete(row, expected, request)
    for field in ('matthews_correlation', 'balanced_accuracy', 'auroc'):
        assert row[field] is None
        assert not _complete({**row, field: 0.}, expected, request)


def test_two_class_auroc_error_is_visible(monkeypatch):
    from sklearn import metrics
    monkeypatch.setattr(metrics, 'roc_auc_score', Mock(side_effect=ValueError('AUROC failed')))
    with pytest.raises(ValueError, match='AUROC failed'):
        _row([0, 1])
