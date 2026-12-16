"""Pair comparisons keep both molecules and each fold separate."""
import json

import numpy as np
import pytest

from experiments.cliffs import cliff_sets as producer
from experiments.cliffs import definition_agreement as agreement
from experiments.cliffs.mmpdb_fragment import atom_order


@pytest.mark.parametrize('raw', ('[2,0,1,]', '[2,0,1]'))
def test_atom_order(raw):
    class Molecule:
        def GetProp(self, name):
            assert name == '_smilesAtomOutputOrder'
            return raw

        def GetNumAtoms(self):
            return 3

    assert atom_order(Molecule()) == [2, 0, 1]


def test_pair_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(agreement, 'EXTERNAL_DIR', tmp_path)
    smiles = ['C', 'CC', 'CO', 'N']
    train = [2, 0, 1]
    producer.save_matched_pairs(tmp_path, 'demo', smiles,
                                [(0, 1), (1, 2), (0, 2), (0, 3)])
    pairs = {(0, 'per_fold'): {'definition': (np.array([[1, 2], [0, 1]]), 2)}}
    np.savez_compressed(producer.pair_file(tmp_path, 'demo'),
                        **producer.pack_pairs(pairs))
    predictions = [
        {'fold': 0, 'smiles': ['CC', 'C'], 'cliff_pair': True},
        {'fold': 0, 'smiles': ['CO', 'CC'], 'cliff_pair': False},
        {'fold': 0, 'smiles': ['C', 'N'], 'cliff_pair': True},
        {'fold': 1, 'smiles': ['CC', 'C'], 'cliff_pair': False},
    ]
    name = 'dablander_2023'
    path = tmp_path / f'{name}__demo.json'
    path.write_text(json.dumps(dict(source=name, predictions=predictions)))
    records, out, n = agreement.compare_external_pairs(
        tmp_path, 'demo', smiles, [(0, train, [3])], ['per_fold'])
    assert n == 1
    assert records[1]['source'] == 'cuccarese_2026'
    assert not records[1]['available']
    result = json.loads(out.read_text())
    assert result['n_pairs_compared'] == 2
    assert result['n_pairs_with_no_prediction'] == 1
    assert result['n_predictions_outside_training_pairs'] == 1
    assert result['both'] == result['neither'] == 1
    assert result['matthews_correlation'] == 1.
    path.write_text(json.dumps(dict(source=name, predictions=predictions + [
        {'fold': 0, 'smiles': ['C', 'CC'], 'cliff_pair': False}])))
    with pytest.raises(ValueError, match='Duplicate'):
        agreement.read_external_pairs('demo', name)


def test_ambiguous_smiles():
    with pytest.raises(ValueError, match='Ambiguous'):
        agreement.match_predictions(['C', 'CO', 'C'], [(0, 1), (1, 2)],
                                    [0, 1, 2], {('C', 'CO'): True})


def test_reuse_structural_matches_only(tmp_path, monkeypatch):
    smiles = ['Cc1ccccc1', 'Clc1ccccc1']
    monkeypatch.setattr(producer.D, 'matched_pairs', lambda *args: [(0, 1, 3.)])
    data = {'smiles': smiles, 'labels': [0., 3.]}
    path = producer.prepare_matched_pairs(data, tmp_path, 'demo')
    assert path.is_file()
    monkeypatch.setattr(producer.D, 'matched_pairs', None)
    changed = {'smiles': smiles, 'labels': [0., 1.]}
    producer.prepare_matched_pairs(changed, tmp_path, 'demo')
    assert changed['mmp_pairs'] == [(0, 1, 1.)]
    with pytest.raises(ValueError, match='molecule order'):
        producer.prepare_matched_pairs(dict(smiles=smiles[::-1], labels=[1., 0.]),
                                       tmp_path, 'demo')
