"""Check agreement at the exact potency gap, including ties and repeats."""

import numpy as np
import pandas as pd
import pytest

from experiments.cliffs import cliff_sets, definitions, error_by_cliff_status
from experiments.noise import cliff_rules as cr
from kirby.datasets import chembl_qsar


def test_chEMBL_and_both_counting_paths_agree(monkeypatch):
    smiles = ['C', 'CC', 'CCC', 'CCCC']
    inputs = {
        'molecule_data_clean.csv': pd.DataFrame({
            'SMILES': smiles, 'Ki [nM]': [1, 10, 100, 1000]}),
        'MMP_data_clean.csv': pd.DataFrame({
            'smiles_1': [smiles[0]] * 3, 'smiles_2': smiles[1:]}),
    }
    monkeypatch.setattr(chembl_qsar, '_download_csv', lambda _, f: inputs[f])
    data = chembl_qsar.load_chembl_qsar()
    assert data['n_activity_cliffs'] == 2
    ctx = cr.CliffContext(data['labels'], mmp_pairs=data['mmp_pairs'])
    similarity, gap = cr.RULES['dablander']
    result = cr.cliff_sets(ctx, similarity, gap)
    assert result['n_cliff_pairs'] == 2
    assert result['gap_info']['n_half_cliff_pairs_dropped'] == 1
    swept, best, similar = definitions.sweep_one_similarity(ctx, similarity, [(gap, {})])
    _, _, cut, counts = swept[0]
    assert cut == 2.0
    assert counts['n_cliff_pairs'] == 2
    assert counts['n_cliff_molecules'] == 3
    np.testing.assert_array_equal(best >= cut, result['molecule_mask'])
    assert error_by_cliff_status.held_out_cliff_flag(
        ctx, [0], [2], similar, cut, 'same_as_training').tolist() == [True]
    assert error_by_cliff_status.held_out_cliff_flag(
        ctx, [1, 3], [0], similar, cut, 'two_similar_training_molecules').tolist() == [True]


def test_solved_gap_handles_ties_and_molecules_without_a_partner():
    ctx = cr.CliffContext([0, 2, 2, 2, 2, 0], mmp_pairs=[(0, 1), (0, 2), (3, 4)])
    similar, _ = cr.sim_mmp(ctx)
    curve = cr.gap_curve(ctx, similar)
    assert [x['n_cliff_molecules'] for x in curve] == [0, 3, 5]
    for item in curve:
        mask = similar & cr._far(ctx.gap_matrix, item['gap_cutoff_label_units'])
        assert mask.any(axis=1).sum() == item['n_cliff_molecules']
        assert not mask.diagonal().any()


@pytest.mark.parametrize('path,pack,load', [
    (cliff_sets.mask_file, cliff_sets.pack_masks, cliff_sets.load_masks),
    (cliff_sets.pair_file, cliff_sets.pack_pairs, cliff_sets.load_pairs),
])
def test_previous_counts_cannot_resume(tmp_path, path, pack, load):
    file = path(tmp_path, 'example')
    file.parent.mkdir()
    np.savez(file)
    with pytest.raises(ValueError, match='inclusive gaps'):
        load(tmp_path, 'example')
    np.savez(file, **pack({}))
    assert load(tmp_path, 'example') == {}
