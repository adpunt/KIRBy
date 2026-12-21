"""Synthetic paired-chain evidence for the Paper 2 scaffold comparison."""
import json

import numpy as np
import pytest

from experiments.papers.scaffold_reference import report


def _change(chain, pos, wt, mutant):
    return {'chain': chain, 'pos': pos, 'wt_aa': wt, 'mut_aa': mutant}


def test_scaffold_complete_single_substitution_panel_and_order(capsys):
    alphabet = 'ACDEFGHIKLMNPQRSTVWY'
    heavy, light, mutations = [], [], []
    for aa in alphabet.replace('A', ''):
        heavy.append('QL' + aa)
        light.append('GT')
        mutations.append([_change('heavy', 2, 'A', aa)])
    for aa in alphabet.replace('G', ''):
        heavy.append('QLA')
        light.append(aa + 'T')
        mutations.append([_change('light', 0, 'G', aa)])
    data = dict(heavy_seqs=heavy, light_seqs=light, mutations=mutations,
                edit_distances=np.ones(38, dtype=int), wildtype_heavy='QLA', wildtype_light='GT')
    result = report(data)
    assert result['aligned'] and result['samples'] == 38
    for chain in ('heavy', 'light'):
        assert result[chain]['matches_loader_reference']
        assert result[chain]['mode_count'] == 19
    for method in ('whole_chain', 'consensus'):
        counts = result[method]
        assert (counts['unchanged'], counts['single'], counts['multiple']) == (0, 38, 0)
        assert counts['annotation_mismatches'] == counts['distance_mismatches'] == 0
        assert counts['single_positions'] == counts['positions_with_19_alternates'] == 2
    assert result['consensus']['reference_id'] == result['whole_chain']['reference_id']
    assert result['consensus']['widths'] == {'dphyschem': 5, 'dphyschem_pos': 25}
    assert result['consensus']['mode_difference_positions'] == {'heavy': [], 'light': []}
    reordered = report(dict(data, heavy_seqs=heavy[::-1], light_seqs=light[::-1],
                            mutations=mutations[::-1]))
    assert result['ordered_input_id'] != reordered['ordered_input_id']
    assert result['consensus'] == reordered['consensus']
    assert 'QLA' not in json.dumps(result)
    assert capsys.readouterr().out == ''


def test_scaffold_consensus_differs_from_the_most_frequent_chain():
    heavy = ['AA'] * 3 + ['CA'] * 2 + ['CC', 'CD']
    mutations = [[_change('heavy', i, 'A', aa) for i, aa in enumerate(h) if aa != 'A']
                 for h in heavy]
    result = report(dict(heavy_seqs=heavy, light_seqs=['G'] * len(heavy),
                         mutations=mutations, edit_distances=list(map(len, mutations))))
    mode, consensus = result['whole_chain'], result['consensus']
    assert mode['mutation_counts'] == {0: 3, 1: 2, 2: 2}
    assert consensus['mutation_counts'] == {0: 2, 1: 5}
    assert mode['annotation_mismatches'] == mode['distance_mismatches'] == 0
    assert consensus['annotation_mismatches'] == consensus['distance_mismatches'] == 7
    assert consensus['reference_id'] != mode['reference_id']
    assert consensus['mode_difference_positions'] == {'heavy': [0], 'light': []}


def test_scaffold_detects_wrong_residue_even_if_mutation_counts_agree():
    data = dict(heavy_seqs=['A', 'A', 'C'], light_seqs=['G'] * 3,
                wildtype_heavy='G', mutations=[[], [], [_change('heavy', 0, 'D', 'C')]],
                edit_distances=[0, 0, 1])
    result = report(data)
    assert not result['heavy']['matches_loader_reference']
    for method in ('whole_chain', 'consensus'):
        assert result[method]['annotation_mismatches'] == 1
        assert result[method]['distance_mismatches'] == 0


def test_scaffold_dropped_column_preserves_original_positions_and_reports_ties():
    result = report(dict(heavy_seqs=['AXC', 'AAD'], light_seqs=['G', 'G']))
    assert result['heavy']['nonstandard_residues'] == 1
    assert result['heavy']['nonstandard_positions'] == [1]
    assert result['heavy']['modes'] == 2
    writer = result['consensus']
    assert writer['dropped_positions'] == [1]
    assert writer['retained_positions'] == [0, 2, 3]
    assert writer['tied_positions'] == [2]
    assert writer['widths']['dphyschem_pos'] == 15
    assert writer['annotation_mismatches'] is None
    assert writer['distance_mismatches'] is None


def test_scaffold_missing_or_variable_chains_report_only_available_evidence():
    missing = report(dict(heavy_seqs=['A', 'A'], light_seqs=['', 'GT']))
    assert not missing['aligned']
    assert missing['light']['missing'] == 1
    assert not missing['consensus']['uses_light']
    assert missing['consensus']['widths']['dphyschem_pos'] == 5
    variable = report(dict(heavy_seqs=['A', 'AC'], light_seqs=['G', 'G']))
    assert not variable['aligned'] and variable['consensus'] is None
    shifted = report(dict(heavy_seqs=['A', 'AC'], light_seqs=['CG', 'G']))
    assert not shifted['aligned']
    assert 'reference_id' not in shifted['consensus']
    with pytest.raises(ValueError, match='matching light rows'):
        report(dict(heavy_seqs=['A', 'A'], light_seqs=['G']))
