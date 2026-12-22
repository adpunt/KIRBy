"""Graph kernel features for each training split, with control SMILES only."""
import numpy as np
import pytest

from kirby.representations import molecular


def test_outer_and_inner_vocabularies_include_exact_five_percent(monkeypatch):
    # Nitrogen appears in 1 of 20 outer training molecules and 1 of 21 overall.
    # The inner training molecules contain no nitrogen.
    smiles = ['CC'] * 19 + ['CN', '[Na+]']
    outer = np.arange(20)
    inner = outer[:-1]
    table = molecular.graph_kernel_table(smiles)
    assert len(table) == len(smiles)
    assert '0_N' not in table.vocabulary(np.arange(len(smiles)))
    assert '0_N' in table.vocabulary(outer)
    assert '0_N' not in table.vocabulary(inner)

    for train in (outer, inner):
        _, labels = molecular.create_graph_kernel([smiles[i] for i in train], return_vocabulary=True)
        expected = molecular.create_graph_kernel(smiles, reference_vocabulary=labels)
        assert table.vocabulary(train) == tuple(sorted(labels))
        actual = table.view(train)
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, expected)
        assert not actual[-1].any()

    monkeypatch.setattr(molecular, '_descriptor_input', lambda *a: pytest.fail('Graph rebuilt'))
    ordered = [20, 19, 5, 19]
    np.testing.assert_array_equal(table.view(inner, ordered), table.view(inner)[ordered])
    assert table.view(outer, []).shape == (0, len(table.vocabulary(outer)))


def test_counts_use_molecule_presence_and_preserve_resampling():
    table = molecular.graph_kernel_table(['CC', 'N#N'], n_iter=1)
    # Either nitrogen atom gives the same feature. Both atoms belong to
    # one molecule, so 1 of 21 training samples remains below the cutoff.
    assert table.vocabulary([0] * 20 + [1]) == ('0_C', '1_C_C')
    repeated = [0] * 20 + [1, 1]
    assert table.vocabulary(repeated) == ('0_C', '0_N', '1_C_C', '1_N_N')
    np.testing.assert_array_equal(table.view(repeated), [[2, 0, 2, 0], [0, 2, 0, 2]])


def test_held_out_molecules_cannot_change_selected_graph_features():
    original = molecular.graph_kernel_table(['CCN', 'CCO', 'N#N'])
    changed = molecular.graph_kernel_table(['CCN', 'CCO', 'CCl'])
    train = [1, 0]
    assert original.vocabulary(train) == changed.vocabulary(train)
    np.testing.assert_array_equal(original.view(train, train), changed.view(train, train))


def test_invalid_molecules_and_indices_cannot_shift_training_samples(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'control')
    with pytest.raises(ValueError, match='graph_kernel.*molecule index 1'):
        molecular.graph_kernel_table(['CC', 'invalid', 'N#N'])
    table = molecular.graph_kernel_table(['CC', 'N#N'])
    with pytest.raises(ValueError, match='training molecules'):
        table.view([])
    for indices in ([-1], [2], [0.5], [[0]], [True]):
        with pytest.raises(ValueError):
            table.view(indices)
        with pytest.raises(ValueError):
            table.view([0], indices)
