"""Check the comparison's cliff flags and two Spearman correlations."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.noise import cliff_rules
from experiments.similarity_metrics import simeval


@pytest.mark.parametrize('labels,similarity,expected', [
    ([0, 1, 2], .55, [True, False, True]),
    ([0, 1, 2], np.nextafter(.55, 0.), [False, False, False]),
    ([1, 1, 1], .55, [True, False, True]),
    ([1, 1, 1.5], .55, [True, False, True]),
])
def test_cliff_gap_matches_cliff_rules(labels, similarity, expected):
    y = np.array(labels)
    reference = np.eye(3)
    reference[0, 2] = reference[2, 0] = similarity
    original = reference.copy()
    gap, _ = cliff_rules.gap_mad_multiple(cliff_rules.CliffContext(y))
    flagged = simeval.cliff_ground_truth(reference, y)
    np.testing.assert_array_equal(flagged, (gap & (reference >= .55)).any(axis=1))
    np.testing.assert_array_equal(flagged, expected)
    np.testing.assert_array_equal(reference, original)


def test_zero_gap_never_includes_self_pairs():
    reference = np.full((3, 3), -1.)
    np.fill_diagonal(reference, 1.)
    assert not simeval.cliff_ground_truth(reference, np.ones(3), tan_thr=0.).any()


def test_knn_uses_average_ranks_and_preserves_rmse():
    # The four predictions are 1, 0, 2, 2. The two equal values share rank 3.5.
    x = np.array([0., 1., 5., 6.])
    distances = np.abs(x[:, None] - x)
    rho, negative_rmse = simeval.eval_knn_readacross(
        distances, np.array([0., 1., 2., 2.]), np.arange(4), k=1, n_splits=4)
    assert rho == pytest.approx(7 / 9)
    assert negative_rmse == pytest.approx(-np.sqrt(.5))
    rho, _ = simeval.eval_knn_readacross(
        distances, np.array([0., 1., 1., 2.]), np.arange(4), k=1, n_splits=4)
    assert rho == pytest.approx(0.)
    rho, negative_rmse = simeval.eval_knn_readacross(
        distances, np.ones(4), np.arange(4), k=1, n_splits=4)
    assert np.isnan(rho) and negative_rmse == 0.


def test_agreement_uses_tanimoto_distance_and_keeps_undefined_correlations():
    x = np.array([0., 1., 1., 2.])
    distances = np.abs(x[:, None] - x)
    reference = 1. - distances / 2.
    agreement = simeval.diag_ecfp_agreement
    assert agreement(distances, reference, seed=5, n_pairs=100) == pytest.approx(1.)
    assert np.isnan(agreement(distances, np.ones_like(reference)))
    assert np.isnan(agreement(np.zeros_like(distances), reference))
    assert np.isnan(agreement(distances, reference, n_pairs=1))
    assert np.isnan(agreement(distances, np.full_like(reference, np.nan)))
