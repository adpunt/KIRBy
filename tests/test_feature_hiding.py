#!/usr/bin/env python3
"""Hiding entries of a feature matrix: the decided scheme, and the open settings.

What one test checks is named in its own docstring. The two things the file
exists for: the network's input is exactly twice the feature matrix's width,
with a hidden feature's slot holding 0.0 and its flag holding 1; and each of the
three settings the owner has not given a value raises an error that names the
setting rather than falling back to a value nobody chose.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from kirby.feature_hiding import (  # noqa: E402
    BINARY_FEATURE_HANDLING_CHOICES,
    LOSS_OVER_CHOICES,
    hidden_count_per_sample,
    hidden_feature_loss,
    hide_features,
    network_input,
)

N_SAMPLES = 12
N_FEATURES = 40


def a_matrix(n_samples=N_SAMPLES, n_features=N_FEATURES, seed=7):
    """A float matrix of samples by features with no entry equal to 0.0.

    Every entry is pushed away from zero so that a slot holding 0.0 after hiding
    can only have been hidden.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    X[np.abs(X) < 0.1] = 0.5
    return X


# ---------------------------------------------------------------- the scheme

def test_the_network_input_is_exactly_twice_the_matrix_width():
    """The feature values and then the flags, so 40 features give 80 inputs."""
    X = a_matrix()
    X_hidden, flags, _ = hide_features(
        X, np.random.default_rng(0), fraction_hidden=0.30)
    net_in = network_input(X_hidden, flags)
    assert net_in.shape == (N_SAMPLES, 2 * N_FEATURES)
    assert np.array_equal(net_in[:, :N_FEATURES], X_hidden)
    assert np.array_equal(net_in[:, N_FEATURES:], flags)


def test_every_hidden_slot_holds_exactly_zero_and_its_flag_is_one():
    """The decided scheme: a hidden feature's slot holds 0.0, 1 means hidden."""
    X = a_matrix()
    X_hidden, flags, hidden_index = hide_features(
        X, np.random.default_rng(1), fraction_hidden=0.30)
    assert hidden_index.any()
    assert np.all(X_hidden[hidden_index] == 0.0)
    assert np.all(flags[hidden_index] == 1.0)


def test_every_slot_not_hidden_keeps_its_value_and_its_flag_is_zero():
    """Nothing but the hidden entries is touched: no third case, no random value."""
    X = a_matrix()
    X_hidden, flags, hidden_index = hide_features(
        X, np.random.default_rng(2), fraction_hidden=0.30)
    kept = ~hidden_index
    assert kept.any()
    assert np.array_equal(X_hidden[kept], X[kept])
    assert np.all(flags[kept] == 0.0)
    # And the matrix passed in is not modified.
    assert np.array_equal(X, a_matrix())


def test_hiding_is_per_sample_so_two_samples_hide_different_features():
    """Each sample draws its own features, so the hidden index differs by sample."""
    X = a_matrix()
    _, _, hidden_index = hide_features(
        X, np.random.default_rng(3), fraction_hidden=0.30)
    distinct = {tuple(np.flatnonzero(row)) for row in hidden_index}
    assert len(distinct) > 1


# ------------------------------------------------------------ the count hidden

@pytest.mark.parametrize('fraction,n_features,expected', [
    (0.15, 100, 15),
    (0.30, 100, 30),
    (0.60, 100, 60),
    (0.15, 40, 6),     # 6.0 exactly
    (0.30, 40, 12),
    (0.60, 40, 24),
    (0.15, 10, 2),     # 1.5 rounds half up
    (0.30, 10, 3),
    (0.60, 10, 6),
    (0.15, 7, 1),      # 1.05 rounds down
    (0.30, 7, 2),      # 2.1 rounds down
    (0.60, 7, 4),      # 4.2 rounds down
])
def test_the_count_hidden_per_sample_matches_the_rounding_rule(
        fraction, n_features, expected):
    """floor(fraction * n_features + 0.5), and every sample hides that many."""
    assert hidden_count_per_sample(
        n_features, fraction_hidden=fraction) == expected
    X = a_matrix(n_samples=5, n_features=n_features)
    _, flags, hidden_index = hide_features(
        X, np.random.default_rng(4), fraction_hidden=fraction)
    per_sample = hidden_index.sum(axis=1)
    assert list(per_sample) == [expected] * 5
    assert list(flags.sum(axis=1)) == [float(expected)] * 5


def test_a_fraction_of_zero_hides_nothing_and_still_doubles_the_width():
    """Every feature keeps its value, every flag is 0, the input is 80 wide."""
    X = a_matrix()
    X_hidden, flags, hidden_index = hide_features(
        X, np.random.default_rng(5), fraction_hidden=0.0)
    assert not hidden_index.any()
    assert np.array_equal(X_hidden, X)
    assert np.all(flags == 0.0)
    assert network_input(X_hidden, flags).shape == (N_SAMPLES, 2 * N_FEATURES)


def test_a_fraction_of_one_hides_every_feature_of_every_sample():
    """Every slot holds 0.0 and every flag is 1."""
    X = a_matrix()
    X_hidden, flags, hidden_index = hide_features(
        X, np.random.default_rng(6), fraction_hidden=1.0)
    assert hidden_index.all()
    assert np.all(X_hidden == 0.0)
    assert np.all(flags == 1.0)


def test_a_fraction_that_rounds_to_no_hidden_feature_raises():
    """3 features at 0.15 rounds to 0, and hiding nothing is said out loud."""
    assert hidden_count_per_sample(3, fraction_hidden=0.15) == 0
    with pytest.raises(ValueError, match='rounds'):
        hide_features(a_matrix(n_samples=4, n_features=3),
                      np.random.default_rng(7), fraction_hidden=0.15)


# -------------------------------------------------------------- the generator

def test_the_same_seed_gives_the_same_result_and_another_seed_does_not():
    """The draw comes from the generator passed in, never a global one."""
    X = a_matrix()
    first = hide_features(X, np.random.default_rng(11), fraction_hidden=0.30)[2]
    again = hide_features(X, np.random.default_rng(11), fraction_hidden=0.30)[2]
    other = hide_features(X, np.random.default_rng(12), fraction_hidden=0.30)[2]
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_the_older_numpy_generator_also_works():
    """RandomState, which pretrain_chembl_dnn.py:125 uses, is accepted too."""
    X = a_matrix()
    first = hide_features(X, np.random.RandomState(11), fraction_hidden=0.30)[2]
    again = hide_features(X, np.random.RandomState(11), fraction_hidden=0.30)[2]
    assert np.array_equal(first, again)
    assert first.sum(axis=1).tolist() == [12] * N_SAMPLES


def test_no_generator_at_all_raises():
    """There is no fallback to a global random function."""
    with pytest.raises(ValueError, match='seeded random generator'):
        hide_features(a_matrix(), None, fraction_hidden=0.30)


# ----------------------------------------------------------- the open settings

def test_the_fraction_hidden_has_no_default_and_the_error_names_it():
    """Omitting it, and passing it as None from a null settings key, both raise."""
    X = a_matrix()
    with pytest.raises(TypeError, match='fraction_hidden'):
        hide_features(X, np.random.default_rng(0))
    with pytest.raises(ValueError, match='fraction_hidden'):
        hide_features(X, np.random.default_rng(0), fraction_hidden=None)
    with pytest.raises(TypeError, match='fraction_hidden'):
        hidden_count_per_sample(N_FEATURES)
    with pytest.raises(ValueError, match='fraction_hidden'):
        hidden_count_per_sample(N_FEATURES, fraction_hidden=None)


def test_the_two_loss_settings_have_no_default_and_the_errors_name_them():
    """loss_over and binary_feature_handling each raise naming themselves."""
    X = a_matrix()
    _, _, hidden_index = hide_features(
        X, np.random.default_rng(0), fraction_hidden=0.30)
    pred = np.zeros_like(X)

    with pytest.raises(TypeError, match='loss_over'):
        hidden_feature_loss(pred, X, hidden_index,
                            binary_feature_handling='one_term_for_every_feature')
    with pytest.raises(ValueError, match='loss_over'):
        hidden_feature_loss(pred, X, hidden_index, loss_over=None,
                            binary_feature_handling='one_term_for_every_feature')
    with pytest.raises(TypeError, match='binary_feature_handling'):
        hidden_feature_loss(pred, X, hidden_index,
                            loss_over='hidden_entries_only')
    with pytest.raises(ValueError, match='binary_feature_handling'):
        hidden_feature_loss(pred, X, hidden_index,
                            loss_over='hidden_entries_only',
                            binary_feature_handling=None)


@pytest.mark.parametrize('loss_over', LOSS_OVER_CHOICES)
@pytest.mark.parametrize('handling', BINARY_FEATURE_HANDLING_CHOICES)
def test_both_values_of_both_loss_settings_compute_a_number(loss_over, handling):
    """Neither setting is chosen here: all four combinations are provided."""
    rng = np.random.default_rng(21)
    X = np.hstack([
        rng.integers(0, 2, size=(N_SAMPLES, 10)).astype(np.float32),
        rng.normal(size=(N_SAMPLES, 10)).astype(np.float32),
    ])
    _, _, hidden_index = hide_features(
        X, np.random.default_rng(22), fraction_hidden=0.30)
    pred = rng.normal(size=X.shape).astype(np.float32)
    terms = hidden_feature_loss(pred, X, hidden_index, loss_over=loss_over,
                                binary_feature_handling=handling)
    if handling == 'one_term_for_every_feature':
        assert set(terms) == {'all_features', 'all_features_n'}
    else:
        assert set(terms) == {'binary_features', 'binary_features_n',
                              'real_valued_features', 'real_valued_features_n'}
    for name, value in terms.items():
        if name.endswith('_n'):
            assert value > 0
        else:
            assert np.isfinite(float(value))


# -------------------------------------------------------------------- the loss

def test_the_loss_over_hidden_entries_only_ignores_every_other_entry():
    """Changing a prediction at a slot that was not hidden leaves it unchanged."""
    X = a_matrix()
    _, _, hidden_index = hide_features(
        X, np.random.default_rng(31), fraction_hidden=0.30)
    pred = np.zeros_like(X)

    before = float(hidden_feature_loss(
        pred, X, hidden_index, loss_over='hidden_entries_only',
        binary_feature_handling='one_term_for_every_feature')['all_features'])

    pred_changed = pred.copy()
    pred_changed[~hidden_index] += 1000.0
    after = float(hidden_feature_loss(
        pred_changed, X, hidden_index, loss_over='hidden_entries_only',
        binary_feature_handling='one_term_for_every_feature')['all_features'])
    assert after == before

    # Over every entry the same change does move the number, which is what
    # tells the two values of the setting apart.
    over_everything = float(hidden_feature_loss(
        pred_changed, X, hidden_index, loss_over='every_entry',
        binary_feature_handling='one_term_for_every_feature')['all_features'])
    assert over_everything > before


def test_the_loss_over_hidden_entries_only_counts_the_hidden_entries():
    """The entries scored are exactly the hidden ones, 12 of 40 per sample."""
    X = a_matrix()
    _, _, hidden_index = hide_features(
        X, np.random.default_rng(32), fraction_hidden=0.30)
    terms = hidden_feature_loss(
        np.zeros_like(X), X, hidden_index, loss_over='hidden_entries_only',
        binary_feature_handling='one_term_for_every_feature')
    assert terms['all_features_n'] == N_SAMPLES * 12
    over_everything = hidden_feature_loss(
        np.zeros_like(X), X, hidden_index, loss_over='every_entry',
        binary_feature_handling='one_term_for_every_feature')
    assert over_everything['all_features_n'] == N_SAMPLES * N_FEATURES


def test_the_separate_terms_choice_uses_the_repository_rule_for_0_1_features():
    """The 0/1 features are the 10 the scaling rule marks, not a second rule."""
    from kirby.scaling import binary_feature_mask

    rng = np.random.default_rng(41)
    X = np.hstack([
        rng.integers(0, 2, size=(N_SAMPLES, 10)).astype(np.float32),
        rng.normal(size=(N_SAMPLES, 10)).astype(np.float32) + 5.0,
    ])
    assert binary_feature_mask(X).sum() == 10

    _, _, hidden_index = hide_features(
        X, np.random.default_rng(42), fraction_hidden=0.30)
    terms = hidden_feature_loss(
        np.zeros_like(X), X, hidden_index, loss_over='hidden_entries_only',
        binary_feature_handling='separate_terms')
    scored_binary = int((hidden_index[:, :10]).sum())
    scored_real = int((hidden_index[:, 10:]).sum())
    assert terms['binary_features_n'] == scored_binary
    assert terms['real_valued_features_n'] == scored_real
    # The two terms are returned apart and are not added together here.
    assert 'all_features' not in terms


def test_the_loss_backpropagates_to_the_network_output():
    """The terms are torch scalars, so a gradient reaches the predictions."""
    import torch

    X = a_matrix(n_samples=4, n_features=20)
    _, _, hidden_index = hide_features(
        X, np.random.default_rng(51), fraction_hidden=0.30)
    pred = torch.zeros(X.shape, requires_grad=True)
    terms = hidden_feature_loss(
        pred, X, hidden_index, loss_over='hidden_entries_only',
        binary_feature_handling='one_term_for_every_feature')
    terms['all_features'].backward()
    assert pred.grad is not None
    assert torch.all(pred.grad[torch.as_tensor(~hidden_index)] == 0.0)
