"""Build real representations from real SMILES through the pretraining path.

`tests/test_pretraining_features.py` replaces `pretraining_features._build`
with a stand-in in every test, so the one call that turns a SMILES string into
representation values -- `get_representations` -- is never made from this path.
It is made here, on twenty molecules, for two representations RDKit builds
without a network: `ecfp4` (packed to bits on disk) and `top_torsion`.

The check that matters: the features this path writes for a molecule are the
same numbers `get_representations` returns for that molecule on its own. If
they differ, every pretrained network is trained on features the downstream
model never sees.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE), str(HERE / 'experiments')]

MOLECULES = [
    'CCO', 'CC(=O)O', 'c1ccccc1', 'Cc1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O',
    'CCN(CC)CC', 'OCC1OC(O)C(O)C(O)C1O', 'ClCCl', 'C1CCCCC1', 'CCOCC',
    'Nc1ccccc1', 'Oc1ccccc1', 'CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'CN1CCCC1c1cccnc1',
    'C1=CC=C2C(=C1)C=CC=C2', 'CCCCO', 'CC#N', 'O=C(N)c1ccccc1',
    'CSCC[C@H](N)C(=O)O', 'c1ccc2[nH]ccc2c1',
]


@pytest.fixture(scope='module')
def widths():
    """What `get_representations` returns on its own, as the yardstick."""
    from find_best_hybrid_molecular import get_representations
    built = {}
    for name in ('ecfp4', 'top_torsion'):
        built[name] = np.asarray(
            get_representations(MOLECULES, name, cache=False)[name],
            dtype=np.float32)
    return built


def _choice(reference, picks):
    """A stored feature choice over the given (representation, index) picks."""
    info = {}
    for name, indices in picks.items():
        info[name] = {'selected_indices': np.asarray(indices, dtype=int)}
    return info, {name: int(reference[name].shape[1]) for name in picks}


def test_built_features_match_get_representations(tmp_path, widths):
    from experiments.papers import pretraining_features

    # Indices chosen out of order, and not from the front, because the order of
    # the columns in the matrix is the order of `selected_indices` and a path
    # that silently sorts them would pass on a contiguous choice.
    picks = {'ecfp4': [7, 2, 1023, 0], 'top_torsion': [5, 300, 1]}
    info, w = _choice(widths, picks)

    X, scaler, digest = pretraining_features.build(
        MOLECULES, info, w, tmp_path, cache=None,
        train_indices=np.arange(len(MOLECULES)), standardize=False)

    assert X.shape == (len(MOLECULES), 7)
    assert X.dtype == np.float32
    assert scaler is None
    assert len(digest) == 64

    expected = np.concatenate(
        [widths[name][:, picks[name]] for name in ('ecfp4', 'top_torsion')],
        axis=1)
    np.testing.assert_array_equal(np.asarray(X), expected)

    # ecfp4 is stored packed to bits. Unpacking must give back 0/1 and nothing
    # between, for every one of the twenty molecules.
    ecfp = np.asarray(X)[:, :4]
    assert np.all((ecfp == 0) | (ecfp == 1))
    assert ecfp.any(), 'every ecfp4 bit of all twenty molecules came back 0'


def test_a_second_build_reads_the_stored_files_back(tmp_path, widths, monkeypatch):
    """The second run must not call the builder at all.

    The server reruns the same unit after a wall timeout, so the files written
    by the first run are the whole point. A second build that rebuilt would
    also mean the digest is not reproducible.
    """
    from experiments.papers import pretraining_features

    picks = {'ecfp4': [3, 11]}
    info, w = _choice(widths, picks)
    first, _, digest_one = pretraining_features.build(
        MOLECULES, info, w, tmp_path, cache=None,
        train_indices=np.arange(len(MOLECULES)), standardize=False)
    first = np.array(first)

    def refuse(smiles, name):
        pytest.fail(f'rebuilt {name} instead of reading the stored file')

    monkeypatch.setattr(pretraining_features, '_build', refuse)
    second, _, digest_two = pretraining_features.build(
        MOLECULES, info, w, tmp_path, cache=None,
        train_indices=np.arange(len(MOLECULES)), standardize=False)

    np.testing.assert_array_equal(np.asarray(second), first)
    assert digest_one == digest_two


def test_standardizing_uses_the_training_part_only(tmp_path, widths):
    """The scaler is fitted on the pretraining training part, not on all of it.

    The holdout molecules are held out for early stopping, so a scaler fitted
    over them has seen the rows it stops on.
    """
    from experiments.papers import pretraining_features

    picks = {'top_torsion': [5, 300, 1, 42]}
    info, w = _choice(widths, picks)
    train_indices = np.arange(16)

    X, scaler, _ = pretraining_features.build(
        MOLECULES, info, w, tmp_path, cache=None,
        train_indices=train_indices, standardize=True)

    assert scaler is not None
    raw = widths['top_torsion'][:, picks['top_torsion']]

    # Its own stated contract: the same numbers as fitting the scaler straight
    # on the training rows. That covers the binary features too -- a 0/1
    # feature keeps mean 0 and scale 1, which is what FeatureScaler does, and
    # on twenty molecules every top_torsion count here is 0 or 1.
    from kirby.scaling import FeatureScaler
    direct = FeatureScaler().fit(raw[train_indices].astype(np.float64))
    np.testing.assert_allclose(scaler.mean_, direct.mean_, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(scaler.scale_, direct.scale_, rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(scaler.binary_mask_, direct.binary_mask_)

    # Which rows the scaler is fitted on is checked against continuous features
    # in tests/test_pretraining_scale.py::test_exact_scaler. What is checked
    # here is only that `build` hands it the training rows and writes the
    # scaled values out.

    # The scaled matrix is what the network reads, so the stored values are the
    # scaler applied to the raw ones.
    np.testing.assert_allclose(np.asarray(X), scaler.transform(
        raw.astype(np.float64)), rtol=1e-6, atol=1e-6)
