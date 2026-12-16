"""A saved network records which features it was trained on, not only how many.

A pre-trained network's weights only mean anything on the features they were
trained on, and a hybrid's features are pairs of representation name and
feature index. The checkpoint used to record `input_dim` and one `rep_name`
string that nothing read, and loading compared widths alone, so two different
hybrids of the same width loaded into each other without a word. These check
the new key end to end: a checkpoint written with its feature choice and loaded
back, a second feature choice of the same width refused with the difference
named, an older checkpoint without the list still loading behind one printed
line, and the width check still firing.

The matrices here are random features of fixed widths, 24 molecules, and the
networks are two tiny hidden layers trained for two epochs: nothing here is a
statement about any score, and no dataset is opened. LIGHTGBM IS NOT REACHED BY
ANY TEST IN THIS FILE — it crashes this machine's Python — and nothing here
needs it, since the feature choices below are written by hand rather than
produced by a search.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
for p in (REPO / 'src', REPO / 'tests', REPO / 'tests' / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from kirby import stored_feature_choice as SFC                      # noqa: E402
from kirby.models.dnn_pretrained import PretrainedDNNRegressor      # noqa: E402

torch = pytest.importorskip('torch')

from experiments.pretrain_rep.pretrain_rep_model_transfer import (  # noqa: E402
    pretrain_dnn_on_matrix,
)

HIDDEN = (8, 4)

# Five features: three taken from repA, two from repB, in the feature order of
# the matrix apply_feature_selection builds.
CHOICE_A = [('repA', 0), ('repA', 3), ('repA', 7), ('repB', 1), ('repB', 2)]
# Same width, same representations, one different index in repA.
CHOICE_B = [('repA', 0), ('repA', 3), ('repA', 9), ('repB', 1), ('repB', 2)]
# Same width, same indices, the two blocks the other way round.
CHOICE_REORDERED = [('repB', 1), ('repB', 2),
                    ('repA', 0), ('repA', 3), ('repA', 7)]
# Same width, but repB is not there at all.
CHOICE_OTHER_REP = [('repA', 0), ('repA', 3), ('repA', 7),
                    ('repC', 1), ('repC', 2)]

WIDTH = len(CHOICE_A)


def _molecules(n, width, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, width)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.7 * X[:, 1]
         + rng.normal(scale=0.05, size=n)).astype(np.float32)
    return X, y


def _write_network(tmp_path, name, feature_choice, width=WIDTH, seed=0):
    """Pre-train a tiny network on `width` features and return its file."""
    X, y = _molecules(24, width, seed)
    path = tmp_path / name
    pretrain_dnn_on_matrix(X, y, str(path), hidden_sizes=HIDDEN,
                           epochs=2, batch_size=8, patience=1, verbose=False,
                           feature_choice=feature_choice)
    return path


def _warning_lines(captured):
    return [line for line in captured.out.splitlines()
            if 'records width only' in line]


# ── what the pairs are ──────────────────────────────────────────────────────

def test_feature_pairs_follow_the_matrix_order():
    """One pair per feature, every representation's indices in the order
    feature_info holds them, donors after the base blocks."""
    feature_info = {
        'repA': {'selected_indices': np.array([0, 3, 7])},
        'allocation': {'repA': 3, 'repB': 2},
        'repB': {'selected_indices': np.array([1, 2])},
        'augmentation_info': {
            'repC': {'selected_indices': np.array([4])},
        },
    }
    assert SFC.feature_pairs(feature_info) == CHOICE_A + [('repC', 4)]
    assert SFC.one_representation_pairs('ecfp4', 3) == [
        ('ecfp4', 0), ('ecfp4', 1), ('ecfp4', 2)]


# ── 1. written and loaded ───────────────────────────────────────────────────

def test_written_network_round_trips(tmp_path, capsys):
    path = _write_network(tmp_path, 'with_choice.pt', CHOICE_A)

    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert SFC.CHECKPOINT_KEY in saved
    assert SFC.normalise_feature_pairs(saved[SFC.CHECKPOINT_KEY]) == CHOICE_A
    assert saved['input_dim'] == WIDTH

    X, y = _molecules(20, WIDTH, 7)
    model = PretrainedDNNRegressor(hidden_sizes=HIDDEN, pretrained_path=str(path),
                                   epochs=2, batch_size=8, patience=1,
                                   feature_choice=CHOICE_A)
    model.fit(X, y)
    assert len(model.predict(X)) == 20
    assert _warning_lines(capsys.readouterr()) == []


def test_a_feature_info_dict_is_accepted_as_the_feature_choice(tmp_path):
    """The same choice given as the feature_info a rebuild produced, not as
    pairs, loads the same network."""
    path = _write_network(tmp_path, 'from_feature_info.pt', CHOICE_A)
    feature_info = {
        'repA': {'selected_indices': np.array([0, 3, 7])},
        'repB': {'selected_indices': np.array([1, 2])},
    }
    X, y = _molecules(20, WIDTH, 11)
    model = PretrainedDNNRegressor(hidden_sizes=HIDDEN, pretrained_path=str(path),
                                   epochs=2, batch_size=8, patience=1,
                                   feature_choice=feature_info)
    model.fit(X, y)
    assert len(model.predict(X)) == 20


# ── 2. a different feature choice of the same width is refused ──────────────

def test_same_width_different_index_is_refused(tmp_path):
    path = _write_network(tmp_path, 'choice_a.pt', CHOICE_A)
    X, y = _molecules(20, WIDTH, 13)
    model = PretrainedDNNRegressor(hidden_sizes=HIDDEN, pretrained_path=str(path),
                                   epochs=2, batch_size=8, patience=1,
                                   feature_choice=CHOICE_B)
    with pytest.raises(ValueError) as excinfo:
        model.fit(X, y)
    message = str(excinfo.value)
    assert "'repA' has a different index list" in message
    assert '[7]' in message      # the index only the network has
    assert '[9]' in message      # the index only these features have


def test_same_width_missing_representation_is_refused(tmp_path):
    path = _write_network(tmp_path, 'choice_a2.pt', CHOICE_A)
    X, y = _molecules(20, WIDTH, 17)
    model = PretrainedDNNRegressor(hidden_sizes=HIDDEN, pretrained_path=str(path),
                                   epochs=2, batch_size=8, patience=1,
                                   feature_choice=CHOICE_OTHER_REP)
    with pytest.raises(ValueError) as excinfo:
        model.fit(X, y)
    message = str(excinfo.value)
    assert "trained on representation(s) ['repB']" in message
    assert "representation(s) ['repC'] that the network was not trained on" in message


def test_same_width_same_features_different_order_is_refused(tmp_path):
    path = _write_network(tmp_path, 'choice_a3.pt', CHOICE_A)
    X, y = _molecules(20, WIDTH, 19)
    model = PretrainedDNNRegressor(hidden_sizes=HIDDEN, pretrained_path=str(path),
                                   epochs=2, batch_size=8, patience=1,
                                   feature_choice=CHOICE_REORDERED)
    with pytest.raises(ValueError) as excinfo:
        model.fit(X, y)
    message = str(excinfo.value)
    assert 'different order' in message
    assert "feature 0 of the matrix is 'repB' index 1" in message


def test_the_same_choice_is_not_called_a_difference():
    assert SFC.describe_feature_pair_difference(CHOICE_A, list(CHOICE_A)) is None
    assert SFC.describe_feature_pair_difference(
        CHOICE_A, [[name, index] for name, index in CHOICE_A]) is None


# ── 3. an older file that records width only ────────────────────────────────

def test_older_network_without_the_list_loads_and_warns_once(tmp_path, capsys):
    path = _write_network(tmp_path, 'width_only.pt', None)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert SFC.CHECKPOINT_KEY not in saved

    X, y = _molecules(20, WIDTH, 23)
    model = PretrainedDNNRegressor(hidden_sizes=HIDDEN, pretrained_path=str(path),
                                   epochs=2, batch_size=8, patience=1,
                                   feature_choice=CHOICE_A)
    model.fit(X, y)
    assert len(model.predict(X)) == 20

    lines = _warning_lines(capsys.readouterr())
    assert len(lines) == 1
    assert str(path) in lines[0]
    assert f'{WIDTH} features' in lines[0]


def test_a_fit_that_names_no_features_says_so(tmp_path, capsys):
    path = _write_network(tmp_path, 'choice_a4.pt', CHOICE_A)
    X, y = _molecules(20, WIDTH, 29)
    model = PretrainedDNNRegressor(hidden_sizes=HIDDEN, pretrained_path=str(path),
                                   epochs=2, batch_size=8, patience=1)
    model.fit(X, y)
    lines = [line for line in capsys.readouterr().out.splitlines()
             if 'feature_choice=None' in line]
    assert len(lines) == 1


# ── 4. the width check still fires ──────────────────────────────────────────

def test_width_check_still_fires(tmp_path):
    path = _write_network(tmp_path, 'choice_a5.pt', CHOICE_A)
    wider = PretrainedDNNRegressor(hidden_sizes=HIDDEN, pretrained_path=str(path),
                                   epochs=2, batch_size=8, patience=1,
                                   feature_choice=CHOICE_A)
    net = wider._build_net(WIDTH + 4)
    with pytest.raises(ValueError) as excinfo:
        wider._load_pretrained(net, WIDTH + 4)
    assert f'input_dim={WIDTH}' in str(excinfo.value)

    X, y = _molecules(20, WIDTH + 4, 31)
    with pytest.raises(ValueError):
        wider.fit(X, y)


def test_a_feature_choice_wider_than_the_matrix_is_not_written(tmp_path):
    X, y = _molecules(24, WIDTH, 37)
    path = tmp_path / 'never_written.pt'
    with pytest.raises(ValueError) as excinfo:
        pretrain_dnn_on_matrix(X, y, str(path), hidden_sizes=HIDDEN,
                               epochs=2, batch_size=8, patience=1,
                               verbose=False,
                               feature_choice=CHOICE_A + [('repB', 5)])
    assert 'names 6 features' in str(excinfo.value)
    assert not path.exists()
