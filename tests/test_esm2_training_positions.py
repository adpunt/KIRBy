"""Training-only IMGT entropy with deterministic stand-ins for ESM-2 and ANARCI."""
import hashlib

import numpy as np
import pytest

from kirby.representations import antibody as ab


HEAVY = ['A' * 21, 'A' * 20 + 'C', 'G' + 'A' * 20, 'A' * 21]
LIGHT = ['L' * 22, 'L' * 21 + 'G', 'L' * 20 + 'QL', 'L' * 22]


@pytest.fixture
def extracted(monkeypatch):
    calls = []

    def extract(sequences, batch_size=4, *, revision=None):
        calls.append(list(sequences))
        for seq in sequences:
            values = np.arange(len(seq), dtype=np.float32) + ord(seq[0])
            yield np.broadcast_to(values[:, None], (len(seq), 1280))

    monkeypatch.setattr(ab, '_entropy_revision', lambda: '1' * 40)
    monkeypatch.setattr(ab, '_iter_per_residue_esm2_chain', extract)
    monkeypatch.setattr(ab, 'get_imgt_position_map',
                        lambda seq: {i + 1: i for i in range(len(seq))})
    return calls


def test_table_matches_existing_fold_factory_and_preserves_order(extracted):
    table = ab.esm2_entropy_table(HEAVY, LIGHT)
    train, held = [1, 0, 1, 3], [2, 2, 0]
    vocab = table.vocabulary(train)
    assert len(vocab) == 40
    assert vocab[0] == ('H', 21) and vocab[20] == ('L', 22)
    all_rows = table.view(train)
    assert all_rows.shape == table.shape == (4, 2560) and all_rows.dtype == np.float32
    np.testing.assert_array_equal(table.view(train, held), all_rows[held])
    assert table.vocabulary([0, 2])[0] == ('H', 1)
    assert table.vocabulary([0, 2])[20] == ('L', 21)
    assert not np.array_equal(all_rows[0], table.view([0, 2], [0])[0])
    assert extracted == [list(dict.fromkeys(HEAVY + LIGHT))]
    reference = ab.make_esm2_entropy_factory(HEAVY, LIGHT)
    for rows, expected in zip((train, held), reference(train, held, None)):
        np.testing.assert_array_equal(table.view(train, rows), expected)


def test_held_out_only_position_and_insertions_match_factory(monkeypatch, extracted):
    def positions(seq):
        # The extra residue at raw index 1 is an insertion with no separate IMGT number.
        mapping = {i: i for i in range(2, 22)}
        return {1: 0, **mapping} if seq[0] == 'G' else mapping

    monkeypatch.setattr(ab, 'get_imgt_position_map', positions)
    heavy = ['A' * 22, 'G' + 'A' * 21]
    table = ab.esm2_entropy_table(heavy, ['', ''])
    assert ('H', 1) not in table.vocabulary([0])
    actual = table.view([0], [1])
    assert actual.shape == (1, 1280)
    # Unseen position 1 ties the zero-entropy positions and comes first.
    expected = ab.make_esm2_entropy_factory(heavy, [])([0], [1], None)[1]
    np.testing.assert_array_equal(actual, expected)


def test_cache_reopens_without_numbering_or_model_load(tmp_path, monkeypatch, extracted):
    table = ab.esm2_entropy_table(HEAVY, LIGHT, tmp_path)
    monkeypatch.setattr(ab, 'get_imgt_position_map', lambda _: pytest.fail('renumbered'))
    expected = table.view([1, 0], [2, 1])
    info = ab.esm2_entropy_cache_info(tmp_path)
    assert info['identity'] == table.identity
    assert info['width'] == 2560 and info['n_samples'] == 4
    assert info['order_sha1'] == hashlib.sha1(b''.join(
        f'{h}|{l}\x00'.encode() for h, l in zip(HEAVY, LIGHT))).hexdigest()
    assert ab.esm2_entropy_cache_exists(HEAVY, LIGHT, tmp_path)
    loaded = ab.esm2_entropy_table(HEAVY, LIGHT, tmp_path, read_only=True)
    assert loaded.identity == table.identity
    np.testing.assert_array_equal(loaded.view([1, 0], [2, 1]), expected)
    assert not ab.esm2_entropy_cache_exists(HEAVY[::-1], LIGHT, tmp_path)
    assert not ab.esm2_entropy_cache_exists(HEAVY, LIGHT[::-1], tmp_path)
    monkeypatch.setattr(ab, '_entropy_revision', lambda: '2' * 40)
    assert ab.esm2_entropy_cache_info(tmp_path) is None
    with pytest.raises(FileNotFoundError):
        ab.esm2_entropy_table(HEAVY, LIGHT, tmp_path, read_only=True)
    assert len(extracted) == 1


def test_failed_or_linked_build_never_publishes(tmp_path, monkeypatch, extracted):
    (tmp_path / 'link').symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match='private'):
        ab.esm2_entropy_table(HEAVY, None, tmp_path / 'link' / 'new')
    assert not (tmp_path / 'new').exists() and not extracted
    monkeypatch.setattr(ab, '_iter_per_residue_esm2_chain',
                        lambda *args, **kwargs: [np.ones((20, 1280), np.float32)])
    with pytest.raises(ValueError, match='residue vectors'):
        ab.esm2_entropy_table(HEAVY, None, tmp_path)
    assert not list(tmp_path.glob('esm2-*'))
    monkeypatch.setattr(ab, 'get_imgt_position_map', lambda seq: {})
    with pytest.raises(ValueError, match='IMGT'):
        ab.esm2_entropy_table(HEAVY, None, tmp_path)


@pytest.mark.parametrize('filename', ['index.json', 'residues.npy', 'positions.json'])
def test_cache_refuses_changed_inputs(tmp_path, extracted, filename):
    ab.esm2_entropy_table(HEAVY, [], tmp_path)
    path = next(tmp_path.glob('esm2-*')) / filename
    with path.open('r+b') as data:
        data.write(b'X')
    assert not ab.esm2_entropy_cache_exists(HEAVY, [], tmp_path)
    assert ab.esm2_entropy_cache_info(tmp_path) is None
    with pytest.raises(ValueError):
        ab.esm2_entropy_table(HEAVY, [], tmp_path)
    assert len(extracted) == 1


def test_invalid_indices_are_rejected(extracted):
    table = ab.esm2_entropy_table(HEAVY, None)
    for bad in ([], [False], [-1], [len(HEAVY)], [0.5], [[0]]):
        with pytest.raises(ValueError):
            table.view(bad)
    with pytest.raises(ValueError):
        table.view([0], [-1])
