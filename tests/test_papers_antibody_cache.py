"""Synthetic antibody inputs and independent arrays only."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from experiments.papers import antibody_cache as cache


HEAVY = ['AC', 'DE']
LIGHT = ['FG', 'HI']
MUT = dict(chain='heavy', pos=1, wt_aa='V', mut_aa='C')


@pytest.mark.parametrize('name', ['esm3', 'esm3_cdr'])
def test_only_nonempty_earlier_embeddings_need_evidence(tmp_path, name):
    path = tmp_path / f'{name}.npy'
    values = np.ones((2, 3072))
    values[1, 1536:] = 0
    assert cache.rebuild_reason(path, values, HEAVY, LIGHT)
    assert cache.rebuild_reason(path, values, HEAVY, ['AC', '']) is None
    assert cache.rebuild_reason(path, values[:, :1536], HEAVY, ['', '']) is None
    values[0, 0] = np.nan
    assert cache.rebuild_reason(path, values, HEAVY, ['AC', ''])


def test_incomplete_old_structure_can_leave_valid_paratope_values(tmp_path):
    path = tmp_path / 'structural.npy'
    values = np.ones((2, 28))
    assert cache.rebuild_reason(path, values, HEAVY, LIGHT) is None
    values[1, :20] = 0
    assert cache.rebuild_reason(path, values, HEAVY, LIGHT)
    assert cache.rebuild_reason(tmp_path / 'aac.npy', values, HEAVY, LIGHT) is None


def test_saprot_requires_earlier_complete_prostt5_tokens(tmp_path):
    from kirby.representations.protein import _seq_hash
    path = tmp_path / 'rep_cache/example/saprot.npy'
    path.parent.mkdir(parents=True)
    values = np.ones((2, 2560))
    folder = tmp_path / 'prostt5_3di'
    folder.mkdir()
    tokens = [folder / f'{_seq_hash(seq)}.3di' for seq in HEAVY + LIGHT]
    for token in tokens:
        token.write_text('ab')
    np.save(path, values)
    assert cache.rebuild_reason(path, values, HEAVY, LIGHT) is None
    tokens[1].write_text('a#')
    path.touch()
    assert cache.rebuild_reason(path, values, HEAVY, LIGHT)
    tokens[1].unlink()
    assert cache.rebuild_reason(path, values, HEAVY, LIGHT)
    assert not tokens[1].exists()


def test_survey_name_uses_both_ordered_lists_without_writes(tmp_path):
    key = hashlib.sha256(b'AC\nDE\n\nFG\nHI').hexdigest()[:16]
    expected = tmp_path / 'reps' / f'ab_{key}' / 'aac.npy'
    assert cache.survey_path(tmp_path, HEAVY, LIGHT, 'aac') == expected
    assert cache.survey_path(tmp_path, HEAVY[::-1], LIGHT, 'aac') != expected
    assert cache.survey_path(tmp_path, HEAVY, LIGHT[::-1], 'aac') != expected
    assert (cache.survey_path(tmp_path, HEAVY, None, 'aac')
            == cache.survey_path(tmp_path, HEAVY, ['', ''], 'aac'))
    assert not (tmp_path / 'reps').exists()


@pytest.mark.parametrize('heavy, light, name', [
    ([], [], 'aac'), (HEAVY, LIGHT[:1], 'aac'), (['A\nB'], None, 'aac'),
    (HEAVY, [None, 'HI'], 'aac'), (HEAVY, LIGHT, '../aac'),
])
def test_invalid_survey_inputs(tmp_path, heavy, light, name):
    with pytest.raises(ValueError):
        cache.survey_path(tmp_path, heavy, light, name)


def test_identity_preserves_mutation_and_sample_order_and_source_fields():
    first = dict(MUT, pdb='ABCD')
    second = dict(chain='light', pos=0, wt_aa='N', mut_aa='F', experiment='x')
    identity = cache.mutation_identity(HEAVY, LIGHT, [[first, second], []])
    reordered = dict(reversed(list(first.items())))
    reordered['pos'] = np.int64(first['pos'])
    assert cache.mutation_identity(HEAVY, LIGHT, [[reordered, second], []]) == identity
    assert isinstance(reordered['pos'], np.int64)
    assert cache.mutation_identity(HEAVY, LIGHT, [[second, first], []]) != identity
    assert cache.mutation_identity(HEAVY, LIGHT, [[], [first, second]]) != identity
    assert cache.mutation_identity(HEAVY[::-1], LIGHT, [[first, second], []]) != identity
    assert cache.mutation_identity(HEAVY, LIGHT[::-1], [[first, second], []]) != identity
    for change in [dict(chain='light'), dict(pos=0), dict(wt_aa='D'),
                   dict(mut_aa='Y'), dict(pdb='XYZ')]:
        assert cache.mutation_identity(HEAVY, LIGHT, [[dict(first, **change), second], []]) != identity


def test_deletions_and_genuine_unmutated_samples():
    deletion = dict(MUT, pos=2, mut_aa='-')
    insertion = dict(MUT, wt_aa='-')
    assert (cache.mutation_identity(HEAVY, None, [[deletion], []])
            != cache.mutation_identity(HEAVY, None, [[insertion], []]))


@pytest.mark.parametrize('records', [
    None, [], [[], []], [[MUT]], [[MUT], None], [[MUT], ''], [[MUT], [None]],
    [[dict(MUT, chain='light')], []], [[dict(MUT, pos=2)], []],
    *[[[{k: v for k, v in MUT.items() if k != field}], []] for field in MUT],
    *[[[dict(MUT, **change)], []] for change in (
        dict(pos=True), dict(pos=0.5), dict(pos=-1), dict(chain='H'),
        dict(mut_aa=None), dict(wt_aa=''), dict(wt_aa='AB'), dict(pdb=float('nan')),
    )],
])
def test_incomplete_mutation_inputs_do_not_supply_an_identity(records):
    with pytest.raises(ValueError):
        cache.mutation_identity(HEAVY, None, records)


@pytest.fixture
def copies(tmp_path):
    values = np.array([[0.1, np.nan], [0.3, 0.4]], dtype=np.float32)
    source = tmp_path / 'rep_cache' / 'task' / 'aac.npy'
    source.parent.mkdir(parents=True)
    np.save(source, values)
    linked = tmp_path / 'run' / 'aac.npy'
    linked.parent.mkdir()
    linked.symlink_to(source)
    other = cache.survey_path(tmp_path, HEAVY, LIGHT, 'aac')
    other.parent.mkdir(parents=True)
    return linked, values, other


def test_comparison_uses_loader_precision_and_matching_nan_positions(tmp_path, copies):
    linked, values, other = copies
    earlier = np.array([[0.1, np.nan], [0.3, 0.4]], dtype=np.float64)
    np.save(other, earlier)
    original = {p: p.read_bytes() for p in (linked, other)}
    assert cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT[::-1])
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY[::-1], LIGHT)
    assert linked.is_symlink()
    assert {p: p.read_bytes() for p in original} == original
    earlier[-1, -1] = np.nextafter(values[-1, -1], np.float32(1))
    np.save(other, earlier)
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)


@pytest.mark.parametrize('array', [
    np.ones(2), np.ones((1, 2)), np.ones((2, 1)), np.zeros((2, 0)),
    np.full((2, 2), 'x'), np.array([[0.1, 0.0], [0.3, 0.4]]),
])
def test_incompatible_survey_file(tmp_path, copies, array):
    linked, values, other = copies
    np.save(other, array)
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)


def test_missing_or_invalid_files(tmp_path, copies):
    linked, values, other = copies
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)
    other.write_bytes(b'broken')
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)
    with other.open('wb') as stream:
        np.savez(stream, values)
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)
    np.save(other, values)
    assert not cache.matches_survey(tmp_path, linked, values[0], HEAVY, LIGHT)
    assert not cache.matches_survey(tmp_path, tmp_path / 'aac.npy', values, HEAVY, LIGHT)


def test_integer_views_preserve_exact_values(tmp_path, copies):
    linked, _, other = copies
    values = np.full((2, 1), 2**24, dtype=np.int32)
    np.save(linked.resolve(), values)
    np.save(other, values)
    assert cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)
    np.save(other, values + 1)
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)


@pytest.mark.parametrize('kind', ['hard', 'symbolic'])
def test_alias_is_not_independent(tmp_path, copies, kind, monkeypatch):
    linked, values, other = copies
    if kind == 'hard':
        import errno
        try:
            other.hardlink_to(linked.resolve())
        except OSError as exc:
            if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            # exFAT has no hard links. Model a second name for one inode.
            np.save(other, values)
            stamp = cache._stamp
            monkeypatch.setattr(cache, '_stamp', lambda p: stamp(linked if p == other else p))
    else:
        other.symlink_to(linked)
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)


@pytest.mark.parametrize('name', ['mutation_features', 'esm2_wt_delta', 'esm2_entropy_top20'])
def test_equal_values_cannot_prove_inputs_missing_from_the_survey_key(tmp_path, name):
    path = tmp_path / f'{name}.npy'
    other = cache.survey_path(tmp_path, HEAVY, LIGHT, name)
    other.parent.mkdir(parents=True)
    values = np.ones((2, 3))
    for p in (path, other):
        np.save(p, values)
    assert not cache.matches_survey(tmp_path, path, values, HEAVY, LIGHT)


@pytest.mark.parametrize('changed', ['source', 'survey'])
def test_change_during_comparison(tmp_path, copies, monkeypatch, changed):
    linked, values, other = copies
    np.save(other, values)
    path = linked if changed == 'source' else other
    stamp = cache._stamp
    before = stamp(path)
    after = (*before[:-1], before[-1] + 1)
    reads = iter([before, after])
    monkeypatch.setattr(cache, '_stamp', lambda p: next(reads) if Path(p) == path else stamp(p))
    assert not cache.matches_survey(tmp_path, linked, values, HEAVY, LIGHT)
