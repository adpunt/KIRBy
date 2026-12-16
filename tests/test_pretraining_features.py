"""Disk and memory checks on artificial representations and molecule names."""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import pretraining_features as features
from kirby.hybrid import apply_feature_selection
from kirby.scaling import FeatureScaler


@pytest.fixture
def sample(monkeypatch, tmp_path):
    monkeypatch.setattr(features, '_BLOCK', 8)
    monkeypatch.setattr(features, '_builder_hash', lambda: 'test')
    names = [str(i) for i in range(21)]
    rng = np.random.RandomState(11)
    reps = dict(pdv=rng.normal(size=(21, 17)).astype('f'),
                ecfp4=rng.randint(2, size=(21, 15)).astype('f'))
    reps['pdv'][0, 2] = np.nan
    reps['pdv'][15, 3] = np.inf
    info = dict(ecfp4=dict(selected_indices=[8, 3]), pdv=dict(selected_indices=[3, 2, 7]),
                allocation={'pdv': 3, 'ecfp4': 2})
    widths = {k: x.shape[-1] for k, x in reps.items()}
    ids = rng.permutation(len(names))[:17]
    calls = []

    def builder(smiles, name):
        calls.append((tuple(smiles), name))
        assert len(smiles) <= 8
        return reps[name][np.asarray(smiles, int)]

    monkeypatch.setattr(features, '_build', builder)

    def run(scale=False):
        return features.build(names, info, widths, tmp_path, cache=tmp_path / 'other',
                              train_indices=ids, standardize=scale)

    return SimpleNamespace(run=run, info=info, calls=calls, reps=reps, names=names, widths=widths,
                           ids=ids, builder=builder, root=tmp_path)


@pytest.mark.parametrize('scale', [False, True])
def test_order_clipping_scaling_and_reuse(sample, scale):
    s = sample
    raw = apply_feature_selection(s.reps, s.info)
    a, scaler, digest = s.run(scale)
    assert isinstance(a, np.memmap) and not a.flags.writeable
    assert digest == hashlib.sha256(raw.tobytes()).hexdigest()
    assert len(s.calls) == 6
    expected = raw
    if scale:
        original = FeatureScaler().fit(raw[s.ids].astype(float))
        assert np.array_equal(scaler.mean_, original.mean_)
        expected = original.transform(raw.astype(float)).astype('f')
    else:
        assert scaler is None
    assert a.tobytes() == expected.tobytes()
    b, _, digest2 = s.run(scale)
    assert len(s.calls) == 6
    assert digest2 == digest and a.tobytes() == b.tobytes()
    s.names.reverse()
    c, _, digest3 = s.run(False)
    assert len(s.calls) == 12
    assert digest3 != digest and c.tobytes() == raw[::-1].tobytes()


def test_legacy_cache_matches_complete_list_and_stays_unchanged(sample):
    s = sample
    expected = hashlib.sha256('\n'.join(s.names).encode()).hexdigest()
    assert features._molecule_hash(s.names) == expected
    folder = s.root / 'other' / 'reps' / expected[:16]
    folder.mkdir(parents=True)
    path = folder / 'pdv.npy'
    np.save(path, s.reps['pdv'])
    stamp = path.stat().st_mtime_ns
    result, _, _ = s.run()
    assert result.tobytes() == apply_feature_selection(s.reps, s.info).tobytes()
    assert [name for _, name in s.calls] == ['ecfp4'] * 3
    assert stamp == path.stat().st_mtime_ns
    np.save(path, s.reps['pdv'][:-1])
    with pytest.raises(ValueError, match='needs 21 molecules'):
        s.run()


def test_smited_batches_match_selected_features_and_reuse(tmp_path, monkeypatch):
    from experiments.papers import pretraining_smited as smited
    from kirby.representations import molecular

    monkeypatch.setattr(features, '_builder_hash', lambda: 'test')
    monkeypatch.setattr(smited, 'version', lambda: 'test-encoder')
    monkeypatch.setattr(smited, '_normalizer', lambda: lambda s: None if s == 'invalid' else s)
    names = [str(i) for i in range(2 * features._BLOCK + 19)]
    names[features._BLOCK - 2] = 'invalid'
    names[features._BLOCK + 2] = 'invalid'
    calls = []

    def encoder(values):
        calls.append(len(values))
        parts = np.array_split(np.asarray(values, dtype=int), len(values) // 100)
        return np.array([[k, part[-1]] for part in parts for k in part], dtype='f')

    monkeypatch.setattr(molecular, 'create_smited', encoder)
    valid = np.asarray(names) != 'invalid'
    expected = np.full((len(names), 2), np.nan, dtype='f')
    expected[valid] = encoder(np.asarray(names)[valid])
    calls.clear()
    info = dict(smited=dict(selected_indices=[1, 0]), allocation={'smited': 2})
    reference = apply_feature_selection({'smited': expected}, info)
    for _ in range(2):
        got, _, digest = features.build(names, info, {'smited': 2}, tmp_path,
                                        cache=tmp_path / 'other', train_indices=np.where(valid)[0],
                                        standardize=False)
        np.testing.assert_array_equal(got, reference)
        assert digest == hashlib.sha256(reference.tobytes()).hexdigest()
        assert len(calls) == 3 and max(calls) < len(names)


def test_bad_fingerprint_and_short_representation_fail(sample, monkeypatch):
    sample.reps['ecfp4'][1, 2] = 0.5
    with pytest.raises(ValueError, match='Nonbinary'):
        sample.run()
    monkeypatch.setattr(features, '_build', lambda part, name: sample.builder(part, name)[:, :-1])
    with pytest.raises(ValueError, match='features'):
        sample.run()


def test_restart_and_damaged_file(sample, monkeypatch):
    s = sample

    def interrupted(part, name):
        if part[0] == '8':
            raise TimeoutError
        return s.builder(part, name)

    monkeypatch.setattr(features, '_build', interrupted)
    with pytest.raises(TimeoutError):
        s.run()
    assert len(s.calls) == 2
    monkeypatch.setattr(features, '_build', s.builder)
    s.run()
    assert len(s.calls) == 6
    path = next(s.root.rglob('0-8.npz'))
    path.write_bytes(b'not a representation')
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        s.run()
    assert len(s.calls) == 6


def test_feature_selection_changes_are_independent(sample):
    s = sample
    a, _, before = s.run()
    s.info['ecfp4']['selected_indices'].reverse()
    b, _, after = s.run()
    assert len(s.calls) == 6
    assert before != after and a.tobytes() != b.tobytes()
    s.info['pdv']['selected_indices'][1] = 17
    with pytest.raises(ValueError, match='outside'):
        s.run()


def test_low_disk_space_refuses_before_first_build(sample, monkeypatch):
    monkeypatch.setattr(features.shutil, 'disk_usage', lambda _: SimpleNamespace(free=1))
    with pytest.raises(OSError, match='bytes free'):
        sample.run()
    assert not sample.calls


def test_disk_reservation_refuses_a_quota_error_before_building(sample, monkeypatch):
    import errno
    def refuse(*args):
        raise OSError(errno.EDQUOT, 'quota')
    monkeypatch.setattr(features.os, 'posix_fallocate', refuse, raising=False)
    with pytest.raises(OSError, match='Cannot reserve') as exc:
        sample.run()
    assert exc.value.errno == errno.EDQUOT and sample.calls == []


@pytest.mark.parametrize('supported', [True, False])
def test_disk_reservation_preserves_output(sample, monkeypatch, supported):
    import errno
    def reserve(fd, start, size):
        assert start == 0 and size == 21 * 5 * 4
        if supported:
            features.os.ftruncate(fd, size)
        else:
            raise OSError(errno.EOPNOTSUPP, 'unsupported')
    monkeypatch.setattr(features.os, 'posix_fallocate', reserve, raising=False)
    result, _, _ = sample.run()
    np.testing.assert_array_equal(result, apply_feature_selection(sample.reps, sample.info))
