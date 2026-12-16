"""Synthetic SMI-TED batches. No real molecules, weights or encoder imports."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import pretraining_smited as smited
from kirby.representations import molecular


def fake_encoder(smiles):
    """Make every output depend on all other inputs in the same batch."""
    n = len(smiles)
    splits = n // 100 if n >= 100 else n
    batches = np.array_split(np.asarray(smiles, dtype=int), splits)
    return np.array([[x, batch[0], batch[-1], len(batch)] for batch in batches for x in batch],
                    dtype=np.float32)


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def normalize(value):
        calls.append(value)
        return None if value == 'invalid' else value

    monkeypatch.setattr(smited, '_normalizer', lambda: normalize)
    monkeypatch.setattr(molecular, 'create_smited', fake_encoder)
    return calls


@pytest.mark.parametrize('n', [1, 47, 99, 100, 199, 201, 599, 8567, 22192])
def test_matches_whole_list_including_invalid_positions(tmp_path, fake, n):
    smiles = [str(i) for i in range(n)]
    expected = fake_encoder(smiles)
    for position in [n, n // 2, 0]:
        smiles.insert(position, 'invalid')
        expected = np.insert(expected, position, np.nan, axis=0)
    make = smited.Builder(smiles, 4, tmp_path)
    for width in (97, 8192):
        got = np.vstack([make(slice(start, start + width))
                         for start in range(0, len(smiles), width)])
        assert got.dtype == np.float32
        np.testing.assert_array_equal(got, expected)
    assert np.isnan(make(slice(0, 1))).all()
    assert make(slice(1, 1)).shape == (0, 4)
    resumed = smited.Builder(smiles, 4, tmp_path)
    np.testing.assert_array_equal(resumed(slice(0, 100)), expected[:100])
    assert fake == smiles


def test_full_list_offsets():
    batches = np.diff(smited._boundaries(2_084_472))
    assert len(batches) == 20_844
    assert (batches[:72] == 101).all() and (batches[72:] == 100).all()
    batches = np.diff(smited._boundaries(11_000_000))
    assert len(batches) == 110_000 and (batches == 100).all()


def test_resume_interrupted_check_and_reject_different_list(tmp_path, fake, monkeypatch, capsys):
    monkeypatch.setattr(smited, '_CHECK', 3)
    names = ['0', 'invalid', '1', '2', '3', '4']
    original = smited._normalizer()

    def stop(value):
        if value == '3':
            raise RuntimeError('test interruption')
        return original(value)

    monkeypatch.setattr(smited, '_normalizer', lambda: stop)
    with pytest.raises(RuntimeError, match='interruption'):
        smited.Builder(names, 4, tmp_path)
    assert '3 of 6 molecules' in capsys.readouterr().out
    fake.clear()
    monkeypatch.setattr(smited, '_normalizer', lambda: original)
    smited.Builder(names, 4, tmp_path)
    assert fake == names[3:]
    assert '6 of 6 molecules' in capsys.readouterr().out
    with pytest.raises(ValueError, match='validity cache'):
        smited.Builder(names[::-1], 4, tmp_path)


def test_no_valid_molecules_or_wrong_width(tmp_path, fake):
    with pytest.raises(ValueError, match='valid molecule'):
        smited.Builder(['invalid'], 4, tmp_path / 'bad')
    make = smited.Builder(['1', '2'], 3, tmp_path)
    with pytest.raises(ValueError, match='shape'):
        make(slice(0, 2))


def test_version_resolves_encoder_without_loading_it(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_MODELS_DIR', str(tmp_path))
    root = tmp_path / 'materials/models/smi_ted'
    for parent in (root, root / 'inference'):
        package = parent / 'smi_ted_light'
        package.mkdir(parents=True)
        (package / 'load.py').write_text("raise RuntimeError('unexpected import')")
    source = root / 'smi_ted_light/load.py'
    assert smited._location()[1] == source.resolve()
    before = smited.version()
    source.write_text("raise RuntimeError('source changed')")
    assert smited.version() != before
