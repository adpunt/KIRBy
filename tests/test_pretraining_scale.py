"""Compare the bounded calculation with the original scaler on synthetic features."""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE)]
from kirby.scaling import FeatureScaler
from experiments.papers.pretraining_scale import fit


@pytest.mark.parametrize('n,width', [(10, 1), (2, 10), (201, 25), (4107, 2000)])
def test_exact_scaler(tmp_path, n, width):
    rng = np.random.default_rng(45)
    path = tmp_path / 'features.bin'
    x = np.memmap(path, dtype=np.float32, mode='w+', shape=(n, width))
    x[:] = rng.standard_normal(x.shape, dtype=np.float32)
    rows = rng.permutation(n)[1:]
    held = list(set(range(n)) - set(rows))
    if width > 1:
        x[:, 0] = 0
        x[:, 1] = 1
        x[:, 2] = 7.0
        x[:, 3] = 1.e15
        x[rows[-1], 3] = np.nextafter(x[rows[-1], 3], np.float32(np.inf))
        x[:, 4] = rng.integers(0, 2, n)
        x[held, 4] = 2
        x[:, 5] *= np.float32(1.e30)
        x[:, 6] *= np.float32(1.e-30)
        x[:, 7] *= 10.**rng.integers(-12, 12, n)
        x[:, 8] = np.float32(-0.)
    x.flush()
    x = np.memmap(path, dtype=np.float32, mode='r', shape=(n, width))
    expected = FeatureScaler().fit(np.asarray(x[rows], dtype=np.float64))
    actual = fit(x, rows)
    assert isinstance(actual, FeatureScaler)
    for key in ('binary_mask_', 'mean_', 'scale_', 'var_', 'n_samples_seen_'):
        assert getattr(expected, key).tobytes() == getattr(actual, key).tobytes(), key
    for dtype in (np.float32, np.float64):
        probe = x[held + rows[:7].tolist()].astype(dtype)
        assert expected.transform(probe).tobytes() == actual.transform(probe).tobytes()


def test_invalid_rows_and_features():
    x = np.array([[1., 2.], [0., 4.], [np.nan, 0.]], dtype=np.float32)
    assert fit(x, [1, 0]).mean_.tolist() == [0., 3.]
    for indices in ([], [1, 2], [3], [-1], [[0]], [0.5]):
        with pytest.raises(ValueError):
            fit(x, indices)
