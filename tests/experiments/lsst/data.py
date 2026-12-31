"""Ordered UEA LSST curves shared by the direct and vector comparisons."""

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np


# The .ts files and both existing loaders are checked by verify.py.
DIGEST = "7b77cca2d78d0ec81f26bb83d806148bdbc78e019e6bf7bdf99824b44a6117b9"
N_TRAIN, N_TEST = 2459, 2466
LABELS = ("6", "15", "16", "42", "52", "53", "62", "64", "65", "67", "88", "90", "92", "95")


def load(root):
    """Read lsst.npz without resampling, scaling, filling or reordering curves.

    The archive gives no object identifier. A sample ID names the source file
    and the zero-based position of the curve in its data section.
    """
    from kirby.datasets.per_series import class_codes

    path = Path(root) / "lsst.npz"
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != DIGEST:
        raise ValueError(f"{path}: unexpected LSST SHA-256 {digest}. Verify against both .ts files.")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        X, raw, mask = data["X"], data["y"], data["is_train"]
    n = N_TRAIN + N_TEST
    if X.shape != (n, 6, 36) or X.dtype != np.float64 or not np.isfinite(X).all():
        raise ValueError("Expected finite LSST flux in source order (4925, 6, 36), float64")
    if mask.dtype != bool or not np.array_equal(mask, np.arange(n) < N_TRAIN):
        raise ValueError("Expected 2459 LSST training curves followed by 2466 test curves")
    y, labels = class_codes(raw)
    if tuple(labels) != LABELS or not np.array_equal(raw, np.asarray(LABELS)[y]):
        raise ValueError("Unexpected LSST labels or class order")
    ids = np.asarray([f"LSST_{part}.ts:{i}" for part, size in (("TRAIN", N_TRAIN), ("TEST", N_TEST))
                      for i in range(size)])
    return dict(X=np.ascontiguousarray(X.transpose(0, 2, 1)), y=y, labels=LABELS, ids=ids,
                groups=np.arange(n, dtype=np.int64), is_train=mask, digest=digest)


def accuracy(y_true, predicted):
    """Score decoded LSST class indices in the supplied held-out sample order."""
    from sklearn.metrics import accuracy_score

    y, p = np.asarray(y_true), np.asarray(predicted)
    if y.ndim != 1 or not y.size or y.shape != p.shape:
        raise ValueError("Expected one prediction per held-out LSST curve")
    for codes in (y, p):
        if codes.dtype.kind not in "iu" or codes.min() < 0 or codes.max() >= len(LABELS):
            raise ValueError("Expected LSST class indices 0 to 13")
    return float(accuracy_score(y, p))
