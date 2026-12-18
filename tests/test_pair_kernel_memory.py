"""Synthetic checks for the matched molecular pair kernel and its SVM."""
import weakref

import numpy as np
import pytest
from sklearn import svm

from experiments.cliffs import cliff_classifiers as cc


def _fragments(n, seed):
    rng = np.random.default_rng(seed)
    parts = {}
    for key in ('core', 'sub_i', 'sub_j'):
        bits = rng.integers(0, 2, (n, cc.FRAGMENT_BITS), dtype=np.uint8)
        bits[:1] = 0
        parts[key] = bits.astype(np.float32)
    return parts


def _original_kernel(a, b):
    t = cc.tanimoto_kernel
    core = t(a['core'], b['core'])
    straight = t(a['sub_i'], b['sub_i']) * t(a['sub_j'], b['sub_j'])
    crossed = t(a['sub_i'], b['sub_j']) * t(a['sub_j'], b['sub_i'])
    return core * 0.5 * (straight + crossed)


def test_mmp_training_matrix_bytes():
    assert cc.mmp_training_matrix_bytes(0) == 0
    assert cc.mmp_training_matrix_bytes(20_234) == 3_275_318_048
    assert cc.mmp_training_matrix_bytes(np.int64(2**31)) == 2**65
    with pytest.raises(ValueError):
        cc.mmp_training_matrix_bytes(-1)
    with pytest.raises(TypeError):
        cc.mmp_training_matrix_bytes(1.5)


def test_memory_shortage_is_reported_before_allocating(monkeypatch):
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '65536')
    cc.check_mmp_memory(40542)
    with pytest.raises(MemoryError, match=r'306393 training pairs require 699\.44 GiB'):
        cc.check_mmp_memory(306393)
    monkeypatch.delenv('SLURM_MEM_PER_NODE')
    monkeypatch.setenv('SLURM_MEM_PER_CPU', '8192')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '8')
    with pytest.raises(MemoryError, match='Allocation 64 GiB'):
        cc.check_mmp_memory(306393)


@pytest.mark.parametrize('model,package,expected', [
    ('lightgbm', 'lightgbm', 'LGBMClassifier'), ('xgboost', 'xgboost', 'XGBClassifier')])
def test_reject_registry_substitutions_before_fitting(monkeypatch, model, package, expected):
    import sys
    from types import SimpleNamespace
    from experiments import _shared

    class Requested:
        pass

    monkeypatch.setitem(sys.modules, package, SimpleNamespace(**{expected: Requested}))
    monkeypatch.setattr(_shared, 'get_model_factories', lambda *a: {model: object})
    with pytest.raises(RuntimeError, match='Expected the'):
        cc.fit_pair_vector_model(model, np.eye(2), [0, 1], np.eye(2))


def test_only_tile_sized_tanimoto_arrays(monkeypatch):
    a, b = _fragments(9, 1), _fragments(7, 2)
    expected = _original_kernel(a, b)
    tanimoto = cc.tanimoto_kernel
    shapes = []

    def checked(left, right):
        shapes.append((len(left), len(right)))
        assert len(left) <= 4 and len(right) <= 4
        return tanimoto(left, right)

    monkeypatch.setattr(cc, '_MMP_TILE_SIZE', 4)
    monkeypatch.setattr(cc, 'tanimoto_kernel', checked)
    actual = cc.mmp_kernel(core_a=a['core'], sub_i_a=a['sub_i'], sub_j_a=a['sub_j'],
                           core_b=b['core'], sub_i_b=b['sub_i'], sub_j_b=b['sub_j'])
    assert (1, 3) in shapes
    assert actual.flags.c_contiguous and actual.dtype == np.float64
    assert actual.shape == expected.shape and actual.tobytes() == expected.tobytes()


def test_svc_scores_and_order_match_one_prediction(monkeypatch):
    train, test = _fragments(11, 3), _fragments(7, 4)
    y = np.arange(11) % 2
    reference = svm.SVC(kernel='precomputed', class_weight='balanced')
    reference.fit(_original_kernel(train, train), y)
    expected = reference.decision_function(_original_kernel(test, train))
    monkeypatch.setattr(cc, '_MMP_TILE_SIZE', 3)
    actual, c = cc.fit_mmp_kernel_svm(train=train, test=test, y_train=y)
    assert c == reference.C
    assert actual.shape == expected.shape and actual.tobytes() == expected.tobytes()


def test_release_previous_matrix_before_allocating_next(monkeypatch):
    train, test = _fragments(9, 5), _fragments(7, 6)
    original = cc.mmp_kernel
    matrices, sizes = [], []

    def tracked(*parts):
        assert all(ref() is None for ref in matrices)
        matrix = original(*parts)
        matrices.append(weakref.ref(matrix))
        sizes.append(matrix.shape)
        return matrix

    class ObservedSVC:
        C = 1.0

        def __init__(self, **kwargs):
            assert kwargs == dict(kernel='precomputed', class_weight='balanced')

        def fit(self, gram, y):
            assert gram.nbytes == cc.mmp_training_matrix_bytes(len(y))
            return self

        def decision_function(self, cross):
            return cross[:, 0]

    monkeypatch.setattr(cc, '_MMP_TILE_SIZE', 3)
    monkeypatch.setattr(cc, 'mmp_kernel', tracked)
    monkeypatch.setattr(svm, 'SVC', ObservedSVC)
    scores, _ = cc.fit_mmp_kernel_svm(train, test, np.arange(9) % 2)
    assert scores.shape == (7,)
    assert sizes == [(9, 9), (3, 9), (3, 9), (1, 9)]
    assert all(ref() is None for ref in matrices)


def test_input_and_fit_failures_propagate(monkeypatch):
    train, test = _fragments(8, 7), _fragments(6, 8)
    monkeypatch.setattr(cc, '_MMP_TILE_SIZE', 3)
    with pytest.raises(ValueError):
        cc.fit_mmp_kernel_svm(train, test, np.zeros(8))
    with pytest.raises(ValueError):
        cc.fit_mmp_kernel_svm(train, _fragments(0, 9), np.arange(8) % 2)
    test['sub_i'] = train['sub_i']
    with pytest.raises(ValueError, match='substituents'):
        cc.fit_mmp_kernel_svm(train, test, np.arange(8) % 2)


def test_prediction_failure_does_not_return_partial_scores(monkeypatch):
    train, test = _fragments(8, 10), _fragments(5, 11)
    original = svm.SVC.decision_function

    def fail_last(self, cross):
        if len(cross) == 2:
            raise MemoryError('last batch')
        return original(self, cross)

    monkeypatch.setattr(cc, '_MMP_TILE_SIZE', 3)
    monkeypatch.setattr(svm.SVC, 'decision_function', fail_last)
    with pytest.raises(MemoryError, match='last batch'):
        cc.fit_mmp_kernel_svm(train, test, np.arange(8) % 2)
