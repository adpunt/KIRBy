"""Compare early stopping splits on the verified QM9 sample without training a network."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _split(torch, model, samples, groups):
    # Each input contains only its sample number. Capture both matrices in
    # the real DNN fit and stop before creating the network or an optimiser.
    class SplitRead(Exception):
        pass

    matrices = []
    convert = torch.from_numpy

    def capture(array):
        if array.ndim == 2 and array.shape[1] == 1:
            matrices.append(array[:, 0].astype(int))
        return convert(array)

    indices = samples.astype(np.float32)
    with patch.object(torch, 'from_numpy', capture), patch.object(
            model, '_build_net', side_effect=SplitRead), pytest.raises(SplitRead):
        model.fit(indices[:, None], indices, groups=groups)
    assert len(matrices) == 2 and all(len(part) for part in matrices)
    assert np.array_equal(np.sort(np.concatenate(matrices)), np.sort(samples))
    return matrices


def test_qm9_dnn_early_stopping_and_outer_test_are_separate(monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('rdkit')
    import find_best_hybrid_molecular as loader
    from experiments.papers import qm9_structures
    from kirby.find_best_hybrid import get_model, nested_cv_outer_folds
    from kirby.models import dnn

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'check')
    monkeypatch.setenv('KIRBY_DNN_DEVICE', 'cpu')
    monkeypatch.setattr(dnn, '_GROUPS_WARNED', True)
    # The split uses a private NumPy generator. No model initialisation is needed.
    monkeypatch.setattr(torch, 'manual_seed', lambda *_: None)
    first = {}
    for _, text, key in qm9_structures.reference()[1]:
        first.setdefault(key, text)
    smiles = list(first.values())
    qm9_structures.check_retained(smiles)
    groups, count = loader.assign_scaffold_groups(smiles, dataset_name='qm9')
    assert count == 1629
    indices = np.arange(len(groups))
    folds = nested_cv_outer_folds({}, indices, groups, 5, 42, 'regression')
    totals = np.zeros((2, 2), dtype=int)
    held = []
    for fold, (train, test) in enumerate(folds):
        held.extend(test)
        assert not np.intersect1d(groups[train], groups[test]).size
        for i, supplied in enumerate((None, groups[train])):
            model = get_model('dnn', 'regression')
            assert isinstance(model, dnn.DNNRegressor)
            fit, stop = _split(torch, model, train, supplied)
            shared = np.count_nonzero(np.isin(groups[stop], groups[fit]))
            totals[i] += (shared, len(stop))
            method = 'Grouped' if supplied is not None else 'Random'
            print(f'Fold {fold} | {method} | test {len(test)} | update {len(fit)} | '
                  f'stop {len(stop)} | shared {shared}')
            if supplied is not None:
                assert shared == 0
    assert np.array_equal(np.sort(held), indices)
    print(f'Outer test | 0/{len(held)} molecules sharing a scaffold with training')
    for name, (shared, total) in zip(('Random', 'Grouped'), totals):
        print(f'{name} early stopping | {shared}/{total} stopping examples sharing a scaffold with fitting')
