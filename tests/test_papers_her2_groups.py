"""Check HER2 grouping on cached source files without building features or fitting models."""
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.mark.parametrize('task', ['tz_her2_binary', 'tz_her2_multiclass'])
def test_her2_fold_groups(task, monkeypatch):
    root = os.environ.get('KIRBY_DATA_DIR')
    if not root:
        pytest.skip('Set KIRBY_DATA_DIR to the folder with the cached trastuzumab data')
    path = Path(root) / 'trastuzumab'
    if not all((path / f'{split}.csv').is_file() for split in ('train', 'val', 'test')):
        pytest.skip('Cached HER2 files unavailable')

    from antibody_baseline_survey import DATASET_REGISTRY, load_dataset
    from experiments.papers.her2_results import held_out
    from experiments.papers.search_inputs import digest
    from kirby.datasets import trastuzumab
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS, _make_cv_splitter, nested_cv_outer_folds
    from sklearn.model_selection import GroupKFold

    monkeypatch.setattr(trastuzumab, 'check_input_write',
                        lambda _: pytest.fail('The HER2 grouping check cannot download data'))
    assert DATASET_REGISTRY[task][1] == 'cdrh3_identity'
    data = load_dataset(task)
    y, g, changes = (np.asarray(data[k]) for k in ('labels', 'groups', 'edit_distances'))
    assert data['group_strategy'] == 'cdrh3_identity'
    assert len(y) == len(g) == len(changes)
    outer = nested_cv_outer_folds({}, y, g, 5, 42, 'classification')
    assert sorted(np.concatenate([b for a, b in outer])) == list(range(len(y)))
    validation = []
    group_counts = one_class = 0
    for fold, (train, test) in enumerate(outer):
        assert not set(g[train]) & set(g[test])
        evidence = held_out(changes, test)
        group_counts += len(evidence['sizes'])
        one_class += sum(len(np.unique(y[test][changes[test] == int(count)])) == 1
                         for count in evidence['sizes'])
        splitter, grouped = _make_cv_splitter(g[train], DEFAULT_N_FOLDS, 42,
                                               task_type='classification', input_kind='vector',
                                               label_horizon=0, shrink_to_fit=True)
        assert grouped
        for fit, val in splitter.split(train, y[train], g[train]):
            left, right = train[fit], train[val]
            assert not set(g[left]) & set(g[right])
            n_groups = len(np.unique(g[right]))
            # The similarity objective uses up to five neighbours in other groups.
            smallest = 0
            if n_groups >= 2:
                inner = GroupKFold(n_splits=min(5, n_groups))
                smallest = min(len(a) for a, b in inner.split(right, y[right], g[right]))
            validation.append([len(right), n_groups, len(np.unique(y[right])), smallest])
        print(f'{task} fold {fold} | {len(test)} test samples | {evidence["sizes"]}')
    print(f'{task} | {len(y)} samples | {len(np.unique(g))} groups | ordered groups {digest(g)}')
    print(f'{task} | {len(validation)} inner folds | minima for validation samples, groups, '
          f'classes and possible neighbours {np.min(validation, axis=0).tolist()}')
    print(f'{task} | {one_class} of {group_counts} test groups by mutation count have one class')
    assert len(validation) == 5 * DEFAULT_N_FOLDS
    assert all(n >= 10 and groups >= 2 and classes == len(np.unique(y)) and possible >= 5
               for n, groups, classes, possible in validation)
