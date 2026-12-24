"""Use synthetic categories to check which features enter the held-out comparison."""
from copy import deepcopy
import json

import numpy as np
import pytest

from experiments.papers import (main_augmentation, paper2, selected_features, view_results)
from experiments.similarity import s03_feature_concentration as s03


def test_augmented_views_training_split_and_resume(monkeypatch, tmp_path):
    task = 'example'
    method = 'uncapped'
    view = 'onehot_components'
    donor = selected_features.PREFIX + 'extra'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    monkeypatch.setenv(selected_features.VARIABLE, json.dumps([task, ['capped', 'uncapped']]))
    monkeypatch.setattr(main_augmentation, 'donors', lambda task: ('extra',))
    monkeypatch.setattr(view_results, '_views', lambda task: [view])
    monkeypatch.setattr(s03, 'PAPER2', True)
    monkeypatch.setattr(s03, 'S03_FORMAT', 's03_held_out_2026_12_16')
    monkeypatch.setattr(s03, 'SIDES', ('held_out',))
    monkeypatch.setattr(s03, 'decided_search', lambda *a: dict(models=['dnn']))
    monkeypatch.setattr(s03, 'get_domain_metric', lambda data: ('rmse', None, True))
    monkeypatch.setattr(s03, 'get_model_factories', lambda *a, **kw: {'dnn': lambda: None})
    monkeypatch.setattr(s03, 'sim_outer_folds', lambda *a: [(np.arange(2, 12), np.arange(2)),
                                                           (np.arange(10), np.arange(10, 12))])
    monkeypatch.setattr(s03, '_both_sides', lambda *a, **kw: dict(held_out=.2, n_components_held_out=1))
    labels = np.arange(12.)
    data = dict(reps={view: np.full((12, 3), -999.)}, task_type='regression',
                labels=labels, groups=np.arange(12), augmentations={'extra': labels[:, None]},
                components=[dict(base=name) for name in ['C', 'C'] + ['A', 'B'] * 5])
    sizes = []

    def selection(data, *args, **options):
        hybrid = dict(label='example', aug_condition=method, budget=1 if method == 'uncapped' else 2)
        return dict(models={'dnn': dict(hybrids=[hybrid])})

    def build(data, entry, train_idx, val_idx, **kwargs):
        sizes.append(data['reps'][view].shape[1])
        return (np.ones((10, 2)), np.ones((2, 2)),
                {view: {'selected_indices': [0]},
                 'augmentation_info': {'extra': {'selected_indices': [0]}}})

    monkeypatch.setattr(s03, 'fold_similarity_selection', selection)
    monkeypatch.setattr(s03, 'build_fold_entry', build)
    args = data, dict(n_splits=2), tmp_path, task
    result = s03.run(*args)
    assert sizes == [2, 3]
    assert result['folds'][0]['training_view_widths'][view] == 2
    assert set(result['representations_measured']) == {view, donor}
    assert result['summary']['dnn']['top1'][donor]['held_out']['per_fold'] == {0: 0., 1: 0.}
    paper2._check_s03(result, ['dnn'])
    broken = deepcopy(result)
    del broken['folds'][0]['models']['dnn']['hybrids'][0]['per_rep'][donor]
    with pytest.raises(ValueError, match='missing a view'):
        paper2._check_s03(broken, ['dnn'])
    s03.run(*args)
    assert sizes == [2, 3]
    method = 'capped'
    paper2._check_s03(s03.run(*args), ['dnn'])
    assert sizes == [2, 3] * 2
    data['augmentations']['extra'] = labels[::-1, None]
    s03.run(*args)
    assert sizes == [2, 3] * 3
