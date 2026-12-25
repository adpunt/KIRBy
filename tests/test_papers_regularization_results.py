"""C16 varies the model setting while holding the selected features fixed."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.complexity import c16_feature_selection_as_regularization as c16
from experiments.papers import main_augmentation, regularization_results as checks, selected_features


@pytest.mark.parametrize('method,number', [('capped', 9), ('uncapped', 10)])
def test_c16_uses_the_winning_features_for_each_setting(monkeypatch, method, number):
    monkeypatch.setenv('KIRBY_PAPER2_TASK', 'synthetic')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setenv(selected_features.VARIABLE, json.dumps(['synthetic', [method]]))
    monkeypatch.setattr(main_augmentation, 'donors', lambda task: ['extra'])
    monkeypatch.setattr(c16, '_C16_REUSE_FOLD_WORK', False)
    selected = (('augmentation_info/extra', (2,)), ('view', tuple(range(number))))
    choice = dict(blueprint=SimpleNamespace(augmentation_strategy=method), aug_condition=method,
                  budget=10, feature_signature=selected, score_mean=.5)
    monkeypatch.setattr(c16, 'fold_standard_selection', lambda *a, **k: {
        'dnn': dict(base=['view', 'second'], hybrids=[choice])})
    builds, fits = [], []

    def build(train, valid, y, bp, **kwargs):
        builds.append(kwargs['model'])
        assert kwargs['model'] == 'standard'
        assert len(y) == 4 and len(kwargs['augmentations_train']['extra']) == 4
        info = {'view': {'selected_indices': list(range(number))},
                'augmentation_info': {'extra': {'selected_indices': [2]}}}
        return train['view'][:, :number + 1], valid['view'][:, :number + 1], info

    def fit(train, valid, y, labels, factory, *args):
        fits.append((factory(), train, valid))
        return .5, .6

    monkeypatch.setattr(c16, 'get_model', lambda name, task: 'standard')
    monkeypatch.setattr(c16, 'build_fold_hybrid', build)
    monkeypatch.setattr(c16, '_fit_cell', fit)
    values = [.1, .4]
    variants = [('dropout', v, lambda v=v: v) for v in values]
    reps = {'view': np.arange(72).reshape(6, 12), 'second': np.ones((6, 3))}
    fold = c16._run_fold(
        0, np.arange(4), np.arange(4, 6), reps=reps, labels=np.arange(6), groups=None,
        augmentations={'extra': np.ones((6, 3))}, n_folds=5, dataset_name='synthetic',
        families={'DNN': variants}, budgets=[10], searched_budgets=[10], total_dim=15,
        metric_name='rmse', metric_fn=np.mean, lower_is_better=True, task_type='regression')
    assert builds == ['standard']
    assert len(fits) == 6 and [v[0] for v in fits[-2:]] == values
    assert fits[-2][1] is fits[-1][1] and fits[-2][2] is fits[-1][2]
    assert fits[-1][1].shape[1] == number + 1
    saved = json.loads(json.dumps(fold))
    args = (0, {'view': 12, 'second': 3}, [10], {'DNN': 'dnn'}, {'dnn': values})
    checks.check_fold(saved, *args)
    for change in (lambda r: r['cells']['DNN']['10']['0.4'].update(width=9),
                   lambda r: r['cells']['DNN']['10']['0.4'].update(train=None),
                   lambda r: r['cells']['DNN']['10'].pop('0.4'),
                   lambda r: r['base_cells']['DNN'].pop('base2'),
                   lambda r: r['selection']['10']['dnn']['hybrids'][0].update(n_features=9)):
        bad = deepcopy(saved)
        change(bad)
        with pytest.raises(ValueError):
            checks.check_fold(bad, *args)


def test_c16_rejects_changed_training_features_and_invalid_settings():
    with pytest.raises(ValueError, match='reproduce'):
        checks.record_selection({}, {'feature_signature': (('a', (1,)),)},
                                {'a': {'selected_indices': [0]}}, None, 1)
    for name, values in [('dnn', [0, .2, True]), ('dnn', [.2, .2]), ('dnn', [1.2]),
                         ('xgboost', [2.5]), ('lightgbm', ['5']), ('gp', [0]), ('gp', [np.nan])]:
        with pytest.raises(ValueError, match='c16_sweeps'):
            checks.values(name, {name: values})
    assert checks.values('gp', {'gp': ['fitted', .1]}) == ['fitted', .1]


def test_resumed_paper2_comparison_reads_all_requested_settings(tmp_path, monkeypatch):
    from experiments._shared import FULL_BUDGETS
    from experiments.papers import paper2

    monkeypatch.setenv('KIRBY_PAPER2_TASK', 'synthetic')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv(selected_features.VARIABLE, raising=False)
    monkeypatch.setenv('KIRBY_C16_SWEEPS', '{}')
    monkeypatch.setattr(c16, '_C16_REUSE_FOLD_WORK', False)
    monkeypatch.setattr(c16, 'decided_models', lambda *args: ['rf'])
    monkeypatch.setattr(c16, 'get_domain_metric', lambda data: ('rmse', np.mean, True))
    splits = [(np.arange(4), np.arange(4, 8)), (np.arange(4, 8), np.arange(4))]
    monkeypatch.setattr(c16, 'nested_cv_outer_folds', lambda *args: splits)
    visits = []

    def select(*args, **kwargs):
        visits.append((kwargs['fold_i'], kwargs['budget']))
        entry = dict(blueprint=SimpleNamespace(), aug_condition='none', budget=kwargs['budget'],
                     feature_signature=(('a', (0,)),), score_mean=.2)
        return {'rf': dict(base=['a', 'b'], hybrids=[entry])}

    monkeypatch.setattr(c16, 'fold_standard_selection', select)
    monkeypatch.setattr(c16, 'build_fold_hybrid', lambda train, test, *a, **kw: (
        train['a'][:, :1], test['a'][:, :1], {'a': {'selected_indices': [0]}}))
    monkeypatch.setattr(c16, '_fit_cell', lambda *a: (.2, .1))
    data = dict(reps={'a': np.ones((8, 2000)), 'b': np.ones((8, 4))},
                labels=np.arange(8), task_type='regression', groups=np.arange(8))
    args = (data, dict(n_splits=2, budgets=FULL_BUDGETS), tmp_path, 'synthetic')
    result = c16.run(*args)
    assert len(visits) == 2 * len(FULL_BUDGETS)
    paper2._check_c16(result, ['rf'], {})
    assert c16.run(*args)['per_fold'] == result['per_fold']
    assert len(visits) == 2 * len(FULL_BUDGETS)
    # A missing setting in every saved fit must still be detected.
    for base in result['per_fold'][0]['base_cells']['RF'].values():
        base['settings'].pop('5')
    for scores in result['per_fold'][0]['cells']['RF'].values():
        scores.pop('5')
    with pytest.raises(ValueError, match='Incomplete c16 sweep'):
        paper2._check_c16(result, ['rf'], {})
