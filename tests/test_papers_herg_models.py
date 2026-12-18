"""Synthetic training rows only. Stop each runner before the first fit."""
from importlib import import_module

import numpy as np
import pytest

from experiments.papers.model_limits import training_size


TASK = 'herg_ic50'


def test_largest_requested_training_set_controls_svm_limit(monkeypatch):
    from experiments._shared import get_model_factories

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    folds = [(range(9000), range(3000)), (range(10000), range(2000)),
             (range(9500), range(2500))]
    size = training_size(TASK, folds, 12000)
    assert size == 10000
    assert 'svm' in get_model_factories(['svm'], n_samples=size)
    folds.append((range(10001), range(1999)))
    size = training_size(TASK, folds, 12000)
    assert size == 10001
    assert 'svm' not in get_model_factories(['svm'], n_samples=size)


def test_other_tasks_and_standalone_calls_keep_the_original_count(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    assert training_size('herg_ki', None, 12008) == 12008
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert training_size(TASK, None, 12008) == 12008


@pytest.mark.parametrize('folds', [None, [], [([1], [0]), ([], [0, 1])]])
def test_missing_training_rows_do_not_bypass_limits(monkeypatch, folds):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    with pytest.raises(ValueError, match='training rows'):
        training_size(TASK, folds, 2)


@pytest.mark.parametrize('name', [
    'c01_rep_characterization',
    'c02_complexity_grid',
    'c06_within_family_gradient',
    'c08_calibration',
    'c09_formal_analysis',
    'c11_ensemble_vs_hybrid',
    'c17_information_theoretic_decomposition',
    'c18_diversity_vs_depth',
    'c19_importance_weighted_training',
    'c21_single_rep_augmentation',
    'c22_explainability',
])
@pytest.mark.parametrize('papers', [True, False])
def test_runner_checks_its_own_training_rows(monkeypatch, name, papers):
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.decided_grid import decided_search
    from experiments.papers import additional_search

    for variable in ('KIRBY_FIRST_FOLDS', 'KIRBY_C06_FAMILIES', 'KIRBY_PAPER2_TASK',
                     'KIRBY_PAPERS_RUN', 'KIRBY_LOCAL_REPS', additional_search.EXTRA):
        monkeypatch.delenv(variable, raising=False)
    if papers:
        monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    runner = import_module('experiments.complexity.' + name)
    monkeypatch.setitem(DATASET_REPS, TASK, {'general': ['view'], 'augmentation': []})
    rows = np.arange(12008)
    data = dict(reps={'view': rows[:, None]}, groups=rows, labels=rows.astype(float),
                task_type='regression', dataset_name=TASK)
    grid = decided_search(TASK)
    config = dict(n_splits=5, budgets=grid['budgets'], models=grid['models'])
    splits = []

    def outer_folds(reps, labels, groups, count, seed, task_type):
        splits.append((count, seed))
        return [(np.setdiff1d(rows, held), held) for held in np.array_split(rows, count)]

    def forbid_loading(*args, **kwargs):
        pytest.fail('The synthetic view should be the only input')

    class ReachedModelCheck(Exception):
        pass

    def capture(names, task_type, n_samples, **kwargs):
        assert 'svm' in names
        assert task_type == 'regression'
        # c06 uses the first three folds of the same five-fold layout.
        expected = 9606 if name.startswith('c06') else 9607
        assert n_samples == (expected if papers else len(rows))
        raise ReachedModelCheck

    monkeypatch.setattr(runner, 'nested_cv_outer_folds', outer_folds)
    if name.startswith('c21'):
        monkeypatch.setattr(runner, 'load_data', forbid_loading)
    if name.startswith('c06'):
        monkeypatch.setattr(runner, 'get_model_family_variants', lambda task: {'SVM': []})
        monkeypatch.setattr(runner, '_resolve_models', capture)
    else:
        monkeypatch.setattr(runner, 'get_model_factories', capture)
    with pytest.raises(ReachedModelCheck):
        runner.run(data, config, None, TASK)
    assert splits == [(5, 42)]
