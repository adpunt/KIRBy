"""c06 folds, families, capacity settings and budget choices using synthetic scores."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _shared, reduction_record
from experiments.complexity import c06_within_family_gradient as c06
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search, paper2, plan
from kirby.registry import require


@pytest.fixture()
def experiment(monkeypatch, tmp_path):
    for name in ('KIRBY_FIRST_FOLDS', 'KIRBY_LOCAL_GRID', 'KIRBY_C06_FAMILIES',
                 'KIRBY_C06_VARIANTS_PER_FAMILY', 'KIRBY_SEARCH_BUDGETS',
                 'KIRBY_FORCE_RERUN', additional_search.REDUCED):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    state = SimpleNamespace(calls=[], problem=None)
    record = dict(id='b' * 64, lists=dict(importance_methods=['lightgbm_gain'],
                  allocation_methods=['power_2'], internal_evaluators=['rf'], rep_counts=[2]))
    monkeypatch.setattr(reduction_record, 'reduced_record', lambda *a, **kw: record)

    def search(*args, **kwargs):
        grid = kwargs['fixed_grid']
        model, = grid['models']
        k = kwargs['fold_i']
        state.calls.append((k, model))
        assert grid['budgets'] == sorted(_shared.FULL_BUDGETS)
        assert kwargs['cache_namespace'] == f'ocv5f{k}s42__reduced_{record["id"]}_c06'
        lower = require(kwargs['dataset_name']).lower_is_better
        rows = []
        best = {}
        for index, budget in enumerate(grid['budgets']):
            if state.problem == 'missing' and not index:
                continue
            score = 0.25 if index in (0, 1) else 0.5
            if not lower:
                score = 1.0 - score
            if state.problem == 'undefined' or (state.problem == 'some' and not index):
                score = None
            blueprint = SimpleNamespace(importance_method='lightgbm_gain',
                                        allocation_method='power_2', internal_evaluator='rf')
            row = dict(budget=budget, model=model, score_mean=score, blueprint=blueprint)
            rows.append(row)
            if score is not None:
                best[budget] = row
        return {'none': SimpleNamespace(lower_is_better=lower, all_results=rows,
                                        best_by_model_budget={model: best},
                                        config_failures=['bad fit'] if state.problem == 'failure' else [])}

    def build(tr, va, *args, **kwargs):
        return tr['a'], va['a'], {'a': {'selected_indices': np.arange(2)}}

    def fit(*args, **kwargs):
        if state.problem == 'heldout':
            raise RuntimeError('held-out fit failed')
        return 0.375

    monkeypatch.setattr(c06, 'search_on_fold', search)
    monkeypatch.setattr(c06, 'build_fold_hybrid', build)
    monkeypatch.setattr(c06, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    monkeypatch.setattr(c06, '_fit_heldout', fit)

    def run(task):
        domain, task_type, _ = plan.dataset_info(task)
        monkeypatch.setenv(additional_search.EXTRA, json.dumps(
            dict(datasets=[task], folds=list(range(5)), records={task: record['id']})))
        monkeypatch.setitem(complexity_helpers.DATASET_REPS, task,
                            dict(general=['a', 'b'], augmentation=[]))
        indices = np.arange(12008 if task == 'herg_ic50' else 60)
        split = [(np.setdiff1d(indices, val), val) for val in np.array_split(indices, 5)]
        monkeypatch.setattr(c06, 'nested_cv_outer_folds', lambda *a: split)
        data = dict(dataset_name=task, task_type=task_type, domain=domain,
                    reps={'a': np.ones((len(indices), 2)), 'b': np.zeros((len(indices), 3))},
                    labels=indices % 2 if task_type == 'classification' else indices,
                    groups=indices)
        state.path = Path(c06._checkpoint_path(tmp_path, task))
        result = c06.run(data, dict(n_splits=5, budgets=list(_shared.FULL_BUDGETS)),
                         str(tmp_path), task)
        if task_type == 'classification':
            result['input_fingerprint'] = {'feature_importance_task': 'classification'}
        return json.loads(json.dumps(c06.convert_numpy(dict(result, prediction_task=task))))

    state.run = run
    return state


@pytest.mark.parametrize('task,n', [('herg_ic50', 3), ('tz_her2_binary', 5),
                                    ('ginkgo_acsins', 5)])
def test_both_fold_lists_and_directions(experiment, monkeypatch, task, n):
    result = experiment.run(task)
    assert {k for k, _ in experiment.calls} == set(range(n))
    if task == 'herg_ic50':
        assert result['families_run'] == ['DNN', 'SVM']
    experiment.calls.clear()
    resumed = experiment.run(task)
    assert experiment.calls == []
    monkeypatch.setenv('KIRBY_FIRST_FOLDS', '1')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'decided')
    paper2.validate(result, task, 'c06', {})
    paper2.validate(resumed, task, 'c06', {})
    with pytest.raises(ValueError):
        paper2.validate(dict(result, skipped=True), task, 'c06', {})
    result['per_fold'].pop()
    with pytest.raises(ValueError):
        paper2.validate(result, task, 'c06', {})


def _first_variant(fold):
    return next(iter(next(iter(fold['families'].values()))['variants'].values()))


@pytest.mark.parametrize('problem', ['missing', 'failure', 'heldout'])
def test_unfinished_work_is_not_a_capacity_result(experiment, problem):
    experiment.problem = problem
    with pytest.raises(ValueError):
        experiment.run('logd')
    assert not experiment.path.exists()


@pytest.mark.parametrize('problem', ['undefined', 'some'])
def test_undefined_budget_requires_attempted_configurations(experiment, problem):
    experiment.problem = problem
    task = 'ginkgo_acsins'
    result = experiment.run(task)
    paper2.validate(result, task, 'c06', {})
    _first_variant(result['per_fold'][0])['unscored_budgets']['10'] = 0
    with pytest.raises(ValueError):
        paper2.validate(result, task, 'c06', {})


def test_only_damaged_fold_repeats(experiment):
    task = 'logd'
    result = experiment.run(task)
    summary = next(iter(result['families'].values()))
    summary['optimal_budget'].clear()
    with pytest.raises(ValueError):
        paper2.validate(result, task, 'c06', {})
    for damage in ('heldout', 'capacity', 'pick', 'family', 'correlation'):
        checkpoint = json.loads(experiment.path.read_text())
        fold = checkpoint['per_fold'][1]
        variant = _first_variant(fold)
        if damage == 'heldout':
            variant['per_budget'][0]['held_out_score'] = None
        elif damage == 'capacity':
            variant['capacity_index'] = -8
        elif damage == 'pick':
            variant['optimal_budget'].update(variant['per_budget'][-1])
        elif damage == 'family':
            del fold['families']['SVM']
        else:
            fold['families']['SVM']['capacity_budget_correlation']['rho'] = 0.0
        experiment.path.write_text(json.dumps(checkpoint))
        experiment.calls.clear()
        paper2.validate(experiment.run(task), task, 'c06', {})
        assert {k for k, _ in experiment.calls} == {1}
        assert [f['fold'] for f in json.loads(experiment.path.read_text())['per_fold']] == [0, 1, 2]
        experiment.calls.clear()
        paper2.validate(experiment.run(task), task, 'c06', {})
        assert experiment.calls == []
