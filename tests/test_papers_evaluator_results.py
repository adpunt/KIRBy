"""Exercise c23's real checkpoint and report writers with synthetic nested fits."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint, reduction_record
from experiments import dataset_policy  # noqa: F401  register prediction tasks
from experiments.complexity import c23_evaluator_model_matching as c23
from experiments.papers import evaluator_results
from kirby.find_best_hybrid import NestedCVResult
from kirby.registry import require


@pytest.fixture
def experiment(monkeypatch, tmp_path):
    state = SimpleNamespace(calls=[], failure=None)
    for name in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_C23_CONDITIONS', 'KIRBY_C23_BUDGETS',
                 'KIRBY_FORCE_RERUN', 'KIRBY_FIRST_FOLDS', 'KIRBY_C23_STACKDUMP'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    record = dict(id='a' * 64, lists=dict(importance_methods=['lightgbm_gain'],
                  allocation_methods=['power_2'], internal_evaluators=['rf'], rep_counts=[2]))
    monkeypatch.setattr(reduction_record, 'reduced_record', lambda *a, **kw: record)

    def nested(reps, labels, groups, **kw):
        model, = kw['models']
        evaluators = kw['internal_evaluators']
        state.calls.append((model, tuple(evaluators)))
        if state.failure == 'exception' and evaluators == ['dnn_small']:
            raise RuntimeError('interrupted during fitting')
        assert kw['cache_namespace'] == 'reduced_' + record['id'] + '_c23'
        assert kw['importance_methods'] == ['lightgbm_gain']
        assert kw['allocation_methods'] == ['power_2']
        assert kw['rep_counts'] == [2]
        n = kw['first_outer_folds']
        lower = require(kw['dataset_name']).lower_is_better
        train = [0.37 + f / 100 for f in range(n)]
        held = [0.4 + (f + len(evaluators)) / 100 for f in range(n)]
        train_mean, held_mean = float(np.mean(train)), float(np.mean(held))
        winners = [evaluators[f % len(evaluators)] for f in range(n)]
        recipes = [dict(budget=kw['budgets'][f], allocation_method='power_2',
                        importance_method='lightgbm_gain', augmentation_strategy='none',
                        internal_evaluator=model if winner == 'match' else winner,
                        reps=list(reps), rep_count=None) for f, winner in enumerate(winners)]
        inner = [SimpleNamespace(best_by_model={model: dict(recipe, model=model, score_mean=score)},
                                 config_failures=[]) for recipe, score in zip(recipes, train)]
        widths = [7 + f for f in range(n)]
        entry = dict(hybrid_fold_scores=held, best_single_fold_scores=list(held),
                     best_single_reps_per_fold=['left'] * n, blueprints_per_fold=recipes,
                     n_features_per_fold=widths, n_features=round(float(np.mean(widths))),
                     hybrid_mean=held_mean, hybrid_std=float(np.std(held)), search_mean=train_mean,
                     bias=held_mean - train_mean if lower else train_mean - held_mean)
        if evaluators == ['dnn_small']:
            if state.failure == 'missing':
                held[-1] = None
            if state.failure == 'substitution':
                recipes[-1]['internal_evaluator'] = 'rf'
                inner[-1].best_by_model[model]['internal_evaluator'] = 'rf'
            if state.failure == 'wrong_winner':
                inner[-1].best_by_model[model]['internal_evaluator'] = 'dnn_wide'
            if state.failure == 'configuration':
                inner[-1].config_failures = [('config', 'failed fit')]
        return NestedCVResult(by_model={model: entry}, baselines_by_model={},
                              metric_name=kw['metric'], lower_is_better=lower,
                              n_outer_folds=n, inner_searches=inner)

    monkeypatch.setattr(c23, 'nested_cv_evaluate', nested)

    def run(task='logd'):
        monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps(dict(
            datasets=[task], folds=list(range(5)), records={task: record['id']})))
        data = dict(dataset_name=task, domain=require(task).domain, task_type='regression',
                    labels=np.arange(72, dtype=float), groups=np.arange(72),
                    reps={'left': np.ones((72, 12)), 'right': np.zeros((72, 8))})
        return c23.run(data, {'n_splits': 5}, str(tmp_path), task)

    state.run = run
    state.path = Path(_checkpoint.experiment_sidecar(str(tmp_path), c23.EXPERIMENT_DIR, 'logd'))
    return state


@pytest.mark.parametrize('task,n,arms', [('logd', 3, 9), ('abagym_Ang2', 5, 8)])
def test_all_assigned_evaluators_and_concrete_match_winners(experiment, monkeypatch, task, n, arms):
    from experiments.papers import paper2

    summary = json.loads(json.dumps(experiment.run(task)))
    assert len(experiment.calls) == arms
    assert len(summary['per_fold']) == arms * n
    assert any(r['condition'] == 'D_nn_size' for r in summary['per_fold']) == (task == 'logd')
    for row in summary['per_fold']:
        if row['condition'] == 'E_quick_set' and row['fold'] == 0:
            assert row['evaluators_searched'] == ['match', 'rf', 'lightgbm', 'dnn']
            assert row['model'] == row['internal_evaluator']
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'decided')
    monkeypatch.setenv('KIRBY_FIRST_FOLDS', '1')
    evaluator_results.validate(summary, task, list(range(n)))
    output = dict(summary, prediction_task=task)
    paper2.validate(output, task, 'c23', {'n_outer_folds': 5})
    with pytest.raises(ValueError):
        paper2.validate(dict(output, n_outer_folds=3), task, 'c23', {'n_outer_folds': 5})
    with pytest.raises(ValueError):
        evaluator_results.validate(summary, task, list(range(5 if n == 3 else 3)))


def test_incomplete_or_inconsistent_final_report(experiment):
    saved = json.dumps(experiment.run())
    for damage in (
        lambda d: d['results'].pop(),
        lambda d: d['results'].append(d['results'][0]),
        lambda d: d['models_tested'].pop(),
        lambda d: d['arms_failed'].append('svm/E_quick_set'),
        lambda d: d.update(metric='spearman'),
        lambda d: d.update(metric_name='spearman'),
        lambda d: d.pop('reduced_search_id'),
        lambda d: d.update(has_computed_results=False),
        lambda d: d['per_fold'].pop(),
        lambda d: d['per_fold'][0].update(held_out_score=None),
        lambda d: d['results'][0]['scores'].pop('B_slight_off'),
        lambda d: d['results'][0]['scores']['A_matched']['per_fold'].pop(),
        lambda d: d['results'][0]['scores']['A_matched']['per_fold'][0].update(train_rows_score=None),
        lambda d: d['results'][0]['scores']['B_slight_off'].update(delta_vs_matched=12.),
        lambda d: d['results'][0]['scores']['B_slight_off'].update(delta_of_means=12.),
        lambda d: d['results'][0]['scores']['C_strong_off'].update(score_mean=float('nan')),
        lambda d: d['results'][-1]['scores']['E_quick_set'].update(winning_evaluator='match'),
        lambda d: d['results'][-1]['scores']['E_quick_set'].update(evaluator_set_contains_matched=False),
    ):
        data = json.loads(saved)
        damage(data)
        with pytest.raises(ValueError):
            evaluator_results.validate(data, 'logd', [0, 1, 2])


@pytest.mark.parametrize('failure', ['exception', 'missing', 'substitution', 'configuration', 'wrong_winner'])
def test_interrupted_fit_keeps_only_the_first_valid_condition(experiment, failure):
    experiment.failure = failure
    with pytest.raises(ValueError, match='dnn B_slight_off'):
        experiment.run()
    assert experiment.calls == [('dnn', ('dnn',)), ('dnn', ('dnn_small',))]
    assert len(experiment.path.read_text().splitlines()) == 2  # header and one completed fit
    experiment.failure = None
    experiment.calls.clear()
    experiment.run()
    assert len(experiment.calls) == 8
    assert experiment.calls[0] == ('dnn', ('dnn_small',))


def test_recompute_only_corrupt_saved_conditions(experiment):
    original = experiment.run()
    records = [json.loads(line) for line in experiment.path.read_text().splitlines()]
    records[1]['payload']['per_fold'][1]['held_out_score'] = None
    records[2]['payload']['search_grid']['importance_methods'] = ['treeshap']
    experiment.path.write_text(''.join(json.dumps(r) + '\n' for r in records) + '{"key":')
    experiment.calls.clear()
    assert experiment.run() == original
    assert experiment.calls == [('dnn', ('dnn',)), ('dnn', ('dnn_small',))]
    experiment.calls.clear()
    assert experiment.run() == original
    assert experiment.calls == []
