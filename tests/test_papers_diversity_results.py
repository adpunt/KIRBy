"""Synthetic c18 records and a writer round trip without model fitting."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint, _shared, dataset_policy  # noqa: F401
from experiments.complexity import c18_diversity_vs_depth as c18, complexity_helpers
from experiments.papers import diversity_results, plan
from kirby.registry import require


TASK = 'herg_ic50'
MODELS = ['svm', 'dnn']


def diversity_record(n_train=9606, budget=250, *, fold=0, widths=None):
    """One budget for the shared IC50 tests, including a shorter searched hybrid."""
    widths = widths or {'view': 1}
    views = list(widths)
    method = 'lightgbm_gain'
    rows = {}
    for model in MODELS:
        base = [dict(slot=f'base{i}', rep=name, n_features=widths[name],
                     train_score=0.61, heldout_score=0.63)
                for i, name in enumerate(views[:2], 1)]
        common = dict(importance_method=method, heldout_score=0.54)
        arms = {}
        for size in c18.pooled_n_reps(len(views)):
            names = views[:size]
            arms[f'depth_{size}'] = dict(**common, reps_used=names, n_reps_used=size,
                                         width_built=min(budget, sum(widths[v] for v in names)))
        arms['uniform_every_rep'] = dict(**common, reps_used=views, n_reps_used=len(views),
                                         width_built=min(budget, sum(widths.values())), width_target=budget)
        arms['natural'] = dict(**common, slot='hybrid1', label='first', budget=budget,
                               recipe_budget=budget, built_at_budget=budget, train_score=0.5,
                               width_built=1, n_reps_used=1, features_by_rep={views[0]: 1},
                               aug_condition='none')
        arms['uniform_all'] = dict(**common, reps_used=views[:1], n_reps_used=1, width_target=1,
                                   width_built=1, matched_to='natural')
        reason = f'the search on this fold gave {model} 1 hybrid(s) with distinct features at budget {budget}'
        group = dict(importance_method=method, importance_method_source='search',
                     hybrid_shortfall=reason, arms=arms)
        rows[model] = dict(base=base, base_shortfall='one view' if len(base) == 1 else None,
                           per_budget={budget: group})
    return dict(fold=fold, n_train=n_train, n_val=12008 - n_train,
                metric='rmse', lower_is_better=True, selection_scope='fold_train_rows',
                models=rows, search_failed=[])


def diversity_summary():
    """IC50 report with the two synthetic general views used in the shared fit checks."""
    widths = {'left': 1000, 'right': 1000}
    budgets = list(_shared.FULL_BUDGETS)
    records = []
    for i, n in enumerate([9606, 9606, 9606, 9607, 9607]):
        record = diversity_record(n, budgets[0], fold=i, widths=widths)
        for b in budgets[1:]:
            more = diversity_record(n, b, fold=i, widths=widths)
            for m in MODELS:
                record['models'][m]['per_budget'].update(more['models'][m]['per_budget'])
        records.append(record)
    data = dict(dataset=TASK, prediction_task=TASK, result_status='ok', has_computed_results=True,
                result_format=c18.RESULT_FORMAT, metric='rmse', metric_name='rmse', lower_is_better=True,
                selection_scope='fold_train_rows', models=list(MODELS), models_without_factory=[],
                fitted_models=list(MODELS), model_training_size=9607, reduced_search_id='synthetic',
                budgets=budgets, budgets_left_out_above_pool_width=[], n_outer_folds_asked=5,
                n_outer_folds=5, n_reps=len(widths), representations=list(widths), search_failed=[],
                _rep_dims=dict(per_rep=widths, total_dim=sum(widths.values()), n_reps=len(widths)),
                per_fold=records, per_model=c18._summarise(records, MODELS, budgets))
    return json.loads(json.dumps(data, allow_nan=False))


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, 'herg_ki', {'general': ['left', 'right']})
    monkeypatch.delitem(complexity_helpers.DATASET_REPS, TASK, raising=False)
    return diversity_summary()


def test_all_omissions_even_when_the_summary_agrees(report):
    diversity_results.validate(report, TASK, 5)
    report['budgets'].remove(2000)
    report['budgets_left_out_above_pool_width'] = [2000]
    for m in MODELS:
        del report['per_model'][m]['per_budget']['2000']
        for row in report['per_fold']:
            del row['models'][m]['per_budget']['2000']
    with pytest.raises(ValueError, match='c18'):
        diversity_results.validate(report, TASK, 5)


@pytest.mark.parametrize('problem', ['depth', 'uniform', 'natural', 'method', 'score', 'nan',
                                     'summary', 'hybrids', 'views', 'model', 'fold'])
def test_incomplete_comparisons(report, problem):
    record = report['per_fold'][4]
    group = record['models']['svm']['per_budget']['25']
    arms = group['arms']
    if problem == 'depth':
        del arms['depth_2']
    elif problem == 'uniform':
        arms['uniform_all']['width_target'] = 25
    elif problem == 'natural':
        arms['natural']['n_reps_used'] = 2
    elif problem == 'method':
        arms['depth_1']['importance_method'] = 'different'
    elif problem == 'score':
        arms['uniform_every_rep']['heldout_score'] = None
    elif problem == 'nan':
        arms['depth_1']['heldout_score'] = float('nan')
    elif problem == 'summary':
        report['per_model']['svm']['per_budget']['25']['depth_1']['fold_scores'][4] += 0.1
    elif problem == 'hybrids':
        group['hybrid_shortfall'] = None
    elif problem == 'views':
        report['representations'].pop()
    elif problem == 'model':
        del record['models']['dnn']
    else:
        record['fold'] = 3
    with pytest.raises(ValueError, match='c18'):
        diversity_results.validate(report, TASK, 5)


def _writer(monkeypatch, tmp_path, task):
    """Use the registered models and general views with synthetic input columns."""
    for name in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_AUG', 'KIRBY_FORCE_RERUN',
                 'KIRBY_PAPERS_EXTRA_SEARCH', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    if task == TASK:
        monkeypatch.setitem(complexity_helpers.DATASET_REPS, task,
                            complexity_helpers.DATASET_REPS['herg_ki'])
    views = list(complexity_helpers.DATASET_REPS[task]['general'])
    info = require(task)
    rows = np.arange(25)
    reps = {name: np.ones((len(rows), 4)) for name in views}
    from _papers_training_fixture import defer
    defer(reps)
    data = dict(dataset_name=task, reps=reps, labels=rows, groups=rows, task_type=info.task_type)
    folds = [(np.setdiff1d(rows, va), va) for va in np.array_split(rows, 5)]
    calls = []
    failing = set()

    def selection(*args, models, fold_i, budget, **kwargs):
        calls.append((fold_i, budget))
        # The second hybrid can be a duplicate. With zero hybrids the matched
        # uniform comparison is unavailable, but all independent fits remain.
        n = fold_i if fold_i < 2 and budget == 10 else 2
        return {m: dict(search=object(), base_detail=dict(selected=[
            dict(rep=r, score=0.5) for r in views[:2]]), hybrids=[
                dict(blueprint=SimpleNamespace(rep=r), label=r, budget=budget,
                     score_mean=0.49, importance_method='lightgbm_gain')
                for r in views[:n]]) for m in models}

    def build(train, val, y, bp, **kwargs):
        return (train[bp.rep][:, :2], val[bp.rep][:, :2],
                {bp.rep: dict(selected_indices=[0, 1])})

    def fit(*args, **kwargs):
        if calls[-1] in failing:
            raise ValueError('synthetic fit failure')
        return 0.5

    monkeypatch.setattr(c18, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(c18, 'get_domain_metric', lambda d: (info.metric, object(), info.lower_is_better))
    monkeypatch.setattr(c18, 'get_model_factories', lambda models, **kw: dict.fromkeys(models, object))
    monkeypatch.setattr(c18, 'fold_standard_selection', selection)
    monkeypatch.setattr(c18, 'compute_feature_importance',
                        lambda pool, *a, **kw: {r: np.arange(x.shape[1]) for r, x in pool.items()})
    monkeypatch.setattr(c18, 'build_fold_hybrid', build)
    monkeypatch.setattr(c18, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    monkeypatch.setattr(c18, 'top_base_reps', lambda *a, **kw: {})
    monkeypatch.setattr(c18, 'hybrid_deltas', lambda *a, **kw: {})
    monkeypatch.setattr(c18, '_fit_score', fit)

    def run():
        calls.clear()
        result = c18.run(data, dict(n_splits=5), str(tmp_path), task)
        result['_rep_dims'] = complexity_helpers.rep_dim_summary(reps)
        result.update(dataset=task, prediction_task=task, result_status='ok', metric_name=info.metric)
        return json.loads(json.dumps(result, allow_nan=False))

    return run, calls, failing


@pytest.mark.parametrize('task', plan.PAPER2_DATASETS)
def test_registered_views_and_models(monkeypatch, tmp_path, task):
    run, calls, _ = _writer(monkeypatch, tmp_path, task)
    data = run()
    assert calls == [(k, b) for k in range(5) for b in data['budgets']]
    monkeypatch.setenv('KIRBY_SEARCH_BUDGETS', '10')
    diversity_results.validate(data, task, 5)
    model = data['models'][0]
    group = data['per_fold'][0]['models'][model]['per_budget']['10']
    assert 'natural' not in group['arms']
    assert group['arms']['uniform_all']['not_run']
    del group['arms']['uniform_all']['not_run']
    with pytest.raises(ValueError, match='c18'):
        diversity_results.validate(data, task, 5)


@pytest.mark.parametrize('task', ['logd', TASK, 'chembl_qsar_fxa'])
def test_only_repeat_the_damaged_fold(monkeypatch, tmp_path, task):
    run, calls, failing = _writer(monkeypatch, tmp_path, task)
    result = run()
    path = Path(_checkpoint.experiment_sidecar(str(tmp_path), c18.EXPERIMENT_DIR, task))
    saved = _checkpoint.Checkpoint(path, json.loads(path.read_text().splitlines()[0])['identity'])
    fold = saved.get(fold=3)
    model = result['models'][-1]
    del fold['models'][model]['per_budget'][10]['arms']['depth_1']
    assert saved.put(fold, fold=3)
    damaged = path.read_bytes()
    failing.add((3, 10))
    with pytest.raises(ValueError, match='c18'):
        run()
    assert path.read_bytes() == damaged
    failing.clear()
    repaired = run()
    assert calls == [(3, b) for b in result['budgets']]
    assert repaired['per_model'] == result['per_model']
    diversity_results.validate(repaired, task, 5)
    run()
    assert calls == []
