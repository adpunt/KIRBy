"""Synthetic c22 folds, grouped shuffling and interrupted checkpoint recovery."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint, _shared, dataset_policy  # noqa: F401
from experiments.complexity import c22_explainability as c22, complexity_helpers
from experiments.papers import permutation_results, plan
from kirby.find_best_hybrid import _DEFAULT_STEP_SIZE, _matched_evaluator_name
from kirby.registry import require


TASK = 'herg_ic50'
MODELS = ['svm', 'dnn']


def _recipe(budget, evaluator, count=None):
    step = _DEFAULT_STEP_SIZE
    label = f'power_2/lightgbm_gain/{budget}/{evaluator}/{step}/{count}/all/False'
    return dict(label=label, budget=budget, allocation_method='power_2',
                importance_method='lightgbm_gain', internal_evaluator=evaluator,
                rep_count=count, step_size=step, aug_condition='none')


def permutation_record(n_train, *, widths=None, fold=0):
    """An IC50 fold with two views, including the one-column checkpoint fixture."""
    widths = widths or {'left': 1000, 'right': 1000}
    n_val = 12008 - n_train
    record = dict(fold=fold, n_train=n_train, n_val=n_val, selection_scope='fold_train_rows',
                  metric='rmse', lower_is_better=True, search_failed=[], shortfall=[], models={})
    for model in MODELS:
        base = [dict(slot=f'base{i}', rep=name, n_features=widths[name], in_general_list=True,
                     training_rows_score=0.6, heldout_score=0.64)
                for i, name in enumerate(widths, 1)]
        common = dict(perm_repeats=c22.PERM_REPEATS, perm_n_val_rows=n_val, objective='predictive',
                      training_rows_score=0.5, heldout_score=0.55, perm_baseline_score=0.55)
        quota = {'left': min(4, widths['left']), 'right': min(6, widths['right'])}
        built = {'left': min(2, widths['left']), 'right': min(3, widths['right'])}
        first = dict(**common, **_recipe(10, model), slot='hybrid1', allocation=quota,
                     allocation_built=built, n_features=sum(built.values()),
                     perm_drop_by_rep={'left': 0.125, 'right': -0.25},
                     perm_drop_sd_by_rep={'left': 0.02, 'right': 0.03},
                     perm_share_by_rep={'left': 1.0, 'right': -2.0}, perm_n_predict_calls=11)
        hybrids, skipped = [first], []
        if widths['left'] >= 25:
            hybrids.append(dict(**common, **_recipe(25, 'rf'), slot='hybrid2',
                                allocation={'left': 25, 'right': 0}, allocation_built={'left': 20},
                                n_features=20, perm_drop_by_rep={'left': -0.05},
                                perm_drop_sd_by_rep={'left': 0.02}, perm_share_by_rep={'left': None},
                                perm_n_predict_calls=6))
        else:
            skipped.append(_recipe(25, 'rf')['label'])
            record['shortfall'].append(dict(model=model, n_base=2, n_hybrids=1, reason=None))
        record['models'][model] = dict(base=base, hybrids=hybrids,
                                       hybrids_skipped_identical_features=skipped)
    return record


def permutation_summary():
    """The five-fold IC50 summary used by the shared training-size tests."""
    widths = {'left': 1000, 'right': 1000}
    records = [permutation_record(n, widths=widths, fold=i)
               for i, n in enumerate([9606, 9606, 9606, 9607, 9607])]
    data = dict(dataset=TASK, prediction_task=TASK, result_status='ok', has_computed_results=True,
                metric='rmse', metric_name='rmse', lower_is_better=True, result_format=c22.RESULT_FORMAT,
                selection_scope='fold_train_rows', models=list(MODELS), models_without_factory=[],
                fitted_models=list(MODELS), model_training_size=9607, reduced_search_id='synthetic',
                n_folds_requested=5, n_outer_folds=5, n_samples=12008, seed=c22.SEED,
                representations=list(widths), representations_general=list(widths),
                representations_outside_general=[], perm_repeats=c22.PERM_REPEATS,
                base_representations_shuffled=False,
                _rep_dims=dict(per_rep=widths, total_dim=sum(widths.values()), n_reps=len(widths)),
                per_fold=records, summary_by_model=c22._summarise(records, MODELS))
    return json.loads(json.dumps(data, allow_nan=False))


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, 'herg_ki', {'general': ['left', 'right']})
    monkeypatch.delitem(complexity_helpers.DATASET_REPS, TASK, raising=False)
    return permutation_summary()


def test_signed_and_undefined_shares(report):
    permutation_results.validate(report, TASK, 5)
    first, second = report['per_fold'][0]['models']['svm']['hybrids']
    assert first['perm_share_by_rep']['right'] == -2.0
    assert second['perm_share_by_rep'] == {'left': None}
    second['perm_drop_by_rep']['left'] = 0.0
    report['summary_by_model'] = c22._summarise(report['per_fold'], MODELS)
    permutation_results.validate(report, TASK, 5)
    second['perm_share_by_rep']['left'] = 0
    report['summary_by_model'] = c22._summarise(report['per_fold'], MODELS)
    with pytest.raises(ValueError, match='c22'):
        permutation_results.validate(report, TASK, 5)


def test_shortfalls_require_matching_evidence(report):
    record = report['per_fold'][3]
    block = record['models']['dnn']
    block['base'].pop()
    skipped = block['hybrids'].pop()
    block['hybrids_skipped_identical_features'].append(skipped['label'])
    record['shortfall'].append(dict(model='dnn', n_base=1, n_hybrids=1, reason='one scored view'))
    report['summary_by_model'] = c22._summarise(report['per_fold'], MODELS)
    permutation_results.validate(report, TASK, 5)
    block['hybrids_skipped_identical_features'].clear()
    with pytest.raises(ValueError, match='c22'):
        permutation_results.validate(report, TASK, 5)


@pytest.mark.parametrize('problem', [
    'view', 'model', 'base', 'training', 'heldout', 'hybrid', 'shortfall', 'budget', 'label', 'rank',
    'allocation', 'width', 'drop', 'spread', 'share', 'negative', 'repeats', 'calls', 'baseline',
    'fold', 'samples', 'error', 'summary',
])
def test_incomplete_results_even_if_summary_agrees(report, problem):
    record = report['per_fold'][-1]
    block = record['models']['svm']
    first = block['hybrids'][0]
    if problem == 'view':
        report['representations_general'].remove('right')
    elif problem == 'model':
        del record['models']['svm']
    elif problem == 'base':
        block['base'][1]['rep'] = 'left'
    elif problem == 'training':
        block['base'][0]['training_rows_score'] = None
    elif problem == 'heldout':
        first['heldout_score'] = None
    elif problem == 'hybrid':
        block['hybrids'].pop()
    elif problem == 'shortfall':
        record['shortfall'].append(dict(model='svm', n_base=2, n_hybrids=1, reason=None))
    elif problem == 'budget':
        first.update(_recipe(11, 'svm'))
    elif problem == 'label':
        first['label'] = block['hybrids'][1]['label']
    elif problem == 'rank':
        first['training_rows_score'] = 0.7
    elif problem == 'allocation':
        first['allocation_built'] = {'left': 5}
    elif problem == 'width':
        first['n_features'] += 1
    elif problem == 'drop':
        for key in ('perm_drop_by_rep', 'perm_share_by_rep', 'perm_drop_sd_by_rep'):
            del first[key]['right']
        first['perm_n_predict_calls'] = 6
    elif problem == 'spread':
        first['perm_drop_sd_by_rep']['right'] = float('nan')
    elif problem == 'share':
        del first['perm_share_by_rep']['right']
    elif problem == 'negative':
        first['perm_share_by_rep']['right'] = 0.0
    elif problem == 'repeats':
        first.update(perm_repeats=4, perm_n_predict_calls=9)
    elif problem == 'calls':
        first['perm_n_predict_calls'] -= 1
    elif problem == 'baseline':
        first['perm_baseline_score'] += 0.1
    elif problem == 'fold':
        record['fold'] = 3
    elif problem == 'samples':
        record['n_train'] += 1
    elif problem == 'error':
        first['perm_error'] = 'synthetic error'
    report['summary_by_model'] = c22._summarise(report['per_fold'], MODELS)
    if problem == 'summary':
        report['summary_by_model']['svm']['hybrid1']['perm_drop_by_rep']['left']['mean'] += 0.1
    with pytest.raises(ValueError, match='c22'):
        permutation_results.validate(report, TASK, 5)


def _writer(monkeypatch, tmp_path, task, *, full=False):
    """Use the real c22 writer, shuffles and checkpoints with synthetic predictions."""
    for key in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_AUG', 'KIRBY_FORCE_RERUN',
                'KIRBY_PAPERS_EXTRA_SEARCH', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    if task == TASK:
        monkeypatch.setitem(complexity_helpers.DATASET_REPS, task,
                            complexity_helpers.DATASET_REPS['herg_ki'])
    views = list(complexity_helpers.DATASET_REPS[task]['general'])
    info = require(task)
    rows = np.arange(25)
    folds = [(np.setdiff1d(rows, va), va) for va in np.array_split(rows, 5)]
    reps = {name: np.tile(rows[:, None], (1, 16)) for name in views}
    from _papers_training_fixture import defer
    defer(reps)
    data = dict(dataset_name=task, reps=reps, labels=rows, groups=rows, task_type=info.task_type)
    calls, failing = [], set()

    def searches(*args, fold_i, **kwargs):
        calls.append(fold_i)
        models = plan._registered_models(task)
        results = []
        for model in models:
            evaluator = _matched_evaluator_name(model) or 'rf'
            count = 2 if len(views) > 2 else None
            for budget in (10, 25):
                # A stored row can carry the view count on its blueprint only.
                bp = SimpleNamespace(objective='predictive', budget=budget, rep_count=count)
                results.append(dict(model=model, score_mean=0.4, blueprint=bp,
                                    budget=budget, step_size=_DEFAULT_STEP_SIZE,
                                    internal_evaluator=evaluator, allocation_method='power_2',
                                    importance_method='lightgbm_gain', tune=False))
                if full:
                    results[-1]['full_search'] = budget == 25
        return {'none': SimpleNamespace(dataset_name=task, metric_name=info.metric,
                                        lower_is_better=info.lower_is_better, all_results=results,
                                        baselines={r: dict.fromkeys(models, 0.4) for r in views})}

    def build(train, val, y, bp, **kwargs):
        first, second = views[:2]
        # In fold 1 both budgets pick the same features. The real selector
        # must keep only the first hybrid and record the skipped label.
        counts = {first: 2, second: 3 if bp.budget == 10 or calls[-1] == 1 else 9}
        fi = {name: dict(n_features=n, selected_indices=list(range(n))) for name, n in counts.items()}
        fi['allocation'] = {first: bp.budget // 2, second: bp.budget - bp.budget // 2}
        if bp.rep_count:
            fi['rep_count_applied'] = bp.rep_count

        def matrix(parts):
            return np.column_stack([parts[name][:, :n] for name, n in counts.items()])

        return matrix(train), matrix(val), fi

    def metric(y, predicted):
        return float(np.mean(np.abs(y - predicted)))

    def predict(model, features, metric_fn):
        if calls[-1] in failing:
            raise ValueError('synthetic shuffling failure')
        return features[:, 0]

    monkeypatch.setattr(c22, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(c22, 'get_domain_metric', lambda d: (info.metric, metric, info.lower_is_better))
    monkeypatch.setattr(_shared, 'fold_searches', searches)
    for module in (c22, _shared):
        monkeypatch.setattr(module, 'get_model_factories', lambda models, **kw: dict.fromkeys(models, object))
        monkeypatch.setattr(module, 'build_fold_hybrid', build)
        monkeypatch.setattr(module, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    monkeypatch.setattr(c22, '_fit_score', lambda train, val, *a: (0.0, object(), train, val))
    monkeypatch.setattr(c22, '_predict_for_metric', predict)

    def run():
        calls.clear()
        result = c22.run(data, dict(n_splits=5), str(tmp_path), task)
        result['_rep_dims'] = complexity_helpers.rep_dim_summary(reps)
        result.update(dataset=task, prediction_task=task, result_status='ok', metric_name=info.metric)
        return json.loads(json.dumps(result, allow_nan=False))

    return run, calls, failing


def test_c22_rechecks_training_features_when_resuming(monkeypatch, tmp_path):
    run, calls, _ = _writer(monkeypatch, tmp_path, TASK)
    report = run()
    assert report['per_fold'][0]['training_view_widths']['graph_kernel'] == 15
    assert report['per_fold'][1]['training_view_widths']['graph_kernel'] == 16
    path = Path(_checkpoint.experiment_sidecar(str(tmp_path), c22.EXPERIMENT_DIR, TASK))
    saved = _checkpoint.Checkpoint(path, json.loads(path.read_text().splitlines()[0])['identity'])
    fold = saved.get(fold=2)
    fold['training_views']['graph_kernel']['features_sha256'] = '0' * 64
    assert saved.put(fold, fold=2)
    assert run() == report
    assert calls == [2]


@pytest.mark.parametrize('task', plan.PAPER2_DATASETS)
def test_writer_and_reader_use_the_same_registered_views_and_models(monkeypatch, tmp_path, task):
    run, calls, _ = _writer(monkeypatch, tmp_path, task)
    report = run()
    assert calls == list(range(5))
    assert all(len(block['hybrids']) == 1 and block['hybrids_skipped_identical_features']
               for block in report['per_fold'][1]['models'].values())
    monkeypatch.setenv('KIRBY_SEARCH_BUDGETS', '10')
    permutation_results.validate(report, task, 5)


@pytest.mark.parametrize('task', ['logd', TASK, 'chembl_qsar_fxa'])
def test_resume_only_damaged_fold_and_never_save_failed_shuffling(monkeypatch, tmp_path, task):
    run, calls, failing = _writer(monkeypatch, tmp_path, task)
    report = run()
    path = Path(_checkpoint.experiment_sidecar(str(tmp_path), c22.EXPERIMENT_DIR, task))
    saved = _checkpoint.Checkpoint(path, json.loads(path.read_text().splitlines()[0])['identity'])
    fold = saved.get(fold=3)
    hybrid = fold['models'][report['models'][-1]]['hybrids'][1]
    hybrid['perm_drop_sd_by_rep'].popitem()
    assert saved.put(fold, fold=3)
    damaged = path.read_bytes()
    failing.add(3)
    with pytest.raises(ValueError, match='c22'):
        run()
    assert calls == [3]
    assert path.read_bytes() == damaged
    failing.clear()
    repaired = run()
    assert calls == [3]
    assert repaired == report
    permutation_results.validate(repaired, task, 5)
    run()
    assert calls == []


def test_c22_preserves_a_tied_full_winner_on_resume(monkeypatch, tmp_path):
    run, calls, _ = _writer(monkeypatch, tmp_path, 'herg_ki', full=True)
    report = run()
    assert calls == list(range(5))
    for fold in report['per_fold']:
        for group in fold['models'].values():
            first = group['hybrids'][0]
            assert first['full_search'] is True and first['budget'] == 25
    permutation_results.validate(report, 'herg_ki', 5)
    assert run() == report and not calls


def test_c22_matches_the_full_budget_when_the_training_score_ties(report):
    for fold in report['per_fold']:
        for block in fold['models'].values():
            first, second = block['hybrids']
            assert first['training_rows_score'] == second['training_rows_score']
            block['hybrids'] = [dict(second, slot='hybrid1', full_search=True),
                                dict(first, slot='hybrid2', full_search=False)]
    report['summary_by_model'] = c22._summarise(report['per_fold'], MODELS)
    permutation_results.validate(report, TASK, 5)
    first, second = report['per_fold'][0]['models']['svm']['hybrids']
    first.update(full_search=False)
    second.update(full_search=True)
    with pytest.raises(ValueError, match='ranking'):
        permutation_results.validate(report, TASK, 5)
