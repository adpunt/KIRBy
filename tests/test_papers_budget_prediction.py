"""An opt-in C33 comparison can supply a prediction only for its own training fold."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from experiments import _shared, reduction_record
from experiments.papers import (budget_prediction as prediction, budget_schedule as schedule,
                                budget_training as training, ledger, selected_features)
from test_papers_budget_results import _write

TASK = 'tz_her2_binary'
FOLDS = list(range(5))


@pytest.fixture
def saved(tmp_path, monkeypatch):
    settings = ledger.default_settings(tmp_path / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings[schedule.FIELD] = {TASK: dict(folds=FOLDS, settings_from='training_fold',
                                         c33_augmentation=['none'])}
    source = {}
    grid = reduction_record.standard_grid(TASK)
    lists = {k: list(grid[k]) for k in training.AXES}
    sources = [dict(id=str(i) * 16, lists=lists) for i in FOLDS]
    reference = {'id': 'a' * 16}
    monkeypatch.setattr(reduction_record, 'reduced_record', lambda *a, **k: reference)
    monkeypatch.setattr(training, '_individual', lambda *a: sources)
    request = schedule.configure(ledger.reduction_request(settings, dict(dataset=TASK)),
                                 settings, TASK, 'paper2', 'c33')
    request['records'] = {TASK: reference['id']}
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    result = _write(monkeypatch, TASK, source=source, large=True, reduction=request, run=tmp_path)
    result.update(prediction_task=TASK, result_status='ok')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv('KIRBY_REDUCED_SEARCH')
    path = prediction._file(settings, TASK)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return settings, source, path, result, sources


def original(result, score=.5625):
    items = {name: dict(model=name, score_mean=score, budget=1000, tune=False,
                        allocation_method='power_2', importance_method='lightgbm_gain',
                        internal_evaluator='lightgbm', rep_count=None, rep_subset='all',
                        n_folds_scored=5, step_size=5) for name in result['models']}
    return SimpleNamespace(dataset_name=TASK, metric_name='auc', lower_is_better=False,
                           baselines={'a': dict.fromkeys(items, .5), 'b': dict.fromkeys(items, .6)},
                           best_by_model=items, all_results=list(items.values()),
                           best_by_model_budget={k: {1000: v} for k, v in items.items()})


def dispatch(settings, monkeypatch, step='paper2', key='c02'):
    env = {prediction.VARIABLE: 'old request'}
    selected_features.configure(env, settings, TASK, step, key)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return env


@pytest.mark.parametrize('step,key', [('paper2', 'c02'), ('paper3', 's02')])
def test_winning_budget_enters_both_predictions(saved, monkeypatch, step, key):
    settings, source, path, result, _ = saved
    dispatch(settings, monkeypatch, step, key)
    evidence = {prediction.FIELD: sha256(path.read_bytes()).hexdigest()}
    assert selected_features.identity() == evidence
    with selected_features.checking(settings, TASK, step, key, evidence):
        pass
    with pytest.raises(ValueError, match='C33'):
        with selected_features.checking(settings, TASK, step, key, {}):
            pass
    main = original(result)
    search = prediction.attach(main, settings, TASK, source, 0, 5, 42, 5)
    assert not hasattr(main, 'c33_candidates')
    assert len(search.c33_candidates) == 2 * len(result['models'])
    assert all('heldout' not in item for item in search.c33_candidates)
    for model in result['models']:
        best = _shared.get_best_for_downstream(search, model)
        assert best['budget'] == best['blueprint'].budget == 8000
        assert best['score_mean'] == .625
        fixed = _shared.get_best_for_downstream(search, model, budget=1000)
        assert fixed is main.best_by_model[model]
        assert _shared.get_best_for_downstream(main, model) is fixed
        selected = _shared.top_hybrids(search, model, n=2)['selected']
        assert [r['budget'] for r in selected] == [8000, 1000]
        fixed = _shared.top_hybrids(search, model, n=1, budget=1000)['selected']
        assert fixed[0]['budget'] == 1000
        bigger = prediction.attach(original(result, .75), settings, TASK, source, 0, 5, 42, 5)
        assert _shared.get_best_for_downstream(bigger, model)['budget'] == 1000
        searches = {'none': search, 'capped': original(result, .875), 'uncapped': original(result, .75)}
        monkeypatch.setattr(_shared, 'fold_searches', lambda *a, **kw: searches)
        args = dict(source, train_idx=list(range(48)), fold_i=0, n_outer_folds=5,
                    dataset_name=TASK, models=[model], metric='auc')
        alternatives = _shared.fold_standard_selection(
            **args, n_hybrids=3, distinct_features=False)[model]['hybrids']
        assert [(r['budget'], r['aug_condition']) for r in alternatives][:3] == [
            (1000, 'capped'), (1000, 'uncapped'), (8000, 'none')]


@pytest.mark.parametrize('step,key', [('paper2', 'c33'), ('paper2', 'c21'), ('paper2', 'c04'),
                                      ('paper3', 's01'), ('paper3', 'n26__anything'),
                                      ('search_pruned', 'search_f0')])
def test_unrelated_workers_cannot_inherit_a_comparison(step, key):
    settings = {schedule.FIELD: {TASK: {}}, 'searches': {}}
    env = {prediction.VARIABLE: 'old request'}
    selected_features.configure(env, settings, TASK, step, key)
    assert prediction.VARIABLE not in env


@pytest.mark.parametrize('change', ['source', 'folds', 'grid', 'reordered', 'settings', 'old',
                                    'inner score', 'second', 'tuned', 'partial'])
def test_refuse_mismatched_comparison_before_prediction(saved, change):
    settings, _, path, result, sources = saved
    item = result[training.FIELD][0]
    first, second = result['per_fold'][0]['models'][result['models'][0]]['hybrids']
    if change == 'source':
        sources[0]['id'] = 'b' * 16
    elif change == 'folds':
        result['per_fold'][0]['fold'] = False
    elif change == 'grid':
        result['search_grid']['rep_counts'].append(999)
    elif change == 'reordered':
        result[training.FIELD].reverse()
    elif change == 'settings':
        item['settings']['allocation_methods'].reverse()
    elif change == 'old':
        del result[training.FIELD]
    elif change == 'inner score':
        first['inner_scores'][1] = .75
    elif change == 'second':
        second.pop('rebuild')
    elif change == 'tuned':
        second['rebuild']['tuned'] = True
    elif change == 'partial':
        result.pop('by_model_budget')
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        prediction.identity(settings, TASK)


def test_worker_cannot_mix_inputs_or_results_across_restarts(saved, monkeypatch):
    settings, source, path, result, _ = saved
    dispatch(settings, monkeypatch)
    search = original(result)
    with pytest.raises(ValueError, match='inner folds'):
        prediction.attach(search, settings, TASK, source, 0, 5, 42, 4)
    for key in ('labels', 'groups', 'reps'):
        other = deepcopy(source)
        if key == 'reps':
            other[key]['a'][:, 3] += 1
        else:
            other[key] = other[key][::-1]
        with pytest.raises(ValueError):
            prediction.attach(search, settings, TASK, other, 0, 5, 42, 5)
    with pytest.raises(ValueError):
        prediction.worker('logd')
    path.write_text(json.dumps(result, indent=2))
    with pytest.raises(ValueError, match='changed'):
        prediction.attach(search, settings, TASK, source, 0, 5, 42, 5)


def test_c02_reports_the_larger_selection_without_rewriting_the_fixed_comparison(saved, monkeypatch):
    import numpy as np
    from kirby.find_best_hybrid import nested_cv_outer_folds
    from experiments.complexity import c02_complexity_grid as grid, c24_blueprint_transfer as transfer
    from experiments.papers import c03, view_results

    settings, source, _, result, _ = saved
    dispatch(settings, monkeypatch)
    search = prediction.attach(original(result), settings, TASK, source, 0, 5, 42, 5)
    models = result['models']
    budgets = list(_shared.FULL_BUDGETS)
    # The eight original scores per model stay available for fixed comparisons.
    search.all_results = []
    for model in models:
        bp = next(r['blueprint'] for r in search.c33_candidates if r['budget'] == 10 and r['model'] == model)
        for b in budgets:
            score = .5625 if b == 10 else .375
            search.all_results.append(dict(search.best_by_model_budget[model][1000],
                budget=b, n_features=6, score_mean=score, score_std=0., blueprint=bp,
                fold_scores=[score] * 5))
        _, entry = transfer._best_entry_for_model({'none': search}, model, False, task_type='classification')
        assert entry['budget'] == entry['blueprint'].budget == 8000
    monkeypatch.setattr(_shared, 'fold_searches', lambda *a, **kw: {'none': search})
    monkeypatch.setattr(grid, 'build_fold_hybrid', _shared.build_fold_hybrid)

    class Classifier:
        def fit(self, x, y):
            pass

        def predict(self, x):
            return np.zeros(len(x))

    import importlib
    monkeypatch.setattr(importlib.import_module('kirby.find_best_hybrid'), 'get_model',
                        lambda *args, **kwargs: Classifier())
    tr, va = nested_cv_outer_folds(source['reps'], source['labels'], source['groups'],
                                    5, 42, 'classification')[0]
    widths = {k: x.shape[1] for k, x in source['reps'].items()}
    from experiments.similarity.similarity_helpers import fold_similarity_selection

    similarity = fold_similarity_selection(source, TASK, train_idx=tr, fold_i=0,
                                           n_outer_folds=5, neighbour_spaces=False)
    assert not similarity['unavailable']
    assert all(similarity['models'][m]['hybrids'][0]['budget'] == 8000 for m in models)
    assert similarity['distance_hybrid'] is similarity['similarity_hybrid'] is None
    row = grid._run_fold(0, tr, va, **source, augs={}, dataset_name=TASK, n_outer=5,
                         models=models, factories=dict.fromkeys(models, Classifier),
                         budgets=budgets, general_names=list(source['reps']), metric_name='auc',
                         metric_fn=lambda y, pred: .5, lower_is_better=False,
                         X_concat=np.hstack(list(source['reps'].values())), aug_tiers=[],
                         dist_factories={}, mutations=np.ones(len(va), dtype=int))
    assert len(row['configs']) == len(budgets) * len(models)
    assert set(row['pca']) == set(budgets) | {8000}
    for m in models:
        assert set(row['heatmap'][m]) == set(budgets)
        assert row['best_by_model'][m]['budget'] == 8000
        assert row['standard_selection'][m]['hybrids'][0]['budget'] == 8000
        summary = c03._model(dict(dataset=TASK, lower_is_better=False, per_fold=[row]), m)
        assert summary['budget'] == 8000
    view_results.validate_c02_fold(row, TASK, 0, 5, len(tr), len(va), models, widths)
    digest = selected_features.identity()
    monkeypatch.delenv(prediction.VARIABLE)
    with pytest.raises(ValueError):
        view_results.validate_c02_fold(row, TASK, 0, 5, len(tr), len(va), models, widths)
    with selected_features.checking(settings, TASK, 'paper2', 'c02', digest):
        def read(item):
            view_results.validate_c02_fold(json.loads(json.dumps(item)), TASK, 0, 5, len(tr), len(va),
                                          models, widths, saved=True)
        read(row)
        original_copy = deepcopy(row)
        for change in ('missing', 'width', 'budget', 'training', 'method'):
            bad = deepcopy(original_copy)
            if change == 'missing':
                bad['pca'].pop(8000)
            elif change == 'width':
                bad['pca'][8000][models[0]]['n_components'] -= 1
            elif change == 'budget':
                bad['standard_selection'][models[0]]['hybrids'][0]['budget'] = 4000
            elif change == 'training':
                bad['c33_training_scores'][models[0]]['8000'] += .25
            else:
                bad['standard_selection'][models[0]]['hybrids'][0]['rep_count'] = 2
            with pytest.raises(ValueError):
                read(bad)


def test_verify_rebuilds_once_but_recheck_inputs_on_every_read(saved, monkeypatch):
    from kirby.find_best_hybrid import nested_cv_outer_folds
    from experiments.papers import paper2_views

    settings, source, _, result, _ = saved
    dispatch(settings, monkeypatch)
    calls, prepared = [], []
    build, fit = _shared.build_fold_hybrid, paper2_views.fit

    def counted(*args, **kwargs):
        calls.append(args[3].budget)
        return build(*args, **kwargs)

    def prepare(*args):
        prepared.append(True)
        return fit(*args)

    monkeypatch.setattr(_shared, '_FOLD_SEARCH_MEMO', {})
    monkeypatch.setattr(_shared, 'build_fold_hybrid', counted)
    monkeypatch.setattr(paper2_views, 'fit', prepare)

    def read(data):
        return prediction.attach(original(result), settings, TASK, data, 0, 5, 42, 5)

    one = read(source)
    count = 2 * len(result['models'])
    assert len(calls) == count and len(prepared) == 1
    two = read(deepcopy(source))
    assert len(calls) == count and len(prepared) == 2
    assert one.c33_candidates[0]['blueprint'] is not two.c33_candidates[0]['blueprint']
    train, test = nested_cv_outer_folds(source['reps'], source['labels'], source['groups'],
                                        5, 42, source['task_type'])[0]
    for field in ('labels', 'views'):
        bad = deepcopy(source)
        if field == 'labels':
            bad['labels'] = 1 - bad['labels']
        else:
            bad['reps']['b'][train[0], 0] += 1
        with pytest.raises(ValueError, match='training'):
            read(bad)
    assert len(calls) == count
    changed = deepcopy(source)
    changed['reps']['b'][test[0], 0] += 1
    for _ in range(2):
        with pytest.raises(ValueError, match='Different features'):
            read(changed)
    assert len(calls) == count + 2
    read(source)
    assert len(calls) == count + 2
    _shared._FOLD_SEARCH_MEMO.clear()
    read(source)
    assert len(calls) == 2 * count + 2


def test_c24_transfers_use_large_winner_only_for_one_excluded_fold(saved, monkeypatch):
    from experiments.papers import transfer_results

    settings, _, _, result, _ = saved
    dispatch(settings, monkeypatch, 'paper2', 'c24')
    model = result['models'][0]
    entry = result['per_fold'][0]['models'][model]['hybrids'][0]
    fields = ('allocation_method', 'importance_method', 'internal_evaluator',
              'budget', 'aug_condition', 'rep_count')
    row = dict(hybrid={k: entry[k] for k in fields}, training_rows_score=entry['training_rows_score'],
               heldout_score=.25, width_built=6, features_by_rep=entry['features_by_rep'])
    args = reduction_record.standard_grid(TASK), model, {'a': 60, 'b': 60}, {}, 'selection'
    transfer_results._recipe(row, *args, fold=0)
    with pytest.raises(ValueError, match='c24'):
        transfer_results._recipe(row, *args)
    with pytest.raises(ValueError, match='c24'):
        transfer_results._recipe(dict(row, training_rows_score=.875), *args, fold=0)


def test_c08_verifies_the_selected_budget_on_every_fold(saved, monkeypatch):
    import numpy as np
    from experiments.complexity import c08_calibration as c08, complexity_helpers
    from experiments.papers import additional_search, conformal_results
    import importlib
    from test_papers_conformal_results import _Model

    settings, source, _, result, _ = saved
    dispatch(settings, monkeypatch, 'paper2', 'c08')
    monkeypatch.setattr(importlib.import_module('kirby.find_best_hybrid'), 'get_model',
                        lambda *args, **kwargs: _Model())
    models = result['models']
    searches = {}
    for i in FOLDS:
        search = prediction.attach(original(result), settings, TASK, source, i, 5, 42, 5)
        for candidate in search.c33_candidates:
            if candidate['budget'] == 10:
                model = candidate['model']
                same = next(x for x in search.all_results if x['model'] == model)
                same.update(budget=10, blueprint=candidate['blueprint'],
                            n_features=6, score_std=0., fold_scores=[.5625] * 5)
        searches[i] = {'none': search}

    def read(*args, **kw):
        return searches[kw['fold_i']]

    monkeypatch.setattr(_shared, 'fold_searches', read)
    monkeypatch.setattr(c08, 'fold_searches', read)
    monkeypatch.setattr(c08, 'build_fold_hybrid', _shared.build_fold_hybrid)
    monkeypatch.setattr(c08, 'get_model_factories', lambda *a, **kw: dict.fromkeys(models, _Model))
    monkeypatch.setattr(c08, '_cal_split', lambda groups, n, want, i: (
        np.arange(8 + i, n), np.arange(8 + i)))
    data = c08.run(source, dict(n_splits=5), None, TASK)
    dims = [[k, v.shape[1]] for k, v in source['reps'].items()]
    data.update(dataset=TASK, prediction_task=TASK, result_status='ok', has_computed_results=True,
                _rep_dims=complexity_helpers.rep_dim_summary(source['reps']),
                input_fingerprint=dict(n_samples=len(source['labels']), n_splits=5, reps=dims,
                                       **additional_search.importance_identity(TASK)))
    for fold in data['per_fold']:
        for name in models:
            entry = fold['models'][name]['hybrids'][0]
            assert entry['budget'] == entry['conditions']['optimal']['budget_asked'] == 8000
            assert entry['conditions']['optimal']['train_row_score'] == .625
    checked = selected_features.identity()
    monkeypatch.delenv(prediction.VARIABLE)
    with selected_features.checking(settings, TASK, 'paper2', 'c08', checked):
        conformal_results.validate(json.loads(json.dumps(data)), TASK, 5)
        entry['conditions']['optimal']['train_row_score'] = .75
        with pytest.raises(ValueError, match='c08'):
            conformal_results.validate(data, TASK, 5)


def test_explicit_extra_folds_reach_the_writer_and_predictions(tmp_path, monkeypatch):
    from experiments.papers import paper2
    from test_papers_budget_results import TASK as task

    settings = ledger.default_settings(tmp_path / 'cache', None)
    settings['experiments_search'] = 'pruned'
    assert paper2.comparison_folds(task, 'c33', 5) == [0, 1, 2]
    settings[schedule.FIELD] = {task: dict(folds=FOLDS, planned_folds=[0, 1, 2],
                                          settings_from='training_fold', c33_augmentation=['none'])}
    source = {}
    grid = reduction_record.standard_grid(task)
    lists = {k: list(grid[k]) for k in training.AXES}
    sources = [dict(id=str(i) * 16, lists=lists) for i in FOLDS]
    reference = {'id': 'a' * 16}
    monkeypatch.setattr(reduction_record, 'reduced_record', lambda *a, **k: reference)
    monkeypatch.setattr(training, '_individual', lambda *a: sources)
    request = schedule.configure(ledger.reduction_request(settings, dict(dataset=task)),
                                 settings, task, 'paper2', 'c33')
    request['records'] = {task: reference['id']}
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    result = _write(monkeypatch, task, source=source, large=True, reduction=request,
                    run=tmp_path, expected_folds=5)
    result.update(prediction_task=task, result_status='ok')
    assert [item['fold'] for item in result['per_fold']] == FOLDS
    assert result['min_train_rows'] == min(result['outer_train_rows'])
    assert [x['pruned'] for x in result[training.FIELD]] == [x['id'] for x in sources]
    path = prediction._file(settings, task)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    monkeypatch.delenv('KIRBY_REDUCED_SEARCH')
    env = {}
    selected_features.configure(env, settings, task, 'paper2', 'c02')
    monkeypatch.setenv(prediction.VARIABLE, env[prediction.VARIABLE])
    for fold in (3, 4):
        baseline = original(result)
        baseline.dataset_name, baseline.metric_name, baseline.lower_is_better = task, 'rmse', True
        search = prediction.attach(baseline, settings, task, source, fold, 5, 42, 5)
        for model in result['models']:
            chosen = _shared.get_best_for_downstream(search, model)
            assert chosen['budget'] == chosen['blueprint'].budget == 8000
            assert chosen['score_mean'] == .375
            assert _shared.get_best_for_downstream(search, model, budget=1000)['budget'] == 1000
    with pytest.raises(ValueError, match='training fold'):
        paper2.validate({k: v for k, v in result.items() if k != training.FIELD}, task, 'c33', settings)
    settings.pop(schedule.FIELD)
    with pytest.raises(ValueError):
        paper2.validate(result, task, 'c33', settings)
