"""Synthetic saved folds only. No data loader or estimator is used."""
from importlib import import_module
import json
import pickle
from dataclasses import replace

import numpy as np
import pytest

from experiments import _shared, reduced_search
from experiments.papers import audit, clean_read, ledger, pruned_winners, search_inputs, training_views
from experiments.papers import full_search_audit as full
from kirby.hybrid import RANKING_METRICS, internal_holdout_split
from kirby.result_cache import ResultCache

engine = import_module('kirby.find_best_hybrid')
_create_scores = ResultCache.__init__


def _allocations(namespace, data, train, evaluators, spec):
    metrics = tuple(sorted(k for k, (fn, _) in engine.BUILTIN_METRICS.items()
                           if fn is not engine._sac_not_a_prediction_metric
                           and k not in engine._PERIOD_AWARE_METRIC_NAMES))
    reps = training_views.training_subset(data['reps'], train)
    y, g = data['labels'][train], data['groups'][train]
    splitter, _ = engine._make_cv_splitter(g, 5, 42, task_type=spec.task_type, shrink_to_fit=True)
    for i, (tr, _) in enumerate(splitter.split(next(iter(reps.values())), y, g)):
        carve = internal_holdout_split(len(tr), y[tr], g[tr], dataset_name=namespace)
        key = engine._fold_input_hash({k: engine._training_split(x, tr)[0] for k, x in reps.items()},
                                      y[tr], *carve)
        for ev in evaluators:
            path = engine._fold_score_cache_path(namespace, 'alloc', i, ev, key)
            meta = dict(kind='fold_alloc', evaluator=ev, fold_idx=i, input_hash=key,
                        metrics=metrics, ranking_metrics_graded=tuple(RANKING_METRICS))
            values = {k: dict.fromkeys(reps, -.75) for k in metrics}
            if i == 0:
                values[spec.metric][next(iter(reps))] = np.nan
            assert engine._save_cache_with_meta(path, meta, dict(
                default_scores=dict.fromkeys(reps, .5), metric_scores=values))


@pytest.fixture
def fold(tmp_path, monkeypatch, request):
    task = 'herg_ic50'
    spec = full.require(task)
    settings = ledger.default_settings(tmp_path / 'cache', None)
    methods = getattr(request, 'param', ())
    if methods:
        settings['searches']['pruned']['augmentation'] = list(methods)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    for k, v in ledger.settings_env(settings, 'pruned').items():
        monkeypatch.setenv(k, v)
    for k in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_REPS_EXCLUDE', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPERS_CLEAN_READ', '1')
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    monkeypatch.setattr(_shared, '_FOLD_SEARCH_MEMO', {})
    data = dict(labels=np.arange(30, dtype=float), groups=np.arange(30),
                reps={k: np.full((30, 4), i, dtype=float)
                      for i, k in enumerate(full._representations(task))})
    tr, va = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                          5, 42, spec.task_type)[0]
    suffix = reduced_search.clean_tier(task).partition('__cond-')[2]
    data['smiles'] = ['CC', 'CCC', 'CN'] * 10
    inputs = search_inputs.record(task, data, tr, va, fold=0, n=5, seed=42, suffix=suffix)
    del data['smiles']
    _, marker = search_inputs._paths(settings, task, 'pruned', 0)
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(inputs))
    path = pruned_winners._database(settings, task, 0)
    from _papers_search_fixture import write_pruning_record
    entries = []
    for (tier, objective), (_, metric, grid) in full._searches(task).items():
        for model in grid['models']:
            for name, x in data['reps'].items():
                base = engine._baseline_cache_path(path.stem, name, model, metric, 5, 42,
                                                   objective=objective)
                meta = engine._make_baseline_meta(path.stem, name, x[tr].shape, model,
                                                  metric, 5, 42, data['labels'][tr],
                                                  data['groups'][tr], objective=objective)
                meta['rep_hash'] = engine._hash_array(x[tr])
                if name in inputs.get('training_views', {}):
                    meta['training_view_id'] = x.training(tr).kirby_training_id
                assert engine._save_cache_with_meta(base, meta, dict(
                    score=1., fold_scores=[1.]*5, dimension=x.shape[1], secondary={}))
            for b in grid['budgets']:
                ev = next(v for v in grid['internal_evaluators'] if v != 'match')
                bp = engine.Blueprint(list(data['reps']), 'performance_weighted', 'deeplift', b,
                                      internal_evaluator=ev, augmentation_strategy='none',
                                      n_folds=5, metric=metric, objective=objective,
                                      lower_is_better=objective == 'predictive' and spec.lower_is_better)
                entries.append(dict(full._constants(task), model=model, tier=tier, objective=objective,
                                    allocation_method=bp.allocation_method, importance_method=bp.importance_method,
                                    budget=b, metric=metric, ranking_metric=metric, blueprint=bp,
                                    internal_evaluator=ev, rep_count=None, score_mean=.25, score_std=0.,
                                    n_features=b, fold_scores=[.25]*5, labels_hash=inputs['labels_hash'],
                                    groups_hash=inputs['groups_hash'], rep_pool=repr(tuple(sorted(inputs['widths'].items())))))
                entries.append(dict(entries[-1], allocation_method='power_2',
                                    blueprint=replace(bp, allocation_method='power_2')))
        selected = [('all', r['allocation_method'], r['budget'], r['importance_method'],
                     r['model'], r['internal_evaluator'], r['rep_count'])
                    for r in entries if r['tier'] == tier]
        write_pruning_record(path, inputs, tier, grid, selected)
    _allocations(path.stem, data, tr, {r['internal_evaluator'] for r in entries}, spec)
    with ResultCache(path.stem, path.parent.parent) as db:
        db.upsert_rows(entries[::-1])
        db.conn.execute('DROP INDEX ix_identity')
        db.conn.commit()
    pruned_winners.save(tmp_path, settings, task, 0, inputs)

    if methods:
        import shutil
        from experiments.papers import main_augmentation as aug
        data['augmentations'] = {k: np.arange(60).reshape(30, 2) for k in aug.donors(task)}
        for method in methods:
            other = aug.cache(settings, 'pruned', method)
            donor_db, donor_path = search_inputs._paths(settings, task, 'pruned', 0, method)
            for folder in ('baselines', 'fold_scores'):
                shutil.copytree(path.parent.parent / folder, other / folder)
            details = search_inputs.record(task, data, tr, va, fold=0, n=5, seed=42,
                                           suffix=suffix, method=method)
            donor_path.parent.mkdir(parents=True)
            donor_path.write_text(json.dumps(details))
            new = []
            for r in entries:
                score = .125 if r['objective'] == 'predictive' else .5
                new.append(dict(r, **aug.constants(task, method), score_mean=score,
                                fold_scores=[score] * 5,
                                blueprint=replace(r['blueprint'], augmentation_strategy=method)))
            for (tier, _), (_, _, grid) in full._searches(task).items():
                selected = [('all', r['allocation_method'], r['budget'], r['importance_method'],
                             r['model'], r['internal_evaluator'], r['rep_count'])
                            for r in new if r['tier'] == tier]
                write_pruning_record(donor_db, details, tier, grid, selected)
            with ResultCache(donor_db.stem, other) as db:
                db.upsert_rows(new)
            pruned_winners.save(tmp_path, settings, task, 0, details, method=method)

    def forbidden(*args, **kwargs):
        pytest.fail('Opened a writable search database or started a fit')

    monkeypatch.setattr(engine, 'find_best_hybrid', forbidden)
    monkeypatch.setattr(engine, 'get_model', forbidden)
    monkeypatch.setattr(ResultCache, '__init__', forbidden)
    return path, dict(data, train_idx=tr, dataset_name=task, task_type=spec.task_type,
                      fold_i=0, n_outer_folds=5,
                      condition_suffix=suffix)


@pytest.mark.parametrize('tier,objective', [('general', 'predictive'),
                                           ('general_distance', 'predictive'),
                                           ('general', 'similarity')])
def test_only_read_saved_scores(fold, tier, objective):
    path, args = fold
    before = audit._stamp(path), path.read_bytes(), set(path.parent.iterdir())
    result = _shared.fold_searches(**args, tier=tier, objective=objective)['none']
    assert _shared.search_on_fold(**args, tier=tier, objective=objective)['none'] is result
    assert result.fold0_pruned and result.best_by_model and result.baseline_fold_scores
    if tier == 'general_distance':
        assert set(result.best_by_model) == {'knn'}
    if objective == 'similarity':
        assert result.metric_name == engine._objective_metric_name('similarity')
        assert not result.alloc_cache
    else:
        assert result.metric_name == full.require(args['dataset_name']).metric
        assert result.all_results[0]['blueprint'].rep_scores == dict.fromkeys(args['reps'], -.75)
    assert before == (audit._stamp(path), path.read_bytes(), set(path.parent.iterdir()))


def test_ties_follow_search_order_and_undefined_views_remain_visible(fold, capsys):
    _, args = fold
    search = _shared.fold_searches(**args)['none']
    grid = pruned_winners.standard_grid(args['dataset_name'])
    assert [(r['allocation_method'], r['model'], r['budget']) for r in search.all_results] == [
        (a, m, b) for a in ('performance_weighted', 'power_2')
        for m in grid['models'] for b in grid['budgets']]
    assert all(r['allocation_method'] == 'performance_weighted' for r in search.best_by_model.values())
    bp = search.all_results[0]['blueprint']
    view = next(iter(args['reps']))
    assert np.isnan(search.alloc_cache[0, bp.internal_evaluator, search.metric_name][view])
    assert search.alloc_cache[0, bp.internal_evaluator][view] == .5
    assert bp.rep_scores[view] == -.75
    assert f'undefined {search.metric_name} allocation scores for {view}' in capsys.readouterr().out


@pytest.mark.parametrize('missing', ['metrics', 'ranking_metrics_graded'])
def test_allocation_metadata_is_required(fold, missing):
    path, args = fold
    for file in (path.parent.parent / 'fold_scores' / path.stem).glob('alloc__f0__*.pkl'):
        stored = pickle.loads(file.read_bytes())
        del stored['_cache_meta'][missing]
        file.write_bytes(pickle.dumps(stored))
    with pytest.raises(SystemExit, match='incompatible allocation scores'):
        _shared.fold_searches(**args)


@pytest.mark.parametrize('objective', ['predictive', 'similarity'])
def test_baseline_dimension_and_rounded_mean(fold, objective):
    path, args = fold
    task = args['dataset_name']
    spec = full.require(task)
    model = pruned_winners.standard_grid(task)['models'][0]
    name = next(iter(args['reps']))
    metric = engine._objective_metric_name(objective) if objective == 'similarity' else spec.metric
    file = engine._baseline_cache_path(path.stem, name, model, metric, 5, 42, objective=objective)
    stored = pickle.loads(file.read_bytes())
    values = [np.nan if objective == 'similarity' else .123456] + [.123456]*4
    for invalid in (dict(dimension=8), dict(score=.123456)):
        stored['payload'] = dict(dict(score=.1235, fold_scores=values, dimension=4, secondary={}), **invalid)
        file.write_bytes(pickle.dumps(stored))
        with pytest.raises(SystemExit, match='baseline'):
            _shared.fold_searches(**args, objective=objective)
    stored['payload'].update(score=.1235)
    file.write_bytes(pickle.dumps(stored))
    result = _shared.fold_searches(**args, objective=objective)['none']
    assert result.baselines[name][model] == .1235
    stored['payload'].update(score=np.nan, fold_scores=[np.nan]*5)
    file.write_bytes(pickle.dumps(stored))
    with pytest.raises(SystemExit, match='scores changed'):
        _shared.fold_searches(**args, objective=objective)
    if objective == 'similarity':
        _shared._FOLD_SEARCH_MEMO.clear()
        result = _shared.fold_searches(**args, objective=objective)['none']
        assert np.isnan(result.baselines[name][model])


def test_warm_results_cannot_hide_changed_inputs_or_database(fold):
    path, args = fold
    _shared.fold_searches(**args)
    for wrong in (dict(cache_namespace='other'), dict(train_idx=args['train_idx'][::-1]),
                  dict(condition_suffix=None), dict(budgets=[10]), dict(fixed_grid={}),
                  dict(train_labels=args['labels']), dict(fold_i=1)):
        with pytest.raises(SystemExit, match='cannot read'):
            _shared.fold_searches(**dict(args, **wrong))
    for array in (args['groups'], args['labels'], next(iter(args['reps'].values()))):
        array[0] += 1
        with pytest.raises(SystemExit, match='cannot read'):
            _shared.fold_searches(**args)
        array[0] -= 1
    path.rename(path.with_suffix('.old'))
    with pytest.raises(SystemExit, match='cannot read'):
        _shared.fold_searches(**args)
    assert not path.exists()


def test_missing_scores_cannot_start_a_search(fold, monkeypatch):
    path, args = fold
    before = audit._stamp(path)
    monkeypatch.setattr(clean_read._ReadOnly, 'fetch_rows', lambda *args: [])
    with pytest.raises(SystemExit, match='Incomplete general predictive'):
        _shared.fold_searches(**args)
    assert audit._stamp(path) == before


def test_additional_search_has_a_separate_namespace(fold, monkeypatch):
    _, args = fold
    original = _shared.fold_searches(**args)['none']
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', '{}')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'none')
    monkeypatch.setattr(reduced_search, 'reduce_search', lambda *a: 'abc')
    monkeypatch.setattr(engine, 'find_best_hybrid', lambda **kw: kw['cache_namespace'])
    assert _shared.fold_searches(**args)['none'] == 'reduced_abc_ocv5f0s42'
    with pytest.raises(SystemExit, match='override'):
        _shared.search_on_fold(**args, fixed_grid={'cache_namespace': 'ocv5f0s42'})
    monkeypatch.delenv('KIRBY_REDUCED_SEARCH')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    assert _shared.fold_searches(**args)['none'] is original


@pytest.mark.parametrize('fold', [('capped', 'uncapped')], indirect=True)
def test_augmented_winner_reaches_both_papers_without_new_search(fold):
    _, args = fold
    for tier, objective in [('general', 'predictive'), ('general_distance', 'predictive'),
                            ('general', 'similarity')]:
        loaded = _shared.fold_searches(**args, tier=tier, objective=objective)
        assert set(loaded) == {'none', 'capped', 'uncapped'}
        for method, search in loaded.items():
            assert all(r['blueprint'].augmentation_strategy == method for r in search.all_results)
    options = dict(args, n_base=1, n_hybrids=1, distinct_features=False)
    selected = _shared.fold_standard_selection(**options)
    original = _shared.fold_standard_selection(**options, original_only=True)
    for name, item in selected.items():
        winner = item['hybrids'][0]
        assert winner['aug_condition'] in ('capped', 'uncapped')
        assert winner['score_mean'] == .125
        assert original[name]['hybrids'][0]['aug_condition'] == 'none'
        assert original[name]['hybrids'][0]['score_mean'] == .25
    next(iter(args['augmentations'].values()))[0, 0] += 1
    with pytest.raises(SystemExit, match='Different augmentation donors'):
        _shared.fold_standard_selection(**options)


def test_original_only_reads_the_verified_fold_before_augmentation(fold, tmp_path):
    path, args = fold
    settings = ledger.read_settings(tmp_path)
    settings['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    options = dict(args, n_base=1, n_hybrids=1, distinct_features=False)
    original = _shared.fold_standard_selection(**options, original_only=True)
    for entry in original.values():
        assert entry['hybrids'][0]['aug_condition'] == 'none'
        assert entry['hybrids'][0]['score_mean'] == .25
    with pytest.raises(SystemExit, match='cannot read'):
        _shared.fold_standard_selection(**options)
    with pytest.raises(SystemExit, match='cannot read'):
        _shared.fold_standard_selection(**dict(options, labels=args['labels'] + 1), original_only=True)
    path.rename(path.with_suffix('.old'))
    with pytest.raises(SystemExit, match='cannot read'):
        _shared.fold_standard_selection(**options, original_only=True)


def _save_comparisons(root, args, monkeypatch, *, legacy=False):
    from experiments.papers import full_check, full_budget, main_augmentation as aug, plan, saved_search

    task = args['dataset_name']
    settings = ledger.read_settings(root)
    settings.update(experiments_search='pruned', use_full_winners=True)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    evaluators = set()
    reports = []
    for unit in plan.full_check_units(task, 1):
        model, i, budget, source, cache = full_check._request(root, settings, task, unit)
        inputs = source['input_record']
        grid = dict(inputs['general'], budgets=[budget])
        path = full_budget.source_path(cache, task, 5, i)
        entries = []
        for method in aug.methods(settings, task):
            for j, (a, b, imp, ev, count) in enumerate(saved_search._order(grid, args['reps'], model)):
                evaluators.add(ev)
                bp = engine.Blueprint(list(args['reps']), a, imp, b, rep_count=count,
                                      internal_evaluator=ev, augmentation_strategy=method,
                                      n_folds=5, metric='rmse', objective='predictive',
                                      lower_is_better=True)
                # The first view has no score in inner fold zero. All other
                # views tie, so the search keeps the next views in input order.
                if count and not legacy:
                    bp._corrected_view_sets = {0: tuple(sorted(bp.reps[1:count + 1]))}
                winner = 'capped' if model == 'dnn' else 'uncapped'
                score = (.0625 if method == winner and j == 0 else
                         .25 if method == 'none' else .125)
                entries.append(dict(aug.constants(task, method), model=model, tier=reduced_search.clean_tier(task),
                                    objective='predictive', allocation_method=a, importance_method=imp,
                                    budget=b, metric='rmse', ranking_metric='rmse', blueprint=bp,
                                    internal_evaluator=ev, rep_count=count, score_mean=score, score_std=0.,
                                    n_features=b, fold_scores=[score]*5, labels_hash=inputs['labels_hash'],
                                    groups_hash=inputs['groups_hash'], rep_pool=repr(tuple(sorted(inputs['widths'].items())))))
        with monkeypatch.context() as patch:
            patch.setattr(ResultCache, '__init__', _create_scores)
            with ResultCache(path.stem, cache) as db:
                db.upsert_rows(entries)
        scores = full_budget.inspect_store(task, i, model, budget, source, cache)
        report = full_check._report(unit, model, i, budget, source, dict(scores, seconds=5.), ledger.now())
        target = plan.result_file(root, plan.FULL_CHECK_STEP, task, unit)
        full_check._save(root, target, full_check._checked(report, path))
        reports.append(target)
    for method in aug.methods(settings, task):
        with engine._cache_root_override(aug.cache(settings, 'pruned', method)):
            _allocations(path.stem, args, args['train_idx'], evaluators, full.require(task))
    return reports


@pytest.mark.parametrize('fold', [('capped', 'uncapped')], indirect=True)
def test_full_winner_refuses_a_changed_selection(fold, tmp_path, monkeypatch):
    _, args = fold
    _save_comparisons(tmp_path, args, monkeypatch, legacy=True)
    with pytest.raises(SystemExit, match='different selection of views'):
        _shared.fold_searches(**args)


@pytest.mark.parametrize('fold', [('capped', 'uncapped')], indirect=True)
def test_full_winners_use_matching_models_and_preserve_other_budgets(fold, tmp_path, monkeypatch):
    path, args = fold
    original = path.read_bytes()
    reports = _save_comparisons(tmp_path, args, monkeypatch)
    results = _shared.fold_searches(**args)
    chosen = _shared.fold_standard_selection(**args, n_base=1, n_hybrids=1, distinct_features=False)
    for model, method in [('dnn', 'capped'), ('svm', 'uncapped')]:
        entry = chosen[model]['hybrids'][0]
        assert entry['aug_condition'] == method and entry['score_mean'] == .0625
        best = _shared.top_hybrids(results[method], model, n=1)['selected'][0]
        assert best['full_search'] and best['score_mean'] == .0625
        assert best['blueprint'].augmentation_strategy == method
        by_budget = results[method].best_by_model_budget[model]
        assert len(by_budget) == 8
        assert sum(r['full_search'] for r in by_budget.values()) == 1
    assert path.read_bytes() == original
    reports[0].unlink()
    with pytest.raises(SystemExit, match='Waiting for the full search'):
        _shared.fold_searches(**args)
    for tier, objective in [('general_distance', 'predictive'), ('general', 'similarity')]:
        other = _shared.fold_searches(**args, tier=tier, objective=objective)
        assert all('full_search' not in r for result in other.values() for r in result.all_results)
    assert set(_shared.fold_searches(**args, original_only=True)) == {'none'}


@pytest.mark.parametrize('fold', [('capped', 'uncapped')], indirect=True)
def test_partial_and_complete_pruned_scores_are_read_only(fold, tmp_path, capsys):
    from experiments.papers import search_report

    path, args = fold
    task = args['dataset_name']
    units = {'search_f0': dict(status='ok', seconds=74.7),
             'search_f0__capped': dict(status='pending'),
             'search_f0__uncapped': dict(status='ok', seconds=87.1)}
    current = ledger.PapersLedger(tmp_path)
    current.state = {'rows': {task: dict(kind='dataset', dataset=task,
                                        stages=[dict(name='search_pruned', units=units)])}}
    current.settings()
    before = audit._stamp(path)
    assert not search_report.completed_pruned(current)
    report = capsys.readouterr().out
    assert 'original | rmse, lower is better' in report and 'dnn 0.25 at' in report
    assert 'uncapped | rmse, lower is better' in report and 'dnn 0.125 at' in report
    assert 'Verified 2 of 2' in report and '0 outer folds' in report
    units['search_f0__capped']['status'] = 'ok'
    assert not search_report.completed_pruned(current)
    assert 'Verified 3 of 3 recorded pruned searches | 1 outer fold with' in capsys.readouterr().out
    assert audit._stamp(path) == before
