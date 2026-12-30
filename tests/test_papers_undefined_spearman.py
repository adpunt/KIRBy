"""An undefined correlation cannot rank a hybrid or hide an incomplete search."""
import ast
from contextlib import closing
from importlib import import_module
import json
import sqlite3

import numpy as np
import pytest

from kirby import _undefined_spearman as undefined, hybrid, result_cache

engine = import_module('kirby.find_best_hybrid')


def run_small(tmp_path, monkeypatch, *, pruning=True, outcome=None, papers=True):
    """Three configurations share one feature budget. The only complete mean is negative."""
    if papers:
        monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    else:
        monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    monkeypatch.setenv('KIRBY_STANDARD_PRUNED', '1' if pruning else '')
    rng = np.random.default_rng(45)
    labels = np.arange(48.)
    views = {k: rng.normal(size=(48, 12)) for k in ('a', 'b')}
    splits = [(np.setdiff1d(np.arange(48), idx), idx) for idx in np.split(np.arange(48), 3)]
    identity = dict(metric='spearman', task_type='regression', objective='predictive',
                    n_folds=3, seed=42, tier='general', input_kind='V', labels_hash='123',
                    rep_pool="(('a', 12), ('b', 12))")
    methods = ['deeplift', 'lightgbm_gain', 'treeshap']
    calls = []
    context = {}
    evaluate = engine._evaluate_hybrid_config

    def fit(**kw):
        context.update(method=kw['importance_method'], i=0)
        # Give each configuration its own validation predictions for this test.
        kw['selection_dedup'] = None
        return evaluate(**kw)

    def predict(model, features, metric):
        method, i = context['method'], context['i']
        calls.append((method, i))
        context['i'] += 1
        if outcome:
            return outcome(method, i, len(features))
        if (method, i) in [('deeplift', 0), ('lightgbm_gain', 2)]:
            return np.ones(len(features))
        return np.arange(len(features)) * (-1. if method == 'treeshap' else 1.)

    def importance(train, y, *, method, **kw):
        return {k: np.arange(12., 0., -1.) for k in train}

    def allocate(x, valid, y, expected, **kw):
        return .5, expected

    with engine._cache_root_override(tmp_path), monkeypatch.context() as patch:
        patch.setattr(hybrid, 'compute_feature_importance', importance)
        patch.setattr(hybrid, '_evaluate_allocation', allocate)
        patch.setattr(engine, '_predict_for_metric', predict)
        patch.setattr(engine, '_evaluate_hybrid_config', fit)
        patch.setattr(engine, '_model_cache_name', lambda name, *args: name)
        results, _, _, pruned = engine._run_search(
            base_reps=views, labels=labels, groups=None, models={'svm': engine.get_model('svm', 'regression')},
            metric_fn=engine.BUILTIN_METRICS['spearman'][0], metric_name='spearman',
            budgets=[10], allocation_methods=['performance_weighted'], importance_methods=methods,
            internal_evaluators=['dnn'], rep_counts=[None], dataset_name='example',
            n_folds=3, precomputed_folds=splits, task_type='regression',
            adaptive_pruning_schedule=(dict(vote_folds=2, axis_vote_rules={
                'rep_count': dict(top_n=1, threshold=.1)}) if pruning else None),
            checkpoint_path=tmp_path / 'example.ckpt.pkl',
            result_db_cache_dir=tmp_path, result_db_identity=identity, result_db_dataset='example',
            result_db_config_const=dict(aug_strategy='none'),
            augmentation_strategy='none', require_complete_search=True, verbose=False)
    assert pruned == pruning
    return results, calls


@pytest.mark.parametrize('pruning', [True, False])
def test_undefined_never_wins_and_restarts_without_repeating(tmp_path, monkeypatch, pruning, capsys):
    results, calls = run_small(tmp_path, monkeypatch, pruning=pruning)
    assert calls
    assert [(r['importance_method'], r['score_mean']) for r in results] == [('treeshap', -1.)]
    assert 'Undefined Spearman' in capsys.readouterr().out
    db_path = result_cache.db_path_for('example', tmp_path)
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute('SELECT count(*) FROM results').fetchone() == (1,)
        records = {k['importance_method']: value for k, value in undefined.read(db)}
    assert records['deeplift']['fold_scores'] == ([None, 1.] if pruning else [None, 1., 1.])
    assert records['lightgbm_gain']['fold_scores'] == [1., 1., None]
    assert records['lightgbm_gain']['constant']['2']['distinct_labels'] == 16
    if pruning:
        report = json.loads((tmp_path / 'example.pruning.json').read_text())
        assert report['undefined_spearman'] == 1 and report['configs_after'] == 2
        assert report['early_scoring']['svm']['10']['evaluated'] == 3
    repeated, again = run_small(tmp_path, monkeypatch, pruning=pruning)
    assert not again and [r['score_mean'] for r in repeated] == [-1.]


@pytest.mark.parametrize('pruning', [True, False])
def test_retry_after_interruption_preserves_undefined_evidence(tmp_path, monkeypatch, pruning):
    def interrupted(method, i, n):
        if method == 'lightgbm_gain':
            raise RuntimeError('interrupted while fitting')
        return np.ones(n) if method == 'deeplift' and i == 0 else np.arange(n)

    with pytest.raises(RuntimeError, match='interrupted while fitting'):
        run_small(tmp_path, monkeypatch, pruning=pruning, outcome=interrupted)
    db_path = result_cache.db_path_for('example', tmp_path)
    with closing(sqlite3.connect(db_path)) as db:
        initial = list(undefined.read(db))
        assert [k['importance_method'] for k, _ in initial] == ['deeplift']
    results, calls = run_small(tmp_path, monkeypatch, pruning=pruning)
    assert [r['score_mean'] for r in results] == [-1.]
    assert {method for method, _ in calls} == {'lightgbm_gain', 'treeshap'}
    with closing(sqlite3.connect(db_path)) as db:
        assert initial[0] in list(undefined.read(db))


def test_technical_failure_still_stops(tmp_path, monkeypatch):
    def later_error(method, i, n):
        if i:
            raise RuntimeError('could not fit')
        return np.full(n, 1.)
    with pytest.raises(RuntimeError, match='could not fit'):
        run_small(tmp_path, monkeypatch, outcome=later_error)
    with pytest.raises(ValueError, match='No finite score'):
        run_small(tmp_path, monkeypatch, outcome=lambda *args: np.full(args[-1], np.nan))
    with pytest.raises(ValueError, match='No finite score'):
        run_small(tmp_path, monkeypatch, papers=False)


@pytest.mark.parametrize('pruning', [True, False])
def test_missing_required_result_is_an_error(tmp_path, monkeypatch, pruning):
    with pytest.raises(ValueError, match='No complete score for required model and budget'):
        run_small(tmp_path, monkeypatch, pruning=pruning, outcome=lambda *args: np.zeros(args[-1]))


@pytest.mark.parametrize('y,p', [
    ([1, 1], [1, 1]), ([np.nan, 1], [1, 1]), ([1, 2], [np.inf, np.inf]),
    ([1], [1]), ([1, 2], [1]), ([1, 2], [1, 2]), ([1, 2], [[1, 1], [1, 1]]),
])
def test_only_finite_constant_predictions_with_variable_labels(y, p):
    assert undefined.constant(y, p) is None


def _saved_grid(root, space, method='none'):
    from _papers_search_fixture import write_scores
    from experiments.papers import ledger
    name = 'ginkgo_hic'
    settings = ledger.default_settings(root / 'cache', None)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    path = write_scores(root, name, space, 0, method=method)
    return path, (settings, name, 'search_' + space, 'search_f0')


def _replace_fit(db, *, voting=False, duplicate=False, tier='general', key=None, allocation=False):
    db.row_factory = sqlite3.Row
    item = db.execute('SELECT rowid,* FROM results WHERE tier=? AND budget=? LIMIT 1',
                      (tier, '10')).fetchone()
    if key is None:
        key = dict(item)
    if not duplicate:
        db.execute('DELETE FROM results WHERE rowid=?', (item['rowid'],))
    n = 2 if voting else 5
    evidence = dict(phase='pruning' if voting else 'all', inner_folds=5,
                    constant={'0': dict(samples=12, distinct_labels=5, distinct_predictions=1)},
                    fold_scores=[None] + [.2] * (n - 1), features_by_fold=[10] * n,
                    views=None, time_seconds=1.5)
    if allocation:
        count = int(key['rep_count']) if key['rep_count'] else None
        names = sorted(k for k, width in ast.literal_eval(key['rep_pool']))[:count]
        evidence['constant']['0']['allocation_views'] = names
        evidence['features_by_fold'][0] = None
    undefined.save(db, key, evidence)
    return key


@pytest.mark.parametrize('space', ['pruned', 'fast'])
@pytest.mark.parametrize('tier', ['general', 'general_distance'])
@pytest.mark.parametrize('allocation', [False, True])
def test_verified_completion_without_ranking_an_undefined_fit(tmp_path, space, tier, allocation):
    from experiments.papers import audit, pruned_winners
    path, args = _saved_grid(tmp_path, space)
    audit.verify_search_scores(*args)
    with closing(sqlite3.connect(path)) as db:
        key = _replace_fit(db, tier=tier, allocation=allocation)
    audit.verify_search_scores(*args)
    if space == 'pruned':
        summary = pruned_winners.record(*args[:2], 0, verify=True)
        if tier == 'general':
            remaining = summary['models'][key['model']]['budgets']['10']['winners']
            assert len(remaining) == 1 and remaining[0]['allocation_method'] != key['allocation_method']
    with closing(sqlite3.connect(path)) as db:
        db.execute('DELETE FROM undefined_spearman')
        db.commit()
    with pytest.raises(ValueError, match='pruning record|missing'):
        audit.verify_search_scores(*args)


@pytest.mark.parametrize('fault', ['both', 'evidence', 'settings', 'no_score'])
def test_an_undefined_record_cannot_replace_genuine_missing_evidence(tmp_path, fault):
    from experiments.papers import audit, pruned_winners
    path, args = _saved_grid(tmp_path, 'pruned')
    with closing(sqlite3.connect(path)) as db:
        item = _replace_fit(db, duplicate=fault == 'both')
        if fault == 'evidence':
            db.execute("UPDATE undefined_spearman SET evidence='{}'")
        if fault == 'settings':
            db.execute("UPDATE undefined_spearman SET budget='25'")
        if fault == 'no_score':
            db.execute("DELETE FROM results WHERE model=? AND tier='general' AND budget='10'", (item['model'],))
        db.commit()
    with pytest.raises(ValueError):
        audit.verify_search_scores(*args)
    with pytest.raises(ValueError):
        pruned_winners.record(*args[:2], 0, verify=True)


def test_all_three_general_reports_keep_undefined_counts_separate(tmp_path, capsys):
    from _papers_search_fixture import write_scores
    from experiments.papers import ledger, main_augmentation as aug, pruned_winners, search_inputs, search_report
    task = 'ginkgo_hic'
    settings = ledger.default_settings(tmp_path / 'cache', None)
    settings['searches']['pruned'][aug.FIELD] = list(aug.METHODS)
    settings['open']['search_pruned'] = True
    settings['experiments_search'] = 'pruned'
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    units = {}
    assert aug.methods(settings, task) == ('none', 'capped', 'uncapped')
    for method, score in zip(('none', 'capped', 'uncapped'), (-.5, -.25, -.75)):
        path = write_scores(tmp_path, task, 'pruned', 0, method=method,
                            score_mean=score, fold_scores=[score] * 5)
        with closing(sqlite3.connect(path)) as db:
            _replace_fit(db)
        details, _ = search_inputs._saved(settings, task, 'pruned', 0, method)
        saved = pruned_winners.save(tmp_path, settings, task, 0, details, method=method)
        assert saved['undefined_spearman'] == {method: dict(pruning=0, all=1)}
        with pytest.raises(ValueError, match='Invalid counts'):
            pruned_winners._check(dict(saved, undefined_spearman={method: dict(pruning=-1, all=2)}),
                                  settings, task, 0, method)
        units[aug.key(0, method)] = dict(status='ok', seconds=30.)
    source = pruned_winners.load(tmp_path, settings, task, 0, verify=True)
    assert set(source['undefined_spearman']) == {'none', 'capped', 'uncapped'}
    for model in source['models'].values():
        assert model['score'] == -.25
        assert {w['aug_condition'] for w in model['budgets']['10']['winners']} == {'capped'}
    current = ledger.PapersLedger(tmp_path)
    current.state = {'rows': {task: dict(kind='dataset', dataset=task,
                                         stages=[dict(name='search_pruned', units=units)])}}
    current.settings()
    assert not search_report.completed_pruned(current)
    assert capsys.readouterr().out.count('1 after all inner folds | excluded from ranking') == 3
    assert not search_report._task(current, task, True)
    text = capsys.readouterr().out
    for method in ('original', 'capped', 'uncapped'):
        assert f'General | {method} | Undefined Spearman' in text


def test_timeout_separates_undefined_from_saved_scores(tmp_path):
    from experiments.papers import search_inputs, timeout_progress as progress
    path, args = _saved_grid(tmp_path, 'pruned')
    inputs, _ = search_inputs._saved(*args[:2], 'pruned', 0)
    original = progress.pruned_counts(path, inputs, 'none')
    assert 'undefined' not in original.lower()
    total = int(original.split()[0])
    with closing(sqlite3.connect(path)) as db:
        _replace_fit(db)
        _replace_fit(db, voting=True, tier='general_distance')
    label = progress.pruned_counts(path, inputs, 'none')
    assert label.startswith(f'{total - 2} recorded scores')
    assert 'Undefined Spearman | 1 during pruning | 1 after all inner folds | excluded from ranking' in label
    assert progress._comparison_status(5, 9, 2) == (
        '5 recorded scores | 2 undefined Spearman excluded from ranking | 2 of 9 left')
    with closing(sqlite3.connect(path)) as db:
        _replace_fit(db, duplicate=True)
    with pytest.raises(ValueError, match='both a score and undefined'):
        progress.pruned_counts(path, inputs, 'none')
    with closing(sqlite3.connect(path)) as db:
        db.execute('DELETE FROM results')
        db.commit()
    with pytest.raises(ValueError, match='Changed method'):
        progress.pruned_counts(path, inputs, 'uncapped')


def test_an_undefined_pruning_fit_must_match_pruning_record(tmp_path):
    from experiments.papers import audit, pruned_winners
    path, args = _saved_grid(tmp_path, 'pruned')
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        item = dict(db.execute("SELECT * FROM results WHERE tier='general' LIMIT 1").fetchone())
        item.update(rep_count='2')
        _replace_fit(db, voting=True, duplicate=True, key=item)
    with pytest.raises(ValueError, match='pruning record'):
        audit.verify_search_scores(*args)
    report = audit._pruning_path(path, 'general', None)
    key = tuple(item[k] for k in ('rep_subset', 'allocation_method', 'budget', 'importance_method',
                                  'model', 'internal_evaluator', 'rep_count'))
    before = json.loads(report.read_text())
    report.write_text(json.dumps(dict(before, undefined_spearman=1,
                                     undefined_sha256=engine._pruned_keys_sha256([key]))))
    audit.verify_search_scores(*args)
    pruned_winners.record(*args[:2], 0, verify=True)


@pytest.mark.parametrize('budgets', [[10], [10, 25]])
@pytest.mark.parametrize('allocation', [False, True])
def test_full_and_reduced_count_the_time_but_choose_only_a_complete_result(tmp_path, budgets, allocation):
    from experiments.papers import full_budget, matched_searches
    task, model = 'ginkgo_hic', 'svm'
    grid = dict(allocation_methods=['power_2', 'performance_weighted'],
                budgets=budgets, importance_methods=['deeplift'],
                internal_evaluators=['dnn'], rep_counts=[None])
    source = dict(widths={'a': 10, 'b': 20}, labels_hash='123', groups_hash='321',
                  metric='spearman', lower_is_better=False, input_record=dict(inner_folds=5))
    common = dict(full_budget.audit._constants(task), tier='general', objective='predictive',
                  model=model, metric='spearman', ranking_metric='spearman', labels_hash='123',
                  groups_hash='321', rep_pool=repr(tuple(sorted(source['widths'].items()))),
                  score_std=0., blueprint={'test': True}, time_seconds=2., fold_scores=[-.25] * 5,
                  n_features=10, score_mean=-.25)
    with result_cache.ResultCache('full', tmp_path) as store:
        store.upsert_rows([dict(common, allocation_method=a, budget=b, importance_method=i,
                                internal_evaluator=e, rep_count=c)
                           for a, b, i, e, c in full_budget.saved_search._order(grid, source['widths'], model)])
        _replace_fit(store.conn, allocation=allocation)
    path = store.path
    assert full_budget._read(path, task, model, source, grid, partial=True) == (2*len(budgets) - 1, 2*len(budgets), 1)
    result = full_budget._read(path, task, model, source, grid, by_condition=True)
    assert result['score'] == -.25 and result['by_condition']['10'] == {'none': -.25}
    assert result['configurations'] == 2*len(budgets)
    assert result['undefined_spearman'] == 1
    assert len((result['budgets']['10'] if len(budgets) > 1 else result)['winners']) == 1
    data = matched_searches._measurements(path, task, model, 'none', 10, -.25, False)
    assert matched_searches._count(data) == 2
    assert data['seconds'] == 3.5 and len(data['scores']) == 1
    assert matched_searches._check_undefined(data, data)
    assert not matched_searches._check_undefined(data, dict(data, unranked={}))
    assert 'undefined Spearman' in matched_searches._line('full', -.25, 0., data)
    with closing(sqlite3.connect(path)) as db:
        db.execute('DELETE FROM undefined_spearman')
        db.commit()
    with pytest.raises(ValueError, match='found'):
        full_budget._read(path, task, model, source, grid)


@pytest.mark.parametrize('model,method', [
    ('lightgbm', 'none'), ('gp', 'none'), ('lightgbm', 'capped'), ('lightgbm', 'uncapped'),
])
def test_public_search_records_actual_constant_predictions(tmp_path, monkeypatch, model, method):
    """Put uninformative features first in just one of two artificial rankings."""
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_STANDARD_PRUNED', '1')
    monkeypatch.setenv('KIRBY_TUNE', '0')
    rng = np.random.default_rng(450)
    labels = rng.normal(size=160)
    groups = np.repeat(np.arange(40), 4)
    first = np.eye(160, 12) if model == 'lightgbm' else np.ones((160, 12))
    views = {name: np.column_stack((first, labels[:, None] + rng.normal(size=(160, 12)) * .15))
             for name in ('a', 'b')}

    def rank(train, y, *, method, **kwargs):
        order = 1 if method == 'deeplift' else -1
        return {k: np.arange(24., 0., -1.)[::order] for k in train}

    monkeypatch.setattr(hybrid, 'compute_feature_importance', rank)
    extras = None if method == 'none' else {'extra': np.eye(160, 3)}
    args = dict(base_reps=views, labels=labels, groups=groups, models=[model],
                budgets=[10], allocation_methods=['performance_weighted'],
                importance_methods=['deeplift', 'lightgbm_gain'], internal_evaluators=['rf'],
                rep_counts=[None], metric='spearman', task_type='regression', tier='general',
                n_folds=5, seed=42, augmentation_strategy=method, augmentations=extras, cache=True,
                cache_dir=str(tmp_path), dataset_name='example', cache_namespace='ocv5f0s42',
                require_complete_search=True, match_unaugmented_models=True, verbose=False,
                adaptive_pruning_schedule=dict(vote_folds=2, axis_vote_rules={
                    'rep_count': dict(top_n=1, threshold=.1)}))
    result = engine.find_best_hybrid(**args)
    assert set(result.best_by_model) == {model}
    chosen = result.best_by_model[model]
    assert chosen['blueprint'].augmentation_strategy == method
    assert len(chosen['fold_scores']) == 5 and np.isfinite(chosen['fold_scores']).all()
    print(model, method, 'mean inner Spearman', chosen['score_mean'])
    db_path = result_cache.db_path_for('example__ocv5f0s42', tmp_path)
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute('SELECT importance_method FROM results').fetchall() == [('lightgbm_gain',)]
        (key, item), = undefined.read(db, inner_folds=5, vote_folds=2)
        assert key['importance_method'] == 'deeplift'
        assert item['fold_scores'] == [None, None]
        assert key['aug_strategy'] == method and set(item['constant']) == {'0', '1'}
        for stats in item['constant'].values():
            if method == 'none':
                assert stats == dict(samples=32, distinct_labels=32, distinct_predictions=1)
            else:
                assert stats['extra_features_tested'] == 0

    def fail(*args, **kwargs):
        pytest.fail('Repeated a saved fit')

    monkeypatch.setattr(engine, '_evaluate_hybrid_config', fail)
    resumed = engine.find_best_hybrid(**args)
    assert set(resumed.best_by_model) == {model}
    assert resumed.best_by_model[model]['score_mean'] == chosen['score_mean']


@pytest.mark.parametrize('method', ['capped', 'uncapped'])
@pytest.mark.parametrize('added', [0, 2])
def test_only_proven_constant_predictions_can_stop_augmentation(monkeypatch, method, added):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'example')
    values = np.arange(6.)
    x = values[:, None] * np.arange(10)

    def check(score, predictions, labels=values, metric='spearman'):
        def fit(*args, **kw):
            return (score, predictions) if kw['return_predictions'] else score
        monkeypatch.setattr(hybrid, '_evaluate_allocation', fit)
        return hybrid._augmentation_score(
            method, added, x, x, values, labels, model=object(),
            metric_fn=engine.BUILTIN_METRICS[metric][0], lower_is_better=False,
            objective='predictive', is_clf=False, groups_val=None)

    flat = np.ones(6)
    with pytest.raises(hybrid.ConstantAugmentation) as stopped:
        check(np.nan, flat)
    assert stopped.value.method == method and stopped.value.width == 10
    assert stopped.value.stats == dict(samples=6, distinct_labels=6, distinct_predictions=1,
                                       extra_features_tested=added)
    for score, predictions, labels, metric in [
        (-np.inf, None, values, 'spearman'), (np.nan, None, values, 'spearman'),
        (np.nan, flat[:-1], values, 'spearman'), (np.nan, flat, flat, 'spearman'),
        (np.nan, flat * np.nan, values, 'spearman'), (np.nan, values, values, 'spearman'),
        (np.nan, flat, values, 'rmse'), (np.inf, flat, values, 'spearman'),
    ]:
        with pytest.raises(hybrid.PapersEvaluatorError, match='Invalid .* prediction score'):
            check(score, predictions, labels, metric)
    assert check(-.3, values) == -.3


@pytest.mark.parametrize('method,added', [
    ('none', 0), ('capped', -1), ('uncapped', 10), ('capped', 11), ('uncapped', False),
])
def test_undefined_augmentation_needs_a_possible_feature_count(method, added):
    key = dict(metric='spearman', objective='predictive', task_type='regression', input_kind='V',
               aug_strategy=method, budget='10', n_folds='2')
    stats = dict(samples=12, distinct_labels=5, distinct_predictions=1)
    report = dict(phase='all', inner_folds=2, constant={'0': stats}, fold_scores=[None, .2],
                  features_by_fold=[10, 10], views=None, time_seconds=1.5)
    undefined.validate(key, report)
    stats['extra_features_tested'] = added
    with pytest.raises(ValueError, match='Invalid evidence'):
        undefined.validate(key, report)
