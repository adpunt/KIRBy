"""The failure report must keep undefined scores separate from valid ones."""
from importlib import import_module

import numpy as np
import pytest

from experiments.papers import check_ginkgo as check

engine = import_module('kirby.find_best_hybrid')


def test_use_logged_error_and_every_possible_representation_count():
    from experiments.papers import search_inputs
    grid = search_inputs.expected_grid(check.TASK, 'full')[0]
    text = ('  !! fold-0 eval FAILED [gp/softmax_T1/deeplift/b=10/ev=dnn]: '
            'ValueError: No finite score for gp/softmax_T1/deeplift/b=10/ev=dnn')
    model, choice, counts = check.failed_settings(text, grid, list('abcdef'))
    assert (model, choice) == ('gp', ('softmax_T1', 10, 'deeplift', 'dnn'))
    assert counts == list(grid['rep_counts'])
    with pytest.raises(ValueError, match='differs'):
        check.failed_settings(text.replace('b=10', 'b=9'), grid, list('abcdef'))
    with pytest.raises(ValueError, match='No recorded'):
        check.failed_settings('only a log line about successful fits', grid, list('abcdef'))


@pytest.mark.parametrize('pruning', [True, False])
def test_only_saved_validation_scores_are_replayed(tmp_path, capsys, monkeypatch, pruning):
    from kirby.hybrid import internal_holdout_split

    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(4), 12)
    labels = rng.normal(size=len(groups))
    views = {k: rng.normal(size=(len(groups), 6)) for k in ('one', 'two')}
    namespace = 'ginkgo_acsins__ocv5f0s42'
    splitter, _ = engine._make_cv_splitter(groups, 5, 42, task_type='regression')
    for i, (tr, va) in enumerate(splitter.split(labels, labels, groups)):
        inputs = {k: v[tr] for k, v in views.items()}
        split = internal_holdout_split(len(tr), labels[tr], groups[tr])
        fit, validation = split
        assert len(validation) and not set(groups[tr[fit]]) & set(groups[tr[validation]])
        importance = engine._fold_input_hash({k: x[fit] for k, x in inputs.items()}, labels[tr[fit]])
        for kind, field, name, digest, payload in (
                ('alloc', 'evaluator', 'dnn', engine._fold_input_hash(inputs, labels[tr], *split),
                 {'metric_scores': {'spearman': {'one': 0.4, 'two': 0.3}}}),
                ('importance', 'method', 'deeplift', importance,
                 {k: np.arange(6.) for k in inputs})):
            with engine._cache_root_override(tmp_path):
                path = engine._fold_score_cache_path(namespace, kind, i, name, digest)
            meta = dict(kind='fold_' + kind, fold_idx=i, input_hash=digest)
            meta[field] = name
            if kind == 'alloc':
                from experiments.papers import clean_read
                meta = clean_read.allocation_meta('spearman', name, i, digest)
                values = payload['metric_scores']['spearman']
                payload = dict(default_scores=values,
                               metric_scores={key: dict(values) for key in meta['metrics']})
            assert engine._save_cache_with_meta(path, meta, payload)
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    request = dict(pruning='calibrated', seed=42, metric='spearman', inner_folds=4)
    logged = ('gp', ('performance_weighted', 10, 'deeplift', 'dnn'), [None])
    with monkeypatch.context() as patch:
        patch.setattr(engine, '_predict_for_metric', lambda m, x, fn: np.full(len(x), 1.))
        assert check.replay(tmp_path, namespace, views, labels, groups, request, logged, pruning)[0] > 0
    report = capsys.readouterr().out
    assert 'inner fold 0' in report and '12 distinct finite labels' in report, report
    assert report.count('  Inner fold ') == (2 if pruning else 4)
    assert 'Current selection | 0/' in report
    assert '1 distinct finite predictions' in report and 'fitted kernel' in report
    assert {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()} == before
    with pytest.raises(ValueError, match='Check .*alloc'):
        check.replay(tmp_path, namespace, views, labels[::-1], groups, request, logged)


def test_read_importance_files_written_by_the_search(tmp_path, monkeypatch):
    """Use the search's own saved scores so its split cannot drift from the check."""
    from kirby import hybrid

    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    namespace = 'ginkgo_hic__ocv5f1s42'
    rng = np.random.default_rng(12)
    groups = np.repeat(np.arange(8), 8)
    labels = rng.normal(size=len(groups))
    views = {k: rng.normal(size=(len(labels), 6)) for k in ('first', 'second')}
    for x in views.values():
        x[:, 0] = labels + 0.1 * x[:, 0]
    splitter, _ = engine._make_cv_splitter(groups, 2, 42, task_type='regression')
    splits = list(splitter.split(labels, labels, groups))
    measured = []

    def importance(train, y, *, method, **kwargs):
        measured.append((method, y.copy()))
        return {k: np.arange(6., 0., -1.) for k in train}

    def allocate(x, valid, y, expected, **kwargs):
        return 0.5, valid[:, 0]

    monkeypatch.setattr(hybrid, 'compute_feature_importance', importance)
    monkeypatch.setattr(hybrid, '_evaluate_allocation', allocate)
    methods = ['deeplift', 'lightgbm_gain']
    with engine._cache_root_override(tmp_path):
        engine._run_search(
            base_reps=views, labels=labels, groups=groups, models={'svm': engine.get_model('svm', 'regression')},
            metric_fn=engine.BUILTIN_METRICS['spearman'][0], metric_name='spearman',
            budgets=[10], allocation_methods=['performance_weighted'], importance_methods=methods,
            internal_evaluators=['dnn'], rep_counts=[None], dataset_name=namespace,
            n_folds=2, precomputed_folds=splits, task_type='regression',
            augmentation_strategy='none', require_complete_search=True, verbose=False)
    before = {p: p.read_bytes() for p in tmp_path.rglob('*.pkl')}
    assert len(measured) == len(splits) * len(methods)
    for i, (tr, _) in enumerate(splits):
        train, hold = hybrid.internal_holdout_split(len(tr), labels[tr], groups[tr], dataset_name=namespace)
        assert len(hold) > 0
        for j, method in enumerate(methods):
            recorded, fitted = measured[i * len(methods) + j]
            assert method == recorded and np.array_equal(fitted, labels[tr[train]])
            ranks, scores = check._scores(tmp_path, namespace, views, labels, groups, tr, i, 'dnn', method)
            assert all(np.array_equal(x, np.arange(6., 0., -1.)) for x in ranks.values())
            assert all(np.isfinite(s) for s in scores.values())
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*.pkl')}


@pytest.mark.parametrize('defect', ['old metrics', 'missing method', 'missing default',
                                    'missing view', 'invalid value'])
def test_check_requires_original_metric_names_and_views(tmp_path, defect):
    from experiments.papers import clean_read
    scores = {'alpha': 0.12, 'beta': np.nan}
    meta = clean_read.allocation_meta('spearman', 'dnn', 0, 'example')
    metrics = {name: dict(scores) for name in meta['metrics']}
    saved = {'default_scores': dict(scores), 'metric_scores': metrics}
    clean_read.check_allocation(saved, meta, scores, 'spearman', tmp_path)
    if defect == 'old metrics':
        metrics['old'] = {}
    if defect == 'missing method':
        del metrics['spearman']
    if defect == 'missing default':
        del saved['default_scores']
    if defect == 'missing view':
        del metrics['spearman']['beta']
    if defect == 'invalid value':
        saved['default_scores']['alpha'] = None
    with pytest.raises(ValueError):
        clean_read.check_allocation(saved, meta, scores, 'spearman', tmp_path)


def test_absent_allocation_scores_do_not_blame_groups(monkeypatch):
    from kirby.hybrid import _require_scored_reps
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'test')
    with pytest.raises(ValueError, match='12 distinct labels') as exc:
        _require_scored_reps({'a': np.nan, 'b': np.nan}, 'predictive',
                             'allocate_performance_weighted', np.arange(12.))
    assert 'GET BETTER GROUPS' not in str(exc.value)


@pytest.mark.parametrize('task,error,pruning', [
    ('ginkgo_acsins', '!! fold-0 eval FAILED [gp/softmax_T1/deeplift/b=10/ev=dnn]: '
                      'ValueError: No finite score for gp/softmax_T1/deeplift/b=10/ev=dnn', True),
    ('ginkgo_acsins', ('Traceback (most recent call last):\nValueError: create_hybrid: not one of the '
                       '2 representations could be scored\n') * 2 +
                      '!! fold-0 eval FAILED [gp/performance_weighted/deeplift/b=10/ev=gp]: '
                      'ValueError: All folds failed', True),
    ('ginkgo_hic', '!! fold-0 eval FAILED [gp/power_2/lightgbm_gain/b=10/ev=dnn]: '
                   'ValueError: No finite score for gp/power_2/lightgbm_gain/b=10/ev=dnn', True),
    ('abcov_kd', 'RuntimeError: Incomplete search at lightgbm/wglobal_power2/deeplift/b=10/ev=rf: '
                 'No finite score for lightgbm/wglobal_power2/deeplift/b=10/ev=rf', False),
    ('abcov_kd', 'ValueError: No finite score for lightgbm/wglobal_power2/deeplift/b=10/ev=dnn', False),
])
def test_diagnosis_matches_saved_fold_and_leaves_pending_folds_alone(
        tmp_path, monkeypatch, capsys, task, error, pruning):
    import json
    import os
    from types import SimpleNamespace
    from unittest.mock import patch
    from experiments.noise import noise_helpers
    from experiments.papers import ledger, search_inputs

    root = tmp_path.resolve()
    base = root / 'cache'
    cache = root / 'cache_pruned'
    settings = ledger.default_settings(base, None)
    settings['open']['search_pruned'] = True
    settings['experiments_search'] = 'pruned'
    units = {f'search_f{i}': {'status': 'failed' if i == 1 else 'running'} for i in range(5)}
    current = SimpleNamespace(load=lambda: None, settings=lambda: settings,
                              state={'root': str(root), 'kind': 'papers'}, row=lambda t: {},
                              stage_of=lambda *_: {'units': units})
    monkeypatch.setattr(check.audit, 'Snapshot', lambda _: current)
    names = noise_helpers.DATASET_REPS[task]['general']
    labels = np.arange(80.)
    groups = np.repeat(np.arange(5), 16)
    data = dict(reps={k: labels.reshape(-1, 1) for k in names}, labels=labels,
                task_type='regression', groups=groups)
    entropy = 'esm2_entropy_top20'
    if entropy in names:
        features = np.arange(80.).reshape(-1, 1)
        table = SimpleNamespace(view=lambda train: features, vocabulary=lambda train: train.tolist())
        data['reps'][entropy] = check.training_views.TrainingView(
            entropy, table, ['synthetic'], features.shape)
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda _: (data, names))
    seen = []
    monkeypatch.setattr(check.representation_cache, 'check_complete', lambda *args: seen.append(args))
    (root / 'logs').mkdir()
    (root / 'logs' / f'{task}__search_pruned__search_f1.log').write_text(error)
    tr, te = engine.nested_cv_outer_folds(data['reps'], labels, groups, 5, 42, 'regression')[1]
    with patch.dict(os.environ, ledger.settings_env(settings, 'pruned'), KIRBY_PAPERS_RUN=str(root)):
        actual = search_inputs.record(task, data, tr, te, fold=1, n=5, seed=42, suffix=None)
        _, path = search_inputs._paths(settings, task, 'pruned', 1)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(actual))
        monkeypatch.setattr(check, 'replay', lambda *args, expected: seen.append(args) or (0, 1))
        assert check.check(root, task) == 0
        assert len(seen) == 2 and seen[0] == (base, task, cache)
        assert seen[1][:2] == (cache, f'{task}__ocv5f1s42')
        assert seen[1][-1] is pruning
        np.testing.assert_array_equal(seen[1][3], labels[tr])
        if entropy in names:
            np.testing.assert_array_equal(seen[1][2][entropy].outer.train, tr)
        assert f'Reproduced failure and verified the changed fit | {task} | 1 |' in capsys.readouterr().out
        monkeypatch.setattr(check, 'replay', lambda *args, expected: (1, 0))
        assert check.check(root, task) == 1
        assert 'current fit still fails on outer folds 1' in capsys.readouterr().out
        labels[0] += 1
        assert check.check(root, task) == 1
        assert 'incomplete check on outer folds 1' in capsys.readouterr().out
        assert len(seen) == 4


def test_generic_failure_needs_matching_allocation_errors_from_every_pruning_fold():
    saved = dict(inner_folds=5, pruning='calibrated')
    trace = ('Traceback (most recent call last):\nValueError: create_hybrid: '
             'not one of the 2 representations could be scored\n')
    error = ('!! fold-0 eval FAILED [gp/performance_weighted/deeplift/b=10/ev=gp]: '
             'ValueError: All folds failed')
    for prior in ('', trace, trace + 'Traceback (most recent call last):\nValueError: other\n',
                  trace + trace.replace('2 representations', '3 representations'),
                  trace * 2 + 'partial line=== 2026-12-25 01:00:00 next attempt\n'):
        assert check._failure(prior + error, saved)[2] is None
    reason = check._failure(trace * 2 + error, saved)[2]
    assert reason == 'allocation:2'
    both = {0: 'allocation', 1: 'allocation'}
    assert check.matches(both, reason, 2, '2')
    assert not check.matches(both, reason, 2, '3')
    assert not check.matches({0: 'allocation'}, reason, 2, '2')


def test_only_latest_failed_attempt_is_used():
    log = ('=== 2026-12-24 23:00:00 first attempt\n'
           '!! fold-0 eval FAILED [gp/softmax_T1/deeplift/b=10/ev=dnn]: ValueError\n'
           '=== 2026-12-25 00:30:00 second attempt\n')
    with pytest.raises(ValueError, match='latest failed search'):
        check.failure(log + 'ValueError: invalid inputs')
    detail, pruning = check.failure(log + 'RuntimeError: Incomplete search at '
                                   'lightgbm/wglobal_power2/deeplift/b=10/ev=rf: no score')
    assert detail[0] == 'lightgbm' and not pruning


def test_lightgbm_constant_fit_reports_splits():
    pytest.importorskip('lightgbm')
    model = engine.get_model('lightgbm', 'regression')
    x = np.arange(24.).reshape(12, 2)
    y = np.arange(12.)
    model.fit(x, y)
    detail = engine._prediction_failure(model, x, y, model.predict(x))
    assert '1 distinct finite predictions' in detail
    assert '0 LightGBM splits using 0 of 2 features' in detail


def test_input_error_isolated_to_one_task(tmp_path, monkeypatch, capsys):
    import os
    seen = []

    def diagnose(root, task):
        assert root == tmp_path and 'KIRBY_DIAG_EXAMPLE' not in os.environ
        seen.append(task)
        os.environ['KIRBY_DIAG_EXAMPLE'] = '1'
        if task == 'ginkgo_acsins':
            raise ValueError('no saved settings')
        return 0

    monkeypatch.setattr(check, 'check', diagnose)
    assert check.check_tasks(tmp_path, [*check.TASKS, 'abcov_kd']) == 1
    assert seen == list(check.TASKS)
    assert 'Ginkgo AC-SINS | incomplete check' in capsys.readouterr().out
    assert 'KIRBY_DIAG_EXAMPLE' not in os.environ


def test_changed_selection_checks_old_failure_and_new_score_with_same_fold(tmp_path, monkeypatch, capsys):
    from kirby import _view_order

    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    original = _view_order.ranked
    groups = np.repeat(np.arange(4), 12)
    rng = np.random.default_rng(42)
    labels = rng.normal(size=len(groups))
    views = {k: rng.normal(size=(len(groups), 6)) for k in 'abcd'}
    for k in 'cd':
        views[k][:, 5] = labels + 0.1 * rng.normal(size=len(labels))
    scores = dict(a=np.nan, b=np.nan, c=0.8, d=0.5)
    ranks = {k: np.arange(6.) for k in views}
    monkeypatch.setattr(check, '_scores', lambda *args: (ranks, scores))
    saved = dict(pruning='calibrated', seed=42, metric='spearman', inner_folds=4)
    logged = ('gp', ('performance_weighted', 10, 'deeplift', 'dnn'), [2, None])
    current, previous = check.replay(tmp_path, 'test_ginkgo', views, labels, groups, saved, logged)
    assert not current and previous > 0
    output = capsys.readouterr().out
    assert 'previous selection a, b | highest scoring views c, d' in output
    assert 'Check | previous selection' in output
    assert 'only the earlier selection failed on inner fold 0' in output, output
    assert 'Representation count 2 | highest scoring views | Spearman' in output
    assert 'Representation count all | same views | Spearman' in output
    assert 'error did not recur' not in output
    assert _view_order.ranked is original
    assert not list(tmp_path.rglob('*.db'))
    # This selection used to fail because neither view had a usable allocation score.
    # It cannot explain a failure at the later Spearman calculation.
    assert check.replay(tmp_path, 'test_ginkgo', views, labels, groups, saved, logged,
                        expected='score') == (0, 0)
    assert check.replay(tmp_path, 'test_ginkgo', views, labels, groups, saved, logged,
                        expected='allocation') == (0, 2)

    def unrelated(*args, **kwargs):
        _view_order.ranked(views, scores)
        raise ValueError('Unrelated input problem')

    monkeypatch.setattr(engine, '_evaluate_hybrid_config', unrelated)
    with pytest.raises(ValueError, match='Unrelated input'):
        check.replay(tmp_path, 'test_ginkgo', views, labels, groups, saved, logged)
