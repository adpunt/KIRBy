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
    ('abagym_Ang2', '!! fold-0 eval FAILED [gp/performance_weighted/deeplift/b=10/ev=gp]: '
                    'ValueError: No finite score for gp/performance_weighted/deeplift/b=10/ev=gp', True),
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
        if 'All folds failed' in error:
            # These inputs have no saved per-view scores. A traceback alone
            # cannot prove that every selected GP prediction was constant.
            assert check.check(root, task) == 1
            report = capsys.readouterr().out
            assert 'Check missing alloc scores' in report
            assert check.antibody_diagnostic.ALLOCATIONS not in report
            assert seen == [(base, task, cache)]
            assert all(v['status'] == ('failed' if k == 'search_f1' else 'running')
                       for k, v in units.items())
            return
        monkeypatch.setattr(check, 'replay', lambda *args, expected, constants: seen.append(args) or (0, 1))
        assert check.check(root, task) == 0
        assert len(seen) == 2 and seen[0] == (base, task, cache)
        assert seen[1][:2] == (cache, f'{task}__ocv5f1s42')
        assert seen[1][-1] is pruning
        np.testing.assert_array_equal(seen[1][3], labels[tr])
        if entropy in names:
            np.testing.assert_array_equal(seen[1][2][entropy].outer.train, tr)
        report = capsys.readouterr().out
        if task == 'abagym_Ang2':
            assert task not in check.antibody_diagnostic.TASKS
            assert 'AbAgym Ang2 | checked 1 of 1' in report
            assert check.antibody_diagnostic.RECOVERED not in report
            verified = []

            def replay(*args, expected, constants):
                constants.add((0, 2))
                return 0, 0

            monkeypatch.setattr(check, 'replay', replay)
            monkeypatch.setattr(check, '_check_saved_views', lambda *a, **kw: verified.append(kw))
            for attempt in (1, 2):
                units['search_f1']['attempts'] = attempt
                assert check.check(root, task) == 0
                report = capsys.readouterr().out
                marker = check.antibody_diagnostic.CONSTANTS + task + ' | 1 | constant-v1-'
                assert (marker in report) == (attempt == 2)
            assert len(verified) == 1 and verified[0]['check_allocation']
            assert units['search_f1'] == dict(status='failed', attempts=2)
            assert seen[2:] == [(base, task, cache)] * 2
            seen.clear()
        else:
            assert f'Reproduced failure and verified the changed fit | {task} | 1 |' in report
        monkeypatch.setattr(check, 'replay', lambda *args, expected, constants: (1, 0))
        assert check.check(root, task) == 1
        assert 'current fit still fails on outer folds 1' in capsys.readouterr().out
        labels[0] += 1
        assert check.check(root, task) == 1
        assert 'incomplete check on outer folds 1' in capsys.readouterr().out
        assert len(seen) == (2 if task == check.antibody_diagnostic.ANG2 else 4)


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


def test_ang2_read_only_report_is_separate_from_reviewed_retries():
    from experiments.papers import antibody_diagnostic as diag, retry_failed_searches

    unit = dict(status='failed', attempts=2, reviewed_antibody_retry='a' * 64)
    state = {'rows': {'abagym_Ang2': {'stages': [
        {'name': 'search_pruned', 'units': {'search_f4': unit}}]}}}
    report = [diag.BEGIN + 'AbAgym Ang2',
              diag.IDENTITY + 'abagym_Ang2 | ' + diag.attempts({'search_f4': unit}),
              'AbAgym Ang2 | checked 1 of 1 failed outer folds',
              'AbAgym Ang2 | current fit still fails on outer folds 4', diag.FINISH]
    lines, ok = diag.read(report, required=('abagym_Ang2',), state=state)
    assert not ok and lines == report[2:4]
    assert retry_failed_searches.hold(None, {}, 'abagym_Ang2', 'search_pruned', 'search_f4', unit)
    unit['status'] = 'ok'
    lines, ok = diag.read(report, state=state)
    assert not ok and 'failed attempts have changed for AbAgym Ang2' in lines[0]


def test_diagnostic_counts_current_failed_fits_and_preserves_unknowns():
    from experiments.papers import antibody_diagnostic as diag

    def failure(message, selection='same views', n=2):
        return f'  Check | {selection} | representation count {n} | {message}'
    constant = ('No finite score for gp/performance_weighted/deeplift/b=10/ev=dnn | '
                'inner fold 1 | representation count 2 | spearman | '
                '34 distinct finite labels (48 of 48 finite), '
                '1 distinct finite predictions (48 of 48 finite), '
                'fitted kernel RBF(length_scale=0.02), 0 of 6768 nonzero kernel values')
    lightgbm = constant.replace('gp/', 'lightgbm/').split('fitted kernel')[0] + (
        '0 LightGBM splits using 0 of 10 features')
    lines = [diag.BEGIN+'Ginkgo HIC', 'Outer fold 0 | checked 190 training samples',
             '  Inner fold 1 | 141 training samples', failure(lightgbm, 'previous selection'),
             failure(constant, 'highest scoring views'), failure(constant, 'highest scoring views'),
             failure(constant.replace('0 of 6768', '10 of 6768'), n=3),
             'Outer fold 2 | checked 191 training samples', '  Inner fold 1 | 141 training samples',
             failure(constant), failure('not one of the 2 representations could be scored', n=5),
             'Ginkgo HIC | checked 2 of 2 failed outer folds',
             'Ginkgo HIC | current fit still fails on outer folds 0, 2',
             diag.BEGIN+'AbCoV KD', 'Outer fold 0 | checked 100 training samples',
             '  Inner fold 1 | 88 training samples', failure(lightgbm),
             failure(lightgbm.replace('0 LightGBM', '10 LightGBM'), n=3),
             failure(lightgbm.replace('1 distinct finite predictions', '11 distinct finite predictions'), n=5),
             failure(lightgbm.replace('48 of 48', '47 of 48'), n='all'),
             'AbCoV KD | checked 1 of 1 failed outer folds',
             'AbCoV KD | current fit still fails on outer folds 0', diag.FINISH]
    report, passed = diag.read(iter(lines))
    assert not passed
    observations = [s for s in report if s.startswith('Observed | ')]
    assert observations == [
        'Observed | Ginkgo HIC | outer folds 0, 2 | 2 fits | constant predictions, all kernel values zero',
        'Observed | Ginkgo HIC | outer fold 0 | 1 fit | constant predictions',
        'Observed | Ginkgo HIC | outer fold 2 | 1 fit | no view had a usable allocation score',
        'Observed | AbCoV KD | outer fold 0 | 1 fit | constant predictions, no LightGBM splits',
        'Observed | AbCoV KD | outer fold 0 | 1 fit | constant predictions',
        'Observed | AbCoV KD | outer fold 0 | 2 fits | inspect the fit in the log']
    partial, passed = diag.read(lines[:6])
    assert not passed and partial[0].startswith('Antibody searches | incomplete')
    assert not any('LightGBM' in s for s in partial)
    assert not diag.read([*lines[:-2], diag.FINISH])[1]


def test_zero_kernel_report_measures_the_minimum_separation_without_changing_the_fit():
    model = engine.get_model('gp', 'regression')
    model.set_params(optimizer=None, n_restarts_optimizer=0)
    train = np.arange(12.)[:, None]
    test = np.arange(100., 139.)[:, None]
    model.fit(train, train[:, 0])
    before = model.predict(test)
    assert len(np.unique(before)) == 1
    report = engine._prediction_failure(model, test, test[:, 0], before, train=train)
    assert '0 of 468 nonzero kernel values' in report
    assert 'closest training and validation samples 89 apart, 89 fitted length scales' in report
    np.testing.assert_array_equal(model.predict(test), before)


@pytest.mark.parametrize('n,usable', [(39, 0), (40, 1), (41, 1)])
def test_lightgbm_split_check_distinguishes_rare_values_from_usable_thresholds(n, usable):
    pytest.importorskip('lightgbm')
    model = engine.get_model('lightgbm', 'regression')
    x = np.stack([np.zeros(n), np.arange(n), np.arange(n) == 0], axis=1)
    labels = np.ones(n)
    model.fit(x, labels)
    before = model.predict(x)
    original = x.copy()
    detail = engine._prediction_failure(model, x, labels, before, train=x)
    assert f'{n} training samples, 2 of 3 features vary' in detail
    assert f'{usable} allow at least 20 samples on each side before binning' in detail
    assert '0 LightGBM splits' in detail
    assert engine._training_split_detail(model, np.full((n, 3), np.nan)) is None
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(model.predict(x), before)


def test_long_antibody_log_keeps_pruning_evidence_in_the_latest_attempt_only(tmp_path):
    task = 'ginkgo_acsins'
    saved = dict(inner_folds=5, pruning='calibrated')
    log = tmp_path / 'logs' / f'{task}__search_pruned__search_f3.log'
    log.parent.mkdir()
    earlier = ('=== 2026-12-23 11:11:11\nNo finite score for gp/power_2/deeplift/b=10/ev=dnn\n')
    start = 'partial line=== 2026-12-24 11:11:11\n'
    padded = 'ordinary diagnostic output\n' * 3000
    trace = ('Traceback (most recent call last):\nValueError: create_hybrid: '
             'not one of the 2 representations could be scored\n')
    error = ('!! fold-0 eval FAILED [gp/performance_weighted/deeplift/b=10/ev=gp]: '
             'ValueError: All folds failed\n')
    log.write_text(earlier + start + trace + padded + trace + error + padded)
    original = log.read_bytes()
    config, pruning, why = check.recorded_failure(tmp_path, task, 3, saved)
    assert config == ('gp', 'performance_weighted', 'deeplift', '10', 'gp')
    assert pruning and why == 'allocation:2'
    assert original == log.read_bytes()
    log.write_text(earlier + trace + start + padded + trace + error)
    assert check.recorded_failure(tmp_path, task, 3, saved)[2] is None
    log.write_text(earlier + error + padded + start + padded)
    with pytest.raises(ValueError, match='latest failed search'):
        check.recorded_failure(tmp_path, task, 3, saved)



def test_internal_gp_reports_predictions_separately_from_errors(monkeypatch, capsys):
    from sklearn import gaussian_process
    original = gaussian_process.GaussianProcessRegressor
    labels = np.arange(20.)
    features = labels.reshape(-1, 1).copy()
    features[15:] = 0.
    args = ({'same': features, 'varying': labels.reshape(-1, 1)}, labels,
            np.arange(15), np.arange(15, 20), 2)
    before = features.copy()
    assert check._check_gp_allocation(*args) == dict(constant=1, finite=1, other=0)
    np.testing.assert_array_equal(features, before)
    assert gaussian_process.GaussianProcessRegressor is original
    report = capsys.readouterr().out
    assert 'Internal GP | same | constant predictions' in report
    assert 'Internal GP | varying | Spearman' in report
    assert 'Allocation check | Inner fold 2 | 2 views | 15 training samples | 5 validation samples' in report

    def broken(*args, **kw):
        raise ValueError('synthetic')

    monkeypatch.setattr(original, 'predict', broken)
    assert check._check_gp_allocation(*args) == dict(constant=0, finite=0, other=2)
    assert capsys.readouterr().out.count('prediction failed with ValueError') == 2
    monkeypatch.setattr(original, 'fit', broken)
    assert check._check_gp_allocation(*args) == dict(constant=0, finite=0, other=2)
    assert capsys.readouterr().out.count('fit failed with ValueError') == 2
    assert gaussian_process.GaussianProcessRegressor is original


def test_replay_counts_only_confirmed_constants_as_undefined(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    labels = np.arange(80.)
    groups = np.repeat(np.arange(10), 8)
    rng = np.random.default_rng(3)
    views = {name: rng.normal(size=(80, 6)) for name in 'abcd'}
    saved = dict(pruning='calibrated', seed=42, metric='spearman', inner_folds=5)
    logged = ('gp', ('performance_weighted', 10, 'deeplift', 'dnn'), [2, None])
    ranks = {k: np.arange(6.) for k in views}
    monkeypatch.setattr(check, '_scores', lambda *a: (ranks, dict.fromkeys(views, .5)))
    calls = []
    def predict(model, values, metric):
        calls.append(len(values))
        return np.ones(len(values)) if len(calls) == 1 else np.arange(len(values))

    monkeypatch.setattr(engine, '_predict_for_metric', predict)
    constants = set()
    args = (tmp_path, 'ginkgo_acsins__ocv5f0s42', views, labels, groups, saved, logged)
    assert check.replay(*args, expected='score', constants=constants) == (0, 0)
    assert len(calls) == 4 and constants == {(2, 0)}
    log = capsys.readouterr().out
    assert '3/4 fits with finite Spearman | 1 with constant predictions' in log
    assert check.antibody_diagnostic.UNDEFINED + '2 | No finite score for gp/' in log
    monkeypatch.setattr(engine, '_predict_for_metric', lambda m, x, metric: np.ones(len(x)))
    assert check.replay(*args, expected='score', constants=set())[0] > 0
    unexpected = set()
    assert check.replay(*args, expected='allocation', constants=unexpected)[0] > 0
    assert not unexpected


@pytest.mark.parametrize('method', ['performance_weighted', 'power_2', 'softmax_T1',
                                    'rank_exp_d0.3', 'wglobal_power2'])
def test_missed_gp_allocation_checked_even_before_first_saved_fit(tmp_path, monkeypatch, method):
    path = tmp_path / 'result_db' / 'ginkgo_acsins__ocv5f0s42.db'
    saved = dict(pruning='calibrated', seed=42, metric='spearman', inner_folds=5,
                 general=dict(models=['gp'], internal_evaluators=['gp'], budgets=[10],
                              allocation_methods=[method],
                              importance_methods=['deeplift'], rep_counts=[2, None]))
    labels = np.arange(80.)
    groups = np.repeat(np.arange(10), 8)
    reps = {k: labels.reshape(-1, 1) for k in 'abc'}
    monkeypatch.setattr(check, '_scores', lambda *a: (None, dict.fromkeys(reps, np.nan)))
    observed = []
    monkeypatch.setattr(check, '_check_gp_allocation', lambda *args: observed.append(args))
    with pytest.raises(ValueError, match='No usable gp allocation') as error:
        check._check_saved_views(path, reps, labels, groups, saved, check_allocation=True)
    assert [call[-1] for call in observed] == [0, 1]
    for _, training, it, iv, i in observed:
        assert f'pruning fold {i}' in str(error.value)
        assert len(training) < len(labels)
        assert len(it) + len(iv) == len(training)
        assert not set(it).intersection(iv)


def test_explain_loss_of_distinct_predictions_only_with_matching_counts():
    message = ('4 distinct finite labels (8 of 8 finite), 1 distinct finite predictions '
               '(8 of 8 finite), 4 of 80 nonzero kernel values, 2 distinct finite predictions '
               'before restoring the training scale (8 of 8 finite)')
    observation = check.antibody_diagnostic._observation
    assert observation(message) == 'constant predictions after restoring the training scale'
    assert observation(message.replace('scale (8', 'scale (7')) == 'constant predictions'
    assert observation(message.replace('2 distinct', '1 distinct')) == 'constant predictions'
