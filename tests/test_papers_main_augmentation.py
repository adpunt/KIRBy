"""Independently scheduled pruned conditions with one verified ranking per fold."""
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores
from experiments.papers import audit, ledger, main_augmentation as aug, plan, pruned_winners, search_inputs, worker


def settings_for(root, methods=('capped', 'uncapped')):
    settings = ledger.default_settings(root / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings['open']['search_pruned'] = True
    settings['searches']['pruned'][aug.FIELD] = list(methods)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    return settings


def scores(root, method, score, *, task='logd', winners=True):
    folds = [score] * 5
    return write_scores(root, task, 'pruned', 0, method=method, score_mean=float(np.mean(folds)),
                        fold_scores=folds, score_std=float(np.std(folds)), winners=winners)


def test_plan_counts_preserve_all_original_keys_and_other_steps(tmp_path):
    settings = settings_for(tmp_path)
    assert sum(bool(aug.donors(t)) for t in plan.PAPER2_DATASETS) == 31
    planned = []
    for task in plan.PAPER2_DATASETS:
        stages = {s['name']: s for s in plan.build_row(task, settings=settings)['stages']}
        old = {s['name']: s for s in plan.build_row(task)['stages']}
        planned.extend(stages['search_pruned']['units'])
        for name in old:
            if name == 'search_pruned':
                assert old[name]['units'].keys() <= stages[name]['units'].keys()
            else:
                assert stages[name]['units'].keys() == old[name]['units'].keys()
    assert len(planned) == 195 + 155 * 2
    assert aug.methods(settings, 'humanness_therapeutic') == ('none',)
    assert ledger.excluded_search_hold(settings) is None
    assert ledger.settings_env(settings, 'reps_excluded')['KIRBY_SEARCH_AUG'] == 'none'


@pytest.mark.parametrize('methods', [[], None, ['unknown'], ['none'], ['capped', 'capped'], 'uncapped'])
def test_invalid_settings_cannot_enable_unplanned_work(tmp_path, methods):
    settings = settings_for(tmp_path)
    settings['searches']['pruned'][aug.FIELD] = methods
    assert 'augmentation' in ledger.search_settings_hold(settings, 'pruned')
    assert ledger.excluded_search_hold(settings) is None


def test_main_search_commands_are_isolated_by_method(tmp_path, monkeypatch):
    settings = settings_for(tmp_path)
    monkeypatch.setenv(aug.VARIABLE, 'uncapped')
    row = plan.build_row('logd', settings=settings)
    for method in ('none', *aug.METHODS):
        unit = aug.key(2, method)
        argv, env, _ = worker.command_for('logd', row, 'search_pruned', unit, tmp_path)
        assert argv[-4:] == ['--fold', '2', '--n-folds', '5']
        assert env.get(aug.VARIABLE, 'none') == method
        assert Path(env['KIRBY_CACHE_DIR']) == aug.cache(settings, 'pruned', method)
        assert env['KIRBY_SEARCH_PRUNING'] == 'calibrated'
        assert env['KIRBY_STANDARD_PRUNED'] == '1'
    with pytest.raises(ValueError):
        worker.command_for('logd', row, 'search_fast', 'search_f2__uncapped', tmp_path)
    with pytest.raises(ValueError):
        aug.parse(settings, 'abcov_kd', 'search_pruned', 'search_f0__capped')


@pytest.mark.parametrize('task,values,expected', [
    ('logd', [.35, .25, .30], 'capped'), ('herg', [.75, .77, .81], 'uncapped'),
    ('logd', [.21, .32, .29], 'none')])
def test_stored_scores_all_methods_all_tied_budgets_and_immutable_original(tmp_path, task, values, expected):
    settings = settings_for(tmp_path)
    original = scores(tmp_path, 'none', values[0], task=task)
    before = original.read_bytes()
    scores(tmp_path, 'capped', values[1], task=task)
    with pytest.raises((ValueError, OSError)):
        pruned_winners.load(tmp_path, settings, task, 0)
    scores(tmp_path, 'uncapped', values[2], task=task)
    report = pruned_winners.load(tmp_path, settings, task, 0, verify=True)
    assert list(report['conditions']) == ['none', 'capped', 'uncapped']
    for result in report['models'].values():
        assert len(result['top_budgets']) == 8
        assert result['score'] == float(np.mean([values[['none', 'capped', 'uncapped'].index(expected)]] * 5))
        assert {w['aug_condition'] for b in result['budgets'].values() for w in b['winners']} == {expected}
    pruned_winners.bound_inputs(tmp_path, settings, task, 0)
    assert original.read_bytes() == before


def test_compare_unrounded_values_and_reject_mismatched_splits(tmp_path):
    settings = settings_for(tmp_path, ('capped',))
    for method in ('none', 'capped'):
        scores(tmp_path, method, .35)
    sources = {m: pruned_winners.load(tmp_path, settings, 'logd', 0, method=m) for m in ('none', 'capped')}
    tied = aug.combine(sources)['models']['dnn']['budgets']['500']['winners']
    assert set(w['aug_condition'] for w in tied) == {'none', 'capped'}
    sources['capped']['models']['dnn']['budgets']['1000']['score'] = np.nextafter(.35, 0.)
    assert aug.combine(sources)['models']['dnn']['top_budgets'] == [1000]
    sources['capped']['input_record']['inner_splits_sha256'] = 'c' * 64
    with pytest.raises(ValueError, match='different inputs'):
        aug.combine(sources)


def test_changed_donor_or_pruning_record_never_validates(tmp_path):
    settings = settings_for(tmp_path, ('uncapped',))
    scores(tmp_path, 'none', .3)
    scores(tmp_path, 'uncapped', .2)
    saved, path = search_inputs._saved(settings, 'logd', 'pruned', 0, 'uncapped')
    original = path.read_bytes()
    saved['augmentation']['values_sha256']['maccs'] = '4' * 64
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='different inputs'):
        pruned_winners.bound_inputs(tmp_path, settings, 'logd', 0)
    path.write_bytes(original)
    db = pruned_winners._database(settings, 'logd', 0, 'uncapped')
    report = next((db.parent.parent / 'searches').glob('*__uncapped.pruning.json'))
    report.write_text('{}')
    with pytest.raises(ValueError, match='pruning record'):
        pruned_winners.load(tmp_path, settings, 'logd', 0)
    assert pruned_winners.load(tmp_path, settings, 'logd', 0, method='none')['task'] == 'logd'


def test_reject_changed_score_identity_and_missing_donors(tmp_path):
    settings = settings_for(tmp_path, ('capped',))
    with pytest.raises(ValueError, match='donors'):
        aug.inputs('logd', 'capped', {}, 12)
    db = scores(tmp_path, 'capped', .3)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE results SET aug_names='()'")
    conn.close()
    with pytest.raises(ValueError, match='disagree'):
        audit.verify_search_scores(settings, 'logd', 'search_pruned', 'search_f0__capped')


def original_run(root):
    cfg = ledger.default_settings(root / 'cache', root / 'shared')
    cfg['experiments_search'] = 'pruned'
    cfg['open'].update(search_pruned=True, pretraining_searches=True)
    cfg['open'].pop(plan.REDUCED_STEP)
    (root / 'cache' / 'rep_cache').mkdir(parents=True)
    (root / 'shared' / 'rep_cache').mkdir(parents=True)
    (root / 'shared' / 'result_db').mkdir()
    saved = ledger.PapersLedger(root)
    rows = plan.build_rows(['logd', 'tz_her2_binary'])
    for row in rows.values():
        row['stages'] = [s for s in row['stages'] if s['name'] != plan.REDUCED_STEP]
    main = saved.stage_of(rows['logd'], 'search_pruned')
    main['units']['search_f0'].update(status='ok', attempts=2, seconds=450)
    main['units']['search_f1'].update(status='running', job='arc:143:host:7', attempts=1)
    other = saved.stage_of(rows['logd'], 'pretraining_searches')
    other['units']['search_f1'].update(status='running', job='arc:144:host:8', attempts=1)
    saved.init(rows, cfg, pointer=False)
    return saved


def test_direct_full_comparison_waits_for_every_requested_condition_of_this_fold(tmp_path):
    from experiments.papers import enable_augmentation as enable, full_check
    current = original_run(tmp_path)
    preview = enable.change(tmp_path, aug.METHODS)
    enable.change(tmp_path, aug.METHODS, preview)
    settings = current.settings()
    settings['open']['full_check'] = True
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))

    def check():
        full_check._ready(tmp_path, settings, 'logd', 'full__dnn__f0')

    with pytest.raises(ValueError, match='pruned search'):
        check()
    for method in aug.METHODS:
        with current.locked():
            units = current.stage_of(current.row('logd'), 'search_pruned')['units']
            units[aug.key(0, method)].update(status='ok', attempts=1)
        if method == 'capped':
            with pytest.raises(ValueError, match='pruned search'):
                check()
    check()
    with pytest.raises(ValueError, match='pruned search'):
        full_check._ready(tmp_path, settings, 'logd', 'full__dnn__f1')


def test_preview_adds_only_conditions_while_other_jobs_progress(tmp_path):
    from experiments.papers import enable_augmentation as enable
    current = original_run(tmp_path)
    path = tmp_path / ledger.SETTINGS_NAME
    before = current.path.read_bytes(), path.read_bytes()
    original = current.settings()
    token = enable.change(tmp_path, aug.METHODS)
    assert before == (current.path.read_bytes(), path.read_bytes())
    assert not (tmp_path / 'cache_pruned_capped').exists()
    with pytest.raises(ValueError, match='Repeat the preview'):
        enable.change(tmp_path, ('capped',), token)
    with current.locked():
        current.stage_of(current.row('logd'), 'search_pruned')['units']['search_f2'].update(
            status='running', job='arc:145:host:9', attempts=2)
    saved = json.loads(current.path.read_text())
    assert enable.change(tmp_path, aug.METHODS, token) == token
    cfg = current.settings()
    for method in aug.METHODS:
        folder = aug.cache(cfg, 'pruned', method)
        assert (folder / 'rep_cache').resolve() == tmp_path / 'cache' / 'rep_cache'
        assert not (folder / 'result_db').exists()
    assert cfg['searches']['pruned'].pop('augmentation') == list(aug.METHODS)
    assert cfg == original
    current.load()
    logd = current.stage_of(current.row('logd'), 'search_pruned')
    assert len(logd['units']) == 15
    for method in aug.METHODS:
        for i in range(5):
            assert logd['units'].pop(aug.key(i, method)) == plan.OP._unit()
    assert current.state == saved
    before = current.path.read_bytes(), path.read_bytes()
    enable.change(tmp_path, aug.METHODS, token)
    assert before == (current.path.read_bytes(), path.read_bytes())


@pytest.mark.parametrize('hazard', ('consumed', 'linked', 'changed', 'november', 'interrupted'))
def test_activation_preserves_other_work(tmp_path, monkeypatch, hazard):
    from experiments.papers import enable_augmentation as enable
    root = tmp_path / ('run_2026_11_03' if hazard == 'november' else 'new')
    current = original_run(root)
    if hazard == 'november':
        with pytest.raises(ValueError, match='private'):
            enable.change(root, aug.METHODS)
        return
    path = root / ledger.SETTINGS_NAME
    token = enable.change(root, aug.METHODS)
    if hazard == 'linked':
        (root / 'cache_pruned_capped').symlink_to(root / 'shared')
    elif hazard == 'changed':
        cfg = current.settings()
        cfg['open']['search_fast'] = True
        path.write_text(json.dumps(cfg))
    elif hazard == 'consumed':
        with current.locked():
            step = current.stage_of(current.row('logd'), 'full_check')
            next(iter(step['units'].values())).update(status='running', attempts=1)
    elif hazard == 'interrupted':
        def fail(self):
            raise OSError('write failed')
        monkeypatch.setattr(ledger.PapersLedger, 'save', fail)
    before = current.path.read_bytes(), path.read_bytes()
    with pytest.raises((ValueError, OSError)):
        enable.change(root, aug.METHODS, token)
    assert before == (current.path.read_bytes(), path.read_bytes())


def test_reduced_comparison_uses_each_condition_and_rejects_changes(tmp_path):
    from experiments import reduction_record
    from experiments.papers import verify_reduced
    settings = settings_for(tmp_path)
    task = 'logd'
    request = ledger.reduction_request(settings, {'dataset': task}, comparison=True)
    assert request['augmentation'] == {task: list(aug.METHODS)}
    for fold in range(5):
        for method, value in zip(('none', *aug.METHODS), (.75, .5, .25)):
            write_scores(tmp_path, task, 'pruned', fold, method=method, score_mean=value,
                         score_std=0., fold_scores=[value] * 5, winners=True)
    result = verify_reduced._check_scores(tmp_path, settings, task, request)
    assert len(result['folds']) == 5 and result['augmentation'] == ['none', *aug.METHODS]
    assert all(m['aug_condition'] == 'uncapped' and m['score'] == .25
               for fold in result['folds'] for m in fold['models'].values())
    ordinary = dict(request)
    del ordinary['augmentation']
    reference = reduction_record.reduced_record(task, ordinary, verify_only=True)
    assert reference['id'] != result['id']
    assert all(v == 3 * reference['planned_per_fold'][k] for k, v in result['planned_per_fold'].items())
    request['records'] = {task: result['id']}
    path = pruned_winners._database(settings, task, 4, 'capped')
    path.touch()
    with pytest.raises(ValueError, match='changed after dispatch'):
        reduction_record.reduced_record(task, request, verify_only=True)


@pytest.mark.parametrize('search,method', [('pruned', 'capped'), ('pruned', 'uncapped'),
                                           ('fast', 'uncapped')])
def test_condition_reaches_every_search_with_training_data_only(tmp_path, monkeypatch, search, method):
    from importlib import import_module
    from types import SimpleNamespace
    from time import time
    from experiments import dataset_policy  # noqa: F401  register the example task
    from experiments.papers import full_search_audit as full
    from experiments.reduced_search import clean_tier
    engine = import_module('kirby.find_best_hybrid')
    from experiments.papers import enable_augmentation as enable
    current = original_run(tmp_path)
    token = enable.change(tmp_path, [method], fast_uncapped=search == 'fast')
    enable.change(tmp_path, [method], token, fast_uncapped=search == 'fast')
    cfg = current.settings()
    task = 'logd'
    spec = full.require(task)
    for k, v in ledger.settings_env(cfg, search).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    if search == 'pruned':
        monkeypatch.setenv('KIRBY_STANDARD_PRUNED', '1')
    else:
        monkeypatch.delenv('KIRBY_STANDARD_PRUNED', raising=False)
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(aug.cache(cfg, search, method)))
    monkeypatch.setenv(aug.VARIABLE, method)
    for k in ('KIRBY_PAPERS_CLEAN_READ', 'KIRBY_SEARCH_BUDGETS', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.delenv(k, raising=False)
    data = dict(labels=np.arange(30, dtype=float), groups=np.arange(30),
                reps={k: np.full((30, 4), i, dtype=float)
                      for i, k in enumerate(full._representations(task))},
                augmentations={k: np.arange(60).reshape(30, 2) for k in aug.donors(task)})
    train, heldout = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                                 5, 42, spec.task_type)[0]
    suffix = clean_tier(task).partition('__cond-')[2] or None
    record = search_inputs.record(task, data, train, heldout, fold=0, n=5,
                                  seed=42, suffix=suffix, method=method)
    actual = search_inputs.begin(tmp_path, record)
    calls, saved = [], []

    def capture(**kw):
        np.testing.assert_array_equal(kw['labels'], data['labels'][train])
        np.testing.assert_array_equal(kw['groups'], data['groups'][train])
        for k, v in data['augmentations'].items():
            np.testing.assert_array_equal(kw['augmentations'][k], v[train])
        assert kw['augmentation_strategy'] == method
        assert bool(kw['adaptive_pruning_schedule']) == (search == 'pruned')
        grid = record['distance' if kw['tier'] == 'general_distance' else 'general']
        assert kw['match_unaugmented_models']
        assert kw['models'] == grid['models'] and kw['budgets'] == grid['budgets']
        assert kw['require_complete_search']
        calls.append((kw['tier'], kw['objective']))
        return SimpleNamespace(config_failures=[])

    monkeypatch.setattr(engine, 'find_best_hybrid', capture)
    monkeypatch.setattr(pruned_winners, 'save', lambda *a, method: saved.append(method))
    aug.run(tmp_path, actual, record, data, train, time())
    assert calls == [('general', 'predictive'), ('general_distance', 'predictive'),
                     ('general', 'similarity')]
    assert saved == ([method] if search == 'pruned' else [])


def test_search_only_check_keeps_its_unset_paper_source(tmp_path):
    from experiments.papers import enable_augmentation as enable

    original_run(tmp_path)
    path = tmp_path / ledger.SETTINGS_NAME
    cfg = json.loads(path.read_text())
    cfg['experiments_search'] = None
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='Expected the main pruned search'):
        enable.change(tmp_path, ('capped',))
    cfg['worker_smoke'] = True
    path.write_text(json.dumps(cfg))
    token = enable.change(tmp_path, ('capped',))
    enable.change(tmp_path, ('capped',), token)
    assert json.loads(path.read_text())['experiments_search'] is None


def test_real_search_and_rebuild_keep_added_features(tmp_path, monkeypatch):
    """Use a synthetic signal carried only by the extra features."""
    from experiments import _shared as shared
    from experiments.papers import selected_features as sf

    from experiments.papers import clean_read
    from kirby.find_best_hybrid import BUILTIN_METRICS, get_model
    from kirby.registry import require

    rng = np.random.default_rng(646)
    groups = np.repeat(np.arange(40), 2)
    train, test = np.arange(64), np.arange(64, 80)
    views = {name: rng.normal(size=(80, 12)) for name in ('first', 'second')}
    extra = {name: rng.normal(size=(80, 3)) for name in aug.donors('logd')}
    y = next(iter(extra.values()))[:, 0].copy()
    settings = settings_for(tmp_path)
    grid = dict(models=['svm'], budgets=[10], allocation_methods=['power_2'],
                importance_methods=['lightgbm_gain'], internal_evaluators=['lightgbm'],
                rep_counts=[None])
    scores = {}
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_RESULT_DB', '1')
    monkeypatch.setenv('KIRBY_TUNE', '0')
    for method in ('none', 'capped', 'uncapped'):
        cache = aug.cache(settings, 'pruned', method)
        monkeypatch.setenv('KIRBY_CACHE_DIR', str(cache))
        result = shared.search_on_fold(
            views, y, groups, train_idx=train, fold_i=0, n_outer_folds=5,
            dataset_name='logd', augmentations=extra, only_augmentation=method,
            task_type='regression', metric='rmse', input_kind='vector', label_horizon=0,
            fixed_grid=grid,
            require_complete_search=True)
        assert not result.failures, result.failures
        assert set(result[method].best_by_model) == {'svm'}, method
        best = result[method].best_by_model['svm']
        bp = best['blueprint']
        assert bp.augmentation_strategy == method
        scores[method] = best['score_mean']
        path = pruned_winners._database(settings, 'logd', 0, method)
        with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
            saved = db.execute('SELECT model, aug_strategy, aug_names, score_mean FROM results').fetchall()
        expected = aug.constants('logd', method)
        assert saved == [('svm', method, expected['aug_names'], best['score_mean'])]
        train_views = {k: x[train] for k, x in views.items()}
        saved_inputs = search_inputs.record('logd', dict(reps=views, labels=y, groups=groups,
                                                         augmentations=extra),
                                            train, test, fold=0, n=5, seed=42, suffix=None, method=method)
        restored = clean_read._load(path, 'logd', train_views, y[train], groups[train],
                                    saved_inputs, grid, 'general', 'predictive', require('logd'), {})
        assert restored.best_by_model['svm']['score_mean'] == scores[method]
        bp = restored.best_by_model['svm']['blueprint']
        assert bp.augmentation_strategy == method
        assert bp.allocation_is_selected
        with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
            db.row_factory = sqlite3.Row
            raw, = db.execute('SELECT * FROM results')
        from kirby.result_cache import feature_counts
        widths = feature_counts(raw, 5)
        for fold, width in enumerate(widths):
            kept = (bp.kept_augmentations or {}).get(fold, {})
            assert sum(bp.allocation_per_fold[fold].values()) + sum(map(len, kept.values())) == width
        if method != 'none':
            with pytest.raises(ValueError, match='prediction model and metric'):
                shared.build_fold_hybrid(
                    train_views, {k: x[test] for k, x in views.items()},
                    y[train], bp, groups=groups[train],
                    augmentations_train={k: x[train] for k, x in extra.items()},
                    augmentations_val={k: x[test] for k, x in extra.items()})
        tr, va, info = shared.build_fold_hybrid(
            train_views, {k: x[test] for k, x in views.items()},
            y[train], bp, groups=groups[train],
            model=get_model('svm'), metric_fn=BUILTIN_METRICS['rmse'][0],
            precomputed_alloc_scores=bp.rep_scores,
            augmentations_train={k: x[train] for k, x in extra.items()} if method != 'none' else None,
            augmentations_val={k: x[test] for k, x in extra.items()} if method != 'none' else None)
        counts = sf.feature_counts(info)
        assert (tr.shape[0], va.shape[0]) == (len(train), len(test))
        assert tr.shape[1] == va.shape[1] == sum(counts.values())
        added = sum(n for name, n in counts.items() if name.startswith(sf.PREFIX))
        assert (added > 0) == (method != 'none')
        row = dict(features_by_rep=counts, **sf.expected(settings, 'logd', 'paper2', 'c02'))
        sf.add_widths(row, method, extra)
        with sf.checking(settings, 'logd', 'paper2', 'c02', row):
            sf.check_counts(row, {k: x.shape[1] for k, x in views.items()}, method, 10, tr.shape[1])
    assert min(scores['capped'], scores['uncapped']) < scores['none']


def test_uncapped_and_capped_use_original_model_limits(tmp_path, monkeypatch):
    """Check model selection before any fit, including hERG IC50 sized training sets."""
    from importlib import import_module

    engine = import_module('kirby.find_best_hybrid')
    real = engine._resolve_models
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path))

    class Selected(Exception):
        pass

    def inspect(models, task_type, **kwargs):
        assert kwargs['strategy'] == 'none'
        assert list(real(models, task_type, **kwargs)) == ['svm']
        raise Selected

    def select(task, method, n):
        x = np.arange(n, dtype=float)
        engine.find_best_hybrid(
            {'a': x[:, None], 'b': x[::-1, None]}, x, np.arange(n), models=['svm'],
            dataset_name=task, metric='rmse', task_type='regression',
            augmentations={'extra': x[:, None]}, augmentation_strategy=method,
            match_unaugmented_models=True, verbose=False)

    monkeypatch.setattr(engine, '_resolve_models', inspect)
    for task, n in [('herg_ic50', 9607), ('flab_binding_koenig', 5001)]:
        with pytest.raises(Selected):
            select(task, 'uncapped', n)
    with pytest.raises(ValueError, match='10001 training samples'):
        select('herg_ic50', 'uncapped', 10001)
    # A normal standalone search retains its own policy.
    assert not real(['svm'], 'regression', n_samples=9607,
                    dataset_name='herg_ic50', strategy='uncapped')


def test_missing_score_cannot_be_a_successful_matched_search(monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    engine = import_module('kirby.find_best_hybrid')
    monkeypatch.setattr(engine, '_find_best_hybrid_inner',
                        lambda *args, **kwargs: SimpleNamespace(best_by_model={'dnn': {}}))
    with pytest.raises(ValueError, match='logd capped.*svm'):
        engine.find_best_hybrid({}, [], models=['dnn', 'svm'], dataset_name='logd',
                                augmentation_strategy='capped', match_unaugmented_models=True)


def test_fast_uses_one_condition_and_respects_existing_fits(tmp_path):
    from experiments.papers import enable_augmentation as enable

    original_run(tmp_path)
    ordinary = enable.change(tmp_path, aug.METHODS)
    proposed = enable.change(tmp_path, aug.METHODS, fast_uncapped=True)
    assert ordinary != proposed
    with pytest.raises(ValueError, match='Repeat the preview'):
        enable.change(tmp_path, aug.METHODS, ordinary, fast_uncapped=True)
    enable.change(tmp_path, aug.METHODS, ordinary)
    # Changing only the unstarted comparison still needs to update the settings.
    enable.change(tmp_path, aug.METHODS, proposed, fast_uncapped=True)
    cfg = ledger.read_settings(tmp_path)
    counts = {'none': 0, 'uncapped': 0}
    for name in plan.PAPER2_DATASETS:
        row = plan.build_row(name, settings=cfg)
        units = next(s['units'] for s in row['stages'] if s['name'] == 'search_fast')
        assert len(units) == 5
        for k in units:
            counts[aug.parse(cfg, name, 'search_fast', k)[1]] += 1
    assert counts == {'none': 40, 'uncapped': 155}
    for name, method in [('logd', 'uncapped'), ('humanness_therapeutic', 'none')]:
        row = plan.build_row(name, settings=cfg)
        _, env, _ = worker.command_for(name, row, 'search_fast', 'search_f0', tmp_path)
        assert env.get(aug.VARIABLE, 'none') == method
        assert env['KIRBY_CACHE_DIR'] == str(tmp_path / 'cache_fast')
        assert env['KIRBY_SEARCH_SPACE'] == 'fast' and env['KIRBY_SEARCH_PRUNING'] == 'none'
        assert 'KIRBY_STANDARD_PRUNED' not in env
    cfg['searches']['fast'][aug.FIELD] = ['capped']
    assert 'augmentation' in ledger.search_settings_hold(cfg, 'fast')


@pytest.mark.parametrize('prior', ['attempt', 'scores'])
def test_fast_keeps_any_previous_work(tmp_path, prior):
    from experiments.papers import enable_augmentation as enable

    current = original_run(tmp_path)
    if prior == 'attempt':
        with current.locked():
            current.stage_of(current.row('logd'), 'search_fast')['units']['search_f1']['attempts'] = 1
    else:
        db, _ = search_inputs._paths(current.settings(), 'logd', 'fast', 2)
        db.parent.mkdir(parents=True)
        db.touch()
    before = current.path.read_bytes()
    with pytest.raises(ValueError, match='fast'):
        enable.change(tmp_path, aug.METHODS, fast_uncapped=True)
    assert before == current.path.read_bytes()


def test_fast_with_donors_matches_only_uncapped_full(tmp_path):
    from experiments.papers import search_report

    settings = settings_for(tmp_path)
    settings['searches']['fast'][aug.FIELD] = ['uncapped']
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    for method, value in [('none', .50), ('capped', .25), ('uncapped', .375)]:
        scores(tmp_path, method, value)
    source = pruned_winners.load(tmp_path, settings, 'logd', 0, verify=True)
    db = write_scores(tmp_path, 'logd', 'fast', 0, method='uncapped')
    from experiments.papers import timeout_progress
    status = timeout_progress.saved_work(tmp_path, settings, 'logd', 'search_fast', 'search_f0')
    assert 'recorded scores' in status and 'pruning' not in status
    result = search_report._fast(settings, 'logd', 'search_f0', source)
    first = result['dnn']
    assert first['by_condition']['500'] == {'uncapped': .2}
    full = dict(budget=500, by_condition={'500': {'none': .45, 'capped': .125, 'uncapped': .1875}},
                metric='rmse', lower_is_better=True)
    pairs = list(search_report._matched(source['models']['dnn'], full, first, None))
    fast, = [p for p in pairs if p['mode'] == 'fast']
    assert fast['condition'] == 'uncapped' and fast['loss'] == pytest.approx(.0125)
    assert len(pairs) == 4
    marker = db.parent.parent / 'papers_inputs' / (db.stem + '.json')
    saved = json.loads(marker.read_text())
    saved['augmentation']['order'].reverse()
    marker.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='different inputs'):
        search_report._fast(settings, 'logd', 'search_f0', source)


def test_compare_three_conditions_and_keep_scoring_times_separate(tmp_path):
    from experiments.papers import full_budget, matched_searches, search_report

    cfg = settings_for(tmp_path)
    for method, value in [('none', .5), ('uncapped', .375), ('capped', .25)]:
        scores(tmp_path, method, value)
    source = pruned_winners.load(tmp_path, cfg, 'logd', 0, verify=True)
    model, b = 'dnn', 10
    task = source['task']
    grid = full_budget._check(task, 0, model, b, source, 5)
    cache = tmp_path / 'full'
    path = full_budget._database(cache, task, 5, 0)
    entries = []
    for method, value, width in [('none', .5, 10), ('uncapped', .3125, 13), ('capped', .25, 10)]:
        for a, _, i, e, c in full_budget.saved_search._order(grid, source['widths'], model):
            entries.append(dict(aug.constants(task, method), tier=full_budget.clean_tier(task),
                                objective='predictive', model=model, metric='rmse', ranking_metric='rmse',
                                labels_hash=source['labels_hash'], groups_hash=source['groups_hash'],
                                rep_pool=repr(tuple(sorted(source['widths'].items()))),
                                blueprint={'synthetic': True}, allocation_method=a, budget=b,
                                importance_method=i, internal_evaluator=e, rep_count=c,
                                fold_scores=[value] * 5, score_mean=value, score_std=0.,
                                time_seconds=.5, n_features=width))
    with full_budget.result_cache.ResultCache(path.stem, cache_dir=cache) as db:
        db.upsert_rows(entries)
    full = full_budget.inspect_store(task, 0, model, b, source, cache)
    full.update(prediction_task=task, fold=0, model=model, budget=b, metric='rmse', lower_is_better=True)
    full['by_condition'] = search_report._conditions(full, source)
    assert full['by_condition'] == {'10': {'none': .5, 'uncapped': .3125, 'capped': .25}}
    selected = source['models'][model]
    pairs = list(search_report._matched(selected, full, None, None))
    assert {p['condition']: p['loss'] for p in pairs} == {'none': 0, 'uncapped': .0625, 'capped': 0}
    matched = []
    lines = matched_searches.report(cfg, full, None, None, pairs, comparisons=matched)
    # The uncapped reference was intentionally given different scores for
    # shared configurations. Only the full vs full cap comparison can use it.
    assert any('uncapped' in line and 'excluded from the summary' in line for line in lines)
    assert {(d['mode'], d['condition']) for d in matched} == {
        ('pruned', 'original'), ('pruned', 'capped'), ('cap', 'full')}
    result = matched_searches.summary(matched, 5)
    assert any('Full capped vs full uncapped | 1/5 folds | better 1 | tied 0 | worse 0'
               ' | mean loss -0.0625 rmse' in line for line in result)
    assert any('full | 0.3125 | +0 | 13 |' in line for line in lines)
    assert any('full | 0.25 | +0 | 10 |' in line for line in lines)
    full['scores_sha256'] = ''
    with pytest.raises(ValueError, match='changed'):
        search_report._conditions(full, source)

@pytest.mark.parametrize('method', ['capped', 'uncapped'])
def test_failed_augmentation_cannot_look_like_a_valid_loss(monkeypatch, method):
    from kirby import hybrid

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'isolated')
    x = np.arange(72, dtype=float).reshape(12, 6)
    y = x[:, 0]
    donor = x[:, :1]
    args = dict(X_base_train=x, X_base_val=x, augmentations_train={'donor': donor},
                augmentations_val={'donor': donor}, y_train=y, y_val=y, model=object(),
                metric_fn=None, lower_is_better=True,
                precomputed_ranking=(donor, donor, [('donor', 0)]))
    if method == 'capped':
        args.update(total_budget=6, base_feature_info={'a': {'selected_indices': np.arange(6)}})
    choose = getattr(hybrid, 'augment_' + method)
    for first, second, count in [(np.nan, 0.6, 0), (0.7, -np.inf, 1)]:
        scores = iter([first, second])
        monkeypatch.setattr(hybrid, '_evaluate_allocation', lambda *a, **kw: next(scores))
        with pytest.raises(hybrid.PapersEvaluatorError, match=f'{method} prediction score with {count}'):
            choose(**args)

    scores = iter([0.7, 0.6])
    assert choose(**args)['n_added'] == 0
    if method == 'capped':
        def broken(*a, **kw):
            raise ValueError('unusable fit')
        monkeypatch.setattr(hybrid.RandomForestRegressor, 'fit', broken)
        with pytest.raises(hybrid.PapersEvaluatorError, match='unusable fit'):
            choose(**args)


def test_papers_require_predictions_outside_each_training_group(monkeypatch):
    from kirby import hybrid
    from sklearn import model_selection

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'isolated')
    x = np.arange(36, dtype=float).reshape(12, 3)
    y = x[:, 0]

    def broken(*a, **kw):
        raise ValueError('incomplete prediction')

    monkeypatch.setattr(model_selection, 'cross_val_predict', broken)
    with pytest.raises(hybrid.PapersEvaluatorError, match='incomplete prediction'):
        hybrid._oof_base_residuals(x, y, False, np.arange(len(y)))
    with pytest.raises(hybrid.PapersEvaluatorError, match='keep groups together'):
        hybrid._oof_base_residuals(x, y, False, np.zeros(len(y)))

    donors = {name: x for name in aug.donors('logd')}
    details = aug.inputs('logd', 'capped', donors, len(y))
    aug.check_inputs(details, 'logd', 'capped')
    del details['augmentation']['require_complete_fits']
    with pytest.raises(ValueError, match='donor inputs'):
        aug.check_inputs(details, 'logd', 'capped')


@pytest.mark.parametrize('step,unit,task,tier,objective', [
    ('paper2', 'c02', 'herg_ic50', 'general', 'predictive'),
    ('paper2', 'c24', 'logd', 'general', 'predictive'),
    ('paper3', 's08', 'logd', 'general_distance', 'predictive'),
    ('paper3', 's05', 'herg_ic50', 'general', 'similarity'),
])
def test_changed_training_or_budget_matches_requested_methods(
        tmp_path, monkeypatch, step, unit, task, tier, objective):
    from importlib import import_module
    from types import SimpleNamespace
    from experiments import _shared, reduction_record
    from experiments.papers import additional_search as added, selected_features

    settings = settings_for(tmp_path)
    env = ledger.settings_env(settings, 'pruned')
    env.update(KIRBY_PAPERS_RUN=str(tmp_path), KIRBY_PAPERS_CLEAN_READ='1')
    selected_features.configure(env, settings, task, step, unit)
    request = ledger.reduction_request(settings, {'dataset': task}, paper3=step == 'paper3')
    request['records'] = {task: 'verified'}
    mode = added.mode(step, unit, task)
    assert mode in (added.REDUCED, added.EXTRA)
    env[mode] = json.dumps(request)
    if mode == added.REDUCED:
        env['KIRBY_SEARCH_PRUNING'] = 'none'
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    for key in (added.REDUCED, added.EXTRA):
        if key != mode:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(reduction_record, 'reduced_record',
                        lambda *a, **kw: {'id': 'verified', 'lists': {}})
    labels = np.arange(30, dtype=float)
    tr = np.arange(2, 22)
    donors = {name: labels.reshape(-1, 1) for name in aug.donors(task)}
    assert donors
    calls = []
    def capture(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(config_failures=[])
    engine = import_module('kirby.find_best_hybrid')
    monkeypatch.setattr(engine, 'find_best_hybrid', capture)
    monkeypatch.setattr(_shared, '_FOLD_SEARCH_MEMO', {})
    def run(**kwargs):
        with added.reduced():
            return _shared.fold_searches(
                {'a': labels.reshape(-1, 1)}, labels, np.arange(30), train_idx=tr,
                fold_i=1, n_outer_folds=5, dataset_name=task, augmentations=donors, tier=tier,
                objective=objective, task_type='regression', **kwargs)
    assert list(run()) == ['none', 'capped', 'uncapped']
    assert [c['augmentation_strategy'] for c in calls] == ['none', 'capped', 'uncapped']
    assert calls[0]['augmentations'] is None
    for c in calls:
        assert c['match_unaugmented_models'] and c['models'] == calls[0]['models']
        assert c['budgets'] == calls[0]['budgets'] and c['adaptive_pruning_schedule'] is None
        assert c['cache_namespace'].startswith('reduced_verified_')
        np.testing.assert_array_equal(c['labels'], labels[tr])
    for c in calls[1:]:
        for key, values in donors.items():
            np.testing.assert_array_equal(c['augmentations'][key], values[tr])
    assert list(run(original_only=True)) == ['none']
    with monkeypatch.context() as other:
        other.delenv(selected_features.VARIABLE)
        assert list(run()) == ['none']
    with monkeypatch.context() as changed:
        changed.setenv(selected_features.VARIABLE, json.dumps([task, ['capped']]))
        with pytest.raises(ValueError, match='augmentation differs'):
            run()
    donors.pop(next(iter(donors)))
    with pytest.raises(ValueError, match='augmentation donors'):
        run()
