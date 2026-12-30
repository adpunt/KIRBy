"""A test worker must prove a partial or completed search before reusing work."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores
from experiments import _shared
from experiments.papers import (additional_search as extra, full_search_audit as full, ledger,
                                plan, search_inputs as inputs, worker)


@pytest.fixture
def run(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith('KIRBY_') and key != 'KIRBY_CACHE_DIR':
            monkeypatch.delenv(key)
    current = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(current.root / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings['open'].update(search_pruned=True, search_fast=True, search_reps_excluded=True,
                            paper2=True, paper3=True, full_check=True)
    current.init(plan.build_rows(['logd']), settings, pointer=False)
    from _papers_search_fixture import write_views
    write_views(settings, 'logd')
    current.settings()
    with current.locked():
        reps = current.stage_of(current.row('logd'), 'reps')
        reps['units']['reps']['status'] = 'ok'
        current.close_stage_if_done('logd', reps)
    return current


@pytest.mark.parametrize('bad_models', ['rf', ['rf', 'rf'], ['rf', {}], ['bad model']])
def test_broken_model_list_costs_no_attempt_and_spares_other_tasks(run, monkeypatch, bad_models):
    from experiments import decided_grid

    other = plan._registered_models('caco2')
    grid = run.root / 'decided_grid.json'
    grid.write_text(json.dumps({'datasets': {'caco2': {'general': {'models': other}},
                                            'logd': {'general': {'models': bad_models}}}}))
    monkeypatch.setattr(decided_grid, 'GRID_FILE', grid)
    assert plan._registered_models('caco2') == other and other
    row = run.row('logd')
    for step in (*plan.ACTIVE_SEARCH_STEPS, plan.FULL_CHECK_STEP):
        current = run.stage_of(row, step)
        assert 'Invalid model list for logd' in run.hold_reason(row, current)
        assert not run.runnable_units(row, current)
        assert not any(unit['attempts'] for unit in current['units'].values())


@pytest.mark.parametrize('search', ['fast', 'pruned', 'reps_excluded'])
def test_worker_rejects_changed_inputs_without_overwriting_first_search(search, run, monkeypatch):
    cfg = run.settings()
    for key, value in ledger.settings_env(cfg, search).items():
        monkeypatch.setenv(key, value)
    names = set(full._representations('logd')).difference(
        cfg['searches'][search].get('reps_excluded', []))
    data = dict(labels=np.arange(15), groups=np.arange(15),
                reps={k: np.arange(30).reshape((15, 2)) for k in sorted(names)})
    def record():
        return inputs.record('logd', data, np.arange(12), np.arange(12, 15),
                             fold=0, n=5, seed=42, suffix=None)
    first = record()
    assert inputs.begin(run.root, first) == cfg
    db, path = inputs._paths(cfg, 'logd', search, 0)
    assert not db.exists()
    original = path.read_bytes(), path.stat().st_mtime_ns
    assert inputs.begin(run.root, record()) == cfg
    data['reps'] = dict(reversed(data['reps'].items()))
    with pytest.raises(ValueError, match='view_order'):
        inputs.begin(run.root, record())
    data['reps'] = dict(reversed(data['reps'].items()))
    data['reps'][sorted(names)[0]][0, 0] += 1
    with pytest.raises(ValueError, match='views_sha256'):
        inputs.begin(run.root, record())
    assert (path.read_bytes(), path.stat().st_mtime_ns) == original
    with pytest.raises(ValueError, match='Mismatched'):
        inputs.begin(run.root, dict(first, seed=99))


@pytest.mark.parametrize('other', ['pruned', 'fast', 'reps_excluded'])
def test_searches_share_inputs_and_only_the_same_fold_shares_splits(other, run, monkeypatch):
    cfg = run.settings()

    def record(search, fold):
        monkeypatch.delenv('KIRBY_SEARCH_REPS_EXCLUDE', raising=False)
        for key, value in ledger.settings_env(cfg, search).items():
            monkeypatch.setenv(key, value)
        names = set(full._representations('logd')).difference(
            cfg['searches'][search].get('reps_excluded', []))
        data = dict(labels=np.arange(15), groups=np.arange(15),
                    reps={k: np.arange(30).reshape((15, 2)) for k in sorted(names)})
        order = np.roll(np.arange(15), 3 * fold)
        return inputs.record('logd', data, order[:12], order[12:],
                             fold=fold, n=5, seed=42, suffix=None)

    first = record('pruned', 0)
    inputs.begin(run.root, first)
    fold = 1 if other == 'pruned' else 0
    candidate = record(other, fold)
    _, path = inputs._paths(cfg, 'logd', other, fold)
    view = sorted(candidate['views_sha256'])[0]
    changes = dict(labels_sha256='a' * 64, groups_sha256='b' * 64,
                   views_sha256={**candidate['views_sha256'], view: 'c' * 64},
                   view_order=list(reversed(sorted(candidate['views_sha256']))),
                   widths={**candidate['widths'], view: 3})
    if fold == 0:
        changes.update(train_sha256='d' * 64, heldout_sha256='e' * 64, inner_folds=2,
                       inner_splits_sha256='f' * 64)
    for field, value in changes.items():
        with pytest.raises(ValueError, match='differs from pruned fold 0'):
            inputs.begin(run.root, {**candidate, field: value})
        assert not path.exists()
    assert inputs.begin(run.root, candidate) == cfg
    assert inputs.begin(run.root, candidate) == cfg
    with pytest.raises(ValueError, match='Cannot resume'):
        inputs.begin(run.root, dict(candidate, labels_sha256='a' * 64))


@pytest.mark.parametrize('search', ['fast', 'pruned', 'reps_excluded'])
def test_changed_distance_does_not_reuse_folds_or_start_a_new_one(run, monkeypatch, search):
    from kirby.similarity import distance_config

    cfg = run.settings()
    for key, value in ledger.settings_env(cfg, search).items():
        monkeypatch.setenv(key, value)
    names = [k for k in full._representations('logd')
             if k not in cfg['searches'][search].get('reps_excluded', [])]
    data = dict(labels=np.arange(15), groups=np.arange(15),
                reps={k: np.arange(30).reshape((15, 2)) for k in names})

    def record(fold):
        order = np.roll(np.arange(15), 3 * fold)
        return inputs.record('logd', data, order[:12], order[12:],
                             fold=fold, n=5, seed=42, suffix=None)

    monkeypatch.setattr(distance_config, '_current', 'cosine')
    inputs.begin(run.root, record(0))
    _, saved = inputs._paths(cfg, 'logd', search, 0)
    original = saved.read_bytes()
    monkeypatch.setattr(distance_config, '_current', 'manhattan')
    assert inputs.resume_hold(cfg, 'logd', search, 0)
    for fold in (0, 1):
        with pytest.raises(ValueError, match='distance_metric'):
            inputs.begin(run.root, record(fold))
    assert saved.read_bytes() == original
    assert not inputs._paths(cfg, 'logd', search, 1)[1].exists()


@pytest.mark.parametrize('problem', ['missing', 'linked', 'header', 'small_grid', 'wrong_view',
                                     'inner_splits_sha256', 'bad_inner_hash',
                                     'view_order', 'distance_metric', 'repeated_view',
                                     'missing_hash', 'pruning_only', 'wrong_task'])
def test_unknown_partial_does_not_consume_an_attempt(problem, run):
    name = 'logd'
    cfg = run.settings()
    db = write_scores(run.root, name, 'pruned', 0)
    _, path = inputs._paths(cfg, name, 'pruned', 0)
    saved = json.loads(path.read_text())
    if problem in ('missing', 'pruning_only'):
        path.unlink()
        if problem == 'pruning_only':
            db.rename(db.with_suffix('.original'))
            out = db.parent.parent / 'searches'
            out.mkdir(exist_ok=True)
            (out / (db.stem + '__general.pruning.json')).write_text('{}')
    elif problem == 'linked':
        path.symlink_to(path.rename(path.with_suffix('.linked')))
    else:
        if problem == 'header':
            saved = {k: saved[k] for k in ('task', 'fold', 'n_outer_folds', 'seed',
                                              'space', 'pruning', 'excluded')}
        if problem == 'small_grid':
            saved['general']['budgets'].pop()
        if problem == 'wrong_view':
            saved['widths']['extra'] = 1
        if problem == 'missing_hash':
            del saved['train_sha256']
        if problem in ('view_order', 'distance_metric', 'inner_splits_sha256'):
            saved.pop(problem, None)
        if problem == 'bad_inner_hash':
            saved['inner_splits_sha256'] = 'invalid'
        if problem == 'repeated_view':
            saved['view_order'][1] = saved['view_order'][0]
        if problem == 'wrong_task':
            saved['task'] = 'caco2'
        path.write_text(json.dumps(saved))
    row = run.row(name)
    step = run.stage_of(row, 'search_pruned')
    assert run.unit_hold_reason(row, step, 'search_f0')
    assert run.runnable_units(row, step, only_unit='search_f0') == []
    assert 'search_f1' in run.runnable_units(row, step)
    assert step['units']['search_f0']['attempts'] == 0


@pytest.mark.parametrize('kind', ['baselines', 'fold_scores', 'folds'])
def test_earlier_scores_without_search_input_prevent_new_fit(run, monkeypatch, kind):
    cfg = run.settings()
    for key, value in ledger.settings_env(cfg, 'pruned').items():
        monkeypatch.setenv(key, value)
    db, path = inputs._paths(cfg, 'logd', 'pruned', 0)
    assert not db.exists() and not path.exists()
    assert inputs.resume_hold(cfg, 'logd', 'pruned', 0) is None
    suffix = {'baselines': '__mhg_gnn__svm__rmse__5f_42.pkl',
              'folds': '__5f_42_grouped.pkl',
              'fold_scores': '/alloc__f0__svm__test.pkl'}[kind]
    old = db.parent.parent / kind / (db.stem + suffix)
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_bytes(b'unverified')
    assert inputs.resume_hold(cfg, 'logd', 'pruned', 0)
    assert inputs.resume_hold(cfg, 'logd', 'pruned', 1) is None
    assert inputs.resume_hold(cfg, 'logd', 'fast', 0) is None
    row = run.row('logd')
    step = run.stage_of(row, 'search_pruned')
    assert run.runnable_units(row, step, only_unit='search_f0') == []
    assert step['units']['search_f0']['attempts'] == 0
    data = dict(labels=np.arange(15), groups=np.arange(15),
                reps={k: np.ones((15, 2)) for k in full._representations('logd')})
    details = inputs.record('logd', data, np.arange(12), np.arange(12, 15), fold=0, n=5, seed=42, suffix=None)
    with pytest.raises(ValueError, match='Unverified earlier search'):
        inputs.begin(run.root, details)
    assert not path.exists() and old.read_bytes() == b'unverified'


@pytest.mark.parametrize('search,method', [
    ('pruned', 'none'), ('fast', 'none'), ('reps_excluded', 'none'),
    ('pruned', 'capped'), ('pruned', 'uncapped'), ('fast', 'uncapped')])
def test_worker_checks_other_outer_folds_before_writing_any_input(run, monkeypatch, search, method):
    from importlib import import_module
    from experiments.noise import noise_helpers
    from experiments.orchestrate import search_unit
    from experiments.papers import main_augmentation as aug

    engine = import_module('kirby.find_best_hybrid')
    cfg = run.settings()
    task = 'logd'
    if method != 'none':
        cfg['searches']['pruned'][aug.FIELD] = list(aug.METHODS)
        if search == 'fast':
            cfg['searches']['fast'][aug.FIELD] = ['uncapped']
        (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    donors = {k: np.arange(120).reshape(60, 2) for k in aug.donors(task)}
    labels = np.arange(60)
    groups = np.repeat(np.arange(30), 2)
    views = {k: np.arange(120).reshape(60, 2) for k in full._representations(task)}
    folds = engine.nested_cv_outer_folds(views, labels, groups, 5, 42, 'regression')
    # Both assignments keep each group intact. Using the first fold from one
    # and the other four from the second would repeat one group and miss one.
    first, second = folds[0][1], folds[1][1]
    order = np.arange(len(labels))
    left = np.flatnonzero(groups == groups[first[0]])
    right = np.flatnonzero(groups == groups[second[0]])
    order[left], order[right] = right, left
    changed = [(np.sort(order[tr]), np.sort(order[te])) for tr, te in folds]
    assert np.intersect1d(first, changed[1][1]).size == 2
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run.root))

    class BeforeFit(Exception):
        pass

    def stop(*args, **kwargs):
        raise BeforeFit()

    def start(mode, fold, assignment):
        chosen = 'none' if fold == 0 else method
        excluded = cfg['searches'][mode].get('reps_excluded', [])
        reps = {k: v for k, v in views.items() if k not in excluded}
        data = dict(labels=labels, groups=groups, reps=reps, task_type='regression', augmentations=donors)
        with monkeypatch.context() as patch:
            for key, value in ledger.settings_env(cfg, mode).items():
                patch.setenv(key, value)
            patch.setenv(aug.VARIABLE, chosen)
            patch.setenv('KIRBY_CACHE_DIR', str(aug.cache(cfg, mode, chosen)))
            patch.setattr(aug, 'run', stop)
            patch.setattr(noise_helpers, 'load_noise_data', lambda name: (data, list(reps)))
            patch.setattr(engine, 'nested_cv_outer_folds', lambda *a, **kw: assignment)
            patch.setattr(_shared, 'fold_neighbour_space_recipes', stop)
            search_unit.main([task, '--fold', str(fold)])

    with pytest.raises(BeforeFit):
        start('pruned', 0, folds)
    _, saved = inputs._paths(cfg, task, 'pruned', 0)
    original = saved.read_bytes()
    _, candidate = inputs._paths(cfg, task, search, 1, method)
    with pytest.raises(ValueError, match='pruned fold 0 used different training'):
        start(search, 1, changed)
    assert not candidate.exists()
    assert saved.read_bytes() == original
    with pytest.raises(BeforeFit):
        start(search, 1, folds)
    saved_second = candidate.read_bytes()
    with pytest.raises(BeforeFit):
        start(search, 1, folds)
    assert saved.read_bytes() == original and candidate.read_bytes() == saved_second


def test_retry_compares_other_folds_even_when_requested_fold_matches(run, monkeypatch):
    cfg = run.settings()
    for key, value in ledger.settings_env(cfg, 'pruned').items():
        monkeypatch.setenv(key, value)
    data = dict(labels=np.arange(15), groups=np.arange(15),
                reps={k: np.arange(30).reshape((15, 2)) for k in full._representations('logd')})
    folds = [(order[:12], order[12:]) for order in (np.roll(np.arange(15), 3 * i) for i in range(5))]
    subset = [inputs.record('logd', data, *folds[i], fold=i, n=5, seed=42, suffix=None) for i in (0, 1)]
    for details in subset:
        inputs.begin(run.root, details, outer_folds=folds)
    with pytest.raises(ValueError, match='number of outer folds'):
        inputs.begin(run.root, subset[1], outer_folds=folds[:2])
    reordered = [folds[2], folds[1], folds[0], *folds[3:]]
    for i in (0, 1):
        with pytest.raises(ValueError, match='pruned fold 0 used different training'):
            inputs.begin(run.root, subset[i], outer_folds=reordered)
    assert inputs.begin(run.root, subset[1], outer_folds=folds) == cfg


@pytest.mark.parametrize('change,reason', [
    ('folds', 'fold 0 used different training'),
    ('labels', 'labels_sha256'),
    ('groups', 'groups_sha256'),
    ('features', 'views_sha256'),
    ('order', 'view_order'),
    ('link', 'Linked comparison path'),
])
def test_pretraining_checks_sibling_folds_before_fitting(run, monkeypatch, change, reason):
    from importlib import import_module
    from experiments.noise import noise_helpers
    from experiments.papers import pretraining_searches as comparisons

    cfg = run.settings()
    cfg['open'][plan.PRETRAINING_COMPARISON] = True
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    engine = import_module('kirby.find_best_hybrid')
    task = 'logd'
    labels = np.arange(60)
    groups = np.repeat(np.arange(30), 2)
    reps = {k: np.arange(120).reshape(60, 2) for k in full._representations(task)
            if k not in plan.REPS_EXCLUDED_REPS}
    folds = engine.nested_cv_outer_folds(reps, labels, groups, 5, 42, 'regression')

    class BeforeFit(Exception):
        pass

    def stop(*args, **kwargs):
        raise BeforeFit()

    def start(fold, different=False):
        views = {k: v.copy() for k, v in reps.items()}
        data = dict(labels=labels.copy(), groups=groups.copy(), reps=views, task_type='regression')
        assignment = folds
        if different:
            if change == 'folds':
                # Using the second assignment for fold 1 would repeat all of fold 0.
                assignment = [folds[1], folds[0], *folds[2:]]
            elif change in ('labels', 'groups'):
                data[change][0] += 100
            elif change == 'features':
                views[next(iter(views))][0, 0] += 10
            elif change == 'order':
                data['reps'] = dict(reversed(list(views.items())))
        unit = plan.SEARCH_UNIT.format(fold=fold)
        for key, value in comparisons.environment(run.root, cfg, task, unit).items():
            monkeypatch.setenv(key, value)
        monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda name: (data, list(data['reps'])))
        monkeypatch.setattr(engine, 'nested_cv_outer_folds', lambda *a, **kw: assignment)
        monkeypatch.setattr(_shared, 'search_on_fold', stop)
        monkeypatch.setattr(sys, 'argv', ['check', '--run', str(run.root), '--dataset', task, '--unit', unit])
        comparisons.main()

    with pytest.raises(BeforeFit):
        start(0)
    prior, _, _ = comparisons._location(run.root, task, 'search_f0')
    next_fold, _, _ = comparisons._location(run.root, task, 'search_f1')
    saved, candidate = prior / 'inputs.json', next_fold / 'inputs.json'
    original = saved.read_bytes()
    if change == 'link':
        saved.rename(prior / 'saved.json')
        saved.symlink_to(prior / 'saved.json')
    with pytest.raises(ValueError, match=reason):
        start(1, different=True)
    assert not candidate.exists() and saved.read_bytes() == original
    if change == 'link':
        return
    with pytest.raises(BeforeFit):
        start(1)
    earlier = candidate.read_bytes()
    with pytest.raises(BeforeFit):
        start(1)
    assert candidate.read_bytes() == earlier and saved.read_bytes() == original


def test_same_number_of_inner_folds_cannot_hide_changed_membership(run, monkeypatch):
    from sklearn.model_selection import GroupKFold

    cfg = run.settings()
    for key, value in ledger.settings_env(cfg, 'pruned').items():
        monkeypatch.setenv(key, value)
    data = dict(labels=np.arange(15), groups=np.arange(15),
                reps={k: np.ones((15, 2)) for k in full._representations('logd')})

    def record():
        return inputs.record('logd', data, np.arange(12), np.arange(12, 15), fold=0, n=5, seed=42, suffix=None)

    initial = record()
    inputs.begin(run.root, initial)
    _, marker = inputs._paths(cfg, 'logd', 'pruned', 0)
    before = marker.read_bytes()
    original = GroupKFold.split

    def changed(splitter, X, y=None, groups=None):
        # Swap two groups between folds and preserve the outer training set.
        order = np.arange(len(y))
        order[:2] = (1, 0)
        for train, test in original(splitter, X, y, groups):
            yield np.sort(order[train]), np.sort(order[test])

    monkeypatch.setattr(GroupKFold, 'split', changed)
    different = record()
    assert [k for k in initial if different[k] != initial[k]] == ['inner_splits_sha256']
    with pytest.raises(ValueError, match='inner_splits_sha256'):
        inputs.begin(run.root, different)
    assert before == marker.read_bytes()


@pytest.mark.parametrize('task,n_groups', [('logd', 9), ('tz_her2_binary', 9), ('tz_her2_binary', 4)])
def test_inner_split_hash_uses_training_order_and_registered_task_type(task, n_groups):
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    # The clean reader passes labels and groups without a task type.
    labels = np.arange(80) % 2
    groups = np.arange(80) % n_groups
    view = np.arange(160).reshape(80, 2)
    data = dict(labels=labels, groups=groups, reps={'view': view})
    train = np.arange(65)[::-1]
    check = pytest.warns(UserWarning, match='unique groups') if n_groups < 5 else nullcontext()
    with check:
        marker = inputs.record(task, data, train, np.arange(65, 80), fold=0, n=5, seed=42, suffix=None)
    splitter = (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
                if task == 'tz_her2_binary' and n_groups >= 5 else GroupKFold(n_splits=min(5, n_groups)))
    splits = [[inputs.digest(tr), inputs.digest(va)]
              for tr, va in splitter.split(view[train], labels[train], groups[train])]
    assert marker['inner_folds'] == len(splits)
    assert marker['inner_splits_sha256'] == hashlib.sha256(json.dumps(splits).encode()).hexdigest()


def _complete_initial_searches(run):
    with run.locked():
        step = run.stage_of(run.row('logd'), 'search_pruned')
        for fold, unit in enumerate(step['units'].values()):
            write_scores(run.root, 'logd', 'pruned', fold, labels_hash=fold + 1, winners=True)
            unit['status'] = 'ok'
        run.close_stage_if_done('logd', step)
        # Isolate the input checks from the wait for unpruned comparisons.
        comparisons = run.stage_of(run.row('logd'), plan.FULL_CHECK_STEP)
        for unit in comparisons['units'].values():
            unit['status'] = 'ok'
        run.close_stage_if_done('logd', comparisons)


def test_ordinary_and_additional_searches_hold_on_changed_source_after_warm_read(run):
    _complete_initial_searches(run)
    row = run.row('logd')
    step = run.stage_of(row, 'paper2')
    assert 'c02' in run.runnable_units(row, step)
    _, env, _ = worker.prepared_command('logd', row, 'paper2', 'c02', run.root)
    assert env['KIRBY_PAPERS_CLEAN_READ'] == '1' and extra.REDUCED not in env
    assert set(run.reduced_search_ids('logd')) == {'logd'}
    _, path = inputs._paths(run.settings(), 'logd', 'pruned', 3)
    data = json.loads(path.read_text())
    data['groups_sha256'] = '1' * 64
    path.write_text(json.dumps(data))
    # Only the stored search record changed. These two experiments fit directly
    # on the training views and must remain independent of the search.
    assert set(run.runnable_units(row, step)) == {'c01', 'c04'}
    for key in ('c01', 'c04'):
        _, env, _ = worker.prepared_command('logd', row, 'paper2', key, run.root)
        assert extra.REDUCED not in env and extra.EXTRA not in env
    for key in ('c02', 'c06', 'c23'):
        assert 'different inputs' in run.unit_hold_reason(row, step, key)
        with pytest.raises(ValueError, match='different inputs'):
            worker.prepared_command('logd', row, 'paper2', key, run.root)
        assert step['units'][key]['attempts'] == 0


def test_mixed_reduced_inputs_survive_exception_and_reject_unrelated_scores(run, monkeypatch):
    _complete_initial_searches(run)
    row = run.row('logd')
    _, env, _ = worker.prepared_command('logd', row, 'paper2', 'c06', run.root)
    for key in ('KIRBY_PAPERS_RUN', 'KIRBY_SEARCH_PRUNING', extra.EXTRA):
        monkeypatch.setenv(key, env[key])
    ids = run.reduced_search_ids('logd')
    data = dict(labels=np.arange(12))
    saved = _shared.input_fingerprint(data)
    assert saved['reduced_search_ids'] == ids
    with pytest.raises(RuntimeError):
        with extra.reduced():
            assert extra.dispatched_ids() == ids
            assert os.environ['KIRBY_SEARCH_PRUNING'] == 'none'
            raise RuntimeError('stop')
    assert extra.REDUCED not in os.environ and os.environ['KIRBY_SEARCH_PRUNING'] == 'calibrated'
    assert _shared.fingerprint_mismatch(saved, _shared.input_fingerprint(data)) is None
    for changed in ({'logd': 'old'}, {}, None):
        previous = dict(saved, reduced_search_ids=changed)
        assert 'reduced' in _shared.fingerprint_mismatch(previous, saved)
    monkeypatch.delenv(extra.EXTRA)
    assert extra.dispatched_ids() is None
    assert 'reduced' in _shared.fingerprint_mismatch(saved, _shared.input_fingerprint(data))
    for wrong in ({}, {'datasets': ['logd'], 'records': {'caco2': 'other'}}):
        monkeypatch.setenv(extra.REDUCED, json.dumps(wrong))
        with pytest.raises(ValueError, match='verified'):
            _shared.input_fingerprint(data)
