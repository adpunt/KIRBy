"""N43 must reject incompatible Fast and Reduced settings before fitting."""
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores
from experiments.papers import (additional_search, ledger, main_augmentation as aug,
                                plan, verify_reduced, worker)


UNIT = 'n43__gaussian'


def _pruned_folds(root, task):
    settings = ledger.default_settings(root / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings['open']['paper3'] = True
    settings['searches']['pruned'][aug.FIELD] = list(aug.METHODS)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    row = plan.build_row(task, settings=settings)
    units = verify_reduced._units(row, 'search_pruned')
    for fold in range(5):
        for method in aug.methods(settings, task):
            write_scores(root, task, 'pruned', fold, method=method, labels_hash=fold + 1,
                         winners=True)
            units[aug.key(fold, method)]['status'] = 'ok'
    (root / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows={task: row})))

    # The standard grid keeps every winner, even without Fast's importance method.
    request = ledger.reduction_request(settings, row, paper3=True)
    record = verify_reduced._check_scores(root, settings, task, request)
    verify_reduced._apply(task, request, record)
    assert set(record['lists']['importance_methods']) == {'deeplift', 'treeshap'}
    for step in ('paper3', plan.NOISE_REST_STEP):
        assert UNIT in verify_reduced._units(row, step)
        assert additional_search.mode(step, UNIT, task) == additional_search.REDUCED
    return row


def _trial(root, task, monkeypatch):
    for key in tuple(os.environ):
        if key.startswith('KIRBY_'):
            monkeypatch.delenv(key)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'src/noise_inject'))
    row = _pruned_folds(root, task)
    search = Mock(side_effect=RuntimeError('stop before fitting'))
    monkeypatch.setattr(import_module('kirby.find_best_hybrid'), 'find_best_hybrid', search)
    memo = {}
    x = np.arange(40)
    data = dict(dataset_name=task, domain='antibody', task_type='regression',
                labels=x.astype(float), groups=x // 2, reps={'synthetic': (x % 7)[:, None]})

    def forbidden(*args, **kwargs):
        pytest.fail('N43 started another search or fit before resolving the DNN settings')

    def attempt():
        _, env, output = worker.prepared_command(task, row, 'paper3', UNIT, root)
        assert env['KIRBY_SEARCH_SPACE'] == 'full'
        assert env['KIRBY_NOISE_ONLY_FOLDS'] == '0'
        assert additional_search.REDUCED in env and additional_search.EXTRA not in env
        with monkeypatch.context() as dispatch:
            for key, value in env.items():
                if key.startswith('KIRBY_'):
                    dispatch.setenv(key, value)
            from experiments._shared import decided_config
            from experiments.noise import n43_noise_aware_training as n43

            dispatch.setattr(n43.n09, '_DNN_ENTRY_MEMO', memo)
            dispatch.setattr(n43.n09._BaselineDNN, 'fit', forbidden)
            dispatch.setattr(n43.n09, '_run_baseline', forbidden)
            dispatch.setattr(n43, 'pass_configurations', forbidden)
            dispatch.setattr(n43, 'run_unit', forbidden)
            config = decided_config({'n_splits': 5}, task)
            n43.run(data, config, output, task, noise_condition='gaussian')

    return attempt, search, memo


@pytest.mark.parametrize('task', ['abagym_Ang2', 'flab_binding_koenig'])
def test_extra_dnn_rejects_empty_importance_methods_before_any_fit(tmp_path, monkeypatch, task):
    attempt, search, memo = _trial(tmp_path, task, monkeypatch)
    reason = rf"{task}: no retained importance_methods in \['lightgbm_gain'\]"
    for _ in range(2):
        with pytest.raises(ValueError, match=reason):
            attempt()
        search.assert_not_called()
        assert not memo
        result = plan.result_file(tmp_path, 'paper3', task, UNIT)
        assert not result.exists()
        assert not list(result.parent.glob('*.units.jsonl'))
        assert not any(p.stat().st_size for p in result.parent.glob('*.rows.jsonl'))


def test_registered_dnn_can_use_reduced_methods_without_fast(tmp_path, monkeypatch):
    attempt, search, _ = _trial(tmp_path, 'flab_expression_koenig', monkeypatch)
    with pytest.raises(ValueError, match='stop before fitting'):
        attempt()
    search.assert_called_once()
    grid = search.call_args.kwargs
    assert list(grid['models']) == ['dnn']
    assert set(grid['importance_methods']) == {'deeplift', 'treeshap'}
    assert len(grid['budgets']) == 8

def test_reject_only_incompatible_n43_before_either_attempt(tmp_path, monkeypatch):
    from experiments.papers import n43_search

    task = 'abagym_Ang2'
    row = _pruned_folds(tmp_path, task)
    current = ledger.PapersLedger(tmp_path)
    current.load()
    current.worker_device = 'cpu'
    current.settings()
    # The lease on a task precedes the check. No calculation has started.
    assert worker.ready_for_worker(current, task, 'paper3')
    problem = current.n43_checks[task][1]
    assert 'no retained importance_methods' in problem and task in problem
    assert not list((tmp_path / 'cache_pruned').glob('reduced_search/**/*.json'))
    for step in ('paper3', plan.NOISE_REST_STEP):
        part = current.stage_of(current.row(task), step)
        assert current.unit_hold_reason(current.row(task), part, UNIT) == problem
        before = dict(part['units'][UNIT])
        assert not current.start_unit(task, step, UNIT, 'worker', 'host')
        assert part['units'][UNIT] == before
        assert not n43_search.required(task, step, UNIT.replace('n43', 'n44'))
        assert current.unit_hold_reason(current.row(task), part, UNIT.replace('n43', 'n44')) != problem
    assert current.row(task) == row

    # An unreadable model choice does not prevent checking the other experiments.
    from experiments import decided_grid
    with monkeypatch.context() as missing:
        def undecided(*args):
            raise decided_grid.UndecidedSearch('missing approved models')
        missing.setattr(decided_grid, 'decided_models', undecided)
        assert 'missing approved models' in n43_search.prepare(current, current.row(task))
        assert not current.start_unit(task, 'paper3', UNIT, 'worker', 'host')
        assert current.row(task) == row

    # A matching later list must be checked again. No scores are needed if a fold is missing.
    current.stage_of(current.row(task), 'search_pruned')['units']['search_f1']['status'] = 'pending'
    from experiments import reduction_record
    monkeypatch.setattr(reduction_record, 'reduced_record', lambda *a, **k: pytest.fail('read incomplete folds'))
    assert n43_search.prepare(current, current.row(task)) is None
    assert task not in current.n43_checks


def test_fast_restrictions_use_worker_search_space_and_budget(monkeypatch):
    from experiments import decided_grid
    from experiments.papers import n43_search

    task = 'flab_binding_koenig'
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    expected, _ = decided_grid.fast_model_search_kwargs(task, 'dnn')
    full = decided_grid.full_space_lists(use_environment=False)
    lists = {axis: list(full[axis]) for axis in
             ('allocation_methods', 'internal_evaluators', 'importance_methods', 'rep_counts')}
    record = dict(dataset=task, grid=full, lists=lists)
    monkeypatch.delenv('KIRBY_SEARCH_SPACE')
    assert n43_search.check(task, record) == expected
    assert len(expected['budgets']) == 8
    # An empty intersection on another axis must also fail.
    lists['allocation_methods'] = [x for x in lists['allocation_methods']
                                   if x not in expected['allocation_methods']]
    assert lists['allocation_methods']
    with pytest.raises(ValueError, match='no retained allocation_methods'):
        n43_search.check(task, record)
