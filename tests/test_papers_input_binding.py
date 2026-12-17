"""A test worker must prove a partial or completed search before reusing work."""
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
    current.settings()
    with current.locked():
        reps = current.stage_of(current.row('logd'), 'reps')
        reps['units']['reps']['status'] = 'ok'
        current.close_stage_if_done('logd', reps)
    return current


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
    data['reps'][sorted(names)[0]][0, 0] += 1
    with pytest.raises(ValueError, match='views_sha256'):
        inputs.begin(run.root, record())
    assert (path.read_bytes(), path.stat().st_mtime_ns) == original
    with pytest.raises(ValueError, match='Mismatched'):
        inputs.begin(run.root, dict(first, seed=99))


@pytest.mark.parametrize('problem', ['missing', 'linked', 'header', 'small_grid', 'wrong_view',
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
        if problem == 'wrong_task':
            saved['task'] = 'caco2'
        path.write_text(json.dumps(saved))
    row = run.row(name)
    step = run.stage_of(row, 'search_pruned')
    assert run.unit_hold_reason(row, step, 'search_f0')
    assert run.runnable_units(row, step, only_unit='search_f0') == []
    assert 'search_f1' in run.runnable_units(row, step)
    assert step['units']['search_f0']['attempts'] == 0


def _complete_pruned(run):
    with run.locked():
        step = run.stage_of(run.row('logd'), 'search_pruned')
        for fold, unit in enumerate(step['units'].values()):
            write_scores(run.root, 'logd', 'pruned', fold, labels_hash=fold + 1, winners=True)
            unit['status'] = 'ok'
        run.close_stage_if_done('logd', step)


def test_ordinary_and_additional_searches_hold_on_changed_source_after_warm_read(run):
    _complete_pruned(run)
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
    assert not run.runnable_units(row, step)
    for key in ('c02', 'c06', 'c23'):
        assert 'different inputs' in run.unit_hold_reason(row, step, key)
        with pytest.raises(ValueError, match='different inputs'):
            worker.prepared_command('logd', row, 'paper2', key, run.root)
        assert step['units'][key]['attempts'] == 0


def test_mixed_reduced_inputs_survive_exception_and_reject_unrelated_scores(run, monkeypatch):
    _complete_pruned(run)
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
