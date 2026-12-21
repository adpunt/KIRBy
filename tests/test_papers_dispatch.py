"""Small synthetic ledgers. No data, fit, worker process or scheduler calls."""
from copy import deepcopy
import json
from unittest.mock import Mock

import pytest

from experiments.papers import ledger, model_sweep, plan, representation_cache, worker
from test_papers_model_sweep import settings  # noqa: F401


def save_settings(root, options):
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(options))


@pytest.mark.parametrize('step,key', [('paper2', 'c01'), ('paper3', 's01'),
                                       (plan.NOISE_REST_STEP, 'n43__gaussian')])
@pytest.mark.parametrize('smoke', [None, 'false', 1])
def test_fast_is_a_comparison_only_in_production(tmp_path, step, key, smoke):
    options = ledger.default_settings(tmp_path / 'cache', None)
    options.update(experiments_search='fast', worker_smoke=smoke)
    options['open'].update(search_fast=True, paper2=True, paper3=True)
    save_settings(tmp_path, options)
    row = plan.build_row('logd', n_folds=5)
    current = ledger.PapersLedger(tmp_path)
    current.state = dict(rows={'logd': row})
    reason = current.hold_reason(row, current.stage_of(row, step))
    assert 'experiments_search=pruned' in reason
    with pytest.raises(ValueError, match='experiments_search=pruned'):
        worker.command_for('logd', row, step, key, tmp_path)
    _, env, _ = worker.command_for('logd', row, 'search_fast', 'search_f0', tmp_path)
    assert env['KIRBY_SEARCH_SPACE'] == 'fast'
    assert not env.get('KIRBY_PAPERS_CLEAN_READ')


@pytest.mark.parametrize('value', [False, 'false', 'true', 1])
def test_model_sweep_rechecks_boolean_after_claim(settings, tmp_path, value):
    options = ledger.default_settings(tmp_path / 'cache', None)
    options.update(settings)
    options['open'][model_sweep.STEP] = True
    options[model_sweep.STEP]['example'].update(priority=3, mem='small')
    save_settings(tmp_path, options)
    name, row = next(iter(plan.sweep_rows(options)))
    unit = next(iter(row['stages'][0]['units']))
    worker.command_for(name, row, model_sweep.STEP, unit, tmp_path, verify_only=True)
    options['open'][model_sweep.STEP] = value
    save_settings(tmp_path, options)
    with pytest.raises(ValueError, match='sweep'):
        worker.command_for(name, row, model_sweep.STEP, unit, tmp_path)
    assert not model_sweep.result_file(tmp_path, 'example', unit).parent.exists()


def test_report_checks_the_front_once_and_never_rechecks_finished_steps(monkeypatch, tmp_path):
    current = ledger.PapersLedger(tmp_path)
    options = ledger.default_settings(tmp_path / 'cache', None)
    options.update(experiments_search='pruned')
    options['open'].update(search_pruned=True, search_fast=True, full_check=True,
                           paper2=True, paper3=True, model_sweep='false',
                           search_reps_excluded=True, pretraining=True)
    save_settings(tmp_path, options)
    rows = {name: plan.build_row(name, n_folds=5) for name in ('logd', 'caco2')}
    for row in rows.values():
        for step in row['stages']:
            if step['name'] not in plan.BACK_OF_QUEUE and step['units']:
                step['status'] = 'done'
                for unit in step['units'].values():
                    unit.update(status='ok', rc=0)
    current.state = dict(run='test', root=str(tmp_path), created='test', rows=rows)
    before = deepcopy(current.state)
    checked = []
    monkeypatch.setattr(ledger, '_search_reps', lambda *a, **kw: None)
    monkeypatch.setattr(representation_cache, 'build_order', lambda *a: None)
    monkeypatch.setattr(representation_cache, 'check_complete',
                        lambda cache, task, search: checked.append((task, search)))
    front = Mock(side_effect=[True, False, True])
    current.front_of_queue_left = front
    first = ledger.render_md(current.state, current)
    assert front.call_count == 1 and 'back of the queue' in first
    assert 'model_sweep' not in next(line for line in first.splitlines() if 'Open steps' in line)
    assert sorted(checked) == [(task, ledger.search_cache(options, 'reps_excluded'))
                               for task in ('caco2', 'logd')]
    later = ledger.render_md(current.state, current)
    assert front.call_count == 2 and 'back of the queue' not in later
    assert current.front_of_queue_left() is True and front.call_count == 3
    assert current.state == before
