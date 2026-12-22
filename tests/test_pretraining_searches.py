"""One outer fold supplies the scores for both pretraining comparisons."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import _shared, reduction_record
from experiments.papers import ledger, plan, worker, pretraining_searches as searches
from experiments.papers import full_budget as fb
from test_reduced_search import store


def test_other_folds_cannot_select_settings(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    store(tmp_path, 0)
    first = reduction_record.pretraining_fold_record(tmp_path, 'logd', 0)
    assert first['lists']['importance_methods'] == ['deeplift']
    store(tmp_path, 1)
    assert reduction_record.pretraining_fold_record(tmp_path, 'logd', 1)['lists']['importance_methods'] == ['treeshap']
    assert first == reduction_record.pretraining_fold_record(tmp_path, 'logd', 0)
    with pytest.raises(FileNotFoundError):
        reduction_record.pretraining_fold_record(tmp_path, 'logd', 2)


def test_fold_comparisons(tmp_path, monkeypatch):
    task, unit = 'logd', 'search_f1'
    settings = ledger.default_settings(tmp_path / 'cache', None)
    (tmp_path / 'cache' / 'rep_cache').mkdir(parents=True)
    step = plan.PRETRAINING_COMPARISON
    row = plan.build_row(task, settings=settings)
    assert set(next(s for s in row['stages'] if s['name'] == step)['units']) == {
        f'search_f{i}' for i in range(5)}
    with pytest.raises(ValueError, match='closed'):
        searches.environment(tmp_path, settings, task, unit)
    settings['open'][step] = True
    monkeypatch.setattr(worker, 'read_settings', lambda root: settings)
    monkeypatch.setattr(ledger, 'read_settings', lambda root: settings)
    argv, env, _ = worker.command_for(task, row, step, unit, tmp_path)
    for k, v in env.items():
        if k.startswith('KIRBY_'):
            monkeypatch.setenv(k, v)
    monkeypatch.setattr('sys.argv', argv[2:])
    names = ['a','b','c']
    monkeypatch.setattr(fb.audit, '_representations', lambda task: names + list(plan.REPS_EXCLUDED_REPS))
    data = dict(labels=np.arange(6), groups=np.arange(6), task_type='regression',
                reps={k: np.ones((6, 8)) for k in names})
    def inputs(task, fold, n):
        record = fb.search_inputs.record(task, data, np.arange(5), np.arange(5, 6),
                                         fold=fold, n=n, seed=42, suffix=None)
        return data, np.arange(5), record
    monkeypatch.setattr(fb, 'fold_inputs', inputs)
    calls = []
    def search(*args, **kw):
        assert list(kw['train_idx']) == list(range(5))
        assert kw['fold_i'] == 1 and set(args[0]) == set(names)
        cache = Path(os.environ['KIRBY_CACHE_DIR'])
        calls.append(cache)
        record = inputs(task, 1, 5)[2]
        grid = dict(record['general'])
        if 'models' in kw:
            assert record['pruning'] is None
            grid.update(kw['fixed_grid'] or dict(models=kw['models'], budgets=kw['budgets']))
        else:
            assert record['pruning'] == 'calibrated'
        entries = []
        for model in grid['models']:
            for a,b,i,e,c in fb.saved_search._order(grid, record['widths'], model):
                if record['pruning'] and (a != 'power_2' or i != 'deeplift' or c != 2):
                    continue
                score = .25 if b == 50 else .5
                entries.append(dict(fb.audit._constants(task), model=model, budget=b,
                    allocation_method=a, importance_method=i, internal_evaluator=e,
                    rep_count=c, tier='general', objective='predictive',
                    labels_hash=record['labels_hash'], groups_hash=record['groups_hash'],
                    metric='rmse', ranking_metric='rmse', score_mean=score, score_std=0.,
                    fold_scores=[score] * 5, rep_pool=repr(tuple(sorted(record['widths'].items()))),
                    blueprint={'test': True}))
        with fb.result_cache.ResultCache(fb.source_path(cache, task, 5, 1).stem, cache_dir=cache) as db:
            db.upsert_rows(entries)
        class Output(dict):
            failures = []
        return Output(none=SimpleNamespace(config_failures=[]))
    monkeypatch.setattr(_shared, 'search_on_fold', search)
    searches.main()
    report = json.loads(plan.result_file(tmp_path, step, task, unit).read_text())
    for model in ('dnn', 'svm'):
        assert report['full'][model]['grid']['budgets'] == [50]
        assert len(report['reduced'][model]['grid']['budgets']) == 8
    for k, v in env.items():
        if k.startswith('KIRBY_'):
            monkeypatch.setenv(k, v)
    searches.main()
    assert len(calls) == len(set(calls)) == 5
    report['reduction']['lists']['importance_methods'] = []
    with pytest.raises(ValueError, match='differs'):
        searches.validate(tmp_path, settings, task, unit, report)


def test_isolated_comparison_uses_own_ledger(tmp_path, monkeypatch):
    source, dest = tmp_path / 'production', tmp_path / 'isolated'
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'current')
    original = ledger.PapersLedger(source)
    settings = ledger.default_settings(source / 'cache', None)
    original.init(plan.build_rows(['logd']), settings, pointer=False)
    before = original.path.read_bytes(), (source / ledger.SETTINGS_NAME).read_bytes()
    step = plan.PRETRAINING_COMPARISON
    ledger.main(['worker-smoke', '--source', str(source), '--run', str(dest),
                 '--datasets', 'logd', '--check-searches', step])
    current = ledger.PapersLedger(dest)
    current.load()
    st = current.settings()
    assert st['worker_smoke'] and [k for k, v in st['open'].items() if v] == [step]
    row = current.row('logd')
    assert len(current.stage_of(row, step)['units']) == 5
    assert 'back of the queue' in current.hold_reason(row, current.stage_of(row, step))
    current.stage_of(row, 'reps')['status'] = 'done'
    monkeypatch.setattr('experiments.papers.representation_cache.check_complete', lambda *a: None)
    assert not current.hold_reason(row, current.stage_of(row, step))
    cmd, env, _ = worker.command_for('logd', row, step, 'search_f0', dest)
    assert Path(cmd[2]).name == 'pretraining_searches.py'
    assert Path(env['KIRBY_CACHE_DIR']).is_relative_to(dest)
    assert before == (original.path.read_bytes(), (source / ledger.SETTINGS_NAME).read_bytes())
