"""Synthetic ledger snapshots and score records. No searches or model fits."""
import json

import pytest

from experiments.papers import full_check, ledger, plan as P, search_report


@pytest.fixture
def sample(tmp_path, monkeypatch):
    settings = ledger.default_settings(tmp_path / 'cache', None)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    rows, calls = {}, []
    saved = {}
    for task, lower in [('logd', True), ('tz_her2_binary', False)]:
        key = P.FULL_CHECK_UNIT.format(model='dnn', fold=2)
        steps = [dict(name='search_pruned', units={
            'search_f2': dict(status='ok', seconds=1024.5), 'search_f3': dict(status='running')}),
            dict(name=P.FULL_CHECK_STEP, units={
                key: dict(status='ok'), 'full__rf__f2': dict(status='pending')}),
            dict(name=P.LEGACY_FULL_STEP, units={'search_f2': dict(status='ok')})]
        rows[task] = dict(kind='dataset', dataset=task, stages=steps)
        winner = dict(allocation_method='power_2', importance_method='deeplift',
                      internal_evaluator='rf', rep_count=None)
        budgets = {str(b): dict(score=.5 if b in (25, 500) else (.75 if lower else .25),
                                winners=[winner]) for b in (10, 25, 50, 100, 250, 500, 1000, 2000)}
        selected = dict(score=.5, top_budgets=[25, 500], budgets=budgets)
        source = dict(task=task, fold=2, metric='rmse' if lower else 'auc', lower_is_better=lower,
                      models=dict(dnn=selected, rf=selected), input_record={'fold': 2},
                      source_sha256='1' * 64)
        full = dict(score=.625, winners=[winner], seconds=12.25, configurations=100,
                    scores_sha256='2' * 64, db='test')
        saved[task] = source, full
        result = full_check._report(key, 'dnn', 2, 25, source, full, '2026-12-17T10:00:00')
        path = P.result_file(tmp_path, P.FULL_CHECK_STEP, task, key)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(result))
    (tmp_path / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows=rows)))

    def load(root, cfg, task, fold, *, verify=False):
        assert root == tmp_path and cfg == settings and fold == 2 and verify
        calls.append(('pruned', task))
        return saved[task][0]

    def inspect(task, fold, model, budget, source, cache):
        assert (fold, model, budget) == (2, 'dnn', 25)
        calls.append(('comparison', task))
        return saved[task][1]

    def bound(root, cfg, task, fold):
        assert root == tmp_path and cfg == settings and task in saved and fold == 2

    monkeypatch.setattr(search_report.pruned_winners, 'bound_inputs', bound)
    monkeypatch.setattr(search_report.pruned_winners, 'load', load)
    monkeypatch.setattr(full_check.full_budget, 'inspect_store', inspect)
    return rows, calls


def test_queue_groups_the_saved_errors_without_reading_logs(tmp_path, sample, capsys):
    from slurm_scripts import papers_tonight

    run = ledger.PapersLedger(tmp_path)
    run.load()
    run.settings()
    step = run.stage_of(run.row('logd'), 'search_pruned')
    message = '!! fold-0 eval FAILED [gp/power_2/deeplift/b=10/ev=dnn]: ValueError: No finite score'
    for k in (0, 1):
        step['units'][f'search_f{k}'] = dict(status='failed', attempts=1, error=(
            f'Traceback (most recent call last):\nFile "fold{k}.py"\n'
            f'{message}\nRuntimeError: search aborted'), log='missing.log')
    step['units']['search_f2']['error'] = 'old error after a successful retry'
    step['units']['search_f3']['error'] = 'old error on a running attempt'
    step['units']['search_f1__capped'] = dict(status='failed', attempts=2,
                                             error='Traceback (most recent call last):\nMemoryError: no memory')
    step['units']['search_f1__uncapped'] = dict(status='failed', attempts=1, rc=-9)
    before = json.dumps(run.state)
    papers_tonight._counts(run, [], [(run.row('logd'), step, 'search_f0')])
    out = capsys.readouterr().out
    assert 'Failed | logd | search_pruned' in out
    assert 'search_f0 (1 of 2 attempts, eligible for retry)' in out
    assert 'search_f1 (1 of 2 attempts, retry waiting)' in out
    assert 'search_f1__capped (2 of 2 attempts, no automatic retry)' in out
    assert 'search_f0, search_f1 | ' + message in out and out.count(message) == 1
    assert 'search_f1__capped | MemoryError: no memory' in out
    assert 'search_f1__uncapped | Exit code -9, no error saved' in out
    assert 'old error' not in out and 'Traceback' not in out
    assert json.dumps(run.state) == before


def test_single_task_reports_exact_ties_scores_times_and_warning(tmp_path, sample, capsys):
    _, calls = sample
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob('*')}
    assert search_report.run(tmp_path, 'logd') == 0
    out = capsys.readouterr().out
    assert 'Fold 2 | inner rmse, lower is better' in out
    assert 'Exact tie at 25, 500 features | selected 25 features' in out
    assert all(f'{b} features | ' in out for b in (10, 25, 50, 100, 250, 500, 1000, 2000))
    assert 'pruned 0.5 rmse | full 0.625 rmse | full gain -0.125 rmse' in out
    assert 'Shared winning blueprint yes' in out
    assert '1024.5 seconds' in out and '12.25 seconds' in out
    assert 'full score worse by 0.125 rmse' in out and 'Comparison pending' in out
    assert 'historical search_full 1 ok of 1 units' in out
    assert 'tz_her2_binary' not in out and calls.count(('comparison', 'logd')) == 1
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.rglob('*')}


def test_summary_keeps_tasks_separate(tmp_path, sample, capsys):
    assert search_report.run(tmp_path) == 0
    out = capsys.readouterr().out
    for task in sample[0]:
        assert f'{task} | verified pruned folds 1/2 | verified comparisons 1/2' in out
    assert 'features' not in out and 'full gain +' not in out
    assert search_report.run(tmp_path, 'tz_her2_binary') == 0
    assert 'full gain +0.125 auc' in capsys.readouterr().out


@pytest.mark.parametrize('missing', ['pruned', 'inputs', 'comparison', 'tampered'])
def test_missing_or_invalid_evidence_never_reports_full_score(tmp_path, sample, capsys, monkeypatch, missing):
    _, calls = sample
    path = P.result_file(tmp_path, P.FULL_CHECK_STEP, 'logd', 'full__dnn__f2')
    if missing in ('inputs', 'pruned'):
        def absent(*a, **kw):
            raise FileNotFoundError('no pruned evidence')
        method = 'load' if missing == 'pruned' else 'bound_inputs'
        monkeypatch.setattr(search_report.pruned_winners, method, absent)
    elif missing == 'comparison':
        path.rename(tmp_path / 'other.json')
    else:
        data = json.loads(path.read_text())
        data['full_score'] = .375
        path.write_text(json.dumps(data))
    assert search_report.run(tmp_path, 'logd') == 1
    out = capsys.readouterr().out
    assert 'Invalid evidence' in out and 'verified comparisons 0/2' in out
    assert 'full gain -' not in out and 'full gain +' not in out
    if missing in ('inputs', 'pruned'):
        assert not calls
        assert 'verified pruned folds 0/2' in out


def test_pending_and_historical_work_never_read(tmp_path, sample):
    rows, calls = sample
    for row in rows.values():
        for step in row['stages'][:2]:
            for unit in step['units'].values():
                unit['status'] = 'pending'
    (tmp_path / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows=rows)))
    assert search_report.run(tmp_path) == 0
    assert search_report.run(tmp_path, 'unknown') == 1
    assert not calls


def test_scores_before_all_methods_finish(tmp_path, sample, monkeypatch, capsys):
    from experiments.papers import main_augmentation as aug
    from slurm_scripts import papers_tonight

    run = ledger.PapersLedger(tmp_path)
    run.load()
    run.settings()
    # Original LogD has finished. One other condition is still running and one failed.
    units = run.stage_of(run.row('logd'), 'search_pruned')['units']
    units['search_f2__capped'] = {'status': 'failed'}
    units['search_f2__uncapped'] = {'status': 'running'}
    # Leave the two artificial tasks with different lists of requested methods.
    monkeypatch.setattr(aug, 'methods', lambda cfg, task:
                        ('none', 'capped', 'uncapped') if task == 'logd' else ('none',))
    saved = search_report.pruned_winners.load
    verified = []

    def load(root, cfg, task, fold, *, method, verify):
        assert method == 'none' and verify
        return saved(root, cfg, task, fold, verify=True)

    def verify(cfg, name, step, key):
        assert step == 'search_pruned' and key == 'search_f2'
        verified.append(name)

    monkeypatch.setattr(search_report.audit, 'verify_search_scores', verify)
    monkeypatch.setattr(search_report.pruned_winners, 'bound_inputs', lambda *a, **kw: None)
    monkeypatch.setattr(search_report.pruned_winners, 'load', load)
    papers_tonight._counts(run, [], [])
    assert search_report.completed_pruned(run) == 0
    out = capsys.readouterr().out
    assert 'Failed | logd | search_pruned | search_f2__capped' in out
    assert 'logd | fold 2 | original | rmse, lower is better | dnn 0.5 at 25, 500 features' in out
    assert 'tz_her2_binary | fold 2 | original | AUROC, higher is better' in out
    assert '1024.5 seconds' in out and 'Verified 2 of 2' in out and '1 outer fold with' in out
    assert sorted(verified) == ['logd', 'tz_her2_binary']
    verified.clear()
    assert search_report.completed_pruned(run, show_scores=False) == 0
    assert sorted(verified) == ['logd', 'tz_her2_binary']
    totals = capsys.readouterr().out
    assert 'Verified 2 of 2' in totals and '1 outer fold with' in totals
    assert 'Pruned original | 2 of 4 planned searches verified' in totals
    assert 'Pruned capped | 0 of 1 planned search verified' in totals
    assert 'Pruned uncapped | 0 of 1 planned search verified' in totals
    assert 'features' not in totals and 'seconds' not in totals
    units['search_f2']['status'] = 'running'

    def missing(*args):
        raise ValueError('missing kNN score')

    monkeypatch.setattr(search_report.audit, 'verify_search_scores', missing)
    assert search_report.completed_pruned(run) == 1
    out = capsys.readouterr().out
    assert 'missing kNN score' in out and 'features' not in out and 'Verified 0 of 1' in out
    assert search_report.completed_pruned(run, show_scores=False) == 1
    assert 'missing kNN score' in capsys.readouterr().out


@pytest.fixture
def partial(tmp_path):
    """Keep one fold open while saving scores for its methods independently."""
    from _papers_search_fixture import write_scores
    from experiments.papers import main_augmentation as aug

    settings = ledger.default_settings(tmp_path / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings['open']['search_pruned'] = True
    settings['searches']['pruned'][aug.FIELD] = list(aug.METHODS)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    row = P.build_row('logd', settings=settings)
    work = next(s['units'] for s in row['stages'] if s['name'] == 'search_pruned')
    work['search_f0__capped'].update(status='failed', attempts=1)
    work['search_f0__uncapped'].update(status='running', attempts=1)

    def store(method):
        path = write_scores(tmp_path, 'logd', 'pruned', 0, method=method, winners=True)
        work[aug.key(0, method)].update(status='ok', attempts=1, seconds=17)
        (tmp_path / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows={'logd': row})))
        return path

    return store


def test_report_shows_original_score_during_failed_and_running_searches(tmp_path, partial, capsys):
    partial('none')
    before = (tmp_path / 'ledger.json').read_bytes()
    capsys.readouterr()
    assert search_report.run(tmp_path, 'logd') == 0
    out = capsys.readouterr().out
    assert 'logd | fold 0 | original | rmse, lower is better' in out
    assert '17 seconds' in out
    assert 'pruned original | 1/5 folds recorded complete | 1 verified' in out
    assert 'verified pruned folds 0/5 with every requested method' in out
    assert 'Comparison pending' not in out
    assert search_report.run(tmp_path, 'logd', matched=True) == 0
    matches = capsys.readouterr().out
    assert 'waiting for the first verified full comparison' in matches
    assert 'fold 0 | original | rmse' not in matches
    assert search_report.run(tmp_path) == 0
    totals = capsys.readouterr().out
    assert 'pruned original | 1/5 folds recorded complete | 1 verified' in totals
    assert 'features' not in totals
    assert (tmp_path / 'ledger.json').read_bytes() == before


def test_report_checks_augmented_searches_that_finish_first(tmp_path, partial, capsys):
    partial('uncapped')
    partial('capped')
    capsys.readouterr()
    assert search_report.run(tmp_path, 'logd') == 0
    out = capsys.readouterr().out
    for method in ('capped', 'uncapped'):
        assert f'logd | fold 0 | {method} | rmse, lower is better' in out
    assert 'fold 0 | original' not in out
    assert 'verified pruned folds 0/5 with every requested method' in out
    partial('none')
    assert search_report.run(tmp_path, 'logd') == 0
    out = capsys.readouterr().out
    assert 'verified pruned folds 1/5 with every requested method' in out
    assert out.count('Fold 0 | inner rmse') == 1
    assert 'logd | fold 0 | uncapped | rmse' not in out
    for method in ('original', 'capped', 'uncapped'):
        assert f'pruned {method} | 1/5 folds recorded complete | 1 verified' in out


def test_invalid_unpaired_method_is_never_shown_as_verified(tmp_path, partial, capsys):
    partial('none')
    bad = partial('uncapped')
    bad.rename(bad.with_suffix('.absent'))
    capsys.readouterr()
    assert search_report.run(tmp_path, 'logd') == 1
    out = capsys.readouterr().out
    assert 'Invalid evidence | search_f0__uncapped' in out
    assert 'pruned uncapped | 1/5 folds recorded complete | 0 verified' in out
    assert 'logd | fold 0 | original | rmse' in out
    assert 'logd | fold 0 | uncapped | rmse' not in out
