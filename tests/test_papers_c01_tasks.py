"""C01 before deciding which training samples to use for DNN early stopping."""
from copy import deepcopy
import json

import pytest

from _papers_search_fixture import write_scores
from experiments.decided_grid import decided_models
from experiments.papers import (budget_schedule, early_experiments as early, ledger, plan,
                                smoke_retry, worker, worker_queue)
from slurm_scripts import papers_first_experiments as first, papers_interactive as interactive
from test_papers_checked_experiments import checked  # noqa: F401
from test_papers_direct_inputs import example
from test_papers_paper2_start import december  # noqa: F401
from test_papers_search_start import _done as inputs_ready

TASK = early.SINGLE_VIEW_EXAMPLE
TASKS = {
    'herg', 'flab_binding_koenig', 'flab_binding_adams', 'abagym_Ang2', 'ginkgo_acsins',
    'cdr_flexibility_h3', 'cdr_flexibility_l3', 'abcov_kd', 'tz_her2_binary',
    'tz_her2_multiclass', 'humanness_therapeutic', 'buchwald_hartwig', 'bh_doyle_plates',
}


def scoped(live):
    return first.proposal(live, ['c01'], without_dnn=True)


def test_models_and_worker_commands_for_every_task(checked):
    live = checked.live
    before = deepcopy(live.settings())
    new = scoped(live)
    assert live.settings() == before and 'early_experiments' not in before
    models = early.single_view_models(new)
    assert set(models) == TASKS
    assert new == {**before, early.FIELD: {early.SINGLE_VIEWS: models}}
    assert not new['open']['paper2'] and not new['open']['paper3']
    assert 'c01 on 13 tasks without a DNN' in first.queue._individual(new, 'paper2')
    assert first.queue._individual(new, 'paper3') == ()
    assert 'c01' not in new[early.FIELD].get('paper2', [])
    checked.settings.write_text(json.dumps(new))
    waiting = {'flab_binding_koenig', 'flab_expression_koenig', 'flab_expression_adams'}
    inputs_ready(live, set(plan.PAPER2_DATASETS) - waiting)
    assert live.settings() == new
    open_tasks = set()
    assert len(plan.PAPER2_DATASETS) == 39
    for task in plan.PAPER2_DATASETS:
        item = live.row(task)
        step = live.stage_of(item, 'paper2')
        offered = live.runnable_units(item, step)
        assert set(offered) == ({'c01'} if task in TASKS - waiting else set()), task
        assert not live.runnable_units(item, live.stage_of(item, 'paper3'))
        if offered:
            open_tasks.add(task)
        if task in TASKS:
            assert list(decided_models(task)) == models[task] and 'dnn' not in models[task]
            if offered:
                args, env, _ = worker.prepared_command(task, item, 'paper2', 'c01', live.root)
                assert 'c01' in args
        else:
            assert 'dnn' in decided_models(task)
            assert live.unit_hold_reason(item, step, 'c01')
            with pytest.raises(ValueError, match='outside'):
                worker.command_for(task, item, 'paper2', 'c01', live.root)
        with pytest.raises(ValueError, match='outside'):
            worker.command_for(task, item, 'paper2', 'c02', live.root)
    assert len(open_tasks) == 12
    assert scoped(live) == new
    inputs_ready(live, ['flab_binding_koenig'])
    last = live.row('flab_binding_koenig')
    assert set(live.runnable_units(last, live.stage_of(last, 'paper2'))) == {'c01'}
    assert live.settings() == new


def test_missing_or_changed_models_do_not_release_work(checked, monkeypatch):
    live = checked.live
    new = scoped(live)
    for models in (['dnn'], ['xgboost'], ['svm', 'gp'], [], True, 'xgboost'):
        changed = deepcopy(new)
        changed[early.FIELD][early.SINGLE_VIEWS][TASK] = models
        with pytest.raises(ValueError, match='selected models'):
            budget_schedule.allowed(changed, 'paper2', TASK)
    with pytest.raises(ValueError):
        early.chosen({**new, 'worker_smoke': True}, 'paper2')
    with pytest.raises(ValueError):
        early.chosen({**new, 'n_outer_folds': 3}, 'paper2')
    with pytest.raises(ValueError):
        early.chosen({**new, 'open': {**new['open'], 'paper2': True}}, 'paper2')
    from experiments import decided_grid
    monkeypatch.setattr(decided_grid, 'decided_models',
                        lambda ds: ['dnn'] if ds == TASK else decided_models(ds))
    with pytest.raises(ValueError, match='selected models'):
        budget_schedule.allowed(new, 'paper2', TASK)


def test_c04_and_c01_have_independent_scopes_and_queue_counts(checked):
    live = checked.live
    new = scoped(live)
    checked.settings.write_text(json.dumps(new))
    assert live.settings() == new
    everywhere = first.proposal(live, ['c04'])
    assert early.single_view_models(everywhere) == early.single_view_models(new)
    assert budget_schedule.allowed(everywhere, 'paper2', 'herg_ki') == ('c04',)
    assert set(budget_schedule.allowed(everywhere, 'paper2', 'abcov_kd')) == {'c01', 'c04'}
    assert budget_schedule.allowed(everywhere, 'paper3', 'herg_ki') == ()
    with pytest.raises(ValueError):
        first.proposal(live, ['c01', 'c04'], without_dnn=True)
    with pytest.raises(ValueError):
        first.proposal(live, ['s01'], without_dnn=True)
    # Every unstarted task has the same status except for the 13 releases.
    def counts(cfg):
        checked.settings.write_text(json.dumps(cfg))
        live.settings()
        return worker_queue._unavailable(live, set(), set(), [])[1]['closed']
    assert counts({k: v for k, v in new.items() if k != early.FIELD}) - counts(new) == 13
    assert counts(new) - counts(everywhere) == 26
    assert first.checks.prepare(live.root, existing=True) == checked.private.root
    unrestricted = early.update(everywhere, 'paper2', None, {})
    assert unrestricted['open']['paper2'] and early.FIELD not in unrestricted


def prepare_l3(live, n=5):
    inputs_ready(live, [TASK])
    with live.locked():
        step = live.stage_of(live.row(TASK), 'search_pruned')
        for k in range(n):
            write_scores(live.root, TASK, 'pruned', k, winners=True)
            step['units'][f'search_f{k}'].update(status='ok', rc=0)
        live.close_stage_if_done(TASK, step)


def save_l3(root):
    private = first.checks.see_every_kind.papers_ledger(root)
    for step, key in [('reps', 'reps'), ('paper2', 'c01')]:
        private.stage_of(private.row(TASK), step)['units'][key].update(status='ok', rc=0, attempts=1)
    private.save()
    result, _ = example(TASK, 'c01')
    result.update(dataset=TASK, result_status='ok')
    result['input_fingerprint'].update(n_samples=50, n_splits=5)
    result['_meta'].update(models_fitted=list(decided_models(TASK)), representations=['test'], metric='auc')
    result['test'] = dict(baselines={m: {'score_mean': 0.75} for m in decided_models(TASK)})
    file = plan.result_file(root, 'paper2', TASK, 'c01')
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(result))
    return file


def test_separate_c01_evidence_is_required_and_rechecked(checked, monkeypatch, capsys):
    live = checked.live
    prepare_l3(live)
    cfg = live.settings()
    before = checked.settings.read_bytes()
    original = live.path.read_bytes()
    with pytest.raises(ValueError, match='No earlier'):
        first.open_checked(live.root, ['c01'], apply=True, without_dnn=True)
    assert checked.settings.read_bytes() == before
    root = first.checks.prepare(live.root, task=TASK)
    assert root != checked.private.root
    assert first.checks.prepare(live.root, task=TASK, existing=True) == root
    assert set(k for k, open_ in ledger.read_settings(root)['open'].items() if open_) == {'paper2'}
    with pytest.raises(ValueError, match='private'):
        first.open_checked(live.root, ['c01'], apply=True, without_dnn=True)
    file = save_l3(root)
    def read(self, path, name, step, key):
        assert self.root == root and path == file and (name, step, key) == (TASK, 'paper2', 'c01')
        return json.loads(path.read_text())
    monkeypatch.setattr(ledger.PapersLedger, 'read_result', read)
    first.open_checked(live.root, ['c01'], without_dnn=True)
    assert 'matched 5 of 5' in capsys.readouterr().out
    assert checked.settings.read_bytes() == before
    data = json.loads(file.read_text())
    changed = deepcopy(data)
    changed['_meta']['direct_inputs']['splits'][1]['heldout_sha256'] = '1' * 64
    file.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='samples'):
        first.open_checked(live.root, ['c01'], apply=True, without_dnn=True)
    assert checked.settings.read_bytes() == before
    file.write_text(json.dumps(data))
    for _ in range(2):
        first.open_checked(live.root, ['c01'], apply=True, without_dnn=True)
    assert live.path.read_bytes() == original
    assert set(early.single_view_models(live.settings())) == TASKS
    assert {k: v for k, v in live.settings().items() if k != early.FIELD} == cfg
    assert first.checks.prepare(live.root, existing=True, task=TASK) == root


def test_private_c01_run_stops_on_unverified_fold_and_respects_busy_session(checked, monkeypatch):
    live = checked.live
    def allocation(root, *, c01_task):
        assert root == live.root and c01_task == 'cdr_flexibility_l3'
        return 16

    monkeypatch.setattr(interactive, 'allocation', allocation)
    prepare_l3(live, n=4)
    with pytest.raises(ValueError, match='fold 4'):
        first.check_single_views(live.root)
    with live.locked():
        step = live.stage_of(live.row(TASK), 'search_pruned')
        step['units']['search_f4'].update(status='ok', rc=0)
    with interactive.reservation(live.root, 'single_views') as reserved:
        assert reserved
        with pytest.raises(ValueError, match='another session|Another session'):
            first.check_single_views(live.root)
    assert smoke_retry.early_check(TASK, 'reps', 'reps')
    assert smoke_retry.early_check(TASK, 'paper2', 'c01')
    assert not smoke_retry.early_check(TASK, 'paper2', 'c04')
    assert not smoke_retry.early_check('logd', 'paper2', 'c01')


@pytest.mark.parametrize('args', [['--only', 'c04', '--without-dnn'], ['--only', 'c01', '--check-c01'],
                                  ['--only', 'c01', '--without-dnn', '--check-c01', '--apply'],
                                  ['--only', 'c01', '--resume', 'bad']])
def test_cli_keeps_unrelated_work_closed(tmp_path, args):
    with pytest.raises(SystemExit):
        first.main(['--run', str(tmp_path), *args])


def test_private_c01_resume_uses_the_same_views_and_never_repeats_a_success(checked, monkeypatch, capsys):
    from experiments.orchestrate.runner import log_path
    from test_papers_search_start import _isolated_views

    live = checked.live
    prepare_l3(live)
    original = live.path.read_bytes(), checked.settings.read_bytes()
    see = first.checks.see_every_kind
    monkeypatch.setattr(first.checks, 'session', lambda root: None)
    monkeypatch.setattr(first.checks, 'remaining_wall_s', lambda: 900)
    monkeypatch.setenv('SLURM_JOB_ID', '12345')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '4')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.delenv('SLURM_MEM_PER_NODE', raising=False)
    monkeypatch.delenv('SLURM_MEM_PER_CPU', raising=False)

    def allocation(args, **kwargs):
        assert args == ['scontrol', 'show', 'job', '12345', '-o']
        return ('JobId=12345 JobState=RUNNING Partition=interactive NumCPUs=4 '
                'NumNodes=1 NumTasks=1 CPUs/Task=4 AllocTRES=cpu=4,mem=16G,node=1')

    monkeypatch.setattr(interactive.subprocess, 'check_output', allocation)
    calls = []

    def private_worker(root, script, job, seconds, log, **options):
        name, step, key = job
        assert name == TASK and seconds == 599
        calls.append(key)
        current = see.papers_ledger(root)
        if step == 'reps':
            _isolated_views(current, TASK)
            return 0
        assert (step, key) == ('paper2', 'c01')
        path = log_path(root, *job)
        if calls.count('c01') == 1:
            msg = 'Timed check ended after 599 seconds'
            path.write_text(msg + '\n')
            with current.locked():
                work = current.stage_of(current.row(name), step)['units'][key]
                work.update(status='failed', attempts=1, rc=124, job='arc:1:node:7', started=1,
                            ended=600, log=str(path), error=msg)
            return 124
        assert options['expected_retry'] == token
        save_l3(root)
        with current.locked():
            current.stage_of(current.row(name), step)['units'][key]['attempts'] = 2
        return 0

    def read(self, path, name, step, key):
        assert self.root != live.root and (name, step, key) == (TASK, 'paper2', 'c01')
        return json.loads(path.read_text())

    monkeypatch.setattr(ledger.PapersLedger, 'read_result', read)
    monkeypatch.setattr(see, 'worker_call', private_worker)
    with pytest.raises(ValueError, match='C01_RESUME=') as error:
        first.check_single_views(live.root)
    token = str(error.value).split('C01_RESUME=')[-1]
    assert len(token) == 64
    with pytest.raises(ValueError):
        first.check_single_views(live.root, 'a' * 64)
    assert calls == ['reps', 'c01']
    first.check_single_views(live.root, token)
    first.check_single_views(live.root)
    assert calls == ['reps', 'c01', 'c01']
    report = capsys.readouterr().out
    assert '5 folds' in report and 'mean held-out auc' in report
    assert 'c01 | saved result verified' in report
    assert (live.path.read_bytes(), checked.settings.read_bytes()) == original
