"""A synthetic standard noise result goes through the Papers worker and ledger."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.noise.noise_identity import hybrid_roles
from experiments.papers import check_noise, ledger, plan, review_fold0, worker


TASK = 'logd'
KEY = 'n43__gaussian'


@pytest.fixture
def run(tmp_path, monkeypatch):
    # One representative task and one condition exercise both sides of the pause.
    current = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(current.root / 'cache', None)
    settings['open']['paper3'] = True
    settings['experiments_search'] = 'pruned'
    row = plan.build_row(TASK, settings=settings)
    for stage in row['stages']:
        if stage['name'] in ('paper3', plan.NOISE_REST_STEP):
            stage['units'] = {KEY: stage['units'][KEY]}
        elif stage['name'] in ('reps', 'search_pruned', plan.FULL_CHECK_STEP):
            stage['status'] = 'done'
            for unit in stage['units'].values():
                unit['status'] = 'ok'
    monkeypatch.setattr(plan, 'CHECKPOINT', (TASK,))
    monkeypatch.setattr(plan, 'PAPER3_DATASETS', (TASK,))
    monkeypatch.setattr(plan, '_paper3_noise_units', lambda ds, exps: [KEY] if 'n43' in exps else [])
    monkeypatch.setattr(ledger.PapersLedger, 'reduction_hold', lambda self, request: None)
    monkeypatch.setattr(ledger.PapersLedger, 'reduced_search_ids', lambda self, ds: {ds: 'a' * 64})
    monkeypatch.setattr(worker.exp_worker, '_DONE', [0])
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: None)
    monkeypatch.setattr(worker.L_mod, 'refresh_live_jobs', lambda *a, **kw: set())
    monkeypatch.setattr(worker.runner, 'run_unit', lambda *a, **kw: dict(
        status='ok', rc=0, seconds=1., error=None, log=None))
    current.init({TASK: row}, settings, pointer=False)

    folder = current.root / 'noise' / 'n43_noise_aware_training'
    folder.mkdir()
    path = folder / f'{TASK}__gaussian.json'
    identity = dict(only_folds=[0], reduced_search_ids=current.reduced_search_ids(TASK),
                    noise_hybrid_roles=hybrid_roles(TASK, settings['paper3']))
    summary = dict(dataset=TASK, experiment=folder.name, result_status='ok',
                   result_layout='na_2026-11-02' + check_noise.LAYOUT_SUFFIX,
                   input_fingerprint=dict(identity, labels_hash=13, groups_hash=19, n_splits=5, n_samples=6000),
                   metric='rmse', lower_is_better=True, task_type='regression', noise_condition='gaussian',
                   n_folds=5, folds_run=[0], levels=[0., 1.], draws_per_nonzero_level=3,
                   passes=[[0., 0], [1., 0], [1., 1], [1., 2]],
                   rows=dict(rows_on_disk_at_start=1, rows_written_this_run=3))
    path.write_text(json.dumps(summary))
    scores = check_noise.score_file(path, summary)
    marker = Path(str(scores) + '.reduced')
    marker.write_text(json.dumps(identity))
    rows = [dict(dataset=TASK, experiment='n43', fold=0, noise_condition='gaussian', level=level, draw=draw,
                 metric='rmse', lower_is_better=True, model='svm', model_input='hybrid',
                 method='n40/seed_one', method_setting='x', similarity_setting='plain',
                 score_D=1.5, score_Dprime=1.25) for level, draw in summary['passes']]
    scores.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return SimpleNamespace(current=current, scores=scores, summary=path, marker=marker)


def _finish(run):
    args = SimpleNamespace(stage='paper3', experiment=KEY, dataset=TASK, unit_timeout=None,
                           command_builder=worker.prepared_command, result_verifier=worker.verify_search,
                           failed_units=set(), max_units=1, one_stage=False)
    worker.exp_worker.work_row(run.current, TASK, 'arc:123', 'test', None, args)
    run.current.load()
    return run.current.stage_of(run.current.row(TASK), 'paper3')['units'][KEY]


def _later(root):
    # The next worker has no in-memory record of the previous verification.
    current = ledger.PapersLedger(root)
    current.load()
    row = current.row(TASK)
    return current.runnable_units(row, current.stage_of(row, plan.NOISE_REST_STEP), only_unit=KEY)


@pytest.mark.parametrize('change', ['whole_line', 'malformed_middle', 'extra', 'condition', 'fold',
                                   'missing_draw', 'boolean_fold', 'boolean_draw', 'missing_model',
                                   'missing_score', 'invalid_score'])
def test_invalid_standard_scores_cannot_complete_fold_zero(run, change):
    lines = run.scores.read_text().splitlines()
    if change == 'whole_line':
        lines.pop()
    elif change == 'malformed_middle':
        lines[1] = '{"draw":'
    elif change == 'extra':
        lines.append(lines[-1])
    elif change == 'missing_draw':
        lines[2] = lines[1]
    else:
        record = json.loads(lines[1])
        if change == 'missing_model':
            del record['model']
        elif change == 'missing_score':
            del record['score_Dprime']
        else:
            record.update({'condition': dict(noise_condition='outlier_p05'), 'fold': dict(fold=1),
                           'boolean_fold': dict(fold=False), 'boolean_draw': dict(draw=False),
                           'invalid_score': dict(score_Dprime='bad')}[change])
        lines[1] = json.dumps(record)
    damaged = ''.join(line + '\n' for line in lines)
    run.scores.write_text(damaged)
    unit = _finish(run)
    assert unit['status'] == 'failed' and unit['attempts'] == 1
    assert not unit.get('verified_fold0') and not run.current.state.get('checkpoint')
    assert run.scores.read_text() == damaged


def test_worker_reads_unchanged_scores_once_before_the_lock(run, monkeypatch):
    paths = []
    records = review_fold0._records

    def track(path, *args):
        paths.append(path)
        return records(path, *args)

    monkeypatch.setattr(review_fold0, '_records', track)
    unit = _finish(run)
    assert paths == [run.summary]
    assert unit['noise_training'] == [13, 19, 5]
    assert set(unit['noise_files']) == {p.name for p in (run.summary, run.marker, run.scores)}


@pytest.mark.parametrize('second_model', ['svm', 'dnn'])
def test_equal_scores_must_belong_to_distinct_fits(run, second_model):
    summary = json.loads(run.summary.read_text())
    summary['rows']['rows_written_this_run'] += 1
    run.summary.write_text(json.dumps(summary))
    first = json.loads(run.scores.read_text().splitlines()[0])
    with run.scores.open('a') as output:
        output.write(json.dumps(dict(first, model=second_model)) + '\n')
    unit = _finish(run)
    if second_model == 'svm':
        assert unit['status'] == 'failed' and 'duplicate' in unit['error']
    else:
        assert unit['status'] == 'ok'
        assert len(list(review_fold0.current_scores(run.current.root))) == 5


@pytest.mark.parametrize('change', ['delete', 'replace', 'summary', 'marker', 'legacy'])
def test_later_folds_require_the_same_verified_fold_zero_files(run, change):
    unit = _finish(run)
    assert unit['status'] == 'ok' and unit['verified_fold0']
    assert run.current.checkpoint_ready()
    root = run.current.root
    assert len(list(review_fold0.current_scores(root))) == 4
    assert _later(root) == [KEY]
    if change == 'replace':
        # Same byte count, valid JSON and complete repetitions, different score.
        replacement = run.scores.with_suffix('.replacement')
        replacement.write_text(run.scores.read_text().replace('"score_D": 1.5', '"score_D": 2.5', 1))
        assert replacement.read_bytes() != run.scores.read_bytes()
        replacement.replace(run.scores)
    elif change == 'legacy':
        with run.current.locked():
            run.current.stage_of(run.current.row(TASK), 'paper3')['units'][KEY].pop('noise_files')
    else:
        {'delete': run.scores, 'summary': run.summary, 'marker': run.marker}[change].unlink()
    with pytest.raises((ValueError, OSError)):
        list(review_fold0.current_scores(root))
    assert _later(root) == []
