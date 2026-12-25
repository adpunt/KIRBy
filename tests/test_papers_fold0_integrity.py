"""A synthetic standard noise result goes through the Papers worker and ledger."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.noise.d_vs_dprime import row_key
from experiments.noise.noise_identity import hybrid_roles, key_digest, model_inputs
from experiments.noise.saved_fits import _fingerprint
from experiments.papers import check_noise, ledger, plan, review_fold0, worker


TASK = 'logd'
KEY = 'n43__gaussian'


def test_representative_review_excludes_another_completed_task(run, monkeypatch, capsys):
    from copy import deepcopy
    assert _finish(run)['status'] == 'ok'
    current = run.current
    root = current.root
    other = 'herg_ki'
    monkeypatch.setattr(plan, 'PAPER3_DATASETS', (TASK, other))
    # The other task is marked complete but its records cannot be verified.
    # The four-task review must never inspect this unrelated result.
    data = json.loads(current.path.read_text())
    data['rows'][other] = deepcopy(data['rows'][TASK])
    stage = next(s for s in data['rows'][other]['stages'] if s['name'] == 'paper3')
    stage['units'][KEY]['reduced_search_id'] = 'other'
    current.path.write_text(json.dumps(data))
    before = current.path.read_bytes()
    with pytest.raises(ValueError, match='changed reduced search'):
        list(review_fold0.current_scores(root))
    results = list(review_fold0.current_scores(root, representative_only=True))
    assert len(results) == 4 and all(r['dataset'] == TASK for r in results)
    with pytest.raises(ValueError, match='requires verified'):
        list(review_fold0.current_scores(root, strict=False, representative_only=True))
    capsys.readouterr()
    monkeypatch.setattr(sys, 'argv', ['review_fold0.py', '--run', str(root), '--representative-only'])
    review_fold0.main()
    output = capsys.readouterr()
    assert 'Representative fold 0 review | ' + TASK in output.err
    assert output.out and all(json.loads(line)['dataset'] == TASK for line in output.out.splitlines())
    assert current.path.read_bytes() == before
    run.scores.unlink()
    with pytest.raises((OSError, ValueError)):
        review_fold0.main()
    assert not capsys.readouterr().out


def test_first_review_covers_standard_fold_zero_only():
    assert set(plan.CHECKPOINT) == {'herg_ki', 'caco2', 'qm9', 'logd'}
    per_task = {t: plan._paper3_noise_units(t, plan.PAPER3_FULL_GRID_NOISE) for t in plan.CHECKPOINT}
    assert all(len(set(work)) == len(work) == 31 for work in per_task.values())
    assert sum(k.startswith('n44__') for work in per_task.values() for k in work) == 24


@pytest.mark.parametrize('key', ['n43__gaussian', 'n44__uniform', 'n45__censoring',
                                 'n46', 'n47__gaussian'])
def test_worker_checks_later_noise_scores_before_lock(run, monkeypatch, key):
    step = plan.NOISE_REST_STEP
    expected = plan.result_file(run.current.root, step, TASK, key)
    calls = []
    monkeypatch.setattr(worker.PapersLedger, 'read_result',
                        lambda self, *args: calls.append(args))
    worker.verify_search(run.current.root, TASK, step, key, None)
    assert calls == [(expected, TASK, step, key)]


@pytest.mark.parametrize('exp', ['n43', 'n44', 'n45', 'n47'])
def test_accepted_group_skip_needs_only_its_unchanged_summary(tmp_path, exp):
    task = 'ginkgo_titer'
    directory = tmp_path / 'noise' / (exp + '_test')
    directory.mkdir(parents=True)
    path = directory / (task + '__grouped_shifted.json')
    summary = dict(skipped=True, policy='condition_needs_groups', noise_condition='grouped_shifted')
    path.write_text(json.dumps(summary))
    files = {}
    check_noise._record(files, path)
    check_noise.validate_result(path, task, exp + '__grouped_shifted', [0], summary, first_files=files)
    assert check_noise.files_current(path, files)
    path.write_text(json.dumps(dict(summary, skipped=False)))
    assert not check_noise.files_current(path, files)
    files = {}
    check_noise._record(files, path)
    assert not check_noise.files_current(path, files)
    other = directory / 'logd__grouped_shifted.json'
    other.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='unexpected skipped condition'):
        check_noise.validate_result(other, 'logd', exp + '__grouped_shifted', [0], summary)


def save_fits(path, ds, exp, summary, rows):
    """Build synthetic checkpoints including every model input on the requested passes."""
    units = check_noise.score_file(path, summary).with_suffix('').with_suffix('.units.jsonl')
    if exp == 'n43':
        from experiments.decided_grid import decided_models
        models = list(decided_models(ds, 'general'))
        summary.update(feature_spaces=['hybrid'], lnl_methods=['example'], lnl_model='dnn',
                       n33_models=[m for m in models if m != 'knn'], models_decided=models,
                       n40_models=models, n33_swaps={}, similarity_settings=['plain'],
                       similarity_ks=[1], similarity_schemes=['example'])
    else:
        models, spaces = model_inputs(ds, summary['input_fingerprint']['noise_hybrid_roles'])
        chosen = {m: {'selection_scope': 'fold_train_rows'} for m in models}
        summary.update(models=models, models_decided=models, model_inputs=spaces, cleanups={'test': {}},
                       flag_shares=[.05], unavailable_model_inputs=[],
                       folds={str(f): dict(passes={f'{lv:g}|{d}': chosen for lv, d in summary['passes']})
                              for f in summary['folds_run']})
        rows = [dict(r, model=m, model_input=f'{m}:{space}') for r in rows for m in models for space in spaces]
        summary['similarity'] = dict(settings_swept=['plain'], ks_swept=[1], schemes_swept=['example'],
                                     screen_top=1, rows_on_disk_at_start=0, rows_written_this_run=len(rows))
    by_key = {}
    for r in rows:
        key = (r['fold'], r['level'], r['draw'])
        if exp == 'n44':
            key = (*key, r['model'], r['model_input'].split(':', 1)[1])
        by_key.setdefault(key, []).append(key_digest(row_key(r)))
    summary.update(units_computed_this_run=len(by_key), units_resumed=0)
    fp = _fingerprint(exp, summary)
    with units.open('w') as out:
        for key, hashes in by_key.items():
            fit = dict(detection={}, spaces=['hybrid'], configuration={'selection_scope': 'fold_train_rows'},
                       base_scores=dict(score_D=1.5, score_clean=1.), n_features=10,
                       detector_spaces=['own'], saved_score_keys=hashes, rows_written=len(hashes))
            out.write(json.dumps(dict(ckpt_key=key, fingerprint=fp, value=fit)) + '\n')
    path.write_text(json.dumps(summary))
    return units, rows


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
    from _papers_search_fixture import write_views
    write_views(settings, TASK)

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
    scores = check_noise.score_file(path, summary)
    marker = Path(str(scores) + '.reduced')
    marker.write_text(json.dumps(identity))
    rows = [dict(dataset=TASK, experiment='n43', fold=0, noise_condition='gaussian', level=level, draw=draw,
                 metric='rmse', lower_is_better=True, model='svm', model_input='hybrid',
                 method='n40/seed_one', method_setting='x', similarity_setting='plain',
                 score_D=1.5, score_Dprime=1.25) for level, draw in summary['passes']]
    units, rows = save_fits(path, TASK, 'n43', summary, rows)
    scores.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return SimpleNamespace(current=current, scores=scores, summary=path, marker=marker, units=units)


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
    assert set(unit['noise_files']) == {p.name for p in (run.summary, run.marker, run.scores, run.units)}


@pytest.mark.parametrize('second_model', ['svm', 'dnn'])
def test_equal_scores_must_belong_to_distinct_fits(run, second_model):
    summary = json.loads(run.summary.read_text())
    summary['rows']['rows_written_this_run'] += 1
    run.summary.write_text(json.dumps(summary))
    first = json.loads(run.scores.read_text().splitlines()[0])
    with run.scores.open('a') as output:
        output.write(json.dumps(dict(first, model=second_model)) + '\n')
    save_fits(run.summary, TASK, 'n43', summary, [json.loads(s) for s in run.scores.read_text().splitlines()])
    unit = _finish(run)
    if second_model == 'svm':
        assert unit['status'] == 'failed' and 'duplicate' in unit['error']
    else:
        assert unit['status'] == 'ok'
        assert len(list(review_fold0.current_scores(run.current.root))) == 5


@pytest.mark.parametrize('change', ['failed', 'missing', 'other', 'no_checkpoint', 'exception'])
def test_invalid_n43_fit_blocks_review_with_intact_score_count(run, change):
    records = [json.loads(line) for line in run.units.read_text().splitlines()]
    if change == 'failed':
        records[0]['value'] = {'failed': 'search failed'}
    elif change == 'missing':
        records.pop()
    elif change == 'other':
        records[0]['value']['saved_score_keys'] = records[-1]['value']['saved_score_keys']
    elif change == 'exception':
        scores = [json.loads(line) for line in run.scores.read_text().splitlines()]
        scores[0].update(score_Dprime=None, dprime_not_run='raised ValueError')
        run.scores.write_text(''.join(json.dumps(item) + '\n' for item in scores))
    if change == 'no_checkpoint':
        run.units.unlink()
    else:
        run.units.write_text(''.join(json.dumps(v) + '\n' for v in records))
    assert _finish(run)['status'] == 'failed'
    assert not run.current.checkpoint_ready()


def test_failed_model_factory_blocks_n43_even_if_all_remaining_fits_finished(run):
    summary = json.loads(run.summary.read_text())
    summary['models_without_factory'] = ['svm']
    run.summary.write_text(json.dumps(summary))
    assert _finish(run)['status'] == 'failed'
    assert not run.current.checkpoint_ready()


@pytest.mark.parametrize('change', ['delete', 'replace', 'summary', 'marker', 'legacy', 'units'])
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
        {'delete': run.scores, 'summary': run.summary, 'marker': run.marker, 'units': run.units}[change].unlink()
    with pytest.raises((ValueError, OSError)):
        list(review_fold0.current_scores(root))
    assert _later(root) == []
