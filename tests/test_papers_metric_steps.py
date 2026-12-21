"""Run both halves of the Papers comparison with synthetic measurements."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.cliffs import hybrid_metric_scores as metrics
from experiments.papers import additional_search, ledger, paper3_results, plan, worker
from test_papers_metric_recovery_coverage import _settings, _writer


def _run(tmp_path):
    cfg = ledger.default_settings(tmp_path / 'cache', None)
    cfg['experiments_search'] = 'pruned'
    cfg['open']['paper3'] = True
    cfg['paper3'].update(metric_folds=5, metric_repetitions=1,
                         cliff_settings=str(tmp_path / 'choices.json'))
    (tmp_path / 'choices.json').write_text(json.dumps(dict(coefficients=['cosine'], **_settings())))
    rows = dict(plan.comparison_rows(plan.CHECKPOINT))
    current = ledger.PapersLedger(tmp_path)
    current.init(rows, cfg, pointer=False)
    current.load()
    current.settings()
    return current


def test_separate_records_and_output_files(tmp_path, monkeypatch):
    run = _run(tmp_path)
    ready = []
    monkeypatch.setattr(run, '_verified_first_folds', lambda suite: suite in ready)
    for exp in plan.METRIC_UNITS:
        name = 'cross:' + exp
        row = run.row(name)
        step = run.stage_of(row, 'paper3')
        assert row['datasets'] == list(plan.CHECKPOINT)
        argv, env, out = worker.command_for(name, row, 'paper3', exp, tmp_path)
        assert json.loads(env[additional_search.REDUCED])['datasets'] == list(plan.CHECKPOINT)
        assert env['KIRBY_SEARCH_PRUNING'] == 'none'
        assert Path(argv[argv.index('--output-dir') + 1]) == out / exp
        assert plan.result_file(tmp_path, 'paper3', name, exp) == out / exp / 'scores.jsonl'

        def hold():
            return run.unit_hold_reason(row, step, exp, clean_checked=True)

        if exp == plan.METRICS:
            assert '--scores-only' in argv and '--recovery-from' not in argv
            assert hold() is None
            base = step
            continue
        assert ['cross:' + plan.METRICS, 'paper3'] in step['after']
        assert Path(argv[argv.index('--recovery-from') + 1]) == out / plan.METRICS / 'scores.jsonl'
        assert '--scores-only' not in argv
        assert 'comparison scores' in hold()
        base['status'] = 'done'
        base['units'][plan.METRICS]['status'] = 'skipped'
        assert 'comparison scores' in hold()
        base['units'][plan.METRICS]['status'] = 'ok'
        assert 'standard cleanups' in hold()
        ready.append(('n44',))
        assert 'verified comparison inputs' in hold()


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    ids = {task: 'reduction_' + task for task in plan.CHECKPOINT}
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv(additional_search.REDUCED, json.dumps(dict(datasets=list(ids), records=ids)))
    choices = tmp_path / 'choices.json'
    monkeypatch.setenv('KIRBY_CLIFF_SETTINGS', str(choices))
    choices.write_text(json.dumps(dict(coefficients=['cosine'], **_settings())))
    st = dict(paper3_smoke=True, paper3=dict(metric_repetitions=1, metric_folds=5,
                                            cliff_settings=str(choices)))
    entries = _writer(monkeypatch, _settings())['recovery_percent']
    x = np.arange(60, dtype=float).reshape(30, 2)
    data = dict(labels=x[:, 0], groups=x[:, 0], reps={'x': x})
    environment = (lambda ds: data, lambda *a: ([(0, np.arange(24), np.arange(24, 30))], 5))
    monkeypatch.setattr(metrics, 'tanimoto_similarity_reference',
                        lambda *a: ('view', np.zeros((24, 24))))
    names = ('hybrid_bits', 'hybrid__distance1', 'hybrid__dnn', 'hybrid_counts__dnn',
             'hybrid_counts__svm', 'ecfp4', 'base__dnn', 'base__svm')
    monkeypatch.setattr(metrics, 'candidate_hybrids', lambda *a, **kw: (
        {name: (x[:24], dict(search_metric='rmse', single=not name.startswith('hybrid'),
                              budget_features=25, space=name,
                              downstream_model='knn' if name == 'hybrid__distance1' else None))
         for name in names}, {}))
    monkeypatch.setattr(metrics, 'coefficients_for', lambda *a, **kw: (
        'continuous', {'cosine': lambda x: x @ x.T}))
    monkeypatch.setattr(metrics, 'inject', lambda y, g, tr, *a: (
        y[tr] + 1, tr < 5, np.ones(len(tr)), dict(corrupted_molecules=5)))
    monkeypatch.setattr(metrics, 'activity_scores', lambda *a: (
        dict(knn_rho=.1, knn_neg_rmse=-.5, modi=.4, patterson=.5, cliff_auroc=.1,
             violation_neg=-1, bedroc=.3, diag_ecfp_agreement=.2, n_cliffs=2), {}))
    monkeypatch.setattr(metrics, 'noise_scores', lambda *a: (dict(
        noise_detect_defined=True, noise_detect_auroc=.8,
        noise_recovery_defined=True, noise_recovery=.6), {}))
    monkeypatch.setattr(metrics, 'cleanup_recovery', lambda *a: pytest.fail('Premature recovery'))
    request = dict(n_folds=5, repetitions=1, conditions=['gaussian', 'outliers'], level=1.,
                   only_folds=[0], environment=environment)
    source, dest = (tmp_path / name / 'scores.jsonl' for name in plan.METRIC_UNITS)
    for ds in ids:
        assert metrics.run_dataset(ds, **request, output_dir=source.parent,
                                   scores_only=True) == (3 * len(names), {})
    paper3_results.validate_result(source, 'cross:' + plan.METRICS, plan.METRICS, None, st,
                                   reduced_search_ids=ids)
    monkeypatch.setattr(metrics, 'activity_scores', lambda *a: pytest.fail('Repeated clean scores'))
    monkeypatch.setattr(metrics, 'noise_scores', lambda *a: pytest.fail('Repeated noise scores'))
    monkeypatch.setattr(metrics, 'cleanup_recovery', lambda *a: entries)
    request.update(recovery_from=source, output_dir=dest.parent)
    return source, dest, request, st, ids, data


def test_only_recovery_is_added_and_audited(comparison, monkeypatch):
    source, dest, request, st, ids, _ = comparison
    before = source.read_bytes()
    for ds in ids:
        assert metrics.run_dataset(ds, **request) == (16, {})
    monkeypatch.setattr(metrics, 'cleanup_recovery', lambda *a: pytest.fail('Repeated recovery'))
    assert metrics.run_dataset('logd', **request) == (0, {})

    def verify():
        paper3_results.validate_result(dest, 'cross:' + plan.RECOVERY, plan.RECOVERY, None, st,
                                       reduced_search_ids=ids)
    verify()
    assert source.read_bytes() == before
    lines = dest.read_text().splitlines(keepends=True)
    assert len(lines) == 64
    dest.write_text(''.join(lines[1:]))
    with pytest.raises(ValueError, match='Missing recovery'):
        verify()
    dest.write_text(''.join(lines + lines[:1]))
    with pytest.raises(ValueError, match='Unverified source'):
        verify()
    sample = json.loads(lines[0])
    sample['recovery_percent'].pop()
    dest.write_text(json.dumps(sample) + '\n' + ''.join(lines[1:]))
    with pytest.raises(ValueError, match='Incomplete'):
        metrics.run_dataset('logd', **request)
    with pytest.raises(ValueError, match='Incomplete'):
        verify()
    assert source.read_bytes() == before


def test_worker_receipt_covers_files_and_active_choices(comparison, tmp_path, monkeypatch):
    source, _, _, st, ids, _ = comparison
    (tmp_path / 'papers').mkdir()
    run = _run(tmp_path / 'papers')
    run._settings.update(st)
    monkeypatch.setattr(run, '_verified_first_folds', lambda suite: suite == ('n44',))
    monkeypatch.setattr(run, 'reduced_search_ids', lambda name: ids)
    name = 'cross:' + plan.METRICS
    dest = plan.result_file(run.root, 'paper3', name, plan.METRICS)
    dest.parent.parent.mkdir(exist_ok=True, parents=True)
    source.parent.rename(dest.parent)
    base = run.stage_of(run.row(name), 'paper3')
    unit = base['units'][plan.METRICS]
    row = run.row('cross:' + plan.RECOVERY)
    step = run.stage_of(row, 'paper3')

    def hold():
        return run.unit_hold_reason(row, step, plan.RECOVERY, clean_checked=True)

    assert (name, 'paper3', plan.METRICS) not in run.scan_disk()
    run._settings.update(st)
    run.finish_unit(name, 'paper3', plan.METRICS, 'ok')
    assert unit['status'] == 'ok', unit['error']
    assert hold() is None
    choices = Path(st['paper3']['cliff_settings'])
    config = json.loads(choices.read_text())
    choices.write_text(json.dumps(dict(coefficients=['cosine'])))
    assert 'outlier_detection_methods' in hold()
    choices.write_text(json.dumps(config))
    different = tmp_path / 'other.json'
    st['paper3']['cliff_settings'] = {plan.METRICS: str(choices), plan.RECOVERY: str(different)}
    different.write_text(json.dumps(dict(config, coefficients=['dice'])))
    assert 'Different coefficients' in hold()
    different.write_text(json.dumps(dict(config, coefficient_rules={'cosine': {'max_molecules': 5}})))
    assert 'Different coefficient_rules' in hold()
    different.write_text(json.dumps(config))
    assert hold() is None
    ids['logd'] += '_new'
    assert 'current comparison' in hold()
    ids['logd'] = ids['logd'][:-4]
    assert hold() is None
    counts = dest.with_name('logd__counts.json')
    counts.write_text(counts.read_text() + '\n')
    assert 'current comparison' in hold()
    dest.write_text(dest.read_text().replace('comparison_inputs', 'unproven'))
    run.finish_unit(name, 'paper3', plan.METRICS, 'ok')
    assert unit['status'] == 'failed' and 'Unverified comparison inputs' in unit['error']
    assert 'metric_source' not in unit


@pytest.mark.parametrize('damage', ['missing', 'invalid', 'truncated', 'duplicate'])
def test_original_scores_must_support_recovery_before_completion(comparison, damage):
    source, _, _, st, ids, _ = comparison
    lines = source.read_text().splitlines(keepends=True)
    if damage == 'truncated':
        lines[-1] = lines[-1].rstrip()
    elif damage == 'duplicate':
        lines.append(lines[0])
    else:
        record = json.loads(lines[1])
        del record['comparison_inputs']
        if damage == 'invalid':
            record['comparison_inputs'] = 'Z' * 64
        lines[1] = json.dumps(record) + '\n'
    source.write_text(''.join(lines))
    before = source.read_bytes()
    with pytest.raises(ValueError, match='ncomplete|Unverified|duplicate'):
        paper3_results.validate_result(source, 'cross:' + plan.METRICS, plan.METRICS, None,
                                       st, reduced_search_ids=ids)
    with pytest.raises(ValueError, match='ncomplete|Unverified'):
        metrics.read_done(source, require_inputs=True)
    assert source.read_bytes() == before


@pytest.mark.parametrize('name', ['ecfp4', 'base__dnn', 'base__svm'])
def test_comparison_requires_every_requested_single_even_if_counts_match(comparison, name):
    source, _, _, st, ids, _ = comparison
    data = [json.loads(line) for line in source.read_text().splitlines()]
    source.write_text(''.join(json.dumps(r) + '\n' for r in data
                              if r['hybrid'] != name or r['dataset'] != 'logd'))
    counts = source.with_name('logd__counts.json')
    saved = json.loads(counts.read_text())
    saved['0']['single'] -= 1
    counts.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='missing scores.*' + name):
        paper3_results.validate_result(source, 'cross:' + plan.METRICS, plan.METRICS, None,
                                       st, reduced_search_ids=ids)


def test_coefficient_limit_uses_whole_task_in_a_one_fold_check(comparison):
    source, _, _, st, ids, _ = comparison
    file = Path(st['paper3']['cliff_settings'])
    config = json.loads(file.read_text())
    config['coefficient_rules'] = {'cosine': {'max_molecules': 24}}
    file.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='Wrong coefficients'):
        paper3_results.validate_result(source, 'cross:' + plan.METRICS, plan.METRICS, None,
                                       st, reduced_search_ids=ids)


@pytest.mark.parametrize('damage', ['data', 'view', 'noise', 'no hash', 'same directory'])
def test_recovery_rejects_different_inputs_before_fitting(comparison, monkeypatch, damage):
    source, dest, request, st, ids, data = comparison
    if damage == 'data':
        data['groups'] = np.arange(len(data['labels']))[::-1]
    elif damage == 'view':
        data['reps']['x'][3, 1] = -1
    elif damage == 'noise':
        monkeypatch.setattr(metrics, 'inject', lambda y, g, tr, *a: (
            y[tr] - 1, tr < 5, np.ones(len(tr)), dict(corrupted_molecules=5)))
    elif damage == 'no hash':
        source.write_text(source.read_text().replace('comparison_inputs', 'old_inputs'))
    else:
        request['output_dir'] = source.parent
    before = source.read_bytes()
    monkeypatch.setattr(metrics, 'cleanup_recovery', lambda *a: pytest.fail('Unverified fit'))
    with pytest.raises(ValueError, match='Changed hybrid|Unverified comparison inputs|separate directory'):
        metrics.run_dataset('logd', **request)
    assert source.read_bytes() == before


@pytest.mark.parametrize('name,field,value,reason', [
    ('hybrid_bits', 'gap_comparison', None, 'inclusive activity gap'),
    ('hybrid__dnn', 'gap_comparison', '>', 'inclusive activity gap'),
    ('hybrid__distance1', 'provenance_downstream_model', 'svm', 'kNN distance'),
    ('hybrid__distance1', 'provenance_budget_features', 1000, 'comparison budget'),
    ('hybrid_counts__svm', 'provenance_budget_features', 2000, 'comparison budget'),
    ('hybrid_bits', 'provenance_budget_features', None, 'comparison budget'),
    ('hybrid_bits', 'comparison_inputs', None, 'Unverified comparison inputs'),
])
def test_check_definition_on_resume_audit_and_recovery(comparison, name, field, value, reason):
    source, _, request, st, ids, _ = comparison
    records = [json.loads(line) for line in source.read_text().splitlines()]
    target = next(r for r in records if r['hybrid'] == name and r['noise_condition'] is None)
    if value is None:
        del target[field]
    else:
        target[field] = value
    source.write_text(''.join(json.dumps(r) + '\n' for r in records))
    before = source.read_bytes()
    with pytest.raises(ValueError, match=reason):
        metrics.read_done(source, require_inputs=True)
    with pytest.raises(ValueError, match=reason):
        paper3_results.validate_result(source, 'cross:' + plan.METRICS, plan.METRICS, None,
                                       st, reduced_search_ids=ids)
    with pytest.raises(ValueError, match=reason):
        metrics.run_dataset('logd', **request)
    assert source.read_bytes() == before


@pytest.mark.parametrize('change', ['groups', 'features', 'injection'])
def test_original_comparison_cannot_resume_on_changed_inputs(comparison, change, monkeypatch):
    source, _, request, _, _, data = comparison
    before = source.read_bytes()
    if change == 'groups':
        data['groups'] = data['groups'][::-1]
    elif change == 'features':
        data['reps']['x'][1, 1] += 1
    else:
        monkeypatch.setattr(metrics, 'inject', lambda y, g, tr, *a: (
            y[tr] - 1, tr < 5, np.ones(len(tr)), dict(corrupted_molecules=5)))
    request.update(output_dir=source.parent, recovery_from=None, scores_only=True)
    with pytest.raises(ValueError, match='Changed hybrid'):
        metrics.run_dataset('logd', **request)
    assert source.read_bytes() == before


@pytest.mark.parametrize('failed', ['noise', 'activity', 'missing_rmse', 'distance'])
def test_failed_measurements_alone_are_retried(comparison, failed, monkeypatch, tmp_path):
    source, _, request, st, ids, _ = comparison
    dest = tmp_path / 'retry' / 'scores.jsonl'
    request.update(output_dir=dest.parent, recovery_from=None, scores_only=True)
    working = False
    calls = []
    distance = metrics.coefficients_for

    def activity(*args):
        calls.append('activity')
        scores = dict(knn_rho=.1, knn_neg_rmse=-.5, modi=.4, patterson=.5, cliff_auroc=.1,
                      violation_neg=-1, bedroc=.3, diag_ecfp_agreement=.2, n_cliffs=2)
        if failed == 'missing_rmse' and not working:
            scores['knn_neg_rmse'] = float('nan')
        return scores, {'modi': 'failure'} if failed == 'activity' and not working else {}

    def noise(*args):
        calls.append('noise')
        scores = dict(noise_detect_defined=True, noise_detect_auroc=.8,
                      noise_recovery_defined=True, noise_recovery=.6)
        return scores, {'noise_recovery': 'failure'} if failed == 'noise' and not working else {}

    def undefined(*args):
        raise ValueError('Undefined distance')

    monkeypatch.setattr(metrics, 'activity_scores', activity)
    monkeypatch.setattr(metrics, 'noise_scores', noise)
    if failed == 'distance':
        monkeypatch.setattr(metrics, 'coefficients_for', lambda *a, **k: ('continuous', {'cosine': undefined}))
    wrote, refused = metrics.run_dataset('logd', **request)
    assert refused
    assert wrote == {'noise': 8, 'distance': 0}.get(failed, 16)
    assert len(metrics.read_done(dest, require_inputs=True)) == wrote
    old = dest.read_bytes() if wrote else b''
    working = True
    calls.clear()
    monkeypatch.setattr(metrics, 'coefficients_for', distance)
    # Detector and cleanup choices are independent of the original scores.
    Path(st['paper3']['cliff_settings']).write_text(json.dumps(dict(coefficients=['cosine'])))
    assert metrics.run_dataset('logd', **request) == (24 - wrote, {})
    assert len(calls) == 24 - wrote
    assert dest.read_bytes().startswith(old)
    assert len(metrics.read_done(dest, require_inputs=True)) == 24
    assert metrics.run_dataset('logd', **request) == (0, {})
    assert len(calls) == 24 - wrote
    assert not dest.with_name('logd__refused.json').exists()
    assert len(list(dest.parent.glob('logd__refused.json.*.resolved'))) == 1
