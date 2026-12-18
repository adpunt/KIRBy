"""Checks using synthetic ledger files and held-out scores, without any model fits."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.papers import check_noise as check
from experiments.papers import review_fold0 as review


def record(**changes):
    result = dict(dataset='logd', experiment='n44', noise_condition='gaussian', level=1.,
                  fold=0, draw=0, model='svm', model_input='hybrid', metric='rmse',
                  lower_is_better=True, method='a/b', method_setting='x',
                  similarity_setting='plain', score_D=2., score_Dprime=1.5)
    return dict(result, **changes)


def test_same_labels_across_experiments_and_separate_repetitions():
    records = [record(), record(experiment='n47', model='dnn', score_D=1., score_Dprime=None),
               record(draw=1), record(fold=2, score_D=.1),
               record(condition='gaussian', method='a/b__shuffled_twin', score_D=.1),
               record(_training='different', score_D=.1, score_Dprime=None)]
    result, = review.scores(records, {'logd': {'svm': {'rmse': .7}}})
    first, second = result['repetitions']
    assert first['untreated_model'] == 'dnn' and first['gain'] == -.5
    assert second['gain'] == .5 and second['smaller_than_refit']
    assert result['ever_raised_top'] and result['gain'] == 0


def test_higher_metric_and_separate_settings():
    pair = [record(metric='auc', lower_is_better=False, score_D=.7, score_Dprime=score,
                   method_setting=setting) for setting, score in [('a', .8), ('b', .6)]]
    first, second = review.scores(pair, {})
    assert first['ever_raised_top'] and not second['ever_raised_top']


def example(tmp_path):
    path = tmp_path / 'n44_detect_and_clean' / 'logd__gaussian.json'
    path.parent.mkdir()
    summary = dict(experiment=path.parent.name, result_layout='three_chains_2026-10-30' + check.LAYOUT_SUFFIX,
                   result_status='ok', input_fingerprint=dict(only_folds=[0], labels_hash=10,
                       groups_hash=91, n_splits=5, n_samples=6000),
                   n_folds=5, folds_run=[0], levels=[0., 1.], noise_condition='gaussian',
                   draws_per_nonzero_level=3, metric='rmse', lower_is_better=True,
                   similarity={'rows_on_disk_at_start': 1, 'rows_written_this_run': 3})
    summary['passes'] = sorted(check.expected_passes(summary))
    items = [record(level=level, draw=rep) for level, rep in summary['passes']]
    return path, summary, items


@pytest.mark.parametrize('bad', [dict(result_layout='old'), dict(folds_run=[1]),
                                 dict(dataset='qm9'), dict(levels=[0, .5]),
                                 dict(passes=[[0, 0]]), dict(noise_condition='uniform'),
                                 dict(skipped=True), dict(errors={'inject|level=1': {}})])
def test_reject_incomplete_or_stale_results(tmp_path, bad):
    path, summary, items = example(tmp_path)
    check.score_file(path, summary).write_text(''.join(json.dumps(r) + '\n' for r in items))
    check.validate_result(path, 'logd', 'n44__gaussian', [0], summary)
    with pytest.raises(ValueError):
        check.validate_result(path, 'logd', 'n44__gaussian', [0], dict(summary, **bad))


def test_missing_or_wrong_scores(tmp_path):
    path, summary, items = example(tmp_path)
    with pytest.raises(ValueError, match='missing held-out'):
        check.validate_result(path, 'logd', 'n44__gaussian', [0], summary)
    for bad in [items[:-1], items[:-1] + [record()], [record(fold=1)], [record(dataset='qm9')]]:
        check.score_file(path, summary).write_text(''.join(json.dumps(r) + '\n' for r in bad))
        with pytest.raises(ValueError):
            list(review._records(path, 'logd', 'n44', 'gaussian', summary))


@pytest.mark.parametrize('fragment', [b'{"fold":', b'{"fold":\n', b'{"broken":"\xc3'])
def test_interrupted_rows_block_resume_and_completion_without_modification(tmp_path, fragment):
    from experiments.noise import d_vs_dprime as rows
    path, summary, items = example(tmp_path)
    source = check.score_file(path, summary)
    prefix = json.dumps(items[0]).encode() + b'\n'
    source.write_bytes(prefix + fragment)
    checks = [
        lambda: rows.done_keys(source),
        lambda: check.validate_result(path, 'logd', 'n44__gaussian', [0], summary),
        lambda: list(review._records(path, 'logd', 'n44', 'gaussian', summary)),
    ]
    if not fragment.endswith(b'\n'):
        checks.append(lambda: rows.append_rows(source, items[1:]))
    for inspect in checks:
        with pytest.raises(ValueError, match=f'byte offset {len(prefix)}') as err:
            inspect()
        assert str(source) in str(err.value)
        assert source.read_bytes() == prefix + fragment


def test_read_only_check_and_resume_with_complete_unterminated_last_row(tmp_path):
    from experiments.noise import d_vs_dprime as rows
    path, summary, items = example(tmp_path)
    source = check.score_file(path, summary)
    items[1]['method_setting'] = 'a' * 20000
    prefix = b'\n'.join(json.dumps(r).encode() for r in items[:2])
    source.write_bytes(prefix)
    assert len(rows.done_keys(source)) == 2
    rows.check_jsonl_tail(source)
    assert source.read_bytes() == prefix
    rows.append_rows(source, items[2:])
    assert source.read_bytes().startswith(prefix + b'\n')
    assert list(rows.jsonl_records(source)) == items
    check.validate_result(path, 'logd', 'n44__gaussian', [0], summary)


def test_resume_checkpoint_preserves_valid_last_record_and_refuses_partial_one(tmp_path):
    from experiments.noise.n07_remediation import FoldCheckpoint
    args = tmp_path, 'n45_detector_grading', 'logd', 'gaussian'
    first = FoldCheckpoint(*args)
    path = Path(first.path)
    path.parent.mkdir()
    original = json.dumps(dict(ckpt_key=[0], value='first', fingerprint=None)).encode()
    path.write_bytes(original)
    resumed = FoldCheckpoint(*args)
    assert resumed.get([0]) == 'first' and path.read_bytes() == original
    resumed.put([1], 'second')
    assert path.read_bytes().startswith(original + b'\n')
    assert FoldCheckpoint(*args).get([1]) == 'second'
    prefix = path.read_bytes()
    broken = prefix + b'{"ckpt_key":'
    path.write_bytes(broken)
    with pytest.raises(ValueError, match=f'byte offset {len(prefix)}') as err:
        FoldCheckpoint(*args)
    assert str(path) in str(err.value)
    assert path.read_bytes() == broken


def test_checkpoint_rechecked_and_review_reads_only_current_scores(tmp_path, monkeypatch):
    from experiments.papers import plan, ledger as papers
    from test_papers_fold0_integrity import save_fits
    path, summary, items = example(tmp_path)
    monkeypatch.setattr(plan, 'PAPER3_DATASETS', ['logd'])
    monkeypatch.setattr(plan, 'CHECKPOINT', ['logd'])
    monkeypatch.setattr(plan, '_paper3_noise_units', lambda ds, exps: ['n44__gaussian'])
    monkeypatch.setattr(plan, 'result_file', lambda *args: path)
    ids = {'logd': 'current'}
    monkeypatch.setattr(papers.PapersLedger, 'reduced_search_ids', lambda self, ds: ids)
    summary['input_fingerprint']['reduced_search_ids'] = dict(ids)
    roles = papers.hybrid_roles('logd', {})
    summary['input_fingerprint']['noise_hybrid_roles'] = roles
    fits, items = save_fits(path, 'logd', 'n44', summary, items)
    (tmp_path / 'RUN_SETTINGS.json').write_text('{}')
    ledger = tmp_path / 'ledger.json'
    step = dict(name='paper3', units={'n44__gaussian': {'status': 'failed'}})
    state = dict(checkpoint=True, rows={'logd': dict(stages=[step])})
    ledger.write_text(json.dumps(state))
    with pytest.raises(ValueError, match='incomplete'):
        list(review.current_scores(tmp_path))
    unit = step['units']['n44__gaussian']
    unit.update(status='ok', verified_fold0=True)
    for value in (None, 'previous'):
        if value:
            unit['reduced_search_id'] = value
        ledger.write_text(json.dumps(state))
        with pytest.raises(ValueError, match='reduced search settings in the ledger'):
            list(review.current_scores(tmp_path))
    unit['reduced_search_id'] = ids['logd']
    ledger.write_text(json.dumps(state))
    check.score_file(path, summary).write_text(''.join(json.dumps(r) + '\n' for r in items))
    path.with_suffix('.old.rows.jsonl').write_text('invalid')
    with pytest.raises(ValueError):
        list(review.current_scores(tmp_path))
    sidecar = Path(str(check.score_file(path, summary)) + '.reduced')
    sidecar.write_text(json.dumps(ids))
    with pytest.raises(ValueError, match='hybrid roles'):
        list(review.current_scores(tmp_path))
    sidecar.write_text(json.dumps(dict(reduced_search_ids=ids, only_folds=[0], noise_hybrid_roles=roles)))
    with pytest.raises(ValueError, match='changed fold 0 files'):
        list(review.current_scores(tmp_path))
    unit['noise_files'] = {p.name: check._revision(p) for p in (path, check.score_file(path, summary), sidecar, fits)}
    unit['noise_training'] = [10, 91, 5]
    ledger.write_text(json.dumps(state))
    assert len(list(review.current_scores(tmp_path))) == len(items)
    (tmp_path / 'RUN_SETTINGS.json').write_text(json.dumps(dict(
        paper3=dict(hybrid_roles={'logd': dict(roles, hybrid_bits='both')}))))
    with pytest.raises(ValueError, match='noise_hybrid_roles'):
        list(review.current_scores(tmp_path))
    (tmp_path / 'RUN_SETTINGS.json').write_text('{}')
    ids['logd'] = 'changed'
    with pytest.raises(ValueError, match='reduced search settings'):
        list(review.current_scores(tmp_path))
    for flag in ('paper3_smoke', 'worker_smoke'):
        (tmp_path / 'RUN_SETTINGS.json').write_text(json.dumps({flag: True}))
        with pytest.raises(ValueError, match='crash check'):
            list(review.current_scores(tmp_path))


def test_gaussian_detector_grading_requires_real_noise_file(tmp_path):
    _, summary, _ = example(tmp_path)
    path = tmp_path / 'n45_detector_grading' / 'logd__gaussian.json'
    path.parent.mkdir()
    summary.update(experiment=path.parent.name, units_computed_this_run=4,
                   summary={'ceiling': {'0': {}, '1': {}}}, similarity={})
    real = path.with_name('logd__real_noise.json')
    with pytest.raises(FileNotFoundError):
        check.validate_result(path, 'logd', 'n45__gaussian', [0], summary)
    metadata = dict(experiment=path.parent.name, input_fingerprint=summary['input_fingerprint'],
                    database_disagreement={'skipped': True}, curator_flag={'skipped': True})
    real.write_text(json.dumps(metadata))
    check.validate_result(path, 'logd', 'n45__gaussian', [0], summary)
    with pytest.raises(ValueError, match='expected rmse'):
        check.validate_result(path, 'logd', 'n45__gaussian', [0], dict(summary, metric='mae'), first_files={})
    metadata['database_disagreement'] = {}
    real.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='incomplete real-noise'):
        check.validate_result(path, 'logd', 'n45__gaussian', [0], summary)


def test_structure_index_checks_real_parts_and_their_folds(tmp_path):
    _, summary, _ = example(tmp_path)
    path = tmp_path / 'n46_structure_specific_fixes' / 'logd.json'
    path.parent.mkdir()
    index = dict(result_layout=check.LAYOUT_SUFFIX, result_status='ok',
                 input_fingerprint=dict(labels_hash=10, groups_hash=91, n_splits=5),
                 conditions_written=dict.fromkeys(check.STRUCTURE))
    for name in check.STRUCTURE:
        part = path.with_name(f'logd__{name}.json')
        data = dict(summary, experiment=path.parent.name)
        if name == 'sources':
            data['noise_condition'] = name
            check.score_file(part, data).write_text(json.dumps(record()))
        else:
            data.pop('noise_condition')
            data['not_applicable'] = {name: {'absent': 1}}
        part.write_text(json.dumps(data))
    check.validate_result(path, 'logd', 'n46', [0], index)
    with pytest.raises(ValueError, match='wrong requested folds'):
        check.validate_result(path, 'logd', 'n46', [1, 2, 3, 4], index)
    for name in check.STRUCTURE:
        part = path.with_name(f'logd__{name}.json')
        original = part.read_text()
        for key in ('labels_hash', 'groups_hash', 'n_splits'):
            data = json.loads(original)
            data['input_fingerprint'][key] += 1
            part.write_text(json.dumps(data))
            with pytest.raises(ValueError, match='inconsistent training'):
                check.validate_result(path, 'logd', 'n46', [0], index)
        part.write_text(original)


@pytest.mark.parametrize('field', ['labels_hash', 'groups_hash', 'n_splits'])
def test_n47_original_training_data_must_match(tmp_path, field):
    _, summary, _ = example(tmp_path)
    path = tmp_path / 'n47_noise_measurements' / 'logd__gaussian.json'
    path.parent.mkdir()
    summary['experiment'] = path.parent.name
    part = path.with_name('logd__labels_as_delivered.json')
    detail = dict(summary, noise_condition='labels_as_delivered',
                  input_fingerprint=dict(summary['input_fingerprint']))
    for file, data in ((part, detail), (path, summary)):
        file.write_text(json.dumps(data))
        check.score_file(file, data).write_text(json.dumps(record()))
    check.validate_result(path, 'logd', 'n47__gaussian', [0], summary)
    detail['input_fingerprint'][field] += 1
    part.write_text(json.dumps(detail))
    with pytest.raises(ValueError, match='inconsistent training'):
        check.validate_result(path, 'logd', 'n47__gaussian', [0], summary)


def test_compare_on_disk_preserves_duplicate_gains(tmp_path):
    records = [record(method=m) for m in ('a', 'b')]
    first, second = review.scores(records, {}, tmp_path / 'results.db')
    assert first['ever_raised_top'] and second['ever_raised_top']
    assert second['identical_scores']['method'] == 'a'


def test_registered_metrics_match_noise_experiment_metrics():
    from experiments.papers import plan
    from experiments.dataset_policy import DATASET_REGISTRY_DATA
    from experiments._shared import get_domain_metric
    for ds in plan.PAPER3_DATASETS:
        info = DATASET_REGISTRY_DATA[ds]
        metric, _, lower = get_domain_metric(dict(dataset_name=ds, task_type=info.task_type,
                                                   domain=info.domain))
        assert (metric, lower) == (info.metric, info.lower_is_better), ds


def test_model_support_missing_repetition_and_refusal_do_not_prompt_removal(tmp_path):
    path, summary, _ = example(tmp_path)
    items = [record(level=0), record(score_Dprime=2.1),
             record(draw=1, score_Dprime=float('nan'), dprime_not_run='no fit'),
             record(draw=2, method='other', score_Dprime=1.8)]
    check.score_file(path, summary).write_text(''.join(json.dumps(r) + '\n' for r in items))
    measured = review.scores(review._records(path, 'logd', 'n44', 'gaussian', summary), {})
    result = next(item for item in measured if item['level'] == 1 and item['method'] == 'a/b')
    assert result['expected_repetitions'] == 3 and result['measured_repetitions'] == 1
    assert result['missing_repetitions'] == [1, 2]
    assert result['recommendation'] is None and not result['complete']
    assert result['support'][0]['scores'][1]['unavailable'] == 'no fit'
    json.dumps(result, allow_nan=False)


def test_unavailable_setting_is_reported_without_a_score_or_recommendation():
    result, = review.scores([record(score_Dprime=float('nan'), dprime_not_run='not applicable')], {})
    assert result['recommendation'] is None and result['ever_raised_top'] is None
    assert result['measured_repetitions'] == 0 and result['gain'] is None
    json.dumps(result, allow_nan=False)


def test_repeated_measurement_builds_and_grading_sets_have_separate_references(tmp_path):
    path, summary, _ = example(tmp_path)
    summary.update(experiment='n46_structure_specific_fixes', label_builds=['single', 'averaged'],
                   n19_draws=3, row_noise_condition='real_replicate_disagreement')
    items = [record(experiment='n46', noise_condition='real_replicate_disagreement', level=None,
                    method=method, method_setting=setting, score_D=score, score_Dprime=score - .1)
             for method, setting, score in [('repeats_n19/x', 'label_build=single', 2.),
                                            ('repeats_n19/y', 'label_build=single|against=x', 1.9),
                                            ('repeats_n19/y', 'label_build=averaged', 1.6),
                                            ('repeats_n29/x', 'ridge_alpha=1', .8)]]
    check.score_file(path, summary).write_text(''.join(json.dumps(r) + '\n' for r in items))
    measured = review.scores(review._records(path, 'logd', 'n46', 'repeat_measurements', summary), {})
    references = {item['method_setting']: item['untreated'] for item in measured}
    assert references == {'label_build=single': 1.9, 'label_build=single|against=x': 1.9,
                          'label_build=averaged': 1.6, 'ridge_alpha=1': .8}


def test_seed_comparison_reports_paired_dnn_change_separately_from_supplied_spread():
    entries = [record(experiment='n43', method='n40/seed_one', method_setting='seeds=1',
                      model=m, score_Dprime=score) for m, score in [('dnn', 2.3), ('lightgbm', 1.7)]]
    result, = review.scores(entries, {'logd': {'dnn': {'rmse': .2}}})
    assert result['role'] == 'seed comparison' and result['recommendation'] is None
    dnn, tree = result['support']
    assert dnn['refit_spread'] == .2 and tree['refit_spread'] is None
    assert dnn['scores'][0]['absolute_refit_difference'] == pytest.approx(.3)
    assert 'absolute_refit_difference' not in tree['scores'][0]
    with pytest.raises(ValueError, match='Invalid refit spread'):
        list(review.scores(entries, {'logd': {'dnn': {'rmse': -1}}}))


def test_controls_match_same_model_input_setting_and_repetition():
    entries = [record(model_input='base_1', score_Dprime=1.8), record(score_Dprime=1.9)]
    for suffix, score in [('__shuffled_twin', .1), ('__shuffled_scores_twin', .2), ('__random_twin', .3)]:
        entries.append(record(method='a/b' + suffix, score_Dprime=score))
    result, = review.scores(entries, {})
    assert result['treated'] == 1.8 and result['gain'] == pytest.approx(.2)
    first, second = result['support']
    assert 'controls' not in first['scores'][0]
    assert second['scores'][0]['controls'] == {
        'shuffled_scores_twin': .2, 'shuffled_twin': .1, 'random_twin': .3}
    for method in ('n44/random/remove', 'censoring/per_molecule_lift_shuffled',
                   'real_censoring/not_at_floor_control'):
        control, = review.scores([record(method=method, score_Dprime=3.)], {})
        assert control['role'] == 'control' and control['recommendation'] is None


def test_random_retention_control_uses_best_of_twenty_per_model(tmp_path):
    path, summary, _ = example(tmp_path)
    summary.update(experiment='n47_noise_measurements', n27={'repeats': 20},
                   similarity={'rows_written_this_run': 39})
    entries = [record(experiment='n47', method='n27_removal_cost', method_setting=f'share=0.9|draw=r{i}',
                      model=m, noise_condition='none', level=None, draw=i, score_Dprime=2. - i / 100)
               for m, n in [('svm', 20), ('dnn', 19)] for i in range(n)]
    check.score_file(path, summary).write_text(''.join(json.dumps(r) + '\n' for r in entries))
    result, = review.scores(review._records(path, 'logd', 'n47', 'labels_as_delivered', summary), {})
    dnn, svm = result['support']
    assert result['role'] == 'control' and result['recommendation'] is None
    assert result['method_setting'] == 'share=0.9'
    assert 'best_of_20' not in dnn and dnn['missing_repetitions'] == [19]
    assert svm['best_of_20'] == pytest.approx(1.81)
