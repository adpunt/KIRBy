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


def test_checkpoint_rechecked_and_review_reads_only_current_scores(tmp_path, monkeypatch):
    from experiments.papers import plan
    path, summary, items = example(tmp_path)
    monkeypatch.setattr(plan, 'PAPER3_DATASETS', ['logd'])
    monkeypatch.setattr(plan, 'CHECKPOINT', ['logd'])
    monkeypatch.setattr(plan, '_paper3_noise_units', lambda ds, exps: ['n44__gaussian'])
    monkeypatch.setattr(plan, 'result_file', lambda *args: path)
    path.write_text(json.dumps(summary))
    (tmp_path / 'RUN_SETTINGS.json').write_text('{}')
    ledger = tmp_path / 'ledger.json'
    step = dict(name='paper3', units={'n44__gaussian': {'status': 'failed'}})
    state = dict(checkpoint=True, rows={'logd': dict(stages=[step])})
    ledger.write_text(json.dumps(state))
    with pytest.raises(ValueError, match='incomplete'):
        list(review.current_scores(tmp_path))
    step['units']['n44__gaussian'].update(status='ok', verified_fold0=True)
    ledger.write_text(json.dumps(state))
    check.score_file(path, summary).write_text(''.join(json.dumps(r) + '\n' for r in items))
    path.with_suffix('.old.rows.jsonl').write_text('invalid')
    assert len(list(review.current_scores(tmp_path))) == 4
    (tmp_path / 'RUN_SETTINGS.json').write_text('{"paper3_smoke":true}')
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
    metadata['database_disagreement'] = {}
    real.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='incomplete real-noise'):
        check.validate_result(path, 'logd', 'n45__gaussian', [0], summary)


def test_structure_index_checks_real_parts_and_their_folds(tmp_path):
    _, summary, _ = example(tmp_path)
    path = tmp_path / 'n46_structure_specific_fixes' / 'logd.json'
    path.parent.mkdir()
    index = dict(result_layout=check.LAYOUT_SUFFIX, result_status='ok',
                 input_fingerprint=dict(labels_hash=10, n_splits=5),
                 conditions_written=dict.fromkeys(check.STRUCTURE))
    for name in check.STRUCTURE:
        part = path.with_name(f'logd__{name}.json')
        data = dict(summary, experiment=path.parent.name)
        if name == 'sources':
            data['noise_condition'] = name
            check.score_file(part, data).write_text('data')
        else:
            data.pop('noise_condition')
            data['not_applicable'] = {name: {'absent': 1}}
        part.write_text(json.dumps(data))
    check.validate_result(path, 'logd', 'n46', [0], index)
    with pytest.raises(ValueError, match='wrong requested folds'):
        check.validate_result(path, 'logd', 'n46', [1, 2, 3, 4], index)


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
