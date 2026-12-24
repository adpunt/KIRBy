"""Exercise the exact saved inputs used by the Papers similarity summary."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.papers import additional_search as additional
from experiments.papers import paper3_results as check
import _papers_similarity_fixture as example


TASK = 'logd'
IDENTITY = 'a' * 64
SETTINGS = dict(n_outer_folds=5, paper3_smoke=True, paper3=dict(s05_selection='training'))


@pytest.fixture
def results(tmp_path):
    from experiments._shared import FULL_BUDGETS, DISTANCE_BUDGETS
    from experiments.papers import plan, augmentation
    from experiments.similarity import s05_knn_prediction as s05
    from experiments.similarity.similarity_helpers import knn_axes
    models, axes = plan._registered_models(TASK), knn_axes(None, 40)
    names = augmentation.views_for(TASK)['general']
    for experiment in check._SUMMARY_INPUTS:
        directory = tmp_path / experiment
        directory.mkdir()
        result = dict(prediction_task=TASK, result_status='ok', models=models, n_outer_folds=5,
                      input_fingerprint=dict(n_splits=5, labels_hash=11, groups_hash=22))
        if experiment.startswith('s02'):
            result.update(knn_axes=axes, weight_methods=['lightgbm_gain'],
                          budgets=dict(general=FULL_BUDGETS, distance=DISTANCE_BUDGETS),
                          folds=[example.geometry(models, axes, FULL_BUDGETS, DISTANCE_BUDGETS, names)])
        elif experiment.startswith('s05'):
            result['paper3_settings'] = dict(KIRBY_S05_SELECTION='training', KIRBY_PAPER3_SMOKE='1')
            result.update(knn_settings=axes, selection='training', options=None, metric='rmse',
                          lower_is_better=True, per_fold={'0': example.neighbours(models, axes, names)})
            s05._summarise(result, 5, axes, True, 'rmse', quiet=True)
        else:
            budgets = sorted(set(FULL_BUDGETS) | set(DISTANCE_BUDGETS))
            fold = example.dimensions(fold_i=0, train_idx=range(32), val_idx=range(32, 40),
                                      models=models, gen_budgets=budgets, axes=axes)
            result.update(folds=[fold], reduced_search_id=IDENTITY, models=models,
                          knn_axes=axes, general_budgets=budgets, distance_budgets=budgets)
        (directory / f'{TASK}.json').write_text(json.dumps(result))
    return tmp_path


def test_summary_requires_unchanged_input_files_and_search_identity(results):
    assert additional.mode('paper3', 's09', TASK) == additional.EXTRA
    values, evidence = check.similarity_inputs(results, TASK, SETTINGS, IDENTITY)
    assert set(values) == set(check._SUMMARY_INPUTS)
    path = results / 's09_cross_dataset_summary' / f'{TASK}.json'
    summary = dict(prediction_task=TASK, per_dataset={TASK: {'example': 1}}, table=[], **evidence)

    def verify(record):
        check.validate_result(path, TASK, 's09', record, SETTINGS, reduced_search_ids={TASK: IDENTITY})

    verify(summary)
    with pytest.raises(ValueError, match='S05 binary and count'):
        verify(dict(summary, s05_distances={}))
    changed = dict(SETTINGS, paper3=dict(s05_selection='equal',
                                        s05_options=['distance_hybrid', 'similarity_hybrid']))
    with pytest.raises(ValueError, match='KIRBY_S05_SELECTION'):
        check.validate_result(path, TASK, 's09', summary, changed, reduced_search_ids={TASK: IDENTITY})
    with pytest.raises(ValueError, match='KIRBY_S05_SELECTION'):
        check.similarity_inputs(results, TASK, changed, IDENTITY)
    with pytest.raises(ValueError, match='no longer matches'):
        verify(dict(summary, reduced_search_id='b' * 64))
    input_path = results / check._SUMMARY_INPUTS[1] / f'{TASK}.json'
    input_path.write_text(input_path.read_text() + '\n')
    with pytest.raises(ValueError, match='no longer matches'):
        verify(summary)


def test_summary_checks_training_choice_and_saved_s05_readings(results):
    from experiments.similarity import s05_knn_prediction as s05
    from experiments.papers import similarity_scores

    data, _ = check.similarity_inputs(results, TASK, SETTINGS, IDENTITY)
    geometry, knn = (data[name] for name in check._SUMMARY_INPUTS[:2])
    comp = next(iter(geometry['folds'][0]['comparisons'].values()))
    comp['rows'][0]['single_rep'] = 'wrong'
    with pytest.raises(ValueError, match='training winner'):
        similarity_scores.check_result(TASK, 's02', geometry, [0])
    knn['selected_comparison'][0]['single'] = 'wrong'
    with pytest.raises(ValueError, match='selected_comparison'):
        similarity_scores.check_result(TASK, 's05', knn, [0])
    knn['selection'], knn['options'] = 'equal', ['distance_hybrid', 'similarity_hybrid']
    knn['paper3_settings'].update(KIRBY_S05_SELECTION='equal', KIRBY_S05_OPTIONS=','.join(knn['options']))
    knn['per_fold'] = {str(i): dict(knn['per_fold']['0'], fold=i) for i in range(5)}
    s05._summarise(knn, 5, knn['knn_settings'], True, 'rmse', quiet=True)
    similarity_scores.check_result(TASK, 's05', knn, range(5))
    assert all(r['option_counts'] == {'single': 72, 'hybrid': 72} for r in knn['selected_comparison'])
    knn['fold_reselection_result']['knn']['delta'] = 1.
    with pytest.raises(ValueError, match='fold_reselection_result'):
        similarity_scores.check_result(TASK, 's05', knn, range(5))


@pytest.mark.parametrize('change', ['wrong_group', 'wrong_labels', 'missing_id', 'unexpected_id',
                                    'wrong_fold', 'failed', 'missing_file'])
def test_incomplete_or_changed_summary_inputs_do_not_run(results, change):
    experiment = check._SUMMARY_INPUTS[1 if change == 'unexpected_id' else 2]
    path = results / experiment / f'{TASK}.json'
    data = json.loads(path.read_text())
    if change == 'missing_file':
        path.rename(path.with_suffix('.previous'))
    else:
        if change == 'wrong_group':
            data['input_fingerprint']['groups_hash'] = 23
        if change == 'wrong_labels':
            data['input_fingerprint']['labels_hash'] = 12
        if change == 'missing_id':
            data.pop('reduced_search_id')
        if change == 'unexpected_id':
            data['reduced_search_id'] = IDENTITY
        if change == 'wrong_fold':
            data['folds'][0]['fold'] = 1
        if change == 'failed':
            data['result_status'] = 'failed'
        path.write_text(json.dumps(data))
    with pytest.raises((ValueError, FileNotFoundError)):
        check.similarity_inputs(results, TASK, SETTINGS, IDENTITY)
