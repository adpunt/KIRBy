"""Paper 3 settings reported from synthetic files without creating a ledger."""
from copy import deepcopy
import json

import pytest

from experiments import decided_grid
from experiments.cliffs import settings as cliffs
from experiments.papers import paper3_settings, plan


def _write(path, **values):
    path.write_text(json.dumps(values))
    return str(path)


@pytest.fixture
def files(tmp_path, monkeypatch):
    default = tmp_path / 'CLIFF_SETTINGS.json'
    _write(default, held_out_cliff_rule=['same_as_training'], definition_scope=['per_fold'])
    monkeypatch.setattr(cliffs, 'SETTINGS_FILE', default)
    monkeypatch.setenv('KIRBY_CLIFF_SETTINGS', _write(tmp_path / 'other.json',
                                                      coefficients=['ignored_environment']))
    monkeypatch.setattr(decided_grid, 'decided_models', lambda task: ['dnn', 'svm'])
    return default


def test_closed_steps_and_duplicates_do_not_hide_settings(files):
    settings = dict(open={'paper3': False, 'paper3_noise_rest': False}, paper3={})
    original = deepcopy(settings)
    before = {p: p.read_bytes() for p in files.parent.iterdir()}
    tasks = [*plan.CHECKPOINT, 'logd', 'humanness_therapeutic']
    lines = paper3_settings.report(settings, tasks)
    assert isinstance(lines, list)
    text = '\n'.join(lines)
    assert text.count(str(files)) == 1
    assert '4 of 4 prediction tasks' in text
    assert 'hybrid_metric_scores, hybrid_metric_recovery' in text
    assert 'cliff_experiments | unset' in lines
    for key in ('metric_folds', 'metric_repetitions', 'coefficients',
                'outlier_detection_methods', 'label_handling_methods', 'recovery_inner_folds',
                's05_selection', 'importance_exponent', 'weight_convention'):
        assert key + ' unset' in text
    assert 'C2 held_out_cliff_rule same_as_training' in text
    assert 'n44 cutoff_sweep | unset' in text
    assert 'n44 variant_cleanups | unset' in text
    assert 'unset | worker uses neighbors' in text
    assert 'ignored_environment' not in text and 'approved' not in text.lower()
    assert sum(s.startswith('s05 |') for s in lines) == 1
    assert sum(s.startswith('hybrid_roles |') for s in lines) == 1
    assert paper3_settings.report(dict(settings, open={'paper3': True}), reversed(tasks)) == lines
    assert paper3_settings.report(settings, ['humanness_therapeutic']) == []
    assert original == settings and before == {p: p.read_bytes() for p in files.parent.iterdir()}


def test_task_and_comparison_files_resolve_separately(files, tmp_path):
    local = _write(tmp_path / 'logd.json', held_out_cliff_rule=['two_similar_training_molecules'],
                   coefficients=['cosine'], definition_scope='per_fold',
                   representations=['hybrid_bits', 'hybrid_counts'],
                   outlier_detection_methods='neighbor_residual', label_handling_methods=['remove'],
                   cliff_aware_cleanup_model_inputs=['hybrid'])
    comparison = _write(tmp_path / 'scores.json', coefficients=['cosine'])
    recovery = _write(tmp_path / 'recovery.json', coefficients=['cosine'],
                      coefficient_rules={'cosine': {'max_molecules': 5000}},
                      outlier_detection_methods=['random'], label_handling_methods='downweight',
                      recovery_inner_folds=3)
    options = dict(metric_folds=5, metric_repetitions=3,
                   cliff_experiments=['definition_agreement', 'cliff_aware_cleanup'],
                   cliff_settings={'logd': local, plan.METRICS: comparison, plan.RECOVERY: recovery})
    text = '\n'.join(paper3_settings.report({'paper3': options}, plan.CHECKPOINT))
    assert 'metric_folds 5 | metric_repetitions 3' in text
    assert 'definition_agreement, cliff_aware_cleanup | also requires cliff_sets' in text
    assert f'Cliff file | logd | {local}' in text
    assert f'Cliff file | all except logd | {files}' in text
    assert f'Cliff file | hybrid_metric_scores | {comparison}' in text
    assert f'Cliff file | hybrid_metric_recovery | {recovery}' in text
    assert 'C2 held_out_cliff_rule two_similar_training_molecules' in text
    assert 'cliff_aware_cleanup_model_inputs hybrid' in text
    assert 'M outlier_detection_methods neighbor_residual | L label_handling_methods remove' in text
    assert 'M outlier_detection_methods random | L label_handling_methods downweight' in text
    assert 'recovery_inner_folds 3' in text and 'Different coefficient_rules' in text


def test_similarity_values_group_tasks_and_ignore_unused_options(files):
    options = dict(cliff_experiments=[], s05_selection={'qm9': 'training', 'caco2': 'equal'},
                   s05_options={'qm9': ['ignored'], 'caco2': ['distance_hybrid', 'similarity_hybrid']},
                   importance_exponent={'qm9': 0, 'caco2': 0}, weight_convention='raw',
                   hybrid_roles={'logd': dict(hybrid_bits='both', hybrid_counts__dnn='configuration',
                                              hybrid_counts__svm='neighbors')})
    lines = paper3_settings.report({'paper3': options}, ['caco2', 'logd', 'qm9'])
    assert 'cliff_experiments | none selected' in lines
    assert 's05 | qm9 | s05_selection training' in lines
    assert 's05 | caco2 | s05_selection equal | s05_options distance_hybrid, similarity_hybrid' in lines
    assert 's05 | logd | s05_selection unset' in lines
    assert 's10 | all except logd | importance_exponent 0 | weight_convention raw' in lines
    assert any(s.startswith('hybrid_roles | logd | hybrid_bits both') and
               'hybrid_counts__dnn configuration' in s for s in lines)
    assert 'ignored' not in '\n'.join(lines)


def test_cutoff_and_variant_selections_are_separate(files, tmp_path):
    source = _write(tmp_path / 'variants.json', cliff_definitions='all', results=[
        dict(method='neighbor_residual/remove', dataset='logd', condition='gaussian')])
    options = dict(variant_cleanups=source, cutoff_sweep=dict(
        fold=3, conditions=['gaussian', 'uniform'], levels=[.25], cleanups=['remove']))
    tasks = ['herg', 'logd']
    lines = paper3_settings.report({'paper3': options}, tasks)
    assert 'n44 cutoff_sweep | herg | fold 3 | conditions uniform | levels 0.25 | cleanups remove' in lines
    assert 'n44 cutoff_sweep | logd | fold 3 | conditions gaussian | levels 0.25 | cleanups remove' in lines
    assert f'n44 variant_cleanups | {source} | cliff_definitions all | methods neighbor_residual/remove' in lines
    assert 'n44 variant_cleanups | logd | conditions gaussian' in lines
    options['variant_cleanups'] = str(tmp_path / 'missing.json')
    lines = paper3_settings.report({'paper3': options}, tasks)
    assert any(s.startswith('Check variant_cleanups') for s in lines)
    assert any(s.startswith('n44 cutoff_sweep | logd') for s in lines)


def test_bad_or_framework_only_files_do_not_hide_other_choices(files, tmp_path):
    candidate = _write(tmp_path / 'f42_cliff_coefficient_candidates.json',
                       five_test_configurations={'prediction_cleanup': 'oof_smooth'})
    options = dict(cliff_settings={'logd': candidate, 'herg_ki': str(tmp_path / 'missing.json')},
                   hybrid_roles={'logd': {'hybrid_bits': 'both'}}, s05_selection='equal',
                   metric_folds={'logd': 3}, weight_convention='invalid')
    text = '\n'.join(paper3_settings.report({'paper3': options}, plan.CHECKPOINT))
    assert 'Framework settings only' in text and 'five_test_configurations is for checks only' in text
    assert 'Missing cliff settings' in text and 's05_options unset' in text
    assert 'Check hybrid_roles' in text and 'worker uses neighbors' in text
    assert 'metric_folds must be a positive integer' in text
    assert 'weight_convention must be' in text
