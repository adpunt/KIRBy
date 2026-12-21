"""Check synthetic cliff summaries without loading molecules or fitting models."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src'), str(ROOT / 'src/noise_inject')]
from experiments.cliffs import cliffs_helpers, required, settings


def _choices():
    return dict(
        coefficients=['cosine'], representations=['toy'], similarity_cutoffs='all',
        pair_shares='all', hybrid_overlap_cutoffs='all', moleculeace_cutoffs='all',
        target_cliff_shares=[25], hybrid_feature_kinds=['bits'], definition_scope=['per_fold'],
        outlier_shares=[0.05], outlier_detection_methods=['neighbor_residual'],
        label_handling_methods=['remove'], cliff_aware_cleanup_model_inputs=['base_1'],
        error_by_cliff_status_model_inputs=['hybrid'], held_out_cliff_rule=['same_as_training'],
    )


def _meta(stored):
    return dict(dataset='toy', gap_comparison='>=', definition_scopes_run=['per_fold'],
                settings=settings.record(stored),
                five_test_configurations=stored.get('five_test_configurations'))


@pytest.mark.parametrize('unit', cliffs_helpers.SINGLE_DATASET_EXPERIMENTS)
def test_formal_results_check_definitions_and_ignore_unrelated_choices(unit):
    current = _choices()
    meta = _meta(current)
    check = required.result_settings_mismatch
    assert check(unit, dict(current, pair_classifier_kinds=['twin'], recovery_inner_folds=2), meta) is None
    assert 'coefficients' in check(unit, dict(current, coefficients=['dice']), meta)
    assert 'pair_shares' in check(unit, dict(current, pair_shares=[1]), meta)
    assert 'coefficient_rules' in check(
        unit, dict(current, coefficient_rules={'cosine': {'max_molecules': 100}}), meta)
    assert check(unit, current, {})
    del meta['settings']['stored']['representations']
    assert 'representations' in check(unit, current, meta)


def test_coefficient_limits_are_shared_but_methods_and_other_rules_are_independent():
    base = dict(coefficients=['cosine'], coefficient_rules={'cosine': {'representations': ['toy']}})
    recovery = dict(base, recovery_inner_folds=2, outlier_detection_methods=['neighbor_residual'],
                    label_handling_methods=['remove'])
    unit = 'hybrid_metric_scores'
    check = required.settings_mismatch
    assert check(unit, base, recovery) is None
    recovery['coefficient_rules'] = dict(base['coefficient_rules'], dice={'max_molecules': 10})
    assert check(unit, base, recovery) is None
    recovery['coefficient_rules']['cosine'] = {'representations': ['other']}
    assert 'coefficient_rules' in check(unit, base, recovery)
    assert 'coefficient_rules' in check(unit, base, dict(coefficients=['cosine']))
    assert 'coefficients' in check(unit, base, dict(coefficients=['dice']))


def test_held_out_rule_and_cleanup_do_not_hold_each_other():
    stored = _choices()
    meta = _meta(stored)
    check = required.result_settings_mismatch
    rule = dict(stored, held_out_cliff_rule=['two_similar_training_molecules'])
    assert 'held_out_cliff_rule' in check('error_by_cliff_status', rule, meta)
    assert check('cliff_aware_cleanup', rule, meta) is None
    for field in (*required.METHODS, 'cliff_aware_cleanup_model_inputs', 'outlier_shares'):
        changed = dict(stored, **{field: ['other']})
        assert field in check('cliff_aware_cleanup', changed, meta)
        assert check('error_by_cliff_status', changed, meta) is None


def test_five_configurations_use_the_recorded_smoke_choices():
    unit = 'cliff_aware_cleanup'
    test = dict(prediction_cleanup='oof_smooth', shrink_cleanup='shrink_flagged_per_row')
    current = dict(_choices(), five_test_configurations=test, outlier_detection_methods=None,
                   label_handling_methods=None, cliff_aware_cleanup_model_inputs=None)
    meta = _meta(dict(_choices(), five_test_configurations=test))
    assert required.result_settings_mismatch(unit, current, meta) is None
    changed = dict(current, five_test_configurations=dict(test, prediction_cleanup='move_confidence'))
    assert 'five_test_configurations' in required.result_settings_mismatch(unit, changed, meta)
    assert 'five_test_configurations' in required.result_settings_mismatch(unit, _choices(), meta)


@pytest.mark.parametrize('force', [False, True])
def test_papers_writer_protects_prior_scores_but_keeps_matching_retries(tmp_path, monkeypatch, force):
    unit = 'error_by_cliff_status'
    folder = tmp_path / unit
    folder.mkdir()
    path = folder / 'toy.json'
    stored = _choices()
    fp = {'labels_hash': 'toy'}
    path.write_text(json.dumps(dict(meta=_meta(stored), input_fingerprint=fp, result_status='ok')))
    original = path.read_bytes()
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    current = dict(stored, label_handling_methods=['other'])
    monkeypatch.setattr(settings, 'read', lambda: current)
    args = tmp_path, unit, 'toy', fp, force
    assert bool(cliffs_helpers._already_done(*args)) is not force
    current['held_out_cliff_rule'] = ['two_similar_training_molecules']
    with pytest.raises(ValueError, match='held_out_cliff_rule'):
        cliffs_helpers._already_done(*args)
    assert path.read_bytes() == original
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert bool(cliffs_helpers._already_done(*args)) is not force


def test_agreement_checks_source_even_when_no_agreement_has_been_written(tmp_path):
    folder = tmp_path / 'cliff_sets'
    folder.mkdir()
    path = folder / 'toy.json'
    stored = _choices()
    path.write_text(json.dumps(dict(meta=_meta(stored))))
    cliffs_helpers._check_flag_settings(tmp_path, 'toy', dict(stored, held_out_cliff_rule=None))
    with pytest.raises(ValueError, match='coefficients'):
        cliffs_helpers._check_flag_settings(tmp_path, 'toy', dict(stored, coefficients=['dice']))


@pytest.mark.parametrize('limits', [
    [], {'cosine': 100}, {'cosine': {'samples': 100}}, {'unknown': {}},
    {'cosine': {'max_molecules': False}}, {'cosine': {'max_molecules': 0}},
    {'cosine': {'representations': 'ecfp4'}}, {'cosine': {'representations': ['x', 'x']}},
])
def test_invalid_limits_are_held_before_claim(tmp_path, limits):
    from experiments.papers import cliff_settings, plan

    file = tmp_path / 'cliffs.json'
    file.write_text(json.dumps(dict(coefficients=['cosine'], coefficient_rules=limits)))
    options = dict(cliff_settings={plan.METRICS: str(file)})
    assert cliff_settings.issues(options, plan.METRICS, plan.METRICS)
    assert cliff_settings.issues(options, plan.METRICS, 's01') == []


def test_only_consumed_settings_can_prevent_a_fit(tmp_path, monkeypatch):
    from experiments.papers import cliff_settings, plan

    file = tmp_path / 'cliffs.json'
    monkeypatch.setenv('KIRBY_CLIFF_SETTINGS', str(tmp_path / 'old_setup.json'))
    options = dict(cliff_settings={'logd': str(file)})
    stored = dict(settings.read(settings.SETTINGS_FILE), coefficients=['cosine'],
                  outlier_detection_methods='two_learner_small_loss', label_handling_methods='knn_smooth')

    def problems(unit='cliff_aware_cleanup'):
        file.write_text(json.dumps(stored))
        return ' '.join(cliff_settings.issues(options, 'logd', unit))

    assert 'cannot pair' in problems()
    assert not problems('error_by_cliff_status')
    stored['label_handling_methods'] = 'remove'
    assert not problems()
    monkeypatch.setattr(plan, '_registered_models', lambda task: ('svm',))
    assert 'two downstream models' in problems()
    stored['label_handling_methods'] = 'invvar_weight'
    assert 'measurement counts' in problems()
    stored['label_handling_methods'] = 'invalid'
    assert 'old_setup' not in problems() and 'cliffs.json' in problems()
    stored['held_out_cliff_rule'] = ['same_as_training', 'two_similar_training_molecules']
    assert 'one held-out' in problems('error_by_cliff_status')
    assert not problems('cliff_sets')


def test_comparison_uses_resolved_coefficients():
    assert required.settings_mismatch('hybrid_metric_scores', {'coefficients': 'cosine'},
                                      {'coefficients': ['cosine']}) is None
