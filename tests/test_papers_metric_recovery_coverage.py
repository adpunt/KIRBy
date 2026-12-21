"""Use the real cleanup enumeration and inner splits, without fitting any models."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src'), str(HERE.parent / 'src/noise_inject')]
from experiments.papers import metric_recovery as audit


MODELS = ('dnn', 'svm')
COEFFICIENT = 'cosine'
FLAG = 'two_learner_small_loss'


def _settings(detector='random', method='remove'):
    return dict(outlier_detection_methods=detector, label_handling_methods=[method],
                recovery_inner_folds=2)


def _writer(monkeypatch, settings, requests=None):
    from experiments import decided_grid
    from experiments.cliffs import cliff_aware_cleanup as cleanup, hybrid_metric_scores as metrics

    def no_fit():
        pytest.fail('Unexpected fit')

    def score(training, *args):
        return float(np.mean(training['y'])), None

    def cleaned(method, space, *args, **kwargs):
        return cleanup.n07.cleaned_from_labels(space.X_tr, space.u.y0 - .5)

    monkeypatch.setattr(decided_grid, 'decided_models', lambda *a: [*MODELS, 'knn'])
    monkeypatch.setattr(cleanup, 'get_model_factories', lambda names, *a: dict.fromkeys(names, no_fit))
    monkeypatch.setattr(cleanup.nc, 'fit_takes_sample_weight', lambda factory: True)
    monkeypatch.setattr(cleanup, '_arm', score)
    def cached(*args):
        if requests is not None:
            requests.append(args[-1])
        return {}

    monkeypatch.setattr(cleanup.n44.n23, 'correction_targets_cached', cached)
    monkeypatch.setattr(cleanup.n44, 'apply_cleanup', cleaned)
    monkeypatch.setattr(cleanup.n44, 'detector_scores', lambda space, name: np.arange(len(space.X_tr)))
    monkeypatch.setattr(cleanup.nc, 'cached_detector_scores',
                        lambda ds, x, *a, **kw: np.arange(len(x)))
    monkeypatch.setattr(cleanup.n44.n32, 'two_learner_exchange',
                        lambda x, *a: (np.arange(len(x)) % 2 == 0, None, None))
    groups = np.arange(48)
    x = groups[:, None].astype(float)
    distances = np.abs(x - x.T)
    labels = np.ones(len(x))
    data = dict(labels=labels, dataset_name='logd', domain='molecular', task_type='regression')
    entries = metrics.cleanup_recovery('logd', data, x, distances, labels, labels + 1,
                                       groups, np.zeros_like(distances), 0, COEFFICIENT, settings)
    score = dict(dataset='logd', fold=0, coefficient=COEFFICIENT, noise_condition='outliers',
                 noise_level=1., repetition=0, label_metric='rmse', recovery_settings=settings,
                 recovery_percent=entries)
    return json.loads(json.dumps(score))


@pytest.mark.parametrize('method,required', [
    ('remove', []), ('oof_smooth', ['oof']), ('gp_smooth', ['gp']),
    ('constant_lift', ['oof']), ('js_shrink', ['oof']),
])
def test_recovery_fits_only_predictions_the_cleanup_reads(monkeypatch, method, required):
    requests = []
    choices = _settings('random', method)
    _writer(monkeypatch, choices, requests)
    assert requests == [required] * choices['recovery_inner_folds']


@pytest.mark.parametrize('detector,method', [
    ('random', 'remove'),
    ('neighbor_residual', 'remove'),
    ('neighbor_residual', 'knn_smooth'),
    ('random', 'label_smooth'),
    ('neighbor_residual', 'reliability_weight'),
    ('random', 'shrink_flagged_one_weight'),
    (FLAG, 'remove'),
    (FLAG, 'downweight'),
    ('net_meta_weight', 'score_weight'),
])
def test_real_inner_fold_writer_matches_exact_keys(monkeypatch, detector, method):
    settings = _settings(detector, method)
    score = _writer(monkeypatch, settings)
    assert audit.validate_settings(settings) is None
    assert audit.check_scores(score, dict(settings, coefficients=[COEFFICIENT]), MODELS) is None
    for model in MODELS:
        keys = audit.expected_keys(settings, COEFFICIENT, model, models=MODELS)
        for fold in range(settings['recovery_inner_folds']):
            rows = [entry for entry in score['recovery_percent']
                    if entry['model'] == model and entry['inner_fold'] == fold]
            assert len(rows) == len(keys)
            assert {(e['outlier_detection_method'], e['label_handling_method'],
                     e['label_handling_setting'], e['neighbour_setting']) for e in rows} == keys
    score['recovery_percent'].pop()
    with pytest.raises(ValueError, match='Incomplete'):
        audit.check_scores(score, settings, MODELS)


@pytest.mark.parametrize('field,value', [
    ('outlier_detection_methods', None), ('outlier_detection_methods', 'all'),
    ('outlier_detection_methods', ['random', 'random']),
    ('outlier_detection_methods', 'two_learner_small_loss@other=svm|share_kept=0.8'),
    ('outlier_detection_methods', 'conformal_bh'),
    ('label_handling_methods', 'unknown'), ('label_handling_methods', []),
    ('label_handling_methods', ['remove', 'downweight']),
    ('label_handling_methods', 'rounds_delete'), ('label_handling_methods', 'invvar_weight'),
    ('label_handling_methods', 'quantile_clip'),
    ('label_handling_methods', 'prox_smooth'), ('label_handling_methods', 'spread_invvar_weight'),
    ('recovery_inner_folds', 1), ('recovery_inner_folds', True), ('recovery_inner_folds', '2'),
    ('recovery_inner_folds', None), ('recovery_inner_folds', 2.0),
])
def test_settings_must_name_one_available_pair(field, value):
    with pytest.raises(ValueError):
        audit.validate_settings(dict(_settings(), **{field: value}))


def test_two_learner_needs_another_factory_and_non_neighbour_cleanup():
    with pytest.raises(ValueError, match='pair'):
        audit.validate_settings(_settings(FLAG, 'knn_smooth'))
    with pytest.raises(ValueError, match='ordered downstream'):
        audit.expected_keys(_settings(FLAG), COEFFICIENT, 'dnn', models=['dnn'])
    keys = audit.expected_keys(_settings(FLAG), COEFFICIENT, 'dnn', models=['dnn', 'svm', 'rf'])
    assert all(det.startswith(FLAG + '@other=svm|') and label == 'flags=detector'
               for det, _, label, _ in keys)


@pytest.fixture
def recovery(monkeypatch):
    settings = _settings(['neighbor_residual'], 'knn_smooth')
    return _writer(monkeypatch, settings), settings


@pytest.mark.parametrize('defect', [
    'swapped detector', 'wrong coefficient', 'new setting', 'wrong cleanup',
    'different model', 'bool fold', 'repeated', 'nonfinite', 'refused', 'wrong metric',
    'bad percent', 'missing percent', 'different clean score', 'missing arm',
    'new method choice', 'negative rmse', 'missing field',
])
def test_same_count_cannot_hide_changed_measurements(recovery, defect):
    score, settings = recovery
    rows = score['recovery_percent']
    row = rows[0]
    if defect == 'swapped detector':
        row['outlier_detection_method'] = 'random'
    elif defect == 'wrong coefficient':
        row['neighbour_setting'] = 'other'
    elif defect == 'new setting':
        row['label_handling_setting'] = 'k=999|scheme=rank|flag_share=0.05'
    elif defect == 'wrong cleanup':
        row['label_handling_method'] = 'remove'
    elif defect == 'different model':
        row['model'] = 'rf'
    elif defect == 'bool fold':
        row['inner_fold'] = False
    elif defect == 'repeated':
        rows[0] = copy.deepcopy(rows[1])
    elif defect == 'nonfinite':
        row['scores']['damaged'] = float('nan')
    elif defect == 'refused':
        row['refused'] = 'No cleaned training set'
    elif defect == 'wrong metric':
        row['metric'] = 'mae'
    elif defect == 'bad percent':
        row['recovery_percent']['damaged'] = 100.
    elif defect == 'missing percent':
        row['recovery_percent']['cleaned'] = None
    elif defect == 'different clean score':
        row['clean'] = 0.
        row['recovery_percent'].update(cleaned=25., cliff_put_back=25.)
    elif defect == 'missing arm':
        del row['scores']['cliff_put_back']
    elif defect == 'new method choice':
        score['recovery_settings']['outlier_detection_methods'] = 'random'
    elif defect == 'negative rmse':
        row['scores']['cleaned'] = -1.
        row['recovery_percent']['cleaned'] = 300.
    elif defect == 'missing field':
        del row['neighbour_setting']
    with pytest.raises(ValueError):
        audit.check_scores(score, settings, MODELS)


def test_signed_recovery_and_undefined_percentage_near_the_clean_score(recovery):
    score, settings = recovery
    for row in score['recovery_percent']:
        if row['inner_fold'] == 0:
            row['scores']['damaged'] = 1.01
            row['recovery_percent'] = dict.fromkeys(row['scores'])
        else:
            row['scores'].update(cleaned=2.5, cliff_put_back=.5)
            row['recovery_percent'].update(cleaned=-50., cliff_put_back=150.)
    assert audit.check_scores(score, settings, MODELS) is None
    score['recovery_percent'][0]['recovery_percent']['damaged'] = 0.
    with pytest.raises(ValueError, match='percentage'):
        audit.check_scores(score, settings, MODELS)
