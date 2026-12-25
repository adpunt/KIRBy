"""Exercise n45's model limits, real-label grading and retry with synthetic measurements."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.noise import noise_identity, n45_detector_grading as n45
from experiments.papers import additional_search


TASK = 'herg_ic50'
MEASUREMENTS = 12_008


@pytest.fixture
def grading(monkeypatch, tmp_path):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n45')
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    monkeypatch.setenv('KIRBY_NOISE_N_FOLDS', '5')
    monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', json.dumps(noise_identity.hybrid_roles(TASK, {})))
    monkeypatch.setenv(additional_search.REDUCED, json.dumps(
        dict(datasets=[TASK], records={TASK: 'a' * 64})))
    monkeypatch.delenv(additional_search.EXTRA, raising=False)
    labels = np.linspace(-3., 3., MEASUREMENTS)
    groups = np.arange(MEASUREMENTS)
    data = dict(dataset_name=TASK, task_type='regression', labels=labels, groups=groups,
                replicate_groups=groups, reps={'view': labels[:, None]})
    state = SimpleNamespace(args=(data, dict(n_splits=5), tmp_path, TASK), calls=[], factories=[],
                            missing=False, refusal=None, failed=False)
    original = n45.get_model_factories

    def factories(models, **kw):
        selected = original(models, **kw)
        state.factories.append((kw['n_samples'], set(selected)))
        return selected

    def configurations(*args):
        models = ['dnn'] if state.missing else ['svm', 'dnn']
        return {m: {'base': ['view']} for m in models}, data['reps']

    def inputs(data, dataset, model, entry, *, train_idx, val_idx, spaces, **kw):
        x = data['reps']['view']
        available = dict.fromkeys(spaces, (x[train_idx], x[val_idx]))
        unavailable = {}
        if model == 'svm' and state.refusal:
            del available['hybrid__general2']
            unavailable['hybrid__general2'] = state.refusal
        return available, unavailable, {mi: mi for mi in available}

    def scores(u, *args, **kw):
        state.calls.append((u.mi, len(u.y0)))
        if state.failed:
            u.errors.add('detector=synthetic', RuntimeError('fit failed'))
        settings, _ = n45._flag_settings(u.model, u.learner_factories, u.is_clf)
        flags = {k: np.arange(len(u.y0)) % 5 == 0 for k in settings}
        return {'random': np.arange(len(u.y0), dtype=float)}, flags, {
            'synthetic': 'no neighbour setting was built for this unit'}

    monkeypatch.setattr(n45, 'get_model_factories', factories)
    monkeypatch.setattr(n45.nc, 'fit_takes_sample_weight', lambda *a: True)
    monkeypatch.setattr(n45, 'collect_ground_truths', lambda *a: ([], {}))
    monkeypatch.setattr(n45.n22, '_flag_for_rows', lambda *a: (groups % 7 == 0, None, 'synthetic'))
    monkeypatch.setattr(n45, 'pass_configurations', configurations)
    monkeypatch.setattr(n45, 'fold_model_inputs', inputs)
    monkeypatch.setattr(n45.n07, 'fold_similarity_spaces', lambda *a, **kw: ({}, {}, {}))
    monkeypatch.setattr(n45.n07, 'fold_neighbours', lambda *a, **kw: {})
    monkeypatch.setattr(n45, 'all_scores', scores)
    monkeypatch.setattr(n45, 'grade_curator_flag', lambda *a: {'per_space': dict.fromkeys(a[5], {})})
    return state


@pytest.mark.parametrize('which, count', [('0', 9606), ('1,2,3,4', 9607)])
def test_injected_model_limit_uses_requested_training_folds(grading, monkeypatch, which, count):
    class AfterSelection(Exception):
        pass

    def stop(*args):
        raise AfterSelection

    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', which)
    monkeypatch.setattr(n45.n07, 'sweep_settings', stop)
    with pytest.raises(AfterSelection):
        n45._run_one_condition(*grading.args, noise_condition='gaussian')
    assert grading.factories == [(count, {'svm', 'dnn'})]


def test_model_limit_and_non_papers_selection_unchanged(grading, monkeypatch):
    with pytest.raises(ValueError, match='requires models'):
        n45._models_for(TASK, 'regression', 10_001)
    with pytest.raises(ValueError, match='requires models'):
        n45.run_real_noise(*grading.args, models=['dnn'])
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert n45._models_for(TASK, 'regression', MEASUREMENTS)[1] == ['dnn']


@pytest.mark.parametrize('damage', ['dnn_only', 'failed_detector', 'wrong_validation_rows'])
def test_real_fold_resumes_both_models_and_retries_partial(grading, tmp_path, damage):
    expected = {f'{mi}@{m}' for m in ('svm', 'dnn') for mi in n45.MODEL_INPUTS}
    summary = n45.run_real_noise(*grading.args)
    assert grading.factories == [(9606, {'svm', 'dnn'})]
    assert set(grading.calls) == {(mi, MEASUREMENTS) for mi in expected}
    assert summary['models'] == summary['models_decided']
    assert set(summary['per_fold']['0']['scored_inputs']) == expected
    assert {mi for mi, key in summary['per_row_scores_keys'].values()} == expected
    grading.calls.clear()
    assert n45.run_real_noise(*grading.args)['per_fold'] == summary['per_fold']
    assert grading.calls == []

    path = tmp_path / n45.EXP_ID / f'{TASK}__{n45.REAL_NOISE_SUFFIX}.folds.jsonl'
    record = json.loads(path.read_text().splitlines()[-1])
    partial = record['value']
    # Both models are still named in the fingerprint and configuration records.
    if damage == 'dnn_only':
        partial['npz_keys'] = {k: v for k, v in partial['npz_keys'].items() if v[0].endswith('@dnn')}
    elif damage == 'failed_detector':
        partial['meta']['not_scored']['hybrid@svm']['synthetic'] = 'the estimator failed inside its fit'
    else:
        with np.load(partial['npz'], allow_pickle=False) as archive:
            arrays = dict(archive)
        arrays['val_idx'] = arrays['val_idx'][::-1]
        np.savez_compressed(partial['npz'], **arrays)
    with path.open('a') as fh:
        fh.write(json.dumps(record) + '\n')
    retry = n45.run_real_noise(*grading.args)
    assert set(grading.calls) == {(mi, MEASUREMENTS) for mi in expected}
    assert retry['per_fold'] == summary['per_fold']


def test_real_missing_input_requires_a_specific_reason(grading):
    grading.refusal = 'failed to build'
    with pytest.raises(ValueError, match='hybrid__general2@svm'):
        n45.run_real_noise(*grading.args)
    grading.refusal = 'the per-fold general search gave this model fewer than 2 hybrids with distinct features'
    fold = n45.run_real_noise(*grading.args)['per_fold']['0']
    assert fold['unavailable']['hybrid__general2@svm'] == grading.refusal
    assert 'hybrid__general2@svm' not in fold['scored_inputs']
    assert 'hybrid__general2@dnn' in fold['scored_inputs']
    assert fold['not_scored']['hybrid@svm']['synthetic']


@pytest.mark.parametrize('damage', ['missing_model', 'missing_input', 'failed', 'lost', 'changed',
                                    'flags', 'order', 'no_settings'])
def test_real_label_summary_requires_matching_models_and_detector_arrays(grading, damage):
    from experiments.noise.detector_grades import check_real_scores
    result = n45.run_real_noise(*grading.args)
    path = Path(result['per_row_scores_file'])
    args = result, path, list(result['models']), list(n45.MODEL_INPUTS), [0]
    check_real_scores(*args)
    if damage == 'missing_model':
        result['models'] = ['dnn']
    elif damage == 'missing_input':
        result['per_fold']['0']['scored_inputs'].remove('hybrid@svm')
    elif damage == 'failed':
        result['per_fold']['0']['not_scored']['hybrid@svm']['synthetic'] = 'failed'
    elif damage == 'flags':
        result['per_fold']['0']['held_out_flags']['hybrid@svm'].clear()
    elif damage == 'order':
        result['per_fold']['0']['held_out_indices'].reverse()
    elif damage == 'no_settings':
        del result['flag_settings']
    elif damage == 'lost':
        result['per_row_scores_keys'].popitem()
    else:
        path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match='n45'):
        check_real_scores(*args)


def test_real_failures_reach_the_papers_worker(grading, monkeypatch):
    monkeypatch.setattr(n45, 'sweep_conditions', lambda *a, **kw: {'conditions_written': {}})
    grading.missing = True
    with pytest.raises(ValueError, match='real-label search failed.*svm'):
        n45.run(*grading.args, noise_condition='gaussian')
    grading.missing, grading.failed = False, True
    with pytest.raises(ValueError, match='real-label detectors failed'):
        n45.run(*grading.args, noise_condition='gaussian')


def test_unreadable_curator_flags_differ_from_constant_flags(grading, monkeypatch):
    monkeypatch.setattr(n45.n22, '_flag_for_rows', lambda *a: (None, None, 'wrong labels'))
    with pytest.raises(ValueError, match='wrong labels'):
        n45.run_real_noise(*grading.args)
    monkeypatch.setattr(n45.n22, '_flag_for_rows', lambda *a: (
        np.zeros(MEASUREMENTS, dtype=bool), None, 'synthetic'))
    summary = n45.run_real_noise(*grading.args)
    assert all(summary[key]['skipped'] for key in ('curator_flag', 'database_disagreement'))
    assert grading.factories == []


def test_provider_exception_differs_from_no_repeat_groups(grading, monkeypatch):
    report = {'drug_target_repeats': dict(used=False, reason='ValueError: invalid labels', counts={})}
    monkeypatch.setattr(n45, 'collect_ground_truths', lambda *a: ([], report))
    with pytest.raises(ValueError, match='drug_target_repeats failed'):
        n45.run_real_noise(*grading.args)
    report['drug_target_repeats'].update(reason='no repeat groups', counts={'n_groups': 0})
    result = n45.run_real_noise(*grading.args)
    assert result['database_disagreement']['skipped']
    assert result['curator_flag']['per_space']
