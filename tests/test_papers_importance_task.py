"""Classification in downstream Papers builds, including saved results and resumes."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src'), str(ROOT / 'src/noise_inject')]
from experiments import _checkpoint, _shared
from experiments.cliffs import search_identity as cliffs
from experiments.complexity import c18_diversity_vs_depth as c18
from experiments.noise import noise_cache, noise_identity
from experiments.papers import additional_search as extra, ledger, paper2, plan, worker
from experiments.similarity import s02_hybrid_similarity as s02
from kirby import _ranking


@pytest.mark.parametrize('objective', [None, 'predictive', 'similarity', {'predictive': 1.}])
@pytest.mark.parametrize('task', ['classification', 'regression'])
def test_rebuild_matches_search_even_on_identical_labels(monkeypatch, objective, task):
    observed = []
    x = np.arange(12).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 1, 0])
    bp = SimpleNamespace(task_type=task, budget=2, allocation_method='performance_weighted',
                         importance_method='permutation', internal_evaluator='knn',
                         augmentation_strategy='none', objective=objective)

    def capture(reps, labels, **kwargs):
        observed.append(kwargs['is_clf'])
        return x, {}

    monkeypatch.setattr(_shared, 'create_hybrid', capture)
    monkeypatch.setattr(_shared, 'apply_feature_selection', lambda *args, **kwargs: x)
    for flag in (None, True, False):
        _shared.build_fold_hybrid({'a': x}, {'a': x}, y, bp, lower_is_better=False, is_clf=flag)
    assert observed == [task == 'classification', True, False]
    key = noise_cache.blueprint_fingerprint(bp, ['a'])
    if task == 'classification' and objective != 'similarity':
        assert key[extra.IMPORTANCE_FIELD] == 'classification'
    else:
        assert extra.IMPORTANCE_FIELD not in key


def test_real_permutation_importance_used_for_both_tasks(monkeypatch):
    from kirby.hybrid import compute_feature_importance

    monkeypatch.setenv('LOKY_MAX_CPU_COUNT', '1')
    x = np.random.default_rng(3).normal(size=(100, 4))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    cache = {}
    expected = {}
    for classification in (True, False):
        expected[classification] = compute_feature_importance(
            {'a': x}, y, method='permutation', is_clf=classification)['a']
        got = c18._importance_for_reps({'a': x}, y, 'permutation', cache, is_clf=classification)
        np.testing.assert_allclose(got['a'], expected[classification])
        weights, info = s02._hybrid_weightings(
            x, y, ['permutation'], is_clf=classification)['permutation']
        np.testing.assert_allclose(weights, expected[classification])
        assert info['importance_fit_rows'] == len(y)
    assert not np.allclose(expected[True], expected[False])
    assert len(cache) == 2


@pytest.mark.parametrize('task,step,key,mark', [
    ('herg', 'search_pruned', 'search_f0', False),
    ('herg', 'paper2', 'c01', False),
    ('herg', 'paper2', 'c02', True),
    ('herg', 'paper2', 'c23', False),
    ('herg', 'paper2', 'c24', True),
    ('herg', 'paper3', 's01', False),
    ('herg', 'paper3', 's02', True),
    ('herg', 'paper3', 'n44__grouped_flip', True),
    ('logd', 'paper2', 'c02', False),
    ('logd', 'paper3', 'n44__gaussian', False),
    ('tz_her2_multiclass', 'paper3', 's05', True),
])
def test_worker_marks_only_affected_comparisons(tmp_path, monkeypatch, task, step, key, mark):
    settings = ledger.default_settings(tmp_path / 'cache', tmp_path / 'shared')
    settings['experiments_search'] = 'pruned'
    monkeypatch.setattr(worker, 'read_settings', lambda root: settings)
    monkeypatch.setattr(worker, 'reduction_request', lambda *args: dict(
        datasets=[task], records={task: 'old-clean-search'}))
    monkeypatch.setattr(worker.runner, 'common_env', lambda root: {
        extra.IMPORTANCE_ENV: 'inherited', extra.AUROC_ENV: 'inherited'})
    _, env, _ = worker.command_for(task, plan.build_row(task), step, key, tmp_path, verify_only=True)
    assert env.get(extra.IMPORTANCE_ENV) == ('classification' if mark else None)
    auc = task == 'herg' and (mark or step == 'paper2')
    assert env.get(extra.AUROC_ENV) == (_ranking.VERSION if auc else None)
    if extra.REDUCED in env:
        assert json.loads(env[extra.REDUCED])['records'][task] == 'old-clean-search'


def test_classification_resumes_refuse_unmarked_outputs(monkeypatch, tmp_path):
    ids = {'herg': 'unchanged-reduced-id'}
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv(extra.EXTRA, raising=False)
    monkeypatch.setenv(extra.REDUCED, json.dumps(dict(datasets=list(ids), records=ids)))
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', '{}')
    monkeypatch.delenv(extra.IMPORTANCE_ENV, raising=False)
    monkeypatch.delenv(extra.AUROC_ENV, raising=False)
    data = {'labels': [0, 1], 'task_type': 'classification'}
    before = _shared.input_fingerprint(data)
    old = _checkpoint.run_identity('c02', 'herg', data)
    scores, summary = tmp_path / 'scores.jsonl', tmp_path / 'herg.json'
    noise_identity.bind_scores(scores, ids)
    summary.write_text(json.dumps(dict(input_fingerprint=before)))
    old_arrays = cliffs.arrays()
    monkeypatch.setenv(extra.IMPORTANCE_ENV, 'classification')
    without_auc = _shared.input_fingerprint(data)
    without_auc_arrays = cliffs.arrays()
    monkeypatch.setenv(extra.AUROC_ENV, _ranking.VERSION)
    current = _shared.input_fingerprint(data)
    assert _shared.fingerprint_mismatch(without_auc, current)
    assert ledger.PapersLedger._classification_issue('herg', without_auc) == 'verified AUROC predictions'
    with pytest.raises(ValueError, match='AUROC'):
        cliffs.check_arrays(without_auc_arrays, ids, scores)
    assert _shared.fingerprint_mismatch(before, current)
    assert not _shared.fingerprint_mismatch(current, current)
    assert old != _checkpoint.run_identity('c02', 'herg', data)
    assert _checkpoint.env_identity()[extra.IMPORTANCE_ENV] == 'classification'
    assert ledger.PapersLedger._classification_issue('herg', before) == 'classification feature importance'
    assert ledger.PapersLedger._classification_issue('herg', current) is None
    assert ledger.PapersLedger._classification_issue('logd', before) is None
    with pytest.raises(ValueError, match='Stale'):
        noise_identity.check_ids(scores, ids)
    with pytest.raises(ValueError, match='feature_importance_task'):
        noise_identity.guard_summary(summary, ids)
    with pytest.raises(ValueError, match='classification feature importance'):
        cliffs.check_arrays(old_arrays, ids, scores)
    cliffs.check_arrays(cliffs.arrays(), ids, scores)
    cliffs.check(cliffs.stamp(), ids, summary)
    with pytest.raises(ValueError, match='classification feature importance'):
        cliffs.check(before, ids, summary)
    assert json.loads(summary.read_text())['input_fingerprint'] == before
    new = tmp_path / 'new.jsonl'
    noise_identity.bind_scores(new, ids)
    noise_identity.check_ids(new, ids, inputs=dict(only_folds=[0], noise_hybrid_roles={},
                                                  feature_importance_task='classification',
                                                  **_ranking.identity('auc')))
    record = dict(prediction_task='herg', result_status='ok', per_representation=[{}],
                  per_dataset=[dict(dataset='herg')])
    with pytest.raises(ValueError, match='classification feature importance'):
        paper2.validate(record, 'herg', paper2.CENSUS, {})
    from experiments.opig_shared_vectors_census import AUC_CEILING_METHOD
    updated = dict(record, **extra.metadata('herg'))
    with pytest.raises(ValueError, match='attainable AUROC'):
        paper2.validate(updated, 'herg', paper2.CENSUS, {})
    updated['auc_ceiling_method'] = AUC_CEILING_METHOD
    updated['per_dataset'][0].update(metric='auc', auc_ceiling_method=AUC_CEILING_METHOD)
    updated['per_representation'][0].update(
        ceiling_auc_ceiling=0.5, ceiling_auc_method=AUC_CEILING_METHOD)
    # The AUROC evidence is current, but an empty census is still incomplete.
    with pytest.raises(ValueError, match='(?i)census'):
        paper2.validate(updated, 'herg', paper2.CENSUS, {})
