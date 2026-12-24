"""Synthetic score files and a stubbed cliff comparison. No fits or data files."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src'), str(HERE.parent / 'src/noise_inject')]
from experiments.cliffs import hybrid_metric_scores as metrics


def test_recovery_compares_every_model_and_fold_without_repeated_measurements():
    from experiments.papers.paper3_results import _recovery
    settings = {'recovery_inner_folds': 2}
    entries = [dict(model=m, inner_fold=f, outlier_detection_method='random',
                    label_handling_method='remove', label_handling_setting=v,
                    neighbour_setting='none', clean=.5,
                    scores=dict(damaged=.6, cleaned=.6, cliff_put_back=.6),
                    recovery_percent=dict(damaged=0., cleaned=0., cliff_put_back=0.))
               for m in ('dnn', 'svm') for f in (0, 1) for v in ('a', 'b')]
    result = dict(recovery_settings=settings, recovery_percent=entries)
    _recovery(result, settings, ('dnn', 'svm'))
    with pytest.raises(ValueError, match='Duplicate recovery measurement'):
        _recovery(dict(result, recovery_percent=entries + [entries[0]]), settings, ('dnn', 'svm'))
    with pytest.raises(ValueError, match='Incomplete recovery'):
        _recovery(dict(result, recovery_percent=entries[:-2]), settings, ('dnn', 'svm'))


SETTINGS = dict(recovery_inner_folds=2, outlier_detection_methods=['a'],
                label_handling_methods=['b'])


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv('KIRBY_PAPERS_EXTRA_SEARCH', raising=False)
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps(
        dict(datasets=['toy', 'other'], records={'toy': 'first', 'other': 'second'})))
    return tmp_path / 'scores.jsonl'


def _noise(**kwargs):
    return dict(dict(dataset='toy', fold=0, hybrid='h', coefficient='c',
                     noise_condition='gaussian', noise_level=1., repetition=0,
                     noise_detect_auroc=.75), **kwargs)


def _current(**kwargs):
    return _noise(recovery_settings=SETTINGS, recovery_percent=[{'model': 'toy'}], **kwargs)


def test_prior_duplicate_recovery_and_tied_measurements(path):
    unique = [_current(), _current(repetition=1), _current(noise_condition='outliers'),
              _current(coefficient='d'), _current(fold=1), _current(hybrid='h2'),
              _current(dataset='other'), _current(noise_level=.5)]
    metrics.append_rows(path, [_noise(), *unique, _noise(), _current()])
    recovery = metrics._RecoveryScores(path, SETTINGS, ['toy'])
    assert recovery.done == {metrics._row_key(r) for r in unique}
    recovery.publish()
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert saved == [dict(row, **metrics.search_identity.stamp()) for row in unique]
    before = path.read_bytes()
    metrics._RecoveryScores(path, SETTINGS, ['toy']).publish()
    assert path.read_bytes() == before


def test_conflicting_current_scores_are_not_selected(path):
    metrics.append_rows(path, [_current(), _current(noise_detect_auroc=.3)])
    before = path.read_bytes()
    with pytest.raises(ValueError, match='Conflicting scores'):
        metrics._RecoveryScores(path, SETTINGS, ['toy'])
    assert path.read_bytes() == before


def test_interrupted_publish_resumes_completed_batches(path, monkeypatch):
    metrics.append_rows(path, [_noise()])
    before = path.read_bytes()
    recovery = metrics._RecoveryScores(path, SETTINGS, ['toy'])
    recovery.save([_current()])
    with monkeypatch.context() as patch:
        def fail(_source, _dest):
            raise OSError('interrupted')
        patch.setattr(metrics.os, 'replace', fail)
        with pytest.raises(OSError, match='interrupted'):
            recovery.publish()
    assert path.read_bytes() == before
    assert not metrics._RecoveryScores(path, SETTINGS, ['other']).done
    (recovery.folder / '._tmpmetadata.jsonl').write_bytes(b'\x00\x05\x16\x07')
    resumed = metrics._RecoveryScores(path, SETTINGS, ['toy'])
    assert resumed.done == {metrics._row_key(_current())}
    resumed.publish()
    assert json.loads(path.read_text()) == dict(_current(), **metrics.search_identity.stamp())


def test_changed_source_or_identity_is_preserved(path, monkeypatch):
    metrics.append_rows(path, [_noise()])
    recovery = metrics._RecoveryScores(path, SETTINGS, ['toy'])
    recovery.save([_current()])
    metrics.append_rows(path, [_current(fold=1)])
    before = path.read_bytes()
    with pytest.raises(ValueError, match='changed during recovery'):
        recovery.publish()
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps(
        dict(datasets=['toy'], records={'toy': 'new'})))
    with pytest.raises(ValueError, match='reduced search IDs'):
        metrics._RecoveryScores(path, SETTINGS, ['toy'])
    assert path.read_bytes() == before


def test_run_dataset_replaces_only_missing_recovery(path, monkeypatch):
    clean = _noise(noise_condition=None, noise_level=None, repetition=None)
    metrics.append_rows(path, [clean, _noise(), _current(noise_condition='outliers')])
    x = np.arange(4).reshape(-1, 1)
    data = dict(labels=x[:, 0], groups=x[:, 0], reps={'view': x})
    environment = (lambda ds: data, lambda *a: ([(0, np.arange(3), np.array([3]))], 5))
    monkeypatch.setattr(metrics.S, 'read', lambda: SETTINGS)
    monkeypatch.setattr(metrics, 'tanimoto_similarity_reference', lambda *a: ('view', None))
    monkeypatch.setattr(metrics, 'candidate_hybrids', lambda *a, **kw: ({'h': (x[:3], {})}, {}))
    monkeypatch.setattr(metrics, 'coefficients_for', lambda *a, **kw: ('continuous', {'c': lambda x: x}))
    calls = []
    def inject(labels, groups, train, cond, *args):
        calls.append(cond)
        return labels[train], None, None, {}
    monkeypatch.setattr(metrics, 'inject', inject)
    monkeypatch.setattr(metrics, 'noise_scores', lambda *a: (dict(noise_detect_auroc=.75), {}))
    monkeypatch.setattr(metrics, 'cleanup_recovery', lambda *a: [{'model': 'toy'}])
    for n in (1, 0):
        assert metrics.run_dataset('toy', n_folds=5, repetitions=1, level=1.,
                                   conditions=['gaussian', 'outliers'], output_dir=path.parent,
                                   environment=environment) == (n, {})
    assert calls == ['gaussian']
    assert len(metrics.read_done(path)) == len(path.read_text().splitlines()) == 3


def test_only_identical_completed_retry_can_resolve_a_refusal(path, monkeypatch):
    clean = _noise(noise_condition=None, noise_level=None, repetition=None)
    metrics.append_rows(path, [clean, _current(), _current(noise_condition='outliers')])
    before = path.read_bytes()
    x = np.arange(4).reshape(-1, 1)
    data = dict(labels=x[:, 0], groups=x[:, 0], reps={'view': x})
    environment = (lambda ds: data, lambda *a: ([(0, np.arange(3), np.array([3]))], 5))
    monkeypatch.setattr(metrics.S, 'read', lambda: SETTINGS)
    monkeypatch.setattr(metrics, 'tanimoto_similarity_reference', lambda *a: ('view', None))
    monkeypatch.setattr(metrics, 'coefficients_for', lambda *a, **kw: ('continuous', {'c': lambda x: x}))
    prior = {'h': 'missing'}
    monkeypatch.setattr(metrics, 'candidate_hybrids', lambda *a, **kw: ({}, prior))
    request = dict(n_folds=5, repetitions=1, level=1., only_folds=[0],
                   conditions=['gaussian', 'outliers'], output_dir=path.parent, environment=environment)
    assert metrics.run_dataset('toy', **request)[1]
    marker = path.parent / 'toy__refused.json'
    failed = marker.read_bytes()
    assert json.loads(failed)['refused'] == {'fold 0: h': 'missing'}
    monkeypatch.setattr(metrics, 'candidate_hybrids', lambda *a, **kw: ({'h': (x[:3], {})}, {}))
    for changed in (dict(only_folds=[1]), dict(repetitions=2), dict(level=.5),
                    dict(conditions=['gaussian'])):
        with pytest.raises(ValueError, match='comparison request'):
            metrics.run_dataset('toy', **dict(request, **changed))
    assert marker.read_bytes() == failed and path.read_bytes() == before
    assert metrics.run_dataset('toy', **request) == (0, {})
    assert not marker.exists() and path.read_bytes() == before
    archived, = path.parent.glob('toy__refused.json.*.resolved')
    assert archived.read_bytes() == failed
    marker.write_text('{"fold 0": "legacy"}')
    with pytest.raises(ValueError, match='comparison request'):
        metrics.run_dataset('toy', **request)
    assert json.loads(marker.read_bytes()) == {'fold 0': 'legacy'}
    assert path.read_bytes() == before
