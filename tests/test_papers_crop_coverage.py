"""The full sequence request remains visible even if only one fit is in the ledger."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PAPERS_LEDGER_REVIEW.crop_arc import check, coverage, inputs
from experiments.papers import crop_sweep


@pytest.fixture(scope='module')
def reference():
    return coverage.proposal()


@pytest.fixture
def proposal(monkeypatch, reference):
    monkeypatch.setattr(coverage, 'proposal', lambda: reference)
    return reference


def test_all_models_views_and_folds(reference):
    request, expected, keys = reference
    assert len(expected) == 660 and len(keys) == 660
    assert keys['quant_386_fold_0', 'v0'] == check.UNIT
    assert len(request['views']) == 22
    assert len(request['cases']) == 30
    pairs = inputs._pairs(request)
    assert len(pairs) == 53
    assert len(set(donor for _, donor in pairs)) == 11
    assert {donor for _, donor in pairs} == {v for v, view in request['views'].items() if view['width'] <= 2}
    assert len([base for base, donor in pairs if base not in ('v18', 'v19', 'v20', 'v21')]) == 34


def test_empty_ledger_reports_the_unplanned_work(proposal, monkeypatch, capsys):
    monkeypatch.setattr(coverage, '_snapshot', lambda root: ({'open': {}}, {}))
    result = coverage.review(None)
    coverage.show(result)
    text = capsys.readouterr().out
    assert 'shared switch closed' in text and 'unplanned 660' in text
    assert 'awaiting standalone fits 330' in text
    assert not result['other_planned_keys']


def test_proposed_files_and_live_counts_are_separate(proposal, monkeypatch, capsys):
    monkeypatch.setattr(coverage, '_snapshot', lambda root: ({'open': {}}, {}))
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'interactive')
    monkeypatch.setenv('SLURM_JOB_ID', '1234')
    missing = {key: 'ts2vec files missing' if spec['view'] == 'ts2vec' else 'cpu'
               for key, spec in proposal[1].items()}
    monkeypatch.setattr(coverage.sweep_resources, 'worker_requirements', lambda *a, **kw: missing)
    report = coverage.review(None)
    coverage.show(report)
    text = capsys.readouterr().out
    assert 'unplanned 660' in text
    assert 'checks passed 600/660' in text and '60 proposed fits waiting' in text
    assert 'verified' not in text
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'htc')
    assert coverage._arc_files(proposal[1]) is None


def test_changed_attempt_invalidates_report(proposal, monkeypatch):
    calls = iter([({'open': {}}, {}), ({'open': {}}, {check.UNIT: {'status': 'running'}})])
    monkeypatch.setattr(coverage, '_snapshot', lambda root: next(calls))
    with pytest.raises(ValueError, match='changed during'):
        coverage.review(None)


@pytest.mark.parametrize('status,saved,limit,expected', [
    ('running', 'ok', False, 'claimed'),
    ('failed', 'missing', True, 'fit limit reached'),
    ('failed', 'missing', False, 'failed'),
    ('failed', 'ok', False, 'check result'),
    ('skipped', 'missing', False, 'skipped'),
    ('ok', 'missing', False, 'check result'),
    ('pending', 'missing', False, 'pending'),
    ('ok', 'invalid', False, 'check result'),
    ('ok', 'ok', False, 'verified'),
])
def test_unresolved_scores_cannot_win(reference, status, saved, limit, expected):
    spec = reference[1][check.UNIT]
    attempt = dict(status=status, attempts=1, fit_limit_reached=10800 if limit else None)
    record = dict(unit=check.UNIT, status=saved, seconds=31.2, heldout_score=.75, spec=spec)
    result = coverage._fit(record, attempt, spec)
    assert result['status'] == expected
    assert ('accuracy' in result) == (expected == 'verified')


@pytest.mark.parametrize('seconds,accuracy', [(0, .9), (10801, .9), (15, 1.1), (15, -.001)])
def test_inconsistent_measurements(reference, seconds, accuracy):
    spec = reference[1][check.UNIT]
    record = dict(unit=check.UNIT, status='ok', spec=spec, seconds=seconds, heldout_score=accuracy)
    assert coverage._fit(record, dict(status='ok', attempts=1), spec)['status'] == 'check result'


def test_modified_settings_cannot_supply_the_same_key(reference):
    spec = reference[1][check.UNIT]
    record = dict(unit=check.UNIT, status='ok', spec=dict(spec, fit_limit_seconds=120))
    with pytest.raises(ValueError, match='specification'):
        coverage._fit(record, dict(status='ok', attempts=1), spec)


def test_propose_only_after_all_starts_and_donor_are_verified(reference):
    request, _, keys = reference
    label = 'quant_386_fold_0'
    case, views = request['cases'][label], request['views']
    group = {v: dict(status='verified', key=keys[label, v], accuracy=.4) for v in views}
    group['v1']['accuracy'] = 1  # incompatible with this donor
    first, second, *others = coverage.candidates(views, 'v0')
    group[first]['accuracy'] = .73
    group[second]['accuracy'] = .73

    def choose():
        return coverage._addition(case, views, 'v0', group, {}, {})

    assert choose()['tied'] == [keys[label, first], keys[label, second]]
    group[second]['accuracy'] = .730001
    for vid in ('v0', *others):
        group[vid]['status'] = 'fit limit reached'
        held = choose()
        assert held['missing'] == [keys[label, vid]]
        assert 'combined_key' not in held
        group[vid]['status'] = 'verified'
    proposal = choose()
    assert proposal['start'] == keys[label, second]
    assert proposal['standalone'] == check.UNIT
    assert proposal['status'] == 'available for review'
    proposed = coverage.combined(case, views, second, 'v0')
    assert proposed['fit_limit_seconds'] == 10800
    spec = crop_sweep.specification(check.TASK, proposed)
    key = proposal['combined_key']
    result = dict(unit=key, status='ok', spec=spec, heldout_score=.74, seconds=25)
    after = coverage._addition(case, views, 'v0', group, {key: result}, {key: dict(status='ok', attempts=1)})
    assert after['status'] == 'verified'
    assert after['gain'] == pytest.approx(.009999)


def test_ordered_training_and_validation_values_are_compared():
    arrays = np.arange(3 * 46 * 3, dtype='f').reshape(3, 46, 3)
    names = ['level', 'change', 'indicator']
    train, valid = arrays[:2], arrays[2:]
    first = inputs._fingerprint(train[..., :1], valid[..., :1], names[:1])
    extra = inputs._fingerprint(train[..., 1:], valid[..., 1:], names[1:])
    record = dict(method='all', selected_indices=[0, 1])
    for part in ('training', 'heldout'):
        record[part] = dict(starting=first[part], added=extra[part])
    info = dict(augmentation=record)

    def compare(a=train, b=valid, fields=names):
        inputs._match(first, extra, a, b, fields, info)

    compare()
    with pytest.raises(ValueError, match='starting'):
        compare(a=train[::-1])
    with pytest.raises(ValueError, match='added'):
        compare(b=valid[..., [0, 2, 1]])
    with pytest.raises(ValueError, match='names'):
        compare(fields=names[::-1])
    record['training']['added'] = first['training']
    with pytest.raises(ValueError, match='added'):
        compare()
