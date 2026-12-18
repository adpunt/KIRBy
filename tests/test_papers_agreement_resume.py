"""Resume the real agreement command with synthetic files and a stub scorer."""
from contextlib import nullcontext
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from experiments.cliffs import moleculeace_agreement as agreement
from experiments.cliffs import pair_checkpoints
from experiments.papers import paper3_results


NAMES = sorted(paper3_results.MOLECULEACE_TARGETS)


def _digest(csv, npz):
    return pair_checkpoints.digest([hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (csv, npz)])


@pytest.fixture
def run(tmp_path, monkeypatch):
    data, reps = tmp_path / 'input', tmp_path / 'views'
    data.mkdir()
    reps.mkdir()
    csv = [data / f'{name}.csv' for name in NAMES]
    npz = [reps / f'sim_{name}.npz' for name in NAMES]
    for path in csv + npz:
        path.write_bytes(path.name.encode())
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '1')
    monkeypatch.setattr(agreement, 'CSV_DIR', data)
    monkeypatch.setattr(agreement, 'REP_DIR', reps)
    monkeypatch.setattr(agreement.S, 'read', lambda: {'definition_scope': ['per_fold']})
    monkeypatch.setattr(paper3_results, 'moleculeace_views', lambda stored: {'hybrid_bits'})
    for method in ('log_to', 'timed'):
        monkeypatch.setattr(agreement.noise_timing, method, lambda *a, **k: nullcontext())
    called = []

    def score(name, stored, *, with_reps, scopes):
        assert with_reps and scopes == ['per_fold']
        called.append(name)
        folds = [0] if os.environ.get('KIRBY_PAPER3_SMOKE') == '1' else range(5)
        per_fold, rows = [], []
        for fold in folds:
            common = dict(fold=fold, scope='per_fold', definition_scope='per_fold', n_molecules=4)
            per_fold.append(dict(**common, n_definitions=1, n_definitions_that_did_not_run=0,
                                 representations=['hybrid_bits'], hybrids_refused={}))
            rows.append(dict(**common, target=name, definition='test', coefficient=None,
                             representation='hybrid_bits', similarity_setting=None,
                             gap_form=None, gap_setting=None, similarity_used_labels=False,
                             is_reference=False, both=1, ours_only=1, theirs_only=1,
                             neither=1, matthews_correlation=0.0))
        return dict(target=name, n_molecules=5, per_fold=per_fold, rows=rows, errors={})

    monkeypatch.setattr(agreement, 'score_target', score)
    return SimpleNamespace(csv=csv, npz=npz, score=score, called=called,
                           args=['--output', str(tmp_path)],
                           partial=tmp_path / 'moleculeace_agreement.partial.jsonl',
                           report=tmp_path / 'moleculeace_agreement.json')


def _finished(run):
    assert agreement.main(run.args) == 0
    assert run.called == NAMES
    run.called.clear()
    return [json.loads(line) for line in run.partial.read_text().splitlines()]


def test_csv_and_npz_digests_control_each_target_independently(run):
    records = _finished(run)
    expected = {name: _digest(c, n) for name, c, n in zip(NAMES, run.csv, run.npz)}
    for rows in (records, json.loads(run.report.read_text())['per_target']):
        assert {r['target']: r['_moleculeace_input'] for r in rows} == expected

    del records[0]['_moleculeace_input']
    records[1]['_moleculeace_input'] = _digest(run.csv[0], run.npz[1])
    records[2]['_moleculeace_input'] = _digest(run.csv[2], run.npz[0])
    for path in (run.csv[3], run.npz[4]):
        path.write_bytes(path.read_bytes()[::-1])
    # A stale record after a valid one must leave the valid record available.
    records.append(dict(records[5], _moleculeace_input='0' * 64))
    run.partial.write_text(''.join(json.dumps(r) + '\n' for r in records) + '{"target":')
    assert agreement.main(run.args) == 0
    assert run.called == NAMES[:5]
    rows = json.loads(run.report.read_text())['per_target']
    assert [r['target'] for r in rows] == NAMES
    assert [r['_moleculeace_input'] for r in rows] == [
        _digest(c, n) for c, n in zip(run.csv, run.npz)]

    # A truncated final line must not consume the first replacement.
    run.called.clear()
    assert agreement.main(run.args) == 0
    assert not run.called


def test_errors_refusals_and_incomplete_agreements_are_retried(run):
    records = _finished(run)
    records[0]['errors'] = {'test': 'failed'}
    records[1]['refused'] = 'refused'
    records[2]['per_fold'][0]['hybrids_refused'] = {'hybrid_bits': 'failed'}
    records[3]['per_fold'][0]['representations'] = ['hybrid_counts']
    records[4]['per_fold'][0]['n_definitions'] = 2
    records[5]['per_fold'][0]['definition_scope'] = 'whole_dataset'
    records[6]['rows'][0]['definition_scope'] = 'whole_dataset'
    records[7]['rows'][0]['fold'] = 1
    records[8]['rows'] = []
    records[8]['per_fold'][0]['n_definitions'] = 0
    records[9]['per_fold'] = []
    records[10]['_identity']['only_fold_0'] = False
    run.partial.write_text(''.join(json.dumps(r) + '\n' for r in records))
    assert agreement.main(run.args) == 0
    assert run.called == NAMES[:11]
    report = json.loads(run.report.read_text())
    assert report['n_targets'] == 30
    assert report['pooled'][0]['n_targets'] == 30


def test_full_agreement_requires_every_fold_once(run, monkeypatch):
    monkeypatch.delenv('KIRBY_PAPER3_SMOKE')
    records = _finished(run)
    records[0]['per_fold'].pop()
    records[0]['rows'].pop()
    records[1]['per_fold'].append(records[1]['per_fold'][0])
    run.partial.write_text(''.join(json.dumps(r) + '\n' for r in records))
    assert agreement.main(run.args) == 0
    assert run.called == NAMES[:2]
    pooled = json.loads(run.report.read_text())['pooled']
    assert {r['fold']: r['n_targets'] for r in pooled} == dict.fromkeys(range(5), 30)


@pytest.mark.parametrize('kind', ['csv', 'npz'])
def test_missing_inputs_stop_a_resume_before_fitting(run, kind):
    _finished(run)
    path = getattr(run, kind)[0]
    path.rename(path.with_suffix('.unavailable'))
    with pytest.raises(ValueError, match=NAMES[0]):
        agreement.main([*run.args, '--targets', ','.join(NAMES)])
    assert not run.called


@pytest.mark.parametrize('index', [0, -1])
def test_inputs_changed_while_scoring_prevent_a_new_report(run, monkeypatch, index):
    _finished(run)
    before = run.report.read_bytes()
    run.csv[-1].write_text('new input')

    def change_input(name, stored, **kwargs):
        # Change either an already resumed target or the one being scored.
        run.npz[index].write_text('changed during fit')
        return run.score(name, stored, **kwargs)

    monkeypatch.setattr(agreement, 'score_target', change_input)
    with pytest.raises(ValueError, match='changed'):
        agreement.main(run.args)
    assert run.called == NAMES[-1:]
    assert run.report.read_bytes() == before
