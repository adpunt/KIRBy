"""Selected cliff definitions must follow n44 through restart and fold records."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.cliffs import required, settings
from experiments.noise import cliff_rules, d_vs_dprime, n44_detect_and_clean as n44
from test_papers_n44_recovery import cleanups  # noqa: F401


def selection(names='all'):
    return dict(cliff_definitions=names, results=[dict(method='random/remove')])


def choices():
    return dict.fromkeys(required.DEFINITIONS, 'all') | dict(
        coefficients=['tanimoto'], definition_scope=['per_fold'],
        coefficient_rules={'tanimoto': {'max_molecules': 8000}})


def original(cut, spec):
    return hashlib.sha256(json.dumps([cut, spec], sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize('names', ['all', ['named'], ['n25_existing', 'named']])
def test_only_selected_definition_inputs_change_the_id(names, monkeypatch):
    spec = selection(names)
    stored = choices()

    def digest(**changes):
        return required.n44_request_id(None, spec, dict(stored, **changes))

    assert required.n44_needs_definitions(spec)
    assert required.n44_request_id(None, spec) == original(None, spec)
    expected = digest()
    assert len(expected) == 64 and expected != original(None, spec)
    assert digest(held_out_cliff_rule=['unused'], moleculeace_models=['unused']) == expected
    assert digest(coefficient_rules=dict(stored['coefficient_rules'], dice={'max_molecules': 1})) == expected
    assert digest(coefficient_rules={'tanimoto': {'max_molecules': 7999}}) != expected
    assert digest(pair_shares=settings.values('pair_shares', stored)) == expected
    assert digest(target_cliff_shares=[25.0]) != expected
    assert digest(coefficients=None) != expected
    assert required.n44_request_id(None, spec, {}) != expected
    monkeypatch.setattr(cliff_rules, 'GAP_COMPARISON', '>')
    assert digest() != expected


@pytest.mark.parametrize('cut,spec', [(None, None), ({'fold': 0}, None),
                                     (None, selection(['n25_existing']))])
def test_existing_paths_without_new_definitions(tmp_path, monkeypatch, cut, spec):
    assert not required.n44_needs_definitions(spec)
    assert required.n44_request_id(cut, spec, choices()) == original(cut, spec)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    for key in ('KIRBY_N44_SECOND_RUN', 'KIRBY_N44_CUTOFF_SWEEP', 'KIRBY_N44_REQUEST_ID'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, 'read', lambda: pytest.fail('Unexpected cliff settings read'))
    expected = tmp_path
    if cut:
        monkeypatch.setenv('KIRBY_N44_CUTOFF_SWEEP', json.dumps(cut))
        expected = tmp_path / 'cutoff_sweep' / original(cut, spec)
    if spec:
        path = tmp_path / 'selection.json'
        path.write_text(json.dumps(spec))
        monkeypatch.setenv('KIRBY_N44_SECOND_RUN', str(path))
        expected = tmp_path / 'variant_cleanups' / original(cut, spec)
    assert Path(n44.sweep_output(tmp_path)) == expected


@pytest.fixture
def requested(tmp_path, monkeypatch):
    spec, stored = selection(), choices()
    pick = tmp_path / 'variants.json'
    pick.write_text(json.dumps(spec))
    source = tmp_path / 'task.json'
    source.write_text(json.dumps(stored))
    digest = required.n44_request_id(None, spec, stored)
    monkeypatch.delenv('KIRBY_N44_CUTOFF_SWEEP', raising=False)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_N44_SECOND_RUN', str(pick))
    monkeypatch.setenv('KIRBY_CLIFF_SETTINGS', str(source))
    monkeypatch.setenv('KIRBY_N44_REQUEST_ID', digest)
    return source, digest


def test_changed_request_stops_before_reuse_or_write(requested, tmp_path, monkeypatch):
    source, digest = requested
    assert Path(n44.sweep_output(tmp_path)) == tmp_path / 'variant_cleanups' / digest
    with pytest.raises(ValueError, match='Wrong output directory'):
        n44._run_one_condition({}, {}, tmp_path, 'logd')
    source.write_text(json.dumps(dict(choices(), coefficients=['dice'])))
    with pytest.raises(ValueError, match='request ID'):
        n44.sweep_output(tmp_path)
    with pytest.raises(ValueError, match='request ID'):
        n44.run({}, {}, tmp_path, 'logd')
    monkeypatch.delenv('KIRBY_N44_REQUEST_ID')
    with pytest.raises(ValueError, match='request ID'):
        n44.sweep_output(tmp_path)
    assert not (tmp_path / 'variant_cleanups').exists()
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert Path(n44.sweep_output(tmp_path)).name == original(None, selection())


def test_writer_uses_one_copy_for_all_passes_and_checkpoints(cleanups, requested, tmp_path, monkeypatch):
    source, digest = requested
    original_read = settings.read
    reads = []

    def read():
        reads.append(settings.path())
        return original_read()

    def context(*args, stored, **kwargs):
        source.write_text(json.dumps(dict(choices(), coefficients=['dice'])))
        return 'fold', stored, {'fold': 0}

    def masks(ctx, stored, wanted, labels, fold, draw):
        assert stored == choices()
        index = np.arange(len(labels))
        return [('rule', index == 0, index == 1, 1)], {}, [], {}

    monkeypatch.setattr(settings, 'read', read)
    monkeypatch.setattr(n44, 'fold_cliff_context', context)
    monkeypatch.setattr(n44, 'pass_cliff_sets', masks)
    n44.run(cleanups.data, {'n_splits': 5, 'only_folds': [0]}, tmp_path, 'logd',
            noise_condition='gaussian', force_rerun=True)
    assert reads == [source]
    folder = tmp_path / 'variant_cleanups' / digest / n44.EXP_ID
    summary = json.loads((folder / 'logd__gaussian.json').read_text())
    assert summary['n44_request_id'] == digest
    assert summary['input_fingerprint']['n44_request_id'] == digest
    for tag in ('units', 'folds', 'cliff_definitions'):
        checkpoint, = folder.glob(f'*.{tag}.jsonl')
        assert {r['fingerprint']['n44_request_id'] for r in d_vs_dprime.jsonl_records(checkpoint)} == {digest}
    with pytest.raises(ValueError, match='request ID'):
        n44.sweep_output(tmp_path)


def test_saved_variant_must_pass_the_ledger_check_before_both_workers_skip(
        cleanups, requested, tmp_path, monkeypatch):
    from experiments.noise import noise_identity
    source, digest = requested

    def masks(context, stored, wanted, labels, fold, draw):
        index = np.arange(len(labels))
        return [('rule', index == 0, index == 1, 1)], {}, [], {}

    monkeypatch.setattr(n44, 'fold_cliff_context', lambda *a, **kw: ('fold', {}, {'fold': 0}))
    monkeypatch.setattr(n44, 'pass_cliff_sets', masks)
    path = tmp_path / 'variant_cleanups' / digest / n44.EXP_ID / 'logd__gaussian.json'
    n44.run(cleanups.data, {'n_splits': 5, 'only_folds': [0]}, tmp_path, 'logd',
            noise_condition='gaussian')
    summary = json.loads(path.read_text())
    ids = summary['input_fingerprint']['reduced_search_ids']

    def reason():
        return noise_identity.reuse_problem(path, n44.EXP_ID, 'logd', 'gaussian', summary, ids)

    assert reason() is None
    del summary['n44_request_id']
    assert 'request ID' in reason()
    summary['n44_request_id'] = digest
    marker, = path.parent.glob('*.rows.jsonl.reduced')
    original = marker.read_bytes()
    record = json.loads(original)
    del record['n44_request_id']
    marker.write_text(json.dumps(record))
    assert 'Stale reduced search' in reason()
    marker.write_bytes(original)
    folds, = path.parent.glob('*.folds.jsonl')
    original = folds.read_bytes()
    folds.write_bytes(original.replace(digest.encode(), b'old'))
    assert 'stale variant fold' in reason()
    folds.write_bytes(original)
    assert reason() is None
    source.write_text(json.dumps(dict(choices(), coefficients=['cosine'])))
    assert 'stale cleanup request' in reason()
