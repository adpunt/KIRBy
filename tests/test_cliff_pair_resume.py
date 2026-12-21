"""Small checks for the MoleculeACE pair sweep."""
import json
import numpy as np
import pytest

from experiments.cliffs import cliff_classifier_sweep as sweep
from experiments.cliffs import cliff_run_progress as progress


def test_combined_fit_reports_each_target():
    data = {'target_names': np.array(['A', 'A', 'B', 'B'])}
    scores = dict(sweep._target_scores('pooled', data, np.arange(4),
                                      np.array([0, 1, 0, 1]), [0, 1, 1, 0], .5))
    assert scores['A']['matthews_correlation'] == 1
    assert scores['B']['matthews_correlation'] == -1


def test_interrupted_fold_resume(tmp_path, monkeypatch):
    calls = []
    def fake(name, fold, *, fits):
        calls.append(fold)
        return [{'fold': fold}], {}
    monkeypatch.setattr(sweep, '_rows_for_fold', fake)
    for identity in ({}, {}, {'smoke': True}):
        sweep._fold_result((tmp_path, identity), 'A', 0)
    assert calls == [0, 0]


def test_resume_and_progress(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(sweep.saved, 'inputs', lambda *args: {'A': 'input-a', 'B': None})
    def fake(name, *args, **kwargs):
        calls.append(name)
        if name == 'B':
            return dict(target=name, refused='no file', rows=[])
        groups = [('neither_seen', .1), ('one_seen', .2), ('both_seen', .3)]
        coverage = sweep.saved.coverage({
            ('twin', 'x', 'a', 'twin', 2., 'threshold'): [(name, g, 10, 3) for g, _ in groups]})
        return dict(target=name, _expected_scores={str(f): coverage for f in range(5)}, rows=[
            dict(target=name, fold=f, classifier_kind='twin', model='x',
                 representation='a', pair_input='twin', potency_cutoff_log_units=2.,
                 label_rule='threshold', held_out_group=g, matthews_correlation=v,
                 n_pairs=10, n_cliff_pairs=3, share_cliff_pairs=.3,
                 balanced_accuracy=.5, auroc=.5)
            for f in range(5) for g, v in groups])
    monkeypatch.setattr(sweep, 'run_target', fake)
    monkeypatch.setattr(sweep, '_settings', lambda: dict(
        pair_training_scope=['per_target'], pair_classifier_kinds=['twin'],
        pair_label_rules=['threshold'], pair_potency_cutoffs=[2.]))
    out = tmp_path / 'cliff_pair_sweep'
    out.mkdir()
    partial = out / 'cliff_classifier_sweep.partial.jsonl'
    partial.write_text('{"incomplete":')
    for _ in range(2):
        assert sweep.main(['--output', str(out), '--targets', 'A,B']) == 1
    assert calls == ['A', 'B', 'B']
    assert len(list(progress.read_attempts(partial))) == 3
    assert json.loads((out / 'cliff_classifier_sweep.json').read_text())['resumed'] == ['A']
    capsys.readouterr()
    progress.pair_sweep(tmp_path)
    text = capsys.readouterr().out
    assert text.index('0.1000') < text.index('0.2000') < text.index('0.3000')
    assert text.count('REFUSED B') == 1
    assert '1 of 2 targets with scores, 1 refused' in text


def test_one_fit_scores_three_groups(monkeypatch):
    calls = []
    def predict(X, fit, y, test):
        calls.append(len(y))
        return test['delta'] - 1.5
    monkeypatch.setattr(sweep.CC, 'fit_twin_network', predict)
    i, j = np.triu_indices(15, k=1)
    pairs = dict(i=i, j=j, delta=np.where((i+j) % 2, 3., 0.),
                 core=i, sub_i=i, sub_j=j)
    data = dict(smiles=list(range(15)), reps={'a': np.eye(15)})
    axes = dict(pair_potency_cutoffs=[2.], pair_label_rules=['threshold'],
                pair_classifier_kinds=['twin'])
    rows, errors = sweep._rows_for_fold('A', 0, np.arange(10), np.arange(10, 15),
                                        data, pairs, None, axes, ['a'], None, False)
    assert len(calls) == 1 and not errors
    assert {r['held_out_group'] for r in rows} == {'neither_seen', 'one_seen', 'both_seen'}
    assert all(r['matthews_correlation'] == 1. for r in rows)


def _pair_request():
    i, j = np.triu_indices(15, k=1)
    pairs = dict(i=i, j=j, delta=np.where((i+j) % 2, 3., 0.),
                 core=i, sub_i=i, sub_j=j)
    data = dict(smiles=list(range(15)), reps={'a': np.eye(15), 'b': np.eye(15) * 2},
                theirs=np.arange(15) % 2)
    axes = dict(pair_potency_cutoffs=[2.], pair_label_rules=['threshold'],
                pair_classifier_kinds=['twin'])
    return (np.arange(10), np.arange(10, 15), data, pairs, None, axes, ['a', 'b'], None, False)


def test_restart_keeps_complete_fits_and_retries_only_errors(tmp_path, monkeypatch):
    calls = []

    def predict(X, fit, y, test):
        calls.append(X[0, 0])
        if len(calls) == 2:
            raise RuntimeError('fit failed')
        return test['delta'] - 1.5

    monkeypatch.setattr(sweep.CC, 'fit_twin_network', predict)
    args = _pair_request()
    request = tmp_path, {'inputs': {'A': 'first'}}
    first, errors = sweep._fold_result(request, 'A', 0, *args)
    assert len(first) == 3 and len(errors) == 1
    log = tmp_path / 'cliff_classifier_sweep.A.fold0.fits.jsonl'
    with log.open('a') as stream:
        stream.write('{"request":')
    second, errors = sweep._fold_result(request, 'A', 0, *args)
    assert not errors and second[:3] == first and len(second) == 6
    assert calls == [1, 2, 2]
    path = tmp_path / 'cliff_classifier_sweep.A.fold0.json'
    for contents in ('{"incomplete":', json.dumps({**json.loads(path.read_text()), 'rows': first})):
        path.write_text(contents)
        assert sweep._fold_result(request, 'A', 0, *args) == (second, {})
    assert calls == [1, 2, 2]
    assert len(list(progress.read_attempts(log))) == 2
    sweep._fold_result((tmp_path, {'inputs': {'A': 'changed'}}), 'A', 0, *args)
    assert calls == [1, 2, 2, 1, 2]


def test_interrupt_before_fold_retries_missing_fit(tmp_path, monkeypatch):
    calls = []

    def predict(X, fit, y, test):
        calls.append(X[0, 0])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return test['delta'] - 1.5

    monkeypatch.setattr(sweep.CC, 'fit_twin_network', predict)
    with pytest.raises(KeyboardInterrupt):
        sweep._fold_result((tmp_path, {}), 'A', 0, *_pair_request())
    assert not list(tmp_path.glob('*.json'))
    scores, errors = sweep._fold_result((tmp_path, {}), 'A', 0, *_pair_request())
    assert not errors and len(scores) == 6 and calls == [1, 2, 2]


def test_all_groups_and_key_parts_survive_a_failed_per_molecule_fit(tmp_path, monkeypatch):
    args = _pair_request()
    args[5].update(pair_classifier_kinds=['per_molecule', 'pair_vector'],
                   pair_vector_models=['first', 'second'], pair_inputs=['absdiff', 'sum_absdiff'])
    calls = []

    def predict(name, X, y, test):
        calls.append((name, len(y), X.shape[1]))
        if len(calls) == 11:
            return np.full(len(test), np.nan)
        return np.full(len(test), .25)

    monkeypatch.setattr(sweep.CC, 'fit_pair_vector_model', predict)
    first, errors = sweep._fold_result((tmp_path, {}), 'A', 0, *args)
    assert len(first) == 27 and len(errors) == 1 and len(calls) == 12
    monkeypatch.setattr(sweep.CC, 'pair_vectors', lambda *a, **kw: pytest.fail('repeated pair fit'))
    second, errors = sweep._fold_result((tmp_path, {}), 'A', 0, *args)
    assert len(second) == 28 and not errors
    assert calls[-1] == calls[10] and len(calls) == 13


def test_changed_labels_and_representations_invalidate_fits(tmp_path):
    csv, npz = tmp_path / 'A.csv', tmp_path / 'sim_A.npz'
    csv.write_text('old')
    npz.write_bytes(b'one')
    old = sweep.saved.identity(['A'], tmp_path, tmp_path, {}, None, False)
    record = sweep.saved.sealed(dict(target='A', _identity=old, rows=[{'fold': 0}]))
    assert sweep.saved.complete(record, old, 'A', [0])
    assert not sweep.saved.complete(record, old, 'A', range(5))
    assert not sweep.saved.complete(record, old, 'B', [0])
    for path, change in ((csv, 'new'), (npz, 'two')):
        before = path.read_bytes()
        path.write_text(change)
        current = sweep.saved.identity(['A'], tmp_path, tmp_path, {}, None, False)
        assert not sweep.saved.complete(record, current, 'A', [0])
        path.write_bytes(before)
    with sweep.saved.writer(tmp_path):
        with pytest.raises(ValueError, match='already writing'), sweep.saved.writer(tmp_path):
            pytest.fail('second writer entered')
    with sweep.saved.writer(tmp_path):
        pass


def test_registry_limits_count_molecules_and_pairs_separately(monkeypatch):
    from experiments.cliffs import pair_workload
    train, test, data, pairs, _, axes, reps, _, _ = _pair_request()
    axes.update(pair_classifier_kinds=['per_molecule', 'pair_vector', 'mmp_kernel', 'twin'],
                pair_vector_models=['svm', 'rf'], pair_inputs=['absdiff', 'sum_absdiff'])
    count, errors = pair_workload._counts(sweep, data, pairs, [(0, train, test)], axes, reps,
                                          {'svm': 10})
    assert not errors and count['fits'] == 15
    assert count['svm_molecules'] == 0 and count['svm_pairs'] == 4
    assert count['matrix_bytes'] == count['max_pairs'] ** 2 * 8
    combined = sweep._combined_pairs([data, data], [pairs, pairs])
    assert np.array_equal(combined['i'][len(pairs['i']):], pairs['i'] + len(data['smiles']))
    assert combined['i'][0] == pairs['i'][0] == 0


def test_separate_fit_survives_restoring_another_target(tmp_path):
    first = {'inputs': {'A': 'a', 'B': None}, 'targets': ['A', 'B']}
    restored = dict(first, inputs={'A': 'a', 'B': 'b'})
    assert sweep.saved.for_target(first, 'A') == sweep.saved.for_target(restored, 'A')
    for name in ('B', 'pooled'):
        before = sweep.saved.for_target(first, name)
        assert before != sweep.saved.for_target(restored, name)
        record = sweep.saved.sealed(dict(target=name, _identity=before, rows=[{'fold': 0}]))
        assert not sweep.saved.complete(record, before, name, [0])


def test_recover_kernel_without_building_fingerprints(tmp_path, monkeypatch):
    args = list(_pair_request())
    args[5]['pair_classifier_kinds'] = ['mmp_kernel']
    calls = []

    def fragments(pairs):
        calls.append(1)
        return {'core': pairs['delta']}

    monkeypatch.setattr(sweep, '_fragment_blocks', fragments)
    monkeypatch.setattr(sweep.CC, 'fit_mmp_kernel_svm', lambda train, test, y: (test['core'], 1.))
    args[4] = sweep._lazy_blocks(args[3])
    first = sweep._fold_result((tmp_path, {}), 'A', 0, *args)
    assert first[0] and not first[1]
    (tmp_path / 'cliff_classifier_sweep.A.fold0.json').write_text('{"incomplete":')
    args[4] = sweep._lazy_blocks(args[3])
    assert sweep._fold_result((tmp_path, {}), 'A', 0, *args) == first
    assert calls == [1]
