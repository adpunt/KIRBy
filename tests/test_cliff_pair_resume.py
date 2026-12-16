"""Small checks for the MoleculeACE pair sweep."""
import json
import numpy as np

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
    def fake(name, fold):
        calls.append(fold)
        return [{'fold': fold}], {}
    monkeypatch.setattr(sweep, '_rows_for_fold', fake)
    for identity in ({}, {}, {'smoke': True}):
        sweep._fold_result((tmp_path, identity), 'A', 0)
    assert calls == [0, 0]


def test_resume_and_progress(tmp_path, monkeypatch, capsys):
    calls = []
    def fake(name, *args, **kwargs):
        calls.append(name)
        if name == 'B':
            return dict(target=name, refused='no file', rows=[])
        return dict(target=name, rows=[
            dict(target=name, fold=f, classifier_kind='twin', model='x',
                 representation='a', pair_input='twin', potency_cutoff_log_units=2.,
                 label_rule='threshold', held_out_group=g, matthews_correlation=v)
            for f in range(5) for g, v in [('neither_seen', .1), ('one_seen', .2),
                                           ('both_seen', .3)]])
    monkeypatch.setattr(sweep, 'run_target', fake)
    monkeypatch.setattr(sweep, '_settings', lambda: dict(
        pair_training_scope=['per_target'], pair_classifier_kinds=['twin'],
        pair_label_rules=['threshold'], pair_potency_cutoffs=[2.]))
    out = tmp_path / 'cliff_pair_sweep'
    out.mkdir()
    partial = out / 'cliff_classifier_sweep.partial.jsonl'
    partial.write_text('{"incomplete":')
    for _ in range(2):
        assert sweep.main(['--output', str(out), '--targets', 'A,B']) == 0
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
