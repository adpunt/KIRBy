"""A same-sized file or a completed step cannot substitute for the right inputs."""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from experiments.papers import check_moleculeace_files as check
from experiments.papers import check_paper3_dependencies as dependencies


@pytest.fixture
def arrays(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path))
    from experiments.similarity_metrics import build_moleculeace as builder
    smiles = ['C', 'c1ccccc1']
    source = tmp_path / 'CHEMBL1862_Ki.csv'
    source.write_text('smiles,y [pEC50/pKi],cliff_mol\nC,1.33,1\nc1ccccc1,3.5,0\n')
    mols = [builder.Chem.MolFromSmiles(s) for s in smiles]
    values = dict(smiles=smiles, y=[1.33, 3.5], groups=builder.scaffolds(mols),
                  tanimoto=builder.tanimoto(mols), **builder.featurize(mols))
    return source, tmp_path / 'sim_CHEMBL1862_Ki.npz', values, builder


@pytest.mark.parametrize('name', ('smiles', 'y', 'groups'))
def test_same_length_is_not_enough(arrays, name):
    source, path, values, builder = arrays
    values[name] = values[name][::-1]
    np.savez(path, **values)
    with pytest.raises(ValueError, match='Incorrect ' + name):
        check.check_arrays(source, path, builder)


@pytest.mark.parametrize('name', (*check.FINGERPRINTS, 'tanimoto', 'desc'))
def test_every_requested_view_is_required(arrays, name):
    source, path, values, builder = arrays
    del values[name]
    np.savez(path, **values)
    with pytest.raises(ValueError, match='missing MoleculeACE views'):
        check.check_arrays(source, path, builder)


@pytest.mark.parametrize('name,value', [('tanimoto', np.ones((2, 1))),
                                        ('atompair', np.zeros((2, 512))),
                                        ('rdkit', np.full((2, 1024), np.nan))])
def test_incomplete_array_values(arrays, name, value):
    source, path, values, builder = arrays
    values[name] = value
    np.savez(path, **values)
    with pytest.raises(ValueError, match='Invalid ' + name):
        check.check_arrays(source, path, builder)


def test_no_evidence_for_an_old_file_forces_a_private_build(arrays, monkeypatch):
    source, path, values, builder = arrays
    np.savez(path, **{**values, 'ecfp4': values['ecfp6']})
    calls = []
    def build(csv_path):
        calls.append(csv_path)
        np.savez(Path(builder.OUT) / path.name, **values)
    monkeypatch.setattr(builder, 'build', build)
    for version in ('current', 'current', 'new'):
        check.build_target(source, path.parent, builder, version)
    assert calls == [str(source)] * 2
    with np.load(path) as store:
        np.testing.assert_array_equal(store['ecfp4'], values['ecfp4'])


def test_worker_rejects_a_stale_report_before_fitting(tmp_path, monkeypatch):
    from experiments.papers import worker
    monkeypatch.setattr(worker, 'command_for',
                        lambda *a, **kw: ([], {'KIRBY_PAPER3_SMOKE': '1'}, tmp_path))
    data = tmp_path / 'moleculeace_benchmark'
    data.mkdir()
    for name in check.MOLECULEACE_TARGETS:
        (data / f'{name}.csv').touch()
    names = sorted(check.MOLECULEACE_TARGETS)
    (tmp_path / 'build_moleculeace.json').write_text(json.dumps(dict(n_targets=30, targets=names)))
    for key in ('cliff_classifier_sweep', 'moleculeace_agreement', 'moleculeace_cliff_model'):
        with pytest.raises(ValueError, match='build record'):
            worker.prepared_command('cross:' + key, {}, 'paper3', key, tmp_path)
    (data / f'{names[0]}.csv').rename(data / 'CHEMBL_unknown.csv')
    with pytest.raises(ValueError, match=names[0]):
        check.sources(data)


@pytest.mark.parametrize('failure', ['no change', 'bad mask', 'different fold',
                                     'missing identity', 'ignores groups', 'all changed'])
def test_grouped_flip_must_affect_the_same_molecules(failure):
    calls = []
    def inject(data, *args, train_idx, groups):
        calls.append(True)
        clean = data['labels'][train_idx]
        moved = (train_idx % 9 == 0) & (failure != 'no change')
        if failure == 'different fold' and len(calls) == 2:
            moved = ~moved
        if failure == 'all changed':
            moved[:] = True
        info = {} if failure == 'missing identity' else {'noise_spec_id': 'expected'}
        return clean ^ moved, ~moved if failure == 'bad mask' else moved, info
    with pytest.raises(ValueError):
        dependencies.check_flip(inject, 'expected')


@pytest.mark.parametrize('label,expected', [('true', 1), ('1.0', 1), ('Yes', 1),
                                             ('FALSE', 0), ('0.0', 0), ('no', 0)])
def test_benchmark_label_spellings(tmp_path, label, expected):
    source = tmp_path / 'target.csv'
    source.write_text(f'smiles,y [pEC50/pKi],cliff_mol\nC,1,{label}\n')
    assert check.read_source(source)[2] == [expected]
    source.write_text('smiles,y [pEC50/pKi],cliff_mol\nC,1,unknown\n')
    with pytest.raises(ValueError):
        check.read_source(source)


def test_cliff_model_report_requires_all_fits_and_current_inputs(tmp_path, monkeypatch):
    from experiments.cliffs import moleculeace_cliff_model as model, moleculeace_agreement as agreement
    from experiments.papers import paper3_results as audit

    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '1')
    monkeypatch.delenv('KIRBY_CLIFF_SETTINGS', raising=False)
    data, reps = tmp_path / 'moleculeace_benchmark', tmp_path / 'moleculeace_reps'
    data.mkdir()
    reps.mkdir()
    monkeypatch.setattr(agreement, 'CSV_DIR', data)
    monkeypatch.setattr(agreement, 'REP_DIR', reps)
    for name in check.MOLECULEACE_TARGETS:
        (data / f'{name}.csv').write_text(name)
        (reps / f'sim_{name}.npz').write_bytes(name.encode())
    current = agreement.papers_inputs(sorted(check.MOLECULEACE_TARGETS))
    monkeypatch.setattr(check, 'verify_build', lambda directory: current)

    def run(name, reps_wanted):
        assert reps_wanted is None
        def score(kind, classifier=None, view=None, **kw):
            return dict(target=name, arm=kind, fold=0, model=classifier, representation=view,
                        n_molecules=12, n_cliff_molecules=5, what_it_is='synthetic',
                        matthews_correlation=0., accuracy=.5, auroc=.5, **kw)
        scores = [score('majority_class')]
        scores.extend(score('rule:' + rule, scope='per_fold', held_out_cliff_rule='same_as_training')
                      for rule in ('n01', 'moleculeace'))
        names = [*check.FINGERPRINTS, 'desc', 'hybrid', 'hybrid__distance1',
                 'hybrid_bits', 'hybrid_bits__rf', 'hybrid_bits__svm', 'hybrid_counts__rf',
                 'hybrid_counts__svm', 'hybrid_counts__similarity']
        scores.extend(score('trained_model', m, v)
                      for m, v in product(('rf', 'lightgbm', 'svm'), names))
        return dict(target=name, rows=scores, errors={})

    monkeypatch.setattr(model, 'run_target', run)
    assert model.main(['--output', str(tmp_path)]) == 0
    path = tmp_path / 'moleculeace_cliff_model.json'
    result = json.loads(path.read_text())
    def validate():
        audit.validate_result(path, 'cross:moleculeace_cliff_model', 'moleculeace_cliff_model',
                              result, dict(paper3_smoke=True, paper3={}))
    validate()
    target = result['per_target'][0]
    assert target['_moleculeace_input'] == current[target['target']]
    previous = target.pop('_moleculeace_input')
    with pytest.raises(ValueError, match='inputs'):
        validate()
    target['_moleculeace_input'] = previous
    fit = target['rows'].pop()
    with pytest.raises(ValueError, match='Incomplete classifiers'):
        validate()
    target['rows'].append(fit)
    fit['accuracy'] = float('nan')
    with pytest.raises(ValueError, match='Invalid cliff classifier score'):
        validate()
    fit['accuracy'] = 0.5
    result['models'].remove('svm')
    with pytest.raises(ValueError, match='models or rules'):
        validate()
