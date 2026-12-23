"""Small files only. No dataset loads, representations or fits."""
from pathlib import Path
import json
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src'), str(ROOT)]
from experiments.papers import plan, pretraining, pretraining_inputs as inp
from scripts.build_pretraining_molecule_list import read_source


@pytest.fixture(autouse=True)
def synthetic_qm9_keys(monkeypatch):
    from experiments.papers import qm9_structures
    monkeypatch.setattr(qm9_structures, 'exclusion_keys', lambda: frozenset({'excluded'}))


def synthetic_exclusions(keys):
    keys.write_text('excluded\n')
    tasks = {}
    for name in plan.PRETRAINING_DATASETS:
        tasks[name] = dict(unique_inchikeys=1, smiles_rdkit_could_not_read=0,
                           inchikeys=1, molecules_loaded=1)
        (keys.parent / (name + '.inchikeys.txt')).write_text('excluded\n')
    (keys.parent / 'eleven_datasets.record.json').write_text(json.dumps(
        dict(datasets=tasks, unique_inchikeys_across_all=1)))


def test_builder_and_ledger_keep_measurements_in_molecule_order(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from scripts import build_pretraining_molecule_list as builder
    from experiments.papers import pretraining_files

    keys = tmp_path / 'exclude'
    synthetic_exclusions(keys)
    paths = [tmp_path / code for code in inp.CORPORA]
    common = ['--has-header', 'true', '--sep', 'comma', '--smiles-field', 'smiles',
              '--processes', '1', '--exclude', str(keys), '--source', 'synthetic']

    def identify(names):
        return [None if name == 'unreadable' else name for name in names]

    monkeypatch.setattr(builder, '_keys', identify)
    monkeypatch.setattr(builder.mp, 'Pool', lambda n: nullcontext(SimpleNamespace(imap=map)))
    for i, (code, path) in enumerate(zip(inp.CORPORA, paths)):
        source = tmp_path / f'{code}.csv'
        source.write_text('smiles,pActivity\nC,1\nexcluded,2\nCC,3\nunreadable,4\nCCC,5\n'
                          'CCCC,6\nCCCCC,7\nCCCCCC,8\n' + ('CCCCCCC,9\n' if i else ''))
        args = [*common, '--molecules', str(source), '--out', str(path), '--corpus', code]
        if code == 'chembl':
            args += ['--activity-field', 'pActivity']
        assert builder.main(args) == 0
        with pytest.raises(FileExistsError):
            builder.main(args)
    assert paths[0].read_text().splitlines() == ['C', 'CC', 'CCC', 'CCCC', 'CCCCC', 'CCCCCC']
    labels = Path(str(paths[0]) + '.pActivity')
    assert list(map(float, labels.read_text().splitlines())) == [1, 3, 5, 6, 7, 8]
    assert pretraining_files.report_lists(*paths) == 0


def test_two_builders_cannot_mix_molecules_records_and_labels(tmp_path, monkeypatch):
    from scripts import build_pretraining_molecule_list as builder

    out = tmp_path / 'new.list'
    args = ['--corpus', 'chembl', '--activity-field', 'pActivity',
            '--molecules', 'unused', '--smiles-field', 'smiles', '--sep', 'comma',
            '--has-header', 'true', '--exclude', 'unused', '--out', str(out),
            '--source', 'synthetic', '--processes', '1']
    with monkeypatch.context() as patch:
        def while_locked(*_):
            with pytest.raises(FileExistsError, match='Another job'):
                builder.main(args)
            return 0
        patch.setattr(builder, '_build', while_locked)
        assert builder.main(args) == 0
    assert not out.exists()
    record = Path(str(out) + '.record.json')
    record.symlink_to(tmp_path / 'absent')
    with pytest.raises(FileExistsError, match='record.json'):
        builder.main(args)
    assert record.is_symlink() and not record.exists()


# Synthetic list lengths. Nothing in production fixes a length: a list is as
# long as its build produced, and the build file records it.
SYNTHETIC_COUNTS = {'chembl': 2, 'chembl_zinc15': 3}


@pytest.fixture
def pt(tmp_path, monkeypatch):
    settings = dict(inp.defaults(), model='dnn', fractions_hidden=inp.FRACTIONS,
                    hidden_sizes=inp.SIZES, standardize_features=True,
                    further_training=dict(learning_rate=0.001, batch_size=1024, patience=30))
    settings['losses'] = dict.fromkeys(settings['losses'], 'mean_squared_error')
    keys = tmp_path / 'excluded'
    synthetic_exclusions(keys)
    for code, n in SYNTHETIC_COUNTS.items():
        path = tmp_path / code
        settings['molecule_lists'][code] = str(path)
        path.write_text('CC\nCO\n' + ('C\n' if n == 3 else ''))
        activity = Path(str(path) + '.pActivity')
        if n == 2:
            activity.write_text('0.5\n1\n')
        record = dict(corpus=code, source='test', excluded_tasks=list(plan.PRETRAINING_DATASETS),
                      molecules_in_fixed_list=n, molecules_in_downloaded_file=n+1,
                      molecules_removed_by_exclusion=1, molecules_rdkit_could_not_read=0,
                      exclusion_list=str(keys), inchikeys_in_exclusion_list=1,
                      exclusion_sha256=inp.digest(keys), molecules_sha256=inp.digest(path),
                      activity_sha256=inp.digest(activity) if n == 2 else None)
        Path(str(path) + '.build.json').write_text(json.dumps(record))
    return settings


def test_exclusions_check_all_tasks_and_union(tmp_path, monkeypatch):
    from experiments.papers import qm9_structures
    monkeypatch.setattr(qm9_structures, 'exclusion_keys', lambda: frozenset({'qm9'}))
    tasks = {}
    for name in plan.PRETRAINING_DATASETS:
        tasks[name] = dict(unique_inchikeys=1, smiles_rdkit_could_not_read=0,
                           inchikeys=1, molecules_loaded=1)
        (tmp_path / (name + '.inchikeys.txt')).write_text(name)
    path = tmp_path / 'keys'
    path.write_text('\n'.join(tasks))
    record = tmp_path / 'eleven_datasets.record.json'
    record.write_text(json.dumps(dict(datasets=tasks, unique_inchikeys_across_all=len(tasks))))
    assert inp.exclusions(path) == set(tasks)
    with monkeypatch.context() as other:
        other.setattr(qm9_structures, 'exclusion_keys', lambda: frozenset({'earlier'}))
        with pytest.raises(ValueError, match='corrected structures'):
            inp.exclusions(path)
    path.write_text('wrong')
    with pytest.raises(ValueError):
        inp.exclusions(path)
    del tasks['qm9']
    record.write_text(json.dumps(dict(datasets=tasks)))
    with pytest.raises(ValueError):
        inp.exclusions(path)


def test_labels_in_source_order(tmp_path):
    path = tmp_path / 'source.csv'
    path.write_text('note,pActivity,SMILES\n"with,comma",2.1,C\nz,1.1,CC\n')
    assert read_source(path, 'smiles', ',', True, 'pActivity') == (['C', 'CC'], [2.1, 1.1])
    path.write_text('pActivity,smiles\nNaN,CC\n')
    with pytest.raises(ValueError):
        read_source(path, 'smiles', ',', True, 'pActivity')


@pytest.mark.parametrize('objective', plan.PRETRAINING_OBJECTIVES)
def test_worker_arguments_and_both_counts(pt, objective):
    assert inp.hold(pt, objective) is None
    args = pretraining.build_parser().parse_args(
        ['logd', '--fold', '0', '--objective', objective, '--output', 'unused',
         *inp.arguments(pt, objective)])
    record, smiles, labels = pretraining.load_inputs(args)
    assert len(smiles) == SYNTHETIC_COUNTS[inp.CORPUS[objective]]
    if objective == 'chembl_activity':
        assert labels.tolist() == [0.5, 1.0]
    else:
        assert labels is None
    Path(args.pretraining_molecules).write_text('changed')
    assert 'changed' in inp.hold(pt, objective)


def test_no_legacy_fallback_and_missing_values(pt):
    assert inp.hold({'molecule_list': 'legacy'}, 'hidden_features')
    for key in ('further_training', 'standardize_features'):
        assert inp.hold(dict(pt, **{key: None}), 'hidden_features')
    for objective in inp.CORPUS:
        legacy = dict(pt, standardize_features=False)
        assert 'standardize_features must be true' in inp.hold(legacy, objective)
        with pytest.raises(ValueError, match='standardize_features must be true'):
            inp.arguments(legacy, objective)
    activity = Path(pt['molecule_lists']['chembl'] + '.pActivity')
    activity.write_text('1\n0.5\n')
    assert inp.hold(pt, 'chembl_activity')
    assert not inp.hold(pt, 'hidden_features')


def test_missing_task_exclusion_stops_before_training(pt, tmp_path):
    args = pretraining.build_parser().parse_args(
        ['logd', '--fold', '0', '--objective', 'hidden_features', '--output', 'unused',
         *inp.arguments(pt, 'hidden_features')])
    (tmp_path / 'qm9.inchikeys.txt').write_text('different\n')
    with pytest.raises(ValueError, match='QM9 exclusion list differs'):
        pretraining.load_inputs(args)


def test_different_exclusions_between_molecule_lists_hold_pretraining(pt):
    path = Path(pt['molecule_lists']['chembl_zinc15'] + '.build.json')
    record = json.loads(path.read_text())
    record['exclusion_sha256'] = 'changed'
    path.write_text(json.dumps(record))
    assert 'different exclusions' in inp.hold(pt, 'hidden_features')


def test_restart_compares_features_and_fold():
    pairs = [('a', 0)]
    identity = dict(input_width=2, output_width=1, objective='chembl_activity',
                    hidden_sizes=inp.SIZES, fold=2)
    ckpt = dict(identity, identity=identity, state_dict={'a': 1},
                fraction_hidden=0.15, feature_choice=pairs)
    with pytest.raises(ValueError, match='parameters'):
        pretraining.check_checkpoint(ckpt, identity, 0.15, pairs)
    with pytest.raises(ValueError):
        pretraining.check_checkpoint(ckpt, dict(identity, fold=3), 0.15, pairs)
    with pytest.raises(ValueError):
        pretraining.check_checkpoint(ckpt, identity, 0.15, [('a', 1)])


def test_matching_text_file_digests_do_not_prove_a_network(pt, tmp_path):
    obj = 'chembl_activity'
    saved = tmp_path / 'saved'
    saved.write_text('test')
    score = dict(scored=True, heldout_score=0.5)
    result = dict(dataset='logd', objective=obj, fold=1, n_outer_folds=5, model='dnn',
                  result_schema=inp.RESULT_SCHEMA, metric='rmse', lower_is_better=True,
                  search='reps_excluded', search_space='full', search_pruning='none',
                  representations_left_out=','.join(plan.REPS_EXCLUDED_REPS),
                  n_features=10, blueprint_reps=['synthetic'],
                  hidden_sizes=inp.SIZES, fractions_hidden=inp.FRACTIONS, result_status='ok',
                  input_manifest=inp.manifest(inp.molecule_path(pt, obj), obj),
                  pretraining_molecules=str(inp.molecule_path(pt, obj)),
                  training_options=inp.options(pt, obj), n_pretraining_molecules=2,
                  feature_choice=str(saved), feature_choice_sha256=inp.digest(saved),
                  per_fraction={str(f): dict(checkpoint=str(saved), checkpoint_sha256=inp.digest(saved),
                                            fraction_hidden=f, no_further_training=score,
                                            trained_further=score) for f in inp.FRACTIONS})
    with pytest.raises(ValueError):
        inp.validate_result(result, pt, 'logd', obj, 1, 5,
                            result_path=tmp_path / 'logd__chembl_activity__f1.json')
