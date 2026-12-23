"""Synthetic files only. No dataset or training calls."""
import errno
import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import plan, pretraining_files as files, pretraining_inputs as inputs


# How many molecules each synthetic list holds. The production code records a
# list's length in its own build file and checks that, so a test fixture picks
# whatever length is convenient.
SYNTHETIC_COUNTS = {'chembl': 6, 'chembl_zinc15': 7}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    from experiments.papers import qm9_structures
    monkeypatch.setattr(qm9_structures, 'exclusion_keys', lambda: frozenset({'excluded'}))
    repo = tmp_path / 'repo'
    repo.mkdir()
    monkeypatch.setattr(plan, 'REPO', repo)
    monkeypatch.chdir(tmp_path)
    pt = dict(inputs.defaults(), model='dnn', fractions_hidden=inputs.FRACTIONS,
              hidden_sizes=inputs.SIZES, standardize_features=True)
    keys = repo / 'union'
    keys.write_text('excluded\n')
    tasks = {}
    for task in plan.PRETRAINING_DATASETS:
        (repo / f'{task}.inchikeys.txt').write_text('excluded\n')
        tasks[task] = dict(unique_inchikeys=1, inchikeys=1, molecules_loaded=1,
                           smiles_rdkit_could_not_read=0)
    (repo / 'eleven_datasets.record.json').write_text(
        json.dumps(dict(datasets=tasks, unique_inchikeys_across_all=1)))
    activity = repo / 'chembl.pActivity'
    activity.write_text('1\n2\n3\n4\n5\n6\n')
    for name, n in SYNTHETIC_COUNTS.items():
        pt['molecule_lists'][name] = name
        (repo / name).write_text(''.join('C' * i + '\n' for i in range(1, n + 1)))
        record = dict(source='synthetic', corpus=name, excluded_tasks=list(tasks),
                      exclusion_list=str(keys), inchikeys_in_exclusion_list=1,
                      molecules_in_fixed_list=n, molecules_in_downloaded_file=n + 1,
                      molecules_removed_by_exclusion=1, molecules_rdkit_could_not_read=0,
                      exclusion_sha256=inputs.digest(keys), molecules_sha256=inputs.digest(repo / name),
                      activity_sha256=inputs.digest(activity) if name == 'chembl' else None)
        (repo / f'{name}.build.json').write_text(json.dumps(record))
    return pt, repo


def test_normalized_paths_match_worker_and_manifest(prepared):
    pt, repo = prepared
    pt['molecule_lists']['chembl_zinc15'] = str(repo / 'chembl_zinc15')
    original = json.dumps(pt)
    checked = files.normalized(pt)
    assert checked is not pt
    assert checked['molecule_lists'] is not pt['molecule_lists']
    assert files.normalized(checked) == checked
    for objective, code in inputs.CORPUS.items():
        path = repo / code
        assert inputs.arguments(checked, objective)[1] == str(path)
        assert inputs.manifest(inputs.molecule_path(checked, objective), objective)['corpus'] == code
    assert json.dumps(pt) == original


@pytest.mark.parametrize('duplicate', ['same_path', 'link', 'copy'])
def test_corpora_cannot_use_identical_molecules(prepared, duplicate, monkeypatch):
    pt, repo = prepared
    first, second = repo / 'chembl', repo / 'chembl_zinc15'
    assert files.hold(pt, 'hidden_features') is None
    if duplicate == 'same_path':
        pt['molecule_lists']['chembl_zinc15'] = 'chembl'
    elif duplicate == 'link':
        second.rename(repo / 'before')
        second.symlink_to(first)
    else:
        second.write_bytes(first.read_bytes())
        build = repo / 'chembl_zinc15.build.json'
        record = json.loads(build.read_text())
        record.update(molecules_sha256=inputs.digest(second), molecules_in_fixed_list=6,
                      molecules_in_downloaded_file=7)
        build.write_text(json.dumps(record))
    monkeypatch.setattr(inputs, 'digest', lambda *a: pytest.fail('reread a list'))
    for objective in inputs.CORPUS:
        assert 'distinct molecule lists' in files.hold(pt, objective)
    assert files.report_lists(*pt['molecule_lists'].values()) == 1


@pytest.mark.parametrize('other, objective', [
    ('chembl', 'rdkit_descriptors'), ('chembl_zinc15', 'hidden_features')])
def test_missing_other_list_does_not_block_this_objective(prepared, other, objective):
    pt, repo = prepared
    (repo / other).rename(repo / 'moved')
    (repo / f'{other}.build.json').write_text('orphaned')
    assert files.hold(pt, objective) is None
    assert pt['molecule_lists'][other] == other


@pytest.mark.parametrize('source', [None, 2, True, '', '  ', ['chembl']])
def test_build_requires_a_source_name(prepared, source):
    pt, repo = prepared
    build = repo / 'chembl.build.json'
    record = json.loads(build.read_text())
    build.write_text(json.dumps(dict(record, source=source)))
    assert 'source' in files.hold(pt, 'hidden_features')


@pytest.mark.parametrize('change', [
    dict(source='different'), dict(n_molecules=7), dict(n_molecules=6.0),
    dict(path='/earlier/smoke_api_1000.list'), dict(source='smoke_api_1000'),
])
def test_optional_record_must_match_the_build(prepared, change):
    pt, repo = prepared
    side = repo / 'chembl.record.json'
    record = dict(source='synthetic', n_molecules=6, path='chembl')
    side.write_text(json.dumps(record))
    assert files.hold(pt, 'hidden_features') is None
    side.write_text(json.dumps(dict(record, **change)))
    assert files.hold(pt, 'hidden_features')
    with pytest.raises(ValueError):
        files.list_size(pt, 'chembl')
    assert files.hold(pt, 'rdkit_descriptors') is None


def test_test_identifier_is_not_a_prefix(prepared):
    pt, repo = prepared
    build = repo / 'chembl.build.json'
    record = json.loads(build.read_text())
    record.update(source='smoke_api_10000', downloaded_file='/earlier/smoke_api_10000.tsv')
    build.write_text(json.dumps(record))
    assert files.hold(pt, 'hidden_features') is None


@pytest.mark.parametrize('objective, code', inputs.CORPUS.items())
@pytest.mark.parametrize('link', ['name', 'symbolic', 'hard', 'source', 'downloaded_file'])
def test_server_test_never_supplies_a_ledger_list(prepared, objective, code, link, monkeypatch):
    pt, repo = prepared
    original = repo / code
    test = repo / 'pretraining_lists' / 'smoke_api_1000.list'
    test.parent.mkdir()
    # A complete build record and eligible settings must not release a test list.
    if link in ('source', 'downloaded_file'):
        build = Path(str(original) + '.build.json')
        record = json.loads(build.read_text())
        record[link] = test.stem if link == 'source' else str(test.with_suffix('.tsv'))
        build.write_text(json.dumps(record))
    else:
        original.rename(test)
        if link == 'symbolic':
            original.symlink_to(test)
        elif link == 'hard':
            try:
                os.link(test, original)
            except OSError as exc:
                if exc.errno != errno.ENOTSUP:
                    raise
                # The external Mac drive has no hard links. Simulate only the
                # filesystem identity check on the two synthetic paths.
                original.write_bytes(test.read_bytes())
                samefile = Path.samefile
                monkeypatch.setattr(Path, 'samefile', lambda a, b:
                                    {a, b} == {test, original} or samefile(a, b))
        else:
            pt['molecule_lists'][code] = str(test.relative_to(repo))
            for suffix in ('.build.json', '.pActivity'):
                side = Path(str(original) + suffix)
                if side.exists():
                    side.rename(Path(str(test) + suffix))
    # The standalone server check still uses its own builder and manifest reader.
    path = inputs.molecule_path(files.normalized(pt), objective)
    assert inputs.manifest(path, objective)['corpus'] == code
    assert 'separate server test' in files.hold(pt, objective)
    with pytest.raises(ValueError, match='separate server test'):
        files.list_size(pt, code)
    other = 'hidden_features' if code == 'chembl_zinc15' else 'rdkit_descriptors'
    assert files.hold(pt, other) is None


@pytest.mark.parametrize('value', [None, '', '  ', 0])
def test_normalized_leaves_missing_paths_held(prepared, value):
    pt, _ = prepared
    pt['molecule_lists']['chembl'] = value
    assert files.normalized(pt)['molecule_lists']['chembl'] == value
    assert 'molecule_lists.chembl is missing' in files.hold(pt, 'hidden_features')


@pytest.mark.parametrize('rates', [None, [], [.001], [.001, .001], [.001, .0001, .01],
                                   [.001, True], [.0001, '.001'], [.001, .005]])
def test_ledger_requires_both_fine_tuning_rates(prepared, rates):
    pt, _ = prepared
    pt['further_training']['learning_rates'] = rates
    assert 'learning_rates' in files.hold(pt, 'hidden_features')
    assert files.list_size(pt, 'chembl') == 6


def test_only_the_standalone_test_accepts_one_learning_rate(prepared):
    pt, _ = prepared
    pt['further_training'] = dict(learning_rate=0.001, batch_size=256, patience=2)
    assert inputs.hold(files.normalized(pt), 'hidden_features') is None
    assert 'learning_rates' in files.hold(pt, 'hidden_features')
    with pytest.raises(ValueError, match='learning_rates'):
        files.ledger_settings(pt, 'hidden_features')


@pytest.mark.parametrize('objective, value', [('chembl_activity', None),
                                              ('rdkit_descriptors', 'binary_cross_entropy'),
                                              ('rdkit_functional_groups', 'mean_squared_error')])
def test_ledger_holds_unapproved_loss_only_for_affected_objective(prepared, objective, value):
    pt, _ = prepared
    pt['losses'][objective] = value
    assert f'losses.{objective}' in files.hold(pt, objective)
    assert all(files.hold(pt, other) is None for other in inputs.CORPUS if other != objective)


@pytest.mark.parametrize('batch_size', [True, None, 256.0, 1024])
def test_ledger_enforces_the_approved_fine_tuning_batch_size(prepared, batch_size):
    pt, _ = prepared
    pt['further_training']['batch_size'] = batch_size
    assert 'batch_size' in files.hold(pt, 'hidden_features')


@pytest.mark.parametrize('patience', [True, None, 20.0, 30])
def test_ledger_enforces_fine_tuning_patience(prepared, patience):
    pt, _ = prepared
    pt['further_training']['patience'] = patience
    assert 'patience' in files.hold(pt, 'hidden_features')


@pytest.mark.parametrize('field, value', [('compare_from_scratch', False), ('compare_from_scratch', 1),
                                         ('frozen_layers', 1), ('frozen_layers', False)])
def test_matched_fit_cannot_be_omitted_or_frozen(prepared, field, value):
    pt, _ = prepared
    pt['further_training'][field] = value
    assert field in files.hold(pt, 'hidden_features')
    assert files.hold(pt, 'hidden_features', list_only=True) is None


def test_relative_paths_and_reuse_across_objectives(prepared, monkeypatch):
    pt, repo = prepared
    original = json.dumps(pt)
    calls = []
    check = inputs.exclusions

    def counted(path):
        calls.append(path)
        return check(path)

    monkeypatch.setattr(inputs, 'exclusions', counted)
    for objective in inputs.CORPUS:
        assert files.hold(pt, objective) is None
        assert files.hold(pt, objective) is None
    assert calls == [repo / 'union']
    assert json.dumps(pt) == original
    (repo / 'qm9.inchikeys.txt').write_text('different\n')
    assert 'differs' in files.hold(pt, 'hidden_features')
    assert len(calls) == 2


@pytest.mark.parametrize('name', ['chembl', 'chembl.build.json', 'chembl.pActivity',
                                  'union', 'eleven_datasets.record.json', 'caco2.inchikeys.txt',
                                  'chembl_zinc15.build.json'])
def test_changed_inputs_hold_existing_objective(prepared, name):
    pt, repo = prepared
    assert files.hold(pt, 'chembl_activity') is None
    (repo / name).write_text('changed\n')
    assert files.hold(pt, 'chembl_activity')
    if name == 'chembl.pActivity':
        assert files.hold(pt, 'hidden_features') is None


def test_missing_task_count_and_changed_setting(prepared):
    pt, repo = prepared
    task = repo / 'logd.inchikeys.txt'
    task.rename(repo / 'missing')
    assert task.name in files.hold(pt, 'rdkit_descriptors')
    (repo / 'missing').rename(task)
    assert files.hold(pt, 'rdkit_descriptors') is None
    build = repo / 'chembl_zinc15.build.json'
    record = json.loads(build.read_text())
    build.write_text(json.dumps(dict(record, inchikeys_in_exclusion_list=2)))
    assert 'Exclusion count' in files.hold(pt, 'rdkit_descriptors')
    for value in (None, False, 1, 'true'):
        pt['standardize_features'] = value
        assert 'standardize_features must be true' in files.hold(pt, 'rdkit_descriptors')


@pytest.mark.parametrize('activity', ['1\n', '1\nnan\n3\n4\n5\n6\n',
                                     '1\ninvalid\n3\n4\n5\n6\n', '1\n' * 7])
def test_valid_digest_alone_cannot_release_misaligned_activity(prepared, activity):
    pt, repo = prepared
    labels = repo / 'chembl.pActivity'
    labels.write_text(activity)
    build = repo / 'chembl.build.json'
    record = json.loads(build.read_text())
    record['activity_sha256'] = inputs.digest(labels)
    build.write_text(json.dumps(record))
    assert 'pActivity' in files.hold(pt, 'chembl_activity')
    assert files.hold(pt, 'hidden_features') is None


def test_correct_digest_with_wrong_count_is_held(prepared):
    pt, repo = prepared
    assert files.list_size(pt, 'chembl') == 6
    assert files.list_size(pt, 'chembl_zinc15') == 7
    build = repo / 'chembl.build.json'
    record = json.loads(build.read_text())
    record['molecules_in_fixed_list'] += 1
    record['molecules_in_downloaded_file'] += 1
    build.write_text(json.dumps(record))
    assert 'Molecule count' in files.hold(pt, 'hidden_features')
    with pytest.raises(ValueError, match='Molecule count'):
        files.list_size(pt, 'chembl')


@pytest.mark.parametrize('length', [1, 2, 3, 4])
def test_verified_list_must_leave_an_early_stopping_holdout(prepared, length):
    pt, repo = prepared
    path = repo / 'chembl'
    path.write_text('C\n' * length)
    build = repo / 'chembl.build.json'
    record = json.loads(build.read_text())
    record.update(molecules_sha256=inputs.digest(path), molecules_in_fixed_list=length,
                  molecules_in_downloaded_file=length + 1)
    build.write_text(json.dumps(record))
    assert 'early stopping holdout' in files.hold(pt, 'hidden_features')
    assert 'early stopping holdout' in files.hold(pt, 'hidden_features', list_only=True)
    assert files.hold(pt, 'rdkit_descriptors') is None


def test_renamed_server_test_list_with_matching_build_hash_is_held(prepared):
    pt, repo = prepared
    test = repo / 'pretraining_lists' / 'smoke_api_1000.list.build.json'
    test.parent.mkdir()
    test.write_bytes((repo / 'chembl.build.json').read_bytes())
    assert 'separate server test' in files.hold(pt, 'hidden_features')
    assert files.hold(pt, 'rdkit_descriptors') is None


def test_guard_uses_build_evidence_instead_of_a_fixed_count(prepared):
    pt, repo = prepared
    path = repo / 'chembl'
    length = 979
    path.write_text('C\n' * length)
    build = repo / 'chembl.build.json'
    record = json.loads(build.read_text())
    record.update(molecules_sha256=inputs.digest(path), molecules_in_fixed_list=length,
                  molecules_in_downloaded_file=length + 1)
    build.write_text(json.dumps(record))
    assert files.list_size(pt, 'chembl') == length
    assert files.hold(pt, 'hidden_features') is None


def test_candidate_files_can_be_checked_before_selecting_any_training_options(prepared, capsys, monkeypatch):
    from experiments.papers import ledger

    _, repo = prepared
    monkeypatch.setattr(ledger, 'resolve_run', lambda *a: pytest.fail('looked up live run'))
    args = ['audit', '--pretraining-lists', 'chembl', 'chembl_zinc15']
    before = {p: p.read_bytes() for p in repo.iterdir() if p.is_file()}
    with pytest.raises(SystemExit) as result:
        ledger.main(args)
    assert result.value.code == 0
    out = capsys.readouterr().out
    assert '6 finite activity labels' in out and '7 molecules retained' in out
    assert out.count('11 exclusion files') == 2
    assert not (repo / 'unused').exists()
    assert {p: p.read_bytes() for p in repo.iterdir() if p.is_file()} == before
    (repo / 'chembl.pActivity').write_text('1\nNaN\n')
    with pytest.raises(SystemExit) as result:
        ledger.main(args)
    assert result.value.code == 1
    assert 'pActivity' in capsys.readouterr().out
    with pytest.raises(SystemExit) as result:
        ledger.main([*args[:-2], 'pretraining_lists/smoke_api_1000.list', 'chembl_zinc15'])
    assert result.value.code == 1
    assert 'separate server test' in capsys.readouterr().out
