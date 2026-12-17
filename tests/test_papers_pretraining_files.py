"""Synthetic files only. No dataset or training calls."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import plan, pretraining_files as files, pretraining_inputs as inputs


# How many molecules each synthetic list holds. The production code records a
# list's length in its own build file and checks that, so a test fixture picks
# whatever length is convenient.
SYNTHETIC_COUNTS = {'chembl': 2, 'chembl_zinc15': 3}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'
    repo.mkdir()
    monkeypatch.setattr(plan, 'REPO', repo)
    monkeypatch.chdir(tmp_path)
    pt = dict(inputs.defaults(), model='dnn', fractions_hidden=inputs.FRACTIONS,
              hidden_sizes=inputs.SIZES, standardize_features=True,
              further_training=dict(learning_rate=.01, patience=2, batch_size=8))
    pt['losses'] = dict.fromkeys(pt['losses'], 'mean_squared_error')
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
    activity.write_text('1\n2\n')
    for name, n in SYNTHETIC_COUNTS.items():
        pt['molecule_lists'][name] = name
        (repo / name).write_text('C\nCC\nCO\n' if n == 3 else 'C\nCC\n')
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


@pytest.mark.parametrize('value', [None, '', '  ', 0])
def test_normalized_leaves_missing_paths_held(prepared, value):
    pt, _ = prepared
    pt['molecule_lists']['chembl'] = value
    assert files.normalized(pt)['molecule_lists']['chembl'] == value
    assert 'molecule_lists.chembl is missing' in files.hold(pt, 'hidden_features')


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


@pytest.mark.parametrize('activity', ['1\n', '1\nnan\n', '1\ninvalid\n', '1\n2\n3\n'])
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
    assert files.list_size(pt, 'chembl') == 2
    assert files.list_size(pt, 'chembl_zinc15') == 3
    build = repo / 'chembl.build.json'
    record = json.loads(build.read_text())
    record['molecules_in_fixed_list'] += 1
    record['molecules_in_downloaded_file'] += 1
    build.write_text(json.dumps(record))
    assert 'Molecule count' in files.hold(pt, 'hidden_features')
    with pytest.raises(ValueError, match='Molecule count'):
        files.list_size(pt, 'chembl')
