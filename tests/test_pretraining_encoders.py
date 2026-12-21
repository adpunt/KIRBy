"""Check encoder identity during recovery without loading or fitting real models."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import pretraining_artifacts as artifacts
from experiments.papers import pretraining_encoders as enc, pretraining_features as features
from kirby import stored_feature_choice
from kirby.representations import molecular


def test_encoder_inspection_reports_missing_views_and_continues(monkeypatch, capsys):
    from experiments.papers import check_pretraining_encoders as inspect

    checked = []

    def encoder(name):
        checked.append(name)
        if name == 'grover':
            raise FileNotFoundError('Missing GROVER checkpoint')
        return SimpleNamespace(files={'weights': 'fake'}, digest='d' * 64, check_files=lambda: None)

    monkeypatch.setattr(enc, 'Encoder', encoder)
    monkeypatch.setattr(enc, 'LEARNED', {'grover', 'mol2vec'})
    assert inspect.main([]) == 1
    output = capsys.readouterr().out
    assert 'grover | check required' in output and 'Missing GROVER checkpoint' in output
    assert 'mol2vec | 1 file |' in output and '1 of 2 learned views' in output
    assert checked == ['grover', 'mol2vec']
    assert inspect.main(['--view', 'mol2vec', '--view', 'mol2vec']) == 0
    assert checked == ['grover', 'mol2vec', 'mol2vec']
    assert '1 of 1 learned view has' in capsys.readouterr().out


@pytest.fixture
def example(monkeypatch, tmp_path):
    """Use a fake model with the shape of a cached learned view and a base descriptor."""
    originals = {role: tmp_path / role for role in ('weights', 'vocabulary', 'module')}
    for role, path in originals.items():
        path.write_text(role)
    monkeypatch.setattr(enc, '_LOADED', {})
    monkeypatch.setattr(enc.local, 'files', lambda name: originals.copy())
    monkeypatch.setattr(enc.local, 'check_loaded', lambda name, files: None)
    monkeypatch.setattr(molecular, '_MOL2VEC_MODEL', None)
    monkeypatch.setattr(features, '_builder_hash', lambda: 'same-code')
    names = [str(i) for i in range(features._BLOCK + 5)]
    reps = {'mol2vec': 2, 'pdv': 1}
    info = {name: {'selected_indices': [0]} for name in reps}
    calls = []

    def create(samples, name):
        calls.append((name, len(samples)))
        if name == 'mol2vec' and molecular._MOL2VEC_MODEL is None:
            molecular._MOL2VEC_MODEL = object()
        return np.ones((len(samples), reps[name]), dtype=np.float32)

    monkeypatch.setattr(features, '_build', create)

    def build(sources):
        return features.build(names, info, reps, tmp_path, cache=None,
                              train_indices=np.arange(len(names)), standardize=False,
                              sources=sources)[2]

    return SimpleNamespace(root=tmp_path, files=originals, calls=calls, create=create,
                           run=build, prepare=lambda: enc.prepare(reps))


@pytest.mark.parametrize('role', ['weights', 'vocabulary', 'module'])
def test_encoder_change_keeps_unrelated_parts_and_old_inputs(example, role):
    x = example
    first = x.prepare()
    digest = x.run(first)
    saved = {p: p.read_bytes() for p in x.root.rglob('*.npz')}
    assert len(saved) == 4
    assert x.run(x.prepare()) == digest and len(x.calls) == 4
    path = x.files[role]
    path.write_text('x' * path.stat().st_size)
    with pytest.raises(ValueError, match='already loaded'):
        x.prepare()
    molecular._MOL2VEC_MODEL = None
    changed = x.prepare()
    assert changed['mol2vec'].digest != first['mol2vec'].digest
    assert x.run(changed) == digest
    assert len(x.calls) == 6 and {name for name, _ in x.calls[4:]} == {'mol2vec'}
    for path, before in saved.items():
        assert path.read_bytes() == before


def test_old_or_transplanted_parts_do_not_claim_a_new_encoder(example):
    x = example
    sources = x.prepare()
    x.run(sources)
    part = next(x.root.rglob(f"mol2vec/{sources['mol2vec'].digest}/*.npz"))
    with np.load(part, allow_pickle=False) as payload:
        identity = json.loads(payload['identity'].item())
        values = payload['data']
    assert identity.pop() == sources['mol2vec'].digest
    np.savez(part, identity=json.dumps(identity), data=values)
    with pytest.raises(ValueError, match='inputs changed'):
        x.run(sources)


def test_checkpoint_must_stay_fixed_through_model_load(example, monkeypatch):
    x = example
    sources = x.prepare()

    def replaced(samples, name):
        values = x.create(samples, name)
        x.files['weights'].write_bytes(b'other model')
        return values

    monkeypatch.setattr(features, '_build', replaced)
    with pytest.raises(ValueError, match='changed during'):
        x.run(sources)
    assert not list(x.root.rglob('*.npz'))


def test_unknown_model_and_incomplete_encoder_list_are_rejected(example):
    x = example
    with pytest.raises(ValueError, match='selected pretraining encoders'):
        x.run({})
    molecular._MOL2VEC_MODEL = object()
    with pytest.raises(ValueError, match='already loaded'):
        x.prepare()
    assert not x.calls


def test_model_cannot_change_during_the_next_block(example, monkeypatch):
    x = example
    sources = x.prepare()
    original = []

    def replace(samples, name):
        values = x.create(samples, name)
        if name == 'mol2vec':
            if original:
                molecular._MOL2VEC_MODEL = object()
            else:
                original.append(molecular._MOL2VEC_MODEL)
        return values

    monkeypatch.setattr(features, '_build', replace)
    with pytest.raises(ValueError, match='Replaced mol2vec'):
        x.run(sources)
    assert enc._LOADED['mol2vec'][1][0] is original[0]
    assert len(list(x.root.rglob('mol2vec/*/*.npz'))) == 1


def test_changed_weights_cannot_reuse_one_loaded_object(example, monkeypatch):
    objects = [None, None]
    monkeypatch.setattr(enc, '_objects', lambda name: tuple(objects))
    first = example.prepare()['mol2vec']
    objects[:] = [object(), object()]
    first.built()
    old_model = objects[0]
    objects[:] = [None, None]
    example.files['weights'].write_text('different')
    second = example.prepare()['mol2vec']
    objects[:] = [old_model, object()]
    with pytest.raises(ValueError, match='already loaded'):
        second.built()
    assert enc._LOADED['mol2vec'][0] == first.digest


@pytest.mark.parametrize('load_model', [True, False])
def test_smited_first_block_only_invalid_molecules(example, monkeypatch, load_model):
    from experiments.papers import pretraining_smited as smited

    monkeypatch.setattr(molecular, '_SMITED_MODEL', None)
    monkeypatch.setattr(enc.hub, 'files', lambda name: example.files.copy())
    monkeypatch.setattr(enc.hub, 'revision', lambda files: None)
    monkeypatch.setattr(enc.hub, 'check_loaded', lambda name, files: None)
    monkeypatch.setattr(smited, 'version', lambda: 'synthetic')
    monkeypatch.setattr(smited, '_normalizer', lambda: lambda s: s or None)
    calls = []

    def encode(valid):
        calls.append(valid)
        if load_model:
            molecular._SMITED_MODEL = object()
        return np.ones((len(valid), 2), dtype=np.float32)

    monkeypatch.setattr(molecular, 'create_smited', encode)
    names = ['', '', 'valid']
    folder = example.root / 'smited'
    builder = smited.Builder(names, 2, folder / 'validity')
    source = enc.prepare(['smited'])['smited']

    def part(start, stop):
        return features._part(folder, 'test', 'smited', 2, names, slice(start, stop), builder, source)

    assert np.isnan(part(0, 2)).all()
    assert np.isnan(part(0, 2)).all()
    assert not calls and 'smited' not in enc._LOADED
    if load_model:
        assert np.all(part(2, 3) == 1)
        assert enc._LOADED['smited'][1][0] is molecular._SMITED_MODEL
    else:
        with pytest.raises(ValueError, match='Incomplete smited'):
            part(2, 3)
        assert not (folder / '2-3.npz').exists()
    assert calls == [['valid']]


def test_report_requires_evidence_for_every_selected_encoder(tmp_path, monkeypatch):
    choice = tmp_path / 'selection.npz'
    info = {'mol2vec': {'selected_indices': [1]}, 'grover': {'selected_indices': []},
            'pdv': {'selected_indices': [2]}}
    stored_feature_choice.write_feature_choice(
        choice, feature_info=info, matrix_width=2, dataset='logd', fold=0,
        n_outer_folds=5, seed=42, search_namespace='x', tier='full',
        aug_condition='none', model='dnn', score_mean=0.5, score_metric='rmse',
        lower_is_better=True, blueprint={}, n_train_molecules=5)
    monkeypatch.setattr(stored_feature_choice, 'read_feature_choice',
                        lambda *args: pytest.fail('Audit must read only archive metadata'))
    enc.check_record({'encoder_sha256': {'mol2vec': 'a' * 64}}, choice)
    for bad in (None, {}, {'mol2vec': ''}, {'mhg_gnn': 'a' * 64}, {'mol2vec': '!' * 64}):
        with pytest.raises(ValueError, match='encoder identities'):
            enc.check_record({'encoder_sha256': bad}, choice)


def test_empty_encoder_selection_does_not_build_a_view_or_change_order(tmp_path, monkeypatch):
    info = {'grover': {'selected_indices': []}, 'pdv': {'selected_indices': [1, 0]}}
    monkeypatch.setattr(features, '_builder_hash', lambda: 'synthetic')

    def build(smiles, name):
        assert name == 'pdv'
        return np.tile(np.array([1., 2.], dtype=np.float32), (len(smiles), 1))

    monkeypatch.setattr(features, '_build', build)
    matrix, _, _ = features.build(['C', 'O'], info, {'pdv': 2}, tmp_path, cache=None,
                                  train_indices=np.arange(2), standardize=False, sources={})
    np.testing.assert_array_equal(matrix, [[2., 1.], [2., 1.]])
    assert not list(tmp_path.rglob('grover'))


def test_all_objectives_require_the_same_encoder(tmp_path):
    result = tmp_path / 'report.json'
    data = dict(dataset='logd', fold=0)
    inputs = dict(data, n_outer_folds=5, seed=42, blueprint={}, fold_sha256='abc',
                  heldout_sha256='def', task_sha256='ghi', pairs=[('mol2vec', 0)],
                  encoder_sha256={'mol2vec': 'a' * 64})
    artifacts.lock_selection(result, data, inputs)
    inputs['encoder_sha256']['mol2vec'] = 'b' * 64
    with pytest.raises(ValueError, match='Changed selection'):
        artifacts.lock_selection(result, data, inputs)


def test_concurrent_objectives_can_publish_the_same_selection_with_equal_process_ids(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = tmp_path / 'logd__f0.selection.sha256'
    start = Barrier(4)

    def publish():
        start.wait(timeout=10)
        artifacts._publish(path, 'a' * 64)

    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = [workers.submit(publish) for _ in range(4)]
        for job in jobs:
            job.result(timeout=15)
    assert path.read_text() == 'a' * 64
    assert not list(tmp_path.glob('*.pending'))


@pytest.mark.parametrize('name', ['output.json', 'output.json.tmp.{pid}', 'logd__f0.selection.{pid}.pending'])
def test_linked_report_and_selection_paths_cannot_change_originals(tmp_path, name):
    import os
    from experiments.papers import pretraining

    original = tmp_path / 'original'
    original.write_text('original')
    (tmp_path / name.format(pid=os.getpid())).symlink_to(original)
    with pytest.raises(ValueError, match='private pretraining file'):
        if 'selection' in name:
            artifacts._publish(tmp_path / 'logd__f0.selection.sha256', 'x')
        else:
            pretraining.write_result(tmp_path / 'output.json', {})
    assert original.read_text() == 'original'
