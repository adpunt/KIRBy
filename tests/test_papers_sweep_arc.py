"""Check the Crop worker environment on an isolated ledger without a Slurm connection."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_papers_sweep_intake import DIRECT, files, intake, ledger, sweep
from experiments.papers import crop_data, sweep_resources as route, worker


@pytest.fixture
def arc(tmp_path, monkeypatch):
    grid = tmp_path / 'grid_data'
    packages = tmp_path / 'grid_pkgs'
    packages.mkdir()
    monkeypatch.setattr(crop_data, 'ARC_GRID', grid)
    monkeypatch.setattr(route, 'ARC_PACKAGES', packages)
    for name in ('KIRBY_BENCHMARKS_DIR', 'GRID_DATA_ROOT', 'SLURM_GPUS', 'SLURM_STEP_GPUS',
                 'SLURM_GPUS_ON_NODE', 'SLURM_GPUS_PER_NODE', 'KIRBY_PAPERS_GPU', 'SLURM_JOB_GPUS'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('SLURM_JOB_ID', 'example')
    return grid / 'benchmarks_protocol/ucr_crop/raw/Crop/Crop_TRAIN.txt'


def make_worker(files):
    source, root = files
    intake.prepare(source, root, verify_training=True)
    settings = ledger.read_settings(root)
    settings['open'][sweep.STEP] = True
    (root / 'RUN_SETTINGS.json').write_text(json.dumps(settings))
    current = ledger.PapersLedger(root)
    current.load()
    current.worker_device = 'cpu'
    row = current.row(sweep.PREFIX + DIRECT)
    stage = current.stage_of(row, sweep.STEP)
    return root, settings, current, row, stage


def test_training_file_checked_before_claim_and_dispatch(arc, files, monkeypatch):
    root, settings, current, row, stage = make_worker(files)
    key = next(iter(stage['units']))
    monkeypatch.setattr(worker.L_mod, 'queued_view_jobs', lambda: {})
    before = (root / 'ledger.json').read_bytes()
    assert not current.runnable_units(row, stage, 64)
    assert 'Crop_TRAIN.txt' in current.unit_hold_reason(row, stage, key)
    job = (sweep.PREFIX + DIRECT, row, sweep.STEP, key, root)
    with pytest.raises(ValueError, match='Crop_TRAIN.txt'):
        worker.command_for(*job)
    worker.command_for(*job, verify_only=True)
    assert (root / 'ledger.json').read_bytes() == before
    assert current.settings() == settings


def test_checked_arc_paths_are_private_to_the_fit(arc, files, monkeypatch):
    arc.parent.mkdir(parents=True)
    arc.write_text('Only availability is checked before a claim')
    (route.ARC_PACKAGES / 'aeon').mkdir()
    (route.ARC_PACKAGES / 'aeon/__init__.py').touch()
    root, settings, current, row, stage = make_worker(files)
    monkeypatch.setattr(worker.L_mod, 'queued_view_jobs', lambda: {})
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(['before', str(route.ARC_PACKAGES), 'after']))
    assert len(current.runnable_units(row, stage, 64)) == len(stage['units'])
    key = next(iter(stage['units']))
    job = (sweep.PREFIX + DIRECT, row, sweep.STEP, key, root)
    before = dict(os.environ)
    args, env, _ = worker.command_for(*job)
    assert env['PYTHONPATH'].split(os.pathsep) == [str(route.ARC_PACKAGES), 'before', 'after']
    assert Path(env['KIRBY_BENCHMARKS_DIR']) == arc.parents[3]
    assert Path(env['GRID_DATA_ROOT']) == crop_data.ARC_GRID
    assert json.loads(args[-2]) == sweep.units(DIRECT, settings)[key]
    assert dict(os.environ) == before
    assert not (arc.parent / 'Crop_TEST.txt').exists()


def test_missing_aeon_keeps_the_other_model_available(arc, files, monkeypatch):
    arc.parent.mkdir(parents=True)
    arc.touch()
    _, settings, current, row, stage = make_worker(files)
    monkeypatch.setattr(worker.L_mod, 'queued_view_jobs', lambda: {})
    monkeypatch.setattr(route, 'PathFinder', SimpleNamespace(find_spec=lambda name, paths: None))
    fits = sweep.units(DIRECT, settings)
    pending = current.runnable_units(row, stage, 64)
    assert pending and set(pending) == {k for k, f in fits.items() if f['model'] == 'knn1_ed'}
    for key in fits.keys() - set(pending):
        assert 'aeon' in current.unit_hold_reason(row, stage, key)


def test_arc_verification_uses_the_same_training_file_without_inherited_paths(arc, monkeypatch):
    class Checked(Exception):
        pass

    def inspect(base, name, n):
        assert base / name == arc
        assert n == 7200
        raise Checked

    monkeypatch.setattr(crop_data, '_read_part', inspect)
    with pytest.raises(Checked):
        crop_data.load_training()


def test_other_inputs_and_explicit_paths(arc, tmp_path):
    for task in ('lsst', 'ucr_crop_tabular', 'robo6'):
        assert not route.crop_environment(task, os.environ)
    assert not route.crop_environment(DIRECT, {})
    assert not route.crop_environment(DIRECT, dict(os.environ, SLURM_CLUSTER_NAME='htc'))
    another = tmp_path / 'other'
    target = another / 'ucr_crop/raw/Crop/Crop_TRAIN.txt'
    target.parent.mkdir(parents=True)
    target.touch()
    env = dict(os.environ, KIRBY_BENCHMARKS_DIR=str(another))
    assert route.crop_environment(DIRECT, env)['KIRBY_BENCHMARKS_DIR'] == str(another)


@pytest.mark.parametrize('package,models', [
    ('aeon', {'quant_386', 'quantiles_rf_620', 'tsfresh_selected_rf_622'}),
    ('tsfresh', {'tsfresh_selected_rf_622'}),
    ('torch', {'gru_84', 'resnet_453', 'litetime_195', 'quant_386', 'quantiles_rf_620'}),
])
def test_dependency_hold_only_applies_to_affected_models(arc, monkeypatch, package, models):
    arc.parent.mkdir(parents=True)
    arc.touch()
    monkeypatch.setattr(route, 'PathFinder', SimpleNamespace(
        find_spec=lambda name, paths: None if name == package else object()))
    names = ('quant_386', 'quantiles_rf_620', 'tsfresh_selected_rf_622', 'gru_84',
             'resnet_453', 'litetime_195')
    fits = {n: dict(model=n, configuration={}, comparison={'input_kind': 'S'}) for n in names}
    result = route.worker_requirements(fits, task=DIRECT, isolated=False, allocated='cpu')
    assert {key for key, reason in result.items() if reason != 'cpu'} == models
    assert all(f'needs {package}' in result[key] for key in models)
    for isolated, worker_type in [(True, 'cpu'), (False, None), (False, 'gpu')]:
        devices = route.worker_requirements(fits, task=DIRECT, isolated=isolated, allocated=worker_type)
        assert set(devices.values()) == {'cpu'}


@pytest.fixture
def encoders(arc, monkeypatch):
    import hashlib
    from experiments.papers import crop_embeddings, crop_self_supervised as trained

    arc.parent.mkdir(parents=True)
    arc.touch()
    for variable in ('KIRBY_CROP_SOURCES', 'KIRBY_TS2VEC_DIR'):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(route, 'PathFinder', SimpleNamespace(find_spec=lambda *args: object()))
    grid = crop_data.ARC_GRID
    folders = {'ts2vec': grid / 'ts2vec', 't_loss': grid / 'sources' / trained._TL,
               'tst': grid / 'sources/mvts_transformer'}
    sources = {}
    for view, directory in folders.items():
        _, _, names, _ = route._encoder_source(view)
        digest = hashlib.sha256()
        for name in names:
            file = directory / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes((view + '/' + name).encode())
            digest.update(file.read_bytes())
            sources[view] = file
        if view == 'ts2vec':
            monkeypatch.setattr(crop_embeddings, 'TS2VEC_DIGEST', digest.hexdigest())
        else:
            monkeypatch.setitem(trained.SETTINGS[view], 'code_sha256', digest.hexdigest())
    specs = {view: dict(model='tsfresh_selected_rf_622', configuration={}, view=view, comparison={})
             for view in ('ts2vec', 't_loss', 'tst', 'raw')}
    return sources, specs


def _check(specs):
    return route.worker_requirements(specs, task=DIRECT, isolated=False, allocated='cpu')


@pytest.mark.parametrize('view', ['ts2vec', 't_loss', 'tst'])
def test_only_the_affected_encoder_waits_on_missing_or_modified_code(encoders, view, monkeypatch):
    files, specs = encoders
    assert set(_check(specs).values()) == {'cpu'}
    monkeypatch.setattr(sweep, 'units', lambda *args: specs)
    route.check({}, DIRECT, view, 'cpu')
    files[view].write_bytes(b'new source')
    devices = _check(specs)
    assert [k for k, value in devices.items() if value != 'cpu'] == [view]
    assert 'source differs' in devices[view]
    with pytest.raises(ValueError, match='source differs'):
        route.check({}, DIRECT, view, 'cpu')
    files[view].unlink()
    assert str(files[view]) in _check(specs)[view]
    route.check({}, DIRECT, 'raw', 'cpu')


def test_encoder_needs_torch_even_if_the_classifier_does_not(encoders, monkeypatch):
    _, specs = encoders
    monkeypatch.setattr(route, 'PathFinder', SimpleNamespace(
        find_spec=lambda name, paths: None if name == 'torch' else object()))
    devices = _check(specs)
    assert devices['raw'] == 'cpu'
    assert all('needs torch' in devices[name] for name in ('ts2vec', 't_loss', 'tst'))


def test_exported_and_archive_ts2vec_copies_are_checked_without_ignoring_overrides(encoders, monkeypatch):
    _, specs = encoders
    grid = crop_data.ARC_GRID
    env_before = dict(os.environ)
    paths = route.crop_environment(DIRECT, os.environ)
    assert paths['KIRBY_TS2VEC_DIR'] == str(grid / 'ts2vec')
    assert paths['KIRBY_CROP_SOURCES'] == str(grid / 'sources')
    assert os.environ == env_before
    other = grid / 'benchmarks_protocol/opssat_ad/ext/ts2vec'
    other.parent.mkdir(parents=True)
    (grid / 'ts2vec').rename(other)
    assert route.crop_environment(DIRECT, os.environ)['KIRBY_TS2VEC_DIR'] == str(other)
    assert _check(specs)['ts2vec'] == 'cpu'
    monkeypatch.setenv('KIRBY_TS2VEC_DIR', 'relative')
    assert 'absolute KIRBY_TS2VEC_DIR' in _check(specs)['ts2vec']
    monkeypatch.setenv('KIRBY_TS2VEC_DIR', str(grid / 'missing'))
    assert '/missing/ts2vec.py' in _check(specs)['ts2vec']
    monkeypatch.setenv('KIRBY_CROP_SOURCES', str(grid / 'other'))
    assert '/other/' in _check(specs)['t_loss']
    assert '/other/' in _check(specs)['tst']


def test_encoder_source_checked_once_per_type_and_not_reused_on_the_next_claim(encoders, monkeypatch):
    files, specs = encoders
    specs['second'] = dict(specs['ts2vec'])
    checked = []
    original = route._encoder_hold

    def record(view, paths):
        checked.append(view)
        return original(view, paths)

    monkeypatch.setattr(route, '_encoder_hold', record)
    assert set(_check(specs).values()) == {'cpu'}
    assert sorted(checked) == ['t_loss', 'ts2vec', 'tst']
    files['ts2vec'].write_text('new version')
    devices = _check(specs)
    assert checked.count('ts2vec') == 2
    assert devices['ts2vec'] == devices['second'] != 'cpu'
