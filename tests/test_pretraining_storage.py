"""Private pretraining outputs and restart files, with synthetic batches only."""
import errno
import os
from pathlib import Path
import stat
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import pretraining_smited as smited
from experiments.papers import pretraining_storage as storage
from experiments.papers import pretraining_targets_disk as disk


def _linked_file(shared, path, monkeypatch, *, pipe=False):
    """Use a real link or FIFO where supported, otherwise supply its stat fields."""
    try:
        if pipe:
            os.mkfifo(path)
        else:
            os.link(shared, path)
        return
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
    path.write_bytes(shared.read_bytes())
    installed = path.lstat()
    lstat, fstat = Path.lstat, os.fstat

    def describe(info):
        if not os.path.samestat(info, installed):
            return info
        fields = list(info)
        if pipe:
            fields[stat.ST_MODE] = stat.S_IFIFO | 0o600
        else:
            fields[stat.ST_NLINK] = 2
        return os.stat_result(fields)

    monkeypatch.setattr(Path, 'lstat', lambda p: describe(lstat(p)))
    monkeypatch.setattr(os, 'fstat', lambda fd: describe(fstat(fd)))


def test_absent_files_do_not_create_folders_and_linked_parents_are_refused(tmp_path):
    root = tmp_path / 'inputs'
    name = root / 'nested' / 'a.npz'
    assert storage.file(name) == name
    assert not root.exists()
    shared = tmp_path / 'shared'
    shared.mkdir()
    root.symlink_to(shared, target_is_directory=True)
    with pytest.raises(ValueError, match='directory'):
        storage.directory(name.parent)
    with pytest.raises(ValueError, match='directory'):
        storage.file(name)
    with pytest.raises(ValueError, match='directory'), storage.locked(name):
        pytest.fail('entered a shared directory')
    assert not list(shared.iterdir())


@pytest.mark.parametrize('kind', ['symlink', 'dangling', 'hardlink', 'directory', 'pipe'])
def test_private_lock_only(tmp_path, kind, monkeypatch):
    shared = tmp_path / 'shared'
    shared.write_text('untouched')
    path = tmp_path / 'build.lock'
    if kind == 'directory':
        path.mkdir()
    elif kind in ('pipe', 'hardlink'):
        _linked_file(shared, path, monkeypatch, pipe=kind == 'pipe')
    else:
        path.symlink_to(shared if kind == 'symlink' else tmp_path / 'absent')
    with pytest.raises(ValueError, match='private pretraining file'), storage.locked(path):
        pytest.fail('entered an invalid lock')
    assert shared.read_text() == 'untouched'
    assert not (tmp_path / 'absent').exists()


def test_lock_replaced_while_waiting(tmp_path, monkeypatch):
    path = tmp_path / 'new' / 'build.lock'
    flock = storage.fcntl.flock

    def replace(lock, mode):
        flock(lock, mode)
        path.rename(path.with_suffix('.old'))
        path.touch()

    monkeypatch.setattr(storage.fcntl, 'flock', replace)
    with pytest.raises(ValueError, match='changed'), storage.locked(path):
        pytest.fail('used the replaced lock')


@pytest.mark.parametrize('kind', ['hardlink', 'parent'])
def test_link_added_before_open_cannot_truncate_original(tmp_path, monkeypatch, kind):
    shared = tmp_path / 'shared' / 'batch.part'
    shared.parent.mkdir()
    shared.write_text('untouched')
    path = tmp_path / 'private' / 'batch.part'
    path.parent.mkdir()
    original = os.open

    def swapped(name, flags, mode):
        if kind == 'hardlink':
            _linked_file(shared, path, patch)
        else:
            path.parent.rename(tmp_path / 'original')
            path.parent.symlink_to(shared.parent, target_is_directory=True)
        return original(name, flags, mode)

    with monkeypatch.context() as patch:
        patch.setattr(storage.os, 'open', swapped)
        with pytest.raises(ValueError, match='private pretraining'), storage.open_file(path, 'wb'):
            pytest.fail('opened a shared temporary file')
    assert shared.read_text() == 'untouched'
    assert path.read_text() == 'untouched'


@pytest.mark.parametrize('name', ['validity.lock', 'valid_0_1.pending', 'valid_0_1.npz'])
def test_validity_rejects_linked_lock_temporary_and_completed_files(tmp_path, monkeypatch, name):
    shared = tmp_path / 'shared'
    shared.write_text('untouched')
    (tmp_path / name).symlink_to(shared)
    monkeypatch.setattr(smited, '_normalizer', lambda: pytest.fail('started the encoder'))
    with pytest.raises(ValueError, match='private pretraining file'):
        smited.Builder(['synthetic'], 2, tmp_path)
    assert shared.read_text() == 'untouched'


@pytest.fixture
def build(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'rdkit', SimpleNamespace(rdBase=SimpleNamespace(rdkitVersion='test')))
    monkeypatch.setattr(disk, '_ROWS', 1)
    monkeypatch.setattr(disk.targets, 'functional_group_names', lambda: ['group'])

    def batch(rows):
        values = np.array([[s == 'b'] for s in rows], dtype=np.float32)
        return dict(values=values, names=['group'], unparsed=np.zeros(len(rows), bool),
                    not_computed=np.zeros_like(values, bool))

    monkeypatch.setattr(disk.targets, 'functional_group_targets', batch)
    return lambda: disk.build(['a', 'b'], 'rdkit_functional_groups', [True, False],
                              tmp_path / 'targets', descriptor_list=None, standardize=None)


def _interrupt(monkeypatch, build, function):
    def stop(*args):
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(disk, function, stop)
        with pytest.raises(TimeoutError):
            build()


@pytest.mark.parametrize('name', ['0-1.part', '1-2.npz', 'output/target.f32', 'output/manifest.json'])
def test_target_restart_rejects_linked_outputs_before_computation(tmp_path, build, monkeypatch, name):
    _interrupt(monkeypatch, build, '_compute')
    pending = next((tmp_path / 'targets').glob('*.pending'))
    shared = tmp_path / 'shared'
    shared.write_text('untouched')
    _linked_file(shared, pending / name, monkeypatch)
    monkeypatch.setattr(disk.targets, 'functional_group_targets', lambda _: pytest.fail('started a batch'))
    with pytest.raises(ValueError, match='private pretraining file'):
        build()
    assert shared.read_text() == 'untouched'


@pytest.mark.parametrize('name', ['pending', 'output'])
def test_target_restart_rejects_linked_folders(tmp_path, build, monkeypatch, name):
    _interrupt(monkeypatch, build, '_compute')
    pending = next((tmp_path / 'targets').glob('*.pending'))
    path = pending if name == 'pending' else pending / 'output'
    shared = path.rename(tmp_path / 'shared')
    path.symlink_to(shared, target_is_directory=True)
    with pytest.raises(ValueError, match='directory'):
        build()
    assert not list(shared.glob('**/*.f32'))
    assert not list(shared.glob('**/*.npz'))


@pytest.mark.parametrize('name', ['destination', 'manifest.json', 'target.f32',
                                  'pending', '1-2.npz', 'unexpected'])
def test_verify_completed_targets_and_all_remaining_batches_before_cleanup(
        tmp_path, build, monkeypatch, name):
    _interrupt(monkeypatch, build, '_cleanup')
    pending = next((tmp_path / 'targets').glob('*.pending'))
    destination = pending.with_suffix('')
    if name == 'unexpected':
        (pending / 'earlier').write_text('preserve')
    else:
        path = {'destination': destination, 'pending': pending,
                '1-2.npz': pending / name}.get(name, destination / name)
        shared = path.rename(tmp_path / 'shared')
        path.symlink_to(shared, target_is_directory=shared.is_dir())
    with pytest.raises(ValueError, match='pretraining'):
        build()
    assert (pending / '0-1.npz').is_file() and (pending / '1-2.npz').is_file()
    if name == 'unexpected':
        assert (pending / 'earlier').read_text() == 'preserve'


def test_resume_interrupted_publication_then_partial_cleanup(tmp_path, build, monkeypatch):
    _interrupt(monkeypatch, build, '_publish')
    pending = next((tmp_path / 'targets').glob('*.pending'))
    (pending / 'output' / 'target.f32').write_bytes(b'partial')
    monkeypatch.setattr(disk.targets, 'functional_group_targets', lambda _: pytest.fail('rebuilt a batch'))
    _interrupt(monkeypatch, build, '_cleanup')
    (pending / '0-1.npz').unlink()
    matrix, record = build()
    np.testing.assert_array_equal(matrix, [[0.], [1.]])
    assert record['names'] == ['group'] and not matrix.flags.writeable
    assert Path(matrix.filename) == pending.with_suffix('') / 'target.f32'
    assert not pending.exists()


@pytest.mark.parametrize('name', ['0-1.pending', 'build.lock', '0-1.npz'])
@pytest.mark.parametrize('link', ['symlink_to', 'hardlink_to'])
def test_linked_pretraining_features_leave_existing_files_intact(tmp_path, monkeypatch, name, link):
    original = tmp_path / 'original'
    original.write_bytes(b'original')
    from experiments.papers import pretraining_features as features

    if link == 'hardlink_to':
        _linked_file(original, tmp_path / name, monkeypatch)
    else:
        (tmp_path / name).symlink_to(original)
    monkeypatch.setattr(features, '_build', lambda *args: pytest.fail('Started a linked build'))
    with pytest.raises(ValueError, match='private pretraining file'):
        features._part(tmp_path, 'key', 'pdv', 1, ['C'], slice(0, 1))
    assert original.read_bytes() == b'original'
