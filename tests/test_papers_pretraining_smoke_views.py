"""Synthetic task views for one pretraining worker check."""
import errno
import json
import os
from pathlib import Path
import stat

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import ledger, plan, pretraining_smoke_views as smoke
from experiments.papers import representation_cache as views


ROWS = ['C', 'CC', 'CCC']
VALUES = np.arange(6, dtype=np.float32).reshape(3, 2)


def _setup(tmp_path, monkeypatch, task='adme_hlm', *, shared=True):
    root = tmp_path.resolve()
    cache, check = root / 'original/cache', root / 'isolated/cache'
    other = root / 'shared' if shared else None
    names = views.required_views(task)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(cache.parent))
    if shared:
        folder = other / 'rep_cache' / task
        folder.mkdir(parents=True)
        _shared._write_rep_identity_now(folder, ROWS)
        for name in [*names, 'unrequested']:
            np.save(folder / f'{name}.npy', VALUES + 1)
    views.link_verified(cache, other, [task])
    original = cache / 'rep_cache' / task
    for name in names:
        path = original / f'{name}.npy'
        if not path.exists():
            _shared._publish_papers_view(path, VALUES, ROWS)
    source = ledger.default_settings(cache, other)
    isolated = ledger.default_settings(check, other)
    ledger._search_reps(source, plan.REPS_EXCLUDED_SEARCH, create=True)
    ledger._smoke_caches(isolated, check.parent, [], plan.SEARCHES)
    return source, isolated, original, check / 'rep_cache' / task


def _source_files(*folders):
    return {path: (views._stamp(path), os.readlink(path) if path.is_symlink() else path.read_bytes())
            for folder in folders for path in folder.iterdir()}


@pytest.mark.parametrize('task', plan.PRETRAINING_DATASETS)
def test_original_views_and_order_survive_isolation(tmp_path, monkeypatch, task):
    if task == 'qm9':
        from experiments.papers import qm9_structures
        # The miniature source has its own known sample order.
        ident = _shared._rep_identity(ROWS)
        monkeypatch.setattr(qm9_structures, 'ORDER', (ident['n_rows'], ident['sha1']))
        monkeypatch.setitem(globals(), 'VALUES', np.ones((len(ROWS), 768), dtype=np.float32))
    source, isolated, original, target = _setup(tmp_path, monkeypatch, task)
    shared = Path(source['shared_cache']) / 'rep_cache' / task
    before = _source_files(original, shared)
    assert smoke.copy_views(source, isolated, task) is None
    assert before == _source_files(original, shared)
    assert (target / '_identity.json').read_bytes() == (original / '_identity.json').read_bytes()
    wanted = views.required_views(task)
    assert {p.stem for p in views.arrays(target)} == set(wanted)
    search = ledger.search_cache(isolated, plan.REPS_EXCLUDED_SEARCH)
    assert views.check_complete(isolated['cache_dir'], task, search) == views.build_order(original)
    records = json.loads((original / '_linked_views.json').read_bytes())
    links = json.loads((target / '_linked_views.json').read_bytes())
    assert links == {k: v for k, v in records.items() if Path(k).stem in wanted}
    for path in views.arrays(target):
        earlier = original / path.name
        if earlier.is_symlink():
            assert Path(os.readlink(path)) == shared / path.name
            assert os.readlink(path) == os.readlink(earlier)
        else:
            assert not path.is_symlink() and not path.samefile(earlier)
            assert path.read_bytes() == earlier.read_bytes()
            new = json.loads(path.with_suffix('.build.json').read_bytes())
            old = json.loads(earlier.with_suffix('.build.json').read_bytes())
            assert old['file'] != new['file']
            assert new == dict(old, file=list(views._stamp(path)[1:4]))
        loaded = views.load_view(path, _shared._rep_identity(ROWS))
        np.testing.assert_array_equal(loaded, VALUES + int(earlier.is_symlink()))


def test_private_cache_without_shared_sources(tmp_path, monkeypatch):
    source, isolated, original, target = _setup(tmp_path, monkeypatch, shared=False)
    smoke.copy_views(source, isolated, 'adme_hlm')
    assert all(not p.is_symlink() for p in views.arrays(target))
    assert views.build_order(target) == views.build_order(original)
    with pytest.raises(ValueError, match='empty'):
        smoke.copy_views(source, isolated, 'adme_hlm')


@pytest.mark.parametrize('damage', ['missing marker', 'values', 'source order', 'linked values',
                                     'changed cache', 'other source', 'linked pdv', 'target alias'])
def test_rejects_stale_or_misdirected_views(tmp_path, monkeypatch, damage):
    source, isolated, original, target = _setup(tmp_path, monkeypatch)
    shared = Path(source['shared_cache']) / 'rep_cache' / 'adme_hlm'
    private = original / 'pdv.npy'
    linked = original / 'smited.npy'
    if damage == 'missing marker':
        private.with_suffix('.build.json').unlink()
    elif damage == 'values':
        before = private.stat()
        np.save(private, VALUES + 2)
        os.utime(private, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif damage == 'source order':
        record = dict(_shared._rep_identity(ROWS[::-1]), stamped_by='the run that built the arrays')
        (shared / '_identity.json').write_text(json.dumps(record))
    elif damage == 'linked values':
        np.save(shared / linked.name, VALUES + 2)
        os.utime(shared / linked.name, (1_760_000_000, 1_760_000_000))
    elif damage == 'changed cache':
        isolated['shared_cache'] = None
    elif damage in ('other source', 'linked pdv'):
        path = private if damage == 'linked pdv' else linked
        other = shared / path.name
        if damage == 'other source':
            other = tmp_path / 'foreign/rep_cache/adme_hlm' / path.name
            other.parent.mkdir(parents=True)
            _shared._write_rep_identity_now(other.parent, ROWS)
            np.save(other, VALUES)
        path.unlink()
        path.symlink_to(other)
        marker = original / '_linked_views.json'
        records = json.loads(marker.read_bytes())
        records[path.name] = views._source_record(other)
        marker.write_text(json.dumps(records))
    else:
        target.parent.rmdir()
        target.parent.symlink_to(original.parent)
    before = _source_files(original, shared)
    with pytest.raises(ValueError):
        smoke.copy_views(source, isolated, 'adme_hlm')
    assert before == _source_files(original, shared)
    assert damage == 'target alias' or not target.exists()


def hard_link(source, alias, monkeypatch):
    try:
        os.link(source, alias)
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM):
            raise
        # exFAT cannot create a hard link. Exercise the same check with
        # a simulated link count on just this file.
        lstat = Path.lstat

        def with_alias(path):
            info = lstat(path)
            if path != source:
                return info
            fields = list(info)
            fields[stat.ST_NLINK] = 2
            return os.stat_result(fields)

        monkeypatch.setattr(Path, 'lstat', with_alias)


@pytest.mark.parametrize('name', ['pdv.npy', 'pdv.build.json', '_identity.json', '_linked_views.json'])
def test_rejects_hard_linked_production_files(tmp_path, monkeypatch, name):
    source, isolated, original, target = _setup(tmp_path, monkeypatch)
    hard_link(original / name, tmp_path / 'alias', monkeypatch)
    with pytest.raises(ValueError, match='private'):
        smoke.copy_views(source, isolated, 'adme_hlm')
    assert not target.exists()


def test_source_rechecked_before_directory_publication(tmp_path, monkeypatch):
    source, isolated, original, target = _setup(tmp_path, monkeypatch)
    publish = views.publish_private_record

    def change_marker(path, record):
        publish(path, record)
        # A replacement after the copy must invalidate the whole transfer.
        (original / 'pdv.build.json').write_text('{}')

    monkeypatch.setattr(views, 'publish_private_record', change_marker)
    with pytest.raises(ValueError, match='private view'):
        smoke.copy_views(source, isolated, 'adme_hlm')
    assert not target.exists()


def test_rejects_other_prediction_tasks_before_opening_files():
    with pytest.raises(ValueError, match='registered pretraining'):
        smoke.copy_views({}, {}, 'qm9_mu')


def test_rebuilt_private_view_stays_private_when_shared_name_survives(tmp_path, monkeypatch):
    source, isolated, original, target = _setup(tmp_path, monkeypatch, 'logd')
    path = original / 'smited.npy'
    shared = Path(os.readlink(path))
    _shared._publish_papers_view(path, VALUES, ROWS, replace_link=shared)
    assert path.name in json.loads((original / '_linked_views.json').read_bytes())
    smoke.copy_views(source, isolated, 'logd')
    copy = target / path.name
    assert not copy.is_symlink() and not copy.samefile(path)
    assert path.name not in json.loads((target / '_linked_views.json').read_bytes())
    np.testing.assert_array_equal(views.load_view(copy, _shared._rep_identity(ROWS)), VALUES)
    np.testing.assert_array_equal(np.load(shared, allow_pickle=False), VALUES + 1)
