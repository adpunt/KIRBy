"""Synthetic interrupted Papers builds. No model, dataset or scheduler calls."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import representation_cache as cache, search_inputs


ROWS = ['A', 'B', 'C']
VALUES = np.arange(6, dtype=np.float32).reshape(3, 2)


@pytest.fixture
def view(tmp_path, monkeypatch):
    root = tmp_path / 'run'
    root.mkdir()
    (root / 'RUN_SETTINGS.json').write_text('{}')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(root / 'cache'))
    return root / 'cache/rep_cache/caco2/x.npy'


def linked_view(tmp_path, view):
    shared = tmp_path / 'shared'
    source = shared / 'rep_cache/caco2/x.npy'
    source.parent.mkdir(parents=True)
    _shared._write_rep_identity_now(source.parent, ROWS)
    np.save(source, VALUES)
    # Historical arrays have no private build records and remain inspectable.
    assert cache.check_arrays(source.parent, ['x'])[0] == len(ROWS)
    cache.link_verified(view.parents[2], shared, ['caco2'])
    assert view.is_symlink() and view.samefile(source)
    return source


def test_replaced_order_record_cannot_relabel_saved_rows(view):
    _shared._publish_papers_view(view, VALUES, ROWS)
    order = dict(_shared._rep_identity(ROWS[::-1]), stamped_by='the run that built the arrays')
    (view.parent / '_identity.json').write_text(json.dumps(order))
    with pytest.raises(ValueError, match='private view'):
        cache.check_arrays(view.parent, ['x'])
    with pytest.raises(ValueError, match='private view'):
        _shared._cache_rep_dict('caco2', None, ['x'], identity=ROWS[::-1])


def test_same_length_overwrite_with_restored_timestamp_fails_on_load(view):
    _shared._publish_papers_view(view, VALUES, ROWS)
    before = view.stat()
    np.save(view, VALUES[::-1].copy())
    os.utime(view, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert view.stat().st_size == before.st_size
    with pytest.raises(ValueError, match='private view values'):
        _shared._cache_rep('caco2', 'x', lambda: pytest.fail('unexpected rebuild'), ROWS)


@pytest.mark.parametrize('linked', [True, False])
def test_swapped_file_detected_by_both_claim_and_worker(view, tmp_path, linked):
    if linked:
        source = linked_view(tmp_path, view)
    else:
        _shared._publish_papers_view(view, VALUES, ROWS)
    swapped = tmp_path / 'replacement.npy'
    np.save(swapped, VALUES[::-1].copy())
    assert swapped.stat().st_size == view.stat().st_size
    swapped.replace(view)
    assert not view.is_symlink()
    with pytest.raises(ValueError, match='private view'):
        cache.check_arrays(view.parent, ['x'])
    with pytest.raises(ValueError, match='private view'):
        _shared._load_rep_array(view, ROWS)
    if linked:
        np.testing.assert_array_equal(np.load(source), VALUES)


def test_link_replaced_during_load_cannot_pass_as_verified(view, tmp_path, monkeypatch):
    source = linked_view(tmp_path, view)
    other = tmp_path / 'other.npy'
    np.save(other, VALUES + 1)
    read = np.load

    def replace_after_read(path, **kwargs):
        result = read(path, **kwargs)
        other.replace(path)
        return result

    monkeypatch.setattr(np, 'load', replace_after_read)
    with pytest.raises(ValueError, match='changed during load'):
        _shared._load_rep_array(view, ROWS)
    np.testing.assert_array_equal(read(source), VALUES)


@pytest.mark.parametrize('linked', [True, False])
def test_interrupted_rename_keeps_link_or_allows_new_publication(view, tmp_path, monkeypatch, linked):
    source = linked_view(tmp_path, view) if linked else None
    original = os.replace

    def interrupt(src, dst):
        if Path(dst) == view:
            raise TimeoutError('interrupted rename')
        original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'replace', interrupt)
        with pytest.raises(TimeoutError, match='interrupted rename'):
            _shared._publish_papers_view(view, VALUES + 10, ROWS, replace_link=source)
    assert view.with_suffix('.build.json').is_file()
    if linked:
        assert view.is_symlink()
        np.testing.assert_array_equal(_shared._load_rep_array(view, ROWS), VALUES)
    else:
        assert not view.exists()
    _shared._publish_papers_view(view, VALUES + 20, ROWS, replace_link=source)
    assert not view.is_symlink()
    np.testing.assert_array_equal(_shared._load_rep_array(view, ROWS), VALUES + 20)
    if linked:
        np.testing.assert_array_equal(np.load(source), VALUES)


def test_competing_writer_cannot_relabel_first_matrix_by_changing_inputs(view):
    first, second = 'a' * 64, 'b' * 64
    _shared._publish_papers_view(view, VALUES, ROWS, extra_inputs=first)
    marker = view.with_suffix('.build.json')
    original = marker.read_bytes()
    result = _shared._publish_papers_view(view, VALUES + 1, ROWS, extra_inputs=first)
    np.testing.assert_array_equal(result, VALUES)
    with pytest.raises(ValueError, match='changed view inputs'):
        _shared._publish_papers_view(view, VALUES + 1, ROWS, extra_inputs=second)
    assert marker.read_bytes() == original
    view.with_suffix('.inputs.sha256').write_text(second)
    with pytest.raises(ValueError, match='changed view inputs'):
        _shared._cache_rep('caco2', 'x', None, ROWS, extra_inputs=second)


def test_header_check_skips_hashing_and_search_reads_through_cache_link(view, monkeypatch):
    _shared._publish_papers_view(view, VALUES, ROWS)
    with monkeypatch.context() as patch:
        patch.setattr(search_inputs, 'digest', lambda _: pytest.fail('hashed during header check'))
        assert cache.check_arrays(view.parent, ['x'])[0] == len(ROWS)
    search = view.parents[3] / 'cache_pruned'
    search.mkdir()
    (search / 'rep_cache').symlink_to(view.parents[1])
    np.testing.assert_array_equal(_shared._load_rep_array(search / 'rep_cache/caco2/x.npy', ROWS),
                                  VALUES)


@pytest.mark.parametrize('lock', [True, False])
def test_initialized_worker_rejects_unrecorded_private_array(view, lock):
    view.parent.mkdir(parents=True)
    _shared._write_rep_identity_now(view.parent, ROWS)
    np.save(view, VALUES)
    if lock:
        (view.parent / '.build.lock').touch()
        with pytest.raises(ValueError, match='Missing private view record'):
            cache.check_arrays(view.parent, ['x'])
    with pytest.raises(ValueError, match='Missing private view record'):
        _shared._load_rep_array(view, ROWS)
    assert not view.with_suffix('.build.json').exists()
