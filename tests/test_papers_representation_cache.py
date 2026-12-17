"""Check the original build order using synthetic vector views only."""
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import ledger, plan, representation_cache as cache
import precompute_reps


@pytest.fixture
def folder(tmp_path, monkeypatch):
    path = tmp_path / 'shared/rep_cache/caco2'
    path.mkdir(parents=True)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path / 'run'))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path / 'shared'))
    monkeypatch.setattr(precompute_reps, 'built_on_load', lambda *a: [])
    return path


@pytest.mark.parametrize('record', [
    None, '{', '[]',
    json.dumps(dict(n_rows=3, sha1='a' * 40, stamped_by='a later load, not the run that built the arrays')),
    json.dumps(dict(n_rows=0, sha1='a' * 40, stamped_by='the run that built the arrays')),
    json.dumps(dict(n_rows=3, sha1='not a hash', stamped_by='the run that built the arrays')),
])
def test_unverified_source_never_linked_stamped_or_used(tmp_path, folder, record):
    path = folder / '_identity.json'
    if record is not None:
        path.write_text(record)
    np.save(folder / 'x.npy', np.ones((3, 2)))
    old = {f: f.read_bytes() for f in folder.iterdir() if not f.name.startswith('._')}
    with pytest.raises(ValueError, match='Unverified'):
        precompute_reps.on_disk('caco2', ['x'])
    with pytest.raises(ValueError, match='Unverified'):
        _shared._check_or_write_rep_identity(folder, ['A', 'B', 'C'])
    with pytest.raises(ValueError, match='Unverified'):
        _shared._write_rep_identity_now(folder, ['A', 'B', 'C'])
    destination = cache.link_verified(tmp_path / 'new', tmp_path / 'shared', ['caco2'])
    assert not (destination / 'caco2/x.npy').exists()
    assert {f: f.read_bytes() for f in folder.iterdir() if not f.name.startswith('._')} == old


def test_sample_order_change_is_seen_even_with_identical_timestamps(folder, monkeypatch):
    order = dict(n_rows=3, sha1='a' * 40, stamped_by='the run that built the arrays')
    path = folder / '_identity.json'
    path.write_text(json.dumps(order))
    np.save(folder / 'x.npy', np.ones((3, 2)))
    stamps = {p: cache._stamp(p) for p in (path, folder)}
    monkeypatch.setattr(cache, '_stamp', stamps.__getitem__)
    assert cache.build_order(folder, order) == (3, 'a' * 40)
    path.write_text(json.dumps(dict(order, sha1='b' * 40)))
    with pytest.raises(ValueError, match='sample order'):
        cache.build_order(folder, order)


def test_empty_cache_and_verified_load_require_same_order(folder):
    items = ['A', 'B', 'C']
    assert cache.build_order(folder) is None
    _shared._check_or_write_rep_identity(folder, items)
    assert not (folder / '_identity.json').exists()
    _shared._write_rep_identity_now(folder, items)
    np.save(folder / 'x.npy', np.ones((3, 2)))
    assert precompute_reps.on_disk('caco2', ['x']) == (['x'], [], [])
    _shared._check_or_write_rep_identity(folder, items)
    with pytest.raises(ValueError, match='sample order'):
        _shared._check_or_write_rep_identity(folder, items[::-1])
    with pytest.raises(ValueError, match='Missing sample order'):
        _shared._check_or_write_rep_identity(folder, None)
    np.save(folder / 'x.npy', np.ones((2, 2)))
    with pytest.raises(ValueError, match='sample count'):
        precompute_reps.on_disk('caco2', ['x'])
    (folder / '_identity.json').write_text('unreadable')
    with pytest.raises(ValueError, match='Unverified'):
        _shared._check_or_write_rep_identity(folder, items)


@pytest.mark.parametrize('shape', [(3,), (3, 0), (3, 2, 1), (2, 4)])
@pytest.mark.parametrize('single', [True, False])
def test_failed_vector_build_can_retry_and_invalid_reads_fail(folder, shape, single):
    items = ['A', 'B', 'C']

    def build(values):
        if single:
            return _shared._cache_rep('caco2', 'x', lambda: values, identity=items)
        return _shared._cache_rep_dict(
            'caco2', lambda: {'x': values}, filter_names=['x'], identity=items)['x']

    with pytest.raises(ValueError):
        build(np.ones(shape))
    assert not (folder / 'x.npy').exists()
    assert not (folder / '_identity.json').exists()
    assert build(np.ones((3, 2))).shape == (3, 2)
    np.save(folder / 'x.npy', np.ones(shape))
    with pytest.raises(ValueError):
        build(np.ones((3, 2)))
    with pytest.raises(ValueError):
        cache.check_arrays(folder, ['x'])


def test_only_verified_views_link_and_missing_view_rebuilds_locally(tmp_path, folder, monkeypatch):
    items = ['A', 'B', 'C']
    _shared._write_rep_identity_now(folder, items)
    np.save(folder / 'ok.npy', np.ones((3, 2)))
    np.save(folder / 'bad.npy', np.zeros((3, 0)))
    (folder / 'partial.npy').write_bytes(b'\x93NUMPY')
    before = {p: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    dest = cache.link_verified(tmp_path / 'new', tmp_path / 'shared', ['caco2']) / 'caco2'
    assert (dest / 'ok.npy').samefile(folder / 'ok.npy')
    assert not (dest / 'bad.npy').exists() and not (dest / 'partial.npy').exists()
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path / 'new'))
    seen = []

    def generate(names):
        seen.extend(names)
        return {name: np.ones((3, 4)) for name in names}

    _shared._cache_rep_dict('caco2', lambda: pytest.fail('rebuilt valid view'),
                            ['ok', 'bad', 'partial'], generate, items)
    assert seen == ['bad', 'partial']
    assert cache.check_arrays(dest, ['ok', 'bad', 'partial'])[0] == 3
    assert all(p.read_bytes() == content for p, content in before.items())


def test_current_loader_checks_order_even_when_every_view_exists(folder, monkeypatch):
    items = ['A', 'B', 'C']
    _shared._write_rep_identity_now(folder, items)
    np.save(folder / 'x.npy', np.ones((3, 2)))
    checked = []

    def load(task, rep_preset, rep_names):
        checked.append(task)
        result = _shared._cache_rep_dict(task, lambda: pytest.fail('rebuilt valid view'),
                                         rep_names, None, items)
        return dict(reps=result)

    monkeypatch.setattr(precompute_reps, 'load_data', load)
    assert precompute_reps.run('caco2', override=['x'], dry_run=True) == []
    assert checked == []
    assert precompute_reps.run('caco2', override=['x']) == [] and checked == ['caco2']
    items.reverse()
    with pytest.raises(ValueError, match='sample order'):
        precompute_reps.run('caco2', override=['x'])
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert precompute_reps.run('caco2', override=['x']) == [] and len(checked) == 2


def test_failure_reason_is_separate_from_missing_files(folder, monkeypatch, capsys):
    import sys

    def failed(*args):
        raise ValueError('original order differs')

    monkeypatch.setattr(precompute_reps, 'run', failed)
    monkeypatch.setattr(sys, 'argv', ['precompute_reps.py', 'caco2', '--reps', 'x'])
    assert precompute_reps.main() == 1
    text = capsys.readouterr().out
    assert 'FAILED during load or verification' in text and 'original order differs' in text
    assert 'MISSING' not in text and 'COMPLETE' not in text


@pytest.mark.parametrize('view', ['pdv', 'onehot_components'])
def test_recompute_inputs_which_earlier_records_cannot_verify(tmp_path, folder, view):
    _shared._write_rep_identity_now(folder, ['A', 'B', 'C'])
    old = folder / f'{view}.npy'
    np.save(old, np.zeros((3, 2)))
    np.save(folder / 'x.npy', np.ones((3, 4)))
    before = old.read_bytes()
    dest = cache.link_verified(tmp_path / 'new', tmp_path / 'shared', ['caco2']) / 'caco2'
    assert not (dest / old.name).exists()
    assert (dest / 'x.npy').samefile(folder / 'x.npy')
    assert old.read_bytes() == before


@pytest.mark.parametrize('view', ['x', 'graph_kernel'])
def test_compare_molecular_values_in_original_order(tmp_path, folder, view, capsys):
    import hashlib

    items = ['A', 'B', 'C']
    _shared._write_rep_identity_now(folder, items)
    values = np.array([[1.2, np.nan], [3.4, 5.6], [7.8, 9.0]])
    source = folder / f'{view}.npy'
    np.save(source, _shared.as_rep_dtype(values))
    shared = tmp_path / 'shared'
    dest = cache.link_verified(tmp_path / 'new', shared, ['caco2']) / 'caco2'
    data = dict(domain='molecular', smiles=items, reps={view: np.load(dest / source.name)})
    cache.verify_loaded(dest, [view], data)
    assert not (shared / 'reps').exists()
    with pytest.raises(ValueError, match='omitted'):
        cache.verify_loaded(dest, ['missing'], data)
    key = hashlib.sha256('\n'.join(items).encode()).hexdigest()[:16]
    other = shared / 'reps' / key / ('graph_kernel_filtered.npy' if view == 'graph_kernel' else source.name)
    other.parent.mkdir(parents=True)
    np.save(other, values)
    cache.verify_loaded(dest, [view], data)
    assert 'matches 1 linked view' in capsys.readouterr().out
    np.save(other, values[::-1])
    before = {f: f.read_bytes() for f in (source, other)}
    with pytest.raises(ValueError, match='Different feature values'):
        cache.verify_loaded(dest, [view], data)
    assert before == {f: f.read_bytes() for f in before}
    np.save(other, np.ones((3, 1)))
    with pytest.raises(ValueError, match='Different widths'):
        cache.verify_loaded(dest, [view], data)


@pytest.mark.parametrize('problem', ['different', 'failed', 'foreign', 'changed_order'])
def test_conflict_requires_private_rebuild(tmp_path, folder, monkeypatch, problem):
    import hashlib
    import sys
    from types import SimpleNamespace

    items = ['A', 'B', 'C']
    _shared._write_rep_identity_now(folder, items)
    source = folder / 'grover.npy'
    np.save(source, np.zeros((3, 2)))
    shared = tmp_path / 'shared'
    root = tmp_path / 'run'
    dest = cache.link_verified(root / 'cache', shared, ['caco2']) / 'caco2'
    cfg = ledger.default_settings(root / 'cache', shared)
    if problem == 'foreign':
        cfg['cache_dir'] = str(shared)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    key = hashlib.sha256('\n'.join(items).encode()).hexdigest()[:16]
    other = shared / 'reps' / key / 'grover.npy'
    other.parent.mkdir(parents=True)
    np.save(other, np.ones((3, 2)))
    before = {f: f.read_bytes() for f in (source, other, folder / '_identity.json')}
    data = dict(domain='molecular', smiles=items, reps={'grover': np.load(source)})
    calls = []

    def generate(smiles, name, *, cache):
        calls.append((smiles, name, cache))
        if problem == 'changed_order':
            (dest / '_identity.json').write_text(json.dumps(dict(
                n_rows=3, sha1='f' * 40, stamped_by='the run that built the arrays')))
        return {} if problem == 'failed' else {name: np.full((3, 2), 2.)}

    monkeypatch.setitem(sys.modules, 'find_best_hybrid_molecular', SimpleNamespace(get_representations=generate))
    if problem == 'different':
        cache.verify_loaded(dest, ['grover'], data, rebuild=True)
        assert not (dest / 'grover.npy').is_symlink()
        assert np.array_equal(np.load(dest / 'grover.npy'), np.full((3, 2), 2.))
        assert np.array_equal(data['reps']['grover'], np.load(dest / 'grover.npy'))
        cache.verify_loaded(dest, ['grover'], data, rebuild=True)
    else:
        with pytest.raises(ValueError):
            cache.verify_loaded(dest, ['grover'], data, rebuild=True)
        assert (dest / 'grover.npy').samefile(source)
    assert calls == ([] if problem == 'foreign' else [(items, 'grover', False)])
    assert before == {f: f.read_bytes() for f in before}


def test_failed_write_then_competing_publish_preserves_first_complete_view(folder, monkeypatch):
    items = ['A', 'B', 'C']
    path = folder / 'x.npy'
    original = _shared.os.replace

    def interrupt(src, dst):
        if Path(dst) == path:
            raise OSError('interrupted write')
        original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(_shared.os, 'replace', interrupt)
        with pytest.raises(OSError, match='interrupted write'):
            _shared._publish_papers_view(path, np.ones((3, 2)), items)
    assert not path.exists() and not list(folder.glob('*.tmp.npy'))
    first = _shared._publish_papers_view(path, np.ones((3, 2)), items)
    second = _shared._publish_papers_view(path, np.zeros((3, 2)), items)
    np.testing.assert_array_equal(first, second)
    with pytest.raises(ValueError, match='sample order'):
        _shared._publish_papers_view(path, np.zeros((3, 2)), items[::-1])
    np.testing.assert_array_equal(np.load(path), first)


def test_nucleotide_order_checks_every_sequence_before_sampling(folder, monkeypatch):
    import sys
    from types import SimpleNamespace

    n = _shared.NUCLEOTIDE_N_SEQUENCES + 1
    sequences = [f'seq{i}' for i in range(n)]
    calls = []

    def generate(items, names, *, cache=True):
        calls.append(cache)
        return {'x': np.ones((len(items), 2))}

    module = SimpleNamespace(
        load_dataset=lambda _: dict(sequences=sequences, labels=np.arange(n) % 2,
                                    groups=np.arange(n), n_groups=n, task_type='classification'),
        get_representations=generate)
    monkeypatch.setitem(sys.modules, 'find_best_hybrid_nucleotide', module)
    task = 'nt_H3K9ac'
    data = _shared._load_data_impl(task, rep_names=['x'])
    assert calls == [False]
    assert data['reps']['x'].shape == (_shared.NUCLEOTIDE_N_SEQUENCES, 2)
    assert cache.check_arrays(folder.parent / task, ['x'])[0] == n
    sequences[1], sequences[2] = sequences[2], sequences[1]
    with pytest.raises(ValueError, match='sample order'):
        _shared._load_data_impl(task, rep_names=['x'])
    assert calls == [False]
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    _shared._build_views(generate, sequences, 'x')
    assert calls == [False, True]


def test_new_ledger_separates_unverified_views_and_shares_verified_ones(tmp_path, folder, monkeypatch):
    shared = tmp_path / 'shared'
    (shared / 'prostt5_3di').mkdir()
    (shared / 'prostt5_3di/source.3di').write_text('original')
    root = tmp_path / 'new'
    _shared._write_rep_identity_now(folder, ['A', 'B', 'C'])
    np.save(folder / 'x.npy', np.ones((3, 2)))
    other = shared / 'rep_cache/logd'
    other.mkdir()
    np.save(other / 'y.npy', np.ones((4, 2)))
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    ledger.main(['init', '--no-pointer', '--run', str(root), '--shared-cache', str(shared),
                 '--datasets', 'logd', 'caco2'])
    settings = ledger.read_settings(root)
    reps = root / 'cache/rep_cache'
    assert not reps.is_symlink()
    assert not (root / 'cache/prostt5_3di').exists()
    assert (reps / 'caco2/x.npy').samefile(folder / 'x.npy')
    assert not (reps / 'logd/y.npy').exists()
    assert (other / 'y.npy').is_file() and not (other / '_identity.json').exists()
    for key in plan.SEARCHES:
        assert (Path(ledger.search_cache(settings, key)) / 'rep_cache').samefile(reps)
        assert not (Path(ledger.search_cache(settings, key)) / 'prostt5_3di').exists()
    assert (shared / 'prostt5_3di/source.3di').read_text() == 'original'
    assert not ledger.CURRENT_PAPERS_FILE.exists()


def test_header_audit_reads_only_the_planned_views_and_preserves_the_run(tmp_path, folder, monkeypatch, capsys):
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.noise import noise_helpers

    run = ledger.PapersLedger(tmp_path / 'run')
    st = ledger.default_settings(tmp_path / 'shared', None)
    rows = plan.build_rows(['caco2'])
    reps = run.stage_of(rows['caco2'], 'reps')
    reps['status'] = 'done'
    reps['units']['reps']['status'] = 'ok'
    run.init(rows, st, pointer=False)
    for search in plan.SEARCHES:
        ledger._search_reps(st, search, create=True)
    monkeypatch.setitem(DATASET_REPS, 'caco2', {'general': ['x'], 'augmentation': ['y']})
    monkeypatch.setattr(_shared, 'load_data', lambda *a, **k: pytest.fail('unexpected load'))
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda *a, **k: pytest.fail('unexpected load'))
    _shared._write_rep_identity_now(folder, ['A', 'B', 'C'])
    np.save(folder / 'x.npy', np.ones((3, 2)))
    paths = [run.path, run.root / ledger.SETTINGS_NAME, folder / '_identity.json']
    before = [p.read_bytes() for p in paths]

    def audit():
        with pytest.raises(SystemExit) as err:
            ledger.main(['audit', '--representations', '--run', str(run.root)])
        return err.value.code, capsys.readouterr().out

    status, detail = audit()
    assert status == 1 and 'y.npy' in detail
    np.save(folder / 'y.npy', np.ones((3, 5)))
    status, detail = audit()
    assert status == 0 and 'caco2 | 2 views | 3 samples' in detail
    assert [p.read_bytes() for p in paths] == before


@pytest.mark.parametrize('change', ['missing', 'dangling', 'mismatch', 'pending'])
def test_audit_requires_completed_build_and_planned_links(tmp_path, capsys, change):
    from _papers_search_fixture import write_views

    settings = ledger.default_settings(tmp_path / 'cache', None)
    task = 'logd'
    write_views(settings, task)
    run = ledger.PapersLedger(tmp_path / 'run')
    rows = plan.build_rows([task])
    reps = run.stage_of(rows[task], 'reps')
    link = Path(ledger.search_cache(settings, 'pruned')) / 'rep_cache'
    if change != 'pending':
        reps['status'] = 'done'
        reps['units']['reps']['status'] = 'ok'
        link.rename(tmp_path / 'original')
        if change == 'dangling':
            link.symlink_to(tmp_path / 'absent')
        elif change == 'mismatch':
            link.mkdir()
        with pytest.raises(ValueError, match='Missing or mismatched'):
            cache.check_complete(settings['cache_dir'], task, link.parent)
    run.init(rows, settings, pointer=False)
    assert cache.report(run.root) == 1
    detail = capsys.readouterr().out
    assert f'{task} | check required' in detail
    assert ('Representation build is' if change == 'pending' else str(link)) in detail
    if change == 'missing':
        assert not link.exists() and not link.is_symlink()
    elif change == 'dangling':
        assert link.readlink() == tmp_path / 'absent'
    elif change == 'mismatch':
        assert link.is_dir() and not link.is_symlink()


@pytest.mark.parametrize('excluded', ['absent', 'empty', 'planned'])
def test_audit_requires_only_active_search_links_with_units(tmp_path, capsys, excluded):
    from _papers_search_fixture import write_views

    settings = ledger.default_settings(tmp_path / 'cache', None)
    task = 'logd'
    write_views(settings, task)
    run = ledger.PapersLedger(tmp_path / 'run')
    rows = plan.build_rows([task])
    row = rows[task]
    reps = run.stage_of(row, 'reps')
    reps['status'] = 'done'
    reps['units']['reps']['status'] = 'ok'
    stage = run.stage_of(row, 'search_reps_excluded')
    assert stage['units']
    if excluded == 'absent':
        row['stages'].remove(stage)
    elif excluded == 'empty':
        stage.update(status='empty', units={})
    row['stages'].append(dict(run.stage_of(row, 'search_pruned'), name=plan.LEGACY_FULL_STEP))
    legacy = Path(ledger.search_cache(settings, 'full')) / 'rep_cache'
    legacy.rename(tmp_path / 'legacy')
    link = Path(ledger.search_cache(settings, 'reps_excluded')) / 'rep_cache'
    link.rename(tmp_path / 'original')
    run.init(rows, settings, pointer=False)
    assert cache.report(run.root) == int(excluded == 'planned')
    assert (str(link) in capsys.readouterr().out) == (excluded == 'planned')
    assert not link.exists() and not link.is_symlink()
