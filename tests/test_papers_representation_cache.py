"""Check the original build order using synthetic vector views only."""
import hashlib
import json
import os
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


@pytest.mark.parametrize('task,first,second', [
    ('qm9', 'top_torsion', 'pharmacophore3d'),
    ('nt_H3K9ac', 'kmer4', 'dnabert2'),
])
def test_papers_resume_after_timeout_reuses_each_verified_view(folder, task, first, second, monkeypatch):
    items = ['A', 'B', 'C']
    if task == 'qm9':
        from experiments.papers import qm9_structures
        monkeypatch.setattr(qm9_structures, 'ORDER', (3, _shared._rep_identity(items)['sha1']))
    dest = folder.parent / cache.folder_name(task)
    calls = []

    def generate(names):
        name, = names
        calls.append(name)
        if name == second and calls.count(second) == 1:
            assert cache.check_arrays(dest, [first])[0] == len(items)
            raise TimeoutError('next view interrupted')
        return {name: np.full((len(items), 2), len(calls), dtype=np.float32)}

    def load(name, order):
        return _shared._cache_rep_dict(name, lambda: pytest.fail('unexpected full rebuild'),
                                       [first, second], generate, order)

    with pytest.raises(TimeoutError):
        load(task, items)
    before = (dest / f'{first}.npy').read_bytes()
    with pytest.raises(ValueError, match='Missing views'):
        cache.check_arrays(dest, [first, second])
    with pytest.raises(ValueError, match='sample order'):
        load(task, items[::-1])
    resumed = load('qm9_mu' if task == 'qm9' else task, items)
    assert calls == [first, second, second]
    assert (dest / f'{first}.npy').read_bytes() == before
    assert list(resumed) == [first, second]
    np.testing.assert_array_equal(resumed[first], np.ones((len(items), 2)))
    assert cache.check_arrays(dest, [first, second])[0] == len(items)


@pytest.mark.parametrize('bad', [None, {}, {'other': np.ones((3, 2))}])
def test_no_missing_or_unrequested_papers_view_can_be_published(folder, bad):
    with pytest.raises(ValueError, match='requested view'):
        _shared._cache_rep_dict('caco2', None, ['x'], lambda names: bad, ['A', 'B', 'C'])
    assert not list(cache.arrays(folder))


def test_other_runs_keep_their_existing_joint_build(folder, monkeypatch):
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    calls = []
    def generate(names):
        calls.append(names)
        return {name: np.ones((3, 2)) for name in names}
    _shared._cache_rep_dict('caco2', None, ['x', 'y'], generate, ['A', 'B', 'C'])
    assert calls == [['x', 'y']]


@pytest.mark.parametrize('subset', [False, True])
def test_partly_cached_build_returns_views_in_the_same_order_as_the_next_read(folder, subset):
    items = ['A', 'B', 'C']
    wanted = ['x', 'y', 'z']
    build = lambda names: {k: np.full((3, 2), i) for i, k in enumerate(names)}
    if subset:
        _shared._cache_rep_dict('caco2', None, ['y'], build, items)
    first = _shared._cache_rep_dict('caco2', lambda: build(wanted[::-1]), wanted,
                                    build if subset else None, items)
    second = _shared._cache_rep_dict('caco2', None, wanted, None, items)
    assert list(first) == wanted == list(second)
    for name in wanted:
        np.testing.assert_array_equal(first[name], second[name])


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


def _dated_view(tmp_path, task, items, name, *, earlier=True):
    folder = tmp_path / 'shared' / 'rep_cache' / task
    folder.mkdir(parents=True, exist_ok=True)
    _shared._write_rep_identity_now(folder, items)
    original = folder / '_identity.json'
    source = folder / f'{name}.npy'
    np.save(source, np.arange(len(items) * 3, dtype=np.float32).reshape(len(items), 3))
    # All arrays are older than the private copy. Only some predate the source record.
    os.utime(original, (1_760_000_010, 1_760_000_010))
    when = 1_760_000_000 if earlier else 1_760_000_020
    os.utime(source, (when, when))
    return source


def _private_run(tmp_path, task):
    root = tmp_path / 'run'
    settings = ledger.default_settings(root / 'cache', tmp_path / 'shared')
    dest = cache.link_verified(root / 'cache', tmp_path / 'shared', [task])
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    return dest / task


@pytest.mark.parametrize('other', ['missing', 'same', 'good', 'broken'])
def test_older_molecular_view_needs_an_independent_copy(tmp_path, folder, monkeypatch, other):
    import sys
    from types import SimpleNamespace

    items = ['A', 'B', 'C']
    source = _dated_view(tmp_path, 'caco2', items, 'grover')
    _dated_view(tmp_path, 'caco2', items, 'y', earlier=False)
    dest = _private_run(tmp_path, 'caco2')
    key = hashlib.sha256('\n'.join(items).encode()).hexdigest()[:16]
    second = tmp_path / 'shared/reps' / key / source.name
    second.parent.mkdir(parents=True)
    if other == 'same':
        second.symlink_to(source)
    if other == 'good':
        second.write_bytes(source.read_bytes())
    if other == 'broken':
        second.write_bytes(b'incomplete')
    before = {p: p.read_bytes() for p in [source, second, folder / '_identity.json'] if p.exists()}
    data = dict(domain='molecular', smiles=items, reps={
        k: np.load(dest / f'{k}.npy') for k in ('grover', 'y')})
    calls = []

    def build(smiles, name, *, cache):
        calls.append((smiles, name, cache))
        return {name: np.full((3, 3), 21.)}

    monkeypatch.setitem(sys.modules, 'find_best_hybrid_molecular', SimpleNamespace(get_representations=build))
    if other != 'good':
        with pytest.raises((ValueError, EOFError)):
            cache.verify_loaded(dest, ['grover'], data)
    cache.verify_loaded(dest, ['grover', 'y'], data, rebuild=True)
    assert calls == ([] if other == 'good' else [(items, 'grover', False)])
    assert (dest / source.name).is_symlink() == (other == 'good')
    assert (dest / 'y.npy').is_symlink()
    assert np.array_equal(data['reps']['grover'], np.load(dest / source.name))
    assert all(p.read_bytes() == v for p, v in before.items())


@pytest.mark.parametrize('task', ['nt_promoter_tata', 'bh_doyle_plates', 'buchwald_hartwig'])
def test_reaction_and_nucleotide_build_only_unverified_views(tmp_path, folder, task):
    items = ['A', 'B']
    old = _dated_view(tmp_path, task, items, 'x')
    recent = _dated_view(tmp_path, task, items, 'y', earlier=False)
    dest = _private_run(tmp_path, task)
    assert old.is_file() and not (dest / old.name).exists()
    assert (dest / recent.name).samefile(recent)


@pytest.mark.parametrize('task', ['ginkgo_acsins', 'cdr_flexibility_h3', 'cdr_flexibility_l3'])
@pytest.mark.parametrize('matches', [True, False])
def test_older_antibody_view_checks_full_order_and_values(tmp_path, folder, monkeypatch, task, matches):
    from experiments.papers.antibody_cache import survey_path
    from kirby.representations.antibody import ANTIBODY_REPS

    heavy, light = ['AC', 'CA'], ['DE', 'ED']
    source = _dated_view(tmp_path, task, _shared._ab_row_identity(heavy, light), 'aac')
    dest = _private_run(tmp_path, task)
    other = survey_path(tmp_path / 'shared', heavy, light, 'aac')
    other.parent.mkdir(parents=True)
    np.save(other, np.load(source)[::1 if matches else -1])
    before = {p: p.read_bytes() for p in (other, source, source.parent / '_identity.json')}
    data = dict(domain='antibody', heavy_seqs=heavy, light_seqs=light, reps={'aac': np.load(source)})
    calls = []

    def build(h, l):
        calls.append((h, l))
        return np.full((2, 3), 5.)

    monkeypatch.setitem(ANTIBODY_REPS, 'aac', build)
    if not matches:
        with pytest.raises(ValueError, match='ordered antibody inputs'):
            cache.verify_loaded(dest, ['aac'], data)
    cache.verify_loaded(dest, ['aac'], data, rebuild=True)
    assert calls == ([] if matches else [(heavy, light)])
    assert (dest / source.name).is_symlink() is matches
    assert np.array_equal(np.load(dest / source.name), data['reps']['aac'])
    assert all(p.read_bytes() == v for p, v in before.items())


@pytest.mark.parametrize('matches', [True, False])
def test_newer_linked_structure_checks_the_ordered_survey_if_present(
        tmp_path, folder, monkeypatch, matches):
    from experiments.papers import check_numbering
    from experiments.papers.antibody_cache import survey_path
    from kirby.representations.antibody import ANTIBODY_REPS

    task = 'ginkgo_hic'
    heavy, light = ['AC', 'CA'], ['DE', 'ED']
    order = _shared._ab_row_identity(heavy, light)
    source = _dated_view(tmp_path, task, order, 'structural', earlier=False)
    values = np.arange(1, 57, dtype=np.float32).reshape(2, 28)
    np.save(source, values if matches else values[::-1])
    other = survey_path(tmp_path / 'shared', heavy, light, 'structural')
    other.parent.mkdir(parents=True)
    np.save(other, values)
    copies = {f: f.read_bytes() for f in (source, other)}
    dest = _private_run(tmp_path, task)
    data = dict(domain='antibody', heavy_seqs=heavy, light_seqs=light,
                reps={'structural': np.load(source)})
    controls = []
    monkeypatch.setattr(check_numbering, '_check_worker', lambda: controls.append('numbering'))
    monkeypatch.setitem(ANTIBODY_REPS, 'structural', lambda h, l: values.copy())
    if not matches:
        with pytest.raises(ValueError, match='ordered antibody inputs'):
            cache.verify_loaded(dest, ['structural'], data)
    cache.verify_loaded(dest, ['structural'], data, rebuild=True)
    assert controls == ([] if matches else ['numbering'])
    assert (dest / source.name).is_symlink() is matches
    np.testing.assert_array_equal(data['reps']['structural'], values)
    assert all(f.read_bytes() == raw for f, raw in copies.items())


@pytest.mark.parametrize('task, name', [
    ('flab_binding_adams', 'esm2_mutsite'),
    ('ddg_combined', 'mutation_features'),
    *(('buchwald_hartwig', name) for name in sorted(cache.COMPONENT_VIEWS))])
def test_private_extra_inputs_bind_each_view_and_the_search(tmp_path, folder, monkeypatch, task, name):
    items = ['A', 'B']
    source = _dated_view(tmp_path, task, items, name, earlier=False)
    original = source.read_bytes()
    dest = _private_run(tmp_path, task)
    assert not (dest / source.name).exists()
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(dest.parents[1]))
    actual = cache.component_identity([{'ligand': 'A'}, {'ligand': 'B'}], 2)
    other = cache.component_identity([{'ligand': 'B'}, {'ligand': 'A'}], 2)
    values = _shared._cache_rep(task, name, lambda: np.ones((2, 3)), items, extra_inputs=actual)
    search = tmp_path / 'run/cache_pruned'
    search.mkdir()
    (search / 'rep_cache').symlink_to(dest.parent)
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(search))
    reuse = lambda: pytest.fail('unexpected rebuild')
    assert np.array_equal(_shared._cache_rep(task, name, reuse, items, extra_inputs=actual), values)
    with pytest.raises(ValueError, match='changed view inputs'):
        _shared._cache_rep(task, name, reuse, items, extra_inputs=other)
    (dest / f'{name}.inputs.sha256').write_text('incomplete')
    with pytest.raises(ValueError, match='changed view inputs'):
        _shared._cache_rep(task, name, reuse, items, extra_inputs=actual)
    assert source.read_bytes() == original


def test_changed_original_order_fails_even_after_link(tmp_path, folder):
    source = _dated_view(tmp_path, 'caco2', ['A', 'B'], 'x')
    dest = _private_run(tmp_path, 'caco2')
    record = folder / '_identity.json'
    record.write_text(json.dumps(dict(json.loads(record.read_bytes()), sha1='b'*40)))
    data = dict(domain='molecular', smiles=['A', 'B'], reps={'x': np.load(source)})
    with pytest.raises(ValueError, match='Changed source sample order'):
        cache.verify_loaded(dest, ['x'], data, rebuild=True)
    assert (dest / source.name).samefile(source)


@pytest.mark.parametrize('problem', [
    'changed_source', 'broken_link', 'changed_order', 'private_marker', 'linked_entropy_inputs',
])
def test_damaged_view_stops_only_its_build_before_submission_and_on_allocation(
        tmp_path, folder, problem, monkeypatch, capsys):
    from experiments.papers import resources
    from slurm_scripts import papers_views, queue_ledgers

    task, view = (('ginkgo_hic', 'structural') if problem == 'linked_entropy_inputs'
                  else ('logd', 'grover'))
    root = tmp_path.resolve() / 'run'
    source = _dated_view(tmp_path, task, ['A', 'B'], view)
    settings = ledger.default_settings(root / 'cache', tmp_path / 'shared')
    dest = cache.link_verified(root / 'cache', tmp_path / 'shared', [task]) / task
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows([task, 'caco2']), settings, pointer=False)
    request = cache.first_build_request(root, settings, task)
    if problem == 'changed_source':
        np.save(source, np.zeros((2, 3)))
    elif problem == 'broken_link':
        source.rename(source.with_suffix('.moved'))
    elif problem == 'changed_order':
        record = source.parent / '_identity.json'
        record.write_text(json.dumps(dict(json.loads(record.read_bytes()), sha1='b' * 40)))
    elif problem == 'private_marker':
        other = dest / 'ecfp4.npy'
        _shared._publish_papers_view(other, np.ones((2, 3)), ['A', 'B'])
        other.with_suffix('.build.json').write_text('invalid')
    elif problem == 'linked_entropy_inputs':
        (dest / cache.ENTROPY_INPUTS).symlink_to(source.parent)
    monkeypatch.setattr(queue_ledgers, 'run', lambda *a, **k: pytest.fail('Unexpected scheduler call'))
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda **kw: [])
    monkeypatch.delenv('KIRBY_PAPERS_GPU', raising=False)
    before = current.path.read_bytes()
    papers_views.report(queue_ledgers, root, [])
    out = capsys.readouterr().out
    assert f'{task} | view check required' in out and '1 available on ARC CPU' in out
    assert [t for t, key in papers_views._requests(queue_ledgers, root, 1)] == ['caco2']
    assert queue_ledgers.papers_available(root) == ([0], 0)
    assert f'{task} | view check required' in capsys.readouterr().out
    with pytest.raises(ValueError, match='view|order'):
        papers_views.check_on_allocation(papers_views.worker_args(root, task), queue_ledgers, request)
    with pytest.raises(ValueError, match='view|order'):
        resources.check_view_dependencies(root, settings, task)
    assert current.path.read_bytes() == before
    current.load()
    assert current.stage_of(current.row(task), 'reps')['units']['reps']['attempts'] == 0
    # Caco-2 is still eligible. Once Caco-2 is finished, the remaining
    # invalid request must not keep unrelated work waiting at the back.
    assert current.front_of_queue_left()
    other = current.stage_of(current.row('caco2'), 'reps')
    other['status'] = 'done'
    other['units']['reps']['status'] = 'ok'
    assert not current.front_of_queue_left()
    assert not current.checkpoint_ready()
    assert current.path.read_bytes() == before


def test_linked_structure_requiring_a_rebuild_checks_numbering_before_the_attempt(
        tmp_path, folder, monkeypatch):
    from _papers_search_fixture import write_entropy
    from experiments.papers import check_numbering, resources

    task = 'ginkgo_hic'
    heavy, light = ['AC', 'CA'], ['DE', 'ED']
    for name in cache.required_views(task):
        _dated_view(tmp_path, task, _shared._ab_row_identity(heavy, light), name, earlier=False)
    dest = _private_run(tmp_path, task)
    write_entropy(dest, heavy, light)
    settings = ledger.read_settings(tmp_path / 'run')
    assert (dest / 'structural.npy').is_symlink()
    assert not resources.missing_cuda_views(settings, task)

    def missing():
        raise ValueError('ANARCI unavailable')

    monkeypatch.setattr(check_numbering, '_check_worker', missing)
    with pytest.raises(ValueError, match='ANARCI unavailable'):
        resources.check_view_dependencies(tmp_path / 'run', settings, task)


def test_ginkgo_order_check_releases_residue_build_and_preserves_old_view(tmp_path, folder, monkeypatch):
    from experiments.papers import check_antibody_views, check_numbering, resources, training_views
    from kirby.representations import antibody

    task, name = 'ginkgo_hic', cache.ENTROPY_VIEW
    heavy, light = ['AC', 'CA'], ['DE', 'ED']
    items = _shared._ab_row_identity(heavy, light)
    root = tmp_path / 'run'
    settings = ledger.default_settings(root / 'cache', tmp_path / 'shared')
    settings['open_search_tasks'] = []
    for view in cache.required_views(task):
        _dated_view(tmp_path, task, items, view, earlier=view == name)
    source = folder.parent / task / f'{name}.npy'
    original = source.read_bytes()
    dest = cache.link_verified(root / 'cache', tmp_path / 'shared', [task]) / task
    old = dest / source.name
    assert not old.exists()
    old.symlink_to(source)  # This link already exists on the server.
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows([task]), settings, pointer=False)
    marker = resources.order_check_path(settings, task)
    marker.write_text('previous check failed')
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(root / 'cache'))
    monkeypatch.delenv('KIRBY_PAPERS_BUILD_ENTROPY', raising=False)
    monkeypatch.setattr(check_antibody_views, '_sequences', lambda *_: (heavy[::-1], light))
    assert check_antibody_views.check(root, task=task, record=True) == 1
    assert marker.exists()
    monkeypatch.setattr(check_antibody_views, '_sequences', lambda *_: (heavy, light))
    assert check_antibody_views.check(root, task=task, record=True) == 0
    assert not marker.exists()
    assert precompute_reps.on_disk(task, [name]) == ([], [name], [])
    assert resources.missing_cuda_views(settings, task) == (name,)
    with pytest.raises(ValueError, match='Missing views'):
        cache.check_complete(root / 'cache', task)
    with pytest.raises(ValueError, match='ESM-2 residue'):
        cache.load_view(old, _shared._rep_identity(items))
    with pytest.raises(ValueError, match='ESM-2 training fold'):
        _shared._publish_papers_view(old, np.ones((2, 2560)), items, replace_link=source)

    calls = []
    monkeypatch.setattr(check_numbering, '_check_worker', lambda: None)
    monkeypatch.setattr(antibody, 'get_imgt_position_map', lambda seq: {1: 0})
    monkeypatch.setattr(antibody, '_iter_per_residue_esm2_chain',
                        lambda seqs, **kw: (np.ones((len(s), 1280), dtype=np.float32) for s in seqs))

    def load(dataset, rep_preset, rep_names):
        calls.append(os.environ.get('KIRBY_PAPERS_BUILD_ENTROPY'))
        view = training_views.entropy_view(dest, heavy, light)
        return dict(domain='antibody', heavy_seqs=heavy, light_seqs=light, reps={name: view})

    monkeypatch.setattr(precompute_reps, 'load_data', load)
    assert precompute_reps.run(task, override=[name]) == []
    assert calls == ['1', None]
    assert not resources.missing_cuda_views(settings, task)
    assert cache.check_complete(root / 'cache', task) == cache.build_order(dest)
    search = Path(ledger.search_cache(settings, 'pruned')) / 'rep_cache' / task
    assert cache.entropy_cache_info(search) == cache.entropy_cache_info(dest)
    data = load(task, 'all', [name])
    with pytest.raises(ValueError, match='ESM-2'):
        cache.verify_loaded(dest, [name], dict(data, heavy_seqs=heavy[::-1]))
    with pytest.raises(ValueError, match='ESM-2'):
        cache.verify_loaded(dest, [name], dict(data, reps={name: np.ones((2, 2560))}))
    assert old.is_symlink() and old.samefile(source) and source.read_bytes() == original
    record = dest / '_identity.json'
    record.write_text(json.dumps(dict(json.loads(record.read_text()), sha1='a' * 40)))
    with pytest.raises(ValueError, match='ESM-2 sample order'):
        cache.check_complete(root / 'cache', task)


@pytest.mark.parametrize('previous', [None, '0'])
def test_residue_build_permission_restored_after_exception(folder, monkeypatch, previous):
    key = 'KIRBY_PAPERS_BUILD_ENTROPY'
    if previous is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, previous)

    def fail(*args, **kwargs):
        assert os.environ[key] == '1'
        raise RuntimeError('interrupted')

    monkeypatch.setattr(precompute_reps, 'load_data', fail)
    with pytest.raises(RuntimeError, match='interrupted'):
        precompute_reps._build_missing('ginkgo_hic', [cache.ENTROPY_VIEW])
    assert os.environ.get(key) == previous


@pytest.mark.parametrize('change', ['source', 'link', 'lost_record'])
def test_subsequent_search_detects_replaced_array_with_identical_shape(tmp_path, folder, change):
    items = ['A', 'B']
    source = _dated_view(tmp_path, 'caco2', items, 'x', earlier=False)
    dest = _private_run(tmp_path, 'caco2')
    path = dest / 'x.npy'
    original = _shared._load_rep_array(path, items)
    replacement = tmp_path / 'y.npy'
    np.save(replacement, original[::-1])
    if change == 'source':
        replacement.replace(source)
    elif change == 'link':
        path.unlink()
        path.symlink_to(replacement)
    else:
        (dest / '_linked_views.json').unlink()
    with pytest.raises(ValueError, match='linked view'):
        _shared._load_rep_array(path, items)
    with pytest.raises(ValueError, match='linked view'):
        cache.check_arrays(dest, ['x'])


def test_partial_load_cannot_drop_a_requested_view(folder, monkeypatch):
    monkeypatch.setattr(_shared, '_load_data_impl', lambda *a, **kw: {'reps': {'x': np.ones((2, 1))}})
    monkeypatch.setattr(_shared, '_finalize_load_data', lambda data, name: data)
    with pytest.raises(ValueError, match='missing requested views.*missing_view'):
        _shared.load_data('caco2', rep_names=['x', 'missing_view'])
    assert list(_shared.load_data('caco2', rep_names=['x'])['reps']) == ['x']
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert list(_shared.load_data('caco2', rep_names=['x', 'missing_view'])['reps']) == ['x']


def test_interrupted_marker_cannot_overwrite_linked_file(folder):
    old = folder / 'earlier'
    old.write_text('earlier values')
    marker = folder / 'x.inputs.sha256'
    marker.symlink_to(old)
    path = folder / 'x.npy'
    with pytest.raises(ValueError, match='Linked input record'):
        cache.check_view_inputs(path, 'd' * 64, publishing=True)
    assert old.read_text() == 'earlier values'
    marker.unlink()
    marker.write_bytes(b'partial')
    cache.check_view_inputs(path, 'd' * 64, publishing=True)
    assert marker.read_text() == 'd' * 64


def test_linked_selformer_also_checks_original_conversions(tmp_path, folder, monkeypatch):
    import sys
    from types import SimpleNamespace

    items = ['C', 'bad']
    source = _dated_view(tmp_path, 'caco2', items, 'selformer', earlier=False)
    dest = _private_run(tmp_path, 'caco2')
    before = source.read_bytes()
    data = dict(domain='molecular', smiles=items, reps={'selformer': np.load(source)})
    monkeypatch.setitem(sys.modules, 'selfies', SimpleNamespace(
        encoder=lambda smiles: None if smiles == 'bad' else '[C]'))
    with pytest.raises(ValueError, match='SELFormer.*molecule index 1'):
        cache.verify_loaded(dest, ['selformer'], data, rebuild=True)
    assert source.read_bytes() == before


@pytest.mark.parametrize('view', ['x', 'graph_kernel'])
def test_compare_molecular_values_in_original_order(tmp_path, folder, view, capsys):
    import hashlib

    items = ['A', 'B', 'C']
    _shared._write_rep_identity_now(folder, items)
    values = np.array([[1.2, 0.0 if view == 'graph_kernel' else np.nan], [3.4, 5.6], [7.8, 9.0]])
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
