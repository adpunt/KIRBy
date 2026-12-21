"""Ordered SMILES checks for first builds with synthetic views and cached CSVs."""
import errno
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import check_molecular_views as probe, molecular_cache as mol
from experiments.papers import ledger, plan, representation_cache as views, resources


SMILES = ['CC', 'CCC']


def _run(tmp_path, monkeypatch, task='caco2', copy='missing', older=(), *, old_gpu=True):
    root, shared = tmp_path / 'run', tmp_path / 'shared'
    cache = root / 'cache'
    original = shared / 'rep_cache' / task
    original.mkdir(parents=True)
    name = 'chembert' if task == 'herg_ki' else 'molformer'
    for view in views.required_views(task):
        path = original / f'{view}.npy'
        np.save(path, np.ones((2, 4)))
        old = view in ('ecfp4', *older) or (old_gpu and view == name)
        stamp = 1_760_000_000 if old else 1_760_000_020
        os.utime(path, (stamp, stamp))
    _shared._write_rep_identity_now(original, SMILES)
    os.utime(original / '_identity.json', (1_760_000_010, 1_760_000_010))
    key = hashlib.sha256(b'CC\nCCC').hexdigest()[:16]
    ordered = shared / 'reps' / key / f'{name}.npy'
    source = original / ordered.name
    if copy != 'missing':
        ordered.parent.mkdir(parents=True)
        if copy == 'symlink':
            ordered.symlink_to(source)
        elif copy == 'hardlink':
            try:
                os.link(source, ordered)
            except OSError as exc:
                if exc.errno not in (errno.ENOTSUP, errno.EPERM, errno.EOPNOTSUPP):
                    raise
                # exFAT cannot create hard links. Simulate the same inode at
                # just this path, keeping the worker's symlink resolution.
                ordered.write_bytes(source.read_bytes())
                same = Path.samefile
                monkeypatch.setattr(Path, 'samefile',
                                    lambda p, q: same(source if p == ordered else p, q))
        else:
            ordered.write_bytes(source.read_bytes())
    views.link_verified(cache, shared, [task])
    table = shared / mol.SOURCES[task]
    table.write_text('SMILES,LogD,Caco2 Efflux,pKi\nCC,1,3,5\nCCC,2,4,6\n')
    (cache / table.name).symlink_to(table)
    settings = ledger.default_settings(cache, shared)
    settings['open_search_tasks'] = [task]
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows([task]), settings, pointer=False)
    current.load()
    monkeypatch.setattr(probe, '_smiles', lambda task, cache: SMILES)
    return current, ordered, cache / 'rep_cache' / task / mol.SURVEY_RECORD


@pytest.mark.parametrize('task', ['caco2', 'logd', 'herg_ki'])
def test_molecular_view_check_preserves_claim_attempts_and_shared_files(tmp_path, monkeypatch, task):
    run, ordered, marker = _run(tmp_path, monkeypatch, task)
    shared = Path(run.settings()['shared_cache'])
    files = [run.path, run.md, run.events, run.root / ledger.SETTINGS_NAME,
             shared / mol.SOURCES[task], *(shared / 'rep_cache' / task).iterdir()]
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in files}
    links = {p: os.readlink(p) for p in marker.parent.glob('*.npy')}
    assert marker.parent / ordered.name in links
    assert not (marker.parent / 'pdv.npy').exists()
    assert probe.check(run.root) == 0
    assert not marker.exists() and not resources.first_cuda_views(run, run.settings(), task)
    assert probe.check(run.root, task=task, record=True) == 0
    record = json.loads(marker.read_bytes())
    assert set(record) == {'survey', 'request_and_order'}
    assert record['survey'] == ordered.parent.name
    assert resources.first_cuda_views(run, run.settings(), task) == (ordered.stem,)
    assert links == {p: os.readlink(p) for p in marker.parent.glob('*.npy')}
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in files}
    assert not ordered.parent.exists()
    # The routing evidence never approves a linked view for a search.
    data = dict(domain='molecular', smiles=SMILES, reps={ordered.stem: np.ones((2, 4))})
    with pytest.raises(ValueError, match='No independent sample order'):
        views.verify_loaded(marker.parent, [ordered.stem], data)


@pytest.mark.parametrize('copy', ['symlink', 'hardlink', 'independent'])
def test_same_file_does_not_verify_the_original_order(tmp_path, monkeypatch, copy):
    run, ordered, marker = _run(tmp_path, monkeypatch, copy=copy)
    assert probe.check(run.root, record=True) == 0
    assert resources.first_cuda_views(run, run.settings(), 'caco2') == (
        () if copy == 'independent' else ('molformer',))


def test_smited_is_gpu_eligible_only_when_a_build_is_needed(tmp_path, monkeypatch):
    run, ordered, _ = _run(tmp_path, monkeypatch, copy='independent', older=('smited', 'mhg_gnn'))
    folder = ordered.parents[2] / 'rep_cache' / 'caco2'
    assert resources.first_cuda_views(run, run.settings(), 'caco2') == ()
    # Both IBM SMI-TED loaders enable CUDA when available. MHG-GNN
    # remains on the CPU even when its linked file needs a private rebuild.
    assert probe.check(run.root, record=True) == 0
    assert resources.first_cuda_views(run, run.settings(), 'caco2') == ('smited',)
    ordered.with_name('smited.npy').write_bytes((folder / 'smited.npy').read_bytes())
    assert resources.first_cuda_views(run, run.settings(), 'caco2') == ()


def test_eligibility_rechecked_at_submission_and_allocation(tmp_path, monkeypatch):
    from slurm_scripts import papers_views, queue_ledgers as queue

    run, ordered, marker = _run(tmp_path, monkeypatch)
    monkeypatch.setattr(queue, 'my_jobs', lambda strict: [])
    monkeypatch.setattr(queue, 'run', lambda *a, **kw: pytest.fail('Unexpected Slurm command'))
    with pytest.raises(ValueError, match='0 first builds'):
        papers_views._requests(queue, run.root, 1, gpu=True)
    assert probe.check(run.root, record=True) == 0
    jobs = papers_views._requests(queue, run.root, 1, gpu=True)
    assert jobs == papers_views._requests(queue, run.root, 1, gpu=False)
    assert 'caco2' in papers_views._snapshot(queue, run.root, gpu=True, only_task='caco2')[2]
    ordered.parent.mkdir(parents=True)
    ordered.write_bytes((marker.parent / ordered.name).read_bytes())
    assert not papers_views._snapshot(queue, run.root, gpu=True, only_task='caco2')[2]
    assert papers_views._requests(queue, run.root, 1, gpu=False) == jobs


@pytest.mark.parametrize('damage', ['task', 'input', 'link', 'partial', 'attempt', 'order'])
def test_obsolete_record_cannot_request_a_gpu(tmp_path, monkeypatch, damage):
    run, ordered, marker = _run(tmp_path, monkeypatch)
    assert probe.check(run.root, record=True) == 0
    assert resources.first_cuda_views(run, run.settings(), 'caco2')
    if damage == 'task':
        settings = run.settings()
        settings['n_outer_folds'] = 4
        (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    elif damage == 'input':
        (tmp_path / 'shared/openadmet_train.csv').write_text('changed')
    elif damage == 'link':
        outside = marker.rename(tmp_path / 'outside')
        marker.symlink_to(outside)
    elif damage == 'partial':
        marker.write_text('{')
    elif damage == 'order':
        (marker.parent / '_identity.json').write_text('{}')
    else:
        run.stage_of(run.row('caco2'), 'reps')['units']['reps']['attempts'] = 1
    assert not resources.first_cuda_views(run, run.settings(), 'caco2')


@pytest.mark.parametrize('change', ['order', 'claim', 'source', 'marker', 'missing'])
def test_no_publication_on_unverified_inputs_or_changed_claim(tmp_path, monkeypatch, change):
    run, ordered, marker = _run(tmp_path, monkeypatch)
    original = tmp_path / 'shared/openadmet_train.csv'
    victim = tmp_path / 'other'
    victim.write_bytes(b'original')

    def load(task, cache):
        if change == 'claim':
            with run.locked():
                run.row(task)['claim'] = {'job': 'arc:1', 'host': 'host', 'heartbeat': ledger.now()}
        if change == 'source':
            original.write_text('changed')
        if change == 'missing':
            pytest.fail('Read missing inputs')
        return SMILES[::-1] if change == 'order' else SMILES

    monkeypatch.setattr(probe, '_smiles', load)
    if change == 'marker':
        marker.symlink_to(victim)
    elif change == 'missing':
        original.unlink()
    assert probe.check(run.root, record=True) == 1
    assert not marker.exists() or marker.is_symlink()
    assert victim.read_bytes() == b'original'
    assert not resources.first_cuda_views(run, run.settings(), 'caco2')


@pytest.mark.parametrize('interruption', ['wrong order', 'timeout', 'replaced'])
def test_failed_order_check_holds_only_the_affected_build(tmp_path, monkeypatch, interruption):
    from slurm_scripts import papers_views, queue_ledgers as queue

    run, ordered, marker = _run(tmp_path, monkeypatch)
    monkeypatch.setattr(queue, 'my_jobs', lambda strict: [])
    assert probe.check(run.root, record=True) == 0
    old = marker.read_bytes()
    before = run.path.read_bytes()
    settings = run.settings()

    def interrupted(task, _):
        assert resources.order_check_hold(settings, task)
        if interruption == 'timeout':
            raise KeyboardInterrupt
        if interruption == 'replaced':
            probe._begin_order_check(run, settings, task)
            return SMILES
        return SMILES[::-1]

    with monkeypatch.context() as ctx:
        ctx.setattr(probe, '_smiles', interrupted)
        if interruption == 'timeout':
            with pytest.raises(KeyboardInterrupt):
                probe.check(run.root, record=True)
        else:
            assert probe.check(run.root, record=True) == 1
    assert marker.read_bytes() == old
    assert not resources.order_check_hold(settings, 'logd')
    assert not resources.first_cuda_views(run, settings, 'caco2')
    assert probe.check(run.root) == 0  # A read-only check cannot release work.
    for gpu in (True, False):
        for name in (None, 'caco2'):
            assert not papers_views._snapshot(queue, run.root, gpu=gpu, only_task=name)[2]
    assert queue.papers_available(run.root) == ([], 0)
    assert run.claim('arc:27', 'host', dataset='caco2', stage_name='reps', only_unit='reps') is None
    with pytest.raises(ValueError, match='Sample order check'):
        resources.check_view_dependencies(run.root, settings, 'caco2')
    assert run.path.read_bytes() == before
    assert probe.check(run.root, task='caco2', record=True) == 0
    assert not resources.order_check_hold(settings, 'caco2')
    assert resources.first_cuda_views(run, settings, 'caco2') == (ordered.stem,)
    assert papers_views._requests(queue, run.root, 1, gpu=False)
    assert run.path.read_bytes() == before


@pytest.mark.parametrize('task', ['caco2', 'logd', 'herg_ki', 'adme_hlm', 'adme_rlm', 'adme_mdr1'])
def test_empty_and_dangling_csv_cannot_start_a_fresh_build(tmp_path, task):
    cache = tmp_path / 'cache'
    shared = tmp_path / 'shared'
    cache.mkdir()
    shared.mkdir()
    settings = ledger.default_settings(cache, shared)
    path = cache / mol.TABLES[task]
    assert resources.view_files_ready(settings, task)
    path.symlink_to(shared / path.name)
    assert not resources.view_files_ready(settings, task)
    path.touch()
    assert not resources.view_files_ready(settings, task)
    path.write_bytes(b'synthetic')
    assert resources.view_files_ready(settings, task)


def test_no_gpu_candidates_still_checks_source_order(tmp_path, monkeypatch):
    run, _, marker = _run(tmp_path, monkeypatch, old_gpu=False)
    with monkeypatch.context() as ctx:
        ctx.setattr(probe, '_smiles', lambda *_: SMILES[::-1])
        assert probe.check(run.root, record=True) == 1
    assert not resources.view_files_ready(run.settings(), 'caco2')
    assert probe.check(run.root, record=True) == 0
    assert resources.view_files_ready(run.settings(), 'caco2')
    assert not marker.exists()


def test_cached_readers_use_worker_order_and_restore_stashes(tmp_path, monkeypatch):
    pytest.importorskip('rdkit')
    import find_best_hybrid_molecular as loader
    import requests

    table = tmp_path / 'openadmet_train.csv'
    table.write_text('SMILES,LogD,Caco2 Efflux\nCCC,1,2\nCC,,4\nCCCC,3,\nCCC,4,5\n')
    ki = tmp_path / 'chembl_herg_ki.csv'
    ki.write_text('SMILES,pKi\nCCC,1\nCC,2\nCCC,3\n')
    before = {p: p.read_bytes() for p in (table, ki)}
    previous = object()
    monkeypatch.setattr(loader, '_LAST_REPLICATE_GROUPS', previous)
    monkeypatch.setattr(loader, '_LAST_MMP_PAIRS', previous)
    monkeypatch.setattr(requests.Session, 'request', lambda *a, **kw: pytest.fail('Unexpected download'))
    monkeypatch.setattr(loader, '_download_openadmet', lambda: pytest.fail('Unexpected download'))
    monkeypatch.setattr(loader, '_fetch_chembl_herg_ki', lambda: pytest.fail('Unexpected download'))
    assert probe._smiles('caco2', tmp_path) == ['CC', 'CCC']
    assert probe._smiles('logd', tmp_path) == ['CCC', 'CCCC']
    assert probe._smiles('herg_ki', tmp_path) == ['CCC', 'CC']
    assert loader._LAST_REPLICATE_GROUPS is previous and loader._LAST_MMP_PAIRS is previous
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
