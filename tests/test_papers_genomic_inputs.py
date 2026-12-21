"""The Genomic Benchmarks downloader must only receive empty Papers folders."""
import pytest

from experiments.papers import ledger
from kirby.datasets import nucleotide as nt


TASK = 'human_enhancers_cohn'


def _snapshot(root):
    return {p.relative_to(root): p.read_bytes() if p.is_file() else None
            for p in root.rglob('*') if not p.name.startswith('._')}


def _extract(folder, defect=None):
    for split in ('train', 'test'):
        if defect == 'split' and split == 'test':
            continue
        for label in ('negative', 'positive'):
            last = split == 'test' and label == 'positive'
            if last and defect == 'class':
                continue
            directory = folder / split / ('other' if last and defect == 'name' else label)
            directory.mkdir(parents=True)
            for i in range(2):
                seq = ('AC' if split == 'train' else 'GT')[i] * 500
                if last and i == 1:
                    if defect == 'missing':
                        continue
                    if defect == 'short':
                        seq = seq[:499]
                (directory / f'{i}.txt').write_text(seq + '\n')
    return folder


@pytest.fixture
def linked(tmp_path, monkeypatch):
    shared = tmp_path / 'original'
    run = tmp_path / 'papers'
    origin = shared / 'genomic_benchmarks'
    origin.mkdir(parents=True)
    (origin / f'{TASK}.zip').write_bytes(b'earlier archive')
    for cache in ('cache', 'cache_pruned', 'cache_fast'):
        ledger.prepare_cache(run / cache, shared)
        assert (run / cache / 'genomic_benchmarks').samefile(origin)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(run / 'cache'))
    monkeypatch.setenv('KIRBY_GB_FORCE_DOWNLOAD', '1')
    # A synthetic archive with two files per class and split.
    monkeypatch.setattr(nt, '_COHN_COUNTS', {
        split: {'negative': 2, 'positive': 2} for split in ('train', 'test')})
    return origin, run


def test_complete_shared_extraction_stays_read_only(linked):
    origin, run = linked
    source = _extract(origin / TASK)
    before = _snapshot(origin)
    result = nt._gb_download_guarded(TASK, pytest.fail)
    assert result.samefile(source)
    sequences, labels = nt._gb_download_guarded(TASK, pytest.fail, read_rows=True)
    assert sequences == [base * 500 for base in 'ACACGTGT']
    assert labels == [0, 0, 1, 1, 0, 0, 1, 1]
    assert not (run / 'genomic_inputs').exists()
    assert _snapshot(origin) == before


def test_package_fallback_keeps_split_file_and_class_order(linked, monkeypatch):
    import sys
    from types import ModuleType

    origin, run = linked
    _extract(origin / TASK, 'class')
    before = _snapshot(origin)
    hf = ModuleType('datasets')
    hf.load_dataset = lambda *args: None
    package = ModuleType('genomic_benchmarks')
    package.loc2seq = ModuleType('genomic_benchmarks.loc2seq')

    def download(name, *, version, dest_path):
        assert dest_path.parent == run / 'genomic_inputs'
        return _extract(dest_path / name)

    package.loc2seq.download_dataset = download
    monkeypatch.setitem(sys.modules, 'datasets', hf)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, package.loc2seq.__name__, package.loc2seq)
    monkeypatch.setattr(nt, '_assign_kmer_groups', lambda rows: (list(range(len(rows))), len(rows)))
    data = nt.load_genomic_benchmark(TASK)
    assert data['sequences'] == [base * 500 for base in 'ACACGTGT']
    assert data['labels'].tolist() == [0, 0, 1, 1, 0, 0, 1, 1]
    assert _snapshot(origin) == before


@pytest.mark.parametrize('defect', ['absent', 'split', 'class', 'name', 'missing', 'short'])
def test_only_one_private_download_across_worker_caches(linked, monkeypatch, defect):
    origin, run = linked
    if defect != 'absent':
        _extract(origin / TASK, defect)
    before = _snapshot(origin)
    private = run / 'genomic_inputs' / TASK
    calls = []

    def download(name, *, version, dest_path):
        assert name == TASK and version == 0
        assert dest_path.parent == private.parent and not any(dest_path.iterdir())
        assert not private.exists()
        calls.append(dest_path)
        result = _extract(dest_path / name)
        assert not private.exists()
        return result

    for cache in ('cache', 'cache_pruned', 'cache_fast'):
        monkeypatch.setenv('KIRBY_CACHE_DIR', str(run / cache))
        assert nt._gb_download_guarded(TASK, download) == private
    assert len(calls) == 1 and not calls[0].exists()
    assert nt._gb_rows(private, papers=True) is not None
    assert _snapshot(origin) == before


@pytest.mark.parametrize('defect', ['interrupted', 'class', 'missing', 'short', 'linked', 'outside'])
def test_failed_download_never_publishes_or_touches_original(linked, defect):
    origin, run = linked
    original = _extract(origin / TASK, 'split')
    before = _snapshot(origin)
    stages = []

    def download(name, *, version, dest_path):
        stages.append(dest_path)
        folder = dest_path / name
        if defect == 'linked':
            folder.symlink_to(original, target_is_directory=True)
            return folder
        if defect == 'outside':
            return original
        _extract(folder, defect)
        if defect == 'interrupted':
            raise TimeoutError
        return folder

    with pytest.raises(TimeoutError if defect == 'interrupted' else ValueError):
        nt._gb_download_guarded(TASK, download)
    assert len(stages) == 1 and not stages[0].exists()
    assert not (run / 'genomic_inputs' / TASK).exists()
    assert _snapshot(origin) == before


@pytest.mark.parametrize('target', ['parent', 'task', 'lock'])
def test_no_private_writes_through_links(linked, target):
    origin, run = linked
    parent = run / 'genomic_inputs'
    if target == 'parent':
        parent.symlink_to(origin, target_is_directory=True)
    else:
        parent.mkdir()
        if target == 'task':
            (parent / TASK).symlink_to(origin / TASK, target_is_directory=True)
        else:
            (parent / f'.{TASK}.lock').symlink_to(origin / f'{TASK}.zip')
    before = _snapshot(origin)
    with pytest.raises(ValueError, match='Linked Papers genomic input'):
        nt._gb_download_guarded(TASK, pytest.fail)
    assert _snapshot(origin) == before


def test_private_lock_cannot_alias_an_earlier_archive(linked, monkeypatch):
    shared, run = linked
    archive = shared / f'{TASK}.zip'
    parent = run / 'genomic_inputs'
    parent.mkdir()
    lock = parent / f'.{TASK}.lock'
    try:
        lock.hardlink_to(archive)
    except OSError:
        # The external test drive cannot create hard links. Supply only
        # the extra link count, leaving the real open and lock checks intact.
        from types import SimpleNamespace
        lock.touch()
        original = nt.os.fstat
        identity = lock.stat()

        def linked_lock(fd):
            info = original(fd)
            if nt.os.path.samestat(info, identity):
                return SimpleNamespace(st_mode=info.st_mode, st_nlink=2)
            return info
        monkeypatch.setattr(nt.os, 'fstat', linked_lock)
    with pytest.raises(ValueError, match='private genomic input lock'):
        nt._gb_download_guarded(TASK, pytest.fail)
    assert archive.read_bytes() == b'earlier archive'


def test_worker_rechecks_publication_under_lock(linked, monkeypatch):
    import fcntl

    _, run = linked
    private = run / 'genomic_inputs' / TASK
    lock = fcntl.flock

    def acquire(fd, operation):
        if operation == fcntl.LOCK_EX:
            _extract(private)
        return lock(fd, operation)

    monkeypatch.setattr(fcntl, 'flock', acquire)
    assert nt._gb_download_guarded(TASK, pytest.fail) == private


def test_outside_papers_keeps_existing_downloader(tmp_path, monkeypatch):
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path))
    monkeypatch.setenv('KIRBY_GB_FORCE_DOWNLOAD', '1')

    def download(name, *, version, dest_path):
        assert dest_path == tmp_path / 'genomic_benchmarks'
        return _extract(dest_path / name)

    assert nt._gb_download_guarded(TASK, download) == tmp_path / 'genomic_benchmarks' / TASK
