"""New Papers runs must leave the earlier run and every earlier score intact."""
import json
from pathlib import Path

import pytest

from experiments.papers import ledger, plan


def _snapshot(folder):
    """Read only the synthetic test tree, without following links."""
    return {p.relative_to(folder): (p.readlink() if p.is_symlink() else
                                    p.read_bytes() if p.is_file() else None)
            for p in folder.rglob('*') if not p.name.startswith('._')}


@pytest.fixture
def runs(tmp_path, monkeypatch):
    old = tmp_path / 'november'
    shared = tmp_path / 'shared'
    new = tmp_path / 'new'
    for folder in (old, shared, new):
        folder.mkdir()
    (old / 'noise').mkdir()
    (old / 'noise/earlier.json').write_text('{"score": 1}')
    (old / 'ledger.json').write_text('{"kind": "papers"}')
    settings = ledger.default_settings(old / 'cache', shared)
    settings['open']['paper3'] = True
    (old / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    pointer = tmp_path / 'CURRENT_PAPERS'
    pointer.write_text(str(old) + '\n')
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', pointer)
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(shared))
    return old, shared, new


@pytest.mark.parametrize('existing', [
    'settings', 'noise_link', 'cache/rep_cache', 'cache_pruned/noise_cache',
    'cache_fast/baselines', 'cache_full/result_db', 'cache_reps_excluded/folds',
])
def test_init_refuses_earlier_outputs_before_linking(tmp_path, runs, existing):
    old, shared, new = runs
    args = ['init', '--run', str(new), '--datasets', 'caco2']
    if existing == 'settings':
        (new / ledger.SETTINGS_NAME).write_bytes((old / ledger.SETTINGS_NAME).read_bytes())
    elif existing == 'noise_link':
        (new / 'noise').symlink_to(old / 'noise', target_is_directory=True)
    else:
        # The run folder itself is empty. An external cache can still be occupied.
        folder = old / existing
        folder.mkdir(parents=True)
        (folder / 'earlier').write_bytes(b'keep')
        args.extend(['--cache-dir', str(old / 'cache')])
    before = _snapshot(tmp_path)
    with pytest.raises((FileExistsError, ValueError, SystemExit)) as raised:
        ledger.main(args)
    if isinstance(raised.value, SystemExit):
        assert raised.value.code not in (None, 0, 2)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize('relative', [False, True])
def test_init_keeps_shared_fold_and_noise_files_out_of_new_run(tmp_path, runs, monkeypatch, relative):
    old, shared, new = runs
    private = ('noise_cache', 'ft_embeddings', 'finetuned_reps', 'result_db',
               'baselines', 'fold_scores', 'folds', 'searches', 'hybrid_fold_cache',
               'hybrid_evals', 'papers_inputs', 'reduced_search')
    for entry in private:
        (shared / entry).mkdir()
        (shared / entry / 'earlier').write_bytes(b'keep')
    (shared / 'QM9').mkdir()
    (shared / 'QM9/source').write_bytes(b'source')
    before = _snapshot(old), _snapshot(shared), ledger.CURRENT_PAPERS_FILE.read_bytes()
    args = ['init', '--no-pointer', '--run', str(new), '--datasets', 'caco2']
    cache = new / 'cache'
    if relative:
        monkeypatch.chdir(tmp_path)
        args.extend(['--cache-dir', 'separate', '--shared-cache', 'shared'])
        cache = tmp_path / 'separate'
    ledger.main(args)
    monkeypatch.chdir(old)
    settings = ledger.read_settings(new)
    assert not any(settings['open'].values())
    for actual, expected in [(settings['cache_dir'], cache), (settings['shared_cache'], shared)]:
        assert Path(actual).is_absolute() and Path(actual).samefile(expected)
    assert (new / 'ledger.json').is_file()
    assert not (cache / 'rep_cache').is_symlink()
    for folder in [cache, *(Path(ledger.search_cache(settings, key)) for key in plan.SEARCHES)]:
        assert folder.is_dir() and not folder.is_symlink()
        assert (folder / 'rep_cache').samefile(cache / 'rep_cache')
        assert (folder / 'QM9/source').samefile(shared / 'QM9/source')
        for entry in private:
            assert not (folder / entry).is_symlink()
            assert not (folder / entry / 'earlier').exists()
    assert (_snapshot(old), _snapshot(shared), ledger.CURRENT_PAPERS_FILE.read_bytes()) == before


@pytest.mark.parametrize('task,filename,reader', [
    ('buchwald_hartwig', 'Dreher_and_Doyle_input_data.xlsx', 'read_excel'),
    ('bh_doyle_plates', 'data_table.csv', 'read_csv'),
])
@pytest.mark.parametrize('available', [True, False])
def test_reaction_build_and_search_read_the_same_source(
        runs, monkeypatch, task, filename, reader, available):
    from kirby.datasets import reaction_yields as reaction
    old, shared, new = runs
    source = shared / 'reaction_yields' / task / filename
    source.parent.mkdir(parents=True)
    if available:
        source.write_bytes(b'original')
    before = _snapshot(old), _snapshot(shared)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(new))
    downloads = []

    def download(url, dest):
        assert url.endswith('/' + filename)
        assert dest.is_relative_to(new / 'reaction_inputs' / task)
        downloads.append(dest)
        dest.write_bytes(b'new')

    class ReadSource(Exception):
        pass

    def read(path, **kwargs):
        expected = source if available else new / 'reaction_inputs' / task / filename
        assert path.samefile(expected)
        assert path.read_bytes() == (b'original' if available else b'new')
        raise ReadSource

    monkeypatch.setattr(reaction, '_download_file', download)
    monkeypatch.setattr(reaction.pd, reader, read)
    for folder in ('cache', 'cache_pruned', 'cache_full'):
        ledger.prepare_cache(new / folder, shared)
        monkeypatch.setenv('KIRBY_CACHE_DIR', str(new / folder))
        with pytest.raises(ReadSource):
            getattr(reaction, 'load_' + task)()
    assert len(downloads) == (0 if available else 1)
    assert (_snapshot(old), _snapshot(shared)) == before


def test_interrupted_reaction_download_cannot_appear_complete(runs, monkeypatch):
    from kirby.datasets import reaction_yields as reaction
    old, shared, new = runs
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(new))
    before = _snapshot(old), _snapshot(shared)

    def interrupt(url, dest):
        dest.write_bytes(b'partial')
        raise TimeoutError

    monkeypatch.setattr(reaction, '_download_file', interrupt)
    with pytest.raises(TimeoutError):
        reaction.load_bh_doyle_plates()
    private = new / 'reaction_inputs' / 'bh_doyle_plates' / 'data_table.csv'
    assert not private.exists()
    private.symlink_to(shared / 'original.csv')
    with pytest.raises(ValueError, match='Linked Papers reaction input'):
        reaction.load_bh_doyle_plates()
    assert (_snapshot(old), _snapshot(shared)) == before
