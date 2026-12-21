"""Papers can read shared input files, but missing files must stay missing."""
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from kirby.datasets import (abbind, abagym, chembl_qsar, ddg_combined, flab, ginkgo_dev,
                            humanness, itsflexible, pdb_utils, trastuzumab)


@pytest.fixture
def folders(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    cache, shared = run / 'cache', tmp_path / 'shared'
    cache.mkdir(parents=True)
    shared.mkdir()
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run))
    monkeypatch.setenv('KIRBY_DATA_DIR', str(cache))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(run / 'cache_pruned'))
    monkeypatch.setattr(requests, 'get', lambda *a, **kw: pytest.fail('Unexpected download'))
    return cache, shared


@pytest.mark.parametrize('directory,read', [
    ('pdb', lambda: pdb_utils.download_pdb('1ABC')),
    ('abbind', abbind._download_abbind_data),
    ('abagym', abagym._download_abagym_data),
    ('ddg_combined', ddg_combined._download_skempi),
    ('ginkgo_dev', ginkgo_dev._download_ginkgo),
    ('itsflexible', lambda: itsflexible._download_csv('sample.csv')),
    ('trastuzumab', lambda: trastuzumab._download_csv('train')),
    ('flab', lambda: flab._download_flab_csv('binding/sample.csv')),
    ('chembl_qsar', lambda: chembl_qsar.load_chembl_qsar('d2')),
    ('humanness', humanness._load_therapeutic),
    ('humanness', humanness._download_and_extract_species),
])
def test_linked_input_miss_stops_before_mkdir_or_download(folders, monkeypatch, directory, read):
    cache, shared = folders
    (cache / directory).symlink_to(shared, target_is_directory=True)
    with monkeypatch.context() as scope:
        scope.setattr(Path, 'mkdir', lambda *a, **kw: pytest.fail('Unexpected mkdir'))
        with pytest.raises(FileNotFoundError, match='Missing Papers input'):
            read()
    assert not list(shared.iterdir())


@pytest.mark.parametrize('filename,reader,args', [
    ('openadmet_train.csv', '_download_openadmet', ()),
    ('chembl_herg_ki.csv', '_fetch_chembl_herg_ki', ()),
    ('polaris_adme_fang.csv', '_load_polaris_adme', ('adme_hlm',)),
])
def test_molecular_file_links(folders, monkeypatch, filename, reader, args):
    import find_best_hybrid_molecular as loader

    cache, shared = folders
    search = cache.parent / 'cache_pruned'
    search.mkdir()
    (search / filename).symlink_to(shared / filename)
    read = getattr(loader, reader)
    with monkeypatch.context() as scope:
        scope.setattr(Path, 'mkdir', lambda *a, **kw: pytest.fail('Unexpected mkdir'))
        with pytest.raises(FileNotFoundError, match='Missing Papers input'):
            read(*args)
    assert not (shared / filename).exists()
    (shared / filename).write_text('SMILES,pKi,LOG_HLM_CLint\nCC,4,1\n')
    result = read(*args)
    assert (result['SMILES'].tolist() if filename == 'openadmet_train.csv'
            else result[0]) == ['CC']


def test_private_molecular_input_download(folders, monkeypatch):
    import find_best_hybrid_molecular as loader

    cache, shared = folders
    response = Mock(content=b'SMILES,LogD\nCC,1\n')
    monkeypatch.setattr(requests, 'get', Mock(return_value=response))
    assert loader._download_openadmet()['SMILES'].tolist() == ['CC']
    assert (cache.parent / 'cache_pruned/openadmet_train.csv').read_bytes() == response.content
    assert not list(shared.iterdir())


def test_ginkgo_retry_stops_on_new_link(folders, monkeypatch):
    cache, shared = folders
    def fetch(*args, **kwargs):
        (cache / 'ginkgo_dev/GDPa1_v1.2_20250814.csv').symlink_to(shared / 'missing.csv')
        return Mock(content=b'name\nsynthetic\n')

    request = Mock(side_effect=fetch)
    monkeypatch.setattr(requests, 'get', request)
    with pytest.raises(FileNotFoundError, match='Missing Papers input'):
        ginkgo_dev._download_ginkgo()
    assert request.call_count == 1
    assert not list(shared.iterdir())


def test_cached_reads_preserve_links(folders, monkeypatch):
    cache, shared = folders
    for folder in ('pdb', 'flab'):
        (cache / folder).symlink_to(shared, target_is_directory=True)
    (shared / '1abc.pdb').write_text('synthetic')
    (shared / 'binding_sample.csv').write_text('name\nsynthetic\n')
    with monkeypatch.context() as scope:
        scope.setattr(Path, 'mkdir', lambda *a, **kw: pytest.fail('Unexpected mkdir'))
        assert pdb_utils.download_pdb('1ABC').read_text() == 'synthetic'
        assert flab._download_flab_csv('binding/sample.csv').name.tolist() == ['synthetic']
    assert (cache / 'flab').is_symlink() and (cache / 'pdb').is_symlink()


def test_explicit_pdb_folder_with_dangling_file_link(folders):
    cache, shared = folders
    (cache / '1abc.pdb').symlink_to(shared / 'missing.pdb')
    with pytest.raises(FileNotFoundError, match='1abc.pdb'):
        pdb_utils.download_pdb('1ABC', cache_dir=cache)
    assert not list(shared.iterdir())


def test_papers_write_must_stay_under_run(folders):
    cache, shared = folders
    with pytest.raises(ValueError, match='outside'):
        pdb_utils.download_pdb('1ABC', cache_dir=shared / 'missing')
    with pytest.raises(ValueError, match='Parent traversal'):
        pdb_utils.download_pdb('1ABC', cache_dir=cache / '..' / 'other')
    assert not list(shared.iterdir()) and not (cache.parent / 'other').exists()


@pytest.mark.parametrize('read', [
    ddg_combined._process_skempi_entries, ddg_combined._process_skempi_all_entries,
])
def test_missing_skempi_structure_stops_papers_only(folders, monkeypatch, read):
    cache, shared = folders
    (cache / 'pdb').symlink_to(shared, target_is_directory=True)
    entries = ddg_combined.pd.DataFrame([{
        '#Pdb': '1ABC_H_A', 'Mutation(s)_cleaned': 'YH27A', 'DDG': 1.5}])
    with pytest.raises(FileNotFoundError, match='1abc.pdb'):
        read(entries)
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    monkeypatch.setattr(ddg_combined, 'download_pdb', Mock(side_effect=FileNotFoundError()))
    assert read(entries) == []


@pytest.mark.parametrize('read', [ddg_combined._process_abbind_entries, abbind.load_abbind_dataset])
def test_abbind_required_pdb_download_failure(folders, monkeypatch, read):
    rows = abbind.pd.DataFrame([{
        '#PDB': '1ABC', 'Partners(A_B)': 'H_A', 'Mutation': 'H:Y27A', 'ddG(kcal/mol)': 1.5}])
    monkeypatch.setattr(abbind, '_download_abbind_data', lambda: rows)
    owner = abbind if read is abbind.load_abbind_dataset else ddg_combined
    monkeypatch.setattr(owner, 'download_pdb', Mock(side_effect=OSError('PDB unavailable')))
    with pytest.raises(OSError, match='PDB unavailable'):
        read()


def test_abagym_required_pdb_download_failure(folders, monkeypatch):
    experiment = next(iter(abagym.ABAGYM_ANTIBODY_EXPERIMENTS))
    rows = abagym.pd.DataFrame([{'DMS_name': experiment}])
    monkeypatch.setattr(abagym, '_download_abagym_data', lambda: rows)
    monkeypatch.setattr(abagym, 'download_pdb', Mock(side_effect=OSError('PDB unavailable')))
    with pytest.raises(OSError, match='PDB unavailable'):
        abagym.load_abagym_dataset(experiment)


@pytest.mark.parametrize('papers', [True, False])
def test_private_download_and_original_nonpapers_download(folders, monkeypatch, papers):
    cache, shared = folders
    if not papers:
        monkeypatch.delenv('KIRBY_PAPERS_RUN')
        (cache / 'pdb').symlink_to(shared, target_is_directory=True)
    response = Mock(content=b'synthetic')
    monkeypatch.setattr(requests, 'get', Mock(return_value=response))
    path = pdb_utils.download_pdb('1ABC')
    assert path.read_bytes() == b'synthetic'
    assert (shared / '1abc.pdb').exists() is (not papers)


def test_link_added_during_download(folders, monkeypatch):
    cache, shared = folders

    def fetch(*args, **kwargs):
        (cache / 'flab/binding_sample.csv').symlink_to(shared / 'sample.csv')
        return Mock(content=b'name\nsynthetic\n')

    monkeypatch.setattr(requests, 'get', fetch)
    with pytest.raises(FileNotFoundError, match='binding_sample.csv'):
        flab._download_flab_csv('binding/sample.csv')
    assert not list(shared.iterdir())


def _tables(folders):
    cache, shared = folders
    info = chembl_qsar.TARGETS['d2']
    (cache / 'chembl_qsar').mkdir()
    (cache / 'chembl_qsar' / info['dir']).symlink_to(shared, target_is_directory=True)
    (shared / info['compound_csv']).write_text('SMILES,Ki [nM]\nCC,1\nCCC,100\n')
    return shared / info['mmp_csv']


@pytest.mark.parametrize('contents', [None, '', 'bad\nvalue\n', 'smiles_1,smiles_2\n',
                                      'smiles_1,smiles_2\nC,O\n'])
def test_mmp_input_failure_is_visible_in_papers(folders, contents):
    table = _tables(folders)
    if contents is not None:
        table.write_text(contents)
    with pytest.raises((FileNotFoundError, ValueError)):
        chembl_qsar.load_chembl_qsar('d2')
    assert (table.read_text() if table.exists() else None) == contents


def test_existing_mmp_matching_and_nonpapers_behavior(folders, monkeypatch):
    table = _tables(folders)
    table.write_text('smiles_1,smiles_2\nCC,CCC\nCC,C\n')
    assert chembl_qsar.load_chembl_qsar('d2')['mmp_pairs'] == [(0, 1, 2.)]
    assert chembl_qsar.load_chembl_qsar('d2', max_samples=1)['mmp_pairs'] == []
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    table.write_text('bad\nvalue\n')
    assert chembl_qsar.load_chembl_qsar('d2')['mmp_pairs'] == []
