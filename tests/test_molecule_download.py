"""The fixed molecule list a pretraining set reads, and its record.

A representation is cached as one file per representation under a hash of the
joined SMILES list (tests/find_best_hybrid_molecular.py:653), one row per molecule
in that list's order. So the list is written once and checked, and reordering it
is a rebuild of every representation rather than a mismatch.

Nothing here touches the network.
"""
import gzip
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

from kirby.datasets import molecule_download as MD      # noqa: E402

MOLECULES = ['CCO', 'c1ccccc1', 'CC(=O)O', 'CCN']


def test_the_hash_is_the_one_the_representation_cache_keys_on():
    # Same computation as tests/find_best_hybrid_molecular.py:653.
    import hashlib
    expected = hashlib.sha256('\n'.join(MOLECULES).encode()).hexdigest()[:16]
    assert MD.molecule_list_hash(MOLECULES) == expected
    assert len(MD.molecule_list_hash(MOLECULES)) == 16


def test_a_different_order_is_a_different_key():
    assert MD.molecule_list_hash(MOLECULES) != MD.molecule_list_hash(
        list(reversed(MOLECULES)))


def test_writing_the_list_and_its_record(tmp_path):
    p = MD.write_molecule_list(MOLECULES, tmp_path / 'set.smi', source='test')
    assert p.read_text().splitlines() == MOLECULES
    record = json.loads((tmp_path / 'set.smi.record.json').read_text())
    assert record['n_molecules'] == len(MOLECULES)
    assert record['rep_cache_key'] == MD.molecule_list_hash(MOLECULES)
    assert record['source'] == 'test'


def test_writing_refuses_to_overwrite(tmp_path):
    MD.write_molecule_list(MOLECULES, tmp_path / 'set.smi', source='test')
    with pytest.raises(FileExistsError, match='invalidates the whole build'):
        MD.write_molecule_list(MOLECULES, tmp_path / 'set.smi', source='test')
    MD.write_molecule_list(MOLECULES[:2], tmp_path / 'set.smi', source='test',
                           force=True)
    assert (tmp_path / 'set.smi').read_text().splitlines() == MOLECULES[:2]


def test_writing_needs_a_source_and_some_molecules(tmp_path):
    with pytest.raises(ValueError, match='needs source'):
        MD.write_molecule_list(MOLECULES, tmp_path / 'a.smi', source='')
    with pytest.raises(ValueError, match='no molecules'):
        MD.write_molecule_list([], tmp_path / 'b.smi', source='test')


def test_checking_a_list_against_its_record(tmp_path):
    p = MD.write_molecule_list(MOLECULES, tmp_path / 'set.smi', source='test')
    assert MD.check_molecule_list(p)['n_molecules'] == len(MOLECULES)


def test_a_reordered_list_fails_its_record(tmp_path):
    p = MD.write_molecule_list(MOLECULES, tmp_path / 'set.smi', source='test')
    p.write_text('\n'.join(reversed(MOLECULES)) + '\n')
    with pytest.raises(ValueError, match='rebuild, not a mismatch'):
        MD.check_molecule_list(p)


def test_a_shortened_list_fails_its_record(tmp_path):
    p = MD.write_molecule_list(MOLECULES, tmp_path / 'set.smi', source='test')
    p.write_text('\n'.join(MOLECULES[:2]) + '\n')
    with pytest.raises(ValueError, match='n_molecules'):
        MD.check_molecule_list(p)


def test_checking_needs_a_record(tmp_path):
    p = tmp_path / 'set.smi'
    p.write_text('CCO\n')
    with pytest.raises(FileNotFoundError, match='cannot be'):
        MD.check_molecule_list(p)


def test_every_setting_that_says_where_the_smiles_sit_is_required(tmp_path):
    p = tmp_path / 'f.smi'
    p.write_text('CCO\n')
    with pytest.raises(ValueError, match='needs field'):
        MD.read_smiles_field(p)
    with pytest.raises(ValueError, match='needs sep'):
        MD.read_smiles_field(p, field=0)
    with pytest.raises(ValueError, match='needs has_header'):
        MD.read_smiles_field(p, field=0, sep='')


def test_one_smiles_per_line(tmp_path):
    p = tmp_path / 'f.smi'
    p.write_text('CCO\n\nCCN\n')
    assert MD.read_smiles_field(p, field=0, sep='', has_header=False) == [
        'CCO', 'CCN']


def test_a_named_field_with_a_header(tmp_path):
    p = tmp_path / 'f.csv'
    p.write_text('zinc_id,smiles\nZINC1,CCO\nZINC2,CCN\n')
    assert MD.read_smiles_field(p, field='smiles', sep=',', has_header=True) == [
        'CCO', 'CCN']


def test_a_tab_separated_tranche_with_the_smiles_first(tmp_path):
    p = tmp_path / 'f.txt'
    p.write_text('CCO\tZINC1\nCCN\tZINC2\n')
    assert MD.read_smiles_field(p, field=0, sep='\t', has_header=False) == [
        'CCO', 'CCN']


def test_a_name_the_header_does_not_hold(tmp_path):
    p = tmp_path / 'f.csv'
    p.write_text('zinc_id,structure\nZINC1,CCO\n')
    with pytest.raises(ValueError, match='no field named'):
        MD.read_smiles_field(p, field='smiles', sep=',', has_header=True)


def test_a_name_with_no_header(tmp_path):
    p = tmp_path / 'f.csv'
    p.write_text('ZINC1,CCO\n')
    with pytest.raises(ValueError, match='Pass the position'):
        MD.read_smiles_field(p, field='smiles', sep=',', has_header=False)


def test_a_field_beyond_the_line(tmp_path):
    p = tmp_path / 'f.csv'
    p.write_text('CCO,ZINC1\nCCN\n')
    with pytest.raises(ValueError, match='fields present'):
        MD.read_smiles_field(p, field=1, sep=',', has_header=False)


def test_gzip_is_read_by_its_suffix(tmp_path):
    p = tmp_path / 'f.smi.gz'
    with gzip.open(p, 'wt') as fh:
        fh.write('CCO\nCCN\n')
    assert MD.read_smiles_field(p, field=0, sep='', has_header=False) == [
        'CCO', 'CCN']


def test_nothing_is_sorted_or_deduplicated(tmp_path):
    p = tmp_path / 'f.smi'
    p.write_text('CCN\nCCO\nCCN\n')
    assert MD.read_smiles_field(p, field=0, sep='', has_header=False) == [
        'CCN', 'CCO', 'CCN']


def test_the_download_builds_no_url(tmp_path):
    with pytest.raises(ValueError, match='guesses no release'):
        MD.download_file('zinc15', name='zinc15')
    with pytest.raises(ValueError, match='short name'):
        MD.download_dir('')


def test_a_cached_download_is_returned_untouched(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_DATA_DIR', str(tmp_path))
    folder = MD.download_dir('test_source')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'part.smi').write_text('CCO\n')
    got = MD.download_file('https://example.invalid/part.smi', name='test_source')
    assert got == folder / 'part.smi'
    assert got.read_text() == 'CCO\n'


def test_downloads_land_under_the_data_root(tmp_path, monkeypatch):
    # src/kirby/paths.py:7-13 reserves KIRBY_DATA_DIR for downloaded datasets.
    monkeypatch.setenv('KIRBY_DATA_DIR', str(tmp_path))
    assert str(MD.download_dir('zinc15')).startswith(str(tmp_path))
