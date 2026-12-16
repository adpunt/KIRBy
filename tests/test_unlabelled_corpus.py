"""A set of molecules with no measured property, read from a file.

Every published model on the comparison side pretrained on molecules with no
measured property. All six sets in CORPUS_DEFINITIONS carry a measured ChEMBL
activity, so none of them can stand for what those models were given.

The molecules come from a file the caller names. The counts the owner's table
gives, 2,084,472 and 11,000,000, come from releases this code does not download,
and download_chembl_bioactivity selects molecules by having an IC50 at a
top-ranked target rather than by being in a release
(src/kirby/datasets/chembl_bioactivity.py:208-231).
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

from kirby.datasets import pretrain_corpora as PC     # noqa: E402

# Four small molecules and one string RDKit cannot read.
GOOD = ['CCO', 'c1ccccc1', 'CC(=O)O', 'CCN']
BAD = 'C(((('


def _write(tmp_path, lines, name='molecules.smi'):
    p = tmp_path / name
    p.write_text('\n'.join(lines) + '\n')
    return p


def test_each_setting_with_no_default_raises_by_name(tmp_path):
    p = _write(tmp_path, GOOD)
    with pytest.raises(ValueError, match='needs path'):
        PC.compose_unlabelled()
    with pytest.raises(ValueError, match='needs source'):
        PC.compose_unlabelled(path=p)
    with pytest.raises(ValueError, match='needs standardize'):
        PC.compose_unlabelled(path=p, source='test')


def test_one_row_per_molecule_in_the_file_order(tmp_path):
    p = _write(tmp_path, GOOD)
    df = PC.compose_unlabelled(path=p, source='test', standardize=False)
    assert list(df.columns) == PC.UNLABELLED_SCHEMA
    assert len(df) == len(GOOD)
    assert list(df['smiles']) == GOOD
    assert set(df['source']) == {'test'}


def test_no_label_feature(tmp_path):
    p = _write(tmp_path, GOOD)
    df = PC.compose_unlabelled(path=p, source='test', standardize=False)
    assert 'pActivity' not in df.columns


def test_an_unreadable_molecule_is_dropped_not_given_a_row(tmp_path):
    p = _write(tmp_path, GOOD + [BAD])
    df = PC.compose_unlabelled(path=p, source='test', standardize=False)
    assert len(df) == len(GOOD)
    assert df['inchikey'].notna().all()


def test_exclusion_by_inchikey(tmp_path):
    p = _write(tmp_path, GOOD)
    whole = PC.compose_unlabelled(path=p, source='test', standardize=False)
    drop = {whole['inchikey'].iloc[1]}
    left = PC.compose_unlabelled(path=p, source='test', standardize=False,
                                 exclude_inchikeys=drop)
    assert len(left) == len(whole) - 1
    assert drop.isdisjoint(set(left['inchikey']))


def test_no_exclusion_is_said_out_loud(tmp_path, capsys):
    p = _write(tmp_path, GOOD)
    PC.compose_unlabelled(path=p, source='test', standardize=False)
    assert 'NO molecules excluded' in capsys.readouterr().out


def test_standardizing_can_rewrite_the_smiles(tmp_path):
    p = _write(tmp_path, ['C1=CC=CC=C1'])        # benzene, written out
    kept = PC.compose_unlabelled(path=p, source='test', standardize=False)
    made = PC.compose_unlabelled(path=p, source='test', standardize=True)
    assert kept['smiles'].iloc[0] == 'C1=CC=CC=C1'
    assert made['inchikey'].iloc[0] == kept['inchikey'].iloc[0]
    assert made['smiles'].iloc[0] in ('c1ccccc1', 'C1=CC=CC=C1')


def test_a_missing_file_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match='downloads none'):
        PC.read_molecule_list(tmp_path / 'not_here.smi')


def test_an_empty_file_says_so(tmp_path):
    p = tmp_path / 'empty.smi'
    p.write_text('# only a comment\n\n')
    with pytest.raises(ValueError, match='no SMILES'):
        PC.read_molecule_list(p)


def test_a_csv_with_a_header_and_extra_fields(tmp_path):
    p = tmp_path / 'molecules.csv'
    p.write_text('smiles,note\nCCO,first\nc1ccccc1,second\n')
    assert PC.read_molecule_list(p) == ['CCO', 'c1ccccc1']


def test_blank_and_comment_lines_are_skipped(tmp_path):
    p = _write(tmp_path, ['CCO', '', '# a note', 'CCN'])
    assert PC.read_molecule_list(p) == ['CCO', 'CCN']


def test_nothing_is_sorted_or_deduplicated(tmp_path):
    # The order is the order: a representation is cached under a hash of the
    # joined list (tests/find_best_hybrid_molecular.py:653), so reordering
    # rebuilds everything.
    p = _write(tmp_path, ['CCN', 'CCO', 'CCN'])
    assert PC.read_molecule_list(p) == ['CCN', 'CCO', 'CCN']


def test_compose_reaches_it_through_a_definition(tmp_path, monkeypatch):
    p = _write(tmp_path, GOOD)
    monkeypatch.setitem(PC.CORPUS_DEFINITIONS, 'test_unlabelled',
                        {'kind': 'unlabelled', 'path': str(p), 'source': 'test'})
    with pytest.raises(ValueError, match='needs standardize'):
        PC.compose('test_unlabelled')


def test_the_six_wired_sets_all_carry_a_label():
    for name, spec in PC.CORPUS_DEFINITIONS.items():
        assert spec['kind'] in ('chembl', 'microsomes', 'unlabelled')
        if spec['kind'] != 'unlabelled':
            assert 'pActivity' in PC.CHEMBL_SCHEMA
