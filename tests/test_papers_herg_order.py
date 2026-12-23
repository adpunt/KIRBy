"""The hERG order check reads synthetic FLuID molecules without loading any views."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from experiments._shared import _rep_identity
from experiments.papers import check_herg_order as probe
from experiments.papers.search_inputs import digest


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    chem = pytest.importorskip('rdkit.Chem')
    monkeypatch.setenv('LHASA_DATA_DIR', str(tmp_path))
    source = tmp_path / 'hERG_lhasa_training.pkl'
    # A duplicate has a different label. The normal loader keeps the first.
    smiles = ['CC', 'c1ccccc1', 'CC']
    pd.DataFrame({'MOLECULE': [chem.MolFromSmiles(s) for s in smiles],
                  'ACTIVITY': ['Active', 'Inactive', 'Inactive']}).to_pickle(source)
    cache = tmp_path / 'cache'
    record = cache / 'rep_cache' / 'herg' / '_identity.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(_rep_identity(smiles[:2]),
                                      stamped_by='the run that built the arrays')))
    (tmp_path / 'RUN_SETTINGS.json').write_text(json.dumps({'cache_dir': str(cache)}))
    return source, record


def test_both_paths_read_only_and_follow_normal_loader(inputs, tmp_path, capsys):
    source, record = inputs
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    for args in (['--run', str(tmp_path)], ['--cache', str(tmp_path / 'cache')]):
        assert probe.main(args) == 0
        out = capsys.readouterr().out
        assert 'Ordered SMILES match' in out
        assert hashlib.sha256(before[source]).hexdigest() in out
        assert digest(np.array([1, 0])) in out
        assert digest(np.array([0, 1])) in out
        assert 'Scaffold membership ignoring group numbers' in out
        keys = probe._keys(['CC', 'c1ccccc1'])
        assert digest(keys) in out and all(k not in out for k in keys)
        assert 'c1ccccc1' not in out and 'RDKit' in out
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


def test_scaffold_numbers_membership_and_folds_are_separate():
    from kirby.find_best_hybrid import nested_cv_outer_folds

    labels = np.tile([0, 1], 10)
    groups = np.repeat(np.arange(10), 2)
    before = probe._split_summary(labels, groups)
    renamed = probe._split_summary(labels, 9 - groups)
    assert before['membership'] == renamed['membership']
    swapped = groups.copy()
    swapped[[0, 4]] = swapped[[4, 0]]
    assert before['membership'] != probe._split_summary(labels, swapped)['membership']
    for numbers, result in [(groups, before), (9 - groups, renamed)]:
        folds = nested_cv_outer_folds({}, labels, numbers, 5, 42, 'classification')
        test_ids = np.full(len(labels), -1, dtype=np.int8)
        for i, (_, test) in enumerate(folds):
            test_ids[test] = i
        assert result['folds'] == digest(test_ids)
        assert result['sizes'] == [len(test) for _, test in folds]


def test_equal_count_different_order_fails(inputs, tmp_path, capsys):
    _, record = inputs
    record.write_text(json.dumps(dict(_rep_identity(['c1ccccc1', 'CC']),
                                      stamped_by='the run that built the arrays')))
    assert probe.check(tmp_path / 'cache') == 1
    assert 'Ordered SMILES differ' in capsys.readouterr().out


@pytest.mark.parametrize('target', ['source', 'record'])
def test_rejects_changed_inputs(inputs, tmp_path, monkeypatch, target):
    source, record = inputs
    original = probe._keys

    def changed(smiles):
        with (source if target == 'source' else record).open('ab') as f:
            f.write(b' ')
        return original(smiles)

    monkeypatch.setattr(probe, '_keys', changed)
    with pytest.raises(ValueError, match='changed during the check'):
        probe.check(tmp_path / 'cache')
