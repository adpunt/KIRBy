"""A cached task and a synthetic encoder. No downloads or fitting."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import check_pretraining_views as check
from experiments.papers import ledger, plan, pretraining_task_smiles


def test_differences_check_all_entries_before_filling_missing_values():
    saved = np.array([[1., np.nan], [2., 3.], [4., 5.], [6., np.nan]])
    current = saved.copy()
    current[0, 0] += 1.e-12  # The worker stores both versions in float32.
    current[1] = (2., 4.)
    current[2] = (1., 8.)
    current[3, 1] = 0
    blocks = [(slice(0, 2), current[:2]), (slice(2, 4), current[2:])]
    assert check.differences(saved, blocks) == dict(
        samples=3, features=2, entries=4, nonfinite=1, largest=3.)


@pytest.mark.parametrize('slices', [[], [(0, 1)], [(0, 2), (1, 2)], [(1, 2)], [(0, 3)]])
def test_cannot_report_a_partial_or_repeated_comparison(slices):
    saved = np.ones((2, 3))
    with pytest.raises(ValueError):
        check.differences(saved, [(slice(a, b), saved[a:b]) for a, b in slices])


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    root = tmp_path / 'comparison'
    settings = ledger.default_settings(root / 'cache', None)
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows(['logd']), settings, pointer=False)
    folder = root / 'cache' / 'rep_cache' / 'logd'
    folder.mkdir(parents=True, exist_ok=True)
    ledger._search_reps(settings, plan.REPS_EXCLUDED_SEARCH, create=True)
    smiles = ['C', 'CC', 'CCC']
    identity = dict(_shared._rep_identity(smiles), stamped_by='original')
    (folder / '_identity.json').write_text(json.dumps(identity))
    path = folder / 'graphmvp.npy'
    expected = np.array([[1., 2.], [1., np.nan], [3., 4.]], dtype=np.float32)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    _shared._publish_papers_view(path, expected, smiles)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'previous')

    def load(task, cache):
        assert task == 'logd' and cache == root / 'cache_reps_excluded'
        assert os.environ['KIRBY_PAPERS_RUN'] == str(root)
        return smiles

    called = []
    encoder = SimpleNamespace(digest='a'*64, check_files=lambda: called.append('files'),
                              check_objects=lambda: called.append('objects'),
                              built=lambda: called.append('built'))
    monkeypatch.setattr(check.pretraining_encoders, 'Encoder', lambda name: encoder)
    monkeypatch.setattr(pretraining_task_smiles, 'load', load)
    monkeypatch.setattr(check.features, '_build', lambda items, view: expected.copy())
    args = ['--run', str(root), '--dataset', 'logd', '--view', 'graphmvp']
    return root, args, path, smiles, expected, called


@pytest.mark.parametrize('case,code', [('equal', 0), ('changed', 1), ('order', 2), ('file', 2)])
def test_comparison_never_overwrites_views_or_ledger(comparison, case, code, monkeypatch, capsys):
    root, args, path, smiles, expected, called = comparison
    if case == 'changed':
        expected[1, 0] += 1
    if case == 'order':
        smiles.reverse()
    if case == 'file':
        def build(items, view):
            path.touch()
            return expected
        monkeypatch.setattr(check.features, '_build', build)
    def snapshot():
        return {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
    before = snapshot()
    assert check.main(args) == code
    assert snapshot() == before
    assert os.environ['KIRBY_PAPERS_RUN'] == 'previous'
    assert ('built' in called) == (case != 'order')
    result = capsys.readouterr()
    if code == 2:
        assert 'incomplete' in result.err
    else:
        assert f'{code} unequal entries' in result.out


def test_no_unregistered_view_or_unrelated_prediction_task(comparison):
    root, args, path, smiles, expected, called = comparison
    for task, name in [('logd', 'chemberta'), ('herg', 'graphmvp'), ('logd', '../other')]:
        if name in check.views.required_views('logd') and task == 'logd':
            continue
        with pytest.raises(ValueError):
            check.compare(root, task, name)
    assert not called
