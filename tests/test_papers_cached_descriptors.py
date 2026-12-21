"""Molecular views in a private run. Use control SMILES and temporary arrays."""
import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import descriptor_checks, ledger, representation_cache as cache
from kirby.representations import molecular


@pytest.fixture(autouse=True)
def isolated_run(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path / 'run'))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path / 'run/cache'))


@pytest.mark.parametrize('name', descriptor_checks.WIDTHS)
def test_only_zero_vectors_are_repeated_with_the_same_builder(name, monkeypatch):
    smiles = ['CC', 'CCCO', 'CCCCO']
    build = getattr(molecular, 'create_' + name)
    values = build(smiles)
    assert values.shape == (3, descriptor_checks.WIDTHS[name])
    assert values[1].any() and values[2].any()
    check = Mock(wraps=build)
    monkeypatch.setattr(molecular, 'create_' + name, check)
    issue = descriptor_checks.descriptor_issue
    assert issue(name, values, smiles) is None
    if not values[0].any():
        check.assert_called_once_with(['CC'])
    else:
        check.assert_not_called()
    check.reset_mock()
    values[1] = 0
    assert 'molecule index 1' in issue(name, values, smiles)
    check.assert_called_once_with(['CCCO'] if values[0].any() else ['CC', 'CCCO'])
    check.reset_mock()
    values[0, 0] = np.inf
    assert 'nonfinite' in issue(name, values, smiles)
    assert 'features' in issue(name, values[:, :-1], smiles)
    check.assert_not_called()


def test_graph_histograms_match_dense_filter_including_exact_limit():
    # Nitrogen occurs in exactly 5% of the molecules. A rare isolated atom
    # has an all-zero filtered histogram and must still have its own place.
    smiles = ['CC'] * 37 + ['CN', 'CN', '[Na+]']
    raw, labels = molecular.create_graph_kernel(smiles, quality_filter=False, return_vocabulary=True)
    kept = (raw == 0).sum(axis=0) / len(smiles) <= 0.95
    values, names = molecular.create_graph_kernel(smiles, return_vocabulary=True)
    assert names == {label for label, use in zip(sorted(labels), kept) if use}
    assert '0_N' in names and '0_Na' not in names
    np.testing.assert_array_equal(values, raw[:, kept])
    assert not values[-1].any()
    assert descriptor_checks.descriptor_issue('graph_kernel', values, smiles) is None
    reference = molecular.create_graph_kernel(smiles, reference_vocabulary=names)
    np.testing.assert_array_equal(values, reference)
    shifted = np.concatenate((values[1:], values[-1:]))
    assert 'ordered histograms' in descriptor_checks.descriptor_issue('graph_kernel', shifted, smiles)


def test_skipped_graph_in_an_earlier_cache_cannot_pass():
    with pytest.raises(ValueError, match='graph_kernel.*index 1'):
        descriptor_checks.descriptor_issue('graph_kernel', np.zeros((3, 2)), ['C', '', 'O'])


def _copies(tmp_path, smiles, values):
    shared, root = tmp_path / 'shared', tmp_path / 'run'
    folder = shared / 'rep_cache/caco2'
    folder.mkdir(parents=True)
    _shared._write_rep_identity_now(folder, smiles)
    name = 'ecfp4.npy'
    key = hashlib.sha256('\n'.join(smiles).encode()).hexdigest()[:16]
    other = shared / 'reps' / key / name
    other.parent.mkdir(parents=True)
    np.save(folder / name, values)
    np.save(other, values)
    settings = ledger.default_settings(root / 'cache', shared)
    dest = cache.link_verified(root / 'cache', shared, ['caco2']) / 'caco2'
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    return dest / name, {p: p.read_bytes() for p in (folder / name, other, folder / '_identity.json')}


@pytest.mark.parametrize('bad_build', [False, True])
def test_two_matching_old_files_with_an_incorrect_zero(tmp_path, monkeypatch, bad_build):
    smiles = ['CC', 'CO', 'CCO']
    good = molecular.create_ecfp4(smiles)
    bad = good.copy()
    bad[1] = 0
    path, originals = _copies(tmp_path, smiles, bad)
    data = dict(domain='molecular', smiles=smiles, reps={'ecfp4': np.load(path)})
    build = Mock(return_value={'ecfp4': bad if bad_build else good})
    monkeypatch.setitem(sys.modules, 'find_best_hybrid_molecular', SimpleNamespace(get_representations=build))
    with pytest.raises(ValueError, match='molecule index 1'):
        cache.verify_loaded(path.parent, ['ecfp4'], data)
    build.assert_not_called()
    assert path.is_symlink()
    if bad_build:
        with pytest.raises(ValueError, match='Failed to rebuild'):
            cache.verify_loaded(path.parent, ['ecfp4'], data, rebuild=True)
        assert path.is_symlink()
        assert not path.with_suffix('.build.json').exists()
    else:
        cache.verify_loaded(path.parent, ['ecfp4'], data, rebuild=True)
        assert not path.is_symlink()
        np.testing.assert_array_equal(cache.load_view(path, _shared._rep_identity(smiles)), good)
        np.testing.assert_array_equal(data['reps']['ecfp4'], good)
        cache.verify_loaded(path.parent, ['ecfp4'], data)
    build.assert_called_once_with(smiles, 'ecfp4', cache=False)
    assert all(p.read_bytes() == expected for p, expected in originals.items())


def test_private_copy_is_checked_too(tmp_path):
    smiles = ['C', 'N', 'O']
    data = dict(domain='molecular', smiles=smiles, reps={'ecfp4': np.zeros((3, 2048))})
    with pytest.raises(ValueError, match='molecule index 0'):
        cache.verify_loaded(tmp_path, ['ecfp4'], data, rebuild=True)
