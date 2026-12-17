"""Check the original build order using synthetic vector views only."""
import json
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


def test_new_ledger_separates_unverified_views_and_shares_verified_ones(tmp_path, folder, monkeypatch):
    shared = tmp_path / 'shared'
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
    assert (reps / 'caco2/x.npy').samefile(folder / 'x.npy')
    assert not (reps / 'logd/y.npy').exists()
    assert (other / 'y.npy').is_file() and not (other / '_identity.json').exists()
    for key in plan.SEARCHES:
        assert (Path(ledger.search_cache(settings, key)) / 'rep_cache').samefile(reps)
    assert not ledger.CURRENT_PAPERS_FILE.exists()


def test_header_audit_reads_only_the_planned_views_and_preserves_the_run(tmp_path, folder, monkeypatch, capsys):
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.noise import noise_helpers

    run = ledger.PapersLedger(tmp_path / 'run')
    st = ledger.default_settings(tmp_path / 'shared', None)
    run.init(plan.build_rows(['caco2']), st, pointer=False)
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
