"""Synthetic completed builds in the read-only Papers audit."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_views
from experiments.papers import audit, ledger, plan, representation_cache as views


def _run(root, shared=None):
    settings = ledger.default_settings(root / 'cache', shared)
    settings['worker_smoke'] = True
    rows = plan.build_rows(['logd', 'caco2'])
    stage = ledger.PapersLedger.stage_of(rows['logd'], 'reps')
    stage['status'] = 'done'
    stage['units']['reps']['status'] = 'ok'
    ledger.PapersLedger(root).init(rows, settings, pointer=False)
    return settings


def _snapshot(root):
    return {p.relative_to(root): (p.lstat().st_mtime_ns, p.readlink() if p.is_symlink() else
                                 p.read_bytes() if p.is_file() else None)
            for p in root.rglob('*')}


def test_verify_checks_completed_views_including_augmentation_only(tmp_path, capsys):
    settings = _run(tmp_path)
    folder = write_views(settings, 'logd')
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path, verify=True) == 0
    assert _snapshot(tmp_path) == before
    out = capsys.readouterr().out
    assert '1 of 1 completed representation build passed' in out
    assert '0 completed result or search files' in out
    assert 'Check caco2 reps' not in out

    (folder / 'usrcat.npy').unlink()
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path) == 0
    assert audit.run(tmp_path, verify=True) == 1
    out = capsys.readouterr().out
    assert 'Check logd reps reps Missing views' in out and 'usrcat.npy' in out
    assert '0 of 1 completed representation build passed' in out
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize('damage, reason', [
    ('header', 'Cached sample count disagrees'),
    ('record', 'Missing private view record'),
    ('search', 'Missing or mismatched representation directory'),
])
def test_verify_reports_damaged_completed_build(tmp_path, capsys, damage, reason):
    settings = _run(tmp_path)
    folder = write_views(settings, 'logd')
    if damage == 'header':
        np.save(folder / 'ecfp4.npy', np.ones((3, 1)))
    elif damage == 'record':
        (folder / '.build.lock').touch()
    else:
        (Path(ledger.search_cache(settings, 'pruned')) / 'rep_cache').unlink()
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path, verify=True) == 1
    assert f'Check logd reps reps {reason}' in capsys.readouterr().out
    assert _snapshot(tmp_path) == before


def test_verify_rechecks_linked_source_order_without_repair(tmp_path, capsys):
    shared, root = tmp_path / 'shared', tmp_path / 'run'
    source = write_views(ledger.default_settings(shared, None), 'logd')
    settings = _run(root, shared)
    views.link_verified(settings['cache_dir'], shared, ['logd'])
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    assert audit.run(root, verify=True) == 0
    assert f"{len(views.required_views('logd'))} linked views" in capsys.readouterr().out
    record = source / '_identity.json'
    record.write_text(json.dumps(dict(json.loads(record.read_text()), sha1='b' * 40)))
    before = _snapshot(tmp_path)
    assert audit.run(root, verify=True) == 1
    assert 'Changed source sample order' in capsys.readouterr().out
    assert _snapshot(tmp_path) == before


def test_verify_identifies_legacy_shared_directory_without_modifying_files(tmp_path, capsys):
    settings = _run(tmp_path)
    cache = write_views(settings, 'logd').parent
    shared = tmp_path / 'shared'
    cache.rename(shared)
    cache.symlink_to(shared, target_is_directory=True)
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path, verify=True) == 1
    out = capsys.readouterr().out
    assert 'Unverified views in the shared directory' in out
    assert 'audit --representations' in out
    assert _snapshot(tmp_path) == before
