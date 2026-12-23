"""Recovery checks use an isolated ledger and synthetic arrays."""
import json

import numpy as np
import pytest

from experiments import _shared
from experiments.orchestrate import runner
from experiments.papers import ledger, plan, representation_cache as views, retry_failed_views as retry


@pytest.fixture
def failed(tmp_path, monkeypatch):
    root, shared = tmp_path.resolve() / 'production', tmp_path.resolve() / 'original'
    cache = root / 'cache'
    folder = shared / 'rep_cache' / 'herg'
    folder.mkdir(parents=True)
    _shared._write_rep_identity_now(folder, ['CC', 'CO'])
    np.save(folder / 'ecfp4.npy', np.ones((2, 3)))
    views.link_verified(cache, shared, ['herg'])
    settings = ledger.default_settings(cache, shared)
    settings['open_search_tasks'] = ['herg']
    for key in plan.SEARCHES:
        ledger._search_reps(settings, key, create=True)
    current = ledger.PapersLedger(root)
    row = plan.build_row('herg', settings=settings)
    step = current.stage_of(row, 'reps')
    path = runner.log_path(root, 'herg', 'reps', 'reps')
    path.parent.mkdir(exist_ok=True)
    local = cache / 'rep_cache' / 'herg'
    path.write_text(f'ValueError: The original sample order at {local} differs from the current samples\n')
    step.update(status='done_with_failures', seconds=4)
    step['units']['reps'].update(status='failed', attempts=2, job='arc:23', ended='today', log=str(path),
                                 seconds=4, rc=1, error='sample order')
    current.init({'herg': row}, settings, pointer=False)
    source = tmp_path / 'training.pkl'
    source.write_bytes(b'source')
    data = dict(current=_shared._rep_identity(['CO', 'CC']), saved=_shared._rep_identity(['CC', 'CO']))
    monkeypatch.setattr(retry.check_herg_order, '_source', lambda: source)
    monkeypatch.setattr(retry.check_herg_order, 'inspect', lambda c: data)
    return current, folder, local, path


def test_review_and_retry_preserve_original_files_and_attempts(failed):
    current, shared, folder, log = failed
    original = {p: p.read_bytes() for p in [*shared.iterdir(), log, current.root / ledger.SETTINGS_NAME]}
    before = current.path.read_bytes()
    token = retry.retry_herg(current.root)
    assert current.path.read_bytes() == before and folder.is_dir()
    retry.retry_herg(current.root, token)
    current.load()
    step = current.stage_of(current.row('herg'), 'reps')
    unit = step['units']['reps']
    assert step['status'] == unit['status'] == 'pending'
    assert unit['attempts'] == 2 and unit['previous_failures'][0]['job'] == 'arc:23'
    assert current.runnable_units(current.row('herg'), step) == ['reps']
    assert not folder.exists()
    archived = folder.parents[1] / f'herg_before_rebuild_{token}'
    assert (archived / 'ecfp4.npy').samefile(shared / 'ecfp4.npy')
    assert all(p.read_bytes() == b for p, b in original.items())
    assert current.start_unit('herg', 'reps', 'reps', 'arc:24', 'test')
    assert unit['attempts'] == 3
    with pytest.raises(ValueError):
        retry.retry_herg(current.root, token)


@pytest.mark.parametrize('problem', ['changed log', 'different token', 'claim', 'private', 'started', 'save'])
def test_do_not_lose_views_or_release_work(failed, monkeypatch, problem):
    current, shared, folder, log = failed
    token = retry.retry_herg(current.root)
    current.load()
    row = current.row('herg')
    if problem == 'changed log':
        with log.open('a') as stream:
            stream.write('=== 2026-12-23 later attempt\nValueError: different failure')
    elif problem == 'different token':
        token += 'x'
    elif problem == 'claim':
        row['claim'] = {'job': 'arc:23'}
        current.save()
    elif problem == 'started':
        current.stage_of(row, 'search_pruned')['units']['search_f0']['attempts'] = 1
        current.save()
    elif problem == 'private':
        np.save(folder / 'new.npy', np.ones((2, 3)))
    else:
        def fail(_):
            raise OSError('unavailable')
        monkeypatch.setattr(ledger.PapersLedger, 'save', fail)
    before = current.path.read_bytes()
    with pytest.raises((ValueError, OSError)):
        retry.retry_herg(current.root, token)
    assert current.path.read_bytes() == before
    assert (folder / 'ecfp4.npy').samefile(shared / 'ecfp4.npy')
    assert json.loads((folder / '_identity.json').read_bytes())['n_rows'] == 2
