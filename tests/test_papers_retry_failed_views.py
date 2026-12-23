"""Recovery checks use an isolated ledger and synthetic arrays."""
import json

import numpy as np
import pytest

from experiments import _shared
from experiments.orchestrate import runner
from experiments.papers import ledger, plan, representation_cache as views, retry_failed_views as retry


@pytest.fixture
def failed(tmp_path, monkeypatch):
    monkeypatch.setattr(views, 'HERG_EXPLICIT_HYDROGENS', True)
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


def test_no_retry_while_molclr_inputs_are_unset(failed, monkeypatch):
    current, _, folder, _ = failed
    monkeypatch.setattr(views, 'HERG_EXPLICIT_HYDROGENS', None)
    before = current.path.read_bytes()
    token = retry.retry_herg(current.root)
    with pytest.raises(ValueError, match='hydrogen handling'):
        retry.retry_herg(current.root, token)
    assert current.path.read_bytes() == before and folder.is_dir()


def test_qm9_preview_and_recovery_keep_the_other_views_and_searches(tmp_path, monkeypatch):
    from experiments.papers import check_qm9_selfies

    root, shared = tmp_path.resolve() / 'new', tmp_path.resolve() / 'shared'
    cache = root / 'cache'
    old = shared / 'rep_cache' / 'qm9'
    old.mkdir(parents=True)
    smiles = ['C'] * 762 + ['N']
    _shared._write_rep_identity_now(old, smiles)
    np.save(old / 'ecfp4.npy', np.ones((len(smiles), 3)))
    np.save(old / 'selformer.npy', np.zeros((len(smiles), 2)))
    views.link_verified(cache, shared, retry.QM9_TASKS)
    folder = cache / 'rep_cache' / 'qm9'
    link = folder / 'selformer.npy'
    assert not link.exists()
    # Restore the earlier link for the failed-build fixture only.
    link.symlink_to(old / link.name)
    links = folder / '_linked_views.json'
    links.write_text(json.dumps({**json.loads(links.read_bytes()),
                                 link.name: views._source_record(old / link.name)}))
    settings = ledger.default_settings(cache, shared)
    settings['open_search_tasks'] = list(retry.QM9_TASKS)
    for key in plan.SEARCHES:
        ledger._search_reps(settings, key, create=True)
    current = ledger.PapersLedger(root)
    rows = {task: plan.build_row(task, settings=settings) for task in retry.QM9_TASKS}
    (root / 'logs').mkdir(exist_ok=True)
    for i, task in enumerate(retry.QM9_TASKS, 1):
        path = runner.log_path(root, task, 'reps', 'reps')
        path.write_text('ValueError: SELFormer SELFIES conversion failed at molecule index 762.\n')
        step = current.stage_of(rows[task], 'reps')
        step.update(status='done_with_failures', seconds=10)
        step['units']['reps'].update(status='failed', attempts=i, job=f'arc:{i}', ended='today',
                                     log=str(path), seconds=10, rc=1, error='SELFIES')
    current.init(rows, settings, pointer=False)
    before = current.path.read_bytes()
    untouched = {p: p.read_bytes() for p in [*old.iterdir(), *folder.iterdir(), *(root / 'logs').iterdir(),
                                           root / ledger.SETTINGS_NAME] if p != link}
    monkeypatch.setattr(check_qm9_selfies, 'check', lambda root: (_shared._rep_identity(smiles), [762]))
    monkeypatch.setattr(views, 'QM9_ORIGINAL_SMILES', None)
    token = retry.retry_qm9(root)
    with pytest.raises(ValueError, match='conversion has not been chosen'):
        retry.retry_qm9(root, token)
    monkeypatch.setattr(views, 'QM9_ORIGINAL_SMILES', True)
    with pytest.raises(ValueError, match='reviewed preview'):
        retry.retry_qm9(root, token)
    token = retry.retry_qm9(root)
    assert current.path.read_bytes() == before and link.is_symlink()
    retry.retry_qm9(root, token)
    current.load()
    assert not link.is_symlink()
    assert (cache / f'qm9_before_rebuild_{token}').samefile(old / link.name)
    assert all(p.read_bytes() == contents for p, contents in untouched.items())
    for i, task in enumerate(retry.QM9_TASKS, 1):
        unit = current.stage_of(current.row(task), 'reps')['units']['reps']
        assert unit['status'] == 'pending' and unit['attempts'] == i
        assert unit['previous_failures'][0]['job'] == f'arc:{i}'
        assert current.row(task)['stages'][1:] == json.loads(before)['rows'][task]['stages'][1:]
    with pytest.raises(ValueError):
        retry.retry_qm9(root, token)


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
