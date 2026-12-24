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
    def inspect(c, *, compare_folds):
        assert compare_folds
        return dict(data, folds='original')
    monkeypatch.setattr(retry.check_herg_order, 'inspect', inspect)
    return current, folder, local, path


def test_no_retry_while_molclr_inputs_are_unset(failed, monkeypatch):
    current, _, folder, _ = failed
    monkeypatch.setattr(views, 'HERG_EXPLICIT_HYDROGENS', None)
    before = current.path.read_bytes()
    token = retry.retry_herg(current.root)
    with pytest.raises(ValueError, match='hydrogen handling'):
        retry.retry_herg(current.root, token)
    assert current.path.read_bytes() == before and folder.is_dir()


def test_herg_rejects_a_preview_with_implicit_hydrogens(failed, monkeypatch):
    current, _, folder, _ = failed
    before = current.path.read_bytes()
    with monkeypatch.context() as previous:
        previous.setattr(views, 'HERG_EXPLICIT_HYDROGENS', False)
        token = retry.retry_herg(current.root)
    with pytest.raises(ValueError, match='reviewed preview'):
        retry.retry_herg(current.root, token)
    assert current.path.read_bytes() == before and folder.is_dir()


def test_herg_preview_moves_between_nodes_but_rejects_changed_folds(failed, monkeypatch):
    current, _, folder, _ = failed
    token = retry.retry_herg(current.root)
    before = current.path.read_bytes()
    stamp = views._stamp

    def other_mount(path):
        record = stamp(path)
        return (record[0] + 1, *record[1:]) if record else None

    monkeypatch.setattr(views, '_stamp', other_mount)
    assert retry.retry_herg(current.root) == token
    inspect = retry.check_herg_order.inspect
    monkeypatch.setattr(retry.check_herg_order, 'inspect',
                        lambda *a, **k: dict(inspect(*a, **k), folds='changed'))
    with pytest.raises(ValueError, match='reviewed preview'):
        retry.retry_herg(current.root, token)
    assert current.path.read_bytes() == before and folder.is_dir()


def test_herg_retry_preserves_unexpected_search_output(failed):
    current, _, folder, _ = failed
    token = retry.retry_herg(current.root)
    before = current.path.read_bytes()
    store = current.root / 'cache_full_check' / 'herg'
    store.mkdir(parents=True)
    with pytest.raises(ValueError, match='existing herg work'):
        retry.retry_herg(current.root, token)
    assert current.path.read_bytes() == before and folder.is_dir() and store.is_dir()


@pytest.mark.parametrize('problem', ['none', 'changed link', 'stale cache', 'save', 'progress'])
def test_qm9_preview_and_recovery_preserve_all_views_and_searches(tmp_path, monkeypatch, problem):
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
    assert not folder.exists()
    # Reproduce the December links plus a verified private view from an earlier attempt.
    folder.mkdir()
    (folder / '_identity.json').write_bytes((old / '_identity.json').read_bytes())
    for path in old.glob('*.npy'):
        (folder / path.name).symlink_to(path)
    links = folder / '_linked_views.json'
    links.write_text(json.dumps({p.name: views._source_record(p) for p in old.glob('*.npy')}))
    (folder / '.build.lock').touch()
    values = np.ones((len(smiles), 3))
    private = folder / 'avalon.npy'
    np.save(private, values)
    views.publish_private_record(private, views.private_build_record(
        private, private, values, _shared._rep_identity(smiles), None))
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
    untouched = {p: p.read_bytes() for p in [*old.iterdir(), *(root / 'logs').iterdir(),
                                             root / ledger.SETTINGS_NAME]}
    original = {p.name: p.read_bytes() for p in folder.iterdir()}
    source = retry.qm9_structures
    inputs = dict(previous=_shared._rep_identity(smiles), failed=[762],
                  current=dict(n_rows=source.ORDER[0], sha1=source.ORDER[1]), source=source.SOURCE_SHA256)
    monkeypatch.setattr(check_qm9_selfies, 'check', lambda root: inputs)
    token = retry.retry_qm9(root)
    assert current.path.read_bytes() == before and link.is_symlink()
    if problem != 'none':
        if problem == 'save':
            monkeypatch.setattr(ledger.PapersLedger, 'save', lambda self: (_ for _ in ()).throw(OSError()))
        elif problem == 'changed link':
            link.unlink()
            link.symlink_to(old / 'ecfp4.npy')
        elif problem == 'stale cache':
            (root / 'cache_pretraining_searches' / 'qm9').mkdir(parents=True)
        elif problem == 'progress':
            current.load()
            current.stage_of(current.row('qm9'), 'search_pruned')['units']['search_f0']['attempts'] = 1
            current.save()
            before = current.path.read_bytes()
        with pytest.raises((ValueError, OSError)):
            retry.retry_qm9(root, token)
        assert current.path.read_bytes() == before and private.exists() and link.is_symlink()
        assert not list(folder.parent.glob('.*.checking-order'))
        return
    with pytest.raises(ValueError, match='reviewed preview'):
        retry.retry_qm9(root, token + 'x')
    retry.retry_qm9(root, token)
    current.load()
    assert not folder.exists()
    archive = cache / f'qm9_before_rebuild_{token}'
    assert (archive / link.name).samefile(old / link.name)
    assert {p.name: p.read_bytes() for p in archive.iterdir()} == original
    assert all(p.read_bytes() == contents for p, contents in untouched.items())
    for i, task in enumerate(retry.QM9_TASKS, 1):
        assert retry.resources.order_check_hold(settings, task) is None
        assert retry.resources.order_check_path(settings, task).is_file()
        unit = current.stage_of(current.row(task), 'reps')['units']['reps']
        assert unit['status'] == 'pending' and unit['attempts'] == i
        assert unit['previous_failures'][0]['job'] == f'arc:{i}'
        assert current.row(task)['stages'][1:] == json.loads(before)['rows'][task]['stages'][1:]
    with pytest.raises(ValueError):
        retry.retry_qm9(root, token)


def test_review_and_retry_preserve_original_files_and_attempts(failed, monkeypatch):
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
    marker = retry.resources.order_check_path(current.settings(), 'herg')
    assert marker.read_bytes() == retry.resources.retry_build_record('herg')
    with monkeypatch.context() as previous:
        previous.setattr(views, 'HERG_EXPLICIT_HYDROGENS', False)
        assert not current.runnable_units(current.row('herg'), step)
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
    assert not retry.resources.order_check_path(current.settings(), 'herg').exists()
    assert (folder / 'ecfp4.npy').samefile(shared / 'ecfp4.npy')
    assert json.loads((folder / '_identity.json').read_bytes())['n_rows'] == 2
