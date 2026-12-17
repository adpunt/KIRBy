"""The Papers worker and audit must request the same views as the search."""
from types import SimpleNamespace

import pytest

from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM
from experiments.papers import ledger, plan, representation_cache as cache, worker


def test_papers_build_uses_registered_general_and_augmentation_views(tmp_path, monkeypatch):
    settings = ledger.default_settings(tmp_path / 'cache', None)
    monkeypatch.setattr(worker, 'read_settings', lambda root: settings)
    for task in plan.PAPER2_DATASETS:
        source = DATASET_REPS[REP_LIST_FROM.get(task, task)]
        expected = []
        for name in [*source['general'], *source.get('augmentation', [])]:
            if name not in expected:
                expected.append(name)
        row = dict(kind='dataset', dataset=task)
        argv, _, _ = worker.command_for(task, row, 'reps', 'reps', tmp_path)
        assert argv[-3:] == [task, '--reps', ','.join(expected)]


def test_herg_ic50_audit_checks_all_borrowed_views_in_own_folder(tmp_path, monkeypatch, capsys):
    task = 'herg_ic50'
    assert REP_LIST_FROM[task] == 'herg_ki'
    expected = DATASET_REPS['herg_ki']['general'] + [
        'maccs', 'pharmacophore3d', 'coulomb_matrix', 'usr', 'usrcat']
    assert len(expected) == 15
    state = dict(kind='papers', rows={task: dict(kind='dataset')})
    current = SimpleNamespace(load=lambda: state, settings=lambda: dict(cache_dir=str(tmp_path)))
    monkeypatch.setattr(ledger, 'PapersLedger', lambda root: current)
    monkeypatch.setattr(ledger, '_search_reps', lambda *a, **k: None)

    def check(folder, names):
        assert folder == tmp_path / 'rep_cache' / task
        assert names == expected
        raise ValueError('Missing usrcat.npy')

    monkeypatch.setattr(cache, 'check_arrays', check)
    assert cache.report(tmp_path) == 1
    assert 'Missing usrcat.npy' in capsys.readouterr().out


def test_duplicate_views_keep_first_occurrence_without_changing_registration(monkeypatch):
    views = dict(general=['b', 'a', 'b'], augmentation=['c', 'a', 'c'], similarity=['d'])
    monkeypatch.setitem(DATASET_REPS, 'herg_ki', views)
    assert cache.required_views('herg_ic50') == ['b', 'a', 'c']
    assert views['general'] == ['b', 'a', 'b']
    assert views['augmentation'] == ['c', 'a', 'c']
    monkeypatch.setitem(views, 'general', [])
    with pytest.raises(ValueError, match='general views'):
        cache.required_views('herg_ic50')


@pytest.mark.parametrize('change', ['missing', 'truncated', 'empty', 'link'])
def test_completed_build_does_not_release_a_changed_cache(tmp_path, change):
    from pathlib import Path
    import numpy as np
    from _papers_search_fixture import write_views

    task = 'herg_ic50'
    settings = ledger.default_settings(tmp_path / 'cache', None)
    settings['open'].update(search_fast=True, search_pruned=True, full_check=True)
    folder = write_views(settings, task)
    run = ledger.PapersLedger(tmp_path)
    run.init(plan.build_rows([task]), settings, pointer=False)
    row = run.row(task)
    reps = run.stage_of(row, 'reps')
    reps['status'] = 'done'
    reps['units']['reps']['status'] = 'ok'
    steps = [run.stage_of(row, name) for name in ('search_pruned', 'full_check')]
    for step in steps:
        assert run.hold_reason(row, step) is None
    view = folder / 'usrcat.npy'
    if change == 'missing':
        view.rename(view.with_suffix('.old'))
    elif change == 'truncated':
        view.write_bytes(b'incomplete')
    elif change == 'empty':
        np.save(view, np.empty((2, 0)))
    else:
        (Path(ledger.search_cache(settings, 'pruned')) / 'rep_cache').rename(tmp_path / 'other')
    for step in steps:
        assert 'Check representations' in run.hold_reason(row, step)
        assert not run.runnable_units(row, step)
        assert all(not u['attempts'] for u in step['units'].values())
