"""An isolated search keeps the production views and starts with no scores."""
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared
from experiments.papers import check_pruned_views as check, ledger, plan
from experiments.papers import pretraining_smoke_views, representation_cache as views
from slurm_scripts import see_every_kind


TASK = 'abcov_kd'
SAMPLES = ['AC|DE', 'CA|ED']
VALUES = np.ones((2, 3), dtype=np.float32)


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path.resolve() / 'production'
    shared, cache = root.parent / 'shared', root / 'cache'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    pointer = root.parent / 'CURRENT_PAPERS'
    pointer.write_text('November')
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', pointer)
    folder = shared / 'rep_cache' / TASK
    folder.mkdir(parents=True)
    _shared._write_rep_identity_now(folder, SAMPLES)
    np.save(folder / 'onehot.npy', VALUES)
    views.link_verified(cache, shared, [TASK])
    folder = cache / 'rep_cache' / TASK
    for name in views.required_views(TASK):
        path = folder / f'{name}.npy'
        if not path.exists():
            _shared._publish_papers_view(path, VALUES, SAMPLES)
    settings = ledger.default_settings(cache, shared)
    settings['open_search_tasks'] = [TASK]
    settings['open'][plan.PRETRAINING_COMPARISON] = True
    for name in plan.SEARCHES:
        ledger._search_reps(settings, name, create=True)
    current = ledger.PapersLedger(root)
    row = plan.build_row(TASK, settings=settings)
    step = current.stage_of(row, 'reps')
    step['status'] = 'done'
    step['units']['reps'].update(status='ok', attempts=1)
    current.init({TASK: row}, settings, pointer=False)
    return root, root.parent / 'isolated', folder


def test_isolated_view_check_precedes_all_five_folds(source):
    root, dest, folder = source
    original = {p: p.read_bytes() for p in [*folder.iterdir(), root / 'ledger.json',
                                           root / ledger.SETTINGS_NAME, ledger.CURRENT_PAPERS_FILE]}
    check.main(['--source', str(root), '--run', str(dest), '--dataset', TASK])
    run = see_every_kind.papers_ledger(dest)
    settings = run.settings()
    assert settings['worker_smoke'] and [k for k, v in settings['open'].items() if v] == ['search_pruned']
    assert see_every_kind.paper_status(run, TASK, 'reps', 'reps')[0] == 'READY'
    assert see_every_kind.paper_status(run, TASK, 'search_pruned', 'search_f0')[0] != 'READY'
    search = run.stage_of(run.row(TASK), 'search_pruned')
    assert len(search['units']) == 5
    assert all(u['status'] == 'pending' and u['attempts'] == 0 for u in search['units'].values())
    target = dest / 'cache' / 'rep_cache' / TASK
    assert (target / 'onehot.npy').is_symlink()
    assert not (target / 'igt5.npy').samefile(folder / 'igt5.npy')
    assert np.array_equal(views.load_view(target / 'igt5.npy', _shared._rep_identity(SAMPLES)), VALUES)
    assert all(path.read_bytes() == saved for path, saved in original.items())
    with pytest.raises(ValueError, match='pretraining prediction task'):
        pretraining_smoke_views.copy_views({}, {}, TASK)


@pytest.mark.parametrize('problem', ['changed values', 'failed', 'nested', 'entropy', 'mutation', 'domain'])
def test_refuse_unsafe_view_copies(source, problem):
    root, dest, folder = source
    task = TASK
    if problem == 'changed values':
        path = folder / 'igt5.npy'
        original = path.stat()
        np.save(path, VALUES + 1)
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    elif problem == 'failed':
        current = ledger.PapersLedger(root)
        current.load()
        current.stage_of(current.row(TASK), 'reps')['units']['reps']['status'] = 'failed'
        current.save()
    elif problem == 'nested':
        dest = root / 'check'
    else:
        task = {'entropy': 'ginkgo_titer', 'mutation': 'ddg_combined', 'domain': 'herg_ki'}[problem]
    with pytest.raises(ValueError):
        check.prepare(root, dest, task)
    assert not (dest / 'ledger.json').exists()
    assert not (dest / ledger.SETTINGS_NAME).exists()
