"""Exercise the first Crop release with temporary plans and no scheduled jobs."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PAPERS_LEDGER_REVIEW.crop_arc import check, enrol, first
from experiments.papers import crop_inventory, ledger, model_sweep as sweep, plan, sweep_inventory as inventory


@pytest.fixture(scope='module')
def proposal():
    source = Path(first.__file__).with_name('requests.json')
    options, record = crop_inventory.build(check.TASK, **first.single_request(source))
    content = sweep._json(dict(schema=inventory.REQUESTS, tasks={check.TASK: record})).encode()
    return options, content, '3' * 64, '12345'


@pytest.fixture
def current(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'unused')
    root = tmp_path / 'papers' / 'run'
    cfg = ledger.default_settings(root / 'cache', None)
    cfg['open']['search_pruned'] = True
    cfg['experiments_search'] = 'pruned'
    cfg['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    rows = plan.build_rows()
    row = rows['ginkgo_hic']
    stage = ledger.PapersLedger.stage_of(row, 'search_pruned')
    stage['units']['search_f0'].update(status='failed', attempts=2)
    row['priority'] = 700
    saved = ledger.PapersLedger(root)
    saved.init(rows, cfg, pointer=False)
    return saved


def _files(current):
    return {p.name: p.read_bytes() for p in current.root.iterdir()
            if p.is_file() and p != current.lock_path}


def test_preview_names_just_one_fit_and_repeat_keeps_its_claim(current, proposal):
    before = _files(current)
    token = enrol.change(current.root, proposal)
    assert _files(current) == before and len(token) == 20
    # Work on an unrelated task can progress between the preview and the addition.
    with current.locked():
        current.row('logd')['claim'] = dict(job='test', host='test')
    original = deepcopy(current.state)
    cfg = current.settings()
    enrol.change(current.root, proposal, token)
    current.load()
    after = deepcopy(current.state)
    new = after['rows'].pop(enrol.NAME)
    assert after == original
    assert current.settings() == dict(cfg, open={**cfg['open'], sweep.STEP: True},
                                      model_sweep={check.TASK: proposal[0]},
                                      sweep_inventory_sha256=enrol._digest(proposal[1]))
    assert not (current.root.parent / 'unused').exists()
    step, = new['stages']
    item = step['units'][enrol.KEY]
    assert item['status'] == 'pending' and item['attempts'] == 0
    assert not sweep.result_file(current.root, check.TASK, check.UNIT).exists()
    current.worker_device = 'cpu'
    current.set_remaining_wall(11100)
    assert current.runnable_units(new, step, 64) == []
    current.set_remaining_wall(14400)
    assert current.runnable_units(new, step, 16) == [enrol.KEY]
    assert current.fit_limit(new, sweep.STEP, enrol.KEY) == 10800
    current.worker_device = 'gpu'
    assert current.runnable_units(new, step, 64) == []
    assert sweep.selection_hold(current, check.TASK, current.settings())
    with current.locked():
        current.row(enrol.NAME)['stages'][0]['units'][enrol.KEY].update(status='running', attempts=1)
    started = _files(current)
    assert enrol.change(current.root, proposal, token) is None
    assert _files(current) == started


def test_concurrent_sessions_cannot_add_twice(current, proposal):
    token = enrol.change(current.root, proposal)
    with ThreadPoolExecutor(max_workers=2) as sessions:
        a, b = [sessions.submit(enrol.change, current.root, proposal, token) for _ in range(2)]
        assert a.result() is None and b.result() is None
    assert sum(json.loads(s).get('checked_job') == proposal[3]
               for s in current.events.read_text().splitlines()) == 1
    current.load()
    assert current.row(enrol.NAME)['stages'][0]['units'][enrol.KEY]['attempts'] == 0


@pytest.mark.parametrize('where', ['inventory', 'ledger', 'settings'])
def test_interrupted_addition_stays_closed_and_can_finish(current, proposal, monkeypatch, where):
    token = enrol.change(current.root, proposal)
    with monkeypatch.context() as mock:
        original = enrol._publish

        def interrupt(*args, **kwargs):
            if where == 'ledger' or (kwargs['create'] == (where == 'inventory')):
                raise OSError('interruption')
            return original(*args, **kwargs)

        if where == 'ledger':
            mock.setattr(ledger.PapersLedger, 'save', interrupt)
        else:
            mock.setattr(enrol, '_publish', interrupt)
        with pytest.raises(OSError, match='interruption'):
            enrol.change(current.root, proposal, token)
    assert current.settings()['open'][sweep.STEP] is False
    current.load()
    if enrol.NAME in current.state['rows']:
        row = current.row(enrol.NAME)
        assert not current.runnable_units(row, row['stages'][0], 64)
    assert enrol.change(current.root, proposal) == token
    enrol.change(current.root, proposal, token)
    assert current.settings()['open'][sweep.STEP] is True


@pytest.mark.parametrize('problem', ['wrong_id', 'changed_proof', 'settings', 'another_task', 'another_switch',
                                     'older_inventory', 'prior_results', 'replacement', 'short', 'archived'])
def test_mismatch_leaves_run_unchanged(current, proposal, problem):
    token = enrol.change(current.root, proposal)
    data = current.settings()
    if problem == 'wrong_id':
        token = '0' * 20
    elif problem == 'changed_proof':
        proposal = (*proposal[:2], '4' * 64, proposal[3])
    elif problem == 'settings':
        data['open']['search_pruned'] = False
    elif problem == 'another_task':
        data[sweep.STEP]['fi2010_k10'] = {}
    elif problem == 'another_switch':
        data['open'][sweep.STEP] = True
    elif problem == 'older_inventory':
        (current.root / inventory.FILE).write_bytes(b'{}')
    elif problem == 'prior_results':
        path = sweep.result_file(current.root, check.TASK, check.UNIT)
        path.parent.mkdir(parents=True)
        path.with_suffix('.npz').write_bytes(b'keep')
    elif problem == 'replacement':
        (current.root / inventory.FILE).symlink_to('missing')
    elif problem == 'short':
        request = first.single_request(Path(first.__file__).with_name('requests.json'))
        next(iter(request['cases'].values()))['fit_limit_seconds'] = 120
        options, _ = crop_inventory.build(check.TASK, **request)
        proposal = (options, *proposal[1:])
    elif problem == 'archived':
        with current.locked():
            current.state['rows'].pop('ginkgo_hic')
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(data))
    before = _files(current)
    with pytest.raises(ValueError):
        enrol.change(current.root, proposal, token)
    assert _files(current) == before


def test_paused_crop_fit_cannot_be_reopened_by_a_pasted_id(current, proposal):
    token = enrol.change(current.root, proposal)
    enrol.change(current.root, proposal, token)
    cfg = current.settings()
    cfg['open'][sweep.STEP] = False
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='pause'):
        enrol.change(current.root, proposal, token)
    assert current.settings()['open'][sweep.STEP] is False


def test_earlier_preview_that_would_launch_a_worker_is_refused(current, proposal):
    current.load()
    proposed, entry, token = enrol._proposal(current, proposal)
    earlier = [enrol.REVISION, str(current.root), current.state['created'], proposal[2], proposal[3],
               proposed, {enrol.NAME: entry}]
    stale = enrol._digest(sweep._json(earlier).encode())[:20]
    assert stale != token
    before = _files(current)
    with pytest.raises(ValueError, match='fresh preview'):
        enrol.change(current.root, proposal, stale)
    assert _files(current) == before


def test_publication_leaves_work_for_ordinary_workers(current, proposal, monkeypatch, capsys):
    from experiments.papers import worker

    repo = current.root.parent.parent / 'KIRBy'
    repo.mkdir(exist_ok=True)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(enrol, 'RUN', current.root)
    monkeypatch.setattr(enrol.papers_install, 'head', lambda path: enrol.REVISION)
    monkeypatch.setattr(enrol.papers_install, 'protect_worker', lambda path: None)
    monkeypatch.setattr(enrol.papers_install, 'verify', lambda *a: None)
    monkeypatch.setattr(enrol.papers_interactive, 'allocation', lambda *a, **k: 16.0)
    monkeypatch.setattr(enrol.papers_interactive.early, 'remaining_wall_s', lambda: 14400)
    monkeypatch.setattr(enrol, 'read_check', lambda *a: proposal)
    monkeypatch.setattr(worker, 'main', lambda *a: pytest.fail('adding work must never start a worker'))
    monkeypatch.setattr(enrol.os, 'environ', enrol.os.environ.copy())
    for mod in (ledger, sweep, enrol.ordinary, first, check):
        monkeypatch.setattr(mod, '__file__', str(repo / Path(mod.__file__).name))
    (current.root / 'logs').mkdir(exist_ok=True)
    before = _files(current)
    enrol.main([])
    assert _files(current) == before
    token = capsys.readouterr().out.split('Preview only | ')[1].split(' |')[0]
    enrol.main([token])
    assert 'recorded pending | attempts 0' in capsys.readouterr().out
    added = _files(current)
    enrol.main([token])
    assert _files(current) == added
    assert not list((current.root / 'logs').iterdir())
    assert not any(json.loads(s).get('what') == 'claim' for s in current.events.read_text().splitlines())


def test_unrestricted_workers_use_ledger_order_and_can_take_the_fit(current, proposal, monkeypatch):
    enrol.change(current.root, proposal, enrol.change(current.root, proposal))
    current.worker_device = 'cpu'
    current.set_remaining_wall(14400)
    monkeypatch.setattr(current, '_shorter_arc_limit', lambda job: None)
    monkeypatch.setattr(ledger.L_mod, 'queued_view_jobs', lambda: {})
    with current.locked(write=False):
        other = current.row('logd')
        crop = current.row(enrol.NAME)
        # Compare the same two requests in both orders in memory only.
        current.state['rows'] = {'logd': other, enrol.NAME: crop}
        other['priority'] = crop['priority'] - 1
        assert current.claim('local-a', 'test', mem_gb=64) == 'logd'
        assert crop['claim'] is None
        current.release('logd', 'local-a')
        other['priority'] = crop['priority'] + 1
        assert current.claim('local-b', 'test', mem_gb=64) == enrol.NAME
        assert current.work_stage(crop, 64)[1] == [enrol.KEY]
    claims = [e for e in map(json.loads, current.events.read_text().splitlines()) if e['what'] == 'claim']
    assert [e['targeted'] for e in claims] == [False, False]


def test_drive_without_links_never_overwrites_inventory(tmp_path, monkeypatch):
    import errno

    def unsupported(*args):
        raise OSError(errno.ENOTSUP, 'unsupported')

    monkeypatch.setattr(enrol.os, 'link', unsupported)
    path = tmp_path / 'inventory'
    enrol._publish(path, b'first', create=True)
    with pytest.raises(FileExistsError):
        enrol._publish(path, b'second', create=True)
    assert path.read_bytes() == b'first'


def test_install_check_reads_proof_and_never_writes_or_starts_work(current, proposal, monkeypatch, capsys):
    folder = current.root.parent / f'preview_{enrol.REVISION}'
    folder.mkdir()
    monkeypatch.chdir(folder)
    monkeypatch.setattr(enrol, 'RUN', current.root)
    monkeypatch.setattr(enrol.papers_install, 'head', lambda repo: enrol.REVISION)
    monkeypatch.setattr(enrol.papers_interactive, 'allocation', lambda *a, **k: 16.0)
    monkeypatch.setattr(enrol, 'read_check', lambda *a: proposal)
    monkeypatch.setattr(enrol, 'change', lambda *a, **k: pytest.fail('no changes in a preview'))
    monkeypatch.setattr(enrol.os, 'environ', enrol.os.environ.copy())
    for mod in (ledger, sweep, enrol.ordinary, first, check):
        monkeypatch.setattr(mod, '__file__', str(folder / Path(mod.__file__).name))
    before = _files(current)
    enrol.main(['--verify-only'])
    assert _files(current) == before
    assert 'No changes or submissions' in capsys.readouterr().out
    for args in ([], ['2' * 20], ['--verify-only', '2' * 20], ['wrong']):
        with pytest.raises(ValueError):
            enrol.main(args)
    assert _files(current) == before
