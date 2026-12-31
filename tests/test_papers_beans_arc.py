"""The registered BEANS check covers these seven requests on the 30-call fixture only."""
import json

import pytest

from PAPERS_LEDGER_REVIEW import beans_arc as app


@pytest.fixture
def closed(tmp_path, monkeypatch):
    version = 'c4c0c2527ad8d38df57454e6cbfc7dae0da0d6803ef20e3699dfadd50e9cd9c4'
    monkeypatch.setattr(app.beans_sweep, 'revision', lambda: version)
    pointer = tmp_path / 'pointer'
    monkeypatch.setattr(app.ledger, 'CURRENT_PAPERS_FILE', pointer)
    source = tmp_path / 'closed'
    yield source
    assert not pointer.exists()


def test_initial_keys_and_preserved_ledger(closed):
    fits, records = app.prepare(closed)
    assert {task: len(planned) for task, planned in fits.items()} == {app.SEQUENCE: 3, app.VECTOR: 4}
    assert all(item['fit_limit_seconds'] == 10800 and item['configuration']['diagnostic']
               and item['comparison']['membership'] == app.SPLIT for plan in fits.values() for item in plan.values())
    before = {p: p.read_bytes() for p in (closed / 'ledger.json', closed / 'RUN_SETTINGS.json')}
    assert app.prepare(closed) == (fits, records)
    assert all(p.read_bytes() == content for p, content in before.items())
    settings = app.ledger.read_settings(closed)
    assert not any(settings['open'].values())
    for task, planned in fits.items():
        with pytest.raises(ValueError, match='diagnostic'):
            app.inventory.verify_task(task, records[task], planned, selection=True)
        keys = dict(planned)
        keys.pop(next(k for k, spec in keys.items() if 'augmentation' in spec['configuration']))
        with pytest.raises(ValueError, match='registered BEANS requests'):
            app.inventory_record(task, keys)


def test_existing_failure_cannot_restart(closed, monkeypatch):
    fits, _ = app.prepare(closed)
    task = app.SEQUENCE
    original, spec = next(iter(fits[task].items()))
    work = closed.parent / original
    work.mkdir()
    job = dict(job='981', memory=16.0, host='arc-c001')
    (work / 'started.json').write_text(json.dumps(dict(task=task, fit=original, allocation=job)))
    current = app.ledger.make_sweep_smoke(closed, work / 'check', task, original)
    (work / 'worker.log').write_text('papers worker arc:981:arc-c001:11 on arc-c001  run test  mem 16.0 GB  test')
    review = app.SimpleNamespace(task=task)
    monkeypatch.setattr(app.worker, 'main', lambda *a: pytest.fail('Must not repeat an incomplete fit'))
    with pytest.raises(ValueError, match='existing attempt'):
        app.run_one(closed, review, original, spec, job)
    current.load()
    assert app.sweep.check_smoke(current, current.settings())[1] != original


def test_worker_header_matches_allocation_and_short_host(tmp_path):
    file = tmp_path / 'worker.log'
    job = dict(job='556', host='arc-c094', memory=16.0)
    valid = 'papers worker arc:556:arc-c094.example:123 on arc-c094.example  run private  mem 16.0 GB  checked\n'
    file.write_text(valid)
    app.verify_worker(file, job)
    for bad in (valid.replace('556', '7556'), valid.replace('arc-c094', 'arc-c034', 1),
                valid.replace('16.0', '64.0'), valid.replace('arc:', 'htc:'), valid + valid, ''):
        file.write_text(bad)
        with pytest.raises(ValueError, match='ARC job'):
            app.verify_worker(file, job)


def test_archive_data_and_order(monkeypatch, tmp_path):
    fake = app.SimpleNamespace(root=tmp_path, ids={i: f'{i}.wav' for i in range(30)})
    monkeypatch.setattr(app, 'CALLS', tmp_path)
    monkeypatch.setattr(app.data, 'load', lambda: fake)
    monkeypatch.setattr(app.data, 'verify', lambda *args: None)
    monkeypatch.setattr(app.data, 'partition', lambda *args: (range(20), range(20, 30), None))
    with pytest.raises(ValueError, match='calls in order'):
        app.sample()
    digest = app.data.digest

    def ordered(values):
        if isinstance(values, list):
            return '5ea19e0db8c1122c61934d14363b8637f2cce1fc491032d321e2e10116aeaafb'
        return digest(values)

    monkeypatch.setattr(app.data, 'digest', ordered)
    monkeypatch.setattr(app.data, 'checksum', lambda path: 'wrong')
    with pytest.raises(ValueError, match='archived audio files'):
        app.sample()
