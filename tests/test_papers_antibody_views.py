"""Only a confirmed private build can add a linked antibody view to a GPU job."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import antibody_cache as ab, check_antibody_views as probe
from experiments.papers import ledger, plan, representation_cache as views, resources

TASK = 'humanness_therapeutic'
HEAVY, LIGHT = ['AC', 'CA'], ['DE', 'ED']


@pytest.fixture
def run(tmp_path, monkeypatch):
    root, shared = tmp_path / 'run', tmp_path / 'shared'
    cache = root / 'cache'
    original = shared / 'rep_cache' / TASK
    original.mkdir(parents=True)
    for name in views.required_views(TASK):
        path = original / f'{name}.npy'
        np.save(path, np.ones((2, 4)))
        stamp = 1_760_000_000 if name in ('igt5', 'esmc', 'blosum') else 1_760_000_020
        os.utime(path, (stamp, stamp))
    _shared._write_rep_identity_now(original, _shared._ab_row_identity(HEAVY, LIGHT))
    os.utime(original / '_identity.json', (1_760_000_010, 1_760_000_010))
    views.link_verified(cache, shared, [TASK])
    settings = ledger.default_settings(cache, shared)
    settings['open_search_tasks'] = [TASK]
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows([TASK]), settings, pointer=False)
    current.load()
    monkeypatch.setattr(probe, '_sequences', lambda task, cache: (HEAVY, LIGHT))
    return current


def marker(run):
    return run.root / 'cache' / 'rep_cache' / TASK / ab.SURVEY_RECORD


def gpu(run):
    return set(resources.first_cuda_views(run, run.settings(), TASK))


def test_optional_value_comparison_finds_rebuild_without_touching_views(run, capsys, monkeypatch):
    shared = Path(run.settings()['shared_cache'])
    originals = {}
    for name in ('igt5', 'esmc'):
        copy = ab.survey_path(shared, HEAVY, LIGHT, name)
        copy.parent.mkdir(exist_ok=True, parents=True)
        np.save(copy, np.full((2, 4), 2.0 if name == 'igt5' else 1.0))
        for source in (copy, shared / 'rep_cache' / TASK / copy.name):
            originals[source] = source.read_bytes()
    state = run.path.read_bytes()
    assert probe.check(run.root, task=TASK, record=True) == 0
    before = marker(run).read_bytes()
    assert not gpu(run)
    assert probe.check(run.root, task=TASK, compare_values=True) == 0
    assert 'different ordered copies 1 | igt5' in capsys.readouterr().out
    assert marker(run).read_bytes() == before
    assert probe.check(run.root, task=TASK, record=True, compare_values=True) == 0
    assert run.path.read_bytes() == state
    assert all(path.read_bytes() == data for path, data in originals.items())
    with monkeypatch.context() as ctx:
        ctx.setattr(ab, '_same_values', lambda *args: pytest.fail('Reading arrays during scheduling'))
        assert gpu(run) == {'igt5'}
    # An updated survey invalidates the earlier comparison before a claim.
    np.save(ab.survey_path(shared, HEAVY, LIGHT, 'igt5'), np.ones((2, 4)))
    assert not gpu(run)
    assert probe.check(run.root, task=TASK, record=True, compare_values=True) == 0
    assert not gpu(run)


def test_value_check_requires_one_task_and_rejects_a_changed_survey(run, monkeypatch):
    with pytest.raises(ValueError, match='--dataset'):
        probe.check(run.root, compare_values=True, record=True)
    shared = Path(run.settings()['shared_cache'])
    survey = ab.survey_path(shared, HEAVY, LIGHT, 'igt5')
    survey.parent.mkdir(parents=True, exist_ok=True)
    np.save(survey, np.full((2, 4), 2.0))
    compare = ab.different_copies

    def changed(*args):
        conflicts = compare(*args)
        np.save(survey, np.ones((2, 4), dtype=np.float32))
        return conflicts

    monkeypatch.setattr(ab, 'different_copies', changed)
    assert probe.check(run.root, task=TASK, compare_values=True, record=True) == 1
    assert not marker(run).exists()
    assert resources.order_check_hold(run.settings(), TASK)
    assert not gpu(run)


def test_order_check_routes_only_proven_builds_and_never_changes_a_view_or_claim(run):
    shared = Path(run.settings()['shared_cache'])
    files = [run.path, run.events, run.md, run.root / ledger.SETTINGS_NAME,
             *(shared / 'rep_cache' / TASK).iterdir()]
    before = {f: (f.stat().st_mtime_ns, f.read_bytes()) for f in files}
    assert not gpu(run)
    assert probe.check(run.root) == 0
    assert not marker(run).exists() and not gpu(run)
    assert probe.check(run.root, task=TASK, record=True) == 0
    assert set(json.loads(marker(run).read_text())) == {'survey', 'request_and_order'}
    assert gpu(run) == {'igt5', 'esmc'}
    assert all((marker(run).parent / f'{name}.npy').is_symlink()
               for name in views.required_views(TASK))
    assert before == {f: (f.stat().st_mtime_ns, f.read_bytes()) for f in files}
    run.worker_device = 'gpu'
    assert resources.worker_allows(run, run.row(TASK), 'reps', run.settings(), set())
    for name in ('esmc', 'igt5'):
        # The claim checks for copies arriving after submission. The worker
        # still needs to compare values before accepting either survey.
        survey = ab.survey_path(shared, HEAVY, LIGHT, name)
        survey.parent.mkdir(parents=True, exist_ok=True)
        np.save(survey, np.ones((2, 4)))
        assert name not in gpu(run)
    assert not resources.worker_allows(run, run.row(TASK), 'reps', run.settings(), set())
    run.worker_device = 'cpu'
    assert resources.worker_allows(run, run.row(TASK), 'reps', run.settings(), set())


def test_named_submissions_and_allocations_check_the_current_survey(run, monkeypatch, capsys):
    from slurm_scripts import papers_views, queue_ledgers as queue

    monkeypatch.setattr(queue, 'my_jobs', lambda strict: [])
    monkeypatch.setattr(queue, 'run', lambda *a, **kw: pytest.fail('Unexpected Slurm command'))
    with pytest.raises(ValueError, match='0 first builds'):
        papers_views._requests(queue, run.root, 1, gpu=True)
    assert probe.check(run.root, record=True) == 0
    papers_views.report(queue, run.root, [])
    output = capsys.readouterr().out
    assert '1 available on ARC CPU' in output
    assert '1 of the available builds can use HTC GPU' in output
    assert 'GPU-capable views requiring private builds' in output
    assert 'missing GPU-capable views' not in output
    jobs = papers_views._requests(queue, run.root, 1, gpu=True)
    assert jobs == papers_views._requests(queue, run.root, 1, gpu=False)
    assert TASK in papers_views._snapshot(queue, run.root, gpu=True, only_task=TASK)[2]
    for name in ('esmc', 'igt5'):
        survey = ab.survey_path(run.settings()['shared_cache'], HEAVY, LIGHT, name)
        survey.parent.mkdir(parents=True, exist_ok=True)
        np.save(survey, np.ones((2, 4)))
    assert not papers_views._snapshot(queue, run.root, gpu=True, only_task=TASK)[2]
    assert papers_views._requests(queue, run.root, 1, gpu=False) == jobs


def test_survey_key_never_authorizes_array_reuse(run):
    assert probe.check(run.root, record=True) == 0
    path = marker(run).parent / 'igt5.npy'
    data = dict(domain='antibody', heavy_seqs=HEAVY, light_seqs=LIGHT, reps={'igt5': np.load(path)})
    with pytest.raises(ValueError, match='ordered antibody inputs'):
        views.verify_loaded(path.parent, ['igt5'], data)


@pytest.mark.parametrize('alias', ['symlink', 'samefile'])
def test_gpu_rebuild_when_ordered_igt5_is_the_original(run, monkeypatch, alias):
    assert probe.check(run.root, record=True) == 0
    path = ab.survey_path(run.settings()['shared_cache'], HEAVY, LIGHT, 'igt5')
    path.parent.mkdir(parents=True, exist_ok=True)
    original = marker(run).parent / path.name
    if alias == 'symlink':
        path.symlink_to(original.resolve())
    else:
        path.write_bytes(original.read_bytes())
        same = Path.samefile
        monkeypatch.setattr(Path, 'samefile',
                            lambda p, other: same(original if p == path else p, other))
    assert 'igt5' in gpu(run)


def test_wrong_order_held_at_claim_and_new_check_releases_only_its_task(run, monkeypatch):
    from slurm_scripts import papers_views, queue_ledgers as queue

    monkeypatch.setattr(queue, 'my_jobs', lambda strict: [])
    assert probe.check(run.root, record=True) == 0
    with monkeypatch.context() as ctx:
        ctx.setattr(probe, '_sequences', lambda *_: (HEAVY[::-1], LIGHT))
        assert probe.check(run.root, record=True) == 1
    assert not gpu(run)
    assert not papers_views._snapshot(queue, run.root, gpu=False)[2]
    assert not papers_views._snapshot(queue, run.root, gpu=True)[2]
    assert run.claim('arc:42', 'host') is None
    assert run.stage_of(run.row(TASK), 'reps')['units']['reps']['attempts'] == 0
    assert probe.check(run.root, task=TASK, record=True) == 0
    assert gpu(run) == {'esmc', 'igt5'}
    assert papers_views._snapshot(queue, run.root, gpu=False)[2]


@pytest.mark.parametrize('damage', ['key', 'linked', 'source', 'order', 'settings', 'partial', 'retry'])
def test_damaged_or_obsolete_record_cannot_justify_gpu(run, damage):
    assert probe.check(run.root, record=True) == 0
    assert gpu(run) == {'igt5', 'esmc'}
    original = Path(run.settings()['shared_cache']) / 'rep_cache' / TASK
    if damage == 'key':
        content = json.loads(marker(run).read_text())
        content['survey'] = 'ab_' + 'a' * 16
        marker(run).write_text(json.dumps(content))
    elif damage == 'linked':
        target = marker(run).rename(run.root / 'other')
        marker(run).symlink_to(target)
    elif damage == 'source':
        np.save(original / 'igt5.npy', np.zeros((2, 4)))
    elif damage == 'order':
        (original / '_identity.json').write_text('{}')
    elif damage == 'settings':
        settings = run.settings()
        settings['n_outer_folds'] = 4
        (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    elif damage == 'partial':
        marker(run).write_text('{')
    elif damage == 'retry':
        run.stage_of(run.row(TASK), 'reps')['units']['reps']['attempts'] = 1
    assert not gpu(run)


@pytest.mark.parametrize('change', ['order', 'claimed', 'elsewhere', 'alias', 'earlier'])
def test_refuse_to_write_on_unverified_inputs_or_output(run, change, monkeypatch):
    target = run.root.parent / 'other'
    target.write_bytes(b'original')
    if change == 'order':
        monkeypatch.setattr(probe, '_sequences', lambda *a: (HEAVY[::-1], LIGHT))
    elif change == 'claimed':
        def claim(*args):
            with run.locked():
                run.row(TASK)['claim'] = {'job': 'arc:1', 'host': 'host', 'heartbeat': ledger.now()}
            return HEAVY, LIGHT
        monkeypatch.setattr(probe, '_sequences', claim)
    elif change in ('elsewhere', 'earlier'):
        settings = run.settings()
        if change == 'elsewhere':
            settings['cache_dir'] = settings['shared_cache']
        else:
            del settings['open_search_tasks']
        (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
        with pytest.raises(ValueError, match='new Papers run'):
            probe.check(run.root, record=True)
        assert not marker(run).exists()
        return
    else:
        marker(run).symlink_to(target)
    assert probe.check(run.root, record=True) == 1
    assert target.read_bytes() == b'original'
    assert not marker(run).exists() or marker(run).is_symlink()
    assert not gpu(run)


def test_inputs_are_local_only_even_when_a_loader_handles_a_missing_file(tmp_path, monkeypatch):
    import requests
    import antibody_baseline_survey as survey

    def skipped(task):
        assert os.environ['KIRBY_PAPERS_RUN'] == str(tmp_path.parent)
        assert os.environ['KIRBY_DATA_DIR'] == os.environ['KIRBY_CACHE_DIR'] == str(tmp_path)
        try:
            requests.get('https://invalid.invalid/')
        except ValueError:
            pass
        return {'heavy_seqs': HEAVY, 'light_seqs': LIGHT}

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'other')
    monkeypatch.setattr(requests.Session, 'request', lambda *a, **kw: pytest.fail('Network call'))
    monkeypatch.setattr(survey, 'load_dataset', skipped)
    with pytest.raises(ValueError, match='Missing cached'):
        probe._sequences(TASK, tmp_path)
    assert not (tmp_path / 'humanness').exists()
    (tmp_path / 'humanness').mkdir()
    with pytest.raises(ValueError, match='Missing cached'):
        probe._sequences(TASK, tmp_path)
    assert os.environ['KIRBY_PAPERS_RUN'] == 'other'
