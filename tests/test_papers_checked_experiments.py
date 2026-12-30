"""A separately checked experiment can open without changing any other switch."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from _papers_search_fixture import write_scores
from experiments.papers import ledger, plan
from slurm_scripts import papers_first_experiments as first
from test_papers_direct_inputs import example
from test_papers_paper2_start import december  # noqa: F401


@pytest.fixture
def checked(december, monkeypatch):
    live = december
    path = live.root / ledger.SETTINGS_NAME
    settings = live.settings()
    settings['experiments_search'] = 'pruned'
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(first.queue, 'my_jobs', lambda *, strict: [])
    monkeypatch.setattr(first.job_status, '_read', lambda *args, **kwargs: {})
    monkeypatch.setattr(first.report, '_worker_code', lambda *args: True)
    monkeypatch.setattr(first.papers_install, 'verify', lambda *args: 0)
    monkeypatch.setattr(first.papers_install, 'head', lambda *_: '1' * 40)
    task = first.checks.TASK
    run = first.checks.prepare(live.root)
    private = first.checks.see_every_kind.papers_ledger(run)
    paths = {}
    learned = example(task, 's01')[0]['folds'][0]['training_views']
    for key, step in first.EXPERIMENTS.items():
        item = private.stage_of(private.row(task), step)['units'][key]
        item.update(status='ok', rc=0, attempts=1)
        result, _ = example(task, key)
        result.update(dataset=task, result_status='ok')
        result['input_fingerprint'].update(n_samples=50, n_splits=5)
        records = [dict(training_views=deepcopy(learned), training_view_widths=dict.fromkeys(learned, 2048))
                   for _ in range(5)]
        if key == 'c04':
            result['per_fold'] = records
            result['distance_metric'] = 'manhattan'
            result['methods'] = {m: {'similarity': {'distance_metric': 'manhattan'}}
                                 for m in ('deeplift', 'lightgbm_gain', 'treeshap')}
        if key == 'c01':
            for name in learned:
                result[name] = {'profiles_by_fold': records}
        paths[key] = plan.result_file(run, step, task, key)
        paths[key].parent.mkdir(parents=True, exist_ok=True)
        paths[key].write_text(json.dumps(result))
    private.save()
    # Stub only the prediction details. Check the actual saved splits, views and ledger.
    def read(self, file, name, step, key):
        assert self.root == run
        return json.loads(file.read_text())

    monkeypatch.setattr(ledger.PapersLedger, 'read_result', read)
    live.load()
    write_scores(live.root, task, 'pruned', 3, winners=True)
    live.stage_of(live.row(task), 'search_pruned')['units']['search_f3'].update(status='ok', rc=0)
    live.save()
    return SimpleNamespace(live=live, settings=path, private=private, task=task, results=paths)


def test_only_names_verified_together_and_a_single_settings_write(checked, monkeypatch, capsys):
    live = checked.live
    files = [live.path, checked.private.path, *checked.results.values()]
    before = {path: path.read_bytes() for path in files}
    original = live.settings()
    writes = []
    store = first.paper_start.store_settings

    def record(path, proposed, previous):
        writes.append(deepcopy(proposed))
        return store(path, proposed, previous)

    monkeypatch.setattr(first.paper_start, 'store_settings', record)
    selected = ['c04', 's01']
    first.open_checked(live.root, selected)
    assert not writes and live.settings() == original
    out = capsys.readouterr().out
    assert 'C04 and S01 agree on inputs | matched 1 of 5' in out
    assert 'With selected experiments' in out and 'Preview only' in out
    assert 'C04 | 26 waiting | waiting for representations' in out
    assert 'S01 | 30 waiting | waiting for representations' in out
    for _ in range(2):
        first.open_checked(live.root, selected, apply=True)
    expected = {**original, 'early_experiments': {'paper2': ['c04'], 'paper3': ['s01']}}
    assert writes == [expected] and live.settings() == expected
    assert not expected['open']['paper2'] and not expected['open']['paper3']
    first.open_checked(live.root, ['c01'], apply=True)
    expected['early_experiments']['paper2'].append('c01')
    assert live.settings() == expected and len(writes) == 2
    assert all(path.read_bytes() == saved for path, saved in before.items())


@pytest.mark.parametrize('key', ['c01', 'c04', 's01'])
def test_single_result_checks_learnt_features_without_the_other_experiments(checked, key):
    for other, step in first.EXPERIMENTS.items():
        if key != other:
            checked.private.stage_of(checked.private.row(checked.task), step)['units'][other]['status'] = 'pending'
    checked.private.save()
    file = checked.results[key]
    data = json.loads(file.read_text())
    if key == 'c01':
        saved = data['graph_kernel']['profiles_by_fold']
    else:
        saved = data['per_fold' if key == 'c04' else 'folds']
    saved[3]['training_views']['graph_kernel']['values_sha256'] = '8' * 64
    file.write_text(json.dumps(data))
    before = checked.settings.read_bytes()
    with pytest.raises(ValueError, match='Different .*features'):
        first.open_checked(checked.live.root, [key], apply=True)
    assert before == checked.settings.read_bytes()


def test_c04_alone_can_proceed_without_a_result_for_c01_or_s01(checked):
    for key in ('c01', 's01'):
        stage = checked.private.stage_of(checked.private.row(checked.task), first.EXPERIMENTS[key])
        stage['units'][key].update(status='pending', rc=None, attempts=0)
    checked.private.save()
    first.open_checked(checked.live.root, ['c04'], apply=True)
    assert checked.live.settings()['early_experiments'] == {'paper2': ['c04']}


@pytest.mark.parametrize('failure', ['missing', 'split', 'skipped', 'unconfirmed',
                                     'worker', 'launch', 'during', 'interrupted', 'private'])
def test_no_partial_opening(checked, failure, monkeypatch):
    live = checked.live
    before = checked.settings.read_bytes()
    record = checked.results['s01']
    ledger_before = live.path.read_bytes()
    if failure == 'missing':
        record.rename(record.with_suffix('.saved'))
    if failure == 'skipped':
        data = json.loads(record.read_text())
        data['result_status'] = 'skipped'
        record.write_text(json.dumps(data))
    if failure == 'split':
        data = json.loads(record.read_text())
        data['direct_inputs']['splits'][3]['train_sha256'] = '7' * 64
        record.write_text(json.dumps(data))
    if failure == 'worker':
        monkeypatch.setattr(first.report, '_worker_code', lambda *args: False)
    if failure == 'launch':
        monkeypatch.setattr(first.report, '_active_code', lambda *args: False)
    if failure == 'unconfirmed':
        monkeypatch.setattr(first.job_status, '_checked_claims', lambda state: [
            ('arc', 'search_pruned', checked.task, 'search_f0', dict(attempts=1),
             'unconfirmed', 'no queue', '?', None)])
    if failure == 'during':
        before += b'\n'
        monkeypatch.setattr(first, 'workers', lambda *args: checked.settings.write_bytes(before))
    if failure == 'private':
        def change(*args):
            data = json.loads(record.read_text())
            data['revised'] = True
            record.write_text(json.dumps(data))
        monkeypatch.setattr(first, 'workers', change)
    if failure == 'interrupted':
        def interrupt(source, target):
            assert Path(target) == checked.settings
            raise OSError('Stopped before changing the settings')
        monkeypatch.setattr(first.paper_start.os, 'replace', interrupt)
    with pytest.raises((ValueError, OSError)):
        first.open_checked(live.root, ['c04', 's01'], apply=True)
    assert checked.settings.read_bytes() == before and live.path.read_bytes() == ledger_before


def test_unknown_experiments_and_duplicate_requests_do_not_change_anything(checked):
    for keys in ([], ['c02'], ['s01', 's01'], ['c01', 'opig_moleculeace_cliff_check']):
        with pytest.raises(ValueError, match='each requested'):
            first.proposal(checked.live, keys)


@pytest.mark.parametrize('extra', [
    ['--run=/different/run'], ['--run', '/different/run'], ['--only', 'c01'], ['--on', 'c01']
])
def test_repeated_options_cannot_change_a_request(monkeypatch, extra):
    monkeypatch.setattr(first.papers_install, 'protect_worker', lambda *_: pytest.fail('acquired lock'))
    with pytest.raises(SystemExit) as exc:
        first.main(['--run', '/chosen/run', '--only', 'c04', 's01', *extra, '--apply'])
    assert exc.value.code == 2


def test_read_only_selects_the_requested_run(monkeypatch, tmp_path):
    requests = []
    monkeypatch.setattr(first, 'open_checked',
                        lambda path, keys, *, apply, moleculeace: requests.append((path, keys, apply, moleculeace)))
    first.main(['--run', str(tmp_path), '--only', 'c04', 's01'])
    assert requests == [(tmp_path, ['c04', 's01'], False, None)]


def test_interactive_check_compares_the_same_inputs_as_the_audit(checked):
    status = first.checks.see_every_kind.paper_status
    job = checked.task, 'paper3', 's01'
    assert status(checked.private, *job)[0] == 'FINISHED'
    path = checked.results['c04']
    distance = json.loads(path.read_text())
    distance['per_fold'][0]['training_views']['graph_kernel']['values_sha256'] = '8' * 64
    path.write_text(json.dumps(distance))
    with pytest.raises(ValueError, match='Different training features'):
        status(checked.private, *job)


@pytest.fixture
def benchmark(checked, tmp_path, monkeypatch):
    """Use real checks for all thirty inputs. Only the completed example score is stubbed."""
    from experiments.papers import moleculeace_check as mc
    from experiments.papers.paper3_results import MOLECULEACE_TARGETS

    inputs = tmp_path / 'sources'
    inputs.mkdir()
    for i, target in enumerate(sorted(MOLECULEACE_TARGETS)):
        (inputs / (target + '.csv')).write_text(
            'smiles,y [pEC50/pKi],cliff_mol\n' + 'C,1.0,0\n' * (1623 + int(i < 24)))
    private = tmp_path / 'moleculeace'
    isolated = mc.prepare(checked.live.root, private, inputs)
    result = plan.result_file(private, 'paper3', mc.NAME, mc.UNIT)
    result.write_text('{"checked":true}')
    with isolated.locked():
        isolated.finish_unit(mc.NAME, 'paper3', mc.UNIT, 'ok', rc=0)
    # This test exercises opening experiments. The real score reader runs in
    # test_papers_moleculeace_check with all 150 training folds.
    def read(current):
        saved = current.settings()
        mc.check_plan(current, saved)
        if not json.loads(result.read_bytes())['checked']:
            raise ValueError('Check the example result')
        return saved['moleculeace_check']

    monkeypatch.setattr(mc, 'verified_comparison', read)
    return SimpleNamespace(root=private, files=private / 'comparisons' / 'moleculeace_benchmark',
                           destination=checked.live.root / 'comparisons' / 'moleculeace_benchmark',
                           result=result, key=mc.UNIT, name=mc.NAME)


def test_one_preview_includes_checked_inputs_without_publishing_them(checked, benchmark, capsys):
    live, b = checked.live, benchmark
    old = live.settings()
    selected = ['c04', 's01', b.key]
    before = {p: p.read_bytes() for p in (live.path, checked.settings, b.result)}
    first.open_checked(live.root, selected, moleculeace=b.root)
    message = capsys.readouterr().out
    assert 'MoleculeACE | ready now 0 | after opening 1' in message
    assert not b.destination.exists()
    assert before == {p: p.read_bytes() for p in before}
    first.open_checked(live.root, selected, moleculeace=b.root, apply=True)
    expected = {**old, 'early_experiments': {'paper2': ['c04'], 'paper3': ['s01', b.key]}}
    assert live.settings() == expected
    assert live.path.read_bytes() == before[live.path]
    assert b.result.read_bytes() == before[b.result]
    assert not plan.result_file(live.root, 'paper3', b.name, b.key).exists()
    assert len(list(b.destination.glob('*.csv'))) == 30
    step = live.stage_of(live.row(b.name), 'paper3')
    assert live.runnable_units(live.row(b.name), step) == [b.key]
    unchanged = [checked.settings, *b.destination.iterdir()]
    stamps = {p: p.stat().st_mtime_ns for p in unchanged}
    first.open_checked(live.root, selected, moleculeace=b.root, apply=True)
    assert {p: p.stat().st_mtime_ns for p in unchanged} == stamps


def test_moleculeace_alone_does_not_check_or_select_herg(checked, benchmark, monkeypatch):
    monkeypatch.setattr(first.checks, 'prepare', lambda *a, **kw: pytest.fail('hERG Ki requested'))
    first.open_checked(checked.live.root, [benchmark.key], moleculeace=benchmark.root, apply=True)
    assert checked.live.settings()['early_experiments'] == {'paper3': [benchmark.key]}


@pytest.mark.parametrize('problem', ['csv', 'score', 'changed', 'different_source', 'worker',
                                      'missing_path', 'missing_name', 'interrupted'])
def test_evidence_for_every_requested_experiment_before_opening(checked, benchmark, monkeypatch, problem):
    live, b = checked.live, benchmark
    before = {p: p.read_bytes() for p in (checked.settings, live.path, *checked.results.values())}
    selected = ['c04', 's01', b.key]
    check = b.root
    if problem == 'csv':
        next(b.files.glob('*.csv')).write_text('other')
    elif problem == 'score':
        b.result.write_text('{"checked":false}')
    elif problem == 'changed':
        monkeypatch.setattr(first, 'workers', lambda *a: b.result.write_text('{"checked":true,"extra":1}'))
    elif problem == 'different_source':
        monkeypatch.setattr(first, 'workers', lambda *a: next(b.files.glob('*.csv')).write_text('other'))
    elif problem == 'worker':
        monkeypatch.setattr(first.report, '_active_code', lambda *a: False)
    elif problem == 'missing_path':
        check = None
    elif problem == 'missing_name':
        selected.remove(b.key)
    elif problem == 'interrupted':
        def stop(*args):
            raise OSError('copy interrupted')
        monkeypatch.setattr(first.moleculeace_check.shutil, 'copyfile', stop)
    with pytest.raises((ValueError, OSError)):
        first.open_checked(live.root, selected, moleculeace=check, apply=True)
    assert not b.destination.exists()
    assert {p: p.read_bytes() for p in before} == before


def test_a_detached_checkout_cannot_open_work(checked, monkeypatch):
    def rejected(*args):
        raise ValueError('Use the production branch')
    monkeypatch.setattr(first.papers_install, 'verify', rejected)
    before = checked.settings.read_bytes()
    with pytest.raises(ValueError, match='production branch'):
        first.open_checked(checked.live.root, ['c04'], apply=True)
    assert checked.settings.read_bytes() == before


@pytest.mark.parametrize('args', [
    ['--only', 's01', '--moleculeace-check', 'example'],
    ['--only', 'opig_moleculeace_cliff_check'],
    ['--only', 'opig_moleculeace_cliff_check', '--moleculeace-check', 'a', '--moleculeace-check', 'b']
])
def test_cli_requires_explicit_benchmark_and_one_directory(args, monkeypatch):
    monkeypatch.setattr(first.papers_install, 'protect_worker', lambda *a: pytest.fail('acquired lock'))
    with pytest.raises(SystemExit) as exc:
        first.main(['--run', '/chosen/run', *args, '--apply'])
    assert exc.value.code == 2


def test_reconnect_after_input_copy_does_not_repeat_or_replace_it(checked, benchmark, monkeypatch):
    live, b = checked.live, benchmark
    before = checked.settings.read_bytes(), live.path.read_bytes()
    keys = ['c04', 's01', b.key]

    def interrupt(*args):
        raise OSError('settings interrupted')

    with monkeypatch.context() as change:
        change.setattr(first.paper_start, 'store_settings', interrupt)
        with pytest.raises(OSError, match='settings interrupted'):
            first.open_checked(live.root, keys, moleculeace=b.root, apply=True)
    assert (checked.settings.read_bytes(), live.path.read_bytes()) == before
    assert len(list(b.destination.glob('*.csv'))) == 30
    stamps = {p: first.audit._stamp(p) for p in b.destination.iterdir()}
    first.open_checked(live.root, keys, moleculeace=b.root, apply=True)
    assert live.settings()['early_experiments'] == {'paper2': ['c04'], 'paper3': ['s01', b.key]}
    assert {p: first.audit._stamp(p) for p in b.destination.iterdir()} == stamps


def test_first_experiments_cli_passes_only_the_named_selection(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(first, 'open_checked',
                        lambda *a, **kw: calls.append((a, kw)))
    keys = ['c04', 's01', 'opig_moleculeace_cliff_check']
    private = tmp_path / 'private example'
    first.main(['--run', str(tmp_path), '--only', *keys, '--moleculeace-check', str(private)])
    assert calls == [((tmp_path, keys), dict(moleculeace=private, apply=False))]


@pytest.mark.parametrize('source', ['result', 'one_method', 'missing', 'launch'])
def test_c04_requires_the_same_distance_in_the_verified_example_and_worker(checked, monkeypatch, source):
    path = checked.results['c04']
    data = json.loads(path.read_text())
    if source == 'result':
        data['distance_metric'] = 'cosine'
    elif source == 'one_method':
        data['methods']['deeplift']['similarity']['distance_metric'] = 'cosine'
    elif source == 'missing':
        del data['methods']['treeshap']['similarity']['distance_metric']
    else:
        monkeypatch.setenv('KIRBY_DISTANCE_METRIC', 'cosine')
    path.write_text(json.dumps(data))
    before = checked.settings.read_bytes()
    with pytest.raises(ValueError, match='C04 distance'):
        first.open_checked(checked.live.root, ['c04'], apply=True)
    assert checked.settings.read_bytes() == before
