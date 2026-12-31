"""Isolated Paper 2 Crop checks. All fit limits, seeds and folds here are test inputs."""
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import audit, crop_bakeoff, crop_data, crop_fit, crop_sweep, ledger, plan, worker
from experiments.papers import model_sweep as sweep


DIRECT, VECTOR = 'ucr_crop', 'ucr_crop_tabular'
QUANT = dict(n_estimators=200, max_features=0.2, interval_depth=6, quantile_divisor=4)
RF = dict(n_estimators=100, max_features='sqrt')
DISTANCE = dict(distance='squared_euclidean', tie='source_position')


def request(model, settings, view='raw', view_settings=None, split='archive'):
    archive = split == 'archive'
    partition = {} if archive else dict(split_seed=42, n_folds=5, fold=0)
    return dict(model=model, view=view, split=split, seed=42, view_seed=42, fit_limit_seconds=120,
                preprocessing='identity' if archive else 'training_mean_sd',
                configuration=dict(model=deepcopy(settings), view=view_settings or {},
                                   partition=partition))


def fixtures():
    from experiments.papers import crop_additions
    short = dict(QUANT, n_estimators=2, quantile_divisor=8)
    observed = request('quant_386', short, split='unique_sequence')
    delta = request('quant_386', short, 'diff1', dict(boundary=0), 'unique_sequence')
    cases = {
        'direct': (DIRECT, request('quant', QUANT)),
        'distance': (DIRECT, request('knn1_ed', DISTANCE)),
        'statistics': (VECTOR, request('random_forest', RF, 'tsf_set')),
        'observations': (VECTOR, request('random_forest', RF, 'raw')),
        'quantiles': (VECTOR, request('random_forest', RF, 'quant',
                                      dict(interval_depth=6, quantile_divisor=4))),
        'signatures': (VECTOR, request('random_forest', RF, 'signatures',
                                       dict(depth=4, window_depth=3))),
        'individual': (DIRECT, request('quant', dict(QUANT, n_estimators=2), split='individual')),
        'grouped': (VECTOR, request('random_forest', dict(RF, n_estimators=2), 'tsf_set',
                                    split='unique_sequence')),
        'sequence_by_values': (DIRECT, observed),
        'vector_by_id': (VECTOR, request('rf', dict(RF, n_estimators=2), 'tsf_set',
                                        split='individual')),
        'historical': (DIRECT, dict(request('bakeoff_QUANT', dict(crop_bakeoff.candidates())[
            'bakeoff_QUANT']), seed=0)),
        'scaled_ed': (DIRECT, request('knn1_ed', DISTANCE, 'z_normalized', dict(ddof=0, constant='zero'))),
        'sample_sd_ed': (DIRECT, request('knn1_ed', DISTANCE, 'z_normalized', dict(ddof=1, constant='zero'))),
        'catch22': (VECTOR, request('random_forest', RF, 'catch22', dict(undefined='nan'))),
        **{f'patches_{label}': (VECTOR, dict(request(
            'random_forest', dict(RF, n_estimators=200), 'catch22_plus',
            dict(boundaries=bounds, ddof=0, pycatch22='0.4.5')), seed=0))
           for label, bounds in (('longer_first', [0, 6, 12, 18, 24, 30, 36, 41, 46]),
                                 ('integer', [i * 46 // 8 for i in range(9)]))},
        'difference_by_values': (DIRECT, delta),
        'whole_difference': (DIRECT, crop_additions.request(observed, 'diff1', dict(boundary=0), budget=2)),
        'whole_observed': (DIRECT, crop_additions.request(delta, 'raw', {}, budget=1)),
        'conditional_recovery': (DIRECT, crop_additions.request(
            observed, 'recovery', dict(drop=.1, include_available=True), budget=2)),
    }
    for name, previous in TRAIN_CASES.items():
        task, fit = cases[previous]
        cases[name] = task, dict(deepcopy(fit), split=crop_data.TRAIN_SPLIT)
    return cases


TRAIN_CASES = dict(archive_train_raw='sequence_by_values',
                   archive_train_diff1='difference_by_values',
                   archive_train_whole='whole_difference',
                   archive_train_recovery='conditional_recovery',
                   archive_train_tsf='vector_by_id')


@pytest.fixture(autouse=True)
def registration(monkeypatch):
    for task, adapter in crop_sweep.ADAPTERS.items():
        if task not in sweep.ADAPTERS:
            if os.environ.get('KIRBY_CROP_REQUIRE_REGISTERED'):
                pytest.fail(f'No shared Crop registration for {task}')
            monkeypatch.setitem(sweep.ADAPTERS, task, adapter)
        assert sweep.ADAPTERS[task] is adapter


def settings_for(task, *fits):
    return {sweep.STEP: {task: {'fits': list(fits)}}}


def test_planned_identities():
    fits = [f for task, f in fixtures().values() if task == DIRECT]
    same = deepcopy(fits[0])
    with pytest.raises(ValueError, match='Duplicate fit'):
        sweep.units(DIRECT, settings_for(DIRECT, *fits, same))
    fits.extend([dict(same, seed=43), dict(same, view_seed=43), dict(same, fit_limit_seconds=121),
                 dict(same, view='savgol', configuration=dict(same['configuration'], view={'window': 11})),
                 request('quant', dict(QUANT, n_estimators=201))])
    individual = fits[2]
    for param in ('fold', 'n_folds', 'split_seed'):
        changed = deepcopy(individual)
        changed['configuration']['partition'][param] += 1
        fits.append(changed)
    planned = sweep.units(DIRECT, settings_for(DIRECT, *fits))
    assert len(planned) == len(fits)
    assert all(not spec['lower_is_better'] and spec['metric'] == 'accuracy'
               and spec['comparison']['input'] == 'sequence' for spec in planned.values())
    vector = sweep.units(VECTOR, settings_for(VECTOR, request('random_forest', RF)))
    assert set(planned).isdisjoint(vector)
    assert next(iter(vector.values()))['comparison']['input'] == 'vector'


@pytest.mark.parametrize('task,change', [
    (VECTOR, {}), (DIRECT, dict(model='random_forest')), (DIRECT, dict(view='signatures')),
    (DIRECT, dict(view='unknown')), (DIRECT, dict(configuration={})), (DIRECT, dict(seed=True)),
    (DIRECT, dict(preprocessing='training_mean_sd')), (DIRECT, dict(split='unique_sequence')),
    (DIRECT, dict(fit_limit_seconds=0)), (DIRECT, dict(fit_limit_seconds=float('inf'))),
    (DIRECT, dict(seed=-1)), (DIRECT, dict(script='other')), (DIRECT, dict(seed=2**32)),
    (DIRECT, dict(view_seed=-1)), (DIRECT, dict(view_seed=2**32))])
def test_reject_unplanned_settings(task, change):
    with pytest.raises(ValueError):
        sweep.units(task, settings_for(task, dict(request('quant', QUANT), **change)))


@pytest.fixture
def closed(tmp_path, monkeypatch, capsys):
    base = os.environ.get('KIRBY_CROP_CHECK_DIR')
    root = Path(tempfile.mkdtemp(prefix='ledger_', dir=base)) if base else tmp_path
    source = root / 'source'
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', root / 'CURRENT_PAPERS')
    monkeypatch.setattr(worker.L_mod, 'refresh_live_jobs', lambda **kw: False)
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: None)
    for key in ('KW_RUNNER_CMD', 'KIRBY_VIEW_REQUEST'):
        monkeypatch.delenv(key, raising=False)
    st = ledger.default_settings(source / 'cache', None)
    st[sweep.STEP] = {t: dict(fits=[f for task, f in fixtures().values() if t == task])
                      for t in (DIRECT, VECTOR)}
    assert not any(st['open'].values()) and st['experiments_search'] is None
    rows = dict(plan.sweep_rows(st))
    assert rows.keys() == {sweep.PREFIX+t for t in st[sweep.STEP]}
    ledger.PapersLedger(source).init(rows, st, pointer=False)
    capsys.readouterr()
    for task, options in st[sweep.STEP].items():
        step, = rows[sweep.PREFIX+task]['stages']
        units = sweep.units(task, st)
        assert step['name'] == sweep.STEP and step['units'].keys() == units.keys()
        assert [crop_sweep.specification(task, f) for f in options['fits']] == list(units.values())
        ledger.main(['--run', str(source), 'sweep-report', task])
        reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert {r['unit']: r['spec'] for r in reports} == units
        assert all(r['status'] == 'missing' and r['review_id'] is None for r in reports)
    return source, root / 'smoke', st


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def isolate(closed, case, capsys):
    source, target, st = closed
    task, fit = fixtures()[case]
    normal, = [k for k, s in sweep.units(task, st).items() if s == crop_sweep.specification(task, fit)]
    args = ['--run', str(target), 'sweep-smoke', '--source', str(source),
            '--task', task, '--unit', normal]
    ledger.main(args)
    check = ledger.PapersLedger(target)
    check.load()
    name, key = sweep.check_smoke(check, check.settings())
    assert f'--dataset {name} --unit {key}' in capsys.readouterr().out
    assert name == sweep.PREFIX+task and key not in sweep.units(task, st)
    assert sweep.units(task, check.settings()) == {key: sweep.units(task, st)[normal]}
    assert [k for k, opened in check.settings()['open'].items() if opened] == [sweep.STEP]
    assert check.settings()['experiments_search'] is None
    assert audit.run(target, verify=True) == 0
    return check, name, task, normal, key


def test_closed_and_duplicate_worker(closed, capsys, monkeypatch):
    source, target, st = closed
    check, name, task, normal, key = isolate(closed, 'statistics', capsys)
    with pytest.raises(ValueError):
        worker.command_for(name, check.row(name), sweep.STEP, normal, source)
    with pytest.raises(ValueError):
        worker.command_for(name, check.row(name), 'reps', 'reps', target)
    with pytest.raises(FileExistsError):
        ledger.make_sweep_smoke(source, target, task, normal)
    monkeypatch.setattr(worker.L_mod, 'job_alive', lambda *args: True)
    with check.locked():
        assert check.start_unit(name, sweep.STEP, key, 'first', 'local')
    other = ledger.PapersLedger(target)
    with other.locked():
        assert not other.start_unit(name, sweep.STEP, key, 'second', 'local')
        work = other.stage_of(other.row(name), sweep.STEP)['units'][key]
        assert work['job'] == 'first' and work['attempts'] == 1
    assert sweep.comparison(source, task, st)[0]['status'] == 'missing'


def test_interrupted_worker_report(closed, capsys):
    source, target, st = closed
    before = snapshot(source)
    check, name, task, normal, key = isolate(closed, 'statistics', capsys)
    rc = worker.main(['--run', str(target), '--dataset', name, '--unit', key, '--stage', sweep.STEP,
                      '--max-units', '1', '--no-sync', '--unit-timeout', '0.05'])
    check.load()
    unit = check.stage_of(check.row(name), sweep.STEP)['units'][key]
    assert rc == 1 and unit['status'] == 'failed' and unit['attempts'] == 1, unit
    assert check.row(name)['claim'] is None
    capsys.readouterr()
    ledger.main(['--run', str(target), 'sweep-report', task])
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'missing' and report['ledger_status'] == 'failed'
    assert report['review_id'] is report['heldout_score'] is report['seconds'] is None
    assert not sweep.result_file(target, task, key).exists()
    assert snapshot(source) == before and not ledger.CURRENT_PAPERS_FILE.exists()


def test_interrupt_restart_key_and_lock(tmp_path, monkeypatch):
    st = settings_for(VECTOR, request('random_forest', RF))
    (key, spec), = sweep.units(VECTOR, st).items()
    result = sweep.result_file(tmp_path, VECTOR, key)
    result.parent.mkdir(parents=True)
    encoded = json.dumps(spec)
    with pytest.raises(ValueError, match='unit'):
        crop_fit.main(VECTOR, encoded, result.with_name('fit__' + '0'*64 + '.json'))
    with pytest.raises(ValueError, match='settings'):
        crop_fit.main(VECTOR, json.dumps(dict(spec, lower_is_better=True)), result)
    with result.with_suffix('.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            crop_fit.main(VECTOR, encoded, result)
    monkeypatch.setattr(crop_fit, 'fit', lambda spec: (.25, {'y_pred': np.array([1])}))
    publish = crop_fit._publish
    def interrupt(path, writer):
        if path == result:
            raise KeyboardInterrupt
        publish(path, writer)
    monkeypatch.setattr(crop_fit, '_publish', interrupt)
    with pytest.raises(KeyboardInterrupt):
        crop_fit.main(VECTOR, encoded, result)
    assert result.with_suffix('.npz').exists() and not result.exists()
    assert sweep.comparison(tmp_path, VECTOR, st)[0]['status'] == 'missing'
    monkeypatch.setattr(crop_fit, '_publish', publish)
    monkeypatch.setattr(crop_fit, 'fit', lambda spec: (.5, {'y_pred': np.array([2])}))
    crop_fit.main(VECTOR, encoded, result)
    record = json.loads(result.read_text())
    sweep.validate(record, VECTOR, key, st)
    with np.load(result.with_suffix('.npz'), allow_pickle=False) as evidence:
        assert list(evidence['y_pred']) == [2]
    with pytest.raises(FileExistsError):
        crop_fit.main(VECTOR, encoded, result)
    assert sweep.comparison(tmp_path, VECTOR, st)[0]['status'] == 'ok'
    for change in (dict(heldout_score=None), dict(seconds=-1), dict(spec=dict(spec, seed=88)),
                   dict(result_status='failed'), dict(extra=0), dict(heldout_score=float('nan'))):
        result.write_text(json.dumps(dict(record, **change)))
        assert sweep.comparison(tmp_path, VECTOR, st)[0]['status'] == 'invalid'
    with pytest.raises(ValueError):
        sweep.validate(record, VECTOR, key, settings_for(VECTOR, dict(request('random_forest', RF), seed=88)))


def test_timeout_and_invalid_score(tmp_path, monkeypatch):
    for limit, expected, fake in ((.025, TimeoutError, lambda spec: time.sleep(.5)),
                                  (1., ValueError, lambda spec: (1.1, {}))):
        st = settings_for(DIRECT, dict(request('quant', QUANT), fit_limit_seconds=limit))
        (key, spec), = sweep.units(DIRECT, st).items()
        output = sweep.result_file(tmp_path, DIRECT, key)
        output.parent.mkdir(exist_ok=True, parents=True)
        monkeypatch.setattr(crop_fit, 'fit', fake)
        with pytest.raises(expected):
            crop_fit.main(DIRECT, json.dumps(spec), output)
        failure, = output.parent.glob(key+'.*.failure')
        assert expected.__name__ in json.loads(failure.read_text())['error']
        assert sweep.comparison(tmp_path, DIRECT, st)[0]['status'] == 'missing'
        assert not output.exists()


def test_validate_features_and_probability_order():
    values = np.array([[2., 0.], [4., 0.]])
    crop_fit._features(values, values[:1], ['a', 'b'], 'vector', 2, 1, False)
    for names in (['a'], ['', 'b'], ['b', 'b']):
        with pytest.raises(ValueError):
            crop_fit._features(values, values[:1], names, 'vector', 2, 1, False)
    p = np.zeros((1, 24))
    p[0, :2] = .5
    order = dict(prediction_order=[1, 0, *range(2, 24)])
    crop_fit._check_proba(p, [1], order)
    java = dict(probability_source='Java', prediction_rule='predict')
    crop_fit._check_proba(p, [1], java)
    crop_fit._check_proba(p, [2], dict(estimator='SVC', prediction_rule='predict'))
    for info in (java, dict(estimator='LGBMClassifier', prediction_rule='predict')):
        with pytest.raises(ValueError, match='disagree'):
            crop_fit._check_proba(p, [2], info)
    for invalid, info in ((p, {}), (p[:, :-1], order), (p*2, order), (p*np.nan, order),
                          (p, dict(prediction_order=[1]*24))):
        with pytest.raises(ValueError):
            crop_fit._check_proba(invalid, [1], info)


def test_fold_view_training_labels_and_order():
    # Nonconsecutive indices would fail if the labels were indexed twice.
    rng = np.random.default_rng(28)
    values = rng.normal(size=(244, 46, 1)).astype('float32')
    data = SimpleNamespace(X=values, y=np.arange(244) % 24, groups=np.arange(244),
                           digest=crop_data.ARCHIVE_DIGEST)
    train, test = np.arange(4, 244)[::-1], np.array([2, 1, 3, 0])
    spec = crop_sweep.specification(VECTOR, request(
        'random_forest', RF, 'ed_medoid', dict(inner_folds=2, inner_seed=12), 'unique_sequence'))
    view = crop_fit.FoldView(spec, data, dict(max_feature_matrix_gb=1))
    a, b = view(train, test, data.y[train])
    assert a.shape == (240, 24) and b.shape == (4, 24)
    original = deepcopy((view.names, view.scaling, view.info))
    data.y[test] = 22
    aa, bb = view(train, test, data.y[train])
    np.testing.assert_array_equal(aa, a)
    np.testing.assert_array_equal(bb, b)
    assert (view.names, view.scaling, view.info) == original
    data.X[test[0]] = 4e3
    aa, bb = view(train, test[::-1], data.y[train])
    assert (view.names, view.scaling, view.info) == original
    np.testing.assert_array_equal(aa, a)
    np.testing.assert_array_equal(bb[:-1], b[:0:-1])
    assert not np.array_equal(b[0], bb[-1])
    for tr, te, y in [(train, test, data.y), (train, test + 4, data.y[train]),
                      (train, [-1], data.y[train]), (train, [3, 3], data.y[train])]:
        with pytest.raises(ValueError, match='disjoint'):
            view(tr, te, y)
    data.groups[test[0]] = data.groups[train[0]]
    with pytest.raises(ValueError, match='grouped fold'):
        view(train, test, data.y[train])


def test_undefined_policy_checks_values_before_fitting(monkeypatch):
    from experiments.papers import crop_views, crop_models
    fit = request('knn1', dict(crop_models.candidates('vector'))['knn1'], 'catch22',
                  dict(undefined='nan'))
    spec = crop_sweep.specification(VECTOR, fit)
    rng = np.random.default_rng(902)
    x = rng.standard_normal((48, 46, 1)).astype('float32')
    data = SimpleNamespace(X=x, y=np.arange(len(x)) % 24, ids=np.arange(len(x)).astype(str),
                           digest=crop_data.ARCHIVE_DIGEST, train=np.arange(len(x)) < 24,
                           groups=np.arange(len(x)))
    monkeypatch.setenv('KIRBY_JOB_MEMORY_GB', '8')
    monkeypatch.setattr(crop_data, 'load', lambda: data)
    value = np.ones((24, 1))
    monkeypatch.setattr(crop_views, 'transform', lambda *a, **k: (value, value, ['test'], {}))
    score, evidence = crop_fit.fit(spec)
    assert 0 <= score <= 1 and evidence['y_pred'].shape == (24,)
    value[0, 0] = np.nan
    with pytest.raises(ValueError, match='requires finite features'):
        crop_fit.fit(spec)


def test_fold_view_cache_and_failure(tmp_path):
    from kirby.find_best_hybrid import _cache_root_override, _precompute_fold_reps

    data = SimpleNamespace(X=np.random.default_rng(32).normal(size=(240, 46, 1)).astype('float32'),
                           y=np.arange(240) % 24, groups=np.arange(240), digest=crop_data.ARCHIVE_DIGEST)
    spec = crop_sweep.specification(VECTOR, request('random_forest', RF, 'tsf_set', split='individual'))
    view = crop_fit.FoldView(spec, data, dict(max_feature_matrix_gb=1))
    raw = crop_fit.FoldView(crop_sweep.specification(DIRECT, request(
        'quant', QUANT, split='individual')), data, None)
    assert view.rep_factories_id != raw.rep_factories_id
    for update in (dict(view_seed=8), dict(preprocessing='identity'), dict(view='raw')):
        assert view.rep_factories_id != crop_fit.view_identity(dict(spec, **update))
    calls = []
    failures = []
    def good(tr, va, y):
        calls.append((len(tr), len(va)))
        np.testing.assert_array_equal(y, data.y[tr])
        return view(tr, va, y)
    def bad(tr, va, y):
        if len(calls) == 2:
            raise MemoryError('attempted 21 features in test')
        return view(tr, va, y)
    def run(factories):
        return _precompute_fold_reps(
            factories, data.y, data.groups, 5, 42, verbose=False, dataset_name=VECTOR,
            factory_ids={'tsf_set': view.rep_factories_id}, task_type='classification',
            input_kind='per_series', view_failures=failures)
    with _cache_root_override(tmp_path / 'cache'):
        start = time.monotonic()
        first, folds = run({'tsf_set': good})
        elapsed = time.monotonic() - start
        assert len(calls) == 5 and not failures
        start = time.monotonic()
        cached, _ = run({'tsf_set': good})
        print(json.dumps(dict(synthetic_samples=len(data.y), folds=len(folds), cold_seconds=elapsed,
                              cached_seconds=time.monotonic() - start)))
        assert len(calls) == 5 and not failures
        for i, (tr, va) in enumerate(folds):
            sequence = raw(tr, va, data.y[tr])
            for x, z, a in zip(first[i]['tsf_set'], cached[i]['tsf_set'], sequence):
                np.testing.assert_array_equal(x, z)
                assert x.shape == (len(a), 21) and a.shape[1:] == (46, 1)
        calls.clear()
        # No cache for the two diagnostic names. A failure on one fold must
        # leave the other complete view available on all five folds.
        remaining, _ = run({'working': good, 'broken': bad})
        assert len(failures) == 1 and failures[0][:2] == ('broken', 1)
        assert '21 features' in failures[0][2]
        assert all(set(v) == {'working'} for v in remaining.values())


@pytest.mark.skipif(not os.environ.get('KIRBY_BENCHMARKS_DIR'), reason='Needs the UCR Crop archive')
@pytest.mark.parametrize('case', fixtures())
def test_real_worker(case, closed, capsys):
    if case == 'historical' and not os.environ.get('KIRBY_CROP_BAKEOFF_PYTHON'):
        pytest.skip('Requires the historical Python interpreter and torch 2.2.0')
    if case.startswith('patches_') and not os.environ.get('KIRBY_CROP_TEST_PATCHES'):
        pytest.skip('Requires the isolated pycatch22 0.4.5 installation')
    _checked_worker(case, closed, capsys, crop_data.load_for_split(fixtures()[case][1]['split']))


def _checked_worker(case, closed, capsys, data):
    source, target, st = closed
    before = snapshot(source)
    check, name, task, normal, key = isolate(closed, case, capsys)
    worker.main(['--run', str(target), '--dataset', name, '--unit', key, '--stage', sweep.STEP,
                 '--max-units', '1', '--no-sync', '--unit-timeout', '135'])
    check.load()
    unit = check.stage_of(check.row(name), sweep.STEP)['units'][key]
    assert unit['status'] == 'ok', (target, unit)
    assert audit.run(target, verify=True) == 0
    capsys.readouterr()
    ledger.main(['--run', str(target), 'sweep-report', task])
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == report['ledger_status'] == 'ok' and report['review_id'] is None
    path = sweep.result_file(target, task, key)
    result = json.loads(path.read_text())
    sweep.validate(result, task, key, check.settings())
    with pytest.raises(ValueError):
        sweep.validate(result, task, normal, st)
    with pytest.raises(ValueError):
        sweep.validate(result, task, key, st)
    from experiments.papers import crop_evidence
    spec, meta, score = crop_evidence._read_result(path, data)
    assert score == report['heldout_score'] and report['unit'] == key
    assert 0 <= score <= 1 and 0 < report['seconds'] <= spec['fit_limit_seconds']
    assert meta['train_shape'][1:] == meta['test_shape'][1:]
    assert meta['runtime']['files']['experiments.papers.crop_fit']['path'] == str(crop_sweep.Crop.SCRIPT)
    assert meta['rep_factories_id'] == crop_fit.view_identity(spec)
    if 'augmentation' in spec['configuration']:
        record = meta['view']['augmentation']
        assert record['selected_indices'] == ([0] if case == 'whole_observed' else [0, 1])
        assert meta['test_shape'][1:] == [46, 3]
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as arrays:
        assert meta['evidence_sha256'] == crop_fit.evidence_digests(arrays)
        names = arrays['feature_names']
        assert len(set(names)) == len(names) == meta['train_shape'][-1]
    if spec['split'] == 'archive':
        assert meta['repeats_in_training'] == 2753 and not meta['preprocessing']
        if case == 'historical':
            assert meta['model']['versions']['aeon'] == '0.6.0'
            assert meta['model']['child_peak_rss_bytes'] > 0
    else:
        assert set(meta['preprocessing']) == {'mean', 'sd'}
        if spec['split'] in crop_data.GROUPED_SPLITS:
            assert not meta['repeats_in_training']
        if spec['split'] == crop_data.TRAIN_SPLIT:
            assert meta['train_shape'][0] + meta['test_shape'][0] == 7200
            assert spec['comparison']['training_sha256'] == crop_data.TRAIN_DIGEST
            with np.load(path.with_suffix('.npz'), allow_pickle=False) as saved:
                ids = np.concatenate((saved['train_ids'], saved['test_ids']))
                np.testing.assert_array_equal(np.sort(ids), np.sort(data.ids[data.train]))
    assert snapshot(source) == before and not ledger.CURRENT_PAPERS_FILE.exists()
    print(json.dumps(dict(case=case, output=str(path), normal=normal, accuracy=score,
                          seconds=report['seconds'], fit=meta['model']['fit_seconds'],
                          predict=meta['model']['predict_seconds'], extract=meta['extraction_seconds'],
                          peak=meta['peak_rss_bytes'], train=meta['train_shape'], test=meta['test_shape'],
                          repeats=meta['repeats_in_training'], correct=meta['correct'],
                          child_peak=meta['model'].get('child_peak_rss_bytes'))))
    return path


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_PAIRS'), reason='Explicit real worker comparison')
def test_saved_pairs(closed, capsys):
    from experiments.papers import crop_evidence
    source, target, settings = closed
    data = crop_data.load()
    paths = {}
    for case in ('sequence_by_values', 'difference_by_values', 'whole_difference', 'conditional_recovery'):
        isolated = source, target.with_name(case), settings
        paths[case] = _checked_worker(case, isolated, capsys, data)
        with capsys.disabled():
            print(capsys.readouterr().out, end='', flush=True)
    raw, diff, both, conditional = paths.values()
    for pair, name, whole in (([raw, both, diff], 'diff1', True),
                              ([raw, conditional], 'recovery', False)):
        outcome = crop_evidence.read_pair(pair, data)
        assert outcome == dict(addition=name, starting_width=1, added_width=2,
                               whole=whole, ordered_inputs_match=True)
        with capsys.disabled():
            print(json.dumps(outcome), flush=True)
    with pytest.raises(ValueError, match='third Crop result'):
        crop_evidence.read_pair([raw, both], data)
    with pytest.raises(ValueError, match='starting fit'):
        crop_evidence.read_pair([diff, both, raw], data)
    for path in paths.values():
        crop_evidence.saved_fit(path, data, require_checksums=True)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_TRAIN_ONLY'), reason='Explicit training-only workers')
def test_archive_train_workers(closed, capsys, monkeypatch, tmp_path):
    """Exercise both tasks with no Crop_TEST.txt in the worker's benchmark folder."""
    from shutil import copyfile
    from experiments.papers import crop_evidence
    from kirby.datasets import per_series

    source, target, settings = closed
    relative = Path('ucr_crop/raw/Crop/Crop_TRAIN.txt')
    base = tmp_path / 'benchmarks'
    (base / relative).parent.mkdir(parents=True)
    copyfile(per_series._root() / relative, base / relative)
    monkeypatch.setenv('KIRBY_BENCHMARKS_DIR', str(base))
    data = crop_data.load_training()
    paths, partitions = {}, []
    for case in TRAIN_CASES:
        isolated = source, target.with_name(case), settings
        path = paths[case] = _checked_worker(case, isolated, capsys, data)
        report = crop_evidence.saved_fit(path, data, require_checksums=True)
        assert report['test_ids_from_archive_training'] == report['test'][0]
        assert report['repeated'] == 0
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as saved:
            assert json.loads(saved['metadata'].item())['archive_root'] == str(base)
            partitions.append((saved['train_ids'], saved['test_ids'], saved['y_true']))
        with capsys.disabled():
            print(capsys.readouterr().out, end='', flush=True)
    for partition in partitions[1:]:
        for saved, first in zip(partition, partitions[0], strict=True):
            np.testing.assert_array_equal(saved, first)
    for case, name, whole in [('archive_train_whole', 'diff1', True),
                              ('archive_train_recovery', 'recovery', False)]:
        pair = [paths['archive_train_raw'], paths[case]]
        if whole:
            pair.append(paths['archive_train_diff1'])
        monkeypatch.setattr(sys, 'argv', ['crop_evidence', '--saved-only', '--require-checksums',
                                         '--check-pair', *map(str, pair)])
        crop_evidence.main()
        outcome = json.loads(capsys.readouterr().out)
        assert outcome == dict(addition=name, starting_width=1, added_width=2,
                               whole=whole, ordered_inputs_match=True)
        with capsys.disabled():
            print(json.dumps(outcome), flush=True)
