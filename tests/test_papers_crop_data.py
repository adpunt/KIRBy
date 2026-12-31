"""Check the archive, class order and independent evidence for both Crop tasks."""
import csv
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import crop_data


@pytest.mark.parametrize('bad', [[], [False], [0.0], [np.inf], [np.nan], [[0]], [-1], [24], [0, 1]])
def test_bad_codes(bad):
    for args in (([0], bad), (bad, [0])):
        with pytest.raises(ValueError):
            crop_data.accuracy(*args)


def test_export_rejects_unverified_files_and_reuse(tmp_path, monkeypatch):
    from experiments.papers import crop_assets

    source = tmp_path / 'sample'
    source.write_bytes(b'Crop export check')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    target = Path('sources/example.py')
    monkeypatch.setattr(crop_assets, '_local_files', lambda name: [([(source, target)], digest)])
    first = tmp_path / 'first'
    crop_assets._export(['sources'], first)
    assert (first / target).read_bytes() == source.read_bytes()
    assert (first / 'files.sha256').read_text().strip() == f'{digest}  {target}'
    with pytest.raises(FileExistsError):
        crop_assets._export(['sources'], first)
    source.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Unexpected contents'):
        crop_assets._export(['sources'], tmp_path / 'second')
    assert not (tmp_path / 'second/files.sha256').exists()
    assert (first / target).read_bytes() == b'Crop export check'


def test_accuracy_missing_classes_constant_and_singleton():
    from experiments.papers.crop_evidence import f41
    from kirby.find_best_hybrid import BUILTIN_METRICS
    metric, lower = BUILTIN_METRICS['accuracy']
    assert lower is False
    for labels, pred in [([0, 23, 1], [0, 0, 0]), ([23], [23]), ([0, 1], [23, 1])]:
        probabilities = np.eye(24)[pred]
        original = f41.classification_scores(np.asarray(labels), probabilities, 24)
        assert crop_data.accuracy(labels, pred) == metric(labels, pred) == original['accuracy']


@pytest.mark.parametrize('split,params', [
    ('archive', {'fold': 0}), ('archive', None), ('random', {}), ('individual', {}),
    ('bakeoff', {'resample': 0}), ('bakeoff', {'resample': 30}),
    ('bakeoff', {'resample': True}), ('bakeoff', {'resample': 1, 'fold': 0}),
    ('multirocket', {'resample': 0}), ('multirocket', {'resample': 30}),
    ('unique_sequence', dict(fold=1, n_folds=1, split_seed=0)),
    ('unique_sequence', dict(fold=0, n_folds=1001, split_seed=0)),
    ('unique_sequence', dict(fold=True, n_folds=2, split_seed=0)),
    ('unique_sequence', dict(fold=0, n_folds=2, split_seed=2**32)),
    ('unique_sequence', dict(fold=0, n_folds=2, split_seed=0, groups=[])),
    ('individual', dict(fold=-1, n_folds=2, split_seed=0)),
    ('individual', dict(fold=3, n_folds=3, split_seed=0)),
])
def test_invalid_partition(split, params):
    with pytest.raises(ValueError):
        crop_data.validate_split(split, params)


def test_archive_train_partition_requires_explicit_settings():
    split = crop_data.TRAIN_SPLIT
    params = dict(n_folds=3, fold=1, split_seed=17)
    crop_data.validate_split(split, params)
    for field in params:
        with pytest.raises(ValueError):
            crop_data.validate_split(split, {k: v for k, v in params.items() if k != field})
    for bad in (dict(fold=False), dict(fold=-1), dict(fold=3), dict(n_folds=301),
                dict(n_folds=1), dict(split_seed=-1), dict(split_seed=2**32), dict(resample=0)):
        with pytest.raises(ValueError):
            crop_data.validate_split(split, dict(params, **bad))
    crop_data.validate_split('unique_sequence', dict(params, n_folds=301))


def test_archive_train_ignores_interleaved_test_samples():
    from kirby.find_best_hybrid import nested_cv_outer_folds
    # Interleave reserved samples. Some repeat training signals with a different label.
    groups = np.repeat(np.arange(96), 3)
    eligible = np.arange(len(groups)) % 3 != 0
    ids = np.flatnonzero(eligible)
    x = np.broadcast_to(groups[:, None, None], (len(groups), 46, 1)).astype('f')
    y = groups % 24
    data = SimpleNamespace(X=x, y=y, groups=groups, train=eligible)
    reference = nested_cv_outer_folds({'raw': x[ids]}, y[ids], groups[ids], 3, 17,
                                      'classification', input_kind='per_series')
    for fold, (left, right) in enumerate(reference):
        params = dict(fold=fold, n_folds=3, split_seed=17)
        for replacement in (91, -1):
            x[~eligible] = np.nan
            y[~eligible] = replacement
            groups[~eligible] = replacement
            tr, va = crop_data.indices(data, crop_data.TRAIN_SPLIT, params)
            np.testing.assert_array_equal(tr, ids[left])
            np.testing.assert_array_equal(va, ids[right])
            assert not np.intersect1d(groups[tr], groups[va]).size


@pytest.mark.skipif(not os.getenv('KIRBY_BENCHMARKS_DIR'), reason='Needs the UCR Crop archive')
def test_archive_train_membership_and_preprocessing(tmp_path, monkeypatch):
    from shutil import copyfile
    from experiments.papers import crop_evidence, crop_fit, crop_sweep, crop_transfer, crop_models
    from kirby.datasets import per_series
    from kirby.find_best_hybrid import nested_cv_outer_folds
    from test_papers_crop_sweep import DIRECT, VECTOR, fixtures, request
    from sklearn import __version__ as version

    split = crop_data.TRAIN_SPLIT
    full = crop_data.load()
    relative = Path('ucr_crop/raw/Crop/Crop_TRAIN.txt')
    source = per_series._root() / relative
    pinned = tmp_path / relative
    pinned.parent.mkdir(parents=True)
    copyfile(source, pinned)
    monkeypatch.setenv('KIRBY_BENCHMARKS_DIR', str(tmp_path))
    data = crop_data.load_training()
    assert data.train.all() and data.digest == crop_data.TRAIN_DIGEST
    for field in ('ids', 'X', 'X_source', 'y', 'original'):
        np.testing.assert_array_equal(getattr(data, field), getattr(full, field)[full.train])
    assert np.bincount(data.y).tolist() == [300] * 24
    assert data.ids[[0, -1]].tolist() == ['Crop_TRAIN.txt:1', 'Crop_TRAIN.txt:7200']
    np.testing.assert_array_equal(data.groups, np.unique(full.groups[full.train], return_inverse=True)[1])
    # A precision change must not create new identical sequences on opposite sides.
    assert len(np.unique(data.X[:, :, 0], axis=0)) == len(np.unique(data.groups))
    with pytest.raises(ValueError, match='full archive'):
        crop_data.indices(data, 'archive', {})

    direct = crop_sweep.specification(DIRECT, fixtures()['archive_train_raw'][1])
    vector = crop_sweep.specification(VECTOR, fixtures()['archive_train_tsf'][1])
    part = direct['configuration']['partition']
    assert part == vector['configuration']['partition']
    # Test parameters come from the isolated worker fixture.
    expected = nested_cv_outer_folds({'raw': data.X}, data.y, data.groups, part['n_folds'],
                                    part['split_seed'], 'classification', input_kind='per_series')
    heldout = []
    for fold, (left, right) in enumerate(expected):
        params = dict(part, fold=fold)
        train, val = crop_data.indices(data, split, params)
        np.testing.assert_array_equal(train, left)
        np.testing.assert_array_equal(val, right)
        assert len(np.unique(data.y[train])) == len(np.unique(data.y[val])) == 24
        assert not np.intersect1d(data.groups[train], data.groups[val]).size
        assert full.train[train].all() and full.train[val].all()
        heldout.extend(val)
        for spec in (direct, vector):
            attrs = dict(spec, configuration=dict(spec['configuration'], partition=params), fold=fold)
            tr, va = crop_evidence._indices(full, attrs)
            np.testing.assert_array_equal(tr, train)
            np.testing.assert_array_equal(va, val)
            _, _, scale = crop_fit._prepare(attrs, data, train, val)
            values = data.X[train].astype(float)
            np.testing.assert_allclose(scale['mean'], [values.mean()], atol=1e-12)
            np.testing.assert_allclose(scale['sd'], [values.std()], atol=1e-12)
        print(json.dumps(dict(split=split, sklearn=version, fold=fold, train=len(train), validation=len(val),
                              distinct_sequences=len(np.unique(data.groups)), repeated=0, archive_test=0,
                              **crop_fit.evidence_digests(dict(train_ids=data.ids[train], test_ids=data.ids[val])))))
    np.testing.assert_array_equal(np.sort(heldout), np.arange(7200))
    train, val = crop_data.indices(data, split, part)
    scaled, _, statistics = crop_fit._prepare(direct, data, train, val)
    changed = data.X.copy()
    changed[val] += 100
    changed_scaled, _, changed_statistics = crop_fit._prepare(
        direct, SimpleNamespace(X=changed), train, val)
    np.testing.assert_array_equal(scaled, changed_scaled)
    assert statistics == changed_statistics
    view = crop_fit.FoldView(direct, full, None)
    for tr, va in ((np.r_[train, 7200], val), (train, np.r_[val, 7200])):
        with pytest.raises(ValueError, match='Archive test'):
            view(tr, va, full.y[tr])
    assert crop_transfer._training_count(split, json.dumps(part, sort_keys=True)) == len(train)
    for model, settings in [('svm', crop_models.full('vector')['svm']),
                            ('tabpfn', dict(crop_transfer.candidates('vector'))['tabpfn'])]:
        fit = request(model, settings, 'tsf_set', split=split)
        crop_sweep.specification(VECTOR, fit)
    assert crop_transfer.tabpfn_limit('rocket', {}, split, part)
    with pinned.open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ValueError, match='training file'):
        crop_data.load_training()


def test_bakeoff_requires_pinned_file(monkeypatch):
    monkeypatch.delenv('KIRBY_CROP_SOURCES', raising=False)
    with pytest.raises(FileNotFoundError, match='KIRBY_CROP_SOURCES'):
        crop_data.indices(None, 'multirocket', {'resample': 1})
    monkeypatch.delenv('KIRBY_CROP_RESAMPLES', raising=False)
    with pytest.raises(FileNotFoundError, match='KIRBY_CROP_RESAMPLES'):
        crop_data.indices(None, 'bakeoff', {'resample': 1})
    monkeypatch.setenv('KIRBY_CROP_RESAMPLES', str(Path(__file__).resolve()))
    with pytest.raises(ValueError, match='JavaResampleIndices.zip'):
        crop_data.indices(None, 'bakeoff', {'resample': 1})


@pytest.mark.parametrize('split', ['individual', 'unique_sequence'])
def test_matches_kirby_outer_folds(split):
    from kirby.find_best_hybrid import nested_cv_outer_folds
    # Repeats are intentional. One synthetic group has two samples.
    X = np.repeat(np.arange(96), 2)[:, None, None] * np.ones((1, 46, 1))
    data = SimpleNamespace(X=X, y=X[:, 0, 0].astype(int) % 24, groups=X[:, 0, 0])
    groups = np.arange(len(data.y)) if split == 'individual' else data.groups
    expected = nested_cv_outer_folds({'raw': X}, data.y, groups, 3, 17, 'classification',
                                    input_kind='per_series')
    held_out = []
    for fold, (train, test) in enumerate(expected):
        params = dict(fold=fold, n_folds=3, split_seed=17)
        left, right = crop_data.indices(data, split, params)
        assert np.array_equal(left, train) and np.array_equal(right, test)
        assert not np.intersect1d(groups[left], groups[right]).size
        held_out.extend(right)
    assert np.array_equal(sorted(held_out), np.arange(len(data.y)))


@pytest.mark.skipif(not os.getenv('KIRBY_BENCHMARKS_DIR'), reason='Requires the UCR Crop archive')
def test_archive(monkeypatch):
    from kirby.datasets import per_series
    data = crop_data.load()
    train, test = crop_data.indices(data, 'archive', {})
    assert np.array_equal(train, np.arange(7200))
    assert np.array_equal(test, np.arange(7200, 24000))
    assert data.ids[[0, 7199, 7200, -1]].tolist() == [
        'Crop_TRAIN.txt:1', 'Crop_TRAIN.txt:7200', 'Crop_TEST.txt:1', 'Crop_TEST.txt:16800']
    assert data.digest == crop_data.ARCHIVE_DIGEST
    assert data.X_source.shape == data.X.shape == (24000, 46, 1)
    assert data.X_source.dtype == np.float64 and data.X.dtype == np.float32
    assert np.array_equal(data.original, data.y + 1)
    assert len(np.unique(data.groups)) == 19412
    assert len(set(zip(data.groups, data.y))) == 19412
    _, codes = np.unique(data.X[:, :, 0], axis=0, return_inverse=True)
    assert np.array_equal(data.groups, codes.reshape(-1))
    assert np.isin(data.groups[test], data.groups[train]).sum() == 2753
    with monkeypatch.context() as m:
        m.setattr(crop_data, 'ARCHIVE_DIGEST', '0' * 64)
        with pytest.raises(ValueError, match='archive changed'):
            crop_data.load()
    original = per_series.load_ucr_crop()
    for change, message in [({'reps': {'raw': data.X[::-1]}}, 'float32'),
                            ({'labels': data.y[::-1]}, 'class order'),
                            ({'class_names': sorted(original['class_names'])}, 'class order'),
                            ({'groups': data.groups}, 'one group per sample')]:
        monkeypatch.setattr(per_series, 'load_ucr_crop', lambda: {**original, **change})
        with pytest.raises(ValueError, match=message):
            crop_data.load()


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_UCR'), reason='Needs the original UCR TSV files')
def test_original_ucr_inputs():
    import pandas as pd
    from experiments.papers import crop_networks

    data = crop_data.load()
    root = Path(os.environ['KIRBY_CROP_SOURCES']) / 'UCRArchive_2018/Crop'
    digests = ['43977038db988d19341a476e1124978c837e6e1cbf48a4dd254622cf3dc058bf',
               '688f7a25e0617f4eef376fe49a054e03b179b11cfa28fee77e3c01f3a9e85dd2']
    for mask, file, digest in zip([data.train, ~data.train], ['Crop_TRAIN.tsv', 'Crop_TEST.tsv'], digests):
        path = root / file
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        raw = data.X_source[mask, :, 0]
        cf = np.loadtxt(path, dtype=np.float64)
        dl = pd.read_csv(path, sep='\t', header=None)
        for name, revision, labels, values in (
            ('H-Inception', crop_networks.CF_REVISION, cf[:, 0], np.delete(cf, 0, axis=1)),
            ('dl-4-tsc', crop_networks.DL_REVISION, dl.values[:, 0], dl.drop(columns=[0]).values),
        ):
            assert np.array_equal(labels, data.original[mask])
            actual = crop_networks.standardize_series(raw[:, :, None], revision=revision)[:, :, 0]
            std = values.std(axis=1, keepdims=True)
            std[std == 0] = 1.
            scaled = (values - values.mean(axis=1, keepdims=True)) / std
            diff = scaled != actual
            alternative = crop_networks.standardize_series(raw[:, :, None], revision=crop_networks.CF_REVISION)
            print(json.dumps(dict(file=file, loader=name, shape=values.shape,
                                  strides=values.strides,
                                  contiguous_after_cast=int(np.sum(
                                      scaled.astype('f') != alternative[:, :, 0].astype('f'))),
                                  parser_differences=int(np.sum(values != raw)),
                                  raw_maximum=float(np.max(abs(values - raw))),
                                  constant=int(np.sum(np.ptp(values, axis=1) == 0)),
                                  scaled_differences=int(diff.sum()),
                                  scaled_maximum=float(np.max(abs(scaled - actual))),
                                  after_cast=int(np.sum(scaled.astype('f') != actual.astype('f'))))))
            assert np.array_equal(values.astype('f'), data.X[mask, :, 0])
            np.testing.assert_array_equal(values, raw)
            np.testing.assert_array_equal(actual, scaled)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_UCR'), reason='Needs the three public releases')
def test_original_ucr_results():
    from experiments.papers import crop_evidence, crop_networks

    root = Path(os.environ['KIRBY_CROP_SOURCES'])
    def records(repo, revision, relpath):
        tree = json.loads((root / (repo + '.tree.json')).read_text())
        assert tree['sha'] == revision
        digests = {x['path']: x['sha'] for x in tree['tree']}
        content = crop_evidence._verified_file(root / repo, relpath, digests[relpath])
        return [r for r in csv.DictReader(StringIO(content.decode('utf-8-sig')))
                if r['dataset_name'] == 'Crop']

    base = records('dl-4-tsc', crop_networks.DL_REVISION, 'results/results-ucr-128.csv')
    quoted = dict(encoder='0.760', resnet='0.743', fcn='0.738', mcdcnn='0.687',
                  cnn='0.670', mlp='0.618', twiesn='0.489', tlenet='0.042')
    assert {r['classifier_name'] for r in base} == set(quoted)
    inception = '952d115e83fb3a66d75c5858c702f8dd5eeb18b7'
    base.extend(records('InceptionTime', inception, 'results-inception-128.csv'))
    for model, published in {**quoted, 'inception': '0.751'}.items():
        runs = [r for r in base if r['classifier_name'] == model]
        assert [float(r['iteration']) for r in runs] == list(range(5))
        assert all(r['archive_name'] == 'UCRArchive_2018' for r in runs)
        scores = [float(r['accuracy']) for r in runs]
        assert all(abs(s * 16800 - round(s * 16800)) < 1e-8 for s in scores)
        mean = statistics.mean(scores)
        assert f'{mean:.3f}' == published
        print(json.dumps(dict(model=model, scores=scores, mean=mean,
                              mean_duration=statistics.mean(float(r['duration']) for r in runs))))
    ensemble, = records('InceptionTime', inception, 'results-InceptionTime-128.csv')
    assert ensemble['archive_name'] == 'UCRArchive_2018' and float(ensemble['accuracy']) == 12973 / 16800
    hybrid, = records('CF-4-TSC', 'cf4d0e55ee11b7393ae3d317cdf5f22dcc51ba3e',
                      'results/H-Inception/results_UCR_128.csv')
    assert abs(float(hybrid['H-InceptionTime']) - 12972 / 16800) < 1e-14
    assert float(hybrid['H-Inception-mean']) == 0.753869047619048
    print(json.dumps(dict(InceptionTime=ensemble, H_InceptionTime=hybrid)))


def _record():
    return dict(dataset='crop', model='TSF set + random forest', family='transform',
                config={}, config_id='{}', values={'transform': 'tsf_set'},
                seed=42, split='published', smoke=False, n_train=7200, n_test=16800,
                shape=[24000, 1, 46], n_classes=24, n_features=21, transform_backend='numpy',
                time='2026-12-11 17:05:28', status='ok', scores={'accuracy': 0.5},
                fit_seconds=0.5, predict_seconds=0.1)


@pytest.mark.parametrize('change', [
    {'scores': {}}, {'scores': {'accuracy': np.nan}}, {'scores': {'accuracy': 0.50001}},
    {'scores': {'accuracy': 1.5}}, {'scores': {'accuracy': True}}, {'n_features': 0},
    {'fit_seconds': -1}, {'predict_seconds': np.inf}, {'shape': [24000, 46, 1]},
    {'n_train': 7100}, {'n_test': 16799}, {'n_classes': 23}, {'status': 'exceeded_time_box'},
    {'family': 'interval', 'trees_total': 3, 'values': {'trees': 500}},
    {'family': 'network', 'epochs_run': [5], 'values': {'epochs': 5, 'networks in ensemble': 7}},
    {'family': 'kirby_dnn', 'epochs_run': [0], 'validation_fraction': 0.2,
     'selection': 'kirby_80_20_holdout_patience_20'},
    {'family': 'kirby_dnn', 'epochs_run': [100], 'validation_fraction': 0.5,
     'selection': 'kirby_80_20_holdout_patience_20'},
])
def test_incomplete_result(change):
    from experiments.papers.crop_evidence import _valid

    assert _valid(_record())
    assert not _valid({**_record(), **change})


def test_preserve_success_through_timeouts_and_skip_diagnostics(monkeypatch):
    from experiments.papers.crop_evidence import _attempts

    path = Path('scores_crop_fixture.jsonl')
    records = [_record(), dict(_record(), time='2026-12-12', status='killed_at_time_box')]
    for change in [{'smoke': True}, {'timing_run': True}, {'crash_check': True},
                   {'split': 'grouped'}, {'dataset': 'other'}]:
        records.append(dict(_record(), **change, time='4', scores={'accuracy': 1.0}))
    content = ''.join(json.dumps(r) + '\n' for r in records)
    monkeypatch.setattr(Path, 'glob', lambda *args: [path])
    monkeypatch.setattr(Path, 'open', lambda *args: StringIO(content))
    scored, latest, attempts = _attempts(Path('.'))
    saved, = scored.values()
    final, = latest.values()
    assert saved['scores']['accuracy'] == 0.5
    assert final['status'] == 'killed_at_time_box'
    assert attempts == {'ok': 1, 'killed_at_time_box': 1}


def test_difference_only_for_matching_settings(monkeypatch):
    from experiments.papers import crop_evidence

    spec = dict(model='random_forest', view='tsf_set', seed=42, view_seed=42, split='archive',
                preprocessing='identity', comparison={'dtype': 'float32'},
                configuration={'model': {'n_estimators': 100, 'max_features': 'sqrt'}, 'view': {}})
    meta = dict(versions={}, preprocessing={}, train_shape=[7200, 21])
    records = {('TSF set + random forest', '{}'): dict(_record(), path='source', line=1, versions={})}
    monkeypatch.setattr(crop_evidence, '_read_result', lambda *a: (spec, meta, 0.75))

    def compare(scored):
        return crop_evidence._comparison(Path('result'), None, scored, records)

    assert compare(records)['difference'] == 0.25
    assert 'difference' not in compare({})
    for key, value in [('seed', 7), ('split', 'unique_sequence'), ('split', 'bakeoff'),
                       ('preprocessing', 'training_mean_sd'),
                       ('comparison', {'dtype': 'float64'}), ('view', 'diff1'),
                       ('configuration', {'model': {'n_estimators': 2}, 'view': {}})]:
        previous = spec[key]
        spec[key] = value
        assert 'difference' not in compare(records)
        spec[key] = previous
    meta['train_shape'] = [7200, 20]
    assert 'difference' not in compare(records)


def test_read_result_rechecks_identity_and_saved_predictions(monkeypatch):
    from experiments.papers import crop_evidence, crop_fit, crop_sweep, model_sweep

    task = 'ucr_crop_tabular'
    if task not in model_sweep.ADAPTERS and not os.getenv('KIRBY_CROP_REQUIRE_REGISTERED'):
        monkeypatch.setitem(model_sweep.ADAPTERS, task, crop_sweep.ADAPTERS[task])
    assert model_sweep.ADAPTERS.get(task) is crop_sweep.ADAPTERS[task]
    request = dict(model='random_forest', view='tsf_set', seed=42, view_seed=42, split='archive',
                   preprocessing='identity', fit_limit_seconds=20,
                   configuration=dict(model=dict(n_estimators=100, max_features='sqrt'), view={}, partition={}))
    settings = {model_sweep.STEP: {task: {'fits': [request]}}}
    (unit, spec), = model_sweep.units(task, settings).items()
    output = Path(unit + '.json')
    result = dict(task=task, spec=spec, result_schema=model_sweep.SCHEMA, result_status='ok',
                  unit=unit, heldout_score=0.5, seconds=1.0)
    data = SimpleNamespace(y=np.array([0, 1, 0, 1]), ids=np.array(['A', 'B', 'C', 'D']),
                           train=np.array([True, True, False, False]), groups=np.arange(4))
    meta = dict(spec=spec, classes=list(range(1, 25)), adapter=crop_sweep.ADAPTERS[task].VERSION,
                train_shape=[2, 21], test_shape=[2, 21], repeats_in_training=0, correct=1,
                model={'fit_seconds': .5, 'predict_seconds': .2}, versions={}, preprocessing={}, view={},
                peak_rss_bytes=2100, dense_float64_gib=4*21*8/2**30,
                prepare_seconds=.1, extraction_seconds=.1, rep_factories_id=crop_fit.view_identity(spec))
    evidence = dict(metadata=json.dumps(meta), y_true=[0, 1], y_pred=[0, 0],
                    train_ids=['A', 'B'], test_ids=['C', 'D'], probabilities=np.eye(24)[[0, 0]],
                    feature_names=[str(i) for i in range(21)])
    monkeypatch.setattr(Path, 'read_text', lambda *a: json.dumps(result))
    load = np.load

    def read(*, omit=(), **changes):
        sidecar = BytesIO()
        np.savez(sidecar, **{k: v for k, v in {**evidence, **changes}.items() if k not in omit})
        monkeypatch.setattr(np, 'load', lambda p, **kw: load(BytesIO(sidecar.getvalue()), **kw))
        return crop_evidence._read_result(output, data)

    assert read() == (spec, meta, 0.5)
    counts = crop_evidence.saved_fit(output, data)
    assert counts['without_match'] == 2 and counts['correct_without_match'] == 1
    with pytest.raises(ValueError, match='checksums'):
        crop_evidence.saved_fit(output, data, require_checksums=True)
    assert counts['repeated'] == 0 and counts['correct_repeated'] == 0
    data.groups[2] = data.groups[0]
    read(metadata=json.dumps(dict(meta, repeats_in_training=1)))
    counts = crop_evidence.saved_fit(output, data)
    assert counts['without_match'] == 1 and counts['correct_without_match'] == 0
    assert counts['repeated'] == counts['correct_repeated'] == 1
    data.groups[2] = 2
    hashes = crop_fit.evidence_digests(evidence)
    identified = json.dumps(dict(meta, evidence_sha256=hashes))
    read(metadata=identified)
    script = dict(sha256=hashlib.sha256(Path(crop_fit.__file__).read_bytes()).hexdigest())
    runtime = dict(files={'experiments.papers.crop_fit': script})
    read(metadata=json.dumps(dict(meta, evidence_sha256=hashes, runtime=runtime)))
    proof = crop_evidence.saved_fit(output, data, require_checksums=True)
    assert proof['fit_script'] == script and proof['evidence_sha256'] == hashes
    script['sha256'] = '0' * 64
    read(metadata=json.dumps(dict(meta, evidence_sha256=hashes, runtime=runtime)))
    with pytest.raises(ValueError, match='script differs'):
        crop_evidence.saved_fit(output, data, require_checksums=True)
    with pytest.raises(ValueError, match='arrays changed'):
        read(metadata=identified, feature_names=evidence['feature_names'][::-1])
    for key, value in [('prediction_order', list(range(24))), ('probability_source', 'Java')]:
        required = json.dumps(dict(meta, model={**meta['model'], key: value}))
        with pytest.raises(ValueError, match='Missing Crop probabilities'):
            read(metadata=required, omit=['probabilities'])
    for changed in [dict(y_true=[1, 0]), dict(y_pred=[1, 1]), dict(feature_names=['x'] * 21),
                    dict(train_ids=['B', 'A']), dict(test_ids=['D', 'C']),
                    dict(probabilities=np.eye(24)[[0, 1]]),
                    dict(metadata=json.dumps(dict(meta, repeats_in_training=1))),
                    dict(metadata=json.dumps(dict(meta, preprocessing={'mean': [1]}))),
                    dict(metadata=json.dumps(dict(meta, extraction_seconds=-1))),
                    dict(metadata=json.dumps(dict(meta, rep_factories_id='changed'))),
                    dict(metadata=json.dumps(dict(meta, adapter='previous')))]:
        with pytest.raises(ValueError):
            read(**changed)
    result.update(seconds=21)
    with pytest.raises(ValueError, match='time limit'):
        read()
    result.update(seconds=1, heldout_score=0.75)
    with pytest.raises(ValueError, match='accuracy'):
        read()
    result.update(heldout_score=0.5)
    result.update(unit='fit__' + '0' * 64, seconds=1)
    output = Path(result['unit'] + '.json')
    with pytest.raises(ValueError, match='unit'):
        read()


def test_published_mean_requires_every_resample_once():
    from experiments.papers.crop_evidence import _published_means

    authors = {'QUANT': {'mean': 0.75}}
    comparisons = [{'published': {'model': 'QUANT', 'resample': number}, 'kirby_accuracy': 0.5}
                   for number in range(30)]
    incomplete, = _published_means(comparisons[1:], authors)
    assert incomplete == {'model': 'QUANT', 'missing_resamples': [0]}
    complete, = _published_means(comparisons, authors)
    assert complete['difference'] == -0.25
    with pytest.raises(ValueError, match='Duplicate'):
        list(_published_means(comparisons + comparisons[:1], authors))
    comparisons[0]['published']['unverified'] = 'Unknown dependency'
    complete, = _published_means(comparisons, authors)
    assert 'difference' not in complete and complete['unverified'] == 'Unknown dependency'


@pytest.mark.parametrize('label,number', [
    ('QUANT', 0), ('EE', 1), ('MrSQM', 1), ('WEASEL-2', 1),
    ('CIF', 0), ('Signatures', 0), ('TSFresh', 0)])
def test_published_comparison_checks_saved_environment_and_resample(monkeypatch, label, number):
    from experiments.papers import crop_bakeoff, crop_evidence, crop_sweep

    name = 'bakeoff_' + label
    model = dict(crop_bakeoff.candidates())[name]
    request = dict(model=name, view='raw', seed=number, view_seed=number, preprocessing='identity',
                   fit_limit_seconds=20, split='bakeoff' if number else 'archive',
                   configuration=dict(model=model, view={}, partition={'resample': number} if number else {}))
    spec = crop_sweep.specification('ucr_crop', request)
    if 'jar_sha256' in model:
        fitted = dict(resample=number, command_fold=number, jar_sha256=model['jar_sha256'],
                      estimator=model['classifier'])
    else:
        installed = dict(model['requirements'])
        if 'torch' in installed:
            installed['torch'] += '+cpu'
        fitted = dict(resample=number, versions=model['requirements'], installed_versions=installed,
                      constructor_sha256=model['constructor_sha256'])
    metadata = dict(model=fitted, preprocessing={}, versions={})
    monkeypatch.setattr(crop_evidence, '_read_result', lambda *a: (spec, metadata, 0.75))
    authors = {label: dict(resamples=[0.25, 0.5], file='test.csv')}

    def compare():
        return crop_evidence._comparison(Path('result'), None, {}, {}, authors)

    result = compare()
    assert 'difference' not in result
    assert result['published']['resample'] == number
    if label == 'MrSQM':
        assert 'difference' not in result['published'] and 'mrsqm' in result['published']['unverified']
    elif label in ('WEASEL-2', 'CIF', 'Signatures', 'TSFresh'):
        assert 'difference' not in result['published'] and 'README' in result['published']['unverified']
    else:
        assert result['published']['difference'] == 0.75 - authors[label]['resamples'][number]
    fitted['resample'] = 4
    with pytest.raises(ValueError, match='resample'):
        compare()
    fitted['resample'] = number
    fitted['jar_sha256' if 'jar_sha256' in model else 'versions'] = None
    with pytest.raises(ValueError, match='Unexpected'):
        compare()


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_EVIDENCE_DIR'), reason='Needs the dated Seagate files')
def test_source_records_and_table(monkeypatch):
    from experiments.papers import crop_bakeoff, crop_evidence, crop_models

    root = Path(os.environ['KIRBY_CROP_EVIDENCE_DIR'])
    data = crop_data.load()
    source = crop_evidence.source_inputs(data)
    assert source['shared_sequences'] == 1205 and source['repeated_test_samples'] == 2753
    cache = root / 'grid_per_series_scores/dataset_cache'
    for field, expected in [('X', data.X.transpose(0, 2, 1)), ('y', data.y), ('is_train', data.train)]:
        stored = np.load(cache / f'crop_{field}.npy', allow_pickle=False)
        assert stored.dtype == expected.dtype and np.array_equal(stored, expected)
    indices = root / 'paper2_intake_checks/ucr_crop_20261224/sources/JavaResampleIndices.zip'
    assert crop_evidence.resample_evidence(data, indices)['java_resamples'] == 30
    monkeypatch.setenv('KIRBY_CROP_RESAMPLES', str(indices))
    train, test = crop_data.indices(data, 'bakeoff', {'resample': 1})
    assert train[:4].tolist() == [7346, 7890, 7700, 7443]
    assert test[:4].tolist() == [69, 7343, 125, 234]
    with pytest.raises(ValueError, match='resample'):
        next(crop_data.published_indices(data, indices, [30]))
    monkeypatch.setenv('KIRBY_CROP_SOURCES', str(indices.parent))
    results = crop_evidence.multirocket(data, indices.parent / 'MultiRocket', indices)
    assert [r['archive'] for r in results.values()] == [
        0.7648809523809523, 0.774702380952381, 0.7788690476190476]
    assert [r['archive_128'] for r in results.values()] == [
        0.7680357142857143, 0.7747619047619048, 0.7793452380952381]
    assert [r['reported_mean'] for r in results.values()] == [
        0.7643055555555557, 0.7739126984126983, 0.7793809523809525]
    left, right = crop_data.indices(data, 'multirocket', {'resample': 1})
    assert np.array_equal(left, train) and np.array_equal(right, np.sort(test))
    with monkeypatch.context() as m:
        m.setattr(crop_data, 'MULTIROCKET_DIGEST', '0' * 64)
        with pytest.raises(ValueError, match='indices changed'):
            crop_data.indices(data, 'multirocket', {'resample': 1})
    table = (ROOT / 'PAPER2_DATASETS/crop.md').read_text()
    release = root / 'claude_tmp/ucr_crop_take2'
    scores = crop_evidence.published(release / 'raw_files')
    assert set(scores) == {label for name, label in crop_bakeoff.CLASSIFIERS.items()
                           if name.startswith('bakeoff_')}
    with ZipFile(release / 'tsml_eval021/tsml_eval-0.2.1-py3-none-any.whl') as wheel:
        constructor = wheel.read(crop_bakeoff._CONSTRUCTOR)
        assert hashlib.sha256(constructor).hexdigest() == crop_bakeoff._CONSTRUCTOR_SHA256
        assert constructor == wheel.read(crop_bakeoff._CONSTRUCTOR.replace('y2023', '2023'))
        assert constructor != (release / 'raw_files/set_bakeoff_classifier.py').read_bytes()
    versions = (release / 'raw_files/static_publication_reqs.txt').read_text().splitlines()
    for _, settings in crop_bakeoff.candidates():
        for package, version in settings.get('requirements', {}).items():
            if package == 'mrsqm':
                assert not any(v.lower().startswith('mrsqm==') for v in versions)
            elif package != 'tsml-eval':
                assert f'{package}=={version}' in versions
    for name, result in scores.items():
        assert f'| {name} | {result["archive"]:.6f} | {result["mean"]:.6f} |' in table
    valid, latest, attempts = crop_evidence.snapshot(root)
    assert len(valid) == 583 and len(latest) == 622
    assert attempts == {'ok': 583, 'killed_at_time_box': 23, 'exceeded_time_box': 39}
    for key, r in valid.items():
        model, settings = crop_models.shared_configuration(r['model'], r['config'])
        view = r['values'].get('transform', 'raw')
        params = dict(crop_evidence._TRANSFORMS.get(view, {}))
        if view == 'tsfresh_selected':
            params['parameters'] = 'comprehensive'
        spec = dict(model=model, view=view, seed=r['seed'], view_seed=42, split='archive',
                    preprocessing='identity', comparison={'dtype': 'float32'},
                    configuration={'model': settings, 'view': params})
        meta = dict(versions=r['versions'], preprocessing={}, train_shape=[7200, r.get('n_features', 1)])
        found, differences = crop_evidence._match(spec, meta, {key: r}, {key: r})
        assert found is r
        assert bool(differences) == (model == 'transformer' or view.startswith('tsfresh'))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_EVIDENCE_DIR'), reason='Requires the UCR Crop archive')
def test_f41_transform_values(monkeypatch):
    from experiments.papers import crop_evidence, crop_views

    data = crop_data.load()
    train, test = np.flatnonzero(data.train)[::300], np.flatnonzero(~data.train)[::700]
    x, y, z = data.X[train], data.y[train], data.X[test]
    monkeypatch.setattr(crop_evidence.f41, 'NCPU', 1)
    for view in ('tsf_set', 'signatures', 'quant', 'catch22'):
        settings = crop_evidence._TRANSFORMS[view]
        a, b, names, _ = crop_views.transform('vector', view, settings, x, y, z, 42)
        fit, transform, _ = crop_evidence.f41.make_transform(view, {}, None)
        assert np.array_equal(a, crop_evidence.f41._clean(fit(x.transpose(0, 2, 1), y)), equal_nan=True)
        assert np.array_equal(b, crop_evidence.f41._clean(transform(z.transpose(0, 2, 1))), equal_nan=True)
        assert a.shape[1] == b.shape[1] == len(set(names))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_F41_REPLAY'), reason='Requires Crop worker evidence')
def test_f41_replay_worker_predictions(monkeypatch):
    """Distinguish a different transform or classifier from a different installation."""
    from importlib.metadata import version
    from sklearn.ensemble import RandomForestClassifier
    from experiments.papers import crop_evidence, crop_views

    data = crop_data.load()
    x, y, z = data.X[data.train], data.y[data.train], data.X[~data.train]
    monkeypatch.setattr(crop_evidence.f41, 'NCPU', 1)
    path = Path(os.environ['KIRBY_CROP_F41_REPLAY'])
    with np.load(path, allow_pickle=False) as saved:
        spec = json.loads(str(saved['metadata']))['spec']
        assert spec['split'] == 'archive' and spec['preprocessing'] == 'identity'
        assert spec['seed'] == 42 and spec['model'] == 'random_forest'
        assert spec['configuration']['model'] == dict(n_estimators=100, max_features='sqrt')
        assert np.array_equal(data.ids[data.train], saved['train_ids'])
        assert np.array_equal(data.ids[~data.train], saved['test_ids'])
        assert np.array_equal(data.y[~data.train], saved['y_true'])
        view = spec['view']
        settings = crop_evidence._TRANSFORMS[view]
        assert settings == spec['configuration']['view']
        fit, transform, backend = crop_evidence.f41.make_transform(view, {}, None)
        a = crop_evidence.f41._clean(fit(x.transpose(0, 2, 1), y))
        b = crop_evidence.f41._clean(transform(z.transpose(0, 2, 1)))
        train, test, names, _ = crop_views.transform('vector', view, settings, x, y, z, 42)
        assert np.array_equal(train, a, equal_nan=True) and np.array_equal(test, b, equal_nan=True)
        assert np.array_equal(names, saved['feature_names'])
        rf = RandomForestClassifier(n_estimators=100, max_features='sqrt',
                                    random_state=crop_evidence.f41.SEED, n_jobs=1)
        rf.fit(a, y)
        proba = crop_evidence.f41._align_proba(rf.predict_proba(b), rf.classes_, 24)
        pred = np.argmax(proba, axis=1)
        print(json.dumps(dict(view=view, backend=backend, features=len(names),
                              versions={n: version(n) for n in ('aeon', 'numba', 'llvmlite',
                                                                'numpy', 'scipy', 'scikit-learn')},
                              missing=int(np.isnan(a).sum() + np.isnan(b).sum()),
                              correct=int(np.sum(pred == saved['y_true'])),
                              changed=int(np.sum(pred != saved['y_pred'])),
                              largest_difference=float(np.max(abs(proba - saved['probabilities']))))))
        np.testing.assert_array_equal(pred, saved['y_pred'])
        np.testing.assert_array_equal(proba, saved['probabilities'])


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_CHECK_DIR'), reason='Requires Crop and isolated checks')
@pytest.mark.parametrize('split', ['individual', 'unique_sequence'])
def test_grouping_over_all_test_folds(split):
    """Measure the effect of grouping for a five-fold test request, without fitting."""
    from experiments.papers import crop_fit
    from sklearn import __version__ as sklearn_version

    data = crop_data.load()
    folds = []
    for fold in range(5):
        config = dict(n_folds=5, split_seed=42, fold=fold)
        train, test = crop_data.indices(data, split, config)
        folds.append(test)
        assert len(np.unique(data.y[train])) == len(np.unique(data.y[test])) == 24
        repeated = int(np.isin(data.groups[test], data.groups[train]).sum())
        if split == 'unique_sequence':
            assert repeated == 0
        elif fold == 0:
            assert repeated == 1227
        training_counts, counts = np.bincount(data.y[train]), np.bincount(data.y[test])
        hashes = crop_fit.evidence_digests(dict(train_ids=data.ids[train], test_ids=data.ids[test]))
        print(json.dumps(dict(split=split, fold=fold, train=len(train), test=len(test),
                              sklearn=sklearn_version, **hashes,
                              training_smallest=int(training_counts.min()),
                              training_largest=int(training_counts.max()),
                              smallest=int(counts.min()), largest=int(counts.max()),
                              repeated=repeated, archive_train_ids=int(data.train[test].sum()),
                              archive_train_sequences=int(np.isin(
                                  data.groups[test], data.groups[data.train]).sum()))))
    assert np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(data.y)))


def _hc2_scores(folder):
    summary = folder / 'HC2_SummaryResults.zip'
    assert hashlib.sha256(summary.read_bytes()).hexdigest() == (
        '414b17353ee8c27a3812c68ab4bd871aed75f42995e0bb3ac935f7315082f66f')
    scores = {}
    with ZipFile(summary) as z:
        for path in z.namelist():
            if '/AllClassifiers/' in path and path.endswith('_TESTFOLDS.csv'):
                label = Path(path).name.removesuffix('_TESTFOLDS.csv')
                table = csv.reader(StringIO(z.read(path).decode()))
                values, = (x[1:] for x in table if x and x[0] == 'Crop')
                assert len(values) == 30
                scores[label] = [float(v) for v in values]
    assert len(scores) == 17
    return scores


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_EVIDENCE_DIR'), reason='Requires the dated releases')
def test_hc2_and_multirocket_tables():
    folder = Path(os.environ['KIRBY_CROP_SOURCES'])
    scores = _hc2_scores(folder)
    path = folder / 'MultiRocket/results/all_resamples_average.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        '352f42b01c2cd02555b55c99bf1b6d0762fbd174306b9fefed19f0acdc17bb5e')
    with path.open() as source:
        result, = (x for x in csv.DictReader(source) if x['dataset_name'] == 'Crop')
    aliases = dict(HC1='HIVE-COTEv1_0', HC2='HIVE-COTE 2.0')
    different = set()
    for label, values in scores.items():
        key = aliases.get(label, label)
        if label == 'STSF':
            assert key not in result
            continue
        other = float(result.pop(key))
        mean = statistics.mean(values)
        # Compare at the precision of the downloaded research table.
        if f'{other:.4f}' != f'{mean:.4f}':
            different.add(label)
        print(label, values[0], mean, other)
    assert different == {'CIF', 'HC1', 'InceptionTime', 'RISE', 'ROCKET', 'STC', 'TDE'}
    assert set(result) == {'dataset_name', 'ProximityForest', 'MiniRocket', 'ResNet',
                           'MultiRocket_10k', 'MultiRocket', 'MultiRocket_100k'}


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_HC2'), reason='Needs the 510 published test files')
def test_hc2_test_predictions():
    """Check original test labels and recompute the accuracy in every summary entry."""
    root = Path(os.environ['KIRBY_CROP_SOURCES'])
    indices = Path(os.environ['KIRBY_CROP_RESAMPLES'])
    data = crop_data.load()
    tests = [test for _, test in crop_data.published_indices(data, indices, range(30))]
    scores = _hc2_scores(root)
    entries, index = {}, []
    for path in [*root.glob('hc2-crop-*.zip'), root / 'HC2_Crop_SBOSS.zip']:
        with ZipFile(path) as archive:
            for info in archive.infolist():
                if Path(info.filename).name.startswith('testFold'):
                    assert info.filename not in entries
                    entries[info.filename] = path
                    index.append((info.filename, info.CRC, info.file_size))
    assert len(entries) == 510
    # Names, original CRCs and uncompressed sizes survive repacking the public ZIP.
    assert hashlib.sha256(json.dumps(sorted(index), separators=(',', ':')).encode()).hexdigest() == (
        'a8c8ce12afff29ce31e3f63d80a0103222e15e022c9ed7fbc26fb34d155286ad')
    for name, published in sorted(scores.items()):
        counts = []
        for number, test in enumerate(tests):
            key = f'FullUnivariateResults/{name}/Predictions/Crop/testFold{number}.csv'
            with ZipFile(entries[key]) as archive:
                stream = BytesIO(archive.read(key))
            header = stream.readline().split(b',')
            assert header[0] == b'Crop' and header[2].lower() == b'test' and int(header[3]) == number, key
            stream.readline()
            stated = float(stream.readline().split(b',', 1)[0])
            values = np.loadtxt(stream, delimiter=',', usecols=(0, 1), comments=None)
            assert values.shape == (16800, 2) and np.array_equal(values, values.astype(int)), key
            labels, pred = values.astype(int).T
            np.testing.assert_array_equal(data.y[test], labels, err_msg=key)
            actual = crop_data.accuracy(labels, pred)
            counts.append(int(np.sum(labels == pred)))
            assert actual == stated, (key, actual, stated)
            # Four older summaries preserve nine decimal places.
            assert f'{actual:.9f}' == f'{published[number]:.9f}', (key, actual, published[number])
        print(json.dumps(dict(classifier=name, correct=counts, archive=counts[0] / 16800,
                              mean=sum(counts) / (30 * 16800))))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_JIT_TEST'), reason='Separate Catch22 processes')
def test_catch22_numba_modes(tmp_path):
    """Report numerical differences between two execution modes on the same inputs."""
    data = crop_data.load()
    ids = np.concatenate([np.flatnonzero(data.train)[::150], np.flatnonzero(~data.train)[::350]])
    np.save(tmp_path / 'input.npy', data.X[ids].transpose(0, 2, 1), allow_pickle=False)
    outputs = []
    for disabled in ('0', '1'):
        path = tmp_path / ('features' + disabled + '.npy')
        code = """
import numpy as np
import sys
from aeon.transformations.collection.feature_based import Catch22
import numba
assert str(int(numba.config.DISABLE_JIT)) == sys.argv[3]
x = np.load(sys.argv[1], allow_pickle=False).astype(np.float64)
values = Catch22(n_jobs=1).fit_transform(x)
np.save(sys.argv[2], values, allow_pickle=False)
"""
        subprocess.run([sys.executable, '-B', '-c', code, tmp_path / 'input.npy', path, disabled],
                       env=dict(os.environ, NUMBA_DISABLE_JIT=disabled, NUMBA_NUM_THREADS='1'),
                       check=True, timeout=75)
        outputs.append(np.load(path, allow_pickle=False))
    a, b = outputs
    assert a.shape == b.shape == (96, 22)
    print(json.dumps(dict(samples=len(a), float64=int((a != b).sum()),
                          float32=int((a.astype('float32') != b.astype('float32')).sum()),
                          affected_features=np.flatnonzero((a != b).any(axis=0)).tolist(),
                          max_absolute=float(np.nanmax(abs(a-b))))))
