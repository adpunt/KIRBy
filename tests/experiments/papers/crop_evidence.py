"""Read UCR Crop source evidence separately from the single-view worker.

Run with PYTHONPATH=src:tests as python3 -B -m experiments.papers.crop_evidence.
Pass saved Crop result paths to compare verified predictions against F41.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache, reduce
import hashlib
from io import BytesIO
import json
import math
from operator import add
from pathlib import Path
import statistics

import numpy as np

from . import crop_data, crop_models

f41 = crop_models._reference()


ROOT = Path('/Volumes/seagate')
BAKEOFF_REVISION = '779ee0c4aaef3eee5952abd291873044da9f97c3'
MULTIROCKET_REVISION = '3ccaa4f8ed11769b904af885e17018c39c89a2ac'
F41_FIELD = 'scores.accuracy'
_UNVERIFIED = {
    'CIF': 'The constructor inherits 200 trees and full length. The README specifies 500 and half length',
    'Signatures': 'The constructor inherits 100 trees. The README specifies 500',
    'TSFresh': 'The constructor inherits 200 trees. The README specifies 500',
    'WEASEL-2': 'The README requires logistic regression. The unmodified constructor selects ridge '
                'and cannot produce probabilities. The published argument is unknown',
}
_TRANSFORMS = {
    'tsf_set': {},
    'quant': {'interval_depth': 6, 'quantile_divisor': 4},
    'catch22': {'undefined': 'nan'},
    'signatures': {'depth': 4, 'window_depth': 3},
    'tsfresh_all': {'parameters': 'comprehensive'},
    'tsfresh_selected': {'parameters': 'efficient'},
}


def source_inputs(data):
    """Compare the .ts archive, both text files, KIRBy and the F41 loader in order."""
    from aeon.datasets import load_from_ts_file
    from kirby.datasets import per_series

    root = per_series._root() / 'ucr_crop' / 'raw' / 'Crop'
    for (name, _), mask in zip(crop_data.FILES, (data.train, ~data.train)):
        ts = (root / name).with_suffix('.ts')
        X, y = load_from_ts_file(str(ts))
        if (not np.array_equal(X.transpose(0, 2, 1), data.X_source[mask])
                or not np.array_equal(y.astype(str), data.original[mask].astype(str))):
            raise ValueError(f'Crop values or class order differ in {ts}')
    X, original, train = f41.load_crop()
    classes, y = np.unique(original, return_inverse=True)
    if (not np.array_equal(X.transpose(0, 2, 1), data.X)
            or not np.array_equal(classes, np.arange(1, 25))
            or not np.array_equal(y, data.y) or not np.array_equal(train, data.train)):
        raise ValueError('F41 input, label codes or split differ from the KIRBy archive')
    repeats = np.isin(data.groups[~train], data.groups[train])
    if len(set(zip(data.groups, y))) != len(np.unique(data.groups)):
        raise ValueError('Identical sequences have different labels')
    return dict(archive_sha256=data.digest, shape=list(data.X.shape),
                training=int(train.sum()), test=int((~train).sum()),
                max_cast_difference=float(np.max(np.abs(data.X_source - data.X))),
                unique_sequences=len(np.unique(data.groups)),
                shared_sequences=len(np.unique(data.groups[~train][repeats])),
                repeated_test_samples=int(repeats.sum()))


def resample_evidence(data, path):
    """Confirm all 30 published splits, including the archive at resample 0."""
    ordered = set()
    for train, test in crop_data.published_indices(data, path, range(30)):
        ordered.add(hashlib.sha256(np.concatenate((train, test)).astype('<i8').tobytes()).hexdigest())
    if len(ordered) != 30:
        raise ValueError('Expected 30 different published Crop splits')
    return dict(java_resamples=len(ordered), sha256=crop_data.RESAMPLE_DIGEST,
                archive_resample=0, training_per_class=300, test_per_class=700)


def _verified_file(folder, path, digest):
    content = (folder / path).read_bytes()
    git_blob = b'blob %d\0' % len(content) + content
    if hashlib.sha1(git_blob).hexdigest() != digest:
        raise ValueError(f'Published file differs from the Git object at {path}')
    return content


def multirocket(data, folder, java_indices):
    """Verify the original MultiRocket inputs, all 30 splits and both archive tables."""
    folder = Path(folder)
    tree = json.loads(folder.with_suffix('.tree.json').read_text())
    if tree['sha'] != MULTIROCKET_REVISION:
        raise ValueError('Different MultiRocket revision')
    digests = {item['path']: item['sha'] for item in tree['tree']}

    def read(path):
        return _verified_file(folder, path, digests[path])

    for part, mask in (('TRAIN', data.train), ('TEST', ~data.train)):
        content = read(f'data/sample/Crop/Crop_{part}.tsv')
        samples = np.loadtxt(BytesIO(content), delimiter='\t')
        if (not np.array_equal(samples[:, 1:], data.X_source[mask, :, 0])
                or not np.array_equal(samples[:, 0], data.original[mask])):
            raise ValueError(f'MultiRocket Crop {part} observations or labels differ')
        read(f'data/indices109/Crop_INDICES_{part}.txt')
    training, held_out = crop_data.multirocket_indices(folder)
    for i, (train, test) in enumerate(crop_data.published_indices(data, java_indices, range(30))):
        if i == 0:
            a, b = crop_data.indices(data, 'archive', {})
        else:
            a, b = training[i], held_out[i]
            complement = np.setdiff1d(np.arange(len(data.y)), a, assume_unique=True)
            if not np.array_equal(complement, np.sort(test)) or np.array_equal(complement, test):
                raise ValueError(f'Unexpected MultiRocket test order for resample {i}')
        if not np.array_equal(a, train) or not np.array_equal(b, test):
            raise ValueError(f'MultiRocket index files differ from the Java release at resample {i}')

    def summary(path):
        records = csv.DictReader(read(path).decode().splitlines())
        values, = (r for r in records if r['dataset_name'] == 'Crop')
        return values

    reported = summary('results/all_resamples_average.csv')
    variants = summary('results/results_128_resample_0.csv')
    results = {}
    for k, label in [(10, 'MultiRocket_10k'), (50, 'MultiRocket'), (100, 'MultiRocket_100k')]:
        path = f'results/resamples/MULTIROCKET_{k}K_TESTFOLDS.csv'
        records = csv.reader(read(path).decode().splitlines())
        if next(records) != ['', 'folds:', *map(str, range(30))]:
            raise ValueError(f'Unexpected MultiRocket resample order in {path}')
        values, = ([float(v) for v in r[2:]] for r in records if r[1] == 'Crop')
        archive_variant = float(variants[f'PPV+LSPV+MPV+MIPV_base+1st_{k}k'])
        # Sequential float addition reproduces each mean in the separate CSV.
        mean = float(reported[label])
        if (len(values) != 30 or mean != reduce(add, values) / 30
                or not all(0 <= v <= 1 and v == round(v * 16800) / 16800
                           for v in [*values, archive_variant])):
            raise ValueError(f'Invalid MultiRocket Crop accuracy or mean at {path}')
        results[k * 1000] = dict(file=path, archive=values[0], mean=statistics.mean(values),
                                 reported_mean=mean, archive_128=archive_variant, resamples=values)
    return results


def published(folder):
    """Read each published Crop result once, excluding the repeated best listings."""
    tree = json.loads((folder / 'tree.json').read_text())
    if tree['sha'] != BAKEOFF_REVISION:
        raise ValueError('Different Bake off redux revision')
    results = {}
    for item in tree['tree']:
        path = Path(item['path'])
        if not path.match('results/*/*_accuracy.csv') or path.parent.name == 'best':
            continue
        content = _verified_file(folder, path, item['sha'])
        reader = csv.reader(content.decode().splitlines())
        if next(reader) != ['Resamples:', *map(str, range(30))]:
            raise ValueError(f'Unexpected resample order in {path}')
        values, = ([float(v) for v in entry[1:]] for entry in reader if entry[0] == 'Crop')
        if len(values) != 30 or not all(0 <= v <= 1 for v in values):
            raise ValueError(f'Incomplete published Crop accuracies in {path}')
        model = path.stem.removesuffix('_accuracy')
        results[model] = dict(file=str(path), archive=values[0], mean=statistics.mean(values),
                              resamples=values)
    if len(results) != 40:
        raise ValueError('Expected 40 distinct published Crop comparisons')
    return results


def _valid(record):
    if record.get('status') != 'ok':
        return False
    numbers = ((record.get('scores') or {}).get('accuracy'),
               record.get('fit_seconds'), record.get('predict_seconds'))
    if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in numbers):
        return False
    score = numbers[0]
    if score > 1 or score != round(score * 16800) / 16800:
        return False
    if (record.get('n_train'), record.get('n_test'), record.get('shape'),
            record.get('n_classes')) != (7200, 16800, [24000, 1, 46], 24):
        return False
    values = record['values']
    if record['family'] == 'network':
        return record.get('epochs_run') == [values['epochs']] * values.get('networks in ensemble', 1)
    if record['family'] == 'interval':
        return record.get('trees_total') == values.get('trees', values.get('trees (extra trees)'))
    if record['family'] == 'transform':
        return record.get('n_features', 0) > 0 and bool(record.get('transform_backend'))
    epochs = record.get('epochs_run')
    return (record['family'] == 'kirby_dnn' and isinstance(epochs, list) and len(epochs) == 1
            and type(epochs[0]) is int and 0 < epochs[0] <= 200
            and record.get('selection') == 'kirby_80_20_holdout_patience_20'
            and record.get('validation_fraction') == 0.2)


def _attempts(folder):
    """Track latest success and latest attempt independently for each configuration."""
    scored, latest, counts = {}, {}, Counter()
    for path in sorted(folder.glob('scores_crop*.jsonl')):
        with path.open() as source:
            for line, raw in enumerate(source, 1):
                r = json.loads(raw)
                if (r.get('dataset') != 'crop' or r.get('split') != 'published'
                        or r.get('smoke') is not False or r.get('timing_run') or r.get('crash_check')):
                    continue
                key = r['model'], r['config_id']
                if (r['seed'] != 42 or r['config_id'] != f41.config_id(r['config'])
                        or r['family'] != f41.MODELS[r['model']]['family']
                        or r['values'] != f41._jsonable(f41.resolve(r['model'], r['config']))):
                    raise ValueError(f'Unexpected Crop model settings at {path}:{line}')
                r.update(path=str(path), line=line)
                counts[r['status']] += 1
                if key not in latest or r['time'] >= latest[key]['time']:
                    latest[key] = r
                if _valid(r) and (key not in scored or r['time'] >= scored[key]['time']):
                    scored[key] = r
    return scored, latest, counts


def snapshot(root=ROOT):
    """Reconcile every dated Crop entry with the original F41 JSONL and code."""
    root = Path(root)
    scored, latest, counts = _attempts(root / 'f41_server_results/grid_per_series_scores')
    expected = {(model, f41.config_id(cfg)) for model, options in f41.MODELS.items()
                for cfg in f41.expand(options['rows'], 'cross')}
    with (root / 'f41_comparison_2026_12_24/configurations.csv').open() as source:
        summaries = [r for r in csv.DictReader(source) if r['dataset'] == 'crop']
    if (expected != latest.keys() or len(expected) != len(summaries)
            or expected != {(r['model'], r['configuration']) for r in summaries}):
        raise ValueError('Crop configurations differ between the F41 code, records and snapshot')
    for row in summaries:
        key = row['model'], row['configuration']
        last = latest[key]
        if (row['latest_time'], row['latest_status']) != (last['time'], last['status']):
            raise ValueError(f'Latest Crop attempt differs from the snapshot for {key}')
        if key not in scored:
            if row['status'] != last['status'] or row['score']:
                raise ValueError(f'No valid Crop score for {key}')
            continue
        r = scored[key]
        if (row['status'] != 'scored' or row['metric'] != 'accuracy'
                or float(row['score']) != r['scores']['accuracy']
                or float(row['fit_s']) != r['fit_seconds']
                or float(row['predict_s']) != r['predict_seconds']
                or row['file'] != Path(r['path']).name or json.loads(row['settings']) != r['values']
                or any(row[k] != r[k] for k in ('time', 'device', 'host'))):
            raise ValueError(f'Crop snapshot differs from {r["path"]}:{r["line"]}')
    return scored, latest, counts


@lru_cache(maxsize=2)
def _validation_indices(data, split, partition, labels, groups, membership):
    """Reuse a reconstructed fold only for the same source, labels and groups."""
    train, test = crop_data.indices(data, split, dict(partition))
    train.setflags(write=False)
    test.setflags(write=False)
    return train, test


def _indices(data, spec):
    split, partition = spec['split'], spec['configuration']['partition']
    if split in crop_data.VALIDATION_SPLITS and isinstance(data, crop_data.Crop):
        crop_data.validate_split(split, partition)
        mask = data.train if split == crop_data.TRAIN_SPLIT else slice(None)
        return _validation_indices(data, split, tuple(sorted(partition.items())),
                                   data.y[mask].tobytes(), data.groups[mask].tobytes(),
                                   data.train.tobytes() if split == crop_data.TRAIN_SPLIT else None)
    return crop_data.indices(data, split, partition)


def _read_result(output, data):
    from . import crop_fit, crop_sweep, model_sweep

    output = Path(output)
    if output.is_symlink() or output.with_suffix('.npz').is_symlink():
        raise ValueError('Crop evidence cannot link to another fit')
    result = json.loads(output.read_text())
    task, spec = result['task'], result['spec']
    expected = crop_sweep.specification(task, {k: spec[k] for k in crop_sweep.REQUEST})
    model_sweep._check(result, task, output.stem, expected)
    crop_fit._verify_key(output, task, spec)
    if result['seconds'] > spec['fit_limit_seconds']:
        raise ValueError(f'Crop fit exceeded the time limit at {output}')
    train, test = _indices(data, spec)
    if spec['split'] == crop_data.TRAIN_SPLIT and (
            not data.train[train].all() or not data.train[test].all()
            or len(train) + len(test) != int(data.train.sum())
            or np.intersect1d(data.groups[train], data.groups[test]).size):
        raise ValueError('Check Crop validation membership and repeated training sequences')
    scaling = {}
    if spec['preprocessing'] == 'training_mean_sd':
        _, _, scaling = crop_fit._prepare(spec, data, train, test)
    with np.load(output.with_suffix('.npz'), allow_pickle=False) as evidence:
        meta = json.loads(evidence['metadata'].item())
        if ('prediction_order' in meta['model'] or 'probability_source' in meta['model']) and (
                'probabilities' not in evidence):
            raise ValueError('Missing Crop probabilities')
        if 'evidence_sha256' in meta and meta['evidence_sha256'] != crop_fit.evidence_digests(evidence):
            raise ValueError('Saved Crop arrays changed or are incomplete')
        labels, pred, names = evidence['y_true'], evidence['y_pred'], evidence['feature_names']
        if 'augmentation' in spec['configuration']:
            from . import crop_additions, crop_views
            extra = spec['configuration']['augmentation']
            donor, = extra['donors']
            name, settings = donor['view']['name'], donor['view']['settings']
            width = crop_additions.width(spec['view'], spec['configuration']['view'], name, settings)
            base = crop_views.channels(spec['view'])
            record = meta['view'].get('augmentation')
            if (not isinstance(record, dict) or record.get('name') != name
                    or record.get('method') != extra['admission']['method']
                    or record.get('selected_indices') != list(range(width))
                    or record.get('width') != width or record.get('starting_width') != base
                    or len(names) != base + width or list(names[base:]) != record.get('names')
                    or any(len(record.get(part, {}).get(field, '')) != 64
                           for part in ('training', 'heldout') for field in ('starting', 'added'))):
                raise ValueError('Incorrect Crop admission evidence')
        score = crop_data.accuracy(labels, pred)
        n_features = len(names)
        shape = [46, n_features] if spec['comparison']['input'] == 'sequence' else [n_features]
        times = [meta.get('prepare_seconds'), meta.get('extraction_seconds'),
                 meta['model'].get('fit_seconds'), meta['model'].get('predict_seconds')]
        if (model_sweep._json(meta['spec']) != model_sweep._json(spec)
                or meta['model'].get('heldout_imputation') !=
                spec['configuration']['model'].get('heldout_imputation')
                or meta.get('rep_factories_id') != crop_fit.view_identity(spec)
                or meta['preprocessing'] != scaling
                or any(type(t) not in (float, int) or not math.isfinite(t) or t < 0 for t in times)
                or meta['adapter'] != crop_sweep.ADAPTERS[task].VERSION
                or meta['classes'] != list(range(1, 25))
                or meta['correct'] != np.sum(data.y[test] == pred)
                or meta['repeats_in_training'] != np.isin(data.groups[test], data.groups[train]).sum()
                or names.ndim != 1 or names.dtype.kind != 'U' or not n_features
                or not all(name.strip() for name in names) or len(set(names)) != n_features
                or meta['train_shape'] != [len(train), *shape] or meta['test_shape'] != [len(test), *shape]
                or not np.array_equal(evidence['train_ids'], data.ids[train])
                or not np.array_equal(evidence['test_ids'], data.ids[test])
                or not np.array_equal(labels, data.y[test])
                or score != result['heldout_score']):
            raise ValueError(f'Crop predictions, split or accuracy differ from {output}')
        if 'probabilities' in evidence:
            crop_fit._check_proba(evidence['probabilities'], pred, meta['model'])
    return spec, meta, score


def verify_pair(before, after, donor=None):
    """Check actual model inputs after reading the independent worker results."""
    from . import sweep_pairs
    # Each metadata record comes from _read_result, including its sample checks.
    fits = dict(before=before['spec'], after=after['spec'])
    if sweep_pairs.pairs(fits) != {'after': 'before'}:
        raise ValueError('Expected one Crop starting fit and one addition')
    extra = after['view']['augmentation']
    if before['preprocessing'] != after['preprocessing']:
        raise ValueError('Paired Crop preprocessing changed')
    for part in ('training', 'heldout'):
        if before['view'].get('input_sha256', {}).get(part) != extra[part]['starting']:
            raise ValueError(f'Crop starting trajectories differ in {part}')
    if donor is not None:
        offered, = after['spec']['configuration']['augmentation']['donors']
        spec = donor['spec']
        if (sweep_pairs.augmented(spec)
                or any(spec[k] != before['spec'][k] for k in (
                    'model', 'seed', 'task', 'metric', 'split', 'preprocessing', 'lower_is_better'))
                or spec['configuration']['model'] != before['spec']['configuration']['model']
                or spec['configuration'].get('device') != before['spec']['configuration'].get('device')
                or spec['view'] != offered['view']['name']
                or spec['configuration']['view'] != offered['view']['settings']
                or spec['view_seed'] != offered['request']['seed']
                or spec['configuration']['partition'] != before['spec']['configuration']['partition']
                or donor['preprocessing'] != before['preprocessing']):
            raise ValueError('The Crop donor comes from a different standalone input')
        for part in ('training', 'heldout'):
            if donor['view'].get('input_sha256', {}).get(part) != extra[part]['added']:
                raise ValueError(f'Crop added trajectories differ in {part}')


def read_pair(paths, data):
    """Check a conditional pair or a whole addition and its standalone input."""
    from . import crop_additions
    if len(paths) not in (2, 3):
        raise ValueError('Supply the starting fit, the addition and any separate whole input')
    records, names = [], []
    for path in paths:
        _, meta, _ = _read_result(path, data)
        with np.load(Path(path).with_suffix('.npz'), allow_pickle=False) as arrays:
            names.append(arrays['feature_names'].tolist())
        records.append(meta)
    extra = records[1]['spec']['configuration'].get('augmentation')
    if not extra:
        raise ValueError('The second Crop path must be the augmented result')
    donor = extra['donors'][0]['view']['name']
    whole = donor not in crop_additions.CONDITIONS
    if whole != (len(paths) == 3):
        raise ValueError('Supply a third Crop result only for a whole narrow view')
    verify_pair(*records)
    if names[1] != names[0] + (names[2] if whole else records[1]['view']['augmentation']['names']):
        raise ValueError('The ordered names differ for the two Crop inputs')
    return dict(addition=donor, whole=whole, starting_width=len(names[0]),
                added_width=len(names[1])-len(names[0]), ordered_inputs_match=True)


def saved_fit(output, data, *, require_checksums=False):
    """Read the saved evidence in an allocation without requiring any F41 files."""
    spec, meta, score = _read_result(output, data)
    script = meta.get('runtime', {}).get('files', {}).get('experiments.papers.crop_fit', {})
    if require_checksums and (not meta.get('evidence_sha256') or not script.get('sha256')):
        raise ValueError(f'Missing Crop evidence or fit script checksums at {output}')
    if require_checksums:
        from . import crop_fit

        if script['sha256'] != hashlib.sha256(Path(crop_fit.__file__).read_bytes()).hexdigest():
            raise ValueError(f'Crop fit script differs from the checkout reading {output}')
    train, test = _indices(data, spec)
    repeated = np.isin(data.groups[test], data.groups[train])
    with np.load(Path(output).with_suffix('.npz'), allow_pickle=False) as evidence:
        correct = data.y[test] == evidence['y_pred']
    if int(correct.sum()) != meta['correct'] or int(repeated.sum()) != meta['repeats_in_training']:
        raise ValueError('Crop results changed during readback')
    return dict(output=str(output), task=spec['task'], view=spec['view'], model=spec['model'],
                split=spec['split'], partition=spec['configuration']['partition'],
                seed=spec['seed'], view_seed=spec['view_seed'], accuracy=score,
                correct=meta['correct'], train=meta['train_shape'], test=meta['test_shape'],
                test_ids_from_archive_training=int(data.train[test].sum()),
                test_sequences_in_archive_training=int(
                    np.isin(data.groups[test], data.groups[data.train]).sum()),
                correct_repeated=int(correct[repeated].sum()),
                correct_without_match=int(correct[~repeated].sum()),
                without_match=int((~repeated).sum()),
                pretraining_overlap=meta['view'].get('pretraining_overlap'),
                encoder=meta['view'].get('encoder'),
                source_only=spec['comparison']['source_only'],
                evidence_sha256=meta.get('evidence_sha256'),
                fit_script=script,
                heldout_imputation=meta['model'].get('heldout_imputation'),
                repeated=meta['repeats_in_training'], peak_rss_bytes=meta['peak_rss_bytes'],
                child_peak_rss_bytes=meta['model'].get('child_peak_rss_bytes'),
                dense_float64_gib=meta['dense_float64_gib'], extraction_seconds=meta['extraction_seconds'],
                fit_seconds=meta['model']['fit_seconds'], predict_seconds=meta['model']['predict_seconds'],
                seconds=json.loads(output.read_text())['seconds'], versions=meta['versions'])


def _match(spec, meta, scored, latest):
    if spec['split'] in ('bakeoff', 'multirocket'):
        return None, ['F41 used resample 0. The selected resample has different training and test IDs']
    if spec['split'] != 'archive':
        return None, ['F41 used the published training and test files, not KIRBy folds']
    if spec['preprocessing'] != 'identity' or meta['preprocessing']:
        return None, ['F41 read the archive before applying any model-specific scaling']
    if spec['comparison']['dtype'] != 'float32':
        return None, ['F41 cast the observations to float32']
    if spec['seed'] != 42:
        return None, ['F41 used seed 42']
    settings = spec['configuration']
    for key, attempt in latest.items():
        r = scored.get(key, attempt)
        model, config = crop_models.shared_configuration(r['model'], r['config'])
        view = r['values'].get('transform', 'raw')
        if (model, config, view) != (spec['model'], settings['model'], spec['view']):
            continue
        if key not in scored:
            return r, [f'No F41 score. Latest attempt {r["status"]}']
        differences = []
        if settings['view'] != _TRANSFORMS.get(view, {}):
            differences.append(f'F41 {view} settings were {_TRANSFORMS[view]}')
        if view.startswith('tsfresh'):
            differences.append('F41 tsfresh imputed each split separately. Crop uses training statistics')
        if r['model'] == 'Transformer':
            rule = 'training-set mean and SD per feature (Zerveas 2021)'
            if r.get('input_scaling') != rule or meta.get('model', {}).get('input_scaling') != rule:
                differences.append('Missing matching evidence for training-only Transformer scaling')
        if r.get('n_features', meta['train_shape'][-1]) != meta['train_shape'][-1]:
            differences.append(f'F41 returned {r["n_features"]} features')
        if r['family'] == 'interval' or view in ('quant', 'catch22'):
            if meta['versions'].get('aeon') != r['versions']['aeon']:
                differences.append(f'F41 used aeon {r["versions"]["aeon"]}')
        return r, differences
    return None, ['No F41 configuration for this model, view and settings']


def check(output, *, root=ROOT):
    """Return KIRBy minus F41 accuracy only for matching archive conditions."""
    data = crop_data.load()
    source_inputs(data)
    return _comparison(output, data, *snapshot(root)[:2])


def _comparison(output, data, scored, latest, authors=None):
    spec, meta, score = _read_result(output, data)
    r, reasons = _match(spec, meta, scored, latest)
    comparison = dict(output=str(output), status='mismatch' if reasons else 'matched',
                      reasons=reasons, kirby_accuracy=score, kirby_versions=meta['versions'],
                      seed=spec['seed'], view_seed=spec['view_seed'])
    if r is not None:
        comparison.update(source={k: r[k] for k in ('path', 'line', 'time', 'model', 'values',
                                                    'config', 'seed', 'status', 'versions')})
        if _valid(r):
            comparison.update(field=F41_FIELD, f41_accuracy=r['scores']['accuracy'])
            if not reasons:
                comparison['difference'] = score - r['scores']['accuracy']
    if authors is not None and spec['model'].startswith('bakeoff_'):
        from .crop_bakeoff import CLASSIFIERS

        name = CLASSIFIERS[spec['model']]
        number = spec['configuration']['partition'].get('resample', 0)
        settings = spec['configuration']['model']
        fitted = meta['model']
        if (spec['seed'] != number or spec['split'] != ('bakeoff' if number else 'archive')
                or spec['view'] != 'raw' or spec['comparison']['dtype'] != 'float64'
                or fitted.get('resample') != number or meta['preprocessing']):
            raise ValueError('Published Crop score requires the corresponding source fit and resample')
        if 'jar_sha256' in settings:
            if (fitted.get('jar_sha256') != settings['jar_sha256']
                    or fitted.get('command_fold') != number
                    or fitted.get('estimator') != settings['classifier']):
                raise ValueError('Unexpected Java classifier or resample for the published Crop score')
        elif (fitted.get('versions') != settings['requirements']
                or fitted.get('constructor_sha256') != settings['constructor_sha256']
                or {k: v.split('+')[0] for k, v in fitted.get('installed_versions', {}).items()}
                != settings['requirements']):
            raise ValueError('Unexpected Python versions or constructor for the published Crop score')
        reference = authors[name]['resamples'][number]
        comparison['published'] = dict(model=name, resample=number, file=authors[name]['file'],
                                       revision=BAKEOFF_REVISION, accuracy=reference)
        if 'heldout_imputation' in settings:
            comparison['published']['heldout_imputation'] = settings['heldout_imputation']
        if name == 'MrSQM':
            comparison['published']['unverified'] = (
                'The published dependency list omits mrsqm. The test uses '
                + fitted['installed_versions']['mrsqm'])
        elif name in _UNVERIFIED:
            comparison['published']['unverified'] = _UNVERIFIED[name]
        else:
            comparison['published']['difference'] = score - reference
    return comparison


def _published_means(comparisons, authors):
    """Never report an average based on partial resamples or duplicate fits."""
    by_model, unverified = {}, {}
    for comparison in comparisons:
        if 'published' not in comparison:
            continue
        source = comparison['published']
        values = by_model.setdefault(source['model'], {})
        if 'unverified' in source:
            unverified[source['model']] = source['unverified']
        number = source['resample']
        if number in values:
            raise ValueError(f'Duplicate {source["model"]} result for Crop resample {number}')
        values[number] = comparison['kirby_accuracy']
    for model, values in by_model.items():
        missing = sorted(set(range(30)) - values.keys())
        if missing:
            yield dict(model=model, missing_resamples=missing)
        else:
            observed = statistics.mean(values.values())
            reported = authors[model]['mean']
            summary = dict(model=model, kirby_mean_accuracy=observed, published_mean_accuracy=reported)
            if model in unverified:
                summary['unverified'] = unverified[model]
            else:
                summary['difference'] = observed - reported
            yield summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, nargs='*')
    parser.add_argument('--root', type=Path, default=ROOT, help='Folder with the dated source files')
    parser.add_argument('--java-indices', type=Path, help='Read the authors’ JavaResampleIndices.zip')
    parser.add_argument('--multirocket', type=Path, help='Check the MultiRocket source and both archive tables')
    parser.add_argument('--list', action='store_true', help='Print each successful original record')
    parser.add_argument('--saved-only', action='store_true', help='Verify just the saved results and archive')
    parser.add_argument('--check-pair', action='store_true',
                        help='With --saved-only check starting, augmented and optional whole donor inputs')
    parser.add_argument('--require-checksums', action='store_true',
                        help='Require the current evidence and script digests with --saved-only')
    args = parser.parse_args()
    if args.require_checksums and not args.saved_only:
        parser.error('--require-checksums needs --saved-only')
    if args.check_pair and not args.saved_only:
        parser.error('--check-pair needs --saved-only')
    if args.saved_only:
        if not args.results or args.list or args.java_indices or args.multirocket:
            parser.error('Use --saved-only with one or more result paths only')
        if any(path.is_symlink() for path in args.results):
            raise ValueError('Crop evidence cannot link to another fit')
        splits = {json.loads(path.read_text())['spec']['split'] for path in args.results}
        data = crop_data.load_training() if splits == {crop_data.TRAIN_SPLIT} else crop_data.load()
        if args.check_pair:
            checked = read_pair(args.results, data)
        for output in args.results:
            report = saved_fit(output, data, require_checksums=args.require_checksums)
            if not args.check_pair:
                print(json.dumps(report, allow_nan=False))
        if args.check_pair:
            print(json.dumps(checked, allow_nan=False))
        return
    data = crop_data.load()
    print(json.dumps(source_inputs(data)))
    if args.java_indices:
        print(json.dumps(resample_evidence(data, args.java_indices)))
    if args.multirocket:
        if not args.java_indices:
            parser.error('Supply --java-indices for the MultiRocket comparison')
        scores = multirocket(data, args.multirocket, args.java_indices)
        print(json.dumps(dict(multirocket=scores, revision=MULTIROCKET_REVISION)))
    published_scores = published(args.root / 'claude_tmp/ucr_crop_take2/raw_files')
    print(json.dumps({'published': {model: {k: r[k] for k in ('file', 'archive', 'mean')}
                                    for model, r in published_scores.items()}}))
    scored, latest, counts = snapshot(args.root)
    print(json.dumps(dict(configurations=len(latest), scored=len(scored), attempts=counts,
                          field=F41_FIELD, missing_transformer_scaling=sum(
                              r['model'] == 'Transformer' and not r.get('input_scaling')
                              for r in scored.values()))))
    if args.list:
        for r in scored.values():
            print(json.dumps(r, allow_nan=False))
    comparisons = []
    for path in args.results:
        comparison = _comparison(path, data, scored, latest, published_scores)
        comparisons.append(comparison)
        print(json.dumps(comparison, allow_nan=False))
    for record in _published_means(comparisons, published_scores):
        print(json.dumps(record, allow_nan=False))


if __name__ == '__main__':
    main()
