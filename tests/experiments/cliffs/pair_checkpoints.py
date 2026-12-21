"""Preserve complete classifier fits when a worker stops within a fold."""
from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path


def _bytes(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def digest(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _file(path):
    before = path.stat()
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f'Input changed during verification at {path}')
    return hasher.hexdigest()


def inputs(names, data_dir, rep_dir):
    """The CSV supplies labels and molecule order. The NPZ supplies groups and features."""
    result = {}
    for name in names:
        if not name or name in ('.', '..', 'pooled') or Path(name).name != name or name in result:
            raise ValueError(f'Expected distinct target names, got {name!r}')
        try:
            result[name] = digest([_file(data_dir / f'{name}.csv'),
                                   _file(rep_dir / f'sim_{name}.npz')])
        except FileNotFoundError:
            result[name] = None  # Let the target loader report the missing file.
    return result


def implementation():
    """Keep results from earlier labelling, fitting or splitting code separate."""
    here = Path(__file__).resolve().parent
    package = here.parents[2] / 'src' / 'kirby'
    paths = [here / name for name in ('cliff_classifier_sweep.py', 'cliff_classifiers.py',
                                       'cliff_pairs.py', 'moleculeace_agreement.py')]
    paths.extend([here.parent / '_shared.py', package / 'find_best_hybrid.py',
                  package / 'hybrid.py', package / 'models' / 'dnn.py'])
    versions = {}
    for name in ('numpy', 'scikit-learn', 'rdkit', 'torch', 'xgboost', 'lightgbm'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return digest([{path.name: _file(path) for path in paths}, versions])


def identity(names, data_dir, rep_dir, axes, reps, smoke, *, verified_inputs=None):
    if verified_inputs is None:
        verified_inputs = inputs(names, data_dir, rep_dir)
    elif sorted(verified_inputs) != sorted(names) or not all(verified_inputs.values()):
        raise ValueError('Incomplete MoleculeACE input verification')
    request = dict(axes=axes, targets=names, representations=reps,
                   inputs=verified_inputs, implementation=implementation())
    if smoke:
        request['smoke'] = True
    return request


def for_target(request, target):
    """A separate fit depends only on its own files. A combined fit needs all of them."""
    if target == 'pooled' or 'inputs' not in request:
        return request
    return dict(request, inputs={target: request['inputs'].get(target)})


def sealed(record):
    """Bind scores to their request, including the training scope and fold."""
    return {**record, '_sha256': digest(record)}


def intact(record):
    if not isinstance(record, dict) or not record.get('_sha256'):
        return False
    try:
        return record['_sha256'] == digest({k: v for k, v in record.items() if k != '_sha256'})
    except (TypeError, ValueError, RecursionError):
        return False


def score_key(row):
    key = (row['classifier_kind'], row['model'], row['representation'])
    if key[0] == 'per_molecule':
        return key
    return (*key, row['pair_input'], row['potency_cutoff_log_units'], row['label_rule'])


def _group(row):
    return row['target'], row['held_out_group'], row['n_pairs'], row['n_cliff_pairs']


def _valid_metrics(row):
    """Only empty and one-class groups have undefined classifier scores."""
    if not isinstance(row, dict):
        return False
    n, positives = row.get('n_pairs'), row.get('n_cliff_pairs')
    if type(n) is not int or type(positives) is not int or not 0 <= positives <= n:
        return False
    try:
        share = row['share_cliff_pairs']
        mcc, accuracy, auroc = row['matthews_correlation'], row['balanced_accuracy'], row['auroc']
    except KeyError:
        return False
    if n == 0:
        if share is not None:
            return False
    elif type(share) not in (int, float) or share != positives / n:
        return False
    if positives in (0, n):
        return mcc is None and accuracy is None and auroc is None
    return (all(type(v) in (int, float) for v in (mcc, accuracy, auroc))
            and -1 <= mcc <= 1 and 0 <= accuracy <= 1 and 0 <= auroc <= 1)


def coverage(fits):
    """One hash per fold, including each available target and held-out group per fit."""
    return digest([(key, sorted(groups)) for key, groups in sorted(fits.items())])


def _all_scores(record, folds):
    """Compare actual fits and group sizes with the plan made before any predictions."""
    by_fold = {str(fold): {} for fold in folds}
    for row in record['rows']:
        if type(row['fold']) is not int or not _valid_metrics(row):
            return False
        by_fold[str(row['fold'])].setdefault(score_key(row), []).append(_group(row))
    return record.get('_expected_scores') == {
        f: coverage(planned) for f, planned in by_fold.items()}


def complete(record, identity, target, folds):
    """A refusal, failed fit or truncated fold list must be retried."""
    if (not isinstance(record, dict) or record.get('_identity') != identity
            or not all(for_target(identity, target).get('inputs', {}).values())
            or record.get('target') != target or record.get('refused')
            or record.get('errors') or not record.get('rows') or not intact(record)):
        return False
    try:
        return ({r['fold'] for r in record['rows']} == set(folds)
                and (not identity.get('axes') or _all_scores(record, folds)))
    except (KeyError, TypeError, ValueError):
        return False


@contextmanager
def writer(directory):
    """One writer per output directory. Slurm termination releases the lock."""
    import fcntl

    with (directory / '.cliff_classifier_sweep.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'A classifier worker is already writing to {directory}') from exc
        yield


def publish(path, record, *, indent=None):
    temp = path.with_suffix('.writing')
    with temp.open('w') as stream:
        json.dump(record, stream, indent=indent, allow_nan=False)
    temp.replace(path)


def append(path, record):
    payload = _bytes(record)
    with path.open('ab+') as handle:
        # Keep a record interrupted at the wall separate from its retry.
        if handle.tell():
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b'\n':
                handle.write(b'\n')
        handle.write(payload + b'\n')


class Fits:
    """One append-only file per fold. Save a fit after scoring every available group."""

    def __init__(self, path, request, target, fold, expected=None):
        self.path = path
        self.fold = fold
        self.expected = expected
        self.signature = digest([request, target, fold])
        self.saved = {}
        self.reused = 0
        if path.exists():
            with path.open('rb') as stream:
                for line in stream:
                    try:
                        item = json.loads(line)
                        if (isinstance(item, dict) and item.get('request') == self.signature
                                and item.get('scores') and intact(item)
                                and self.matches(tuple(item['key']), item['scores'])):
                            self.saved[tuple(item['key'])] = item['scores']
                    except (ValueError, TypeError, KeyError, RecursionError):
                        continue

    def matches(self, key, scores):
        if not all(_valid_metrics(row) for row in scores):
            return False
        return self.expected is None or (
            key in self.expected
            and all(type(row['fold']) is int and row['fold'] == self.fold
                    and score_key(row) == key for row in scores)
            and sorted(_group(row) for row in scores) == sorted(self.expected[key]))

    def get(self, key):
        result = self.saved.get(key)
        if result:
            self.reused += 1
        return result

    def save(self, key, scores):
        if not scores or not self.matches(key, scores):
            raise ValueError(f'Incomplete or inconsistent held-out scores for {key}')
        append(self.path, sealed(dict(request=self.signature, key=key, scores=scores)))
        self.saved[key] = scores
