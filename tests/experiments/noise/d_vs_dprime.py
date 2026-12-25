"""The main measurement of every noise experiment: a model fitted on D and on D'.

Plan section 2. D is the training fold as the experiment receives it -- noisy
labels, every molecule. D' is D after one mitigation method. Both are fitted
with the same downstream model and scored on the same held-out fold, and the
model fitted on the CLEAN training labels is scored there too, so every row
carries the three numbers in the dataset's own metric:

  score_D       fitted on D
  score_Dprime  fitted on D'
  score_clean   fitted on the clean labels of the same training molecules

`gain` is score_Dprime - score_D when higher is better and score_D -
score_Dprime when lower is better, so a positive gain always means the method
helped. The direction comes from get_domain_metric's lower_is_better
(_shared.py:2510) and is never assumed; make_row refuses a row without one.

Rows are appended to a JSONL file as each fold finishes, flushed and fsynced,
so a killed run keeps every fold it finished. done_keys reads the file back and
a rerun skips any row whose key is already there.
"""
from __future__ import annotations

import json
import math
import os
import sys
from contextlib import contextmanager

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


# The columns of one output row, in order. Plan section 2, plus `gain`.
ROW_FIELDS = ('dataset', 'experiment', 'method', 'method_setting',
              'similarity_setting', 'model_input', 'model', 'noise_condition',
              'level', 'draw', 'fold', 'metric', 'lower_is_better',
              'score_D', 'score_Dprime', 'score_clean', 'gain')

# Written only when it applies. dprime_not_run: why score_Dprime is nan when
# the method did run but its output could not be fitted (2026-10-07: a
# weighting cleanup on a model whose fit takes no weight, noise_cache
# WEIGHTS_NOT_RUN).
OPTIONAL_ROW_FIELDS = ('dprime_not_run', 'all_D', 'all_Dprime', 'all_clean',
                       'n_val', 'by_mutation_count', 'sample_mutations_sha256')

# Every fit is also scored in these metrics, from the same held-out predictions
# (no extra fit), and written as all_D / all_Dprime / all_clean, each
# {metric: value}. score_D / score_Dprime / score_clean stay in the dataset's
# registry metric, which is the default: rmse for regression (Adelaide,
# 2026-11-01: "make sure all are saved but let's keep rmse as the default").
# Classification predictions are probabilities (auc); the class-label metrics
# take the class at probability 0.5, binary tasks only.
ALL_METRICS = {'regression': ('rmse', 'mae', 'r2', 'spearman', 'pearson'),
               'classification': ('auc', 'accuracy', 'mcc', 'f1_weighted')}

# The columns that identify a row. A rerun skips a row whose key is on disk.
KEY_FIELDS = ('dataset', 'experiment', 'method', 'method_setting',
              'similarity_setting', 'model_input', 'model', 'noise_condition',
              'level', 'draw', 'fold')

# The downstream models the D-versus-D' fits use. Names in DOWNSTREAM_MODELS
# (_shared.py:565); factories from get_model_factories.
DEFAULT_MODELS = ('rf', 'svm')


def gain(score_D, score_Dprime, lower_is_better):
    """Positive when D' beat D, in the metric's own units."""
    if lower_is_better is None:
        raise ValueError('lower_is_better is None: the direction of the metric '
                         'must come from get_domain_metric, never be assumed')
    a, b = float(score_D), float(score_Dprime)
    if not (math.isfinite(a) and math.isfinite(b)):
        return float('nan')
    return (a - b) if bool(lower_is_better) else (b - a)


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def make_row(**fields):
    """One output row. Every field of ROW_FIELDS except `gain` is required;
    gain is computed here. Extra fields are refused, so a typo cannot create a
    column nobody reads."""
    missing = [f for f in ROW_FIELDS if f != 'gain' and f not in fields]
    extra = [f for f in fields
             if f not in ROW_FIELDS and f not in OPTIONAL_ROW_FIELDS]
    if missing or extra:
        raise ValueError(f'make_row: missing {missing}, unknown {extra}')
    if fields['lower_is_better'] is None:
        raise ValueError('make_row: lower_is_better is None')
    row = {f: _jsonable(fields.get(f)) for f in ROW_FIELDS if f != 'gain'}
    row['lower_is_better'] = bool(row['lower_is_better'])
    row['gain'] = gain(row['score_D'], row['score_Dprime'],
                       row['lower_is_better'])
    for f in OPTIONAL_ROW_FIELDS:
        if fields.get(f) is not None:
            row[f] = _jsonable(fields[f])
    return row


def row_key(row):
    """The tuple that identifies a row. Each value is JSON-encoded, so a level
    of 0.1 written and read back is the same key."""
    return tuple(json.dumps(_jsonable(row.get(f)), sort_keys=True)
                 for f in KEY_FIELDS)


def decode_record(path, offset, raw):
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'{path}: invalid JSONL record at byte offset {offset}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a JSON object at byte offset {offset}')
    return value


def jsonl_records(path):
    """Never silently omit a damaged score or checkpoint record."""
    offset = 0
    with open(path, 'rb') as fh:
        for raw in fh:
            yield decode_record(path, offset, raw)
            offset += len(raw)


def _check_last(fh, end):
    """Read only the final object, even when a checkpoint line spans several blocks."""
    pos = end
    while pos:
        start = max(0, pos - 8192)
        fh.seek(start)
        i = fh.read(pos - start).rfind(b'\n')
        if i >= 0:
            pos = start + i + 1
            break
        pos = start
    fh.seek(pos)
    decode_record(fh.name, pos, fh.read(end - pos))


def check_jsonl_tail(path):
    """Read-only completion check suitable for a ledger lock."""
    with open(path, 'rb') as fh:
        end = fh.seek(0, os.SEEK_END)
        if end:
            fh.seek(-1, os.SEEK_END)
            _check_last(fh, end - int(fh.read(1) == b'\n'))


@contextmanager
def append_jsonl(path):
    """Separate a complete final object from the next one. Preserve an interrupted write."""
    with open(path, 'a+b') as fh:
        end = fh.seek(0, os.SEEK_END)
        if end:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b'\n':
                _check_last(fh, end)
                fh.write(b'\n')
        yield fh
        fh.flush()
        os.fsync(fh.fileno())


def append_rows(path, rows):
    """Append rows to a JSONL file, flushed and fsynced before returning."""
    rows = list(rows)
    if not rows:
        return 0
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with append_jsonl(path) as fh:
        for r in rows:
            fh.write(json.dumps({k: _jsonable(v) for k, v in r.items()},
                                allow_nan=True).encode() + b'\n')
    return len(rows)


def done_keys(path, *, her2_held_out=None):
    """Refuse a damaged row before a resumed run can append to the file."""
    if not os.path.exists(path):
        return set()
    if her2_held_out is None:
        return {row_key(r) for r in jsonl_records(path)}
    from experiments.papers.her2_results import check_noise_record
    keys = set()
    for record in jsonl_records(path):
        check_noise_record(record, her2_held_out)
        key = row_key(record)
        if key in keys:
            raise ValueError('Repeated HER2 noise score in the saved results')
        keys.add(key)
    return keys


def _all_scores(y_va, pred, metric_name, task_type):
    """{metric: value} over ALL_METRICS[task_type] from one set of
    predictions. A metric that cannot be computed is nan."""
    from kirby.find_best_hybrid import BUILTIN_METRICS
    pred = np.asarray(pred)
    inputs = {}
    if task_type == 'classification':
        if metric_name == 'auc':
            inputs['auc'] = pred
            labels = (pred >= 0.5).astype(int) if pred.ndim == 1 else None
        else:
            labels = pred          # predictions are class labels; no auc
        for m in ALL_METRICS['classification']:
            if m != 'auc':
                inputs[m] = labels
    else:
        inputs = {m: pred for m in ALL_METRICS.get(task_type, ())}
    out = {}
    for m in ALL_METRICS.get(task_type, ()):
        p = inputs.get(m)
        try:
            out[m] = (float('nan') if p is None
                      else float(BUILTIN_METRICS[m][0](y_va, p)))
        except Exception:
            out[m] = float('nan')
    return out


def mutation_counts(dataset, labels, edit_distances):
    """HER2 changes from the parent sequence, in the same order as the labels."""
    from experiments.papers import paper2
    if dataset not in paper2.TZ:
        return None
    paper2.mutation_sizes(edit_distances, len(labels))
    return np.asarray(edit_distances)


def mutation_fields(dataset, y_va, metric_fn, mutations_val, *, untreated, treated=None, clean=None):
    """Score the existing HER2 predictions on the same held-out molecules for each fit."""
    if mutations_val is None:
        return {}
    from experiments.papers import paper2
    if dataset not in paper2.TZ:
        return {}
    scores = {}
    for role, pred in (('untreated', untreated), ('treated', treated), ('clean', clean)):
        if pred is None:
            scores[role] = None
            continue
        try:
            result = paper2.task_metrics(dataset, y_va, pred, metric_fn, mutations_val)
        except ValueError as exc:
            raise ValueError(f'{dataset} {role} predictions: {exc}') from exc
        scores[role] = result['by_mutation_count']
    return {'n_val': len(y_va), 'by_mutation_count': scores}


def _fit_score(dataset, model_name, factory, X_tr, y_tr, X_va, y_va, metric_name,
               metric_fn, sample_weight=None, task_type=None, *, groups=None, report=None):
    """(score in metric_name, {metric: value} over ALL_METRICS[task_type])."""
    from experiments.noise.noise_cache import cached_fit_predict, predict_mode_for
    pred = cached_fit_predict(dataset, model_name, factory, X_tr, y_tr, X_va,
                              sample_weight=sample_weight, groups=groups,
                              predict_mode=predict_mode_for(metric_name))
    if report is not None:
        report(pred)
    return (float(metric_fn(y_va, pred)),
            _all_scores(y_va, pred, metric_name, task_type))


def _cleaned_groups(groups, X_tr, cleaned):
    """Apply the final removal mask for this cleanup or control exactly once."""
    if groups is None or cleaned is None:
        return None
    keep = cleaned.get('keep')
    if keep is not None:
        if np.ma.is_masked(keep):
            raise ValueError('keep contains masked values')
        keep = np.asarray(keep)
        if keep.dtype.kind != 'b' or keep.shape != groups.shape:
            raise ValueError('keep must be a Boolean mask over the full training fold')
        groups = groups[keep]
    n = len(groups)
    if not n or n != len(cleaned['X']) or n != len(cleaned['y']):
        raise ValueError('Training groups after keep must match the cleaned features and labels')
    if keep is not None:
        # Two controls can retain the same count of different molecules.
        # Compare in blocks to avoid copying a whole training matrix again.
        indices = np.flatnonzero(keep)
        original, retained = np.asarray(X_tr), np.asarray(cleaned['X'])
        block_size = 256
        for start in range(0, n, block_size):
            part = slice(start, start + block_size)
            if not np.array_equal(original[indices[part]], retained[part], equal_nan=True):
                raise ValueError('Cleaned features disagree with keep in training order')
    return groups


def score_d_dprime(dataset, cleaned, X_tr, y_tr_D, X_va, y_va, *, metric,
                   task_type, y_tr_clean=None, models=DEFAULT_MODELS, groups=None,
                   mutations_val=None):
    """score_D, score_Dprime and score_clean per downstream model.

    Args:
        dataset: the dataset name, for the cache path only.
        cleaned: what n07.cleaned_training_set returned for D' -- keys X, y,
            sample_weight -- or None when the method declined, which gives
            score_Dprime nan.
        X_tr, y_tr_D: D, the training matrix and the labels as the experiment
            received them.
        X_va, y_va: the held-out fold. y_va are the clean held-out labels.
        metric: the (metric_name, metric_fn, lower_is_better) triple
            get_domain_metric(data) returns.
        task_type: 'regression' or 'classification', for the model factories.
        y_tr_clean: the clean training labels; None gives score_clean nan.
        models: downstream model names; factories come from
            _shared.get_model_factories.
        groups: one group per molecule in X_tr order. D and the clean fit
            use all groups. D' preserves that order and may remove molecules
            using cleaned['keep'], a Boolean mask over X_tr.
        mutations_val: HER2 mutation counts in held-out order, unchanged by cleanup.

    Every fit goes through noise_cache.cached_fit_predict, so the D fit and the
    clean fit are reused for the same features, labels, model and, where
    applicable, training groups.

    Returns {model_name: {'score_D', 'score_Dprime', 'score_clean', 'all_D',
    'all_Dprime', 'all_clean'}}; the all_ entries are ALL_METRICS scores of the
    same predictions, None where that fit did not run.
    """
    from experiments._shared import get_model_factories
    from experiments.noise.noise_cache import (checked_fit_groups, fit_takes_sample_weight,
                                               WEIGHTS_NOT_RUN)
    if groups is not None:
        groups = checked_fit_groups(groups, X_tr, y_tr_D)
        if y_tr_clean is not None and len(y_tr_clean) != len(groups):
            raise ValueError('Training groups must match the clean training labels')
    groups_Dprime = _cleaned_groups(groups, X_tr, cleaned)
    metric_name, metric_fn, _lib = metric
    factories = get_model_factories(list(models), task_type,
                                    n_samples=len(y_tr_D))
    out = {}
    for name in models:
        f = factories.get(name)
        if f is None:
            if os.environ.get('KIRBY_PAPERS_RUN'):
                raise ValueError(f'{dataset}: no factory for {name} at {len(y_tr_D)} training samples')
            continue
        predictions = {}

        def fit(role, X, y, fit_groups, sample_weight=None):
            def report(pred):
                predictions[role] = pred

            return _fit_score(dataset, name, f, X, y, X_va, y_va, metric_name, metric_fn,
                              sample_weight=sample_weight, task_type=task_type, groups=fit_groups,
                              report=report if mutations_val is not None else None)

        s_D, a_D = fit('untreated', X_tr, y_tr_D, groups)
        not_run = None
        a_P = None
        if cleaned is None:
            s_P = float('nan')
        elif (cleaned.get('sample_weight') is not None
              and not fit_takes_sample_weight(f)):
            # 2026-10-07: gp takes no per-molecule weight. Recorded, not
            # raised; before this the unit failed here.
            s_P, not_run = float('nan'), WEIGHTS_NOT_RUN
        else:
            s_P, a_P = fit('treated', cleaned['X'], cleaned['y'], groups_Dprime,
                           sample_weight=cleaned.get('sample_weight'))
        s_C, a_C = ((float('nan'), None) if y_tr_clean is None else
                    fit('clean', X_tr, y_tr_clean, groups))
        out[name] = {'score_D': s_D, 'score_Dprime': s_P, 'score_clean': s_C,
                     'all_D': a_D, 'all_Dprime': a_P, 'all_clean': a_C}
        if not_run:
            out[name]['dprime_not_run'] = not_run
        if mutations_val is not None:
            out[name].update(mutation_fields(dataset, y_va, metric_fn, mutations_val, **predictions))
    return out


def rows_for(scores_by_model, *, metric, **identity):
    """Output rows from score_d_dprime's result. `identity` holds every
    KEY_FIELDS entry but `model`; `metric` is the get_domain_metric triple."""
    metric_name, _fn, lower_is_better = metric
    return [make_row(**identity, model=m, metric=metric_name,
                     lower_is_better=lower_is_better, **s)
            for m, s in scores_by_model.items()]
