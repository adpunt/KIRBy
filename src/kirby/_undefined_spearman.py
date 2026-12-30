"""Keep undefined Spearman correlations out of rankings and account for each fit."""
import ast
import hashlib
import json
import math
import sqlite3

import numpy as np

from .result_cache import KEY_COLS, canon


class NoCompleteScore(ValueError):
    """Every configuration for a required model and budget had undefined Spearman."""


class ConstantPredictions(ValueError):
    """Only the search can continue. A caller asking for one score still gets an error."""

    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def constant(labels, predictions):
    """Require one finite prediction per sample and actual variation in the labels."""
    y, p = np.asarray(labels), np.asarray(predictions)
    if (y.ndim != 1 or p.shape != y.shape or y.size < 2
            or y.dtype.kind not in 'iuf' or p.dtype.kind not in 'iuf'
            or not np.isfinite(y).all() or not np.isfinite(p).all()
            or not np.all(p == p[0]) or np.all(y == y[0])):
        return None
    return dict(samples=int(y.size), distinct_labels=int(np.unique(y).size),
                distinct_predictions=1)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _fingerprint(key, evidence):
    return hashlib.sha256(_json([key, evidence]).encode()).hexdigest()


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _allocation_views(key, names):
    """A refusal must account for every selected view of a score-based allocation."""
    from .hybrid import NAMED_ALLOCATIONS
    method = key.get('allocation_method')
    if (NAMED_ALLOCATIONS.get(method, (method,))[0] not in ('performance_weighted', 'weighted_global')
            or not key.get('internal_evaluator') or not isinstance(names, list) or not names
            or not all(isinstance(k, str) and k for k in names) or sorted(set(names)) != names):
        return False
    try:
        shapes = ast.literal_eval(key['rep_pool'])
        available = {name for name, _ in shapes}
        subset = key['rep_subset']
        if subset != 'all':
            if not subset.startswith('no_'):
                return False
            available.remove(subset[3:])
        count = int(key['rep_count']) if key['rep_count'] else len(available)
        return len(names) == count and available.issuperset(names)
    except (KeyError, ValueError, TypeError, SyntaxError):
        return False


def validate(key, evidence, *, inner_folds=None, vote_folds=None):
    """Check each missing score. A missing fit or a short mean never qualifies."""
    def require(ok):
        if not ok:
            raise ValueError('Invalid evidence for undefined Spearman')

    require(key['metric'] == 'spearman' and key['objective'] == 'predictive'
            and key['task_type'] == 'regression' and key['input_kind'] == 'V')
    require(isinstance(evidence, dict) and set(evidence) == {
        'phase', 'fold_scores', 'constant', 'features_by_fold', 'time_seconds',
        'inner_folds', 'views'})
    n = evidence['inner_folds']
    require(type(n) is int and n >= 2 and str(key['n_folds']).isdecimal()
            and n <= int(key['n_folds']) and (inner_folds is None or n == inner_folds))
    early = evidence['phase'] == 'pruning'
    require(early or evidence['phase'] == 'all')
    scores = evidence['fold_scores']
    require(isinstance(scores, list) and 1 <= len(scores) <= n)
    require((vote_folds is None or len(scores) == vote_folds) if early else len(scores) == n)
    widths = evidence['features_by_fold']
    require(isinstance(widths, list) and len(widths) == len(scores)
            and all(w is None or type(w) is int and w > 0 for w in widths))
    if key['aug_strategy'] == 'capped':
        require(key['budget'].isdecimal() and all(w is None or w <= int(key['budget']) for w in widths))
    require(_number(evidence['time_seconds']) and evidence['time_seconds'] >= 0)
    reasons = evidence['constant']
    require(isinstance(reasons, dict) and bool(reasons)
            and set(reasons) == {str(i) for i, x in enumerate(scores) if x is None})
    for i, score in enumerate(scores):
        if score is not None:
            require(widths[i] is not None and _number(score) and -1 <= score <= 1)
            continue
        stats = reasons[str(i)]
        require(isinstance(stats, dict))
        fields = {'samples', 'distinct_labels', 'distinct_predictions'}
        if widths[i] is None:
            # The internal evaluator could not divide the budget, so no hybrid existed.
            require(_allocation_views(key, stats.get('allocation_views')))
            fields.add('allocation_views')
        elif 'extra_features_tested' in stats:
            fields.add('extra_features_tested')
            require(key['aug_strategy'] in ('capped', 'uncapped')
                    and type(stats['extra_features_tested']) is int
                    and 0 <= stats['extra_features_tested'] < widths[i])
        require(set(stats) == fields and all(type(stats[k]) is int for k in fields - {'allocation_views'})
                and 2 <= stats['distinct_labels'] <= stats['samples']
                and stats['distinct_predictions'] == 1)
    views = evidence['views']
    require(views is None or isinstance(views, dict) and all(
        i in map(str, range(n)) and isinstance(names, list) and names
        and all(isinstance(name, str) and name for name in names)
        and sorted(set(names)) == names for i, names in views.items()))


def view_sets(selection):
    return {str(i): list(names) for i, names in selection.items()} if selection else None


def save(db, settings, evidence):
    """Use the exact search key. Never insert an undefined value into the score table."""
    key = {k: canon(settings.get(k)) for k in KEY_COLS}
    validate(key, evidence)
    fields = ','.join(KEY_COLS)
    keys = ','.join(k + ' TEXT NOT NULL' for k in KEY_COLS)
    values = [*key.values(), _json(evidence), _fingerprint(key, evidence)]
    with db:
        db.execute(f'CREATE TABLE IF NOT EXISTS undefined_spearman ({keys}, '
                   f'evidence TEXT NOT NULL, fingerprint TEXT NOT NULL, PRIMARY KEY ({fields}))')
        db.execute(f'INSERT INTO undefined_spearman ({fields},evidence,fingerprint) '
                   f'VALUES ({",".join("?" for _ in values)})', values)


def read(db, filters=None, *, inner_folds=None, vote_folds=None):
    """Read the separate records without opening any blueprint or changing older files."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                      "AND name='undefined_spearman'").fetchone():
        return
    filters = filters or {}
    if set(filters) - set(KEY_COLS):
        raise ValueError('Unknown search key for undefined Spearman')
    where = ' AND '.join(f'{k}=?' for k in filters) or '1'
    cur = db.cursor()
    cur.row_factory = sqlite3.Row
    for row in cur.execute(f'SELECT * FROM undefined_spearman WHERE {where}',
                           [canon(v) for v in filters.values()]):
        key = {k: row[k] for k in KEY_COLS}
        evidence = json.loads(row['evidence'])
        if row['fingerprint'] != _fingerprint(key, evidence):
            raise ValueError('Changed evidence for undefined Spearman')
        validate(key, evidence, inner_folds=inner_folds, vote_folds=vote_folds)
        yield key, evidence
