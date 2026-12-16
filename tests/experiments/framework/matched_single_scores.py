"""Single view scores for the same model, labels, groups and folds as a search.

Only use trusted KIRBy cache directories. The cache format is pickle. Read
each directory once per process. Never substitute the best of a subset of
the views for the best of the complete set.
"""
import ast
from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path
import pickle
from statistics import fmean


_EXCLUDED = ('tcga', 'nhanes', 'annitia', 'connectome')


@lru_cache(maxsize=None)
def _index(directory):
    files = defaultdict(list)
    if directory.is_dir():
        for path in directory.iterdir():
            if path.suffix != '.pkl' or path.name.lower().startswith(_EXCLUDED):
                continue
            stem, sep, suffix = path.stem.partition('__sec-')
            if not sep or '__' not in suffix:
                files[stem].append(path)
    return files


@lru_cache(maxsize=None)
def _read(path):
    if any(part.lower().startswith(_EXCLUDED) for part in path.resolve().parts):
        raise ValueError('excluded dataset')
    with path.open('rb') as f:
        saved = pickle.load(f)
    return saved['_cache_meta'], tuple(saved['payload'].get('fold_scores') or ())


def matched_folds(directory, name, search, models):
    """Return {model: {view: scores}}. Missing or ambiguous views are absent."""
    if name.lower().startswith(_EXCLUDED):
        raise ValueError('excluded dataset')
    ident = search.identity
    # Baseline metadata cannot identify custom splits or view factories.
    if ident.get('cv_splitter_id') or ident.get('rep_factories_id'):
        return {}
    roots = [directory] if isinstance(directory, (str, Path)) else directory
    indices = [_index(Path(d).resolve()) for d in roots]
    views = dict(ast.literal_eval(ident['rep_pool']))
    result = {m: {} for m in models}
    n = len(search.scores[0].folds)
    for model in models:
        for view, width in views.items():
            stem = f"{name}__{view}__{model}__{search.metric}__{ident['n_folds']}f_{ident['seed']}"
            valid = set()
            for index in indices:
                for path in index.get(stem, ()):
                    meta, folds = _read(path)
                    if any(str(meta[k] if meta[k] is not None else '') != str(ident[k])
                           for k in ('labels_hash', 'groups_hash', 'n_folds', 'seed')):
                        continue
                    if (meta.get('kind') != 'baseline' or meta.get('noise_id')
                            or meta.get('tune') or meta.get('tune_knn_k')
                            or meta.get('objective') != 'predictive'
                            or meta.get('rep_shape', (None,))[-1] != width
                            or meta.get('model_name') != model or meta.get('rep_name') != view
                            or meta.get('metric_name') != search.metric
                            or meta.get('dataset_name') != name):
                        continue
                    if len(folds) == n and all(x is not None and math.isfinite(x) for x in folds):
                        valid.add(folds)
            if len(valid) == 1:
                result[model][view] = valid.pop()
    return result


def singles(directory, name, search, models, *, held=None):
    """Best single view by fold mean, or best on one specified fold for replay.

    The payload's score is rounded to four decimals. Use the original
    fold scores to avoid changing comparisons near a tie.
    """
    scores = matched_folds(directory, name, search, models)
    required = dict(ast.literal_eval(search.identity['rep_pool']))
    result = {}
    for model, views in scores.items():
        if views and views.keys() == required.keys():
            values = (fs[held] if held is not None else fmean(fs) for fs in views.values())
            result[model] = max(values, key=lambda x: search.direction * x)
    return result
