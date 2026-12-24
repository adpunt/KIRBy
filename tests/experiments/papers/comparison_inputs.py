"""Identify the actual arrays and splits used by the standalone Paper 2 comparisons."""
from hashlib import sha256
import json
import re

from experiments.papers import training_views
from experiments.papers.search_inputs import digest


def view_id(view):
    """Identify a deferred view by the ordered inputs supplied before splitting."""
    if isinstance(view, training_views.TrainingView):
        return view.source
    return digest(view)


def fitted_id(split, details):
    """Bind the selection to both the original inputs and the fitted matrix."""
    if not details:
        return split
    return sha256(json.dumps([split, details], sort_keys=True).encode()).hexdigest()


def check_fitted(record, views, where):
    from experiments.papers.view_results import _fold_widths

    names = training_views.RULES.keys() & set(views)
    _fold_widths(record, dict.fromkeys(names), where)
    sources = record.get('training_view_sources', {})
    if (not isinstance(sources, dict) or set(sources) != names
            or any(not isinstance(v, str) or not re.fullmatch('[a-f0-9]{64}', v) for v in sources.values())):
        raise ValueError(f'Different training inputs for {where}')
    return ({k: record[k] for k in ('training_views', 'training_view_widths', 'training_view_sources')}
            if names else {})


def fold_ids(data, folds, *, models, metric, **options):
    """Hash the views once. Include sample order even if labels happen to tie."""
    common = dict(models=list(models), metric=metric, settings=options,
                  labels=digest(data['labels']),
                  views=[(name, view_id(view)) for name, view in data['reps'].items()])
    for key in ('groups', 'smiles', 'sequences', 'heavy_seqs', 'light_seqs', 'edit_distances'):
        if data.get(key) is not None:
            common[key] = digest(data[key])
    prefix = sha256(json.dumps(common, sort_keys=True).encode())
    ids = []
    for train, held in folds:
        record = prefix.copy()
        record.update(digest(train).encode())
        record.update(digest(held).encode())
        ids.append(record.hexdigest())
    return ids
