"""Identify the actual arrays and splits used by the standalone Paper 2 comparisons."""
from hashlib import sha256
import json

from experiments.papers.search_inputs import digest


def fold_ids(data, folds, *, models, metric, **options):
    """Hash the views once. Include sample order even if labels happen to tie."""
    common = dict(models=list(models), metric=metric, settings=options,
                  labels=digest(data['labels']),
                  views=[(name, digest(view)) for name, view in data['reps'].items()])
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
