"""Training features for the Paper 3 noise experiments."""
import os

import numpy as np


def identity(task):
    """Earlier noise calculations could use graph features from all molecules."""
    from experiments.papers import augmentation, plan, training_views

    if task not in plan.PAPER3_DATASETS:
        return {}
    names = set(augmentation.views_for(task)['general']) & training_views.RULES.keys()
    return ({'noise_training_views': {name: training_views.RULES[name] for name in sorted(names)}}
            if names else {})


def prepare(data):
    """Build the graph table on the samples scored, after any averaging of repeats."""
    if not os.environ.get('KIRBY_PAPERS_RUN'):
        return data
    from experiments.papers import training_views

    reps = data.get('reps') or {}
    if not training_views.RULES.keys() & reps.keys():
        return data
    return dict(data, reps=training_views.prepare(data, reps))


def fit(prepared, train):
    """Use one feature list for each training fold, including every change of labels."""
    if not os.environ.get('KIRBY_PAPERS_RUN'):
        return prepared
    from experiments.papers import training_views

    reps = prepared.get('reps') or {}
    if not training_views.RULES.keys() & reps.keys():
        return prepared
    return dict(prepared, reps=training_views.for_fold(reps, np.asarray(train)))


def fitted_folds(data, folds):
    prepared = prepare(data)
    for index, train, held in folds:
        yield index, train, held, fit(prepared, train)


def feature_lists(reps):
    """Graph features depend on training molecules. ESM-2 keeps its embedding dimensions."""
    if not os.environ.get('KIRBY_PAPERS_RUN'):
        return {}
    return {name: list(x.inputs.table.vocabulary(x.train)) for name, x in reps.items()
            if name in ('graph_kernel', 'onehot_components')}


DIFFERENT_FEATURES = 'The available features differ across training folds.'


def width(name, original, by_fold, measured):
    """Nogueira stability needs the same candidate features on the compared folds."""
    if not by_fold or not any(name in lists for lists in by_fold.values()):
        return original
    names = [by_fold[str(f)][name] for f in measured]
    if not names:
        return original
    if any(features != names[0] for features in names[1:]):
        return None
    return len(names[0])


def selection(features, names):
    """An integer position can name a different graph feature on another fold."""
    return {(name, names[name][int(i)] if name in names else int(i))
            for name, selected in features for i in selected}


def joined(reps, indices=None):
    from experiments._shared import REP_DTYPE

    return np.nan_to_num(np.hstack([
        np.asarray(reps[name] if indices is None else reps[name][indices], dtype=REP_DTYPE)
        for name in sorted(reps)]), nan=0.0)


class DiagnosticInputs:
    """Give the noise diagnostic the features learned on its own training samples."""

    def __init__(self, data):
        self.data = prepare(data)
        self.widths = []

    def kirby_training_split(self, train, held):
        reps = fit(self.data, train)['reps']
        x = joined(reps, train)
        self.widths.append(x.shape[1])
        return x, joined(reps, held)


def diagnostic_inputs(data):
    if os.environ.get('KIRBY_PAPERS_RUN'):
        from experiments.papers import training_views
        if training_views.RULES.keys() & data['reps'].keys():
            return DiagnosticInputs(data)
    return joined(data['reps'])
