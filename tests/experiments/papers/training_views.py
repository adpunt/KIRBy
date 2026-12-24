"""Views whose feature list must be learned again on each training split."""
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np


RULES = {
    'graph_kernel': 'wl5-support-5pct-outer-inner-v1',
    'esm2_entropy_top20': 'imgt-entropy-20-outer-inner-v1',
    'onehot_components': 'reaction-components-outer-inner-v1',
}


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     default=str).encode()).hexdigest()


class TrainingView:
    """Keep the original inputs until the experiment supplies training indices."""

    ndim = 2
    dtype = np.dtype('float32')

    def __init__(self, name, table, source, shape):
        self.name = name
        self.table = table
        self.source = _hash([RULES[name], source])
        self.shape = shape

    def __len__(self):
        return self.shape[0]

    def __array__(self, *args, **kwargs):
        raise ValueError(f'{self.name} needs training indices before use')

    def __getitem__(self, index):
        raise ValueError(f'{self.name} needs training indices before use')

    def kirby_training_split(self, train_idx, val_idx=None):
        """Keep the inner-fold fitting rule when nested CV makes its outer split."""
        fitted = self.fit_split(train_idx)
        return fitted.training(train_idx), None if val_idx is None else fitted[val_idx]

    def fit_split(self, train):
        from experiments.papers.search_inputs import digest
        train = np.asarray(train)
        values = self.table.view(train)
        if (values.ndim != 2 or len(values) != len(self) or not values.shape[1]
                or not np.isfinite(values).all()):
            raise ValueError(f'Invalid training view for {self.name}')
        fitted = values.view(_FittedView)
        fitted.inputs = self
        fitted.train = train.copy()
        fitted.record = dict(rule=RULES[self.name],
                             features_sha256=_hash(self.table.vocabulary(train)),
                             values_sha256=digest(values))
        return fitted


class _FittedView(np.ndarray):
    """All samples in the feature space of one outer training split."""

    def __getitem__(self, index):
        return np.asarray(self)[index]

    def training(self, train):
        if not np.array_equal(self.train, train):
            raise ValueError(f'{self.inputs.name} was fitted on a different training split')
        result = self[train].view(_TrainingMatrix)
        result.outer = self
        result.kirby_training_id = _hash([self.inputs.source, self.record, self.train.tolist()])
        return result


class _TrainingMatrix(np.ndarray):
    """Inner indices are relative to the ordered outer training samples."""

    def __getitem__(self, index):
        return np.asarray(self)[index]

    def kirby_training_split(self, train_idx, val_idx=None):
        outer = self.outer
        train = outer.train[train_idx]
        # Reuse only this outer fold's inner matrices across models and budgets.
        # Inner validation samples are transformed using the training vocabulary.
        key = train.tobytes()
        cache = outer.__dict__.setdefault('_splits', {})
        if key not in cache:
            values = outer.inputs.table.view(train, sample_indices=outer.train)
            if (values.ndim != 2 or len(values) != len(outer.train) or not values.shape[1]
                    or not np.isfinite(values).all()):
                raise ValueError(f'Invalid inner training view for {outer.inputs.name}')
            cache[key] = values
        values = cache[key]
        return values[train_idx], None if val_idx is None else values[val_idx]


def entropy_view(folder, heavy, light):
    from experiments import _shared
    from experiments.papers import representation_cache as views
    from kirby.representations.antibody import esm2_entropy_table

    private = Path(os.environ['KIRBY_PAPERS_RUN']) / 'cache' / 'rep_cache' / folder.name
    if folder.parent.resolve() != private.parent.resolve() or private.is_symlink():
        raise ValueError(f'Expected a private view folder at {private}')
    build = os.environ.get('KIRBY_PAPERS_BUILD_ENTROPY') == '1'
    identity = _shared._ab_row_identity(heavy, light)
    if build:
        private.mkdir(parents=True, exist_ok=True)
        _shared._write_rep_identity_now(private, identity)
    _shared._check_or_write_rep_identity(private, identity)
    table = esm2_entropy_table(heavy, light, cache_dir=private / views.ENTROPY_INPUTS,
                               read_only=not build)
    return TrainingView(views.ENTROPY_VIEW, table, table.identity, table.shape)


def attach(data):
    """Start with ordered molecules and reaction components, never cached feature lists."""
    reps = data['reps']
    name = 'onehot_components'
    if name in reps and not isinstance(reps[name], (TrainingView, _FittedView)):
        from kirby.representations.reaction import ReactionComponentTable
        components = data.get('components')
        if components is None or len(components) != len(data['labels']):
            raise ValueError('Reaction features need the ordered reaction components')
        table = ReactionComponentTable(components)
        reps[name] = TrainingView(name, table, table.components, reps[name].shape)

    name = 'graph_kernel'
    if name in reps and not isinstance(reps[name], (TrainingView, _FittedView)):
        from kirby.representations.molecular import graph_kernel_table
        smiles = data.get('smiles')
        if smiles is None or len(smiles) != len(data['labels']):
            raise ValueError('Graph kernel needs the ordered molecules')
        smiles = list(smiles)
        reps[name] = TrainingView(name, graph_kernel_table(smiles), smiles, reps[name].shape)


def prepare(data, reps):
    """Give one experiment its own view mapping without changing the next experiment's inputs."""
    inputs = dict(data, reps=dict(reps))
    attach(inputs)
    return inputs['reps']


def fold_details(reps):
    """Record which features were used when the view depends on the training split."""
    names = sorted(RULES.keys() & reps.keys())
    if not names:
        return {}
    if any(not isinstance(reps[name], _FittedView) for name in names):
        raise ValueError('Fit training views before recording their features')
    return dict(training_views={name: reps[name].record for name in names},
                training_view_widths={name: int(reps[name].shape[1]) for name in names})


def for_fold(reps, train):
    """Fit once per outer split and share the fitted views between both searches."""
    result = dict(reps)
    for name in RULES.keys() & reps.keys():
        x = reps[name]
        if isinstance(x, _FittedView):
            if np.array_equal(x.train, train):
                continue
            x = x.inputs
        if not isinstance(x, TrainingView) or x.name != name:
            raise ValueError(f'{name} requires the original inputs for this training split')
        result[name] = x.fit_split(train)
    return result


def training_subset(reps, train):
    return {k: x.training(train) if isinstance(x, _FittedView) else x[train]
            for k, x in reps.items()}


def check(saved, names, description):
    """Reject older all-sample searches even if their widths happen to match."""
    expected = RULES.keys() & set(names)
    details = saved.get('training_views', {})
    if not isinstance(details, dict) or set(details) != expected:
        raise ValueError(f'Missing or different training views for {description}')
    for name, record in details.items():
        if (not isinstance(record, dict) or record.get('rule') != RULES[name]
                or any(not isinstance(record.get(k), str) or not re.fullmatch('[a-f0-9]{64}', record[k])
                       for k in ('features_sha256', 'values_sha256'))):
            raise ValueError(f'Invalid {name} training view for {description}')
