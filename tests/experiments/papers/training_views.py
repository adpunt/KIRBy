"""Views whose feature list must be learned again on each training split."""
from contextlib import nullcontext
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


def direct_inputs(reps, folds, data):
    """Identify the fixed views and the actual split used by C01, C04 and S01.

    A view learned on training samples has its own per-fold evidence in
    fold_details. Its original matrix must never stand in for those features.
    """
    from experiments.papers.search_inputs import digest

    from kirby.find_best_hybrid import _canonical_bytes, _hash_bytes

    # The experiment records a hash of all samples. The main search uses
    # labels_hash and groups_hash for its training samples alone. Compare
    # their full inputs with the separate digests of all labels and groups.
    labels, groups = np.asarray(data['labels']), data.get('groups')
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(labels):
            raise ValueError('Different sample counts for labels and groups')
    return dict(labels_sha256=digest(labels), groups_sha256=digest(groups) if groups is not None else None,
                labels_hash=_hash_bytes(_canonical_bytes(labels)),
                groups_hash=_hash_bytes(_canonical_bytes(groups)) if groups is not None else None,
                views_sha256={name: digest(values) for name, values in reps.items()
                              if name not in RULES},
                splits=[dict(train_sha256=digest(train), heldout_sha256=digest(test))
                        for train, test in folds])


def _pruned_inputs(task, settings, count, *, current=None):
    """Read existing input records even when the search has no scores or winner yet."""
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers import main_augmentation, pruned_winners, search_inputs

    # These searches predict molecule means. The experiments keep measurements.
    if task in MOLECULE_MEAN_SEARCH_DATASETS:
        return
    stage = None
    if current is not None:
        if current.state is None:
            current.load()
        stage = current.stage_of(current.row(task), 'search_pruned')
    for method in main_augmentation.methods(settings, task):
        directory = main_augmentation.cache(settings, 'pruned', method) / 'papers_inputs'
        present = directory.exists() or directory.is_symlink()
        if not present and (not stage or method != 'none'):
            continue
        for fold in range(count):
            if stage and method == 'none':
                work = stage['units'].get(main_augmentation.key(fold, method))
                if work and work['status'] == 'ok':
                    pruned_winners.bound_inputs(current.root, settings, task, fold, method=method)
                    winner = pruned_winners.load(current.root, settings, task, fold, method=method)
                    yield fold, winner['input_record']
                    continue
            # No dependency on a search starting. Only inspect inputs that were
            # published atomically before the search began fitting.
            if not present:
                continue
            _, path = search_inputs._paths(settings, task, 'pruned', fold, method)
            if path.exists():
                record, _ = search_inputs._saved(settings, task, 'pruned', fold, method)
                if record is None:
                    raise ValueError(f'Search inputs disappeared at {path}')
                yield fold, record


def _match_pruned_inputs(why, inputs, fold, source):
    if any(source[k] != inputs[k] for k in ('labels_sha256', 'groups_sha256')):
        raise ValueError(f'Different labels or groups for {why} fold {fold}')
    if any(source[k] != v for k, v in inputs['splits'][fold].items()):
        raise ValueError(f'Different training or held-out samples for {why} fold {fold}')
    for name, value in inputs['views_sha256'].items():
        if source['views_sha256'].get(name) != value:
            raise ValueError(f'Different {name} features for {why} fold {fold}')


_EARLY = {'c01': 'paper2', 'c04': 'paper2', 's01': 'paper3'}


def _fixed(inputs, splits):
    """Compare the same full sample hashes in both papers and in Pruned."""
    return dict(labels_sha256=inputs['labels_sha256'], groups_sha256=inputs['groups_sha256'],
                views_sha256={k: v for k, v in inputs['views_sha256'].items() if k not in RULES},
                splits=splits)


def _compare_inputs(why, inputs, prior):
    if any(inputs[k] != prior[k] for k in ('labels_sha256', 'groups_sha256')):
        raise ValueError(f'Different labels or groups for {why}')
    if inputs['views_sha256'] != prior['views_sha256']:
        raise ValueError(f'Different fixed features for {why}')
    for fold, split in enumerate(prior['splits']):
        # A one-fold S01 check cannot say anything about the remaining folds.
        if fold < len(inputs['splits']) and inputs['splits'][fold] not in (None, split):
            raise ValueError(f'Different training or held-out samples for {why} fold {fold}')


def _completed_inputs(current, row, task, settings):
    """Older experiments can have a finished result but no separate input file."""
    from experiments.papers import audit, full_check, plan

    for key, step in _EARLY.items():
        stage = current.stage_of(row, step)
        if not stage or stage['units'].get(key, {}).get('status') != 'ok':
            continue
        path = plan.result_file(current.root, step, task, key)
        full_check._plain(current.root, path)
        stamp = audit._stamp(path)
        result = json.loads(path.read_text())
        expected = 1 if key == 's01' and settings.get('paper3_smoke') else settings['n_outer_folds']
        try:
            name = (result.get('prediction_task') or result.get('dataset')
                    or (result.get('meta') or {}).get('dataset'))
            values = (result['_meta'] if key == 'c01' else result)['direct_inputs']
            if (name != task or stamp != audit._stamp(path) or result.get('skipped')
                    or result.get('result_status') not in (None, 'ok') or len(values['splits']) != expected):
                raise ValueError(f'Check the saved inputs at {path}')
            yield key, _fixed(values, values['splits'])
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f'Check the saved inputs at {path}') from exc


def _shared_inputs(root, settings, task, key, inputs, *, current=None):
    """Record all outer splits before a fit. Writers hold the same lock as search_inputs.begin."""
    from experiments.papers import full_check

    why = f'{task} {key}'
    count = settings['n_outer_folds']
    if not task or Path(task).name != task:
        raise ValueError(f'Check the prediction task for {key}')
    path = root / 'experiment_inputs' / f'{task}.json'
    full_check._plain(root, path)
    known = None
    if path.exists():
        record = json.loads(path.read_text())
        known = record.get('inputs') if isinstance(record, dict) else None
        if (not isinstance(known, dict) or record.get('sha256') != _hash([task, known])
                or len(known.get('splits', ())) not in ((1, count) if settings.get('paper3_smoke') else (count,))):
            raise ValueError(f'Check the saved inputs at {path}')
        _compare_inputs(why, inputs, known)

    if current is None:
        return
    row = current.state.get('rows', {}).get(task)
    stage = current.stage_of(row, _EARLY.get(key, 'search_pruned')) if row else None
    if not stage or stage['units'].get(key, {}).get('status') != 'running':
        return
    expected = 1 if key == 's01' and settings.get('paper3_smoke') else count
    if len(inputs['splits']) != expected:
        raise ValueError(f'Check the number of outer folds for {why}')
    if known and len(known['splits']) >= expected:
        return
    from experiments.papers import augmentation
    if inputs['views_sha256'].keys() != set(augmentation.views_for(task)['general']).difference(RULES):
        raise ValueError(f'Check fixed features for {why}')
    for other, saved in _completed_inputs(current, row, task, settings):
        _compare_inputs(f'{why} and {other}', inputs, saved)
    # Only a matching first fold from a private S01 check can be extended.
    full_check._save(root, path, dict(inputs=inputs, sha256=_hash([task, inputs])))


def pruned_inputs(current, settings, source, splits):
    """Compare Pruned even if an experiment started first or is still fitting."""
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers import main_augmentation

    task, fold = source['task'], source['fold']
    if task in MOLECULE_MEAN_SEARCH_DATASETS:
        return
    method = source.get('augmentation', {}).get('method', 'none')
    key = main_augmentation.key(fold, method)
    if splits is None:
        # A caller that supplies only one fold may check it but cannot publish all folds.
        records = [None] * settings['n_outer_folds']
        records[fold] = {k: source[k] for k in ('train_sha256', 'heldout_sha256')}
        _shared_inputs(current.root, settings, task, key, _fixed(source, records))
    else:
        records = [dict(train_sha256=train, heldout_sha256=test) for train, test in splits]
        _shared_inputs(current.root, settings, task, key, _fixed(source, records), current=current)


def experiment_inputs(task, key, reps, folds, data):
    """Check the split before fitting. The ledger checks again when reading the result."""
    inputs = direct_inputs(reps, folds, data)
    root = os.environ.get('KIRBY_PAPERS_RUN')
    if root:
        from experiments.papers import ledger
        if (Path(root) / ledger.SETTINGS_NAME).is_file():
            settings = ledger.read_settings(root)
            current = ledger.PapersLedger(root)
            records = _fixed(inputs, inputs['splits'])
            claimed = current if current.path.is_file() else None
            with current.locked(write=False) if claimed else nullcontext():
                for fold, source in _pruned_inputs(task, settings, len(inputs['splits'])):
                    _match_pruned_inputs(f'{task} {key}', inputs, fold, source)
                _shared_inputs(current.root, settings, task, key, records, current=claimed)
    return inputs


def check_direct_inputs(saved, reps, folds, data, description):
    """Require the inputs used to compute the scores before a restart can skip work."""
    if saved != direct_inputs(reps, folds, data):
        raise ValueError(f'Different or missing feature values or folds for {description}')


def check_saved_inputs(current, task, key, result, settings, *, compare_learned=False):
    """Check independent results against started folds and verified original winners."""
    from experiments.papers import augmentation

    why = f'{task} {key}'
    names = set(augmentation.views_for(task)['general'])
    fixed = names.difference(RULES)
    summary = result['_meta'] if key == 'c01' else result
    inputs = summary.get('direct_inputs')
    if not isinstance(inputs, dict):
        raise ValueError(f'Missing feature values and folds for {why}')
    values = inputs.get('views_sha256')
    splits = inputs.get('splits')
    count = 1 if key == 's01' and settings.get('paper3_smoke') else settings['n_outer_folds']
    if (not isinstance(values, dict) or values.keys() != fixed
            or not isinstance(splits, list) or len(splits) != count
            or any(not isinstance(split, dict) or split.keys() != {'train_sha256', 'heldout_sha256'}
                   for split in splits)
            or any(not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h)
                   for item in [values, *splits] for h in item.values())):
        raise ValueError(f'Incomplete feature values or folds for {why}')

    fingerprint = result.get('input_fingerprint')
    if (not isinstance(fingerprint, dict)
            or any(type(inputs.get(k)) is not int or type(fingerprint.get(k)) is not int
                   or inputs[k] != fingerprint[k] for k in ('labels_hash', 'groups_hash'))
            or any(not isinstance(inputs.get(k), str) or not re.fullmatch('[0-9a-f]{64}', inputs[k])
                   for k in ('labels_sha256', 'groups_sha256'))):
        raise ValueError(f'Different or missing labels or groups for {why}')

    _shared_inputs(current.root, settings, task, key, _fixed(inputs, splits))
    for fold, source in _pruned_inputs(task, settings, count, current=current):
        _match_pruned_inputs(why, inputs, fold, source)
        if key == 's01':
            record = result['folds'][fold]
            widths = {name: rep['dim'] for name, rep in record['reps'].items()}
            if (source.get('training_views', {}) != record.get('training_views', {})
                    or widths != source['widths']):
                raise ValueError(f'Different training features for {why} fold {fold}')
        else:
            # For private examples the result and the Pruned inputs have
            # different directories. Compare the learnt views here as well.
            if compare_learned:
                check_learned(result, source, names & RULES.keys(), key, task, fold)
            widths = result['_rep_dims']['per_rep']
        for name in fixed:
            if source['widths'].get(name) != widths.get(name):
                raise ValueError(f'Different {name} features for {why} fold {fold}')


def check_learned(data, original, names, key, task, fold):
    """Use only the training features recorded on this outer fold."""
    for name in names:
        result = data[name]['profiles_by_fold'][fold] if key == 'c01' else data['per_fold'][fold]
        if (original.get('training_views', {}).get(name) != result['training_views'][name]
                or original['widths'].get(name) != result['training_view_widths'][name]):
            raise ValueError(f'Different {name} features in {key} for {task} fold {fold}')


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
