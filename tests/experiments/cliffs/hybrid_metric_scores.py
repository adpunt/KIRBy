#!/usr/bin/env python3
"""Every candidate hybrid, scored by every metric in simeval.py, per fold.

WHAT THIS IS FOR. TBD2 asks which representations and which hybrids the
activity cliff study runs on. This produces the numbers that question waits on:
for each candidate hybrid, searched on one fold's training molecules, how
activity-coherent its neighbourhoods are under each of the metrics in
`tests/experiments/similarity_metrics/simeval.py`. It decides nothing.

ONE ROW IS one candidate hybrid on one fold under one distance coefficient,
plus, for the two noise metrics, one noise condition at one level on one
repetition. Rows are appended to `scores.jsonl` in the output directory as they
are produced, so a session that ends at four hours loses at most the hybrid it
was in the middle of, and a rerun of the same command skips every row already
there. Recovery reruns save each new batch separately until the original
file can be replaced in one operation with one row per measurement.

WHICH MOLECULES THE METRICS READ: that fold's training molecules only.
Adelaide, 2026-11-16: "Over that 80". Every distance matrix, every label and
every scaffold group below is sliced to `train_idx` before a metric sees it.

The Papers ledger runs the five hybrids in the outline plus the ECFP4 and
model-specific single-representation controls. Its similarity search uses
binary inputs only. Its distance winner uses kNN on every prediction task.
The standalone exploratory comparison considers the wider set below.

  experiments._shared.fold_neighbour_space_recipes
      per decided model: 'hybrid' and 'hybrid__general2' (the general tier's
      top two with distinct features)
      shared by every model: 'hybrid__distance1' (the distance search, which
      scores knn and nothing else) and 'hybrid_similarity' (the general tier
      under the similarity objective, which fits no model)

  experiments.cliffs.definitions.restricted_hybrids
      the restricted-input searches: the dataset's 0/1 representations, and
      those plus its count representations, each under the prediction
      objective (one per decided model) and under the similarity objective
      (one, since it fits no model), with the whole representation pool as the
      representation count

So the number of candidates per fold is not fixed at eight: the restricted
searches split four ways rather than two, because the objective and the
restricted representation list are two axes and neither is cut. Every candidate
that builds is scored and named; one that does not build is written to
`refused.json` with the reason, never skipped silently.

The cliff settings supply the coefficients. The paper compares candidates
on four metrics. The other measurements are stored separately.

Usage (no default for the fold count, the repetition count or the output
directory):

    python tests/experiments/cliffs/hybrid_metric_scores.py \\
        --datasets herg_ki,caco2,qm9,logd \\
        --n-folds 5 --repetitions 3 \\
        --output-dir $DATA/cliff_tbd2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for _p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.similarity_metrics import simeval as SE            # noqa: E402
from experiments.noise import noise_timing as NT                    # noqa: E402

from experiments.cliffs import settings as S
from experiments.cliffs import search_identity
from experiments.papers import metric_source, paper3_results

EXP_ID = 'hybrid_metric_scores'

# The seven numbers that do not read injected noise, in simeval's own order.
# simeval.EVALS carries all nine; these are that list without the two noise
# ones. Taken from it rather than retyped, so a change there is not silently
# missed here.
ACTIVITY_EVALS = [e for e in SE.EVALS
                  if e not in ('noise_detect_auroc', 'noise_recovery')]
NOISE_EVALS = ['noise_detect_auroc', 'noise_recovery']

# Her noise conditions, by the names she uses, mapped to the noiseInject
# condition each one is. Adelaide, 2026-11-18, on outliers and gaussian at
# level 1: "The noise conditions and levels you laid out are fine with me".
# Both are inputs below, so this maps names and chooses nothing.
CONDITION_STRATEGY = {
    'outliers': 'outlier_p05',
    'gaussian': 'gaussian',
    'laplace': 'laplace',
    'student_t': 'student_t_nu5',
    'grouped_wider': 'grouped_wider',
    'grouped_shifted': 'grouped_shifted',
    'censoring': 'censoring',
}


# ──────────────────────────────────────────────────────────────────────────
# the rows already on disk
# ──────────────────────────────────────────────────────────────────────────

def _row_key(row):
    """What makes a row unique, so a rerun can skip it."""
    return metric_source.key(row)


def read_done(path, *, require_inputs=False, saved_inputs=None):
    """Return completed keys. A Papers worker refuses to append to a truncated file."""
    done = set()
    expected = search_identity.dispatched_ids()
    if not Path(path).exists():
        return done
    with open(path) as fh:
        for line in fh:
            if (expected or require_inputs) and not line.endswith('\n'):
                raise ValueError(f'Cannot append after an incomplete line in {path}')
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                search_identity.check(row, expected, path)
                key = _row_key(row)
                if require_inputs:
                    metric_source.check_definition(row, path)
                    token = metric_source.checked_inputs(row, path)
                    if key in done or row.get('metrics_that_raised'):
                        raise ValueError(f'Unverified comparison score for {key} in {path}')
                    paper3_results.check_metric_score(row)
                    if saved_inputs is not None:
                        saved_inputs[key] = token
                done.add(key)
            except (json.JSONDecodeError, KeyError):
                if expected or require_inputs:
                    raise ValueError(f'Cannot resume an incomplete score in {path}')
                continue
    return done


def append_rows(path, rows, *, checked=False):
    """Write and flush to the file descriptor, so a kill between hybrids
    cannot lose a row that was reported as written."""
    path = Path(path)
    identity = search_identity.stamp()
    if identity and not checked:
        read_done(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as fh:
        for r in rows:
            if identity and 'reduced_search_ids' in r:
                search_identity.check(r, identity['reduced_search_ids'], path)
            fh.write(json.dumps(dict(r, **identity), default=str, separators=(',', ':')) + '\n')
        fh.flush()
        os.fsync(fh.fileno())


class _RecoveryScores:
    """Keep a rerun separate until every successful replacement is on disk."""

    def __init__(self, path, settings, request, *, validate=None):
        self.path = path
        self.settings = settings
        self.validate = validate
        self.expected = search_identity.dispatched_ids()
        self.done = set()
        self.selected = {}
        self.duplicates = False
        self.parts = {path: self._scan(path)}
        # Resume only batches for the same source file, settings and request.
        token = hashlib.sha256(json.dumps(
            [self.parts[path], settings, request, self.expected], sort_keys=True).encode()).hexdigest()
        self.folder = path.parent / ('.recovery-' + token)
        for part in sorted(self.folder.glob('*.jsonl')):
            # macOS writes AppleDouble metadata beside files on external disks.
            # These companions never contain recovery scores.
            if part.name.startswith('._'):
                continue
            self.parts[part] = self._scan(part)

    def _scan(self, path):
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for number, line in enumerate(source):
                digest.update(line)
                if line.isspace():
                    continue
                if not line.endswith(b'\n'):
                    raise ValueError(f'Incomplete score in {path}')
                row = json.loads(line)
                search_identity.check(row, self.expected, path)
                if self.validate is not None:
                    self.validate(row)
                key = _row_key(row)
                current = (not row.get('noise_condition')
                           or row.get('recovery_settings') == self.settings)
                if path != self.path and not current:
                    raise ValueError(f'Wrong recovery settings in {path}')
                # Earlier retries could append the same measurement repeatedly.
                # Preserve the current row regardless of the order on disk.
                fingerprint = hashlib.sha256(json.dumps(
                    row, sort_keys=True, separators=(',', ':')).encode()).digest()
                if key in self.selected:
                    self.duplicates = True
                    if key in self.done:
                        if current and fingerprint != self.selected[key][2]:
                            raise ValueError(f'Conflicting scores for {key} in {path}')
                        continue
                self.selected[key] = (path, number, fingerprint)
                if current:
                    self.done.add(key)
        return digest.hexdigest()

    def save(self, rows):
        """Only completed batches are visible on restart."""
        self.folder.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.folder, delete=False) as temp:
            tmp = Path(temp.name)
        part = tmp.with_suffix('.jsonl')
        try:
            append_rows(tmp, rows, checked=True)
            os.replace(tmp, part)
        finally:
            tmp.unlink(missing_ok=True)
        self.parts[part] = self._scan(part)

    def publish(self):
        if len(self.parts) == 1 and not self.duplicates:
            return
        keep = {(p, i) for p, i, _ in self.selected.values()}
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as temp:
            tmp = Path(temp.name)
        try:
            with tmp.open('wb') as target:
                for path, original in self.parts.items():
                    digest = hashlib.sha256()
                    with path.open('rb') as source:
                        for i, line in enumerate(source):
                            digest.update(line)
                            if (path, i) in keep:
                                target.write(line)
                    if digest.hexdigest() != original:
                        raise ValueError(f'Scores changed during recovery in {path}')
                target.flush()
                os.fsync(target.fileno())
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)
        for part in self.parts:
            if part != self.path:
                part.unlink(missing_ok=True)
        if self.folder.exists():
            try:
                self.folder.rmdir()
            except OSError:
                pass  # An interrupted write may have left an unpublished batch.


# ──────────────────────────────────────────────────────────────────────────
# candidates
# ──────────────────────────────────────────────────────────────────────────

def candidate_hybrids(data, dataset_name, *, train_idx, fold_i, n_folds,
                      verbose=True, papers=False):
    """{name: (matrix over this fold's training molecules, provenance)} and
    {name: why it did not build}.

    The general, distance and similarity recipes come back from
    fold_neighbour_space_recipes as blueprints and are rebuilt here on this
    fold's training molecules. The restricted-input ones come back from
    restricted_hybrids already assembled over every molecule and are sliced.
    """
    from experiments._shared import (build_fold_hybrid,
                                     fold_hybrid_scoring_kwargs,
                                     fold_neighbour_space_recipes,
                                     get_domain_metric, get_model_factories)
    from experiments.cliffs import definitions as D

    reps = {k: np.asarray(v, dtype=np.float64)
            for k, v in (data.get('reps') or {}).items()}
    labels = np.asarray(data['labels']).ravel()
    groups = data.get('groups')
    train_idx = np.asarray(train_idx)
    y_train = labels[train_idx]
    g_train = None if groups is None else np.asarray(groups)[train_idx]
    metric_name, metric_fn, lower_is_better = get_domain_metric(data)
    task_type = data.get('task_type') or 'auto'

    built, refused = {}, {}
    if papers:
        from experiments.decided_grid import decided_models
        models = [m for m in decided_models(dataset_name, 'general') if m != 'knn']
        required = set(metric_source.hybrid_names(models))

    with NT.timed('neighbour_space_recipes'):
        try:
            per_model = fold_neighbour_space_recipes(
                reps, labels, groups, train_idx=train_idx, fold_i=int(fold_i),
                n_outer_folds=int(n_folds), dataset_name=dataset_name,
                augmentations=data.get('augmentations'), task_type=task_type,
                domain=data.get('domain'), verbose=False, include_similarity=not papers)
        except Exception as exc:
            per_model = {}
            refused['general, distance and similarity searches'] = \
                f'{type(exc).__name__}: {exc}'

    tr_reps = {k: v[train_idx] for k, v in reps.items()}
    if 'ecfp4' in tr_reps:
        built['ecfp4'] = tr_reps['ecfp4'], {'space': 'ecfp4', 'single': True,
                                             'search_metric': metric_name}
    for model, entry in per_model.items():
        bases = (entry or {}).get('base') or []
        alternative = next((r for r in bases if r != 'ecfp4'), None)
        if alternative is not None:
            built[f'base__{model}'] = tr_reps[alternative], {
                'space': alternative, 'single': True, 'downstream_model': model,
                'search_metric': metric_name}
        else:
            refused[f'base__{model}'] = 'No other base representation'
    aug = data.get('augmentations') or None
    aug_tr = (None if not aug else
              {k: np.asarray(v)[train_idx] for k, v in aug.items()})

    # A recipe shared by both models ('hybrid__distance1' is knn's and the
    # same for every model, 'hybrid_similarity' fits no model) is built once.
    seen_recipe = {}
    for model, entry in sorted((per_model or {}).items()):
        if entry is None:
            refused[f'every space of {model}'] = \
                'the per-fold general search failed for this model'
            continue
        for space, why in (entry.get('unavailable') or {}).items():
            if papers and (model != models[0] or space not in ('hybrid', 'hybrid__distance1')):
                continue
            refused[f'{space} ({model})'] = why
        for space, (bp, aug_cond) in (entry.get('recipes') or {}).items():
            shared = space in ('hybrid__distance1', 'hybrid_similarity')
            name = space if shared else f'{space}__{model}'
            if papers and (model != models[0] or name not in required):
                continue
            if name in built or name in refused:
                continue
            fp = (space, id(bp))
            if shared and fp in seen_recipe:
                continue
            seen_recipe[fp] = name
            downstream = 'knn' if space == 'hybrid__distance1' else model
            factory = get_model_factories(
                [downstream], 'classification' if task_type == 'classification'
                else 'regression', len(labels)).get(downstream)
            if papers and not callable(factory):
                raise ValueError(f'No {downstream} model for {name} on {dataset_name}')
            score_kw = fold_hybrid_scoring_kwargs(
                bp, model=(factory() if factory else None),
                metric_fn=metric_fn, lower_is_better=lower_is_better)
            try:
                with NT.timed('build_hybrid', hybrid=name):
                    X_tr, _X_va, info = build_fold_hybrid(
                        tr_reps, tr_reps, y_train, bp,
                        augmentations_train=aug_tr, augmentations_val=aug_tr,
                        groups=g_train, **score_kw)
            except Exception as exc:
                refused[name] = f'{type(exc).__name__}: {exc}'
                continue
            X_tr = np.asarray(X_tr, dtype=np.float64)
            built[name] = (X_tr, {
                'space': space,
                'objective': ('similarity' if space == 'hybrid_similarity'
                              else 'predictive'),
                'search_tier': ('general_distance'
                                if space == 'hybrid__distance1' else 'general'),
                'downstream_model': None if space == 'hybrid_similarity' else downstream,
                'shared_by_every_model': bool(shared),
                'aug_condition': aug_cond,
                'built_on': "this fold's training molecules",
                'n_training_molecules': int(len(train_idx)),
                'budget_features': (int(bp.budget)
                                    if getattr(bp, 'budget', None) else None),
                'allocation_method': getattr(bp, 'allocation_method', None),
                'importance_method': getattr(bp, 'importance_method', None),
                'internal_evaluator': getattr(bp, 'internal_evaluator', None),
                'representation_count': getattr(bp, 'n_reps', None),
                'search_metric': metric_name,
                'n_features_assembled': int(X_tr.shape[1]),
            })
            if verbose:
                print(f'    {name}: {X_tr.shape[1]} features', flush=True)

    with NT.timed('restricted_hybrids'):
        selections = [dict(kinds_wanted=('bits',), objectives=('similarity',)),
                      dict(kinds_wanted=('bits+counts',), objectives=('predictive',))] if papers else [{}]
        for selection in selections:
            try:
                rb, rr = D.restricted_hybrids(
                    data, dataset_name, train_idx=train_idx, fold_i=int(fold_i),
                    n_folds=int(n_folds), verbose=verbose, **selection)
            except Exception as exc:
                refused[f'restricted-input searches {selection}'] = f'{type(exc).__name__}: {exc}'
                continue
            refused.update(rr or {})
            for name, (X_all, prov) in (rb or {}).items():
                built[name] = (np.asarray(X_all, dtype=np.float64)[train_idx],
                               dict(prov, search_tier='general'))

    if papers:
        expected = required | {'ecfp4', *(f'base__{model}' for model in models)}
        for name in sorted(expected - built.keys()):
            refused.setdefault(name, 'Missing a required comparison input')
        if built.keys() - expected:
            raise ValueError(f'Unexpected comparison inputs for {dataset_name}: {sorted(built.keys() - expected)}')

    return built, refused


def coefficients_for(X, dataset_name, name, *, stored=None, n_molecules=None):
    """Apply the same coefficient settings to both experiments."""
    from kirby.similarity.preprocessing import feature_kind
    from experiments.noise import cliff_rules as cr
    kind = feature_kind(X)
    stored = S.read() if stored is None else stored

    def distance(matrix, coefficient):
        if coefficient == 'cosine':
            # Match cliff_rules.cosine_sim on empty vectors. scipy returns NaN.
            result = SE.dist_cosine(matrix)
        elif coefficient in cr.REP_DISTANCE_METRICS:
            metric, options = cr.REP_DISTANCE_METRICS[coefficient]
            result = cr.scipy_cdist(matrix, matrix, metric=metric, **options)
        else:
            ctx = cr.CliffContext(np.zeros(len(matrix)), reps={name: matrix},
                                  dataset_name=dataset_name)
            result = 1.0 - cr.coefficient_matrix(ctx, name, coefficient)
        np.fill_diagonal(result, 0.)
        if not np.isfinite(result).all():
            raise ValueError(f'Undefined {coefficient} distance for {dataset_name} {name}')
        return result

    return kind, {c: (lambda a, c=c: distance(a, c))
                  for c in S.coefficients_for(stored, n_molecules or len(X), name, kind)}


def tanimoto_similarity_reference(reps, train_idx, dataset_name):
    """ECFP4 Tanimoto SIMILARITY over this fold's training molecules.

    Two of simeval's numbers read it: cliff_ground_truth picks which molecules
    are cliffs with `>= 0.55`, and diag_ecfp_agreement correlates against
    `1 - it`. Both read it as a similarity, so it is 1 - the Tanimoto distance.
    It is the cliff TARGET, never the yardstick -- simeval's
    EVAL_IS_ACTIVITY_GROUNDED marks cliff_auroc False for that reason.
    """
    for key in ('ecfp4', 'ecfp', 'morgan'):
        if key in reps:
            X = np.asarray(reps[key], dtype=np.float64)[np.asarray(train_idx)]
            return key, 1.0 - SE.dist_tanimoto(X)
    raise KeyError(
        f'{dataset_name} has no ecfp4 representation loaded, so the cliff '
        f'target simeval.cliff_ground_truth reads cannot be built. '
        f'Representations present: {sorted(reps)}')


def activity_scores(D, y, groups, tanimoto_ref, seed=0):
    """The seven numbers that read no injected noise. Each metric is called
    on its own so one that raises does not take the other six with it."""
    cliffs = SE.cliff_ground_truth(tanimoto_ref, y)
    out, failed = {}, {}

    def one(name, fn):
        try:
            with NT.timed('metric', metric=name):
                out[name] = float(fn())
        except Exception as exc:
            out[name] = float('nan')
            failed[name] = f'{type(exc).__name__}: {exc}'

    try:
        with NT.timed('metric', metric='knn_readacross'):
            rho, negrmse = SE.eval_knn_readacross(D, y, groups)
        out['knn_rho'], out['knn_neg_rmse'] = float(rho), float(negrmse)
    except Exception as exc:
        out['knn_rho'] = out['knn_neg_rmse'] = float('nan')
        failed['knn_readacross'] = f'{type(exc).__name__}: {exc}'
    one('modi', lambda: SE.eval_modi_binary(D, y))
    one('patterson', lambda: SE.eval_patterson(D, y, seed=seed))
    one('cliff_auroc', lambda: SE.eval_cliff_auroc(D, y, cliffs))
    one('violation_neg', lambda: SE.eval_violation_rate(D, y))
    one('bedroc', lambda: SE.eval_vs_enrichment(D, y))
    one('diag_ecfp_agreement',
        lambda: SE.diag_ecfp_agreement(D, tanimoto_ref, seed=seed))
    out['n_cliffs'] = int(cliffs.sum())
    return out, failed


def inject(labels, groups, train_idx, condition, level, repetition,
           task_type):
    """(y_noisy over the training rows, corrupted mask, epsilon, provenance).

    `kirby.noise_spec.make_noisy_train_labels`, the same definition the noise
    suite injects with: the level is a fraction of the standard deviation of
    the clean TRAINING labels, and only the training rows are corrupted.
    """
    from kirby.noise_spec import NoiseSpec, make_noisy_train_labels
    strategy = CONDITION_STRATEGY.get(condition)
    if strategy is None:
        raise ValueError(
            f'{condition!r} is not a noise condition this names; they are '
            f'{sorted(CONDITION_STRATEGY)}.')
    spec = NoiseSpec(strategy=strategy, target_effective_noise=float(level),
                     noise_seed=10_000 + int(repetition), dose_units='spread')
    y_noisy, res = make_noisy_train_labels(
        labels, spec, np.asarray(train_idx),
        is_clf=(task_type == 'classification'),
        groups=None if groups is None else np.asarray(groups))
    if res is None:
        raise ValueError(
            f'{condition!r} on a classification dataset gives no epsilon and '
            f'no corrupted mask, so neither noise metric is defined.')
    # WHICH MOLECULES THE MASK MARKS, and why it is not one rule.
    #
    # Both noise metrics take a mask of corrupted molecules: eval_noise_detect
    # is an AUROC against it, eval_noise_recovery a correlation on it.
    #
    # Under outliers a share of the molecules get a much wider error than the
    # rest, so the badly-wrong subset is the molecules whose noise scale is
    # above the smallest one, and that is what the mask marks.
    #
    # Under gaussian every molecule gets the same scale. Reading the subset off
    # the scale there marks NO molecule, because none is above the minimum --
    # and that is the opposite of the truth, which is that every training label
    # was corrupted. kirby.noise_spec.CONSTANT_SCALE_STRATEGIES is the list of
    # conditions that behave that way, so for those the mask is every training
    # molecule.
    #
    # A full mask leaves eval_noise_detect with no negative class and it
    # returns NaN. That is recorded, not worked around: a condition that
    # corrupts everything has no detection problem to score.
    from kirby.noise_spec import CONSTANT_SCALE_STRATEGIES
    scale = np.asarray(res.noise_scale, dtype=float)
    if strategy in CONSTANT_SCALE_STRATEGIES:
        mask = np.ones(len(scale), dtype=bool)
        mask_rule = ('every training molecule: this condition gives them all '
                     'the same noise scale')
    else:
        mask = scale > (scale.min() + 1e-12)
        mask_rule = 'the molecules whose noise scale is above the smallest one'
    eps = np.asarray(res.epsilon, dtype=float)
    prov = {
        'noise_condition': condition,
        'noiseinject_strategy': strategy,
        'noise_level_fraction_of_training_label_sd': float(level),
        'repetition': int(repetition),
        'noise_seed': int(spec.noise_seed),
        'clean_training_label_sd': float(res.clean_label_sd),
        'target_noise_label_units': float(res.target_dose_label_units),
        'realised_noise_label_units': float(res.realised_dose_label_units),
        'realised_noise_fraction_of_sd': float(
            res.realised_dose_fraction_of_spread),
        'corrupted_molecules': int(mask.sum()),
        'corrupted_mask_rule': mask_rule,
        'affected_molecule_fraction': float(res.affected_molecule_fraction),
    }
    return np.asarray(y_noisy, dtype=float), mask, eps, prov


def noise_scores(D, y_noisy, mask, eps):
    """The two numbers that read injected noise, and whether each is defined.

    `noise_detect_auroc` is an AUROC against the corrupted mask, so a
    condition that corrupts every training molecule leaves it with no negative
    class and simeval returns NaN. `noise_recovery` is a correlation on the
    corrupted molecules and is defined in that case.
    """
    out, failed = {}, {}
    for name, fn in (('noise_detect_auroc',
                      lambda: SE.eval_noise_detect(D, y_noisy, mask)),
                     ('noise_recovery',
                      lambda: SE.eval_noise_recovery(D, y_noisy, mask, eps))):
        try:
            with NT.timed('metric', metric=name):
                out[name] = float(fn())
        except Exception as exc:
            out[name] = float('nan')
            failed[name] = f'{type(exc).__name__}: {exc}'
    out['noise_detect_defined'] = bool(np.isfinite(out['noise_detect_auroc']))
    out['noise_recovery_defined'] = bool(np.isfinite(out['noise_recovery']))
    out['all_training_molecules_corrupted'] = bool(mask.all())
    return out, failed


# ──────────────────────────────────────────────────────────────────────────
# one dataset
# ──────────────────────────────────────────────────────────────────────────

def recovery_percent(clean, damaged, treated):
    """Equation eq:recovery, undefined within 2 percent of the clean score."""
    if not all(np.isfinite(v) for v in (clean, damaged, treated)):
        return None
    if abs(clean - damaged) <= .02 * abs(clean):
        return None
    return float(100 * (treated - damaged) / (clean - damaged))


def cleanup_recovery(dataset, data, X, distances, y, noisy, groups, reference,
                     fold, coefficient, stored):
    """Use only outer training molecules, scoring on inner held-out scaffolds."""
    from types import SimpleNamespace
    from sklearn.model_selection import GroupKFold
    from experiments.cliffs import cliff_aware_cleanup as C
    from experiments.decided_grid import decided_models

    detectors = S.methods_for('outlier_detection_methods', C.known_detectors(), stored)
    cleanups = S.methods_for('label_handling_methods', C.known_cleanups(False), stored)
    metric = C.get_domain_metric(data)
    models = [m for m in decided_models(dataset, 'general') if m != 'knn']
    factories = C.get_model_factories(models, 'regression', len(data['labels']))
    results = []
    for inner, (train, test) in enumerate(GroupKFold(n_splits=int(stored['recovery_inner_folds'])).split(X, y, groups)):
        xtr, xva = X[train], X[test]
        ytr, yva = noisy[train], y[test]
        gtr = groups[train]
        flags = SE.cliff_ground_truth(reference[np.ix_(train, train)], ytr)
        dist = distances[np.ix_(train, train)].copy()
        np.fill_diagonal(dist, np.inf)
        ks = C.n07.sweep_ks()
        idx = np.argsort(dist, axis=1)[:, :min(max(ks), len(train)-1)]
        lists = dict(available=True, idx_train=idx,
                     dist_train=np.take_along_axis(dist, idx, axis=1))
        setting = SimpleNamespace(name=coefficient, space='candidate')
        sim = SimpleNamespace(
            kept=[(setting, k, scheme) for k in ks
                  for scheme in C.n44.ss.SWEPT_NEIGHBOUR_SCHEMES],
            nb={coefficient: lists},
            with_scheme=lambda s, scheme: dict(lists, scheme=scheme))
        targets = C.n44.n23.correction_targets_cached(
            dataset, xtr, ytr, gtr, C.n07.targets_needed(cleanups))
        for model in models:
            errors = {}
            u = C._n44_unit(dataset, data, model, 'candidate', fold,
                            xtr, xva, ytr, yva, gtr, train, test,
                            metric, factories, C.n42._Errors(), False)
            sp = C.n44._Space('own', xtr, xva, u)
            sets = C.cleaned_sets(u, sp, sim, detectors, cleanups, targets,
                                  errors, model)
            if not sets:
                raise ValueError(f'{model} returned no cleanup: {errors}')

            def score(training):
                value, reason = C._arm(training, dataset, model, factories[model],
                                       xva, yva, metric[1], metric[0], 'regression', model)
                if reason:
                    raise ValueError(reason)
                return float(value)

            clean = score(dict(X=xtr, y=y[train]))
            damaged = score(dict(X=xtr, y=ytr))
            for record, _, _, cleaned in sets:
                if cleaned is None:
                    results.append(dict(record, inner_fold=inner, model=model,
                                        refused=errors or 'No cleaned training set'))
                    continue
                restored = C.n25.put_back(cleaned, flags, xtr, ytr)
                scores = dict(damaged=damaged, cleaned=score(cleaned),
                              cliff_put_back=score(restored))
                results.append(dict(
                    record, model=model, inner_fold=inner, metric=metric[0],
                    clean=clean, scores=scores,
                    recovery_percent={key: recovery_percent(clean, damaged, v)
                                      for key, v in scores.items()}))
    return results


def check_environment(verbose=True):
    """Import everything the run reaches, and say which Python did it.

    Run before any dataset is touched. A stale NoiseInject checkout on the
    server, or a shell where setup.sh was never sourced, raised here after the
    representations had already been loaded; this costs seconds instead.
    Returns the modules run_dataset needs, so they are imported exactly once.
    """
    import platform
    from experiments._shared import load_data, fold_searches  # noqa: F401
    from experiments.noise.noise_helpers import noise_outer_folds
    from experiments.cliffs import definitions as _D           # noqa: F401
    from kirby.noise_spec import (NoiseSpec,                   # noqa: F401
                                  CONSTANT_SCALE_STRATEGIES)
    from kirby.find_best_hybrid import find_best_hybrid        # noqa: F401
    import noiseInject
    import experiments.dataset_policy                          # noqa: F401
    if verbose:
        print(f'  python {platform.python_version()} at {sys.executable}',
              flush=True)
        print(f'  noiseInject from {Path(noiseInject.__file__).parent}',
              flush=True)
        print(f'  {len(SE.EVALS)} metrics from {Path(SE.__file__).name}: '
              f'{", ".join(SE.EVALS)}', flush=True)
    return load_data, noise_outer_folds


def _write_record(path, record):
    """Keep the last complete count or refusal record through a wall timeout."""
    if path.is_symlink():
        raise ValueError(f'Linked comparison record at {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fh:
        tmp = Path(fh.name)
    try:
        with tmp.open('w') as fh:
            json.dump(record, fh, indent=2, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _prior_refusal(path, request):
    """Only an identical Papers request can resolve an earlier refusal."""
    if path.is_symlink():
        raise ValueError(f'Linked comparison record at {path}')
    if not path.exists():
        return None
    prior = path.read_bytes()
    saved = json.loads(prior)
    if saved and (not isinstance(saved, dict) or saved.get('request') != request):
        raise ValueError(f'Missing or different comparison request in {path}')
    return prior


def _resolve_refusal(path, prior, request):
    if prior is None:
        return
    if prior != _prior_refusal(path, request):
        raise ValueError(f'Refusal changed during comparison at {path}')
    history = path.with_name(path.name + '.' + hashlib.sha256(prior).hexdigest() + '.resolved')
    if history.is_symlink() or (history.exists() and history.read_bytes() != prior):
        raise ValueError(f'Conflicting past refusal at {history}')
    os.replace(path, history)


def run_dataset(dataset_name, *, n_folds, repetitions, conditions, level,
                output_dir, only_folds=None, verbose=True,
                environment=None, scores_only=False, recovery_from=None):
    """Every candidate hybrid on every requested fold, appended as it is
    scored. Returns (rows written, refusals)."""
    load_data, noise_outer_folds = environment or check_environment(verbose)

    out_dir = Path(output_dir)
    scores_path = out_dir / 'scores.jsonl'
    stored = S.read()
    if scores_only and recovery_from is not None:
        raise ValueError('Choose the similarity scores or a separate recovery comparison')
    recovery = not scores_only and bool(stored.get('outlier_detection_methods')
                                        and stored.get('label_handling_methods')
                                        and stored.get('recovery_inner_folds'))
    recovery_settings = {k: stored.get(k) for k in (
        'recovery_inner_folds', 'outlier_detection_methods', 'label_handling_methods')}
    identity = search_identity.stamp()
    sources = None
    if recovery_from is not None:
        from experiments.papers.metric_recovery import validate_settings
        validate_settings(stored)
        if (Path(recovery_from).resolve().parent == out_dir.resolve() or scores_path.is_symlink()
                or out_dir.is_symlink() or (scores_path.exists() and scores_path.stat().st_nlink != 1)):
            raise ValueError('Use a separate directory for recovery')
        sources = metric_source.records(recovery_from, search_identity.dispatched_ids())
        out_dir.mkdir(parents=True, exist_ok=True)
        if not scores_path.exists():
            scores_path.touch(exist_ok=False)
    refused_path = out_dir / f'{dataset_name}__refused.json'
    if identity:
        relevant = stored
        if scores_only or sources is not None:
            from experiments.cliffs.required import coefficient_choices
            relevant = coefficient_choices(stored)
            if sources is not None:
                relevant.update(recovery_settings)
        request = dict(identity, dataset=dataset_name, n_folds=n_folds,
                       folds=sorted(only_folds or range(n_folds)), conditions=sorted(conditions),
                       level=level, repetitions=repetitions,
                       settings=hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest())
        prior = _prior_refusal(refused_path, request)
    pending = None
    if recovery and scores_path.exists():
        def validate(row):
            metric_source.check(row, sources, stored)

        pending = _RecoveryScores(scores_path, recovery_settings,
                                  [dataset_name, n_folds, only_folds, conditions, level, repetitions],
                                  validate=validate if sources is not None else None)
    saved_inputs = {}
    done = pending.done if pending is not None else read_done(
        scores_path, require_inputs=scores_only, saved_inputs=saved_inputs)
    counts_path = out_dir / f'{dataset_name}__counts.json'
    if identity and counts_path.exists():
        search_identity.check(json.loads(counts_path.read_text()), identity['reduced_search_ids'], counts_path)
    print(f'\n{"=" * 70}\n{dataset_name}: {len(done)} rows already on disk\n'
          f'{"=" * 70}', flush=True)

    t0 = time.time()
    data = load_data(dataset_name)
    labels = np.asarray(data['labels']).ravel()
    groups = data.get('groups')
    reps = data.get('reps') or {}
    task_type = data.get('task_type') or 'regression'
    print(f'  loaded in {time.time() - t0:.0f}s: {len(labels)} molecules, '
          f'{len(reps)} representations, task {task_type}', flush=True)

    config = {'n_splits': int(n_folds)}
    if only_folds:
        config['only_folds'] = list(only_folds)
    folds, n_outer = noise_outer_folds(data, config)

    from experiments.dataset_policy import noise_groups_for
    noise_groups = noise_groups_for(data)[0] if any(
        c.startswith('grouped_') for c in conditions) else None
    counts = {}
    written, refusals = 0, {}

    for fold_i, train_idx, val_idx in folds:
        print(f'\n  fold {fold_i} of {n_outer}: {len(train_idx)} training '
              f'molecules, the ones the metrics read', flush=True)
        y_train = labels[np.asarray(train_idx)]
        g_train = (None if groups is None
                   else np.asarray(groups)[np.asarray(train_idx)])
        if g_train is None:
            refusals[f'fold {fold_i}'] = 'No scaffold groups'
            continue
        try:
            ecfp_name, tan_ref = tanimoto_similarity_reference(
                reps, train_idx, dataset_name)
        except (KeyError, ValueError) as exc:
            refusals[f'fold {fold_i}'] = str(exc)
            continue

        if scores_only or sources is not None:
            fold_inputs = metric_source.inputs(train_idx, val_idx, y_train, g_train, tan_ref)
        injections = {}

        def injected(cond, r):
            if (cond, r) not in injections:
                noisy, mask, eps, prov = inject(labels, noise_groups, train_idx, cond, level, r, task_type)
                token = metric_source.inputs(noisy, mask, eps) if scores_only or sources is not None else None
                injections[cond, r] = noisy, mask, eps, prov, token
            return injections[cond, r]

        with NT.timed('candidates', fold=int(fold_i)):
            built, refused = candidate_hybrids(
                data, dataset_name, train_idx=train_idx, fold_i=fold_i,
                n_folds=n_outer, verbose=verbose, papers=scores_only or sources is not None)
        counts[int(fold_i)] = {
            'hybrids': sum(not p.get('single') for x, p in built.values()),
            'single': sum(bool(p.get('single')) for x, p in built.values())}
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_record(counts_path, dict(counts, **identity))
        for k, v in (refused or {}).items():
            refusals[f'fold {fold_i}: {k}'] = v
            print(f'    no {k}: {v}', flush=True)
        print(f'    {len(built)} candidate hybrids built', flush=True)

        for name, (X, prov) in sorted(built.items()):
            if scores_only or sources is not None:
                features = metric_source.inputs(X)
            kind, coeffs = coefficients_for(
                X, dataset_name, prov['space'] if prov.get('single') else name,
                stored=stored, n_molecules=len(labels))
            rows = []

            def collect(row):
                if scores_only:
                    try:
                        metric_source.check_definition(row, scores_path)
                        paper3_results.check_metric_score(row)
                    except (KeyError, TypeError, ValueError) as exc:
                        refusals[str(_row_key(row))] = row.get('metrics_that_raised') or str(exc)
                        return
                rows.append(row)

            for coeff_name, coeff_fn in sorted(coeffs.items()):
                base_key = (dataset_name, int(fold_i), name, coeff_name)
                clean_key = base_key + (None, None, None)
                wanted = ([] if sources is not None else [clean_key]) + [
                    base_key + (c, float(level), int(r))
                    for c in conditions for r in range(int(repetitions))]
                for k in wanted:
                    if k in saved_inputs:
                        noisy_token = '' if k == clean_key else injected(k[4], k[6])[-1]
                        if metric_source.measurement(fold_inputs, features, noisy_token) != saved_inputs[k]:
                            raise ValueError(f'Changed hybrid, fold or injected labels for {k}')
                if all(k in done for k in wanted):
                    continue
                with NT.timed('distance_matrix', hybrid=name,
                              coefficient=coeff_name):
                    try:
                        Dm = coeff_fn(X)
                    except ValueError as exc:
                        if not (scores_only or sources is not None):
                            raise
                        refusals[str(base_key)] = str(exc)
                        continue
                Dm = np.asarray(Dm, dtype=np.float64)
                common = dict(
                    dataset=dataset_name, fold=int(fold_i), hybrid=name,
                    coefficient=coeff_name, feature_kind=kind,
                    n_molecules=int(len(labels)),
                    n_training_molecules=int(len(train_idx)),
                    n_features=int(X.shape[1]),
                    ecfp_reference=ecfp_name,
                    label_metric=prov.get('search_metric'), **{
                        f'provenance_{k}': v for k, v in prov.items()})
                if scores_only or sources is not None:
                    from experiments.noise.cliff_rules import GAP_COMPARISON
                    common['gap_comparison'] = GAP_COMPARISON

                if sources is None and clean_key not in done:
                    sc, failed = activity_scores(Dm, y_train, g_train, tan_ref)
                    if scores_only:
                        sc['comparison_inputs'] = metric_source.measurement(fold_inputs, features, '')
                    collect(dict(common, noise_condition=None, noise_level=None, repetition=None,
                                 metrics_that_raised=failed or None, **sc))

                for cond in conditions:
                    for r in range(int(repetitions)):
                        if base_key + (cond, float(level), int(r)) in done:
                            continue
                        try:
                            y_noisy, mask, eps, nprov, noisy_token = injected(cond, r)
                        except Exception as exc:
                            refusals[f'fold {fold_i}: {cond} level {level} '
                                     f'repetition {r}'] = \
                                f'{type(exc).__name__}: {exc}'
                            continue
                        if sources is None:
                            sc, failed = noise_scores(Dm, y_noisy, mask, eps)
                        else:
                            sc, failed = {}, []
                        if sources is not None or scores_only:
                            token = metric_source.measurement(fold_inputs, features, noisy_token)
                            sc['comparison_inputs'] = token
                            if sources is not None:
                                key = base_key + (cond, float(level), int(r))
                                sc['original_score'] = metric_source.original_score(sources, key, token)
                        if recovery:
                            sc['recovery_settings'] = recovery_settings
                            sc['recovery_percent'] = cleanup_recovery(
                                dataset_name, data, X, Dm, y_train, y_noisy, g_train,
                                tan_ref, fold_i, coeff_name, stored)
                        # nprov carries its own noise_condition and repetition,
                        # so the row is built by update, not by keyword: the
                        # three resume-key columns are written last and are the
                        # ones _row_key reads.
                        row = dict(common)
                        row.update(nprov)
                        row.update(sc)
                        row.update(noise_condition=cond,
                                   noise_level=float(level),
                                   repetition=int(r),
                                   metrics_that_raised=failed or None)
                        if sources is not None:
                            metric_source.check(row, sources, stored)
                        collect(row)

            if rows:
                with NT.timed('result', hybrid=name, fold=int(fold_i)):
                    if pending is None:
                        append_rows(scores_path, rows, checked=True)
                    else:
                        pending.save(rows)
                written += len(rows)
                done.update(_row_key(r) for r in rows)
                print(f'      {name}: {len(rows)} rows written '
                      f'({written} this session)', flush=True)

    if refusals:
        _write_record(refused_path, dict(request=request, refused=refusals) if identity else refusals)
        print(f'\n  {len(refusals)} refusals written to {refused_path}', flush=True)
    else:
        if pending is not None:
            pending.publish()
        if identity and prior is not None:
            if sorted(counts) != request['folds'] or not all(v['hybrids'] for v in counts.values()):
                raise ValueError(f'Incomplete retry of {refused_path}')
            _resolve_refusal(refused_path, prior, request)
    return written, refusals


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets',
                    help='comma separated. Adelaide, 2026-11-18, on herg: '
                         '"we\'re obviously not running herg or herg_blocking"')
    ap.add_argument('--n-folds', type=int,
                    help='the outer fold count the per-fold searches are '
                         'filed under. No default: not decided.')
    ap.add_argument('--repetitions', type=int,
                    help='how many times each noise condition is injected at '
                         'the level, each on its own seed. No default: not '
                         'decided.')
    ap.add_argument('--output-dir',
                    help='where scores.jsonl and the timing logs go')
    work = ap.add_mutually_exclusive_group()
    work.add_argument('--scores-only', action='store_true',
                      help='Compute the similarity scores independently of cleanup choices')
    work.add_argument('--recovery-from', type=Path,
                      help='Only compute recovery for injections from the verified comparison file')
    ap.add_argument('--only-folds', default=None,
                    help='comma separated fold numbers, to run some of the '
                         'folds now and the rest later')
    ap.add_argument('--noise-conditions', default='outliers,gaussian',
                    help='Adelaide, 2026-11-18: "The noise conditions and '
                         'levels you laid out are fine with me"')
    ap.add_argument('--noise-level', type=float, action='append',
                    help='a fraction of the standard deviation of the clean '
                         'training labels')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--check-environment-only', action='store_true',
                    help='import everything the run reaches, print which '
                         'Python and which noiseInject, and stop')
    a = ap.parse_args(argv)

    if a.check_environment_only:
        check_environment(not a.quiet)
        print('  every import the run reaches is in place', flush=True)
        return 0
    datasets = [d.strip() for d in (a.datasets or '').split(',') if d.strip()]
    if not datasets or not a.output_dir or not a.n_folds or a.n_folds < 2 or not a.repetitions or a.repetitions < 1:
        ap.error('Specify --datasets, --output-dir, --n-folds (at least 2) and --repetitions (at least 1)')
    conditions = list(dict.fromkeys(c.strip() for c in a.noise_conditions.split(',') if c.strip()))
    only = (None if not a.only_folds else
            [int(x) for x in a.only_folds.split(',') if x.strip()])
    unknown = [c for c in conditions if c not in CONDITION_STRATEGY]
    if unknown:
        ap.error(f'unknown noise conditions {unknown}; '
                 f'they are {sorted(CONDITION_STRATEGY)}')

    previous = os.environ.get('KIRBY_SEARCH_BUDGETS')
    os.environ['KIRBY_SEARCH_BUDGETS'] = ','.join(map(str, metric_source.budgets()))
    try:
        return _compare(a, datasets, conditions, only)
    finally:
        if previous is None:
            os.environ.pop('KIRBY_SEARCH_BUDGETS', None)
        else:
            os.environ['KIRBY_SEARCH_BUDGETS'] = previous


def _compare(a, datasets, conditions, only):
    print('\nchecking the environment', flush=True)
    environment = check_environment(not a.quiet)
    print('  every import the run reaches is in place', flush=True)
    S.values('coefficients')
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    failures = 0
    for ds in datasets:
        with NT.log_to(NT.timing_path(out_dir, EXP_ID, ds, 'all'),
                       experiment=EXP_ID, dataset=ds, condition='all'):
            with NT.timed('run'):
                for level in dict.fromkeys(a.noise_level or [1.0]):
                    written, refusals = run_dataset(
                        ds, n_folds=a.n_folds, repetitions=a.repetitions,
                        conditions=conditions, level=level,
                        output_dir=out_dir, only_folds=only,
                        verbose=not a.quiet, environment=environment,
                        scores_only=a.scores_only, recovery_from=a.recovery_from)
                    total += written
                    failures += len(refusals)
    print(f'\n{total} rows written this session to {out_dir / "scores.jsonl"}',
          flush=True)
    if failures and (a.scores_only or a.recovery_from is not None):
        print(f'Incomplete comparison with {failures} refusals. Check the refusal files in {out_dir}.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
