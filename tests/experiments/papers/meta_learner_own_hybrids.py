#!/usr/bin/env python3
"""A meta-learner over models that each have their own hybrid. One outer fold.

    python tests/experiments/papers/meta_learner_own_hybrids.py DATASET --fold 2 \
        --candidates rf,dnn,lightgbm,svm,gp,xgboost,ngboost --inner-folds K \
        --min-rows N --output <run>/meta_learner

Adelaide's design, 2026-11-05. Stacking (Wolpert 1992), with one search per
model, so each model has its own blueprint and its own feature set.

On one outer fold:

1.  Search every candidate model on the fold's training samples. A candidate that
    is one of the dataset's two recorded models reads the ledger's own search.
    Any other candidate has a search of its own, filed under its own name, so it
    cannot overwrite the two-model search the other experiments read.
2.  Take the top 5 by the score each search gives its best blueprint on those same
    training samples.
3.  Run each model's best blueprint once, on all the training folds. That gives one
    fixed feature set per model (Adelaide, 2026-11-05), used by every fit below.
4.  Split the training folds into inner folds. On each, fit the model on the fixed
    features of the inner training folds and predict the inner held-out fold.
    Every sample in the training folds ends with one prediction per model.
5.  Refit each model on the same fixed features over all the training folds and
    predict the outer held-out fold.
6.  Fit every meta-learner on the predictions from step 4 and score it on the
    predictions from step 5.

The Methods section needs to explain that the blueprint, the fixed
features and the top-5 pick all saw the labels of the inner held-out folds whose
predictions the meta-learner trains on. The outer held-out fold is seen by nothing
until the final score.

Every meta-learner's test score is written. The one that counts has the best
cross-validated score on the training folds' predictions (Adelaide, 2026-11-06),
so it is never picked by its test score.

Compared with, on the same outer fold (Adelaide, 2026-11-06):
  best_model_hybrid     the best candidate's hybrid, by its search score
  plain_average_of_5    the 5 models' predictions averaged
  best_model_base_pair  the best model and single representation over every
                        candidate, by the search score, fitted at full width
  c11's ensembles       written by c11, joined by meta_learner_summary.py

The ledger fills in the required list of candidates, inner fold count and
minimum sample count from RUN_SETTINGS.json.

Read the recorded models from the main search. Each additional model runs
its own reduced search inside this experiment. Each model compares the same
augmentation conditions on training samples before the top five are chosen.

Each model's predictions are saved after each fit, in
<output>/<dataset>__meta_f<k>.predictions/, so a job killed at its time limit
resumes, and adding a meta-learner later fits no downstream model again.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np   # noqa: E402
from kirby._ranking import AUROCError, binary_probabilities, identity as ranking_identity

SEED = 42
#: Adelaide, 2026-11-05: "take N=5 models"; "the top 5".
TOP_N_MODELS = 5
RESULT_SCHEMA = 'meta_learner_own_hybrids_2026_11_05'


# ── The meta-learners ──────────────────────────────────────────────────────
#
# Input: X, one row per sample, one column per model (regression) or per model
# and class (classification, K columns for each model, in `classes` order).
# Output of predict: n values (regression) or an n x K probability matrix.
#
# The families are Adelaide's list of 2026-11-05: linear regression with
# constraints or weighted averages, ridge regression, gradient boosted trees,
# random forests, small nets. The settings inside each family are NOT hers. They
# are in META_LEARNERS below so they can be read and changed, and every one runs.


def _uniform_weights(n_models):
    return np.full(n_models, 1.0 / n_models)


class EqualWeights:
    """The five predictions averaged."""

    def __init__(self, n_classes=None):
        self.k = n_classes

    def fit(self, X, y):
        return self

    def predict(self, X):
        if self.k is None:
            return X.mean(axis=1)
        return X.reshape(len(X), -1, self.k).mean(axis=1)


class SimplexWeights:
    """One weight per model, each at least 0, summing to 1. Fitted to squared
    error (regression) or log loss (classification)."""

    def __init__(self, n_classes=None):
        self.k = n_classes
        self.w = None

    def _blend(self, X, w):
        if self.k is None:
            return X @ w
        return np.einsum('nmk,m->nk', X.reshape(len(X), -1, self.k), w)

    def fit(self, X, y):
        from scipy.optimize import minimize
        n_models = X.shape[1] if self.k is None else X.shape[1] // self.k

        def loss(w):
            p = self._blend(X, w)
            if self.k is None:
                return float(np.mean((p - y) ** 2))
            return -float(np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))))

        res = minimize(loss, _uniform_weights(n_models), method='SLSQP',
                       bounds=[(0, 1)] * n_models,
                       constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1})
        w = np.clip(res.x, 0, None)
        self.w = w / w.sum() if w.sum() > 0 else _uniform_weights(n_models)
        return self

    def predict(self, X):
        return self._blend(X, self.w)


class NonNegativeLinear:
    """Linear regression with every coefficient at least 0, no sum constraint
    (non-negative least squares; Breiman 1996). For classification, one such fit
    per class on that class's probabilities, the output renormalised."""

    def __init__(self, n_classes=None):
        self.k = n_classes
        self.coef = None
        self.intercept = 0.0

    def fit(self, X, y):
        from scipy.optimize import nnls
        if self.k is None:
            mx, my = X.mean(axis=0), y.mean()
            self.coef, _ = nnls(X - mx, y - my)
            self.intercept = my - mx @ self.coef
            return self
        cube = X.reshape(len(X), -1, self.k)
        self.coef = np.stack([nnls(cube[:, :, c], (y == c).astype(float))[0]
                              for c in range(self.k)])
        return self

    def predict(self, X):
        if self.k is None:
            return X @ self.coef + self.intercept
        cube = X.reshape(len(X), -1, self.k)
        p = np.stack([cube[:, :, c] @ self.coef[c] for c in range(self.k)], axis=1)
        p = np.clip(p, 0, None)
        total = p.sum(axis=1, keepdims=True)
        return np.where(total > 0, p / np.where(total > 0, total, 1), 1.0 / self.k)


class _Sklearn:
    """A sklearn-shaped estimator, optionally standardising its input first."""

    def __init__(self, make, n_classes=None, scale=False):
        self.make, self.k, self.scale = make, n_classes, scale

    def fit(self, X, y, groups=None):
        from kirby.find_best_hybrid import _fit_model

        self.m = self.make()
        if self.scale:
            from sklearn.preprocessing import StandardScaler
            self.s = StandardScaler().fit(X)
            X = self.s.transform(X)
        _fit_model(self.m, X, y, groups=groups)
        return self

    def predict(self, X, *, auroc=False):
        if self.scale:
            X = self.s.transform(X)
        if self.k is None:
            return np.asarray(self.m.predict(X))
        if auroc:
            # These models fit positions in the task's sorted class list.
            return binary_probabilities(self.m, X, classes=np.arange(self.k))
        p = np.asarray(self.m.predict_proba(X))
        out = np.zeros((len(X), self.k))
        seen = getattr(self.m, 'classes_', np.arange(self.k))
        out[:, np.asarray(seen, dtype=int)] = p
        return out


def _ridge(alpha, k):
    from sklearn.linear_model import LogisticRegression, Ridge
    if k is None:
        return _Sklearn(lambda: Ridge(alpha=alpha), k, scale=True)
    return _Sklearn(lambda: LogisticRegression(C=1.0 / alpha, max_iter=2000), k, scale=True)


def _gbt(n_estimators, depth, k):
    from lightgbm import LGBMClassifier, LGBMRegressor
    from kirby.hybrid import lgbm_n_jobs   # n_jobs=-1 segfaults once torch is loaded
    cls = LGBMRegressor if k is None else LGBMClassifier
    return _Sklearn(lambda: cls(n_estimators=n_estimators, max_depth=depth,
                                learning_rate=0.05, min_child_samples=5,
                                random_state=SEED, n_jobs=lgbm_n_jobs(), verbose=-1), k)


def _rf(depth, k):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    cls = RandomForestRegressor if k is None else RandomForestClassifier
    return _Sklearn(lambda: cls(n_estimators=300, max_depth=depth,
                                random_state=SEED, n_jobs=-1), k)


def _net(hidden, k):
    from kirby.models.dnn import DNNClassifier, DNNRegressor
    cls = DNNRegressor if k is None else DNNClassifier
    return _Sklearn(lambda: cls(hidden_sizes=hidden, dropout=0.0), k, scale=True)


META_LEARNERS = {
    'equal_weights': lambda k: EqualWeights(k),
    'simplex_weights': lambda k: SimplexWeights(k),
    'nonnegative_linear': lambda k: NonNegativeLinear(k),
    'ridge_a0.01': lambda k: _ridge(0.01, k),
    'ridge_a0.1': lambda k: _ridge(0.1, k),
    'ridge_a1': lambda k: _ridge(1.0, k),
    'ridge_a10': lambda k: _ridge(10.0, k),
    'ridge_a100': lambda k: _ridge(100.0, k),
    'gbt_n50_d2': lambda k: _gbt(50, 2, k),
    'gbt_n200_d2': lambda k: _gbt(200, 2, k),
    'gbt_n50_d3': lambda k: _gbt(50, 3, k),
    'gbt_n200_d3': lambda k: _gbt(200, 3, k),
    'rf_d3': lambda k: _rf(3, k),
    'rf_d5': lambda k: _rf(5, k),
    'rf_full': lambda k: _rf(None, k),
    'net_8': lambda k: _net((8,), k),
    'net_16_8': lambda k: _net((16, 8), k),
}


def _check_auroc_classes(labels, classes):
    if classes is None or len(classes) != 2 or not np.array_equal(np.unique(labels), np.sort(classes)):
        raise AUROCError('Meta-learner training split is missing a class for AUROC')


def _check_auroc_matrix(pred, rows):
    """Each candidate and each meta-learner supplies both class columns."""
    p = np.asarray(pred)
    if (p.shape != (rows, 2) or p.dtype.kind not in 'ufi'
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1)):
        raise AUROCError('Expected two class probabilities per sample for meta-learner AUROC')


def to_metric_space(pred, classes, needs_proba):
    """A meta-learner's output as the metric wants it. Regression passes through;
    classification gives the positive-class probability (or the whole matrix
    with more than two classes) to a probability metric, and hard labels to the
    others."""
    pred = np.asarray(pred)
    if needs_proba and os.environ.get('KIRBY_PAPERS_RUN'):
        _check_auroc_matrix(pred, len(pred))
        return pred[:, 1]
    if pred.ndim == 1:
        return pred
    if needs_proba:
        return pred[:, 1] if pred.shape[1] == 2 else pred
    return np.asarray(classes)[np.argmax(pred, axis=1)]


def score_meta_learners(X_tr, y_tr, X_te, y_te, inner_splits, *, metric_fn,
                        classes=None, needs_proba=False, learners=None, groups=None):
    """{name: {'heldout_score', 'train_rows_cv_score', 'fit_s', 'error'}}.

    y_tr and y_te are the labels as they are. For classification the fit uses
    each label's position in `classes`. Both groups and inner_splits follow X_tr.
    """
    from kirby.find_best_hybrid import _fit_model

    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (len(X_tr),):
            raise ValueError('Expected one group per meta-learner training sample')
    k = None if classes is None else len(classes)
    y_fit = y_tr if classes is None else np.searchsorted(classes, y_tr)
    auroc = bool(needs_proba and os.environ.get('KIRBY_PAPERS_RUN'))
    if auroc:
        _check_auroc_classes(y_tr, classes)
        inner_splits = list(inner_splits)
        for itr, _ in inner_splits:
            _check_auroc_classes(y_tr[itr], classes)

    def score(model, x, y):
        pred = (model.predict(x, auroc=True) if auroc and isinstance(model, _Sklearn)
                else model.predict(x))
        return float(metric_fn(y, to_metric_space(pred, classes, needs_proba)))

    out = {}
    for name, make in (learners or META_LEARNERS).items():
        rec = {'heldout_score': None, 'train_rows_cv_score': None, 'fit_s': None,
               'error': None}
        try:
            t0 = time.time()
            m = _fit_model(make(k), X_tr, y_fit, groups=groups)
            rec['heldout_score'] = score(m, X_te, y_te)
            rec['fit_s'] = round(time.time() - t0, 3)
            cv = []
            for itr, iva in inner_splits:
                mi = _fit_model(make(k), X_tr[itr], y_fit[itr],
                                groups=groups[itr] if groups is not None else None)
                cv.append(score(mi, X_tr[iva], y_tr[iva]))
            rec['train_rows_cv_score'] = float(np.mean(cv)) if cv else None
        except AUROCError:
            raise
        except Exception as exc:
            rec['error'] = f'{type(exc).__name__}: {exc}'
        out[name] = rec
    return out


# ── The candidates' searches ───────────────────────────────────────────────

def candidate_grid(model):
    """The run's search space for one model named by hand. The dataset's own
    two models go through the ledger's search instead."""
    from experiments.decided_grid import (fast_space_lists, full_space_lists,
                                          search_space_mode)
    mode = search_space_mode()
    if mode == 'decided':
        raise ValueError('KIRBY_SEARCH_SPACE is not set to full or fast: this runs '
                         'under the ledger, which sets it from RUN_SETTINGS.json')
    lists = full_space_lists('general') if mode == 'full' else fast_space_lists('general')
    lists.pop('aug_conditions', None)
    return dict(lists, models=[model], tier='general')


def candidate_suffix(model, base_suffix=None):
    """Use separate saved searches for each additional model."""
    return f'{base_suffix}__meta_{model}' if base_suffix else f'meta_{model}'


def _candidate_inputs(data, labels, tr, dataset, methods):
    """Separate saved additional searches when the training samples or views change."""
    from experiments.papers import main_augmentation, training_views
    from experiments.papers.search_inputs import digest
    reps = data['reps']
    source = dict(train=digest(tr), labels=digest(np.asarray(labels)[tr]),
                  groups=digest(np.asarray(data['groups'])[tr]),
                  views=[(name, digest(x)) for name, x in reps.items()],
                  **training_views.fold_details(reps))
    if len(methods) > 1:
        donors = main_augmentation.inputs(dataset, methods[1], data.get('augmentations'),
                                           len(labels))['augmentation']
        source['augmentation_inputs'] = {k: v for k, v in donors.items() if k != 'method'}
    return source


def _additional_candidate(data, labels, common, model, suffix, methods, source):
    """Each additional model and condition has its own resumable reduced search."""
    from experiments._shared import search_on_fold
    from experiments.papers.additional_search import reduced
    from kirby.find_best_hybrid import nested_cv_cache_namespace
    args = data['reps'], labels, data.get('groups')
    with reduced():
        grid = candidate_grid(model)
        request = dict(fixed_grid=grid, run_pruning=True, condition_suffix=suffix, **common)
        if source is None:
            return search_on_fold(*args, **request)
        outer = nested_cv_cache_namespace(common['fold_i'], common['n_outer_folds'], SEED)
        identity = hashlib.sha256(json.dumps([source, suffix, grid], sort_keys=True).encode()).hexdigest()
        searches = {}
        for method in methods:
            result = search_on_fold(*args, **request, only_augmentation=method,
                                    cache_namespace=f'{outer}__meta_{method}_{identity}')
            if set(result) != {method} or getattr(result, 'failures', None):
                raise ValueError(f'Incomplete {method} search for {model}')
            searches[method] = result[method]
    return searches


def search_candidates(data, labels, tr, fold, n_outer, dataset, candidates,
                      recorded_models, base_suffix=None, log=print, *, require_complete_search=False,
                      source=None):
    """Compare each available augmentation condition before ranking the models."""
    from experiments._shared import (_attach_evaluator_rep_scores, search_on_fold,
                                     top_base_reps, top_hybrids)
    from experiments.papers import selected_features
    from experiments.papers.meta_learner_summary import best_condition
    methods = selected_features.conditions(dataset)
    papers = bool(os.environ.get('KIRBY_PAPERS_RUN'))
    require_complete_search = require_complete_search or papers
    if papers and source is None:
        source = _candidate_inputs(data, labels, tr, dataset, methods)
    out = {}
    common = dict(train_idx=np.asarray(tr), fold_i=fold, n_outer_folds=n_outer,
                  dataset_name=dataset, augmentations=data.get('augmentations'),
                  task_type=data.get('task_type') or 'auto', seed=SEED, tier='general')
    if require_complete_search:
        common['require_complete_search'] = True
    recorded_search = None
    # Verify the main inputs before starting any additional model searches.
    order = sorted(candidates, key=lambda m: m not in recorded_models) if papers else candidates
    for model in order:
        t0 = time.time()
        rec = {'entry': None, 'score': None, 'seconds': None, 'why_none': None,
               'searched': 'own', 'base_rep': None, 'base_score': None}
        try:
            if model in recorded_models:
                rec['searched'] = 'the ledger search of the two recorded models'
                if recorded_search is None:
                    recorded_search = search_on_fold(
                        data['reps'], labels, data.get('groups'),
                        condition_suffix=base_suffix, **common)
                srch = recorded_search
            else:
                srch = _additional_candidate(data, labels, common, model, candidate_suffix(model, base_suffix),
                                             methods, source)
            if papers and (set(srch) != set(methods) or getattr(srch, 'failures', None)):
                raise ValueError(f'Incomplete candidate searches for {dataset} {model}')
            s = srch.get('none')
            if s is None:
                fails = getattr(srch, 'failures', None) or []
                rec['why_none'] = '; '.join(str(f.get('error')) for f in fails) or 'search returned nothing'
            else:
                choices, scores = {}, {}
                for method in methods:
                    search = srch[method]
                    if (search is None or getattr(search, 'config_failures', None)
                            or search.lower_is_better != s.lower_is_better):
                        raise ValueError(f'Incomplete or inconsistent {method} search for {model}')
                    _attach_evaluator_rep_scores(search)
                    got = top_hybrids(search, model, n=1, require_full=False,
                                      context=f'{dataset} fold {fold} model {model} {method}')
                    if not got['selected']:
                        raise ValueError(f'No {method} training score for {model}')
                    entry = dict(got['selected'][0])
                    if papers:
                        bp = entry['blueprint']
                        if (bp.augmentation_strategy != method or bp.budget != entry['budget']
                                or getattr(bp, 'forced_augmentations', None)):
                            raise ValueError(f'Different {method} blueprint for {model}')
                        entry['label'] = selected_features.label(entry['label'], method)
                        scores[method] = dict(score=float(entry['score_mean']), label=entry['label'],
                                              budget=int(entry['budget']))
                        if 'full_search' in entry:
                            scores[method]['full_search'] = entry['full_search']
                    choices[method] = entry
                winner = best_condition(scores, methods, s.lower_is_better) if papers else 'none'
                if papers:
                    rec.update(conditions=scores, aug_condition=winner)
                rec['entry'] = choices[winner]
                rec['score'] = float(rec['entry']['score_mean'])
                rec['lower_is_better'] = bool(s.lower_is_better)
                base = top_base_reps(s, model, n=1, require_full=False,
                                     context=f'{dataset} fold {fold} model {model}')
                if base['selected']:
                    rec['base_rep'] = base['selected'][0]['rep']
                    rec['base_score'] = float(base['selected'][0]['score'])
                else:
                    rec['why_none'] = 'the search scored no configuration for this model'
        except Exception as exc:
            if require_complete_search or type(exc).__name__ == 'StaleResultDB':
                raise
            rec['why_none'] = f'{type(exc).__name__}: {exc}'
        if papers and (rec['why_none'] or rec['entry'] is None):
            raise ValueError(f'Incomplete candidate search for {model}: {rec["why_none"]}')
        rec['seconds'] = round(time.time() - t0, 1)
        log(f'  {dataset} fold {fold} {model}: score {rec["score"]} in {rec["seconds"]} s'
            f'{" (" + rec["why_none"] + ")" if rec["why_none"] else ""}', flush=True)
        out[model] = rec
    return out


def top_models(searches, n=TOP_N_MODELS):
    """The n best candidates by their search score. Fewer when fewer have one;
    the caller records the shortfall."""
    have = [(m, r) for m, r in searches.items() if r['entry'] is not None]
    lower = any(r.get('lower_is_better') for _, r in have)
    have.sort(key=lambda x: (x[1]['score'] if lower else -x[1]['score'], x[0]))
    return [m for m, _ in have[:n]]


def best_base_pair(searches, lower):
    """The best (model, representation) by search score over every candidate."""
    have = [(r['base_score'], m, r['base_rep']) for m, r in searches.items()
            if r.get('base_rep') is not None]
    if not have:
        return None
    have.sort(key=lambda x: (x[0] if lower else -x[0], x[1], x[2]))
    score, model, rep = have[0]
    return {'model': model, 'representation': rep, 'train_folds_score': score}


def meta_learner_that_counts(meta, lower):
    """The best cross-validated score on the training folds' predictions. The
    test score is only used to skip a meta-learner that produced none."""
    have = [(r['train_rows_cv_score'], name) for name, r in meta.items()
            if r.get('heldout_score') is not None
            and r.get('train_rows_cv_score') is not None
            and np.isfinite(r['train_rows_cv_score'])]
    if not have:
        return None
    have.sort(key=lambda x: (x[0] if lower else -x[0], x[1]))
    return have[0][1]


# ── One model's predictions ────────────────────────────────────────────────

def as_matrix(raw, hard, classes, seen):
    """One model's output as n x K in `classes` order. A model with no
    probabilities gives 1 for the class it predicted."""
    n, k = len(hard), len(classes)
    out = np.zeros((n, k))
    if raw is not None:
        raw = np.asarray(raw)
        out[:, np.searchsorted(classes, np.asarray(seen))] = raw
        return out
    out[np.arange(n), np.searchsorted(classes, np.asarray(hard))] = 1.0
    return out


def fixed_feature_set(reps, labels, groups, tr, te, blueprint, factory, *,
                      metric_fn, lower_is_better, aug_condition='none',
                      augmentations=None, details=None):
    """Select the features once on training samples and apply them to held-out samples."""
    from experiments._shared import build_fold_hybrid, fold_hybrid_scoring_kwargs
    from experiments.papers import selected_features
    extra = {}
    if aug_condition != 'none':
        if not augmentations or blueprint.augmentation_strategy != aug_condition:
            raise ValueError(f'Missing or different {aug_condition} features')
        extra.update(augmentations_train={k: v[tr] for k, v in augmentations.items()},
                     augmentations_val={k: v[te] for k, v in augmentations.items()})
    X_tr, X_te, _info = build_fold_hybrid(
        {k: v[tr] for k, v in reps.items()}, {k: v[te] for k, v in reps.items()},
        labels[tr], blueprint, groups=(groups[tr] if groups is not None else None),
        precomputed_alloc_scores=getattr(blueprint, 'rep_scores', None),
        **extra,
        **fold_hybrid_scoring_kwargs(blueprint, model=factory(), metric_fn=metric_fn,
                                     lower_is_better=lower_is_better))
    if details is not None:
        if (blueprint.augmentation_strategy != aug_condition or X_tr.ndim != 2
                or X_te.shape != (len(te), X_tr.shape[1]) or len(X_tr) != len(tr)):
            raise ValueError('Different training and held-out hybrid features')
        details.update(aug_condition=aug_condition, features_by_rep=selected_features.feature_counts(_info))
        selected_features.add_widths(details, aug_condition, augmentations)
        selected_features.check_counts(details, {k: int(v.shape[1]) for k, v in reps.items()},
                                       aug_condition, int(blueprint.budget), int(X_tr.shape[1]))
    return np.asarray(X_tr), np.asarray(X_te)


def fit_predict_fixed(X_fit, y_fit, X_pred, factory, classes, *, needs_proba=False, groups=None):
    """Fit on these fixed features, scaled on the fitting folds only, and predict.
    Returns n values, or n x K probabilities."""
    from kirby.find_best_hybrid import _fit_model
    from kirby.scaling import FeatureScaler
    auroc = bool(needs_proba and os.environ.get('KIRBY_PAPERS_RUN'))
    if auroc:
        _check_auroc_classes(y_fit, classes)
    sc = FeatureScaler()
    X_fit_s = sc.fit_transform(X_fit)
    X_pred_s = sc.transform(X_pred)
    model = factory()
    _fit_model(model, X_fit_s, y_fit, groups=groups)
    if auroc:
        return binary_probabilities(model, X_pred_s, classes=classes)
    hard = np.asarray(model.predict(X_pred_s))
    if classes is None:
        return hard.astype(float)
    raw = None
    if hasattr(model, 'predict_proba'):
        try:
            raw = model.predict_proba(X_pred_s)
        except Exception:
            raw = None
    return as_matrix(raw, hard, classes, getattr(model, 'classes_', classes))


def recipe_tag(model, label):
    """A saved prediction's name, carrying the recipe it came from, so a reset unit
    whose search now picks another recipe fits again instead of reading the old one."""
    return f"{model}__{hashlib.sha1(str(label).encode()).hexdigest()[:10]}"


def base_pair_tag(model, representation, values):
    """Bind the saved prediction to the view in sample order, including held-out rows."""
    values = np.asarray(values)
    digest = hashlib.sha256(str((values.shape, values.dtype.str)).encode())
    # The surrounding checkpoint already identifies the train and test indices.
    for start in range(0, len(values), 256):
        digest.update(np.ascontiguousarray(values[start:start + 256]).view(np.uint8))
    return f'base_pair__{recipe_tag(model, representation)}__{digest.hexdigest()}'


def cached_predict(path, compute, *, auroc_rows=None, expected_shape=None, fit_groups=None):
    """A saved prediction, or compute and save it. np.savez through a temporary
    name, so a job killed mid-write leaves nothing half-read."""
    def check(pred):
        if expected_shape is not None and (pred.shape != expected_shape or not np.isfinite(pred).all()):
            raise ValueError(f'Missing or invalid predictions for {path}')
        if auroc_rows is not None:
            _check_auroc_matrix(pred, auroc_rows)

    path = Path(path)
    metadata = {}
    if fit_groups is not None:
        from experiments.papers.meta_learner_summary import GROUPED_EARLY_STOPPING
        from experiments.papers.search_inputs import digest

        # The original directory already identified the grouped folds, even
        # when DNN early stopping ignored the groups. Keep old files intact.
        inputs = [GROUPED_EARLY_STOPPING, path.parent.name, path.name, digest(fit_groups)]
        fit_id = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
        path = path.with_name(f'{path.stem}__{fit_id}.npz')
        metadata['fit_id'] = fit_id
    if path.exists():
        with np.load(path) as z:
            saved_id = z['fit_id'].item() if 'fit_id' in z else None
            if saved_id != metadata.get('fit_id'):
                raise ValueError(f'Different DNN early stopping inputs for {path}')
            pred = z['pred']
            check(pred)
            return pred, float(z['seconds'])
    t0 = time.time()
    pred = compute()
    check(pred)
    secs = time.time() - t0
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp.npz')
    np.savez(tmp, pred=pred, seconds=secs, **metadata)
    os.replace(tmp, path)
    return pred, secs


# ── The unit ───────────────────────────────────────────────────────────────

def write_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.json.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(result, indent=1, default=float) + '\n')
    os.replace(tmp, path)


def run(a):
    t_start = time.time()
    from kirby.find_best_hybrid import (BUILTIN_METRICS, DEFAULT_N_FOLDS,
                                        nested_cv_cache_namespace, nested_cv_outer_folds)
    from experiments import dataset_policy  # noqa: F401  fills the registry
    from experiments._shared import cv_split, get_domain_metric, get_model_factories, input_fingerprint
    from experiments.decided_grid import decided_models
    from experiments.noise.noise_helpers import (MOLECULE_MEAN_SEARCH_SUFFIX,
                                                 load_noise_data, molecule_mean_data)
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers.additional_search import record_id
    from experiments.papers import selected_features, training_views
    from experiments.papers.meta_learner_summary import DNN_MODELS, early_stopping_identity

    ds, fold = a.dataset, a.fold
    n_outer = int(a.n_folds or DEFAULT_N_FOLDS)
    unit = f'meta_f{fold}'
    out_file = Path(a.output) / f'{ds}__{unit}.json'
    base = dict(result_schema=RESULT_SCHEMA, dataset=ds, fold=fold, n_outer_folds=n_outer,
                candidates=a.candidates, inner_folds=a.inner_folds, min_rows=a.min_rows,
                top_n_models=TOP_N_MODELS, seed=SEED,
                search_space=os.environ.get('KIRBY_SEARCH_SPACE'),
                search_pruning=os.environ.get('KIRBY_SEARCH_PRUNING'))
    # The prediction checkpoint uses these same fields. Preserve standalone
    # checkpoint names when the worker has supplied no additional search.
    reduction = record_id(ds)
    if reduction is not None:
        base['reduced_search_id'] = reduction

    requested = json.loads(os.environ.get('KIRBY_PAPER2_META_LEARNERS', 'null'))
    if not isinstance(requested, list) or not requested or set(requested).difference(META_LEARNERS):
        raise ValueError('Name the approved meta-learners in paper2.meta_learners')
    learners = {name: META_LEARNERS[name] for name in requested}
    learners['equal_weights'] = META_LEARNERS['equal_weights']
    base['learners_requested'] = requested
    data, _rep_names = load_noise_data(ds)
    suffix = None
    if ds in MOLECULE_MEAN_SEARCH_DATASETS:
        data = molecule_mean_data(data, ds)
        if data is None:
            sys.exit(f'{ds}: the loader exposes no repeat structure')
        suffix = MOLECULE_MEAN_SEARCH_SUFFIX
    labels = np.asarray(data['labels'])
    data.setdefault('dataset_name', ds)

    if len(labels) < a.min_rows:
        reason = f'{len(labels)} rows, below the minimum of {a.min_rows} in RUN_SETTINGS.json'
        print(f'{ds}: {reason}; skipped', flush=True)
        write_result(out_file, dict(base, result_status='skipped', reason=reason,
                                    n_rows=len(labels), seconds=time.time() - t_start,
                                    timestamp=time.strftime('%Y-%m-%dT%H:%M:%S')))
        return

    groups = data.get('groups')
    groups = np.asarray(groups) if groups is not None else None
    reps = data['reps']
    task_type = data.get('task_type') or 'regression'
    metric_name, metric_fn, lower = get_domain_metric(data)
    needs_proba = metric_fn is BUILTIN_METRICS.get('auc', (None,))[0]
    classes = np.unique(labels) if task_type == 'classification' else None
    auroc = bool(needs_proba and os.environ.get('KIRBY_PAPERS_RUN'))
    if auroc:
        # The prediction directory hashes base. Previous matrices can include
        # one-hot labels produced when a probability call failed.
        base.update(ranking_identity('auc'))

    folds = nested_cv_outer_folds(reps, labels, groups, n_outer, SEED, task_type)
    tr, te = (np.asarray(x) for x in folds[fold])
    papers = bool(os.environ.get('KIRBY_PAPERS_RUN'))
    print(f'{ds} fold {fold}: {len(tr)} training rows, {len(te)} held out, metric '
          f'{metric_name}, candidates {a.candidates}', flush=True)

    if a.inner_folds != 5 or a.min_rows != 500:
        raise ValueError('Expected 5 inner folds and a minimum of 500 samples')
    train_groups = groups[tr] if groups is not None else None
    if train_groups is None or len(np.unique(train_groups)) < a.inner_folds:
        write_result(out_file, dict(base, result_status='skipped',
                                    reason='Fewer than 5 training groups for 5 inner folds'))
        return
    # Run all candidate searches before choosing the five models.
    factories = get_model_factories(a.candidates, task_type=task_type, n_samples=len(tr))
    unavailable = {m: 'no factory: above its row limit, or an unknown name'
                   for m in a.candidates if m not in factories}
    recorded = [m for m in decided_models(ds, 'general') if m != 'knn']
    if unavailable:
        write_result(out_file, dict(base, result_status='skipped',
                                    candidates_unavailable=unavailable,
                                    reason=f'Cannot search all candidates: {unavailable}'))
        return
    source = None
    if papers:
        reps = training_views.for_fold(training_views.prepare(data, reps), tr)
        data = dict(data, reps=reps)
        source = _candidate_inputs(data, labels, tr, ds, selected_features.conditions(ds))
        base.update(**training_views.fold_details(reps),
                    input_fingerprint=input_fingerprint(data, {'n_splits': n_outer}))
        if 'augmentation_inputs' in source:
            base['augmentation_inputs'] = source['augmentation_inputs']
    searches = search_candidates(data, labels, tr, fold, n_outer, ds, list(factories),
                                 recorded, base_suffix=suffix, require_complete_search=papers, source=source)
    if papers and any(r.get('lower_is_better') != lower for r in searches.values()):
        raise ValueError(f'Inconsistent candidate metric direction for {ds} fold {fold}')
    missing = {m: r.get('why_none') for m, r in searches.items()
               if r['entry'] is None or not np.isfinite(r['score'])
               or r.get('base_rep') is None or not np.isfinite(r['base_score'])}
    if missing:
        raise RuntimeError(f'Incomplete candidate searches for {ds} fold {fold}: {missing}')
    chosen = top_models(searches)
    print(f'{ds} fold {fold}: top models {chosen}', flush=True)

    candidates_out = {
        m: {k: r.get(k) for k in ('score', 'seconds', 'why_none', 'searched',
                                  'base_rep', 'base_score')}
        | {'recipe': (r['entry'] or {}).get('label')}
        | ({k: r[k] for k in ('conditions', 'aug_condition')} if papers else {})
        for m, r in searches.items()}
    base.update(metric=metric_name, lower_is_better=bool(lower), n_rows=len(labels),
                n_train=len(tr), n_heldout=len(te), candidates_unavailable=unavailable,
                candidate_searches=candidates_out, top_models=chosen)
    if len(chosen) != TOP_N_MODELS:
        write_result(out_file, dict(base, result_status='skipped',
                                    reason=f'{len(chosen)} candidate(s) have a recipe; '
                                           f'a meta-learner needs exactly {TOP_N_MODELS} models',
                                    seconds=time.time() - t_start,
                                    timestamp=time.strftime('%Y-%m-%dT%H:%M:%S')))
        return

    # Step 4's inner folds. Positions into tr.
    sample_X = next(iter(reps.values()))[tr]
    inner = [(np.asarray(i), np.asarray(j)) for i, j in
             cv_split(train_groups, a.inner_folds, sample_X, labels[tr], mode='full',
                      task_type=task_type)]
    # Neither timings nor the list of downstream meta-learners changes a
    # candidate's predictions. The feature values and blueprint are bound below.
    stable = {k: v for k, v in base.items()
              if k != 'candidate_searches' and (not papers or k != 'learners_requested')}
    identity = hashlib.sha256(json.dumps(stable, sort_keys=True, default=float).encode())
    for values in (labels, tr, te, *(part for split in inner for part in split)):
        identity.update(np.asarray(values).tobytes())
    ck = Path(a.output) / f'{ds}__{unit}.predictions' / identity.hexdigest()
    ck.mkdir(parents=True, exist_ok=True)

    def predict(path, x, y, test, model, fit_groups):
        shape = (len(test),) if classes is None else (len(test), len(classes))
        return cached_predict(
            path, lambda: fit_predict_fixed(x, y, test, factories[model], classes,
                                            needs_proba=needs_proba, groups=fit_groups),
            auroc_rows=len(test) if auroc else None, expected_shape=shape if papers else None,
            fit_groups=fit_groups if model in DNN_MODELS else None)

    train_pred, test_pred, per_model = {}, {}, {}
    for m in chosen:
        entry = searches[m]['entry']
        tag = recipe_tag(m, entry.get('label'))
        bp, fac = entry['blueprint'], factories[m]
        shape = (len(tr),) if classes is None else (len(tr), len(classes))
        oof = np.full(shape, np.nan)
        t_build = time.time()
        details = {'label': entry['label']} if papers else {}
        X_fixed_tr, X_fixed_te = fixed_feature_set(
            reps, labels, groups, tr, te, bp, fac, metric_fn=metric_fn, lower_is_better=lower,
            aug_condition=searches[m].get('aug_condition', 'none'),
            augmentations=data.get('augmentations'), details=details if papers else None)
        features = hashlib.sha256()
        for matrix in (X_fixed_tr, X_fixed_te):
            if papers:
                features.update(str((matrix.shape, matrix.dtype.str)).encode())
            features.update(np.ascontiguousarray(matrix).view(np.uint8))
        tag += '__' + features.hexdigest()
        build_s = time.time() - t_build
        y_tr = labels[tr]
        secs = 0.0
        for j, (itr, iva) in enumerate(inner):
            pred, s = predict(
                ck / f'{tag}__inner{j}of{len(inner)}.npz',
                X_fixed_tr[itr], y_tr[itr], X_fixed_tr[iva], m, train_groups[itr])
            oof[iva] = pred
            secs += s
        # Step 5: the same fixed features, every training fold.
        pred, s = predict(ck / f'{tag}__heldout.npz', X_fixed_tr, y_tr, X_fixed_te, m, train_groups)
        train_pred[m], test_pred[m] = oof, pred
        per_model[m] = {
            **details,
            'heldout_score': float(metric_fn(labels[te], to_metric_space(pred, classes, needs_proba))),
            'train_rows_score_from_search': searches[m]['score'],
            'n_features': int(X_fixed_tr.shape[1]),
            'feature_set_seconds': round(build_s, 1),
            'inner_and_refit_seconds': round(secs + s, 1)}
        print(f"  {ds} fold {fold} {m}: held-out {per_model[m]['heldout_score']:.4f}, "
              f"{secs + s:.0f} s for inner folds and refit", flush=True)

    # Step 6.
    def stack(store):
        return np.column_stack([store[m].reshape(len(store[m]), -1) for m in chosen])

    X_tr, X_te = stack(train_pred), stack(test_pred)
    bad = ~np.isfinite(X_tr).all(axis=1)
    if bad.any():
        raise RuntimeError(f'{int(bad.sum())} training rows have no prediction from a model')
    meta = score_meta_learners(X_tr, labels[tr], X_te, labels[te], inner, metric_fn=metric_fn,
                               classes=classes, needs_proba=needs_proba, learners=learners,
                               groups=train_groups)
    pair = best_base_pair(searches, lower)
    if pair is not None:
        rep = pair['representation']
        tag = base_pair_tag(pair['model'], rep, reps[rep])
        pred, _s = predict(
            ck / f'{tag}__heldout.npz',
            reps[rep][tr], labels[tr], reps[rep][te], pair['model'], train_groups)
        pair['heldout_score'] = float(metric_fn(labels[te], to_metric_space(pred, classes, needs_proba)))
    failed = {name: r.get('error') for name, r in meta.items()
              if r.get('error') or not all(r.get(k) is not None and np.isfinite(r[k])
                                           for k in ('train_rows_cv_score', 'heldout_score'))}
    if failed or pair is None:
        raise RuntimeError(f'Missing comparison for {ds} fold {fold}: {failed}, base={pair}')
    counts = meta_learner_that_counts({k: meta[k] for k in requested}, lower)
    comparison = {
        'meta_learner_that_counts': {'name': counts, **meta[counts]} if counts else None,
        'best_model_hybrid': {'model': chosen[0], **per_model[chosen[0]]},
        'plain_average_of_5': meta.get('equal_weights'),
        'best_model_base_pair': pair,
    }
    result = dict(
        base, result_status='ok', models=per_model, meta_learners=meta, comparison=comparison,
        input_fingerprint=base['input_fingerprint'] if papers else input_fingerprint(data, {'n_splits': n_outer}),
        cache_namespace=nested_cv_cache_namespace(fold, n_outer, SEED),
        leak_note=('The blueprint, the fixed features and the top-5 pick saw the labels of '
                   'the inner held-out folds the meta-learner trains on. The outer '
                   'held-out fold was seen only for the final score.'),
        seconds=round(time.time() - t_start, 1),
        timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    stopping = early_stopping_identity(result)
    if stopping:
        result['early_stopping'] = stopping
    if papers:
        from experiments.papers.meta_learner_summary import verify_augmentation
        verify_augmentation(result, lower)
    write_result(out_file, result)
    print(f'{ds} fold {fold}: wrote {out_file} in {time.time() - t_start:.0f} s', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset')
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--candidates', required=True,
                    type=lambda s: [x for x in s.split(',') if x],
                    help='comma-separated model names; no default')
    ap.add_argument('--inner-folds', type=int, required=True, help='no default')
    ap.add_argument('--min-rows', type=int, required=True, help='no default')
    ap.add_argument('--output', required=True)
    ap.add_argument('--n-folds', type=int, default=None, help='outer folds (default DEFAULT_N_FOLDS)')
    run(ap.parse_args(argv))


if __name__ == '__main__':
    main()
