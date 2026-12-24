#!/usr/bin/env python3
"""
Activity Cliff QSAR Experiment (OPIG — Dablander et al. 2023)

Replicates Dablander et al. 2023 "Exploring QSAR models for activity-cliff
prediction" — tests KIRBy molecular reps on 3 ChEMBL targets and measures
both QSAR performance and activity cliff prediction accuracy.

Scientific questions:
  1. Which molecular rep gives the best QSAR on AC-rich targets?
  2. Does hybrid augmentation reduce activity cliff prediction failures?
  3. How does rep choice affect AC sensitivity specifically?

Targets:
  - D2:   Dopamine D2 receptor (6333 compounds)
  - FXa:  Factor Xa (3605 compounds)
  - Mpro: SARS-CoV-2 main protease (1924 compounds)

Paper baselines (Dablander et al. 2023, J Cheminformatics):
  - 9 models: 3 reps (ECFP, physicochemical descriptors, GIN) x 3 models
    (RF, KNN, MLP)
  - ECFPs + MLP consistently best for QSAR-MAE
  - AC-MCC ~0.5 (known activity) / ~0.3 (unknown) across methods
  - Key finding: "QSAR models frequently fail to predict activity cliffs"

Run through the Papers worker after the selected search has finished.
Read only the three registered prediction tasks' own searches. For each
model and fold, keep the two best single representations and the two best
general hybrids with distinct features. Use RMSE for prediction and the
inclusive potency difference for cliff classification.

Reference:
    Dablander et al. (2023). J Cheminformatics 15:47.
    https://github.com/MarkusFerdinandDablander/QSAR-activity-cliff-experiments
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Load xgboost/lightgbm native OpenMP runtimes BEFORE rdkit (imported during
# rep generation) to avoid a duplicate-libomp segfault on macOS when these
# models and threaded sklearn estimators run in sequence. Optional deps —
# guard so environments without them are unaffected.
try:
    import xgboost as _xgboost  # noqa: F401
except Exception:
    pass
try:
    import lightgbm as _lightgbm  # noqa: F401
except Exception:
    pass

import sys
import hashlib
import json
import time
import argparse
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent.parent))

warnings.filterwarnings('ignore')

from experiments.papers.paper3_results import CHEMBL_PAIRS, CHEMBL_SEARCH_VERSION, chembl_spec
from experiments._shared import (add_distance_metric_arg,
                                apply_distance_metric_arg)
from experiments._shared import convert_numpy, get_model_factories
# 0/1 features pass through unscaled, every other feature is standardised on
# the training rows (Adelaide, 2026-10-05, handoff 2.3 answer 17). Replaces
# StandardScaler here, which scaled every feature of a hybrid and skipped a
# representation only when its WHOLE matrix was 0/1.
from kirby.scaling import FeatureScaler


# =============================================================================
# CONFIGURATION
# =============================================================================

ALL_TARGETS = list(CHEMBL_PAIRS)
SEED = 42
SLOTS = ('general1', 'general2')


def default_n_folds(distance_metric=None):
    """The outer fold count when --n-folds is not given: get_config's n_splits.

    One setting for every experiment (handoff 2.4 step 14, 2026-10-05):
    DEFAULT_N_FOLDS, or KIRBY_LOCAL_FOLDS when set. Was a literal 5.
    distance_metric is passed through because get_config sets it process-wide.
    """
    from experiments._shared import get_config
    return int(get_config(argparse.Namespace(
        mode='full', distance_metric=distance_metric))['n_splits'])


def _registered_data(target):
    """Check the matched pairs against the registered search's molecule order."""
    from kirby.datasets.chembl_qsar import TARGETS, load_chembl_qsar
    from kirby.paths import data_dir
    from experiments._shared import get_domain_metric, _rep_identity
    from experiments.noise.noise_helpers import load_noise_data
    from find_best_hybrid_molecular import assign_scaffold_groups

    ds, expected, models = chembl_spec(target)
    info = TARGETS[target]
    for field in ('compound_csv', 'mmp_csv'):
        path = data_dir('chembl_qsar', info['dir'], info[field], create=False)
        if not path.is_file():
            raise ValueError(f'{ds}: missing cached input {path}')
    raw = load_chembl_qsar(target)
    directory = Path(os.environ['KIRBY_CACHE_DIR']) / 'rep_cache' / ds
    identity = json.loads((directory / '_identity.json').read_text())
    if any(identity.get(k) != v for k, v in _rep_identity(raw['smiles']).items()):
        raise ValueError(f'{ds}: SMILES order differs from the representation cache')
    from experiments.complexity.complexity_helpers import DATASET_REPS
    aug = DATASET_REPS[ds].get('augmentation', [])
    missing = [r for r in expected + list(aug) if not (directory / (r + '.npy')).is_file()]
    if missing:
        raise ValueError(f'{ds}: missing cached representations {missing}')
    data, requested = load_noise_data(ds)
    labels = np.asarray(data['labels'])
    groups, _ = assign_scaffold_groups(raw['smiles'])
    if (data['dataset_name'] != ds or raw['target_id'] != target
            or data['task_type'] != 'regression' or data.get('input_kind', 'vector') != 'vector'
            or list(raw['smiles']) != list(data['smiles'])
            or not np.array_equal(raw['labels'], labels)
            or not np.array_equal(groups, data['groups'])
            or raw['mmp_pairs'] != data.get('mmp_pairs')):
        raise ValueError(f'{ds}: molecules, labels, matched pairs or scaffold groups differ')
    pairs = data['mmp_pairs']
    count = sum(abs(labels[i] - labels[j]) >= 2.0 for i, j, _ in pairs)
    if (raw['ac_threshold'] != 2.0 or (len(pairs), count) != CHEMBL_PAIRS[target]
            or count != raw['n_activity_cliffs']):
        raise ValueError(f'{ds}: expected inclusive cliff counts at 2.000')
    reps = data['reps']
    additions = data.get('augmentations') or {}
    if (list(requested) != expected or set(reps) != set(expected) or set(additions) != set(aug)
            or any(x.ndim != 2 or x.shape[0] != len(labels) or not x.shape[1]
                   for x in [*reps.values(), *additions.values()])):
        raise ValueError(f'{ds}: incomplete representations or augmentations')
    metric = get_domain_metric(data)
    if metric[0] != 'rmse' or not metric[2]:
        raise ValueError(f'{ds}: expected RMSE')
    return data, raw, models, metric


def _read_search(ds, fold, n_outer, reps, labels, groups, models):
    from experiments.papers.saved_search import read_search
    return read_search(ds, fold, n_outer, reps, labels, groups, models)


def _read_pruned(ds, fold, n_outer, reps, labels, groups, train, augmentations, settings):
    """Read every condition of the registered fold without starting a search."""
    from experiments.decided_grid import apply_decided_grid
    from experiments.papers import clean_read, main_augmentation, pruned_winners

    root = Path(os.environ['KIRBY_PAPERS_RUN'])
    source = pruned_winners.load(root, settings, ds, fold)
    searches = clean_read.read(
        ds, reps, labels, groups, train, fold, n_outer, SEED, None, None,
        'general', 'predictive', 'rmse', 'regression', 'vector', 0,
        apply_decided_grid(dict(tier='general'), ds), augmentations=augmentations)
    if (tuple(searches) != main_augmentation.methods(settings, ds)
            or source != pruned_winners.load(root, settings, ds, fold)):
        raise ValueError(f'{ds} fold {fold} has missing or changed pruned searches')
    return searches, source['source_sha256']


def _select(searches, ds, reps, labels, groups, train_idx, model, augmentations):
    """Use fold_standard_selection's ranking and feature comparison on stored scores."""
    from experiments._shared import top_base_reps, top_hybrids, _distinct_feature_hybrids
    from experiments.papers.selected_features import label

    base = top_base_reps(searches['none'], model, n=2)
    candidates = []
    for method, search in searches.items():
        ranked = top_hybrids(search, model, n=len(SLOTS), require_full=False, include_remaining=True)
        for e in (*ranked['selected'], *ranked.get('remaining', ())):
            candidates.append(dict(e, aug_condition=method, label=label(e['label'], method)))
    candidates.sort(key=lambda e: (e['score_mean'], e['label']))
    hybrids, skipped = _distinct_feature_hybrids(
        candidates, len(SLOTS), reps=reps, labels=labels, groups=groups, train_idx=train_idx,
        augmentations=augmentations, model=model, dataset_name=ds, task_type='regression',
        metric='rmse', domain='molecular', lower_is_better=True)
    if len(hybrids) != len(SLOTS) or any(not h.get('feature_signature') for h in hybrids):
        raise ValueError(f'{ds}: missing distinct general hybrids for {model}')
    return dict(base=[v['rep'] for v in base['selected']], base_detail=base, hybrids=hybrids,
                hybrids_skipped_identical_features=skipped)


# What each reported score's direction is. Written into the result file.
METRIC_DIRECTIONS = {'mae': 'lower is better', 'rmse': 'lower is better',
                     'r2': 'higher is better', 'spearman': 'higher is better',
                     'ac_mcc': 'higher is better'}



# =============================================================================
# EVALUATION
# =============================================================================

def _scores(y, p):
    """mae, rmse, r2 and spearman of one prediction vector against its labels."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    out = {'mae': float(mean_absolute_error(y, p)),
           'rmse': float(np.sqrt(np.mean((y - p) ** 2))),
           'r2': float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan'),
           'spearman': float('nan')}
    if len(y) > 2:
        rho, _ = spearmanr(y, p)
        out['spearman'] = float(rho) if not np.isnan(rho) else 0.0
    return out


def _fit_scaled(model, X_tr, y_tr, X_va):
    """Fit a clone of `model` on the training rows, predict both sides.

    FeatureScaler is fitted on the training rows only: 0/1 features pass
    through, the rest are standardised (handoff 2.3 answer 17, 2026-10-05).
    Returns (training-row predictions, held-out predictions).
    """
    scaler = FeatureScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_va = scaler.transform(X_va)
    m = clone(model)
    m.fit(X_tr, y_tr)
    return m.predict(X_tr), m.predict(X_va)


def _mean_spread(values):
    """Mean and spread of one score over the outer folds.

    One fold has no spread: 'std' is None and 'spread' says so (handoff 2.4
    step 14, 2026-10-05), rather than a 0.0 that reads as a measured spread.
    """
    v = [float(x) for x in values
         if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return {'mean': float('nan'), 'std': None, 'n_folds': 0}
    if len(v) == 1:
        return {'mean': v[0], 'std': None, 'n_folds': 1,
                'spread': 'one fold, no spread'}
    return {'mean': float(np.mean(v)), 'std': float(np.std(v)),
            'n_folds': len(v)}


def _summarise_folds(per_fold):
    """Held-out and training-row scores over folds, from per-fold records.

    per_fold: [{'fold', 'train': _scores, 'held_out': _scores, ...}].
    The held-out block keeps the 'qsar' layout print_analysis reads
    (qsar[metric]['mean']).
    """
    keys = ('mae', 'rmse', 'r2', 'spearman')
    qsar = {k: _mean_spread([f['held_out'][k] for f in per_fold]) for k in keys}
    qsar['n_folds'] = len(per_fold)
    train = {k: _mean_spread([f['train'][k] for f in per_fold]) for k in keys}
    return qsar, train


def _ac_clf_metrics(y_true, y_pred_prob):
    """Compute AC binary classification metrics from true labels and predicted probs.

    Matches Dablander et al. 2023 scoring.py: MCC as primary, plus AUROC, etc.
    """
    from sklearn.metrics import matthews_corrcoef, roc_auc_score
    y_pred = (np.asarray(y_pred_prob) > 0.5).astype(int)
    y_true = np.asarray(y_true, dtype=int)
    n = len(y_true)
    if n == 0:
        return None
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    # Dablander p.7: "we sometimes encountered the edge case where there were
    # no positive predictions; we then set MCC=0 and ignored ill-defined
    # precision measurements". He names SARS-CoV-2 main protease as where this
    # happens, which is the smallest of the three sets. Without the floor a
    # model that predicts no cliffs at all lands at a small negative MCC and
    # reads as worse than chance rather than as silent.
    n_positive_predictions = tp + fp
    mcc_floored = (n_positive_predictions == 0)
    if mcc_floored:
        mcc = 0.0
    accuracy = (tp + tn) / n
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    # Precision is ill-defined with no positive predictions; Dablander drops it
    # from the average rather than calling it 0.
    precision = (tp / n_positive_predictions
                 if n_positive_predictions > 0 else float('nan'))
    try:
        auroc = float(roc_auc_score(y_true, y_pred_prob))
    except ValueError:
        auroc = float('nan')
    return {
        'mcc': mcc, 'accuracy': accuracy, 'auroc': auroc,
        'sensitivity': sensitivity, 'specificity': specificity,
        'precision': precision, 'mcc_floored_no_positive_preds': mcc_floored,
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'n': n,
    }


def evaluate_ac_performance(labels, predictions, mmp_pairs, ac_threshold=2.0,
                            held_out_fold=None, single_split=False):
    """Evaluate activity cliff prediction from QSAR predictions.

    Matches Dablander et al. 2023:
      - AC = |ΔpActivity| >= 2.0 (label 1)
      - Non-AC = |ΔpActivity| < 1.0 (label 0)
      - Half-cliffs (1.0 <= |Δ| < 2.0) are EXCLUDED from evaluation
      - Predicted AC probability = 2*arctan(|Δpred|/1.5)/π  (soft score)

    That soft score crosses 0.5 exactly when |Δpred| > 1.5, which is
    Dablander's d_crit, so the classification is his; the arctan only makes it
    a graded score. He reports MCC, sensitivity and precision and no AUROC.

    THE PAIR PARTITION (added 2026-09-23). Dablander does not pool the matched
    pairs. He splits them by whether each compound's measured activity was
    available to the model:
      M_inter - one compound held out, the other in training, so ONE MEASURED
                ACTIVITY IS KNOWN. He classifies with |a(known) - f(other)|.
                This is his "activity of one compound is given" arm, MCC ~0.5.
      M_test  - both compounds held out together, both activities unknown,
                classified with |f(s) - f(s~)|. His MCC ~0.3 arm.
    Under k-fold cross-validation each compound is held out exactly once, so a
    pair lands in M_test when its two compounds share a held-out fold and in
    M_inter when they do not. Pooling the two mixes an easier task into a
    harder one and the pooled number matches neither of his figures.

    `held_out_fold` is the per-compound fold index from evaluate_qsar. Without
    it only the pooled block is computed, which is what this function did
    before.

    single_split (added 2026-10-05): with one outer fold (a single grouped
    held-out split) most compounds are never held out, so their fold index
    stays -1 and they were in training. A pair with one held-out compound and
    one such compound is then M_inter (the training compound's measured
    activity is known). Under k folds a -1 means a fold produced no prediction,
    and the pair is left out as before.

    Returns the pooled metrics, plus 'by_partition' with 'M_inter' and
    'M_test' when held_out_fold is given.
    """
    if not mmp_pairs:
        return None

    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    AC_SCALE = 1.5  # arctan scaling parameter (Dablander code default)

    # Build arrays: true binary AC label, predicted AC probability
    # Exclude half-cliffs and pairs with missing predictions
    true_labels = []
    pred_probs = []
    for i, j, _ in mmp_pairs:
        if np.isnan(predictions[i]) or np.isnan(predictions[j]):
            continue
        true_delta = abs(labels[i] - labels[j])

        # Exclude half-cliffs: 1.0 <= |Δ| < 2.0
        if 1.0 <= true_delta < ac_threshold:
            continue

        is_ac = int(true_delta >= ac_threshold)
        pred_delta = abs(predictions[i] - predictions[j])
        # Dablander arctan soft scoring
        pred_prob = 2.0 * np.arctan(pred_delta / AC_SCALE) / np.pi

        true_labels.append(is_ac)
        pred_probs.append(pred_prob)

    true_labels = np.array(true_labels)
    pred_probs = np.array(pred_probs)

    if len(true_labels) == 0:
        return None

    result = _ac_clf_metrics(true_labels, pred_probs)
    if result is None:
        return None

    n_excluded_half = sum(
        1 for i, j, _ in mmp_pairs
        if not (np.isnan(predictions[i]) or np.isnan(predictions[j]))
        and 1.0 <= abs(labels[i] - labels[j]) < ac_threshold
    )
    result['n_half_cliffs_excluded'] = n_excluded_half
    result['ac_threshold'] = ac_threshold
    result['ac_scale'] = AC_SCALE

    # Rename primary metric key for backward compat
    result['ac_mcc'] = result['mcc']

    # ---- Dablander's pair partition ------------------------------------
    # Same cliff definition, same threshold, same soft score; the only
    # difference is WHICH pairs go in and, for M_inter, that the known
    # compound contributes its MEASURED activity rather than a prediction.
    if held_out_fold is not None:
        held_out_fold = np.asarray(held_out_fold)
        parts = {'M_inter': ([], []), 'M_test': ([], [])}
        for i, j, _ in mmp_pairs:
            fi, fj = held_out_fold[i], held_out_fold[j]
            if fi < 0 and fj < 0:
                continue
            if (fi < 0 or fj < 0) and not single_split:
                continue
            true_delta = abs(labels[i] - labels[j])
            if 1.0 <= true_delta < ac_threshold:
                continue
            is_ac = int(true_delta >= ac_threshold)
            if fi < 0 or fj < 0:
                # One split: the compound never held out was in training, so
                # its measured activity was known; the other was predicted.
                held, known = (i, j) if fj < 0 else (j, i)
                if np.isnan(predictions[held]):
                    continue
                pred_delta = abs(labels[known] - predictions[held])
                key = 'M_inter'
            elif fi == fj:
                # both held out together -> both activities unknown
                if np.isnan(predictions[i]) or np.isnan(predictions[j]):
                    continue
                pred_delta = abs(predictions[i] - predictions[j])
                key = 'M_test'
            else:
                # held out in different folds: in the fold that scored i, j was
                # in training, so j's measured activity was known. Score the
                # pair the way Dablander does, measured against predicted, and
                # take the compound whose prediction exists.
                if np.isnan(predictions[i]) and np.isnan(predictions[j]):
                    continue
                if np.isnan(predictions[i]):
                    pred_delta = abs(labels[i] - predictions[j])
                elif np.isnan(predictions[j]):
                    pred_delta = abs(labels[j] - predictions[i])
                else:
                    # both predictions exist (each from its own fold); average
                    # the two one-known-one-predicted distances so neither
                    # compound is privileged.
                    pred_delta = 0.5 * (abs(labels[i] - predictions[j])
                                        + abs(labels[j] - predictions[i]))
                key = 'M_inter'
            parts[key][0].append(is_ac)
            parts[key][1].append(2.0 * np.arctan(pred_delta / AC_SCALE) / np.pi)
        by_part = {}
        for key, (yt, yp) in parts.items():
            if not yt:
                by_part[key] = {'n_pairs': 0}
                continue
            m = _ac_clf_metrics(np.array(yt), np.array(yp))
            if m is None:
                by_part[key] = {'n_pairs': len(yt)}
                continue
            m['n_pairs'] = len(yt)
            m['n_acs'] = int(sum(yt))
            m['ac_mcc'] = m['mcc']
            by_part[key] = m
        result['by_partition'] = by_part
    return result


def _hybrid_summary(entry):
    """The JSON-safe record of one chosen hybrid (no Blueprint object).

    Allocation, importance, budget in features, internal evaluator,
    representation count and augmentation condition, all read off the per-fold
    search's own row, plus its score there (mean over that search's inner
    folds of the outer fold's training rows).
    """
    return {
        'aug_condition': entry.get('aug_condition'),
        'allocation': entry.get('allocation_method'),
        'importance': entry.get('importance_method'),
        'budget': entry.get('budget'),
        'evaluator': entry.get('internal_evaluator'),
        'rep_count': entry.get('rep_count'),
        'n_features': entry.get('n_features'),
        'inner_score_mean': entry.get('score_mean'),
        'inner_fold_scores': entry.get('fold_scores'),
        'features': [[name, list(idx)] for name, idx in entry['feature_signature']],
        'selection_scope': 'fold_train_rows',
    }


def _missing(target, fold_i, model_name, arm, error):
    """One arm a fold could not fill, with dataset, target, fold, model, why.

    A structured record since 2026-10-05 (R2/R6): the arm is skipped, never
    filled with a fallback recipe, and the reason is saved in the result file.
    """
    return {'dataset': f'chembl_qsar_{target}', 'target': target, 'fold': int(fold_i),
            'model': model_name, 'arm': arm, 'error': str(error)}


def evaluate_fold(target, fold_i, train_idx, val_idx, *, reps, labels, groups,
                  searches, augmentations, models, metric):
    """Evaluate the registered search's models on held-out molecules."""
    from experiments._shared import build_fold_hybrid, fold_hybrid_scoring_kwargs, hybrid_feature_signature

    metric_name, metric_fn, lower_is_better = metric
    y_tr, y_va = labels[train_idx], labels[val_idx]
    g_tr = groups[train_idx] if groups is not None else None
    tr = {k: v[train_idx] for k, v in reps.items()}
    va = {k: v[val_idx] for k, v in reps.items()}
    ds = searches['none'].dataset_name
    sel = {model: _select(searches, ds, reps, labels, groups, train_idx, model, augmentations)
           for model in models}
    payload = {'fold': int(fold_i), 'n_train': int(len(train_idx)),
               'n_held_out': int(len(val_idx)),
               'selection_scope': 'fold_train_rows',
               'reps': {}, 'hybrids': {s: {} for s in SLOTS},
               'selection': {}, 'rule_missing': [], 'search_failed': False}

    # ---- 1. every representation, every model ---------------------------
    for rep_name in sorted(reps):
        for model_name, factory in models.items():
            t0 = time.time()
            try:
                p_tr, p_va = _fit_scaled(factory(), tr[rep_name], y_tr,
                                         va[rep_name])
            except Exception as e:
                # Logged and saved (OPIG-18): a missing fold changes the
                # per-fold means and the pooled predictions.
                print(f"      fold {fold_i} {rep_name} {model_name} fit "
                      f"failed: {type(e).__name__}: {e}", flush=True)
                payload['rule_missing'].append(_missing(
                    target, fold_i, model_name, rep_name,
                    f'fit raised {type(e).__name__}: {e}'))
                continue
            rec = {'fold': int(fold_i), 'train': _scores(y_tr, p_tr),
                   'held_out': _scores(y_va, p_va),
                   'held_out_pred': np.asarray(p_va, dtype=np.float64),
                   'seconds': round(time.time() - t0, 2)}
            payload['reps'].setdefault(rep_name, {})[model_name] = rec
            print(f"    fold {fold_i} {rep_name:20s} {model_name:8s} "
                  f"{metric_name}={rec['held_out'][metric_name]:.4f} "
                  f"(training rows {rec['train'][metric_name]:.4f}, "
                  f"{rec['seconds']:.1f}s)", flush=True)

    # The first two distinct general hybrids, independently for each model.
    for model_name, factory in models.items():
        s = sel[model_name]
        base_detail = s.get('base_detail') or {}
        top2_base = list(s['base'])
        payload['selection'][model_name] = {
            'top2_base_reps': top2_base,
            # Their scores in the fold search (mean over its inner folds of
            # this outer fold's training rows).
            'top2_base_detail': [
                {'rep': e.get('rep'), 'score_mean': e.get('score_mean')}
                for e in base_detail.get('selected', [])],
            'base_shortfall_reason': base_detail.get('shortfall_reason'),
            'hybrids': {f'general{i}': _hybrid_summary(e)
                        for i, e in enumerate(s['hybrids'], start=1)},
            'n_hybrids_skipped_identical_features':
                len(s.get('hybrids_skipped_identical_features') or []),
        }
        for slot_i, slot in enumerate(SLOTS):
            entry = s['hybrids'][slot_i] if slot_i < len(s['hybrids']) else None
            if entry is None:
                # A model with no recipe on a fold is an absence, not a loss
                # (said out loud since 2026-09-18).
                payload['rule_missing'].append(_missing(
                    target, fold_i, model_name, slot,
                    'the fold search has no configuration for this slot'))
                continue
            bp = entry['blueprint']
            try:
                # The blueprint is this fold's own search's, so a
                # representation count is resolved with this fold's
                # allocation scores (blueprint.rep_scores), never the whole
                # dataset's (dirty-run bug 1).
                donors = augmentations if entry['aug_condition'] != 'none' else None
                X_tr_h, X_va_h, _fi = build_fold_hybrid(
                    tr, va, y_tr, bp,
                    groups=g_tr,
                    augmentations_train={k: x[train_idx] for k, x in donors.items()} if donors else None,
                    augmentations_val={k: x[val_idx] for k, x in donors.items()} if donors else None,
                    precomputed_alloc_scores=getattr(bp, 'rep_scores', None),
                    **fold_hybrid_scoring_kwargs(
                        bp, model=factory(), metric_fn=metric_fn,
                        lower_is_better=lower_is_better))
                if hybrid_feature_signature(_fi) != entry['feature_signature']:
                    raise ValueError(f'Features changed after selection for {model_name} {slot}')
                p_tr, p_va = _fit_scaled(factory(), X_tr_h, y_tr, X_va_h)
            except Exception as e:
                print(f"    fold {fold_i} {model_name} {slot} hybrid "
                      f"failed: {type(e).__name__}: {e}", flush=True)
                payload['rule_missing'].append(_missing(
                    target, fold_i, model_name, slot,
                    f'build or fit raised {type(e).__name__}: {e}'))
                continue
            rec = {'train': _scores(y_tr, p_tr),
                   'held_out': _scores(y_va, p_va),
                   'held_out_pred': np.asarray(p_va, dtype=np.float64),
                   'n_features': int(X_tr_h.shape[1]),
                   'blueprint': dict(_hybrid_summary(entry), fold=int(fold_i),
                                     slot=slot,
                                     # The model's top 2 single representations
                                     # on this fold's training rows.
                                     top2_base_reps=top2_base)}
            payload['hybrids'][slot][model_name] = rec
            print(f"    fold {fold_i} {slot:20s} {model_name:8s} "
                  f"{metric_name}={rec['held_out'][metric_name]:.4f} "
                  f"(training rows {rec['train'][metric_name]:.4f}, "
                  f"{rec['n_features']} features)", flush=True)
    return payload


def _pool_predictions(fold_payloads, splits, n, arm_of):
    """One held-out prediction per compound, and the fold it was held out in.

    arm_of(payload) -> the arm's record in that fold, or None. nan / -1 where
    no fold produced a prediction for the compound.
    """
    preds = np.full(n, np.nan)
    held_out = np.full(n, -1, dtype=int)
    per_fold = []
    for payload, (_tr, val_idx) in zip(fold_payloads, splits):
        rec = arm_of(payload)
        if rec is None:
            continue
        scores = np.asarray(rec['held_out_pred'])
        if scores.shape != (len(val_idx),) or not np.isfinite(scores).all():
            raise ValueError('Incomplete or non-finite held-out predictions')
        preds[val_idx] = scores
        held_out[val_idx] = payload['fold']
        per_fold.append(rec)
    return preds, held_out, per_fold


def _search_id(searches, data, train_idx, val_idx, source):
    """Invalidate a saved fold if any inputs, allocation scores or rankings changed."""
    from kirby.find_best_hybrid import _fold_input_hash
    from experiments._shared import _rep_identity

    search = searches['none']
    ordered = sorted((r['model'], r['budget'], r['allocation_method'], r['importance_method'],
                      r['internal_evaluator'], str(r['blueprint'].rep_count), r['step_size'],
                      r['score_mean'], tuple(r['fold_scores'])) for r in search.all_results)
    key = dict(task=search.dataset_name, smiles=_rep_identity(data['smiles']),
               molecules=_fold_input_hash(data['reps'], np.asarray(data['labels']),
                                          data['groups'], train_idx, val_idx),
               matched_pairs=data['mmp_pairs'], baselines=search.baselines,
               allocation=sorted(search.alloc_cache.items()), rankings=ordered)
    if source is not None:
        # The combined report records the rankings and ordered inputs for all
        # conditions. The allocation scores are held in separate files.
        key['pruned_source'] = source
        key['augmentation_scores'] = {
            m: (s.baselines, sorted(s.alloc_cache.items())) for m, s in searches.items() if m != 'none'}
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=convert_numpy).encode()).hexdigest()


def _check_fold(payload, models, reps, n_train, n_held_out, fold):
    if (payload['rule_missing'] or payload['search_failed'] or payload['fold'] != fold
            or payload['n_train'] != n_train or payload['n_held_out'] != n_held_out
            or set(payload['reps']) != set(reps) or set(payload['hybrids']) != set(SLOTS)
            or set(payload['selection']) != set(models)):
        raise ValueError(f"Incomplete fold {fold}: {payload['rule_missing']}")
    for results in [*payload['reps'].values(), *payload['hybrids'].values()]:
        if set(results) != set(models):
            raise ValueError(f'Incomplete models in fold {fold}')
        for record in results.values():
            pred = np.asarray(record['held_out_pred'])
            if (pred.shape != (n_held_out,) or not np.isfinite(pred).all()
                    or not all(np.isfinite(record[side]['rmse']) for side in ('train', 'held_out'))):
                raise ValueError(f'Incomplete predictions in fold {fold}')


def evaluate_target(target, n_folds, checkpoint, search_name):
    """Each saved fold belongs to one prediction task and one verified search."""
    from kirby.find_best_hybrid import nested_cv_outer_folds
    from experiments.papers import ledger, main_augmentation, training_views

    loaded, data, model_names, metric = _registered_data(target)
    ds = loaded['dataset_name']
    labels, groups = np.asarray(loaded['labels']), np.asarray(loaded['groups'])
    n, n_groups = len(labels), len(np.unique(groups))
    reps, mmp_pairs = loaded['reps'], loaded['mmp_pairs']
    settings = None
    if search_name == 'pruned' and os.environ.get('KIRBY_PAPERS_RUN'):
        run = ledger.read_settings(os.environ['KIRBY_PAPERS_RUN'])
        if os.environ.get('KIRBY_PAPERS_CLEAN_READ') == '1' or main_augmentation.choices(run):
            settings = run
    metric_name, _metric_fn, lower_is_better = metric
    splits = nested_cv_outer_folds(reps, labels, groups, n_folds, SEED,
                                   'regression', input_kind='vector', label_horizon=0)
    if len(splits) != n_folds:
        raise ValueError(f'{ds}: expected {n_folds} scaffold folds')
    if os.environ.get('KIRBY_PAPER3_SMOKE') == '1':
        splits = splits[:1]
    single_split = len(splits) == 1
    models = get_model_factories(model_names, 'regression', n_samples=n)
    if list(models) != model_names:
        raise ValueError(f'{ds}: expected {model_names}, received {list(models)}')

    if settings is not None:
        reps = training_views.prepare(loaded, reps)
    fold_payloads = []
    for fold_i, (train_idx, val_idx) in enumerate(splits):
        # Smoke evaluates fold 0 of the original partition. Never change its namespace.
        if settings is not None:
            fold_reps = training_views.for_fold(reps, train_idx)
            searches, source = _read_pruned(ds, fold_i, n_folds, fold_reps, labels, groups,
                                            train_idx, loaded['augmentations'], settings)
            details = dict(pruned_source=source, **training_views.fold_details(fold_reps))
        else:
            fold_reps, source, details = reps, None, {}
            searches = {'none': _read_search(ds, fold_i, n_folds, {k: v[train_idx] for k, v in reps.items()},
                                             labels[train_idx], groups[train_idx], model_names)}
        search_id = _search_id(searches, dict(loaded, reps=fold_reps), train_idx, val_idx, source)
        key = dict(dataset=ds, fold=fold_i, search_id=search_id)
        resume = checkpoint.done(**key)
        if resume:
            payload = checkpoint.get(**key)
        else:
            payload = evaluate_fold(target, fold_i, train_idx, val_idx, reps=fold_reps,
                                    labels=labels, groups=groups, searches=searches,
                                    augmentations=loaded.get('augmentations'),
                                    models=models, metric=metric)
            payload.update(details)
            payload['search_id'] = key['search_id']
        _check_fold(payload, models, reps, len(train_idx), len(val_idx), fold_i)
        if payload.get('search_id') != search_id or any(payload.get(k) != v for k, v in details.items()):
            raise ValueError(f'{ds}: wrong search for fold {fold_i}')
        if not resume and not checkpoint.put(payload, **key):
            raise OSError(f'{ds}: could not save fold {fold_i}')
        fold_payloads.append(payload)
        del searches

    # ---- representations: pooled out-of-fold predictions -> AC metrics --
    results = {}
    for rep_name in sorted(reps):
        rep_results = {}
        for model_name in models:
            preds, held_out, per_fold = _pool_predictions(
                fold_payloads, splits, n,
                lambda p: p['reps'].get(rep_name, {}).get(model_name))
            if not per_fold:
                continue
            qsar, train = _summarise_folds(per_fold)
            ac_res = evaluate_ac_performance(
                labels, preds, mmp_pairs, data['ac_threshold'],
                held_out_fold=held_out, single_split=single_split)
            model_result = {
                'qsar': qsar, 'train_rows': train,
                'per_fold': [{'fold': r['fold'], 'train': r['train'],
                              'held_out': r['held_out']} for r in per_fold]}
            if ac_res is not None:
                model_result['ac'] = ac_res
            rep_results[model_name] = model_result
            mcc = ac_res['ac_mcc'] if ac_res else float('nan')
            print(f"    {rep_name:25s} {model_name:8s}  "
                  f"RMSE={qsar['rmse']['mean']:.4f}  AC-MCC={mcc:.4f}")
        if rep_results:
            results[rep_name] = {'dim': int(reps[rep_name].shape[1]),
                                 'models': rep_results}
            if settings is not None and rep_name in training_views.RULES:
                widths = [p['training_view_widths'][rep_name] for p in fold_payloads]
                results[rep_name].update(dim=widths[0] if len(set(widths)) == 1 else None,
                                         per_fold_n_features=widths)

    # ---- hybrids: one row per slot -------------------------------------
    # general1 keeps the 'kirby_hybrid' name readers already use. The
    # 'kirby_hybrid__distance1' row is gone (2026-10-05, answer 1).
    _row_name = {'general1': 'kirby_hybrid',
                 'general2': 'kirby_hybrid__general2'}
    for slot in SLOTS:
        hybrid_results = {}
        for model_name in models:
            preds, held_out, per_fold = _pool_predictions(
                fold_payloads, splits, n,
                lambda p: p['hybrids'].get(slot, {}).get(model_name))
            folds_without = [p['fold'] for p in fold_payloads
                             if p['hybrids'].get(slot, {}).get(model_name)
                             is None]
            if not per_fold:
                continue
            qsar, train = _summarise_folds(per_fold)
            ac_res = evaluate_ac_performance(
                labels, preds, mmp_pairs, data['ac_threshold'],
                held_out_fold=held_out, single_split=single_split)
            model_result = {
                'qsar': qsar, 'train_rows': train,
                'per_fold_blueprint': [r['blueprint'] for r in per_fold],
                'per_fold_n_features': [r['n_features'] for r in per_fold],
                'per_fold': [{'fold': r['blueprint']['fold'],
                              'train': r['train'], 'held_out': r['held_out'],
                              'n_features': r['n_features']}
                             for r in per_fold],
                # Folds where this slot had no hybrid for this model. A mean
                # over fewer folds than the representations got is not the
                # same number, so it travels with the score.
                'folds_without_a_recipe': folds_without}
            if ac_res is not None:
                model_result['ac'] = ac_res
            hybrid_results[model_name] = model_result
            mcc = ac_res['ac_mcc'] if ac_res else float('nan')
            print(f"    {_row_name[slot]:25s} {model_name:8s}  "
                  f"RMSE={qsar['rmse']['mean']:.4f}  AC-MCC={mcc:.4f}  "
                  f"({len(per_fold)}/{len(splits)} folds)")

        # ⛔ WHICH DOWNSTREAM MODELS HAVE NO HYBRID ROW, AND WHY. Recorded
        # 2026-09-18. A model whose search scored no configuration was dropped
        # in silence, so a reader read the gap as a loss.
        _absent = sorted(m for m in models if m not in hybrid_results)
        if _absent:
            print(f"    ⛔ no {slot} hybrid row at all for: "
                  f"{', '.join(_absent)} — absent from the search, not "
                  f"beaten by it")
        if hybrid_results:
            # No single feature count: each fold and each model has its own
            # budget. The counts are stored per model as per_fold_n_features.
            results[_row_name[slot]] = {
                'dim': None,
                'slot': slot,
                'lineage': 'general',
                'models': hybrid_results,
                'models_without_any_hybrid': _absent,
                'models_asked_for': sorted(models),
            }

    rule_missing = [m for p in fold_payloads for m in p['rule_missing']]
    target_out = {
        'dataset_name': ds,
        'condition_suffix': None,
        'gap_comparison': '>=',
        'search_version': CHEMBL_SEARCH_VERSION,
        'search': search_name,
        'n_compounds': n,
        'n_scaffolds': n_groups,
        'n_mmps': len(mmp_pairs),
        'n_acs': data['n_activity_cliffs'],
        'target_name': data['target_name'],
        'models': list(model_names),
        'reps_requested': chembl_spec(target)[1],
        'reps_built': sorted(reps),
        'reps_missing': [],
        'augmentation_reps': sorted(loaded.get('augmentations') or {}),
        'n_outer_folds': n_folds,
        'single_split': single_split,
        'seed': SEED,
        # The metric the searches ranked on and its direction; the other
        # reported scores' directions beside it.
        'metric': metric_name,
        'lower_is_better': bool(lower_is_better),
        'metric_directions': METRIC_DIRECTIONS,
        # Every hybrid and every top-2 base representation below was chosen by
        # a search on the held-out fold's training rows only.
        'selection_scope': 'fold_train_rows',
        'results': results,
        # Per fold and model: the 2 best base representations and the chosen
        # hybrids (allocation, importance, budget, evaluator, representation
        # count, augmentation condition).
        'per_fold_selection': [
            {'fold': p['fold'], 'n_train': p['n_train'], 'search_id': p['search_id'],
             'n_held_out': p['n_held_out'],
             'selection_scope': p['selection_scope'],
             **{k: p[k] for k in ('pruned_source', 'training_views', 'training_view_widths') if k in p},
             'models': p['selection']} for p in fold_payloads],
        # Every arm a fold could not fill, and why. Never silently dropped.
        'rule_missing': rule_missing,
        'n_folds_with_failed_search': 0,
    }
    if settings is not None:
        target_out['main_search_augmentation'] = list(main_augmentation.methods(settings, ds)[1:])
    return target_out


# =============================================================================
# ANALYSIS
# =============================================================================

def print_analysis(all_results):
    """Print cross-target QSAR + AC comparison."""
    print(f"\n{'=' * 100}")
    print(f"ACTIVITY CLIFF QSAR COMPARISON (Dablander et al. 2023)")
    print(f"{'=' * 100}")

    for target in ALL_TARGETS:
        if target not in all_results:
            continue

        tr = all_results[target]
        results = tr['results']

        print(f"\n  --- {tr['target_name']} ({tr['n_compounds']} compounds, "
              f"{tr['n_acs']} ACs) ---")

        print(f"  {'Rep':25s} {'Model':8s} {'MAE':>8s} {'RMSE':>8s} "
              f"{'R2':>8s} {'AC-MCC':>8s} {'AC-Sens':>8s}")
        print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

        rows = []
        for rep_name, rep_data in results.items():
            for model_name, model_res in rep_data['models'].items():
                qsar = model_res['qsar']
                ac = model_res.get('ac', {})
                rows.append((
                    rep_name, model_name,
                    qsar['mae']['mean'], qsar['rmse']['mean'],
                    qsar['r2']['mean'],
                    ac.get('ac_mcc', float('nan')),
                    ac.get('sensitivity', float('nan')),
                ))

        rows.sort(key=lambda r: r[3])

        for rep_name, model_name, mae, rmse, r2, mcc, sens in rows:
            mcc_s = f"{mcc:.4f}" if not np.isnan(mcc) else "—"
            sens_s = f"{sens:.4f}" if not np.isnan(sens) else "—"
            print(f"  {rep_name:25s} {model_name:8s} {mae:8.4f} {rmse:8.4f} "
                  f"{r2:8.4f} {mcc_s:>8s} {sens_s:>8s}")

    print("\n  Cross-target summary")
    print(f"  {'Target':10s} {'Best rep':25s} {'RMSE':>8s} {'nRMSE':>6s} "
          f"{'AC-MCC':>8s} {'nMCC':>6s}")

    for target in ALL_TARGETS:
        if target not in all_results:
            continue

        tr = all_results[target]
        results = tr['results']

        best_indiv = None
        best_rmse = float('inf')
        n_rmse_rows = 0

        for rep_name, rep_data in results.items():
            if rep_name.startswith('kirby_hybrid'):
                continue
            for model_name, model_res in rep_data['models'].items():
                rmse = model_res['qsar']['rmse']['mean']
                n_rmse_rows += 1
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_indiv = rep_name

        # Best AC-MCC for any method, the hybrid included (MCC range [-1, 1];
        # ignore NaN entries)
        _mccs = [
            m.get('ac', {}).get('ac_mcc', float('nan'))
            for rd in results.values() for m in rd['models'].values()
        ]
        _mccs = [v for v in _mccs if not (isinstance(v, float) and np.isnan(v))]
        best_mcc = max(_mccs) if _mccs else float('nan')

        print(f"  {target:10s} {best_indiv or '—':25s} {best_rmse:8.4f} "
              f"{n_rmse_rows:6d} {best_mcc:8.4f} {len(_mccs):6d}")


# =============================================================================
# MAIN
# =============================================================================

def _write_results(all_results, output_path):
    """Write the JSON of every target finished so far.

    Called after each target and once at the end, so a kill loses at most the
    target in progress; its finished folds are in <output>.partial.jsonl.
    """
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # Replace non-finite floats (NaN/inf) with null before serialising. These
    # arise from genuinely undefined metrics at tiny n (e.g. activity-cliff
    # AUROC when a subset contains 0 cliffs), and NaN is not valid JSON. null
    # is the honest representation of "undefined", and keeps the file NaN-free.
    def _nan_to_none(o):
        if isinstance(o, float):
            return None if (o != o or o in (float('inf'), float('-inf'))) else o
        if isinstance(o, dict):
            return {k: _nan_to_none(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_nan_to_none(v) for v in o]
        return o

    with open(p, 'w') as f:
        json.dump(_nan_to_none(convert_numpy(all_results)), f, indent=2)
    return p


def main():
    parser = argparse.ArgumentParser(
        description='Activity cliff QSAR experiment (Dablander 2023). '
                    'Tests molecular reps on 3 ChEMBL targets.')
    parser.add_argument(
        '--targets', type=str, default=None,
        help='Comma-separated target names (default: d2,fxa,mpro)')
    parser.add_argument(
        '--n-folds', type=int, default=None,
        help="Outer scaffold folds (nested_cv_outer_folds). Default: "
             "get_config's n_splits. 1 = one grouped held-out split.")
    parser.add_argument(
        '--output', type=str, default=None,
        help='Output JSON path '
             '(default: tests/results/comparisons/opig_activity_cliff_qsar.json)')
    # --pruning-mode removed 2026-10-05: pruning is off in every per-fold
    # search (handoff 2.3 answer 6).

    parser.add_argument(
        '--force-rerun', action='store_true',
        help='Discard folds finished by an earlier attempt '
             '(<output>.partial.jsonl) and recompute every one.')

    parser = add_distance_metric_arg(parser)

    args = parser.parse_args()

    apply_distance_metric_arg(args)
    targets = (args.targets.split(',') if args.targets else ALL_TARGETS)
    if not targets or len(set(targets)) != len(targets) or set(targets) - set(ALL_TARGETS):
        parser.error('Supply distinct registered targets')
    if os.environ.get('KIRBY_SMOKE_N') or os.environ.get('KIRBY_REDUCED_SEARCH'):
        parser.error('This comparison reads complete registered clean searches')
    if not os.environ.get('KIRBY_CACHE_DIR'):
        parser.error('Supply the selected search cache in KIRBY_CACHE_DIR')
    search_name = None
    if os.environ.get('KIRBY_PAPER3') == '1':
        from experiments.papers.ledger import read_settings, search_cache, settings_env
        st = read_settings(os.environ['KIRBY_PAPERS_RUN'])
        search_name = st['experiments_search']
        if (targets != ALL_TARGETS or not search_name or
                Path(search_cache(st, search_name)).resolve() != Path(os.environ['KIRBY_CACHE_DIR']).resolve()
                or any(os.environ.get(k) != v for k, v in settings_env(st, search_name).items())
                or bool(st.get('paper3_smoke')) != (os.environ.get('KIRBY_PAPER3_SMOKE') == '1')):
            parser.error('Use the Papers worker and the selected search for all three tasks')
        if args.n_folds is not None and args.n_folds != st['n_outer_folds']:
            parser.error('Outer folds differ from the Papers run')
        args.n_folds = st['n_outer_folds']
    if args.n_folds is None:
        args.n_folds = default_n_folds(getattr(args, 'distance_metric', None))
    if args.n_folds < 1:
        parser.error('--n-folds must be 1 or more')

    print("=" * 70)
    print("ACTIVITY CLIFF QSAR EXPERIMENT (Dablander et al. 2023)")
    print(f"  Paper: J Cheminformatics 15:47")
    print(f"  Targets: {targets}")
    for target in targets:
        ds, names, models = chembl_spec(target)
        print(f'  {ds}: {len(names)} representations, models {models}')
    print(f"  Outer folds: {args.n_folds}"
          + (" (one grouped held-out split, no spread over folds)"
             if args.n_folds == 1 else ''))
    print("=" * 70)

    output_path = (args.output or
                   'tests/results/comparisons/opig_activity_cliff_qsar.json')

    from experiments._checkpoint import script_checkpoint, exit_if_failed
    _ck = script_checkpoint('opig_activity_cliff_qsar', output_path, args,
                            exclude=('targets', 'output'), search=search_name,
                            smoke=os.environ.get('KIRBY_PAPER3_SMOKE') == '1',
                            tasks=[chembl_spec(t) for t in targets],
                            checkpoint_version=CHEMBL_SEARCH_VERSION)
    _failed = []

    all_results = {}
    for target in targets:
        try:
            all_results[target] = evaluate_target(target, args.n_folds, _ck, search_name)
            _write_results(all_results, output_path)
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()
            _failed.append(target)

    # Cross-target analysis
    if all_results:
        print_analysis(all_results)

    p = _write_results(all_results, output_path)
    print(f"\nResults saved: {p}")
    exit_if_failed(_failed, 'target')


if __name__ == '__main__':
    main()
