"""
Domain-agnostic hybrid representation search.

Accepts pre-computed numpy feature matrices and finds the best hybrid
configuration across models, budgets, allocation methods, and importance methods.

Works for any domain (molecular, antibody, fMRI, gene expression, etc.) — the
caller is responsible for generating representations and group labels.

Supports fine-tuned representations via `rep_factories`: per-fold callables that
produce train/val embeddings. These are pre-computed once and merged with frozen
base_reps during evaluation.

Usage:
    from kirby.find_best_hybrid import find_best_hybrid

    result = find_best_hybrid(
        base_reps={'ecfp4': X_ecfp, 'maccs': X_maccs, 'pdv': X_pdv},
        labels=y,
        groups=scaffold_groups,
        metric='rmse',              # required
        task_type='regression',     # required
    )
    print(result.best_by_model)  # best hybrid per downstream model

    # With fine-tuned reps:
    from kirby.finetuning import make_antibody_lora_factory
    result = find_best_hybrid(
        base_reps={'kmer': X_kmer, 'aac': X_aac},
        labels=y,
        metric='spearman',
        task_type='regression',
        rep_factories={'lora_esm2': make_antibody_lora_factory(seqs, ...)},
    )
"""

import hashlib
import inspect
import os
import pickle
import time
import warnings
from copy import deepcopy
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold,
                                     StratifiedGroupKFold)
from sklearn.preprocessing import StandardScaler
from kirby.scaling import FeatureScaler  # 0/1 features unscaled (2026-10-05)

# ⛔ THIS SILENCES EVERY WARNING IN THE PROCESS, INCLUDING KIRBy'S OWN.
# It is here for sklearn's convergence and deprecation noise, and it takes the
# engine's warnings with it -- an unscorable representation, a substituted
# internal evaluator, an equal split filed under another method's name. Anything
# the engine needs a human to SEE is therefore printed as well as warned. If you
# add a warnings.warn() in src/kirby, print it too, or nobody will ever read it.
# (tests/experiments/_shared.py does the same thing at import.)
warnings.filterwarnings('ignore')

# Re-admit KIRBy's own warnings, which the blanket filter above swallows.
# kirby._warn is stdlib-only and imports nothing from the package, so this is
# safe at module scope and does not pull lightgbm in ahead of torch.
from kirby._warn import KirbyWarning, warn_once  # noqa: E402
from kirby import _ranking, _view_order, _undefined_spearman  # noqa: E402
from kirby.noise_spec import TrainingNoise, label_rows  # noqa: E402
# ⛔ kirby.registry is NOT imported at module scope. It runs verify_registry()
# on import, which imports BUILTIN_METRICS from this file, so importing it here
# is a circular import: find_best_hybrid first -> registry -> BUILTIN_METRICS
# not defined yet -> ImportError. The three functions this file needs from it
# are wrapped below instead, each importing it on the call. One
# implementation, in registry.py; these are the names BUILTIN_METRICS points at.


def _daily_rank_correlation(y_true, y_pred) -> float:
    """kirby.registry.daily_rank_correlation. See BUILTIN_METRICS['daily_ic']."""
    from kirby.registry import daily_rank_correlation
    return daily_rank_correlation(y_true, y_pred)


def _uncentred_r2(y_true, y_pred) -> float:
    """kirby.registry.uncentred_r2. See BUILTIN_METRICS['r2_uncentred']."""
    from kirby.registry import uncentred_r2
    return uncentred_r2(y_true, y_pred)


# =============================================================================
# THE KIND OF INPUT
# =============================================================================
#
# Three kinds, and the only three values the `input_kind` argument takes.
# VOCABULARY.md ("Grid input: per-series and per-time-step") fixes the two
# grid names; 'vector' is the kind every molecular and materials dataset has.
#
#   'vector'         (samples, features)                 one row per sample
#   'per_series'     (samples, time steps, features)     one label per sample
#   'per_time_step'  (samples, time steps, features)     one label per time step
#
# A view is 2-D, or 3-D with the features on the LAST axis. Width is
# shape[-1], selection is X[..., idx] and stacking is concatenation on the
# last axis, so on 2-D every one of those is what the code always did.
INPUT_KIND_VECTOR = 'vector'
INPUT_KIND_PER_SERIES = 'per_series'
INPUT_KIND_PER_TIME_STEP = 'per_time_step'
INPUT_KINDS = (INPUT_KIND_VECTOR, INPUT_KIND_PER_SERIES, INPUT_KIND_PER_TIME_STEP)


def detect_input_kind(view, labels) -> str:
    """Return the kind of input a single view and its labels hold AS STORED.

    A 2-D view is vector input. A 3-D view with 1-D labels is per-series: one
    label for each whole series. A 3-D view with 2-D labels is per-time-step:
    one label at every time step.

    ⛔ Read this before using the answer. A per-time-step panel is stored as
    (entities, time steps, features) with labels (entities, time steps), so
    this function names it per_time_step only BEFORE the loader windows it.
    The loader makes each labelled (entity, time step) one sample, which
    leaves 3-D views and 1-D labels — indistinguishable here from per-series.
    That is why the kind is RECORDED at load time and threaded in, and why
    `check_input_kind` below checks a recorded kind instead of replacing it.
    """
    n_dim = int(getattr(view, 'ndim', None) or np.ndim(view))
    label_dim = int(np.ndim(labels))
    if n_dim == 2:
        return INPUT_KIND_VECTOR
    if n_dim == 3:
        return (INPUT_KIND_PER_TIME_STEP if label_dim == 2
                else INPUT_KIND_PER_SERIES)
    raise ValueError(
        f"A view has {n_dim} axes. A view is 2-D (samples, features) or 3-D "
        f"(samples, time steps, features).")


def check_input_kind(input_kind: str, base_reps, labels,
                     where: str = 'find_best_hybrid',
                     tabular_transformation: bool = False) -> None:
    """Raise when the recorded kind of input and the arrays disagree.

    What it can tell apart, and nothing more: a 2-D view under a grid kind, a
    3-D view under 'vector', and per-time-step labels under 'per_series'. It
    cannot tell per_series from per_time_step once the per-time-step loader has
    windowed the panel — see detect_input_kind. Per view, as the brief asks.

    `tabular_transformation` turns the 2-D-under-a-grid-kind check off, and
    nothing else. With the flag on, every row of her transformation table IS a
    2-D view of per-series or per-time-step samples, and `input_kind` goes on
    carrying the walk-forward folds and the label-horizon gap to the splitter
    (brief section 5). nested_cv_evaluate builds those views on each outer fold
    and hands them to the inner search with the kind unchanged, so without this
    argument every S->V and T->V inner search raised "view 'quant' is 2-D" and
    no hybrid was ever built.
    """
    if input_kind not in INPUT_KINDS:
        raise ValueError(
            f"{where}: input_kind={input_kind!r}. One of {INPUT_KINDS}.")
    label_dim = int(np.ndim(labels))
    for name, view in (base_reps or {}).items():
        found = detect_input_kind(view, labels)
        if input_kind == INPUT_KIND_VECTOR and found != INPUT_KIND_VECTOR:
            raise ValueError(
                f"{where}: input_kind='vector' but view {name!r} has "
                f"{int(getattr(view, 'ndim', None) or np.ndim(view))} axes "
                f"(shape {tuple(view.shape)}). A vector view is 2-D.")
        if tabular_transformation and found == INPUT_KIND_VECTOR:
            continue
        if input_kind != INPUT_KIND_VECTOR and found == INPUT_KIND_VECTOR:
            raise ValueError(
                f"{where}: input_kind={input_kind!r} but view {name!r} is 2-D "
                f"(shape {tuple(view.shape)}). A per-series or per-time-step "
                f"view is (samples, time steps, features); a univariate series "
                f"stored 2-D gets a feature axis of size 1 in its loader.")
    if input_kind == INPUT_KIND_PER_SERIES and label_dim == 2:
        raise ValueError(
            f"{where}: input_kind='per_series' but the labels have 2 axes "
            f"(one label at every time step). That is per_time_step input.")


# Her five values for the result store's own input-kind column, 2026-12-14:
# "A field in the result store for the input kind (V, S, S->V, T, T->V): yes".
# They fold the transformation flag into the kind, which the three code values
# do not: 'per_series' with the flag on and with it off are two different
# searches over the same samples and must keep their own rows.
RESULT_INPUT_KIND_TOKENS = {
    (INPUT_KIND_VECTOR, False): 'V',
    (INPUT_KIND_VECTOR, True): 'V',
    (INPUT_KIND_PER_SERIES, False): 'S',
    (INPUT_KIND_PER_SERIES, True): 'S->V',
    (INPUT_KIND_PER_TIME_STEP, False): 'T',
    (INPUT_KIND_PER_TIME_STEP, True): 'T->V',
}


def result_input_kind_token(input_kind: str,
                            tabular_transformation: bool = False) -> str:
    """One of her five result-store values for the kind of input.

    'V' for vector input WITH THE FLAG ON TOO: the flag turns per-series or
    per-time-step input into vector input, and a run that was vector input to
    begin with has nothing to transform, so 'V' is the whole of its story and a
    vector row stays byte-identical to what it was before this column existed.
    """
    try:
        return RESULT_INPUT_KIND_TOKENS[(input_kind,
                                         bool(tabular_transformation))]
    except KeyError:
        raise ValueError(
            f"input_kind={input_kind!r}. One of {INPUT_KINDS}.") from None


# =============================================================================
# CACHE (filename-based, content-validated, no version numbers)
# =============================================================================
#
# Design rules:
#   1. Filename IS the cache key. No hashing. No version prefix.
#      A cache file's name tells you exactly what it holds.
#   2. Every cache file carries a `_cache_meta` header dict. Load validates
#      the header against the caller's expected metadata. Mismatch =
#      silently recompute, never crash.
#   3. Three layers, all under $KIRBY_CACHE_DIR (default ~/.cache/kirby):
#        searches/   — full SearchResult per (dataset, tier, aug_strategy)
#        baselines/  — per-(dataset, rep, model, metric, folds, seed) scores
#        folds/      — per-(dataset, folds, seed) CV split indices
#   4. Atomic writes via tempfile + rename. Parallel writers to the same
#      filename collide on os.replace, not on partial content.
#   5. Failure to load is never fatal — the caller recomputes and rewrites.

# Set for the duration of ONE find_best_hybrid call when the caller passes
# cache_dir=. Until 2026-09-03 cache_dir rerooted only the search pickle and the
# result database: per-representation baselines, fold splits, per-fold hybrid
# evaluations and fine-tuned embeddings kept reading and writing the default
# root, so a run pointed at a second cache silently mixed two caches. Every path
# builder goes through _cache_base(), so overriding it here reroots all of them
# with no new argument on six signatures. Saved and restored by
# _cache_root_override(); KIRBY_CACHE_DIR is unaffected and still wins when no
# cache_dir is passed.
_CACHE_ROOT_OVERRIDE: Optional[Path] = None


def _cache_base() -> Path:
    if _CACHE_ROOT_OVERRIDE is not None:
        return Path(_CACHE_ROOT_OVERRIDE)
    return Path(os.environ.get('KIRBY_CACHE_DIR',
                                str(Path.home() / '.cache' / 'kirby')))


@contextmanager
def _cache_root_override(cache_dir):
    """Point every cache path at `cache_dir` for the duration of the block."""
    global _CACHE_ROOT_OVERRIDE
    _prev = _CACHE_ROOT_OVERRIDE
    if cache_dir is not None:
        _CACHE_ROOT_OVERRIDE = Path(cache_dir)
    try:
        yield
    finally:
        _CACHE_ROOT_OVERRIDE = _prev


def _sanitize_filename_part(s: str) -> str:
    return str(s).replace('+', '_').replace('/', '_').replace(' ', '_')


def _objective_cache_token(objective) -> Optional[str]:
    """The objective as it appears in a cache FILENAME.

    A plain name is itself, so every cache entry written before blends existed
    keeps its path. A blend is a dict, and str() of a dict puts braces, quotes
    and commas into the filename and depends on insertion order — so a blend
    becomes its stable sorted name instead, e.g.
    'blend_predictive0.5_similarity0.25_struct_fid0.25'.
    """
    if objective is None:
        return None
    if isinstance(objective, dict):
        parts = [f'{k}{float(v):g}' for k, v in sorted(objective.items())]
        return 'blend_' + '_'.join(parts)
    return str(objective)


def _search_cache_path(dataset_name: str, tier: str,
                       aug_strategy: str,
                       condition_suffix: Optional[str] = None) -> Path:
    t = _sanitize_filename_part(tier)
    a = _sanitize_filename_part(aug_strategy)
    stem = f'{dataset_name}__{t}__{a}'
    if condition_suffix:
        stem = f'{stem}__{_sanitize_filename_part(condition_suffix)}'
    # Changed labels, the learned search ID and a condition can together
    # exceed a filesystem's 255-byte limit. Allow for the longest companion
    # file. Keep the full condition and tier in the search metadata and DB.
    if len(os.fsencode(stem + '.pruning.json')) > 255:
        digest = hashlib.sha256(os.fsencode(stem)).hexdigest()
        stem = f'{dataset_name}__sha256-{digest}'
        if len(os.fsencode(stem + '.pruning.json')) > 255:
            stem = f'sha256-{digest}'
    return _cache_base() / 'searches' / f'{stem}.pkl'


def _search_checkpoint_path(dataset_name: str, tier: str,
                            aug_strategy: str,
                            condition_suffix: Optional[str] = None) -> Path:
    p = _search_cache_path(dataset_name, tier, aug_strategy,
                           condition_suffix)
    return p.with_suffix('.ckpt.pkl')


def _canon_per_source_budget(v):
    """Canonical, hashable form of aug_per_source_budget for cache keys.

    Accepts None / int / {aug_name: N}. A dict becomes a sorted tuple of
    (name, N) pairs with falsy budgets dropped, so {'a':5,'b':0} and {'a':5}
    key identically. Returns None when nothing is capped, which keeps the key
    out of the meta entirely (see _make_search_meta).
    """
    if not v:
        return None
    if isinstance(v, dict):
        items = tuple(sorted((str(k), int(b)) for k, b in v.items() if b))
        return items or None
    return int(v)


def _baseline_cache_path(dataset_name: str, rep_name: str, model_name: str,
                         metric_name: str, n_folds: int, seed: int,
                         secondary_names: Optional[Tuple[str, ...]] = None,
                         noise_id: Optional[str] = None,
                         objective: Optional[str] = None,
                         tune: bool = False,
                         tune_n_iter: int = 20) -> Path:
    # Secondary metrics change the cached payload (a per-model secondary block
    # is stored next to the score), so they are part of the cache identity.
    # Omitted from the filename when absent, so baseline files written before
    # secondary metrics were cacheable still hit.
    sec = f"__sec-{'-'.join(secondary_names)}" if secondary_names else ''
    # noise_id MUST be in the FILENAME, not just the meta. Label noise is injected
    # per-fold on TRAIN rows only, so the global label array — and therefore
    # `labels_hash` in the meta — is IDENTICAL to the clean run. A noisy baseline
    # would otherwise hit the clean baseline file and silently return clean scores.
    # Omitted when absent, so every pre-existing clean baseline file still hits.
    nz = f'__{_sanitize_filename_part(noise_id)}' if noise_id else ''
    # objective namespaces the baseline just like noise_id: a geometry/similarity
    # search stores a structural score under (rep, model, metric), which a
    # predictive run stores a model CV score under. Same reasoning as tier
    # namespacing — but this path carries no tier, so the marker rides here.
    # Predictive leaves the filename byte-identical (no suffix), so existing
    # clean baselines keep hitting.
    _ob_tok = _objective_cache_token(objective)
    ob = (f'__obj-{_sanitize_filename_part(_ob_tok)}'
          if _ob_tok and _ob_tok != OBJECTIVE_PREDICTIVE else '')
    # Tuning namespaces the baseline for the same reason noise_id and objective
    # do. tune=True fits a DIFFERENT estimator on the same (rep, model, metric,
    # folds, seed), and nothing else in this path or in the meta can tell the
    # two apart — labels, reps and folds are all identical. Without this a tuned
    # run reads untuned baselines and writes tuned ones back into the untuned
    # file, so whichever ran last wins for both. Omitted when tuning is off, so
    # every baseline file written before 2026-09-04 still hits.
    tn = f'__tuned{int(tune_n_iter)}' if tune else ''
    # The distance coefficient namespaces the baseline for exactly the reason
    # noise_id, objective and tune do above. A geometry baseline is a
    # representation's score UNDER A DISTANCE, and nothing else in this filename
    # or in the meta records which distance produced it. Two coefficients
    # sharing a cache root therefore read each other's scores as their own.
    #
    # Measured 2026-09-24: 60 readacross baselines sat in one root, written
    # under an unrecorded coefficient, and six queued s06 runs under minkowski
    # p=0.5 and euclidean were about to read them. They were stopped before any
    # wrote, and each coefficient was given a separate KIRBY_CACHE_DIR as a
    # workaround. This removes the need for that workaround.
    #
    # Omitted for the default, so every baseline file written before this keeps
    # hitting — same convention as the three suffixes above.
    try:
        from kirby.similarity.distance_config import (
            get_distance_metric, DEFAULT_DISTANCE_METRIC)
        _dm = get_distance_metric()
    except Exception:
        _dm, DEFAULT_DISTANCE_METRIC = None, None
    dm = (f'__dist-{_sanitize_filename_part(_dm)}'
          if _dm and _dm != DEFAULT_DISTANCE_METRIC else '')
    return (_cache_base() / 'baselines' /
            f'{dataset_name}__{rep_name}__{model_name}__'
            f'{metric_name}__{n_folds}f_{seed}{sec}{nz}{ob}{tn}{dm}.pkl')


def _fold_score_cache_path(dataset_name: str, kind: str, fold_idx: int,
                           name: str, input_hash: str,
                           noise_id: Optional[str] = None) -> Path:
    """Per-(fold, method) store for the two score sets computed before the search.

    kind is 'importance' or 'alloc'. Both used to be rebuilt on every call and
    held only in memory, so two runs over the same folds paid for them twice.
    One file per (fold, method) rather than one per run: adding an importance
    method or an evaluator then costs only the one that was added.

    input_hash covers every array the score is computed from — the fold's
    representation matrices after any per-fold representation is merged in and
    after create_hybrid's internal carve, and the labels those same rows carry
    — so a changed fold split, label vector or representation lands on a
    different file instead of on a stale one. noise_id rides in the filename
    for the reason it does on a baseline: train-only label noise leaves the
    whole-dataset label array untouched.
    """
    nz = f'__{_sanitize_filename_part(noise_id)}' if noise_id else ''
    return (_cache_base() / 'fold_scores' /
            _sanitize_filename_part(dataset_name) /
            f'{kind}__f{fold_idx}__{_sanitize_filename_part(name)}'
            f'__{input_hash}{nz}.pkl')


def _folds_cache_path(dataset_name: str, n_folds: int, seed: int,
                      has_groups: bool) -> Path:
    g = 'grouped' if has_groups else 'ungrouped'
    return (_cache_base() / 'folds' /
            f'{dataset_name}__{n_folds}f_{seed}_{g}.pkl')


def _atomic_write_pickle(path: Path, obj: Any) -> bool:
    import tempfile
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as f:
                f.write(pickle.dumps(obj))
                f.flush()
                os.fsync(f.fileno())  # force bytes to disk BEFORE the rename, so
                # a node crash / NFS hiccup can't leave a renamed-but-truncated
                # cache file that loads as junk.
            os.replace(tmp, str(path))
            return True
        except BaseException:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except Exception:
                    pass
            raise
    except Exception:
        return False


# NB: search-level hit/miss/stale counters were removed — search results now
# live in the SQLite result_db (result_cache.py), not a searches/*.pkl with
# hit/miss accounting. Baseline + hybrid_eval caches are still .pkl and counted.
_CACHE_STATS = {
    'baseline_hit': 0, 'baseline_miss': 0, 'baseline_stale': 0,
    'hybrid_eval_hit': 0, 'hybrid_eval_miss': 0, 'hybrid_eval_stale': 0,
}


# Bump when augmentation default params or logic changes so old hybrid_eval
# cache entries (which don't include aug_max_candidates / aug_patience in
# their meta) get invalidated automatically. Old entries lack this key →
# meta-mismatch → silently recomputed on demand.
#
# "No deletion needed" USED TO BE THE NEXT SENTENCE HERE, AND IT IS FALSE.
# This reaches the per-fold hybrid metadata and nothing else. A finished
# configuration's score lives as a row in result_db, whose columns are the data,
# the folds, the metric, the objective, the representation pool, the recipe and
# the augmentation settings — this constant is in none of them. So bumping it
# invalidates the per-fold entries and the row is read straight back, which
# means the score produced by whichever extra features the OLD admission logic
# accepted is reported unchanged. Bumping this is not sufficient on its own:
# the result databases have to be deleted with it.
# NOT bumped for aug_per_source_budget: that param defaults to None, which is
# byte-for-byte the old behaviour, and its meta key is only emitted when set.
# Bumping would cold-rebuild every existing augmented hybrid_eval entry.
AUG_LOGIC_VERSION = 2


def _reset_cache_stats() -> None:
    for k in _CACHE_STATS:
        _CACHE_STATS[k] = 0


def _cache_stats_summary() -> str:
    s = _CACHE_STATS
    return (
        f"cache stats — baseline: {s['baseline_hit']} hit / "
        f"{s['baseline_miss']} miss / {s['baseline_stale']} stale; "
        f"hybrid_eval: {s['hybrid_eval_hit']} hit / "
        f"{s['hybrid_eval_miss']} miss / {s['hybrid_eval_stale']} stale"
    )


# Meta keys _make_search_meta writes ONLY when the caller turned the feature
# on, so that files written before the feature existed keep matching. That
# one-sidedness is why they need the extra check in _load_cache_with_meta: a
# caller who asks for none of them would otherwise be served a file written by
# a caller who asked for one.
_OPT_IN_META_KEYS = (
    'custom_models',
    'training_view_id',
    'training_view_ids',
    'tune',
    'tune_n_iter',
    'tune_knn_k',
    'struct_pairs_id',
    # Added 2026-09-03. Same one-sidedness, same consequence, and none of these
    # is in the search pickle's FILENAME either — so a run that caps augmentation
    # columns per source, or prunes on a schedule, or overrides a model's
    # pruning, wrote its result where a run doing none of those then read it.
    'aug_per_source_budget',
    'pruning_checkpoints',
    'pruning_tail_drop',
    'pruning_min_configs',
    'pruning_vote_folds',
    'pruning_axis_vote_rules',
    'pruning_strategy_top_n',
    'model_pruning_overrides',
    'pruning_final_strategy_threshold',
    # Added 2026-12-16, same one-sidedness and same consequence. _make_search_meta
    # emits these two only when the input is not vector, so every search pickle
    # written before per-series and per-time-step input existed keeps matching a
    # vector caller. Without them in this tuple the reverse direction leaks: a
    # stored per-series search would be served to a later vector caller, whose
    # expected meta omits the key and so never compares it.
    'input_kind',
    'tabular_transformation',
)


def _load_cache_with_meta(
    path: Path,
    expected_meta: Dict[str, Any],
    # rep_hashes/aug_hashes/rep_hash excluded: neural/transformer reps
    # (ESM/prot_t5/geneformer/DNA-LMs/chembert etc.) are NOT bit-reproducible
    # across CPU thread counts / GPU / library versions, so their value-hash drifts
    # run-to-run and wrongly rejects valid caches (infinite-recompute churn on
    # molecular jobs). The SEARCH meta uses the plural rep_hashes/aug_hashes; the
    # per-(rep,model) BASELINE meta uses the singular rep_hash — all three are the
    # same non-reproducible content hash, so all three are ignored here or the
    # baseline layer would keep churning even after the search layer stopped. Cache
    # identity stays fully guarded by rep_names + rep_shape(s) + n_samples + seed +
    # labels_hash + groups_hash + budgets + tier + strategy + model/metric/fold
    # config (see _make_search_meta / _make_baseline_meta). A genuine rep change that
    # alters dimensionality is still caught by rep_shape(s); a target change is still
    # caught by labels_hash + n_samples.
    ignore_keys: Tuple[str, ...] = (
        'code_timestamp', 'rep_hashes', 'aug_hashes', 'rep_hash',
        'subset_hashes'),  # neural-rep value hash is not reproducible
    *,
    kind: str = 'search',
    verbose: bool = False,
) -> Optional[Any]:
    """Load a cache wrapper and validate its _cache_meta against expected.

    Returns payload on success, None on any failure (missing file,
    unpickle error, missing header, metadata mismatch). Failure is
    never fatal — caller should recompute and rewrite.

    Increments _CACHE_STATS[f'{kind}_hit' | f'{kind}_miss' | f'{kind}_stale']
    depending on outcome:
    - hit: file exists and meta matches.
    - miss: file doesn't exist.
    - stale: file exists but meta mismatches (or is corrupt).

    When verbose=True and a stale file is found, prints the first key that
    drifted — helps diagnose silent drift before it causes a wrong-answer.
    """
    # Diagnostic: KIRBY_CACHE_VERBOSE=1 forces the drift/miss reason to print on
    # EVERY load path (the main search load hardcodes verbose=False), so a single
    # run names the exact meta field that's rejecting a supposedly-DONE cache.
    if os.environ.get('KIRBY_CACHE_VERBOSE'):
        verbose = True
    if not path.exists():
        _CACHE_STATS[f'{kind}_miss'] = _CACHE_STATS.get(f'{kind}_miss', 0) + 1
        return None
    try:
        wrapper = pickle.loads(path.read_bytes())
    except Exception:
        _CACHE_STATS[f'{kind}_stale'] = _CACHE_STATS.get(f'{kind}_stale', 0) + 1
        if verbose:
            print(f"  Cache {path.name}: unpickle failed — will recompute.")
        return None
    if not isinstance(wrapper, dict):
        _CACHE_STATS[f'{kind}_stale'] = _CACHE_STATS.get(f'{kind}_stale', 0) + 1
        if verbose:
            print(f"  Cache {path.name}: not a dict wrapper — will recompute.")
        return None
    if '_cache_meta' not in wrapper or 'payload' not in wrapper:
        _CACHE_STATS[f'{kind}_stale'] = _CACHE_STATS.get(f'{kind}_stale', 0) + 1
        if verbose:
            print(f"  Cache {path.name}: missing envelope — will recompute.")
        return None
    stored = wrapper.get('_cache_meta') or {}
    for k, v in expected_meta.items():
        if k in ignore_keys:
            continue
        if k not in stored or stored[k] != v:
            _CACHE_STATS[f'{kind}_stale'] = _CACHE_STATS.get(f'{kind}_stale', 0) + 1
            if verbose:
                print(f"  Cache {path.name}: meta drift on '{k}' "
                      f"(stored={stored.get(k)!r}, expected={v!r}) "
                      f"— will recompute.")
            return None
    # The loop above only checks keys the CALLER expects, and the opt-in keys
    # below are written only when their feature is on. So a plain run, whose
    # expected meta has none of them, matched a file a tuned run had written
    # and was served the tuned result. `tune` and `tune_knn_k` are not in the
    # FILENAME either, so both arms of a tuned-vs-untuned comparison land on
    # one path — the untuned arm silently read the tuned arm's answer. Reject
    # a stored opt-in the caller did not ask for. Files written before any of
    # these existed carry none of them and still match.
    for k in _OPT_IN_META_KEYS:
        if k in stored and k not in expected_meta:
            _CACHE_STATS[f'{kind}_stale'] = _CACHE_STATS.get(f'{kind}_stale', 0) + 1
            if verbose:
                print(f"  Cache {path.name}: stored opt-in '{k}'="
                      f"{stored.get(k)!r} was not requested — will recompute.")
            return None
    _CACHE_STATS[f'{kind}_hit'] = _CACHE_STATS.get(f'{kind}_hit', 0) + 1
    return wrapper['payload']


def _save_cache_with_meta(path: Path, meta: Dict[str, Any],
                          payload: Any) -> bool:
    return _atomic_write_pickle(path, {'_cache_meta': meta, 'payload': payload})


def _hash_bytes(b: bytes) -> int:
    return int.from_bytes(hashlib.sha1(b).digest()[:8], 'big', signed=False)


def _canonical_bytes(arr) -> bytes:
    """Reproducible bytes of a label/group array for content hashing.

    np.ascontiguousarray(x).tobytes() on an object/string-dtype array
    serialises Python object *pointers* (different in every process), so an
    "identical" string-group array hashes differently every run -> the cache
    self-drifts on groups_hash/labels_hash and cold-rebuilds forever. For
    object/string dtypes we factorize to canonical int codes (by sorted-unique
    value) first, which is process- and machine-stable.

    Numeric arrays pass through UNCHANGED (same bytes as the old
    np.ascontiguousarray(x).tobytes()), so existing integer-group/-label caches
    keep their exact hash and are NOT forced to rebuild.
    """
    from kirby.noise_spec import TrainingNoise
    if isinstance(arr, TrainingNoise):
        # A per-fold noise source has no single column to hash; its identity is
        # the clean labels, the groups and the noise condition.
        return arr.identity_bytes()
    a = np.asarray(arr).ravel()
    if a.dtype == object or a.dtype.kind in ('U', 'S'):
        _, inv = np.unique(a, return_inverse=True)
        a = inv.astype(np.int64)
    return np.ascontiguousarray(a).tobytes()


def _noisy_held_out(train_labels, rows, train_idx):
    """Noisy labels for held-out `rows`, for runs that score on noisy labels.

    A TrainingNoise draws them as the paper draws validation labels: same
    condition and amount as the training labels, amount and censoring limit from
    `train_idx`, separate seed. A caller-supplied column is read as it stands.
    """
    if isinstance(train_labels, TrainingNoise):
        return train_labels.held_out(rows, train_idx)
    return np.asarray(train_labels).ravel()[rows]


def _hash_array(arr: np.ndarray) -> int:
    """Content hash of a numpy array. SHA1 of tobytes + shape + dtype.

    A view that names its own content answers with
    `kirby_identity_bytes()` instead: a lazy per-time-step `WindowedView` holds
    the panel plus one entity and time step per sample, and
    `np.ascontiguousarray` on it would build every window it stands for --
    13.5 GiB on FI-2010, for a cache key. Its own bytes name the panel, the
    window rule, N, the dtype, the shape, each sample's entity and time step and
    which features the view holds, so two views whose windows hold the same
    numbers still hash alike.
    """
    own = getattr(arr, 'kirby_identity_bytes', None)
    if callable(own):
        h = hashlib.sha1()
        h.update(own())
        return int.from_bytes(h.digest()[:8], 'big', signed=False)
    h = hashlib.sha1()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return int.from_bytes(h.digest()[:8], 'big', signed=False)


def _hash_rep_dict(reps: Dict[str, np.ndarray]) -> Tuple[Tuple[str, int], ...]:
    """Sorted tuple of (rep_name, content_hash) for cache metadata."""
    return tuple(sorted((k, _hash_array(v)) for k, v in reps.items()))


def _fold_input_hash(reps: Dict[str, np.ndarray], labels, *extra) -> str:
    """Hex digest of exactly the arrays a per-fold score is computed from.

    Hashing the arrays themselves rather than naming the fold splitter, the
    seed and the fold count means a per-fold score can only be served back to
    a run whose rows and features really are the same ones.
    """
    b = repr(_hash_rep_dict(reps)).encode() + _canonical_bytes(labels)
    for e in extra:
        b += _canonical_bytes(e)
    return f'{_hash_bytes(b):016x}'


def _struct_pairs_hash(structural_pairs, row_index) -> Optional[str]:
    """Identity of the MCS pair set a structural score was measured against.

    The pair numbers index into a molecule list, so the same pairs against a
    different list are a different measurement. Returns None when no pairs were
    supplied, which is what every predictive run passes — so a meta that omits
    the key on that path keeps every existing cache file matching.
    """
    if structural_pairs is None or row_index is None:
        return None
    try:
        return _hash_bytes(
            np.ascontiguousarray(
                np.asarray(structural_pairs['I'], dtype=np.int64)).tobytes()
            + np.ascontiguousarray(
                np.asarray(structural_pairs['J'], dtype=np.int64)).tobytes()
            + np.ascontiguousarray(
                np.asarray(row_index, dtype=np.int64)).tobytes())
    except Exception:
        return 'unhashable'


# ── The refusal switch: KIRBY_NO_COLD_SEARCH ────────────────────────────────
# Owner's decision 2026-09-14.
#
# THE PROBLEM IT SOLVES. An experiment that asks for a search nothing
# precomputed does not fail. It builds the whole thing itself, inside its own
# wall -- a full grid is 8,160 configurations over five folds on a ten-
# representation pool -- and the only sign is that the job takes days. Every
# experiment on the same dataset behind it then waits.
#
# WHAT IT DOES. When the variable is set and the search is one the PRECOMPUTE
# owns, find_best_hybrid counts the configurations already in the result
# database against the configurations this call will evaluate. Below the
# threshold it raises, naming the precompute command that would fill it, before
# a single model is fitted.
#
# WHAT IT DELIBERATELY DOES NOT TOUCH. Only the four tiers the precompute
# writes: 'general' and 'general_distance', each optionally with the objective
# suffix. Everything else builds its own search ON PURPOSE and must keep
# working --
#   - a label-noise run, whose tier carries the noise spec (the labels differ,
#     so no precomputed row could apply);
#   - a tuned run, which is a different estimator;
#   - an experiment-local tier (c06_variant, c15c_fast, c16_fast, general_ft);
#   - any call with cache=False.
#
# SETTING IT. KIRBY_NO_COLD_SEARCH=1 uses the default threshold below. A float
# sets it: 0.9 refuses unless nine configurations in ten are already stored.
# A precomputed search sits at 1.0 and a missing one at 0.0, so the middle is
# wide and the exact value rarely matters.
_COLD_SEARCH_DEFAULT_THRESHOLD = 0.5

# Tiers tests/precompute_hybrids.py writes. Anything else is an experiment
# building its own search and is never refused.
_PRECOMPUTE_TIER_ROOTS = ('general', 'general_distance')


def _is_precompute_tier(tier: Optional[str]) -> bool:
    if not tier:
        return False
    root = tier.split('__obj-')[0]
    return root in _PRECOMPUTE_TIER_ROOTS


# ONE map from a downstream model to the internal evaluator that matches it.
# `_evaluators_for_model` inside _run_search and `_expected_config_count` below
# both read it, so the expected configuration count cannot drift from the
# configurations the search runs. Before 2026-12-16 the count appended the model
# name unconditionally while the search looked it up in a map of 14 names, so
# every model missing from the map made the count one too high.
#
# A name missing from this map gets NO matched evaluator, in silence: the .get
# returns None, the `if` falls through, and the model is scored by the explicit
# evaluators alone -- or by ['rf'] alone when that list is empty.
_MATCH_MAP: Dict[str, str] = {
    'rf': 'rf', 'lightgbm': 'lightgbm', 'xgboost': 'xgboost',
    'mlp': 'mlp', 'svm': 'svm', 'gp': 'gp',
    'knn': 'knn', 'catboost': 'catboost', 'dnn': 'dnn', 'cnn': 'cnn',
    'bnn': 'bnn', 'ngboost': 'ngboost',
    'dnn_small': 'dnn_small', 'dnn_wide': 'dnn_wide',
}


def _matched_evaluator_name(model_name) -> Optional[str]:
    """The internal evaluator that matches one downstream model, or None.

    The four per-series and per-time-step placeholder models are added from
    `kirby.models.ts_defaults.MATCH_MAP_ADDITIONS`, which keys each of their
    names to itself, because "the same pair is the downstream models and the
    internal evaluators". Taking the names from there and not from a second
    hand-written list is what keeps all four present: this map held 'quant',
    'fcn' and 'lstm' and not 'lightgbm_per_time_step', so the one per-time-step
    tree model was scored by no matched evaluator.
    """
    matched = _MATCH_MAP.get(model_name)
    if matched is None:
        try:
            matched = _ts_models().MATCH_MAP_ADDITIONS.get(model_name)
        except Exception:
            matched = None
    return matched


def _expected_config_count(base_reps, models, evaluators, allocation_methods,
                           importance_methods, budgets, rep_counts) -> int:
    """Configurations this grid will evaluate.

    Mirrors the nested loops in _run_search. `match` is not an evaluator: it
    adds each model's own evaluator when that is not already in the list, so
    the (model, evaluator) term is a SUM over models, not a product. A
    representation count at or above the pool size collapses onto the whole
    pool and files once.
    """
    n_pool = len(base_reps or {})
    explicit = [e for e in (evaluators or ['rf']) if e != 'match']
    use_matched = 'match' in (evaluators or [])
    pairs = 0
    for m in (models or {}):
        evs = list(explicit)
        if use_matched:
            # The same rule _run_search applies, read from the same map: a
            # model with no matched evaluator adds nothing.
            matched = _matched_evaluator_name(m)
            if matched is not None and matched not in evs:
                evs.append(matched)
        pairs += max(1, len(evs))
    counts = {None if (c is None or (n_pool and c >= n_pool)) else c
              for c in (rep_counts or [None])}
    return (max(1, len(allocation_methods or [1]))
            * max(1, len(importance_methods or [1]))
            * max(1, len(budgets or [1]))
            * max(1, len(counts))
            * max(1, pairs))


def _refuse_cold_search(*, tier, objective, dataset_name, result_db_identity,
                        result_db_dataset, result_db_cache_dir,
                        base_reps, models, evaluators, allocation_methods,
                        importance_methods, budgets, rep_counts,
                        tune, augmentation_strategy, verbose=False):
    """Raise when KIRBY_NO_COLD_SEARCH is set and nothing precomputed this."""
    raw = os.environ.get('KIRBY_NO_COLD_SEARCH')
    if not raw:
        return
    try:
        threshold = (_COLD_SEARCH_DEFAULT_THRESHOLD if raw.strip() in ('1', 'true', 'TRUE', 'yes')
                     else float(raw))
    except ValueError:
        threshold = _COLD_SEARCH_DEFAULT_THRESHOLD
    if not _is_precompute_tier(tier):
        return
    if result_db_identity is None or result_db_dataset is None:
        return
    # NOTE a tuned run is NOT exempt. It was until 2026-09-16, on the reasoning
    # that a tuned run is a different estimator and nothing precomputes it --
    # true until precompute_hybrids.py gained --tune the same day. Now the
    # tuned arm HAS a precompute, so a tuned experiment run with no tuned
    # precompute behind it is exactly the case this exists to catch: it would
    # build the whole tuned search live, at about 42x the fits of the untuned
    # one. The row count below is taken for THIS identity, whose `tune` column
    # already carries the token, so a tuned run with its tuned precompute in
    # place passes and one without it is refused.

    want = _expected_config_count(base_reps, models, evaluators,
                                  allocation_methods, importance_methods,
                                  budgets, rep_counts)
    from .result_cache import StaleResultDB as _StaleDB
    try:
        from .result_cache import ResultCache as _RC
        with _RC(result_db_dataset, cache_dir=result_db_cache_dir) as _rc:
            # Count only the rows written with THIS augmentation setting.
            # aug_strategy is a per-row CONFIG column (result_cache.CONFIG_COLS),
            # not part of the identity, so fetch_rows returns every strategy's
            # rows together. Until 2026-09-27 they were all counted: caco2's
            # 8,544 rows without augmentation passed an uncapped search for
            # which 0 rows existed ("105% stored"), and the job then ran the
            # whole uncapped search inside its 12 h wall.
            from .result_cache import canon as _canon
            _want_aug = _canon(augmentation_strategy or 'none')
            have = sum(1 for _r in _rc.fetch_rows(result_db_identity)
                       if _canon(_r.get('aug_strategy') or 'none') == _want_aug)
    except _StaleDB:
        # NOT swallowed. This guard exists to stop a run that would search from
        # nothing, and a store it cannot open is exactly that case: returning
        # here lets the cold search it was built to refuse proceed unguarded.
        raise
    except Exception:
        return  # never let the guard itself break a run

    frac = (have / want) if want else 1.0
    if frac >= threshold:
        if verbose:
            print(f"[KIRBY_NO_COLD_SEARCH] {have}/{want} configurations already "
                  f"stored ({frac:.0%}) — proceeding.")
        return

    # A SMALL SEARCH IS RUN HERE, NOT REFUSED (owner, 2026-10-02: "there
    # should be instances where the experiments trigger a find_best_hybrid if
    # the precompute didn't do it and if the search is sufficiently small").
    # Small = at most KIRBY_COLD_SEARCH_MAX_CONFIGS configurations still to
    # score, default 500. Measured medians run 0.6 to 115 s a configuration
    # (precompute_coverage, 2026-10-01), so 500 is about 5 min to 16 h, inside
    # a 48 h wall. Every row it scores is written to the same result database
    # the precompute uses, so the next reader finds it stored.
    _left = max(int(want) - int(have), 0)
    try:
        _max_left = int(os.environ.get('KIRBY_COLD_SEARCH_MAX_CONFIGS', '500'))
    except ValueError:
        _max_left = 500
    if _left <= _max_left:
        print(f"[KIRBY_NO_COLD_SEARCH] {dataset_name} {tier} "
              f"objective={objective or OBJECTIVE_PREDICTIVE} "
              f"augmentation={augmentation_strategy}: {have} of {want} "
              f"configurations stored; the {_left} left are at most "
              f"{_max_left}, so this search runs here.")
        return

    _cond = {'none': 'general_none', 'uncapped': 'general_uncapped',
             'capped': 'general_capped'}.get(augmentation_strategy, 'general_none')
    if str(tier).startswith('general_distance'):
        _cond = ('general_distance_uncapped'
                 if augmentation_strategy == 'uncapped' else 'general_distance_none')
    _obj_flag = ('' if (objective or OBJECTIVE_PREDICTIVE) == OBJECTIVE_PREDICTIVE
                 else f' --objectives {objective}')
    _dist_flag = ' --distance' if str(tier).startswith('general_distance') else ''
    _tune_flag = ' --tune' if tune else ''
    raise RuntimeError(
        f"KIRBY_NO_COLD_SEARCH: refusing to build this search from scratch.\n"
        f"  dataset      {dataset_name}\n"
        f"  tier         {tier}\n"
        f"  objective    {objective or OBJECTIVE_PREDICTIVE}\n"
        f"  augmentation {augmentation_strategy}\n"
        f"  tuning       {'ON — these are the tuned rows' if tune else 'off'}\n"
        f"  stored       {have} configurations of the {want} this call would "
        f"evaluate ({frac:.0%}, threshold {threshold:.0%})\n"
        f"\n"
        f"  This tier is one the precompute writes, so a near-empty result "
        f"database means the precompute has not run for it -- and building it "
        f"here costs {want} configurations x 5 folds inside this job's wall.\n"
        f"\n"
        f"  Fill it first:\n"
        f"      python -u tests/precompute_hybrids.py {dataset_name} "
        f"--condition {_cond} --speed full{_dist_flag}{_obj_flag}{_tune_flag}\n"
        f"  Then check it:\n"
        f"      python tests/precompute_coverage.py {dataset_name}\n"
        f"\n"
        f"  {want - have} configurations are left, more than the "
        f"{os.environ.get('KIRBY_COLD_SEARCH_MAX_CONFIGS', '500')} a run builds "
        f"itself (KIRBY_COLD_SEARCH_MAX_CONFIGS).\n"
        f"  Unset KIRBY_NO_COLD_SEARCH to build it here anyway.")


def _make_search_meta(
    dataset_name: str, tier: str, aug_strategy: str,
    base_reps: Dict[str, np.ndarray], labels: np.ndarray,
    groups: Optional[np.ndarray], model_names: Optional[List[str]],
    metric_name: str, task_type: str, n_folds: int, seed: int,
    budgets: List[int],
    augmentations: Optional[Dict[str, np.ndarray]] = None,
    augmentation_strategy: str = 'uncapped',
    internal_evaluators: Optional[List[str]] = None,
    allocation_methods: Optional[List[str]] = None,
    importance_methods: Optional[List[str]] = None,
    rep_counts: Optional[List[Optional[int]]] = None,
    adaptive_pruning: float = 0.15,
    augmentation_threshold: Optional[float] = None,
    augmentation_budget: int = 20,
    aug_per_source_budget: Optional[int] = None,
    forced_augmentations: Optional[List[str]] = None,
    # Behaviour-affecting params. Any change in any of these produces a different
    # search; they must be in the cache key or two non-equivalent runs collide on
    # the same file.
    candidate_ranking: str = 'residual_correlation',
    greedy_tolerance: float = 0.0,
    augmentation_margin: float = 0.0,
    augmentation_fraction: Optional[float] = None,
    two_phase: bool = False,
    refinement_top_n: int = 5,
    refinement_step_sizes: Optional[List[int]] = None,
    test_rep_subsets: bool = False,
    dimension_tiers: Optional[List[int]] = None,
    weight_method: Optional[str] = None,
    step_size: int = 5,
    secondary_metrics: Optional[List[str]] = None,
    # Explicit identifiers for objects that can't be hashed (cv_splitter,
    # rep_factories). Caller-supplied — see find_best_hybrid docstring.
    cv_splitter_id: Optional[str] = None,
    rep_factories_id: Optional[str] = None,
    # Multi-stage adaptive pruning (Phase 2). Schedule fields are added to
    # the cache meta only when non-default, so legacy callers (no schedule)
    # produce byte-identical cache keys to pre-Phase-2 runs.
    pruning_schedule: Optional[Dict[str, Any]] = None,
    # Per-model schedule overrides (Phase 3). Same compatibility rule:
    # absent / empty dict = no contribution to cache key.
    model_pruning_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    # Hyperparameter tuning. A tuned run and an untuned run are DIFFERENT
    # searches (different estimators) and must not share a cache file. Emitted
    # only when tuning is on, so every pre-existing untuned cache file still
    # matches (_load_cache_with_meta iterates the EXPECTED meta).
    tune: bool = False,
    tune_n_iter: int = 20,
    # Whether the tuned n_neighbors was kept instead of being forced to 5.
    # Two runs that differ only here fit DIFFERENT KNN estimators, so they are
    # different searches. Emitted only when on, same rule as `tune`.
    tune_knn_k: bool = False,
    # Batch mode (see _find_best_hybrid_inner). Emitted only when on.
    batch_mode: bool = False,
    # Identity of the MCS pair set the search recorded structural fidelity
    # against, or None when it recorded none. Emitted only when set, so every
    # pre-existing cache file still matches (_load_cache_with_meta iterates the
    # EXPECTED meta). A search WITH pairs stores an extra 'struct_fidelity' per
    # fold, so it must not be served a cached search that stored none.
    struct_pairs_id: Optional[str] = None,
    # What the search SELECTED on. It reached the search pickle's filename by
    # riding on `tier`, a free-text string that already carries four unrelated
    # things, and it was in no meta at all — so a mismatch that should be a
    # loud miss was a silent hit. Recorded here since 2026-09-10
    # (FRAMEWORK_FINALIZATION.md 4). Written unconditionally: every stored
    # search was already invalidated by the 2026-09-04 metric change.
    objective: Optional[str] = None,
    # The kind of input the search ran on, and whether it ran through the
    # transformation into vectors. Emitted ONLY when the input is not vector
    # (and the flag only when it is on), so a vector caller's meta dict stays
    # byte-identical to what every stored searches/*.pkl was written with.
    # Both names are in _OPT_IN_META_KEYS, which is what stops the reverse
    # leak. The number of time steps is already carried by 'rep_shapes'.
    input_kind: str = INPUT_KIND_VECTOR,
    tabular_transformation: bool = False,
) -> Dict[str, Any]:
    meta_extra: Dict[str, Any] = {}
    training_ids = _training_view_ids(base_reps)
    if training_ids:
        meta_extra['training_view_ids'] = training_ids
    if input_kind != INPUT_KIND_VECTOR:
        meta_extra['input_kind'] = input_kind
        if tabular_transformation:
            meta_extra['tabular_transformation'] = True
    if struct_pairs_id:
        meta_extra['struct_pairs_id'] = struct_pairs_id
    if tune:
        meta_extra['tune'] = True
        meta_extra['tune_n_iter'] = int(tune_n_iter)
    if tune_knn_k:
        meta_extra['tune_knn_k'] = True
    if pruning_schedule is not None:
        ckpts = tuple(sorted(int(b) for b in pruning_schedule.get('checkpoints', [])))
        td = float(pruning_schedule.get('tail_drop_per_checkpoint', 0.0))
        mc = int(pruning_schedule.get('min_configs_per_model', 1))
        stn = int(pruning_schedule.get('strategy_top_n', 3))
        # EVERY pruning field goes in the key, unconditionally. They used to be
        # emitted only when they differed from the then-current defaults (0.15,
        # top-3, no checkpoints), so the moment a default moved, a run at the new
        # default wrote no field and matched a cached file produced under the old
        # one — two different searches sharing a result. The defaults changed on
        # 2026-09-16 and 2026-09-17, so this is no longer a hypothetical.
        # Writing them always invalidates every search pickle predating today,
        # which is correct: the pruning those files ran under is not this one.
        fst = pruning_schedule.get('final_strategy_threshold', 0.0)
        meta_extra['pruning_final_strategy_threshold'] = (
            float(fst) if fst is not None else 0.0)
        meta_extra['pruning_strategy_top_n'] = stn
        meta_extra['pruning_checkpoints'] = ckpts
        meta_extra['pruning_tail_drop'] = td
        meta_extra['pruning_min_configs'] = mc
        # The two settled 2026-09-16/17. Which folds the vote reads, and which
        # axes it acts on, change what a search returns as surely as the
        # threshold does.
        meta_extra['pruning_vote_folds'] = int(
            pruning_schedule.get('vote_folds', 1))
        _avr = pruning_schedule.get('axis_vote_rules') or {}
        meta_extra['pruning_axis_vote_rules'] = tuple(
            (ax, int(r.get('top_n', 1)), float(r.get('threshold', 0.0)))
            for ax, r in sorted(_avr.items()))
    if model_pruning_overrides:
        # Canonicalize: sort by model name; freeze each override into a
        # tuple of sorted (k, v) pairs so the meta is hashable + stable.
        canonical = []
        for mname in sorted(model_pruning_overrides.keys()):
            ov = model_pruning_overrides[mname]
            ov_items = []
            for k in sorted(ov.keys()):
                v = ov[k]
                if isinstance(v, list):
                    v = tuple(sorted(v) if k == 'checkpoints' else v)
                ov_items.append((k, v))
            canonical.append((mname, tuple(ov_items)))
        if canonical:
            meta_extra['model_pruning_overrides'] = tuple(canonical)
    return {
        'kind': 'search',
        'dataset_name': dataset_name,
        'objective': _objective_cache_token(objective) or OBJECTIVE_PREDICTIVE,
        'tier': tier,
        'aug_strategy': aug_strategy,
        'n_samples': int(len(labels)),
        'rep_names': tuple(sorted(base_reps.keys())),
        'rep_shapes': tuple(sorted(
            (k, tuple(v.shape)) for k, v in base_reps.items())),
        'rep_hashes': _hash_rep_dict(base_reps),
        'model_names': tuple(sorted(model_names)) if model_names else None,
        'metric_name': metric_name,
        'task_type': task_type,
        'n_folds': n_folds,
        'seed': seed,
        'budgets': tuple(budgets),
        'labels_hash': _hash_bytes(_canonical_bytes(labels)),
        'groups_hash': (_hash_bytes(_canonical_bytes(groups))
                        if groups is not None else None),
        'aug_names': tuple(sorted(augmentations.keys())) if augmentations else (),
        'aug_hashes': (_hash_rep_dict(augmentations) if augmentations else ()),
        'augmentation_strategy': augmentation_strategy,
        **({'forced_augmentations': tuple(forced_augmentations)} if forced_augmentations else {}),
        'internal_evaluators': (tuple(sorted(internal_evaluators))
                                if internal_evaluators else None),
        'allocation_methods': (tuple(sorted(allocation_methods))
                               if allocation_methods else None),
        'importance_methods': (tuple(sorted(importance_methods))
                               if importance_methods else None),
        # The representation-count axis. A search over [3, None] is a different
        # search from one over [2, 3, 5, None]; without this in the key the
        # second would be handed the first's file. None sorts as -1 so the
        # tuple is orderable.
        'rep_counts': (tuple(sorted((-1 if v is None else int(v))
                                    for v in rep_counts))
                       if rep_counts else None),
        'adaptive_pruning': float(adaptive_pruning),
        **({'batch_mode': True} if batch_mode else {}),
        'augmentation_threshold': (float(augmentation_threshold)
                                   if augmentation_threshold is not None else None),
        'augmentation_budget': int(augmentation_budget),
        # Emitted only when set. _load_cache_with_meta iterates the EXPECTED
        # meta, so omitting the key leaves every pre-existing search cache file
        # matching. Emitting it unconditionally would cold-rebuild all of them.
        **({'aug_per_source_budget': _canon_per_source_budget(aug_per_source_budget)}
           if _canon_per_source_budget(aug_per_source_budget) else {}),
        'candidate_ranking': candidate_ranking,
        'greedy_tolerance': float(greedy_tolerance),
        'augmentation_margin': float(augmentation_margin),
        'augmentation_fraction': (float(augmentation_fraction)
                                  if augmentation_fraction is not None else None),
        'two_phase': bool(two_phase),
        'refinement_top_n': int(refinement_top_n),
        'refinement_step_sizes': (tuple(refinement_step_sizes)
                                  if refinement_step_sizes else None),
        'test_rep_subsets': bool(test_rep_subsets),
        'dimension_tiers': (tuple(dimension_tiers)
                            if dimension_tiers else None),
        'weight_method': weight_method,
        'step_size': int(step_size),
        'secondary_metrics': (tuple(sorted(secondary_metrics))
                              if secondary_metrics else None),
        'cv_splitter_id': cv_splitter_id,
        'rep_factories_id': rep_factories_id,
        'code_timestamp': time.time(),
        **meta_extra,
    }


def _make_baseline_meta(
    dataset_name: str, rep_name: str, rep_shape: tuple,
    model_name: str, metric_name: str, n_folds: int, seed: int,
    labels: np.ndarray, groups: Optional[np.ndarray],
    secondary_names: Optional[Tuple[str, ...]] = None,
    # What this baseline MEASURES: a model CV score under 'predictive', a
    # nearest-neighbour activity correlation under 'similarity', an MCS
    # correlation under 'struct_fid'. It reached the FILENAME only
    # (_baseline_cache_path), so a mismatch that should be a loud miss was a
    # silent hit whenever the filename happened to agree. In the meta since
    # 2026-09-10 (FRAMEWORK_FINALIZATION.md 4). Written unconditionally, which
    # invalidates every baseline file written before that date: the check walks
    # the EXPECTED meta, and a stored meta that lacks the key is a stale miss.
    # ~/.cache/kirby/baselines held 3,942 such files on 2026-09-10 and they all
    # recompute -- one model fit each, per representation per fold.
    objective: Optional[str] = None,
) -> Dict[str, Any]:
    meta = {
        'kind': 'baseline',
        'dataset_name': dataset_name,
        'objective': _objective_cache_token(objective) or OBJECTIVE_PREDICTIVE,
        'rep_name': rep_name,
        'rep_shape': tuple(rep_shape),
        'rep_hash': None,  # set by caller with _hash_array(X)
        'model_name': model_name,
        'metric_name': metric_name,
        'n_folds': n_folds,
        'seed': seed,
        'n_samples': int(len(labels)),
        'labels_hash': _hash_bytes(_canonical_bytes(labels)),
        'groups_hash': (_hash_bytes(_canonical_bytes(groups))
                        if groups is not None else None),
        # Bump when _evaluate_single's filter policy changes so old
        # unfiltered baseline scores don't get served stale.
        'hd_filter_version': HIGH_DIM_FILTER_VERSION,
        'hd_filter_threshold': HIGH_DIM_FILTER_THRESHOLD,
        'code_timestamp': time.time(),
    }
    # Only added when present. _load_cache_with_meta iterates over the EXPECTED
    # meta, so an absent key leaves pre-existing no-secondary files matching.
    if secondary_names:
        meta['secondary_names'] = tuple(secondary_names)
    return meta


def _make_folds_meta(
    dataset_name: str, n_folds: int, seed: int,
    n_samples: int, groups: Optional[np.ndarray],
    cv_splitter_id: Optional[str] = None,
    labels: Optional[np.ndarray] = None,
    task_type: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        'kind': 'folds',
        'dataset_name': dataset_name,
        'n_folds': n_folds,
        'seed': seed,
        'n_samples': n_samples,
        'groups_hash': (_hash_bytes(_canonical_bytes(groups))
                        if groups is not None else None),
        # Distinguishes default KFold/GroupKFold from custom splitters so a
        # different splitter never silently serves cached splits.
        'cv_splitter_id': cv_splitter_id,
        # task_type picks the splitter (StratifiedGroupKFold for classification,
        # GroupKFold otherwise) and StratifiedGroupKFold's splits depend on the
        # LABELS. Without both in the key, the same dataset/n_folds/seed/groups
        # would serve cached splits computed for a different label vector or a
        # different splitter.
        'task_type': task_type,
        'labels_hash': (_hash_bytes(_canonical_bytes(labels))
                        if labels is not None else None),
        'code_timestamp': time.time(),
    }


def _hybrid_eval_cache_path(dataset_name: str, subset_hash: str,
                            alloc: str, imp: str, evaluator: str,
                            budget: int, fold_idx: int, n_folds: int,
                            seed: int, model_name: str,
                            aug_strategy: str = 'none',
                            aug_names: Tuple[str, ...] = (),
                            aug_per_source_budget: Optional[int] = None,
                            forced_augmentations: Optional[List[str]] = None,
                            noise_id: Optional[str] = None,
                            objective: Optional[str] = None,
                            tune: bool = False,
                            tune_n_iter: int = 20) -> Path:
    """Per-(rep_subset, config, fold, model) hybrid-eval cache path.

    Layout: hybrid_evals/{dataset}/{...}.pkl so one subdir per dataset
    stays under ~5k-10k files for a typical precompute
    (budgets x allocs x imps x evals x folds × models with adaptive
    pruning). Flat-dir alternative would put ~130k files in one
    directory.

    subset_hash = short hex hash of the sorted rep names the allocation
    picked. For top_k allocations this is predictable from baselines
    before calling create_hybrid, so cache can be probed pre-compute.

    Augmentation pool disambiguation: the base filename does NOT encode
    aug_names, so two runs sharing a base subset + strategy but using DIFFERENT
    augmentation pools map to one path. The meta check rejects the mismatch (so
    answers are always correct) but each run evicts the other and nothing is
    ever reused. That only happens when one process sweeps several pools over
    one base — i.e. c21's per-condition pools. A normal precompute fixes one
    pool per dataset, so it never collides.

    The aug-name suffix is therefore emitted ONLY when aug_per_source_budget is
    set, which is exactly the sweeping caller. Emitting it unconditionally would
    rename — and so orphan — every existing augmented entry in the precompute.
    """
    a = _sanitize_filename_part(alloc)
    i = _sanitize_filename_part(imp)
    e = _sanitize_filename_part(evaluator)
    ags = _sanitize_filename_part(aug_strategy)
    m = _sanitize_filename_part(model_name)
    aug_sfx = ''
    _psb = _canon_per_source_budget(aug_per_source_budget)
    if _psb and aug_names:
        _h = hashlib.sha1(
            ('|'.join(sorted(aug_names)) + '#' + repr(_psb)).encode()
        ).hexdigest()[:12]
        aug_sfx = f'__ps{_h}'
    # Same reasoning as _baseline_cache_path: with train-only label noise the global
    # labels array is unchanged, so the meta's labels_hash cannot tell a noisy run
    # from a clean one. The noise id must be in the FILENAME or the two conditions
    # share a file and evict each other forever. Omitted when absent, so every
    # existing clean entry keeps its path.
    nz = f'__{_sanitize_filename_part(noise_id)}' if noise_id else ''
    # objective namespaces the hybrid-eval file for the same reason as noise_id
    # (see above): a similarity/geometry search evaluates a different quantity
    # than a predictive one for the same subset+config+fold. Predictive omits the
    # suffix, so existing entries keep their path.
    _ob_tok = _objective_cache_token(objective)
    ob = (f'__obj-{_sanitize_filename_part(_ob_tok)}'
          if _ob_tok and _ob_tok != OBJECTIVE_PREDICTIVE else '')
    # Tuning namespaces this file for the same reason noise_id and objective do:
    # a tuned fit on the identical subset+config+fold is a different estimator,
    # and nothing else in the name or meta distinguishes it. Omitted when off,
    # so existing entries keep their path.
    tn = f'__tuned{int(tune_n_iter)}' if tune else ''
    # The distance coefficient namespaces this file for the same reason as the
    # three suffixes above, and for the same reason it namespaces the baseline
    # path. A hybrid evaluated under a geometry objective is scored through a
    # distance; nothing else here records which one. Omitted for the default so
    # existing entries keep their path. See _baseline_cache_path for the
    # incident this prevents.
    try:
        from kirby.similarity.distance_config import (
            get_distance_metric, DEFAULT_DISTANCE_METRIC)
        _dm = get_distance_metric()
    except Exception:
        _dm, DEFAULT_DISTANCE_METRIC = None, None
    dm = (f'__dist-{_sanitize_filename_part(_dm)}'
          if _dm and _dm != DEFAULT_DISTANCE_METRIC else '')
    fname = (f'{subset_hash}__{a}__{i}__{e}__b{budget}__'
             f'f{fold_idx}of{n_folds}_{seed}__{m}__{ags}{aug_sfx}{nz}{ob}{tn}{dm}.pkl')
    return _cache_base() / 'hybrid_evals' / dataset_name / fname


def _ft_embeddings_cache_path(dataset_name: str, factory_id: str,
                              rep_name: str, fold_idx: int,
                              n_folds: int, seed: int) -> Path:
    """Per-(dataset, factory_id, rep, fold) FT embedding cache path.

    One file per fold × rep. Factory_id is caller-supplied and carries
    version information so a new factory invalidates the cache.
    """
    fid = _sanitize_filename_part(factory_id)
    return (_cache_base() / 'ft_embeddings' /
            f'{dataset_name}__{fid}__{rep_name}__'
            f'f{fold_idx}of{n_folds}_{seed}.pkl')


def _predict_top_k_subset(
    alloc: str,
    base_rep_names: List[str],
    fold_alloc_scores: Optional[Dict[str, float]],
    baselines: Optional[Dict[str, Dict[str, float]]],
    evaluator_for_baseline: str,
    lower_is_better: bool,
) -> Optional[List[str]]:
    """If `alloc` is a 'top_N' pattern, return the N rep names that the
    allocator will select. Returns None for any other allocation style,
    because non-top_k methods use all input reps with varying weights —
    the rep subset isn't predictable pre-compute and dedup doesn't apply.

    Score sources (in priority order):
      1. fold_alloc_scores: alloc_cache entries are already in
         "higher-is-better" form regardless of the underlying metric
         direction (the population loop in _run_search negates a
         lower-is-better metric). Sort descending. They are NOT shifted
         to be non-negative -- that shift was removed on 2026-09-10 and
         now happens once, in _sanitize_baseline_scores. Order is
         unaffected either way, which is all this function reads.
      2. baselines: raw per-rep per-model scores. For these,
         lower_is_better matters — we pick by direction.

    The prediction must match hybrid.allocate_performance_weighted's
    top_k scheme, which sorts baseline_scores descending (higher-is-
    better semantics on comparable scores).
    """
    if not alloc.startswith('top_'):
        return None
    try:
        k = int(alloc.split('_', 1)[1])
    except (ValueError, IndexError):
        return None
    if k <= 0 or k >= len(base_rep_names):
        return None

    used_alloc_scores = False
    scored: List[Tuple[str, float]] = []
    if fold_alloc_scores:
        for name in base_rep_names:
            v = fold_alloc_scores.get(name)
            if v is not None and np.isfinite(v):
                scored.append((name, float(v)))
        used_alloc_scores = len(scored) >= k

    if not used_alloc_scores and baselines:
        # Fallback: best-model-per-rep from the baseline dict.
        scored = []
        for name in base_rep_names:
            model_scores = baselines.get(name, {})
            vals = [v for mk, v in model_scores.items()
                    if mk not in _BASELINE_NON_SCORE_KEYS
                    and isinstance(v, (int, float)) and np.isfinite(v)]
            if vals:
                best = min(vals) if lower_is_better else max(vals)
                scored.append((name, float(best)))
    if len(scored) < k:
        return None  # not enough scored reps to predict

    if used_alloc_scores:
        # alloc_cache is higher-is-better: always sort descending
        scored.sort(key=lambda t: t[1], reverse=True)
    else:
        # baselines are raw: respect direction
        scored.sort(key=lambda t: t[1], reverse=not lower_is_better)
    return sorted(n for n, _ in scored[:k])


def _make_hybrid_eval_meta(
    dataset_name: str, subset_names: List[str], subset_hashes: Tuple[Tuple[str, int], ...],
    alloc: str, imp: str, evaluator: str, budget: int,
    fold_idx: int, n_folds: int, seed: int, model_name: str,
    train_idx: np.ndarray, val_idx: np.ndarray,
    labels_hash: int, aug_strategy: str,
    aug_names: Tuple[str, ...], aug_hashes: Tuple[Tuple[str, int], ...],
    step_size: int, candidate_ranking: str, greedy_tolerance: float,
    augmentation_margin: float,
    augmentation_fraction: Optional[float],
    augmentation_threshold: Optional[float], augmentation_budget: int,
    metric_name: str, task_type: str,
    aug_per_source_budget: Optional[int] = None,
    forced_augmentations: Optional[List[str]] = None,
    subset_widths: Optional[Dict[str, int]] = None,
    struct_pairs_id: Optional[str] = None,
    # What the stored per-fold score MEASURES. Same reason as the baseline
    # meta above: it reached the filename only. In the meta since 2026-09-10,
    # which likewise invalidates every hybrid_eval file written before that
    # date. Each one is one model fit on one fold.
    objective: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        'kind': 'hybrid_eval',
        'dataset_name': dataset_name,
        # Omitted when unset so stored evaluations keep their identity.
        **({'forced_augmentations': tuple(forced_augmentations)} if forced_augmentations else {}),
        'objective': _objective_cache_token(objective) or OBJECTIVE_PREDICTIVE,
        # Which MCS pair set (if any) the stored fold metrics were computed
        # against. A run with structural pairs stores an extra 'struct_fidelity'
        # metric per fold; a run without does not. Same key would serve one to
        # the other, so the pair set is part of the identity. None = no pairs.
        'struct_pairs_id': struct_pairs_id,
        'subset_names': tuple(sorted(subset_names)),
        'subset_hashes': subset_hashes,
        # Feature width per rep. subset_hashes is in ignore_keys (neural
        # embeddings are not bit-reproducible), so before this the meta carried
        # NO record of how wide each rep was — a width-reduced run and a
        # full-width run over the same rep names produced identical metadata and
        # each was served the other's answer. Widths are reproducible integers,
        # so they can be checked. Emitted only when supplied.
        **({'subset_widths': tuple(sorted((str(k), int(v))
                                          for k, v in subset_widths.items()))}
           if subset_widths else {}),
        'alloc': alloc,
        'imp': imp,
        'evaluator': evaluator,
        'budget': int(budget),
        'fold_idx': int(fold_idx),
        'n_folds': int(n_folds),
        'seed': int(seed),
        'model_name': model_name,
        'train_idx_hash': _hash_bytes(np.ascontiguousarray(train_idx).tobytes()),
        'val_idx_hash': _hash_bytes(np.ascontiguousarray(val_idx).tobytes()),
        'labels_hash': labels_hash,
        'aug_strategy': aug_strategy,
        'aug_names': aug_names,
        'aug_hashes': aug_hashes,
        'step_size': int(step_size),
        'candidate_ranking': candidate_ranking,
        'greedy_tolerance': float(greedy_tolerance),
        'augmentation_margin': float(augmentation_margin),
        'augmentation_fraction': (float(augmentation_fraction)
                                  if augmentation_fraction is not None else None),
        'augmentation_threshold': (float(augmentation_threshold)
                                   if augmentation_threshold is not None else None),
        'augmentation_budget': int(augmentation_budget),
        # Emitted only when set — see AUG_LOGIC_VERSION note above.
        **({'aug_per_source_budget': _canon_per_source_budget(aug_per_source_budget)}
           if _canon_per_source_budget(aug_per_source_budget) else {}),
        'aug_logic_version': AUG_LOGIC_VERSION,
        'metric_name': metric_name,
        'task_type': task_type,
        'code_timestamp': time.time(),
    }


def _subset_hash_str(subset_hashes: Tuple[Tuple[str, int], ...]) -> str:
    """Short hex hash of the (rep_name, content_hash) tuples, for filenames."""
    h = hashlib.sha1()
    for name, content_hash in subset_hashes:
        h.update(name.encode())
        h.update(str(content_hash).encode())
    return h.hexdigest()[:16]


def _subset_name_hex(subset_names, subset_widths=None) -> str:
    """Filename-safe hash of the sorted rep NAMES in a subset, plus widths.

    The old hybrid-eval filename hashed rep VALUES (_hash_array of the
    embeddings). Neural/transformer embeddings are not bit-reproducible across
    runs, so the filename changed every run and the per-fold hybrid-eval cache
    NEVER hit -> silent wasted recompute on every neural rep. Rep names are a
    stable identity, so key the filename on the sorted names instead.

    Names ALONE, however, are not a full identity: the same rep name can arrive
    at different feature widths (a width-reduced pool vs the full-width one),
    and those two runs evaluate different matrices. Keying on names only made
    them share a filename AND an accepted meta, so whichever ran first was
    served to the other with no error. `subset_widths` is a {name: n_features}
    mapping; when given, the width joins the name in the hash so the two get
    separate files instead of colliding. Omitted -> the historical name-only
    hash, unchanged.
    """
    h = hashlib.sha1()
    for name in sorted(subset_names):
        h.update(name.encode())
        if subset_widths is not None:
            h.update(f':{int(subset_widths.get(name, -1))}'.encode())
        h.update(b'\x00')
    return h.hexdigest()[:16]


def _make_ft_embedding_meta(
    dataset_name: str, factory_id: str, rep_name: str,
    fold_idx: int, n_folds: int, seed: int,
    train_idx: np.ndarray, val_idx: np.ndarray,
    labels_hash: int, groups_hash: Optional[int],
) -> Dict[str, Any]:
    return {
        'kind': 'ft_embedding',
        'dataset_name': dataset_name,
        'factory_id': factory_id,
        'rep_name': rep_name,
        'fold_idx': int(fold_idx),
        'n_folds': int(n_folds),
        'seed': int(seed),
        # Fold identity: hash of the actual index tuples so we can detect
        # splitter drift even if the rest of the key matches.
        'train_idx_hash': _hash_bytes(np.ascontiguousarray(train_idx).tobytes()),
        'val_idx_hash': _hash_bytes(np.ascontiguousarray(val_idx).tobytes()),
        'labels_hash': labels_hash,
        'groups_hash': groups_hash,
        'code_timestamp': time.time(),
    }


def _load_or_compute_folds(
    dataset_name: Optional[str],
    splitter,
    use_groups: bool,
    labels: np.ndarray,
    groups: Optional[np.ndarray],
    n_folds: int,
    seed: int,
    cv_splitter_id: Optional[str] = None,
    verbose: bool = False,
    task_type: Optional[str] = None,
    input_kind: str = INPUT_KIND_VECTOR,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Materialise CV fold indices, caching them per dataset.

    When dataset_name is None, caching is skipped (caller is not yet
    registry-aware) — the splits are still computed correctly, just not
    persisted. groups_hash, labels_hash, task_type and cv_splitter_id are the
    axes that invalidate (labels + task_type because classification uses
    StratifiedGroupKFold, whose splits are label-dependent).
    """
    # Always compute splits so the return type is stable.
    dummy_X = np.zeros((len(labels), 1))
    split_args = (dummy_X, labels, groups) if use_groups else (dummy_X, labels)

    if not dataset_name:
        return list(splitter.split(*split_args))

    # The walk-forward splitter is built inside _make_cv_splitter, so no caller
    # passes a cv_splitter_id for it, and its folds would otherwise be filed
    # under the same name as this dataset's group-aware folds. The splitter
    # names itself, gap included (kirby.timeseries.WalkForwardGroupSplit.
    # cv_splitter_id). Only for a non-vector kind: the vector path cannot reach
    # this and its cache filenames and meta are unchanged.
    if input_kind != INPUT_KIND_VECTOR and not cv_splitter_id:
        cv_splitter_id = getattr(splitter, 'cv_splitter_id', None)

    path = _folds_cache_path(dataset_name, n_folds, seed,
                             has_groups=groups is not None)
    meta = _make_folds_meta(dataset_name, n_folds, seed, len(labels),
                            groups, cv_splitter_id=cv_splitter_id,
                            labels=labels, task_type=task_type)
    # Not counted in _CACHE_STATS today — folds are cheap; their cache is
    # a determinism guarantee more than a speed gain.
    cached = _load_cache_with_meta(path, meta, kind='search',
                                    verbose=False)
    if cached is not None:
        return cached

    folds = list(splitter.split(*split_args))
    _save_cache_with_meta(path, meta, folds)
    if verbose:
        print(f"  Saved folds cache to {path.name}")
    return folds


def _training_view_ids(views):
    """The outer matrix alone does not identify the columns on inner folds."""
    ids = []
    for name, x in views.items():
        if getattr(x, 'kirby_training_split', None) is None:
            continue
        identity = getattr(x, 'kirby_training_id', None)
        if not isinstance(identity, str) or not identity:
            raise ValueError(f'{name} needs kirby_training_id for cached inner folds')
        ids.append((name, identity))
    return tuple(sorted(ids))


def _training_split(x, train_idx, val_idx=None):
    """Use the training samples to build a view when the view requests it.

    Keep ordinary indexing for fixed and lazy views. A fitted view can have
    different columns on different folds, so build both parts together.
    """
    split = getattr(x, 'kirby_training_split', None)
    if split is not None:
        train, val = split(train_idx, val_idx)
        if len(train) != len(train_idx):
            raise ValueError('Training view has the wrong number of training rows')
        if val_idx is not None and (val is None or len(val) != len(val_idx)
                                   or train.shape[1:] != val.shape[1:]):
            raise ValueError('Validation view must match the training columns and validation rows')
        return train, val
    return x[train_idx], None if val_idx is None else x[val_idx]


def _fit_model(m, X, y, groups=None):
    """Fit `m`, passing `groups` only to models whose fit() accepts it.

    The neural models (DNN/CNN/BNN/pretrained) carve an internal early-stopping
    holdout out of whatever they are handed. Left group-blind, that carve puts
    near-duplicate scaffolds on both sides, so early stopping sees an
    optimistically easy validation set and stops too late. Passing the fold's
    groups makes the carve group-aware.

    sklearn estimators do not accept `groups` in fit(), so this probes the
    signature rather than try/except-ing (a TypeError raised from INSIDE a
    model's own fit would otherwise be silently swallowed and retried blind).
    """
    if groups is not None:
        try:
            _params = inspect.signature(m.fit).parameters
        except (TypeError, ValueError):
            _params = {}
        if 'groups' in _params:
            return m.fit(X, y, groups=groups)
    return m.fit(X, y)


def _impute_nan(X_train, X_val):
    """Impute NaN with training median, drop all-missing features, clip inf.

    Training median is computed from X_train and applied to both
    X_train and X_val (no leakage from val into imputation).
    Features that are entirely NaN in training are dropped from both.

    THE FEATURE AXIS IS THE LAST ONE, on a 2-D view and on a 3-D view alike.
    A per-series or per-time-step view is (samples, time steps, features), so
    a feature is all-missing only when every (sample, time step) entry of it is
    NaN, and dropping it takes a slice of the last axis. Before 2026-12-16 both
    steps read axis 0 and then indexed `X[:, keep]`, which on 3-D gave a
    (time steps, features) mask and an index over axes 1 and 2 together: a
    (2, 3, 4) input came back (2, 9), had_imputation True and nothing raised.
    On 2-D, axis 0 is every axis but the last and `X[..., keep]` is `X[:, keep]`,
    so every vector number is bit for bit what it was.

    One mask, computed on the training view only, applied to X_train and X_val
    together, so the two keep the same feature numbering and an importance
    array measured on X_train is the width of X_val's features. The mask is
    this fold's: a feature all-missing in one fold's training rows and present
    in another's leaves the two folds different widths, which is a property of
    the data rather than of this function, and it is the per-fold preprocessing
    of brief section 4 that fixes the drop across folds.

    Returns:
        (X_train, X_val, had_imputation) — had_imputation is True if
        any NaN values were imputed or all-missing features were dropped.
    """
    had_imputation = False

    # Clip inf first
    X_train = np.clip(X_train, -1e10, 1e10)
    X_val = np.clip(X_val, -1e10, 1e10)

    # Every axis but the last: (0,) on a 2-D view, (0, 1) on a 3-D one. The
    # reduction over them leaves one value per feature either way.
    _sample_axes = tuple(range(np.ndim(X_train) - 1))

    # Drop features that are entirely NaN in training (no signal)
    all_nan_features = np.isnan(X_train).all(axis=_sample_axes)
    if all_nan_features.any():
        keep = ~all_nan_features
        X_train = X_train[..., keep]
        X_val = X_val[..., keep]
        had_imputation = True

    # Per-feature median from training data only
    nan_mask_train = np.isnan(X_train)
    if nan_mask_train.any():
        had_imputation = True
        medians = np.nanmedian(X_train, axis=_sample_axes)
        # Apply to train. np.where gives one index array per axis, so the
        # feature number of each NaN is the LAST of them.
        inds_train = np.where(nan_mask_train)
        X_train[inds_train] = medians[inds_train[-1]]
        # Apply same medians to val
        nan_mask_val = np.isnan(X_val)
        if nan_mask_val.any():
            inds_val = np.where(nan_mask_val)
            X_val[inds_val] = medians[inds_val[-1]]
    else:
        # No NaN in train — still check val
        nan_mask_val = np.isnan(X_val)
        if nan_mask_val.any():
            had_imputation = True
            medians = np.nanmedian(X_train, axis=_sample_axes)
            inds_val = np.where(nan_mask_val)
            X_val[inds_val] = medians[inds_val[-1]]

    return X_train, X_val, had_imputation


# ── scaling and the missing-value fill of one fold ───────────────────────────
#
# A 2-D view is scaled by `kirby.scaling.FeatureScaler` and filled by
# `_impute_nan`, as it always was. A per-series or per-time-step view (samples,
# time steps, features) goes to `kirby.timeseries.preprocess` instead: one mean
# and SD per feature from the fold's TRAINING samples, each source's own
# missing-value rule, and the all-missing drop. FeatureScaler refuses a 3-D
# array by name and `np.clip`/`np.nan_to_num` would gather a lazy WindowedView
# into 21 GiB of windows, so every fold of a grid run went through one of those
# two before this existed.


def _is_grid_view(X) -> bool:
    """True for a (samples, time steps, features) view, lazy or not.

    Reads `ndim` and never `np.asarray`, so a lazy `WindowedView` is recognised
    without gathering one window.
    """
    ndim = getattr(X, 'ndim', None)
    return ndim is not None and int(ndim) > 2


def grid_preprocessing_factory(dataset_name: Optional[str], **settings):
    """A callable giving a FRESH per-fold preprocessing object for one dataset.

    One object per fold, because the mean, the SD, the fill and the all-missing
    drop are that fold's training samples'. The two sources with a panel step --
    the option panel's within-month rank and the corporate bonds' within-month
    median -- share one stepped panel across folds through the cache in
    `kirby.timeseries.preprocess`, so a fresh object is cheap.

    `settings` reaches `preprocessing_for`: `meta`, `entities`, and LOBench's
    `lobench_source_scaling`, which defaults to Adelaide's choice of
    2026-12-16, undoing the source's scaling and refitting it per fold.
    """
    from .timeseries.preprocess import preprocessing_for

    def _make():
        return preprocessing_for(dataset_name, **settings)

    return _make


def _grid_preprocessing(prep_factory, dataset_name):
    if prep_factory is not None:
        return prep_factory()
    if dataset_name:
        return grid_preprocessing_factory(dataset_name)()
    raise ValueError(
        'a per-series or per-time-step view is scaled by '
        'kirby.timeseries.preprocess.PerFoldPreprocessing, which needs the '
        "dataset's own rule, and this fold was given neither a preprocessing "
        'factory nor a dataset_name. Pass dataset_name= to find_best_hybrid, '
        'or build the factory with '
        'find_best_hybrid.grid_preprocessing_factory(name).')


def fit_fold_preprocessing(train_views: Dict[str, Any], *, prep_factory=None,
                           dataset_name: Optional[str] = None):
    """One preprocessing per grid view, fitted on THIS FOLD'S TRAINING SAMPLES.

    `train_views` is the fold's training half, so the object is fitted on those
    samples and on nothing else. Returns `({view name: object}, identity)`;
    both are empty and None when no view is a grid one, which is every vector
    run.

    The fit happens HERE, on the view, and not where the model is fitted. Two
    of her sources scale inside a period -- the option panel ranks each feature
    within the month and the corporate bonds take each month's median -- and a
    period is a property of the PANEL. By the time the budget has been split and
    `apply_feature_selection` has gathered the chosen features, the windows are
    an array of samples and the panel is gone: on the corporate bonds that fit
    raised "this rule needs a WindowedView of the panel, not an array of
    samples". Scaling per feature before the features are chosen and after gives
    the kept features the same numbers either way, because every rule here is
    computed per feature.
    """
    grid = {k: v for k, v in train_views.items() if _is_grid_view(v)}
    if not grid:
        return {}, None
    preps = {}
    ident = []
    for name in sorted(grid):
        prep = _grid_preprocessing(prep_factory, dataset_name)
        prep.fit(grid[name])
        preps[name] = prep
        ident.append(prep.identity_bytes())
    return preps, f'{_hash_bytes(b"".join(ident)):016x}'


def transform_fold_views(views: Dict[str, Any], preps: Dict[str, Any], *,
                         model_name: Optional[str] = None):
    """Apply this fold's fitted preprocessing to one half of the fold.

    `model_name` chooses the missing-value policy: a tree model that reads a
    missing value itself gets it as it is where its source does that
    ("Tree models get missing values as they are where the source does that"),
    and every other model gets the source's own fill. A view with no fitted
    object -- every vector view, and any view added after the fit -- is handed
    back as it is.
    """
    if not preps:
        return views
    from .timeseries.preprocess import missing_policy_for_model
    missing = missing_policy_for_model(model_name)
    out = dict(views)
    for name, prep in preps.items():
        if name in out:
            out[name] = prep.transform(out[name], missing=missing)
    return out


def fold_preprocessing_hook(prep_factory=None,
                            dataset_name: Optional[str] = None,
                            *, filled: bool = True):
    """`prepare(view, train_idx, val_idx) -> view` for the transformations.

    Brief section 5's transformations are computed from the view, so each one
    gets the view scaled and filled on THAT FOLD'S TRAINING SAMPLES, the same
    rule the models get. aeon refuses a missing value, which is why `filled` is
    the default (`transform_base.KINDS_REFUSING_MISSING_VALUES` lists the four
    that refuse one).

    Returns None when there is no rule to apply, which is every vector run; a
    VectorView given no hook computes each transformation once for every sample
    and slices it, which is what f41 does.
    """
    if prep_factory is None and not dataset_name:
        return None

    def _prepare(view, train_idx, val_idx):
        if not _is_grid_view(view):
            return view
        from .timeseries.preprocess import MISSING_AS_IS, MISSING_FILLED
        prep = _grid_preprocessing(prep_factory, dataset_name)
        prep.fit(view[np.asarray(train_idx, dtype=np.int64)])
        return prep.transform(view, missing=(MISSING_FILLED if filled
                                             else MISSING_AS_IS))

    return _prepare


def tabular_transformation_views(view, *, input_kind: str,
                                 max_feature_matrix_gb: Optional[float] = None,
                                 transformations=None,
                                 task_type: Optional[str] = None,
                                 prepare=None,
                                 feature_names=None,
                                 n_jobs: int = 1,
                                 meta: Optional[Dict[str, Any]] = None,
                                 failures: Optional[list] = None,
                                 verbose: bool = False) -> Dict[str, Callable]:
    """Her transformation table as one per-fold vector view per row.

    Section 5: with the flag on "each transformation in her S or T table is its
    own vector view of the same samples", and the budget is split across those
    views. Every entry returned is a callable of `(train_idx, val_idx,
    train_labels)`, which is what `rep_factories` takes, so the transformations
    reach the search through the per-fold hook it already has.

    The two per-time-step rows that read a label or a date -- the lagged
    targets and the calendar variables -- need the panel's own labelled times
    and time axis, so they are built only when `meta` carries them. `meta` is
    the dict the per-time-step loader returns under
    `kirby.datasets.per_time_step.LAGGED_AND_CALENDAR_INPUTS`, which
    `tests/experiments/dataset_policy.transformation_settings` puts into
    `transformation_settings['meta']` when it is given the loaded dataset. The
    keys read are 'panel', 'n_lags', 'n_entities', 'labelled_entity',
    'labelled_time_step', 'labelled_value', 'query_entity', 'query_time_step',
    'label_horizon', 'rank', 'time_begin', 'time_end' for the lagged targets,
    and 'time_of_time_step' with 'time_step' for the calendar variables. The
    entity and time step arrays are in the order the whole dataset's samples
    sit in, and `train_idx` and `val_idx` index that same order.

    A view that cannot be built at all -- the calendar variables of FI-2010,
    which she gives none, and of LOBench, whose time axis holds no date -- is
    appended to `failures` as (name, reason) and left out, so the run goes on
    with the other views. An empty `meta` is a reason of its own, and the
    message says which caller did not carry the two rows' inputs.

    `transformations` is None for every row of her table for that kind of
    input, or a list of row names. Any row can be named, the per-time-step
    table's lagged targets (`lagged_targets`) and calendar variables
    (`calendar_variables`) included; a name that is not one of her rows raises
    and says which the rows are.
    """
    meta = dict(meta or {})
    out: Dict[str, Callable] = {}
    if input_kind == INPUT_KIND_PER_SERIES:
        from .timeseries.transform_per_series import per_series_view_factories
        out.update(per_series_view_factories(
            view, max_feature_matrix_gb=max_feature_matrix_gb,
            transformations=transformations, n_jobs=n_jobs,
            task_type=task_type, prepare=prepare, feature_names=feature_names,
            verbose=verbose))
        return out
    if input_kind != INPUT_KIND_PER_TIME_STEP:
        raise ValueError(
            f'tabular_transformation is her flag for per-series or '
            f'per-time-step input turned into vectors, and this run is '
            f'{input_kind!r} input, which is vectors already.')

    from .timeseries.transform_calendar import CALENDAR_VIEW_NAME
    from .timeseries.transform_lagged import LAGGED_TARGET_VIEW_NAME
    from .timeseries.transform_per_time_step import (
        PER_TIME_STEP_TRANSFORMATIONS,
        PER_TIME_STEP_WINDOW_TRANSFORMATIONS,
        per_time_step_view_factories)

    # EACH ROW OF HER TABLE CAN BE ASKED FOR BY NAME, the last two included.
    # `transformations` used to go whole to per_time_step_view_factories, which
    # calls per_time_step_transformation on every name in it and raises
    # ValueError for 'lagged_targets' and 'calendar_variables' -- so
    # transformations=None built all eight views and naming any subset
    # containing one of those two rows raised. The loop below also tested the
    # name 'calendar', while the view is called 'calendar_variables'
    # (transform_calendar.CALENDAR_VIEW_NAME), so that row could not be asked
    # for under either spelling. Brief line 116: "Lagged targets and calendar
    # variables are listed in her T transformation table, so each is its own
    # vector view with the flag on."
    if transformations is None:
        _window_rows = None
        _label_and_date_rows = (LAGGED_TARGET_VIEW_NAME, CALENDAR_VIEW_NAME)
    else:
        _asked = list(transformations)
        _unknown = [n for n in _asked if n not in PER_TIME_STEP_TRANSFORMATIONS]
        if _unknown:
            raise ValueError(
                f'{_unknown} name no row of her per-time-step transformation '
                f'table. The rows are '
                + ', '.join(PER_TIME_STEP_TRANSFORMATIONS) + '.')
        _window_rows = [n for n in _asked
                        if n in PER_TIME_STEP_WINDOW_TRANSFORMATIONS]
        _label_and_date_rows = tuple(
            n for n in (LAGGED_TARGET_VIEW_NAME, CALENDAR_VIEW_NAME)
            if n in _asked)

    if _window_rows is None or _window_rows:
        out.update(per_time_step_view_factories(
            view, max_feature_matrix_gb=max_feature_matrix_gb,
            transformations=_window_rows, n_jobs=n_jobs, task_type=task_type,
            prepare=prepare, feature_names=feature_names, verbose=verbose))

    _builders = {LAGGED_TARGET_VIEW_NAME: _build_lagged_target_view,
                 CALENDAR_VIEW_NAME: _build_calendar_view}
    for _name in _label_and_date_rows:
        _build = _builders[_name]
        try:
            built = _build(meta, max_feature_matrix_gb)
        except Exception as exc:                      # noqa: BLE001
            if failures is not None:
                failures.append((_name, f'{type(exc).__name__}: {exc}'))
            continue
        out[built.name] = built
    return out


def _no_meta_reason(name: str, holds: str) -> str:
    """Why a row is absent when no loaded dataset reached the search."""
    return (
        f'{name}: {holds} did not reach the search, so this row of her table '
        f'was not built. The loader returns them in its result dict under '
        f'"lagged_and_calendar_inputs" and '
        f'tests/experiments/dataset_policy.transformation_settings passes that '
        f'dict on as `meta`, but only when it is given the loaded dataset: '
        f'called with a dataset name alone it has nothing to read them from.')


def _build_lagged_target_view(meta, max_feature_matrix_gb):
    """Her lagged-target view, when the loader recorded what it reads."""
    from .timeseries.transform_base import TransformationNotAvailable
    from .timeseries.transform_lagged import (LAGGED_TARGET_VIEW_NAME,
                                              lagged_target_view)
    needed = ('panel', 'n_lags', 'n_entities', 'labelled_entity',
              'labelled_time_step', 'labelled_value', 'query_entity',
              'query_time_step')
    if not meta:
        raise TransformationNotAvailable(
            _no_meta_reason(LAGGED_TARGET_VIEW_NAME,
                            'the panel\'s labelled cells and the entity and '
                            'time step of every sample'),
            view_name=LAGGED_TARGET_VIEW_NAME, kind=LAGGED_TARGET_VIEW_NAME,
            reason='no_meta', n_features=0, gigabytes=0.0)
    _missing = [k for k in needed if meta.get(k) is None]
    if _missing:
        raise TransformationNotAvailable(
            f'{LAGGED_TARGET_VIEW_NAME}: the loader of '
            f'{meta.get("panel") or "this panel"} recorded no '
            f'{", ".join(_missing)}, so this row of her table was not built',
            view_name=LAGGED_TARGET_VIEW_NAME, kind=LAGGED_TARGET_VIEW_NAME,
            reason='incomplete_meta', n_features=0, gigabytes=0.0)
    return lagged_target_view(
        panel=meta['panel'], n_lags=int(meta['n_lags']),
        n_entities=int(meta['n_entities']),
        labelled_entity=meta['labelled_entity'],
        labelled_time_step=meta['labelled_time_step'],
        labelled_value=meta['labelled_value'],
        query_entity=meta['query_entity'],
        query_time_step=meta['query_time_step'],
        horizon=meta.get('label_horizon'), rank=meta.get('rank'),
        time_begin=meta.get('time_begin'), time_end=meta.get('time_end'),
        max_feature_matrix_gb=max_feature_matrix_gb)


def _build_calendar_view(meta, max_feature_matrix_gb):
    """Her calendar view, when the panel has a date axis and she gives it one."""
    from .timeseries.transform_base import TransformationNotAvailable
    from .timeseries.transform_calendar import (CALENDAR_VIEW_NAME,
                                                calendar_view)
    if not meta:
        raise TransformationNotAvailable(
            _no_meta_reason(CALENDAR_VIEW_NAME,
                            'the panel\'s own time axis and the time step of '
                            'every sample'),
            view_name=CALENDAR_VIEW_NAME, kind=CALENDAR_VIEW_NAME,
            reason='no_meta', n_features=0, gigabytes=0.0)
    _missing = [k for k in ('panel', 'time_step') if meta.get(k) is None]
    if _missing:
        raise TransformationNotAvailable(
            f'{CALENDAR_VIEW_NAME}: the loader of '
            f'{meta.get("panel") or "this panel"} recorded no '
            f'{", ".join(_missing)}, so this row of her table was not built',
            view_name=CALENDAR_VIEW_NAME, kind=CALENDAR_VIEW_NAME,
            reason='incomplete_meta', n_features=0, gigabytes=0.0)
    return calendar_view(
        panel=meta['panel'], time_of_time_step=meta.get('time_of_time_step'),
        time_step=meta['time_step'],
        max_feature_matrix_gb=max_feature_matrix_gb)


def _transform_one_view(X, prep, *, model_name: Optional[str] = None):
    """One view, through one fitted preprocessing. Unchanged when there is none."""
    if prep is None:
        return X
    from .timeseries.preprocess import missing_policy_for_model
    return prep.transform(X, missing=missing_policy_for_model(model_name))


def _scale_and_fill_fold(X_train, X_val):
    """One fold's two feature matrices, scaled and filled. Pair plus a flag.

    The 2-D branch is `FeatureScaler` then `_impute_nan`, byte for byte what it
    was. A per-series or per-time-step fold arrives here ALREADY scaled and
    filled -- `fit_fold_preprocessing` did it on the fold's own views, before
    the budget was split -- so the only thing left to do with it is nothing.
    Passing it to `FeatureScaler` would raise on its third axis, and `np.clip`
    inside `_impute_nan` would gather a lazy `WindowedView` into every window it
    stands for: 13.5 GiB on FI-2010.

    ⛔ THIS FUNCTION APPLIES NO PER-FOLD RULE AND TAKES NO ARGUMENT THAT NAMES
    ONE. It used to take `prep_factory`, `dataset_name`, `model_name` and
    `train_idx` and read none of them, so two callers passed them as though the
    scaling and the missing-value policy of a grid view were decided here. They
    are decided in three named places, all of which do it on the VIEW, before
    the budget is split: `fit_fold_preprocessing` fits the rule on a fold's
    training views, `transform_fold_views` applies it to a dict of views under
    one consumer's policy, and `_transform_one_view` applies it to one view.
    Those arguments were dropped on 2026-12-16; a caller that still needs the
    rule calls one of the three, and a caller that passes them here now gets a
    TypeError instead of silence. The dead signature is how the outer refit came
    to apply one missing-value policy to all four placeholder models.
    """
    if not (_is_grid_view(X_train) or _is_grid_view(X_val)):
        scaler = FeatureScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        return _impute_nan(X_train_s, X_val_s)
    return X_train, X_val, False


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class Blueprint:
    """Minimal transferable recipe for recreating a hybrid.

    Carries metric + lower_is_better so that every downstream consumer
    knows the direction without guessing.  Published blueprints should
    always be round-tripped through to_dict() / from_dict().
    """
    reps: List[str]
    allocation_method: str
    importance_method: str
    budget: int
    internal_evaluator: str = 'match'
    step_size: int = 5
    n_folds: int = 0
    seed: int = 42
    metric: str = 'r2'
    task_type: str = 'regression'
    augmentation_strategy: str = 'uncapped'
    lower_is_better: bool = False
    # Per-source cap applied to augmentation candidates before pooling: int, or
    # {aug_name: N}, or None for "pool every column". Part of the recipe, not a
    # search dimension — a rebuild that omits it pools every column and stops
    # reproducing the configuration the search actually chose. Carried here so
    # build_fold_hybrid / apply-time callers do not have to thread it by hand.
    aug_per_source_budget: Optional[Union[int, Dict[str, int]]] = None
    # Augmentations that went in whole, outside the budget, with no test
    # (Adelaide 2026-11-05). Part of the recipe: a rebuild without them
    # returns a narrower matrix than the search scored.
    forced_augmentations: Optional[List[str]] = None
    # How much better than keeping NO extras a block of extras must score to be
    # accepted. Part of the recipe: a rebuild that omits it accepts blocks the
    # search would have rejected. 0.0 = accept any improvement, however small.
    augmentation_margin: float = 0.0
    # Size the extras as a FRACTION of the budget instead of the fixed ladder
    # of 0/5/10/20/40. None = use the ladder. Set = take exactly
    # round(fraction * width) top-ranked extras, with no internal comparison,
    # which is the 2026-08-20 decision: rank once, cut at the cap, no inner
    # holdout. The value is swept by the grid, not chosen in the engine.
    augmentation_fraction: Optional[float] = None
    # Which rule ranks the pooled candidates: 'residual_correlation' (against
    # the base representation's out-of-fold residuals) or 'rf_importance'
    # (base-blind). This is a column of the stored result's KEY
    # (result_cache.CONFIG_COLS), so the search files two rankers as two rows —
    # but until 2026-08-26 it was not on the recipe, so every per-fold rebuild
    # took create_hybrid's 'residual_correlation' default whatever the search
    # ran under. A search under 'rf_importance' was therefore rebuilt under the
    # other rule, with nothing raising. Same shape as the 24 August defect.
    candidate_ranking: str = 'residual_correlation'
    # Minimum improvement a whole donor block must show for greedy_ablation to
    # keep it. None = keep any block that improves at all. Also a key column,
    # also missing from the recipe until 2026-08-26.
    augmentation_threshold: Optional[float] = None
    # Features taken from EACH donor by the 'all' and 'greedy_ablation' paths.
    # Not the same setting as aug_per_source_budget, which caps donors before
    # pooling for 'capped'/'uncapped'. Also a key column, also missing.
    augmentation_budget: int = 20
    # Length of the ranked candidate list that a block size is chosen from.
    # NOT a key column and deliberately not made one: it is swept by its own
    # experiment, which builds recipes directly and never writes to result_db,
    # so adding a key column would force every result_db/*.db to be deleted for
    # nothing. Recorded here so a rebuild reproduces the list the run used.
    # 50 clamps every augmentation_fraction at a budget of 1000 to the same 50
    # extras, which is why the fraction axis needs this to move.
    aug_max_candidates: int = 50
    # Which objective the search optimized: 'predictive' (downstream model
    # performance) or 'similarity' (held-out activity read-across).
    # A sim-optimized blueprint is a DIFFERENT recipe than a predictive one and
    # consumers should not mix them; this field makes the provenance explicit.
    objective: str = 'predictive'
    # Per-rep allocation scores from the search (enables label-free apply).
    # {rep_name: float} — higher = more budget share.
    rep_scores: Optional[Dict[str, float]] = None
    # Which extra features each fold of the search actually kept:
    # {fold_index: {donor_name: [feature indices into that donor]}}.
    # DATA, not part of the recipe and not part of any cache key — recording it
    # changes no stored result's identity. Written so that a winning run can be
    # explained ("which features won it") and so a rebuild can be checked
    # against what the search chose. Before this existed the stored recipe named
    # the strategy and the per-donor cap but never the surviving features.
    kept_augmentations: Optional[Dict[int, Dict[str, List[int]]]] = None
    # How the budget was actually split, per fold: {fold: {rep_name: n_features}}.
    # DATA, like kept_augmentations above, and for the same reason: without it no
    # stored result says which representations fed the hybrid or how many
    # features each got. That is the question the whole rebuild roadmap turns on
    # — on a large, near-tied pool a proportional split gives the best
    # representation a handful of features out of the budget, and there was no
    # way to see it in a real run. Not part of any cache key.
    allocation_per_fold: Optional[Dict[int, Dict[str, int]]] = None
    # How many representations this configuration was allowed to use. None = the
    # whole pool. A SEARCHED axis since 2026-09-12 (DEFAULT_REP_COUNTS =
    # [2, 3, 5, None]), so a winning recipe can be one that ran on 2 of the 10 --
    # and `reps` above lists the whole pool it was chosen from, not the two it
    # used. Without this field the recipe did not say, and a rebuild spread the
    # same budget over all ten. It is already a column of the result database
    # (`row['rep_count']`); this puts it on the recipe as well. Added 2026-09-13.
    rep_count: Optional[int] = None
    # The kind of input this recipe was searched on: 'vector', 'per_series' or
    # 'per_time_step', and whether the run went through the transformation into
    # vectors. Added 2026-12-16. DATA on the recipe itself. The result database
    # has its own key column for the kind (result_cache.IDENTITY_COLS
    # 'input_kind', one of V / S / S->V / T / T->V), and the searches/*.pkl
    # filename gets it by riding on `tier`. Serialised only when not the
    # default, so every blueprint written before the field existed round-trips
    # unchanged.
    input_kind: str = INPUT_KIND_VECTOR
    tabular_transformation: bool = False
    # Earlier searches could record the allocation before feature selection.
    allocation_is_selected: bool = False

    def to_dict(self) -> dict:
        d = {
            'reps': self.reps,
            'allocation_method': self.allocation_method,
            'importance_method': self.importance_method,
            'internal_evaluator': self.internal_evaluator,
            'budget': self.budget,
            'step_size': self.step_size,
            'n_folds': self.n_folds,
            'seed': self.seed,
            'metric': self.metric,
            'task_type': self.task_type,
            'augmentation_strategy': self.augmentation_strategy,
            'augmentation_margin': float(self.augmentation_margin),
            'augmentation_fraction': self.augmentation_fraction,
            'candidate_ranking': self.candidate_ranking,
            'augmentation_threshold': self.augmentation_threshold,
            'augmentation_budget': int(self.augmentation_budget),
            'aug_max_candidates': int(self.aug_max_candidates),
            'lower_is_better': self.lower_is_better,
            'objective': self.objective,
        }
        if self.rep_scores is not None:
            d['rep_scores'] = self.rep_scores
        # Omitted when unset so existing serialised blueprints round-trip
        # byte-identically. Dicts survive JSON as {name: N}.
        if self.aug_per_source_budget is not None:
            d['aug_per_source_budget'] = self.aug_per_source_budget
        if self.forced_augmentations:
            d['forced_augmentations'] = list(self.forced_augmentations)
        # Same rule. JSON turns the integer fold keys into strings, so
        # from_dict puts them back.
        if self.kept_augmentations:
            d['kept_augmentations'] = {
                int(f): {str(n): [int(i) for i in idx] for n, idx in per.items()}
                for f, per in self.kept_augmentations.items()
            }
        # Same rule again: omitted when unset, integer fold keys restored by
        # from_dict after a JSON round trip.
        if self.allocation_per_fold:
            if self.allocation_is_selected:
                d['allocation_is_selected'] = True
            d['allocation_per_fold'] = {
                int(f): {str(n): int(c) for n, c in per.items()}
                for f, per in self.allocation_per_fold.items()
            }
        # Same rule: omitted when the configuration used the whole pool, so a
        # blueprint serialised before this field existed round-trips unchanged.
        if self.rep_count is not None:
            d['rep_count'] = int(self.rep_count)
        # Same rule: omitted for vector input, so a blueprint serialised before
        # these two fields existed round-trips byte-identically.
        if self.input_kind != INPUT_KIND_VECTOR:
            d['input_kind'] = self.input_kind
            if self.tabular_transformation:
                d['tabular_transformation'] = True
        return d

    @classmethod
    def from_dict(cls, d: dict) -> 'Blueprint':
        """Reconstruct a Blueprint from a dict (e.g. loaded from JSON).

        Ignores unknown keys so older/newer serialisations stay compatible.
        """
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in known}
        # A JSON round trip turns the integer fold keys into strings. Put them
        # back so bp.kept_augmentations[0] works whether the blueprint came
        # from a pickle or from a file.
        ka = filtered.get('kept_augmentations')
        if isinstance(ka, dict):
            filtered['kept_augmentations'] = {
                int(f): {str(n): [int(i) for i in idx] for n, idx in per.items()}
                for f, per in ka.items()
            }
        ap = filtered.get('allocation_per_fold')
        if isinstance(ap, dict):
            filtered['allocation_per_fold'] = {
                int(f): {str(n): int(c) for n, c in per.items()}
                for f, per in ap.items()
            }
        return cls(**filtered)


@dataclass
class FittedResult:
    """Concrete fitted result with feature indices and optional weights."""
    blueprint: Blueprint
    selected_indices: Dict[str, np.ndarray]
    feature_weights: Optional[Dict[str, np.ndarray]] = None
    n_features: int = 0
    augmentation_info: Optional[dict] = None


@dataclass
class SearchResult:
    """Full output of find_best_hybrid().

    Primary selection unit: best_by_model_budget[model][budget].
    Each downstream model gets its own best hybrid configuration.

    Every SearchResult carries metric_name + lower_is_better so that
    downstream code NEVER has to guess comparison direction.
    """
    best_by_model: Dict[str, dict]
    best_by_dimension: Dict[int, dict]
    performance_matrix: Dict[str, Dict[str, float]]
    baselines: Dict[str, Dict[str, float]]
    all_results: List[dict]
    metric_name: str = 'r2'
    lower_is_better: bool = False
    # Per-model fitted results: {model_name: FittedResult}
    fitted_results: Dict[str, FittedResult] = field(default_factory=dict)
    finetuned_embeddings: Optional[Dict[str, np.ndarray]] = None
    best_by_budget: Dict[int, dict] = field(default_factory=dict)
    # Primary selection unit: best features per (model, budget) pair.
    # {model_name: {budget: best_config_dict}}
    best_by_model_budget: Dict[str, Dict[int, dict]] = field(default_factory=dict)
    # Dataset provenance (set by callers who know the dataset name).
    dataset_name: Optional[str] = None
    # Per-fold importance scores keyed (fold_idx, importance_method) -> {rep_name: scores_array}.
    # Lets downstream experiments (c06 Option B, c15, c17, c19) reuse precompute's
    # importance instead of recomputing. Empty by default for back-compat with
    # older cache files.
    importance_cache: Dict = field(default_factory=dict)
    # Per-fold allocation scores keyed (fold_idx, evaluator[, metric_name]) -> {rep_name: float}.
    alloc_cache: Dict = field(default_factory=dict)
    # Per-(rep, model) per-fold BASELINE scores: {rep_name: {model_name: [f0, f1, ...]}}.
    # Parallels the scalar mean at baselines[rep][model] WITHOUT changing it —
    # additive so the leave-one-fold-out per-fold reselection can apply the same
    # held-out-fold tax to baseline reps as to hybrid candidates. Empty by
    # default for back-compat with older cache files / pickles. Only populated
    # for the models actually evaluated (same gate as baselines).
    baseline_fold_scores: Dict = field(default_factory=dict)
    # The estimators find_best_hybrid(tune=True) actually fitted with, keyed by
    # model name. Empty on every untuned search and on every older pickle.
    # nested_cv_evaluate reads this so the held-out score can be produced by
    # the same estimator the inner search chose, instead of a fresh default.
    tuned_models: Dict = field(default_factory=dict)
    # What tuning this search ran, recorded on EVERY search including untuned
    # ones (tune=False, the default). Without it a results file from
    # tune=True and one from tune=False are indistinguishable on disk, which
    # is exactly the confusion running the same experiment both ways creates.
    tune: bool = False
    tune_n_iter: int = 20
    tune_knn_k: bool = False
    # ⛔ WHICH TRAINING LABEL COLUMN THIS SEARCH WAS BUILT ON. Added 2026-09-18,
    # owner's decision.
    #
    # 8 hex of the column, the same digest the tier already rides on (:8492 for
    # an explicit train_labels=, :8536 for a label_noise= spec). None on a
    # search over the dataset's own labels, and on every pickle written before
    # this field existed.
    #
    # WHY IT IS HERE. n15 compares a hybrid searched on clean labels against one
    # searched on noisy labels, and its whole answer is the gap between them. It
    # draws its own noisy column and trains on it; the search derives its own
    # from the same spec. Those two have to be the same column or the two arms
    # are not comparable — and nothing could check it, because the engine's
    # column was never returned. noisy_labels_hash's docstring
    # (kirby/noise_spec.py:474) says "Experiments assert this against the value
    # the cached search was built under"; no experiment could, and none did.
    #
    # It is NOT noisy_labels_hash: that is sha1 of shape, dtype and bytes
    # truncated to 16, and this is _hash_bytes(_canonical_bytes(...)) formatted
    # as 016x and truncated to 8. A caller compares this against
    # SearchResult.train_labels_id of another search, or recomputes it with the
    # same two helpers. Comparing it to noisy_labels_hash would always differ.
    train_labels_id: Optional[str] = None
    # True when the search filtered its own candidate list using fold 0's
    # scores (mid-flight tail drops at the schedule's checkpoints, and the
    # end-of-fold-0 strategy prune). Fold 0's held-out hybrid score is then
    # picked from configurations fold 0 helped select, while the single
    # representations never pass through that filter. None on any pickle
    # written before this field existed — which is not the same as False, and
    # the leave-one-fold-out re-score treats it as pruned, because the default
    # schedule with five allocation methods prunes.
    fold0_pruned: Optional[bool] = None
    # (configuration, why) for every configuration the search dropped because
    # it raised -- since 2026-09-10 that includes one that lost a fold. Until
    # 2026-10-08 these were only printed, so a search that scored no hybrid
    # stored no reason (FAULTS.md A9: ddg_combined folds 1-4, every
    # configuration refused). Empty on every older pickle.
    config_failures: List[Tuple[str, str]] = field(default_factory=list)
    # The kind of input this search ran on, and whether it ran through the
    # transformation into vectors: the five modes V, S, S->V, T, T->V. Added
    # 2026-12-16. __setstate__ below fills them in for older pickles.
    input_kind: str = INPUT_KIND_VECTOR
    tabular_transformation: bool = False

    def __setstate__(self, state):
        """Backward-compat: old pickled SearchResult files do not contain
        importance_cache / alloc_cache / baseline_fold_scores / tuned_models.
        Python's @dataclass does NOT invoke default_factory on unpickle (only
        on __init__), so accessing those fields on an old pickle would
        AttributeError. Fill in defaults."""
        self.__dict__.update(state)
        for _fname in ('importance_cache', 'alloc_cache', 'baseline_fold_scores',
                       'tuned_models'):
            if _fname not in self.__dict__:
                self.__dict__[_fname] = {}
        # Older pickles predate the tuning-provenance fields. They were all
        # written before tune= was recorded, and an old pickle whose search was
        # tuned still carries the tuned estimators in tuned_models — so infer
        # from that rather than asserting False on a file that was tuned.
        if 'tune' not in self.__dict__:
            self.__dict__['tune'] = bool(self.__dict__.get('tuned_models'))
        for _fname, _default in (('tune_n_iter', 20), ('tune_knn_k', False)):
            if _fname not in self.__dict__:
                self.__dict__[_fname] = _default
        # None, not False: an older pickle records nothing about whether its
        # candidate list was filtered on fold 0, and guessing False would let a
        # pruned search's fold-0 term back into a held-out delta.
        if 'fold0_pruned' not in self.__dict__:
            self.__dict__['fold0_pruned'] = None
        # Every pickle written before 2026-12-16 was a vector search; there was
        # no other kind of input.
        if 'input_kind' not in self.__dict__:
            self.__dict__['input_kind'] = INPUT_KIND_VECTOR
        if 'tabular_transformation' not in self.__dict__:
            self.__dict__['tabular_transformation'] = False


# =============================================================================
# METRIC ABSTRACTION
# =============================================================================

def _concordance_index(y_true, y_pred):
    """Concordance index (CI) — standard DTA metric. O(n²), fine for CV folds."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    n = len(y_true)
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] == y_true[j]:
                continue
            concordant += (y_true[i] - y_true[j]) * (y_pred[i] - y_pred[j]) > 0
            discordant += (y_true[i] - y_true[j]) * (y_pred[i] - y_pred[j]) < 0
    total = concordant + discordant
    return concordant / total if total > 0 else 0.5


def _safe_roc_auc(y_true, y_pred):
    """AUROC that handles both binary and multi-class safely.

    Binary: expects 1D scores/probabilities.
    Multi-class: expects (n, n_classes) probability matrix, uses OVR macro.
    Invalid predictions raise. A single-class fold has no defined AUROC.
    """
    n_classes = len(np.unique(y_true))
    if n_classes <= 2:
        return roc_auc_score(y_true, y_pred)
    # Multi-class: need probability matrix
    if np.asarray(y_pred).ndim == 2:
        return roc_auc_score(y_true, y_pred, multi_class='ovr', average='macro')
    # Got class labels instead of probabilities — can't compute AUC
    raise ValueError(
        f"Multi-class AUROC requires probability matrix, got 1D predictions. "
        f"Use 'f1_weighted' metric for multi-class classification."
    )


def _sac_not_a_prediction_metric(y_true, y_pred):
    """Guard: 'sac' is a similarity-preservation objective computed on the
    representation geometry (X, y), NOT on model predictions. It is scored
    a geometry quantity, never a prediction metric, so metric_fn must never be
    invoked with (y_true, y_pred). If it is, something bypassed the sim path."""
    raise RuntimeError(
        "This is a geometry score, not a prediction metric — it must be "
        "scored via objective='similarity', not metric_fn(y_true, y_pred)."
    )


def _weighted_pearson_clip2(y, p):
    """Pearson correlation of y and p, targets and predictions clipped to +/-2 and
    each row weighted by |clipped y|. Rows are pooled. An option, not a default."""
    y = np.clip(np.asarray(y, dtype=np.float64).ravel(), -2, 2)
    p = np.clip(np.asarray(p, dtype=np.float64).ravel(), -2, 2)
    w = np.abs(y)
    tot = w.sum()
    if tot < 1e-8:
        return 0.0
    yc = y - (w * y).sum() / tot
    pc = p - (w * p).sum() / tot
    sy = np.sqrt((w * yc * yc).sum() / tot)
    sp = np.sqrt((w * pc * pc).sum() / tot)
    if sy <= 1e-8 or sp <= 1e-8:
        return 0.0
    return float(np.clip((w * yc * pc).sum() / tot / (sy * sp), -1, 1))


BUILTIN_METRICS = {
    'weighted_pearson_clip2': (_weighted_pearson_clip2, False),
    'r2':          (r2_score, False),
    'rmse':        (lambda y, p: np.sqrt(mean_squared_error(y, p)), True),
    'mae':         (mean_absolute_error, True),
    'accuracy':    (accuracy_score, False),
    'auc':         (_safe_roc_auc, False),
    'spearman':    (lambda y, p: float(spearmanr(y, p)[0]), False),
    'pearson':     (lambda y, p: float(pearsonr(y, p)[0]), False),
    'ci':          (_concordance_index, False),
    'f1_weighted': (lambda y, p: f1_score(y, p, average='weighted'), False),
    # Macro F1: the source metric of FI-2010 and LOBench. Higher is better.
    'f1_macro':    (lambda y, p: f1_score(y, p, average='macro'), False),
    # Daily rank correlation (IC): the source metric of Qlib CSI300 Alpha158
    # and MASTER. The Spearman correlation between prediction and label among
    # the samples of ONE period, averaged over the periods, so it needs each
    # scored sample's period. The two-argument contract has nowhere to carry a
    # third array, so the function reads the periods out of
    # kirby.registry.period_context, which `_period_rows` below opens around
    # every scoring call. With no context open it RAISES rather than pooling
    # every period into one correlation. Higher is better.
    'daily_ic':    (_daily_rank_correlation, False),
    # Uncentred R2, 1 - sum((y - p)^2) / sum(y^2): the source metric of the
    # corporate bond panel and the option panel. NOT sklearn's 'r2', which
    # divides by sum((y - mean(y))^2). Higher is better.
    'r2_uncentred': (_uncentred_r2, False),
    'mcc':         (matthews_corrcoef, False),
    # SAC: higher is better. CUT as an objective 2026-08-26; the name stays
    # so an old cached metric_name still resolves. Scorer is a guard.
    'sac':         (_sac_not_a_prediction_metric, False),
    # Each molecule's property predicted from its five nearest neighbours:
    # higher is better. Guard — scored on geometry, never on predictions
    # (see objective='similarity').
    'readacross':  (_sac_not_a_prediction_metric, False),
    # MCS structural fidelity: higher is better. Same guard, same reason
    # (see objective='struct_fid').
    'struct_fidelity': (_sac_not_a_prediction_metric, False),
}

class ImportanceFailed:
    """What the importance pre-pass stores for a method that failed on a fold.

    Per-series and per-time-step input only. An importance method that raised
    or ran out of its 20 minutes "gets no score, nothing partial is saved, and
    it is not retried for the rest of that search". Storing nothing is what
    leaves it to be recomputed inside every configuration, because
    `importance_cache.get((fold, method))` cannot tell "not precomputed" from
    "failed". This instance is the difference.

    Picklable, because importance_cache rides on the SearchResult.
    """

    __slots__ = ('method', 'fold_idx', 'error')

    def __init__(self, method: str, fold_idx: int, error: str):
        self.method = str(method)
        self.fold_idx = int(fold_idx)
        self.error = str(error)

    def __repr__(self) -> str:
        return (f'ImportanceFailed(method={self.method!r}, '
                f'fold_idx={self.fold_idx}, error={self.error!r})')

    def __reduce__(self):
        return (ImportanceFailed, (self.method, self.fold_idx, self.error))


# The metric functions that cannot be scored without each sample's period.
# kirby.registry.PERIOD_CONTEXT_METRICS holds the same list of NAMES; it cannot
# be read here, because importing registry at module scope is circular (see the
# note at the top of this file). _check_period_metric_names below compares the
# two the first time it is asked, so a name added on one side and not the other
# is caught instead of silently scored without its periods.
_PERIOD_AWARE_METRIC_NAMES = ('daily_ic',)
_PERIOD_AWARE_METRIC_FNS = tuple(
    BUILTIN_METRICS[_n][0] for _n in _PERIOD_AWARE_METRIC_NAMES
    if _n in BUILTIN_METRICS)
_PERIOD_NAMES_CHECKED = []


def _check_period_metric_names() -> None:
    """Raise if this file and kirby.registry disagree on which metrics need
    the periods. Runs once per process, on the first scoring call."""
    if _PERIOD_NAMES_CHECKED:
        return
    _PERIOD_NAMES_CHECKED.append(True)
    from kirby.registry import PERIOD_CONTEXT_METRICS
    if tuple(sorted(PERIOD_CONTEXT_METRICS)) != tuple(
            sorted(_PERIOD_AWARE_METRIC_NAMES)):
        raise RuntimeError(
            f"kirby.registry.PERIOD_CONTEXT_METRICS is "
            f"{tuple(PERIOD_CONTEXT_METRICS)} and find_best_hybrid's "
            f"_PERIOD_AWARE_METRIC_NAMES is {_PERIOD_AWARE_METRIC_NAMES}. A "
            f"metric that needs each sample's period must be in both: this "
            f"file opens the context, registry.py holds the metric.")


def _metric_reads_period(metric_fn) -> bool:
    """True when `metric_fn` is one of the metrics that needs the periods."""
    _check_period_metric_names()
    return any(metric_fn is _fn for _fn in _PERIOD_AWARE_METRIC_FNS)


@contextmanager
def _period_rows(periods, rows=None):
    """Make the periods of the rows about to be scored readable by the metric.

    `periods` is one period per sample of the WHOLE array being split (which
    for per-time-step input is `groups`, her "kirby should just expect
    groups"), and `rows` picks the rows of this fold. `periods=None` opens
    nothing, so the vector path runs exactly as it did: no context, and the
    only period-aware metric raises if a vector caller ever asks for it.

    Shaped like `_cache_root_override` above, and for the same reason: a
    metric is called as metric_fn(y_true, y_pred) at seven sites in this file
    and from sklearn's make_scorer, so a third array cannot be passed.
    """
    if periods is None:
        yield
        return
    from kirby.registry import period_context
    _check_period_metric_names()
    _p = np.asarray(periods)
    with period_context(_p if rows is None else _p[rows]):
        yield


# Objective modes for the hybrid search. 'predictive' = the classic
# fit-model-then-score-predictions objective. 'similarity' = select the hybrid
# whose geometry gives the best held-out ACTIVITY READ-ACROSS (scaffold-grouped
# kNN Spearman); the honest outer fold additionally reports MCS STRUCTURAL
# FIDELITY when structural pairs are supplied. 'similarity' fits NO downstream
# model.
#
# ---------------------------------------------------------------------------
# SAC IS CUT AS A SEARCH OBJECTIVE. CLOSED 2026-08-26 by the owner.
#
# SAC = Spearman between how far apart two molecules sit and how different
# their measured property is. The name still resolves so old configs raise a
# readable error instead of NameError; nothing selects it.
#
# The evidence on BOTH sides, so nobody reports either half as new:
#
#   AGAINST (f19, tests/results/f19_objective_scoring/, herg_ki + logd).
#   Picking by SAC scored worst of four on all three yardsticks on both
#   datasets. herg_ki held-out predictive 0.4659 where picking by read-across
#   got 0.7408 and picking by prediction got 0.7198.
#
#   FOR (SIM_OPTIMIZED_HYBRID_ANALYSIS_2026_07_10.md, 4 datasets, 3 seeds).
#   A SAC-picked hybrid had a lower neighbour-lie rate than the best single
#   representation on 4 of 4, and higher noise-detection precision by
#   neighbourhood consensus on 8 of 8 (+0.059 to +0.114 on the two ADME sets).
#   Dimension and budget confounds were tested and refuted.
#
# The owner weighed both and cut it. Do not re-derive this.
# ---------------------------------------------------------------------------
# The alloc_cache key the per-fold representation ranking is filed under
# when the objective is a geometry one. Not an evaluator name, so it can
# never collide with the (fold, evaluator) and (fold, evaluator, metric)
# keys the prediction pre-pass writes.
_GEOMETRY_RANK_KEY = '__geometry_rank__'

OBJECTIVE_PREDICTIVE = 'predictive'
OBJECTIVE_SIMILARITY_SAC = 'similarity_sac'   # CUT — see the block above
OBJECTIVE_SIMILARITY = 'similarity'
# Added 2026-08-27. Picks the feature subset whose distances best track MCS
# distance: how much two molecules the space calls close really do share atoms
# and bonds. Needs `structural_pairs` and `row_index`; raises without them.
OBJECTIVE_STRUCT_FID = 'struct_fid'
# Added 2026-09-03. Prediction scored as a CORRELATION -- Spearman for
# regression, 2*(AUROC - 0.5) for classification -- instead of the dataset's own
# metric. Identical in every other respect to OBJECTIVE_PREDICTIVE: a model is
# fitted and scored on held-out rows.
#
# WHY IT EXISTS. Inside a blend, prediction is already scored this way, because
# an RMSE cannot be averaged with two Spearman correlations. The plain
# 'predictive' objective is not. So in an objective-weight grid the prediction
# corner was measured in one quantity and every mixture containing prediction in
# another, and the corner was not the limit of its own edge: 'predict 1.00' and
# 'predict 0.75 + neighbour 0.25' differed both in the weights AND in what
# prediction meant. This name is that corner, on the mixtures' scale.
#
# It is scored through the blend machinery as {OBJECTIVE_PREDICTIVE: 1.0}, so it
# is that limit exactly -- same fold score, same budget split by the prediction
# CORRELATION, same cache identity rules. Mirrored in hybrid.py.
OBJECTIVE_PREDICTIVE_CORR = 'predictive_corr'
_VALID_OBJECTIVES = (OBJECTIVE_PREDICTIVE, OBJECTIVE_PREDICTIVE_CORR,
                     OBJECTIVE_SIMILARITY, OBJECTIVE_STRUCT_FID)

# ---------------------------------------------------------------------------
# BLENDED OBJECTIVES — all three components, on ONE scale
#
# An objective may be a name, or a dict of names to weights:
#
#     objective={'predictive': 0.5, 'similarity': 0.25, 'struct_fid': 0.25}
#
# Each fold's blend score is the WEIGHTED MEAN of its components on that fold.
# For a mean to mean anything the components have to share a scale, and the
# dataset's own metric does not: RMSE on seven of the eight molecular sets
# against two Spearman correlations. So inside a blend ONLY, prediction is
# scored as a correlation between predicted and true on the same held-out rows —
# Spearman for regression, 2*(AUROC - 0.5) for classification, which puts chance
# at 0 the way a correlation does. All three components are then bounded in
# [-1, 1], higher-is-better, on the same rows.
#
# The plain objective='predictive' is UNTOUCHED and still scores the dataset's
# own metric. Nothing outside a blend changes.
#
# Why a weighted mean and not a rank across configurations: a rank would make a
# hybrid's score depend on which OTHER hybrids happened to be in the grid, so
# adding a configuration could change the winner among the others.
#
# The budget split is a weighted mean of the same three component scores, for
# the same reason. It used to rank the representations against each other first
# and blend the RANKS; that stopped on 2026-09-10 (owner's decision,
# FRAMEWORK_FINALIZATION.md 4), because ranking throws away how far apart two
# representations are and made the corner of the weight triangle disagree with
# the plain objective that sits at it.
# ---------------------------------------------------------------------------

# Which recorded number each blendable component SELECTS on. Every run records
# all of them; this says which one each component reads.
#   'predictive_corr' is the correlation form described above, NOT the dataset's
#   own metric (which is recorded separately under 'predictive').
_BLEND_COMPONENT_KEY = {
    OBJECTIVE_PREDICTIVE: 'predictive_corr',
    OBJECTIVE_SIMILARITY: 'readacross',
    OBJECTIVE_STRUCT_FID: 'struct_fidelity',
}
# The subset scored with NO downstream model.
_GEOMETRY_PRIMARY_KEY = {
    OBJECTIVE_SIMILARITY: 'readacross',
    OBJECTIVE_STRUCT_FID: 'struct_fidelity',
}
# Which recorded number a PLAIN (non-dict) objective selects on. The two
# geometry names plus 'predictive_corr', which fits a model and then reads the
# correlation. 'predictive' is absent on purpose: it is scored by the dataset's
# own metric_fn, not by a key out of the fold's metric dict.
_PLAIN_PRIMARY_KEY = dict(_GEOMETRY_PRIMARY_KEY)
_PLAIN_PRIMARY_KEY[OBJECTIVE_PREDICTIVE_CORR] = 'predictive_corr'


# Every number recorded for a winner on each outer test fold, whichever
# objective picked it. 'predictive' is the dataset's own metric;
# 'predictive_corr' is the correlation form a blend uses, kept alongside so a
# blend's own score can be read back as the weighted mean of its components.
_SIDE_METRIC_KEYS = ('predictive', 'predictive_corr', 'readacross',
                     'struct_fidelity')


def _is_geometry_objective(obj) -> bool:
    """True for the objectives scored on rep-space GEOMETRY (no model fit).

    'similarity' (nearest-neighbour activity) and 'struct_fid' (MCS) qualify,
    and so does a dict blending ONLY those two. A blend containing 'predictive'
    does not: something has to fit the model that produces its correlation.
    Centralises the 'no downstream model' gates."""
    if isinstance(obj, dict):
        return bool(obj) and all(k in _GEOMETRY_PRIMARY_KEY for k in obj)
    return obj in _GEOMETRY_PRIMARY_KEY


def _is_blend_objective(obj) -> bool:
    """True when the objective is scored by the BLEND machinery.

    Every dict, plus 'predictive_corr', which is the one-component blend
    {predictive: 1.0} under a name. What this gates is the budget split: these
    rank the representations against each other, so a precomputed per-
    representation score under some other quantity must not be used.
    """
    return isinstance(obj, dict) or obj == OBJECTIVE_PREDICTIVE_CORR


def _blend_needs_model(obj) -> bool:
    """True when a blend has a prediction component, so a model must be fitted.

    Distinct from `not _is_geometry_objective`: a plain 'predictive' objective
    also fits a model, but it is scored by the dataset's own metric, not by the
    correlation form a blend uses.
    """
    return ((isinstance(obj, dict) and OBJECTIVE_PREDICTIVE in obj)
            or obj == OBJECTIVE_PREDICTIVE_CORR)


def _prediction_correlation(y_true, y_pred, task_type) -> float:
    """Prediction quality as a correlation, so it can be blended.

    Regression: Spearman between predicted and true.
    Classification: 2 * (AUROC - 0.5), which is 0 at chance and 1 at perfect,
    matching a correlation's zero point and upper bound.

    NEVER used for a plain objective='predictive' — that keeps the dataset's own
    metric. This exists only so a blend has three numbers on one scale.
    """
    try:
        if task_type == 'classification':
            auc = _safe_roc_auc(y_true, y_pred)
            return float(2.0 * (float(auc) - 0.5)) if np.isfinite(auc) else float('nan')
        rho, _ = spearmanr(y_true, y_pred)
        return float(rho) if np.isfinite(rho) else float('nan')
    except Exception:
        return float('nan')


# What a one-component blend collapses to. Each component alone, under the name
# the engine scores that component by.
_SINGLE_COMPONENT_OBJECTIVE = {
    OBJECTIVE_PREDICTIVE: OBJECTIVE_PREDICTIVE_CORR,
    OBJECTIVE_SIMILARITY: OBJECTIVE_SIMILARITY,
    OBJECTIVE_STRUCT_FID: OBJECTIVE_STRUCT_FID,
}


def _validate_blend_objective(objective: dict) -> dict:
    """Check a dict objective and return it with weights summing to 1.

    Mirrors kirby.hybrid.normalise_objective, which hybrid.py keeps its own copy
    of so it need not import this module. Change one, change both.

    Normalising here means {'similarity': 3, 'struct_fid': 1} and
    {'similarity': 0.75, 'struct_fid': 0.25} are the SAME objective, so they
    produce one cache entry rather than two that disagree.
    """
    if not objective:
        raise ValueError(
            "find_best_hybrid: objective={} is empty. A blend needs at least "
            f"one of {tuple(_BLEND_COMPONENT_KEY)} with a positive weight.")
    bad = [k for k in objective if k not in _BLEND_COMPONENT_KEY]
    if bad:
        raise ValueError(
            f"find_best_hybrid: objective blends {bad}, which cannot be "
            f"blended. Blendable components are {tuple(_BLEND_COMPONENT_KEY)}.")
    nonpos = {k: v for k, v in objective.items() if not float(v) > 0}
    if nonpos:
        raise ValueError(
            f"find_best_hybrid: objective has non-positive weights {nonpos}. "
            "Drop a component instead of weighting it zero, so the stored "
            "metric name says which components actually scored the run.")
    if len(objective) == 1:
        # A one-component "blend" is that component. Returning the plain name
        # keeps it on ONE cache entry instead of two names for identical work.
        # {'predictive': 1.0} lands on 'predictive_corr', NOT on 'predictive':
        # a weight of 1.0 on prediction is the limit of the mixtures, and every
        # mixture scores prediction as a correlation. Sending it to the
        # dataset's own metric instead made the weight 1.0 point discontinuous
        # with 0.99. Nothing in the repo passed a one-component dict when this
        # changed on 2026-09-03.
        return _SINGLE_COMPONENT_OBJECTIVE[next(iter(objective))]
    total = float(sum(float(v) for v in objective.values()))
    return {k: float(v) / total for k, v in sorted(objective.items())}


def _objective_needs_pairs(objective) -> bool:
    """True when scoring this objective requires MCS pairs and row numbers."""
    if isinstance(objective, dict):
        return OBJECTIVE_STRUCT_FID in objective
    return objective == OBJECTIVE_STRUCT_FID


def _objective_metric_name(objective) -> str:
    """Metric name stored in cached metadata and used in cache filenames.

    Two different blends must never share a name — same filename, different
    quantity, and the second run silently reads the first one's answer.
    """
    if isinstance(objective, dict):
        parts = [f'{k}{v:g}' for k, v in sorted(objective.items())]
        return 'blend_' + '_'.join(parts)
    return _PLAIN_PRIMARY_KEY[objective]


def _blend_score(objective, metrics) -> float:
    """The score an objective SELECTS on, out of the numbers recorded on a fold.

    `metrics` is the dict built by the fold scorer. A missing key means the
    quantity was not computable on this fold (too few MCS pairs, no groups), and
    returns NaN — the same thing the caller saw before any of this was recorded.

    A dict `objective` is a blend: the weighted mean of its components. Any
    missing component makes the whole blend NaN rather than silently scoring the
    run on whichever part survived.
    """
    if isinstance(objective, dict):
        total = float(sum(objective.values()))
        acc = 0.0
        for name, w in objective.items():
            v = metrics.get(_BLEND_COMPONENT_KEY[name])
            if v is None or not np.isfinite(v):
                return float('nan')
            acc += float(w) * float(v)
        return acc / total if total else float('nan')
    v = metrics.get(_PLAIN_PRIMARY_KEY.get(objective))
    return float('nan') if v is None else float(v)


# Old name, kept so nothing that imported it breaks mid-refactor.
_geometry_primary = _blend_score


def _similarity_objective_score(X_val_s, y_val, is_clf, seed=42) -> float:
    """SAC (higher-is-better). NO LONGER CALLED — kept as the record.

    SAC was cut as a search objective on 2026-08-26; see the block above
    OBJECTIVE_PREDICTIVE for the evidence on both sides. Nothing in the search
    calls this. It stays so the quantity remains readable and so a future study
    that wants to REPORT SAC (rather than select by it) has one definition.

    Scores the held-out fold geometry: Spearman correlation between pairwise
    rep-space distance and pairwise activity difference (SAC). No model is fit —
    this is a pure function of the (already-scaled) embedding and the labels.

    Reuses the canonical scalable SAC in
    kirby.utils.noise_mitigation_methods (single source of truth). Returns a
    finite float; degenerate folds (constant distances/labels) score 0.0.
    """
    from kirby.utils.noise_mitigation_methods import (
        similarity_activity_correlation_scalable,
    )
    y_arr = np.asarray(y_val)
    if len(y_arr) < 3:
        return 0.0
    try:
        return similarity_activity_correlation_scalable(
            np.asarray(X_val_s), y_arr, is_clf=is_clf, seed=seed)
    except Exception:
        return 0.0


def _geometry_fold_mean(fold_scores):
    """Mean over the folds where the geometry score was DEFINED.

    A geometry score is NaN when the correlation could not be formed on that
    fold. np.mean would turn one such fold into a NaN for the whole
    representation, and NaN never loses a Python max(), so that representation
    would then win the budget split. Returns (mean, n_defined, n_total); the
    mean is NaN only when NO fold was defined.
    """
    vals = np.asarray([float(v) for v in (fold_scores or [])], dtype=np.float64)
    n_total = int(vals.size)
    finite = np.isfinite(vals)
    n_def = int(finite.sum())
    if n_def == 0:
        return float('nan'), 0, n_total
    return float(vals[finite].mean()), n_def, n_total


def _readacross_objective_score(X_val_s, y_val, groups_val, is_clf=False,
                                seed=42, metric=None) -> float:
    """Activity read-across objective (higher-is-better) for objective='similarity'.

    Builds the held-out fold's pairwise distance matrix from the
    (already-scaled) embedding and scores how activity-coherent its
    neighbourhoods are via scaffold-grouped, distance-weighted kNN read-across
    (continuous MODI in its regression form): the Spearman correlation between
    the kNN-predicted and true labels. No downstream model is fit.

    ★ CLASSIFICATION (is_clf=True) returns 2*(AUROC - 0.5). The neighbour
    prediction on a binary label is the distance-weighted fraction of the 5
    neighbours in class 1, so AUROC reads it directly and no cut-off is
    invented. This REORDERS NOTHING -- on a binary label Spearman against a 0/1
    truth is AUROC up to a monotone rescale (measured on herg, 45 candidate
    spaces: rank agreement rho=+1.000, 2 of 990 pairwise orderings differed and
    both were ties). It fixes the ZERO POINT, which matters because this score
    is what the budget split divides by and what a blend mixes with a prediction
    score: a correlation is 0 at chance, AUROC is 0.5.

    ★ The is_clf flag was accepted and IGNORED before 2026-09-09, so a
    classification run scored the same Spearman a regression run did and sat on
    a scale whose chance point was wrong for the blend it fed.

    ★ Kept in step with kirby.utils.noise_mitigation_methods.activity_readacross,
    which the BUDGET SPLIT calls through hybrid._score_component. If only one of
    the two changes, the score a configuration is judged by stops agreeing with
    the score its budget is split by.

    ★ `metric` is which pairwise distance the neighbours are found under. None
    (the default) reads kirby.similarity.distance_config.get_distance_metric(),
    which is manhattan unless --distance-metric or KIRBY_DISTANCE_METRIC says
    otherwise. Until 2026-09-20 this function took no metric at all and wrote
    out the Gram-matrix form of Euclidean by hand, so a search whose whole
    purpose is picking features whose distance predicts activity from five
    nearest neighbours picked them under Euclidean whatever the run was
    launched with. The 'euclidean' branch below still uses that hand-written
    Gram form rather than cdist, so every number computed before that date is
    reproduced bit-for-bit by asking for euclidean.

    MODI (Golbraikh/Muratov/Tropsha, JCIM 2014) is the published name for this
    measurement and was the alternative. It was not taken: it discards the
    graded fraction for a hard 1-nearest-neighbour class match, reordered about
    one pair in eleven on herg, and still needs re-centring off 0.5.

    Re-implemented here (src must not import from tests/) from the reference
    tests/experiments/similarity_metrics/simeval.eval_knn_readacross — keep the
    two in sync.

    Returns NaN when the correlation is UNDEFINED — fewer than 10 held-out rows,
    fewer than 2 scaffold groups, constant labels, constant predictions, no
    groups supplied, or an exception. Until 2026-08-27 every one of those
    returned 0.0, which is also what a computed correlation of zero looks like,
    so a fold that could not be scored was indistinguishable from a
    representation with no neighbourhood structure at all.

    NaN NEVER LOSES A PYTHON max(). Every caller that averages or ranks these
    must use np.nanmean and must skip non-finite entries.
    """
    from sklearn.model_selection import GroupKFold
    from sklearn.neighbors import KNeighborsRegressor
    # The SAME builder the budget split uses, so the score a configuration is
    # judged by and the score its budget is split by cannot come from two
    # different coefficients.
    from kirby.utils.noise_mitigation_methods import (
        neighbour_distance_matrix as _pairwise_objective_distance)
    X = np.asarray(X_val_s, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.float64).ravel()
    n = len(y)
    if n < 10 or X.shape[0] != n:
        return float('nan')
    if groups_val is None:
        return float('nan')
    g = np.asarray(groups_val).ravel()
    n_groups = len(np.unique(g))
    if n_groups < 2:
        return float('nan')
    try:
        D = _pairwise_objective_distance(X, metric)
        n_splits = min(5, n_groups)
        gkf = GroupKFold(n_splits=n_splits)
        preds = np.full(n, np.nan)
        for tr, te in gkf.split(np.arange(n), y, g):
            kk = min(5, len(tr))
            if kk < 1:
                continue
            m = KNeighborsRegressor(n_neighbors=kk, weights='distance',
                                    metric='precomputed')
            m.fit(D[np.ix_(tr, tr)], y[tr])
            preds[te] = m.predict(D[np.ix_(te, tr)])
        ok = np.isfinite(preds)
        if ok.sum() < 3 or np.std(y[ok]) == 0 or np.std(preds[ok]) == 0:
            return float('nan')
        if is_clf:
            if len(np.unique(y[ok])) != 2:
                # Multiclass: the neighbour prediction is a mean of class
                # indices, not a score for any one class, and AUROC would need a
                # one-vs-rest scheme this scorer does not define. NaN, which
                # every caller already skips, rather than a number that means
                # nothing.
                return float('nan')
            auc = _safe_roc_auc(y[ok].astype(int), preds[ok])
            return (float(2.0 * (float(auc) - 0.5)) if np.isfinite(auc)
                    else float('nan'))
        rho, _ = spearmanr(preds[ok], y[ok])
        return float(rho) if np.isfinite(rho) else float('nan')
    except Exception:
        return float('nan')


def _partial_spearman(a, b, control):
    """Spearman(a, b) with the rank-linear effect of `control` removed from both.

    Ranks all three, regresses the ranks of a and of b on the ranks of control,
    and correlates the residuals. Returns NaN when any input is constant.
    """
    from scipy.stats import rankdata
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(control)
    if np.std(ra) == 0 or np.std(rb) == 0 or np.std(rc) == 0:
        return float('nan')
    A = np.column_stack([np.ones_like(rc), rc])
    try:
        resid_a = ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]
        resid_b = rb - A @ np.linalg.lstsq(A, rb, rcond=None)[0]
    except np.linalg.LinAlgError:
        return float('nan')
    if np.std(resid_a) == 0 or np.std(resid_b) == 0:
        return float('nan')
    rho, _ = spearmanr(resid_a, resid_b)
    return float(rho) if np.isfinite(rho) else float('nan')


def _structural_fidelity_scores(X_sub_s, sub_idx_global, structural_pairs) -> dict:
    """Both structural-fidelity numbers for one fold.

    Returns {'struct_fidelity': float, 'struct_fidelity_size_controlled': float,
             'struct_fidelity_n_pairs': int}.

    'struct_fidelity' is the original quantity and its value is unchanged:
    Spearman between the hybrid's row-pair Euclidean distance and MCS distance.

    'struct_fidelity_size_controlled' is the same correlation with the pair's
    COMBINED HEAVY-ATOM COUNT partialled out of both sides. MCS distance is
    1 - shared/(a + b - shared), so it rises with how big the two molecules are
    together, and so does a Euclidean distance over count and descriptor blocks.
    Measured 2026-08-26 on the study's own cached pairs: Spearman(MCS distance,
    atoms_i + atoms_j) is 0.53 on herg_ki and 0.44 on logd, and removing it
    moves ecfp4:euclidean from 0.507 to 0.218 on herg_ki while
    ecfp4_count:tanimoto moves from 0.107 to 0.169 — they change places.
    Removing the size DIFFERENCE instead changes almost nothing (0.507 -> 0.506).

    NaN for the controlled number when the pair set carries no 'n_atoms' array
    (written before 2026-08-27) — unavailable, never silently uncontrolled.

    It is REPORTED ONLY. Nothing selects or ranks on it.
    """
    nan = float('nan')
    out = {'struct_fidelity': nan, 'struct_fidelity_size_controlled': nan,
           'struct_fidelity_n_pairs': 0}
    if structural_pairs is None or sub_idx_global is None:
        return out
    try:
        I = np.asarray(structural_pairs['I']).astype(int)
        J = np.asarray(structural_pairs['J']).astype(int)
        mcs = np.asarray(structural_pairs['mcs'], dtype=np.float64)
    except Exception:
        return out
    g = np.asarray(sub_idx_global).ravel().astype(np.int64)
    if g.size == 0:
        return out
    pos = np.full(int(g.max()) + 1, -1, dtype=np.int64)
    pos[g] = np.arange(g.size, dtype=np.int64)
    in_range_i = (I >= 0) & (I < pos.size)
    in_range_j = (J >= 0) & (J < pos.size)
    li = np.where(in_range_i, pos[np.clip(I, 0, pos.size - 1)], -1)
    lj = np.where(in_range_j, pos[np.clip(J, 0, pos.size - 1)], -1)
    mask = (li >= 0) & (lj >= 0)
    n_pairs = int(mask.sum())
    out['struct_fidelity_n_pairs'] = n_pairs
    if n_pairs < 10:
        return out
    X = np.asarray(X_sub_s, dtype=np.float64)
    dist = np.linalg.norm(X[li[mask]] - X[lj[mask]], axis=1)
    m = mcs[mask]
    if np.std(dist) == 0 or np.std(m) == 0:
        return out
    rho, _ = spearmanr(dist, m)
    out['struct_fidelity'] = float(rho) if np.isfinite(rho) else nan

    na = structural_pairs.get('n_atoms') if hasattr(structural_pairs, 'get') \
        else (structural_pairs['n_atoms'] if 'n_atoms' in structural_pairs else None)
    if na is None:
        return out
    na = np.asarray(na, dtype=np.float64)
    ii, jj = I[mask], J[mask]
    if ii.size == 0 or int(max(ii.max(), jj.max())) >= na.size:
        return out
    size_sum = na[ii] + na[jj]
    finite = np.isfinite(size_sum)
    if int(finite.sum()) < 10:
        return out
    out['struct_fidelity_size_controlled'] = _partial_spearman(
        dist[finite], m[finite], size_sum[finite])
    return out


def _structural_fidelity_score(X_sub_s, sub_idx_global, structural_pairs) -> float:
    """MCS structural-fidelity metric for objective='similarity' (higher-better).

    Spearman correlation between the hybrid's row-pair rep-space Euclidean
    distance and the precomputed MCS distance, over the structural pairs whose
    BOTH endpoints fall inside this fold. `structural_pairs` is a dict-like with
    integer arrays 'I','J' (indices into the FULL dataset row order) and 'mcs'.
    `sub_idx_global` are the GLOBAL indices of the rows in `X_sub_s` (in row
    order), so pairs can be remapped to fold-local positions.

    Re-implemented from tests/experiments/similarity_metrics/structural_yardstick
    (d_euclidean row-pair form + spearmanr vs mcs). Returns NaN when pairs are
    absent or fewer than ~10 survive the fold (not statistically meaningful),
    signalling 'skip structure'.
    """
    if structural_pairs is None or sub_idx_global is None:
        return float('nan')
    try:
        I = np.asarray(structural_pairs['I']).astype(int)
        J = np.asarray(structural_pairs['J']).astype(int)
        mcs = np.asarray(structural_pairs['mcs'], dtype=np.float64)
    except Exception:
        return float('nan')
    # Remap whole-dataset row numbers to positions in this fold, through an
    # inverse-index array rather than a dict and two comprehensions. Under
    # objective='struct_fid' this runs once per representation in the budget
    # split, once per allocation trial, and once per configuration per fold, so
    # a Python loop over every pair lands in the innermost path of the search.
    g = np.asarray(sub_idx_global).ravel().astype(np.int64)
    if g.size == 0:
        return float('nan')
    pos = np.full(int(g.max()) + 1, -1, dtype=np.int64)
    pos[g] = np.arange(g.size, dtype=np.int64)
    # A pair endpoint numbered beyond this fold's highest row simply is not in
    # the fold; clip the lookup and let the -1 mask drop it.
    in_range_i = (I >= 0) & (I < pos.size)
    in_range_j = (J >= 0) & (J < pos.size)
    li = np.where(in_range_i, pos[np.clip(I, 0, pos.size - 1)], -1)
    lj = np.where(in_range_j, pos[np.clip(J, 0, pos.size - 1)], -1)
    mask = (li >= 0) & (lj >= 0)
    if int(mask.sum()) < 10:
        return float('nan')
    X = np.asarray(X_sub_s, dtype=np.float64)
    a = X[li[mask]]
    b = X[lj[mask]]
    dist = np.linalg.norm(a - b, axis=1)
    m = mcs[mask]
    if np.std(dist) == 0 or np.std(m) == 0:
        return float('nan')
    rho, _ = spearmanr(dist, m)
    return float(rho) if np.isfinite(rho) else float('nan')


# The full classic metric set stored per result. Ranking still uses
# the single designated metric (score_mean); these are stored ALONGSIDE so a
# result is self-describing. The designated metric is added on top of this set
# by the caller (so a non-classic ranking metric like spearman/ci/mcc is always
# present in the row too).
REGRESSION_METRIC_SET = ('r2', 'mae', 'mse', 'rmse')
CLASSIFICATION_METRIC_SET = ('accuracy', 'balanced_accuracy', 'precision',
                             'recall', 'f1', 'roc_auc')


def _compute_classic_metrics(model, X_val_s, y_val, y_pred, task_type, *,
                             primary_auc=None) -> Dict[str, float]:
    """Compute the full classic metric set for one fold.

    Regression uses the continuous `y_pred`. Classification re-predicts labels
    (and probabilities for roc_auc) from the fitted `model`. Each metric is
    independently guarded — a metric that can't be computed on this fold (e.g.
    roc_auc with one class present) is omitted rather than failing the fold.
    """
    out: Dict[str, float] = {}
    if primary_auc is not None:
        out['roc_auc'] = _ranking.checked_auc(primary_auc)
    try:
        if task_type == 'classification':
            y_lab = model.predict(X_val_s)
            for name, fn in (
                ('accuracy', lambda: accuracy_score(y_val, y_lab)),
                ('balanced_accuracy', lambda: balanced_accuracy_score(y_val, y_lab)),
                ('precision', lambda: precision_score(y_val, y_lab, average='weighted', zero_division=0)),
                ('recall', lambda: recall_score(y_val, y_lab, average='weighted', zero_division=0)),
                ('f1', lambda: f1_score(y_val, y_lab, average='weighted', zero_division=0)),
            ):
                try:
                    out[name] = float(fn())
                except Exception:
                    pass
            # roc_auc needs scores/probabilities, and at least 2 classes present.
            if primary_auc is not None:
                return out
            try:
                if hasattr(model, 'predict_proba'):
                    y_score = model.predict_proba(X_val_s)
                    if y_score.shape[1] == 2:
                        y_score = y_score[:, 1]
                elif hasattr(model, 'decision_function'):
                    y_score = model.decision_function(X_val_s)
                else:
                    y_score = None
                if y_score is not None and len(np.unique(y_val)) >= 2:
                    out['roc_auc'] = float(_safe_roc_auc(y_val, y_score))
            except Exception:
                pass
        else:
            for name, fn in (
                ('r2', lambda: r2_score(y_val, y_pred)),
                ('mae', lambda: mean_absolute_error(y_val, y_pred)),
                ('mse', lambda: mean_squared_error(y_val, y_pred)),
                ('rmse', lambda: float(np.sqrt(mean_squared_error(y_val, y_pred)))),
            ):
                try:
                    out[name] = float(fn())
                except Exception:
                    pass
    except Exception:
        pass
    return out


def _aggregate_fold_metrics(fold_metric_dicts: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Mean/std each metric across folds → {metric: {'mean':.., 'std':..}}.

    A metric is aggregated over only the folds where it was computable, so a
    metric missing on some folds still reports a mean over the rest.
    """
    if not fold_metric_dicts:
        return {}
    names = set()
    for d in fold_metric_dicts:
        names.update(d.keys())
    agg: Dict[str, Dict[str, float]] = {}
    for name in sorted(names):
        vals = [d[name] for d in fold_metric_dicts
                if name in d and d[name] is not None and np.isfinite(d[name])]
        if vals:
            agg[name] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
    return agg


def _resolve_metric(metric) -> Tuple[Callable, bool]:
    """Return (scorer_fn, lower_is_better).

    Accepts:
    - str: lookup in BUILTIN_METRICS
    - callable: assume metric(y_true, y_pred), higher is better
    - tuple (callable, lower_is_better): explicit specification
    """
    if isinstance(metric, str):
        # 'blend_similarity0.75_struct_fid0.25' and friends are minted per run
        # by _objective_metric_name, so they cannot be table entries. Same
        # guard, same direction as the two geometry names they blend.
        if metric.startswith('blend_'):
            return _sac_not_a_prediction_metric, False
        if metric not in BUILTIN_METRICS:
            raise ValueError(
                f"Unknown metric '{metric}'. "
                f"Available: {list(BUILTIN_METRICS.keys())}"
            )
        return BUILTIN_METRICS[metric]

    if isinstance(metric, tuple) and len(metric) == 2:
        return metric[0], metric[1]

    if callable(metric):
        return metric, False

    raise TypeError(f"metric must be str, callable, or (callable, bool). Got {type(metric)}")


def _score_to_comparable(raw_score: float, lower_is_better: bool) -> float:
    """Convert a raw score so that higher is always better (for comparisons)."""
    return -raw_score if lower_is_better else raw_score


# Keys that sit in baselines[rep] beside the per-model scores and are NOT scores.
# 'dimension_scored' holds a FEATURE COUNT (500, or 200 under 1000 rows) written at
# _evaluate_baselines for any representation wider than HIGH_DIM_FILTER_THRESHOLD.
# It used to pass every filter below: on a higher-is-better metric max() then
# returned 500 and that representation outranked everything, while on rmse min()
# ignored it — the same line right on half the roster and wrong on the other half.
# Added 2026-09-10 (metric-direction audit).
_BASELINE_NON_SCORE_KEYS = ('dimension', 'dimension_scored', '_secondary')



def _get_xgb_regressor():
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=100, colsample_bytree=0.5,
                            random_state=42, n_jobs=-1, verbosity=0)
    except ImportError:
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=100, max_features='sqrt',
                                     random_state=42, n_jobs=-1)


def _get_xgb_classifier():
    try:
        # Classes renumbered to 0..K-1 before the fit and turned back into the
        # caller's own labels after the predict (Adelaide's "yes", 2026-12-14),
        # because xgboost 2.x raises on any other label set. On 0/1 labels the
        # renumbering is the identity, so every registered classification
        # dataset's predictions and probabilities are unchanged. See
        # kirby.hybrid.xgb_classifier_renumbering_classes.
        from kirby.hybrid import xgb_classifier_renumbering_classes
        return xgb_classifier_renumbering_classes(
            n_estimators=100, colsample_bytree=0.5,
            random_state=42, n_jobs=-1, verbosity=0)
    except ImportError:
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, max_features='sqrt',
                                      random_state=42, n_jobs=-1)


def _get_lgbm_regressor():
    try:
        from kirby.hybrid import lgbm_n_jobs
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=100, random_state=42, n_jobs=lgbm_n_jobs(), verbose=-1)
    except ImportError:
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=100, max_features='sqrt',
                                     random_state=42, n_jobs=-1)


def _get_lgbm_classifier():
    try:
        from kirby.hybrid import lgbm_n_jobs
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100, random_state=42, n_jobs=lgbm_n_jobs(), verbose=-1)
    except ImportError:
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, max_features='sqrt',
                                      random_state=42, n_jobs=-1)


def _get_lgbm_huber_regressor():
    """LightGBM under the Huber loss instead of squared error.

    The gradient is clipped once a molecule's residual passes alpha, so one
    badly wrong activity value pulls the fit by a bounded amount rather than by
    its squared error. Everything else matches _get_lgbm_regressor above, so the
    pair differs in the loss and in nothing else.

    It costs nothing. Measured 2026-09-23, one fit, 500 dense Gaussian features,
    seconds, squared error against huber:
          448 molecules   12.85   13.17    1.02x
        2,000 molecules   54.49   67.76    1.24x
        5,000 molecules   77.91   69.85    0.90x
    """
    try:
        from kirby.hybrid import lgbm_n_jobs
        from lightgbm import LGBMRegressor
        return LGBMRegressor(objective='huber', n_estimators=100,
                             random_state=42, n_jobs=lgbm_n_jobs(), verbose=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        # Not silently the squared-error forest _get_lgbm_regressor falls back
        # to: a model named for its robust loss must not quietly become one
        # without it. HistGradientBoosting carries an absolute_error loss.
        return HistGradientBoostingRegressor(loss='absolute_error',
                                             random_state=42)


def _robust_loss_classifier(name, loss_name):
    """Every robust-loss entry here is regression only, and says so.

    Huber and absolute error are losses on a NUMBER. There is no halfway point
    between two nominal classes for a residual to be large in, so neither
    LGBMClassifier nor RandomForestClassifier accepts them. _resolve_models
    reaches DEFAULT_MODELS[name]['classifier']() directly, so the entry has to
    exist; it raises rather than handing back the ordinary classifier, which
    would file a squared-error result under a robust-loss name.
    """
    def _raise():
        raise ValueError(
            f"{name!r} is a regression-only model: {loss_name} is a loss on a "
            f"number and has no classification form. Use 'lightgbm' or 'rf' for "
            f"a classification task.")
    return _raise


def _get_catboost_regressor():
    try:
        from catboost import CatBoostRegressor
        return CatBoostRegressor(
            iterations=500, learning_rate=0.1, depth=6, verbose=0,
            random_seed=42)
    except ImportError:
        return _get_lgbm_regressor()


def _get_catboost_classifier():
    try:
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=500, learning_rate=0.1, depth=6, verbose=0,
            random_seed=42)
    except ImportError:
        return _get_lgbm_classifier()


def _gp_rbf_white(length_scale=1.0):
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    return (RBF(length_scale=length_scale, length_scale_bounds=(1e-3, 1e5))
            + WhiteKernel(noise_level_bounds=(1e-5, 1e2)))


from sklearn.gaussian_process import GaussianProcessRegressor as _SkGPR


class WidthScaledGPR(_SkGPR):
    """GaussianProcessRegressor whose RBF length scale STARTS at
    sqrt(number of features) on every fit (2026-10-08).

    A start of 1 failed on wide inputs: scaled rows with 1,000+ features
    sit ~sqrt(2d) = 45 apart, every kernel value between different rows
    is ~exp(-1000) = 0, the likelihood is flat there and L-BFGS never
    moves. Only a lucky random restart escaped, so whether the fit worked
    depended on random_state, and a stuck fit predicts the training mean
    for every held-out row (spearman NaN). Reproduced on abagym_Ang2
    antiberty/abroberta_cdr: seed 42 fit, seeds 43 and 44 stuck on all
    5 folds. Starting at sqrt(d) gave the same length scale on all three
    seeds and left already-good fits unchanged. Bounds, restarts, noise,
    alpha and normalize_y are as before."""

    def fit(self, X, y):
        d = int(np.asarray(X).shape[1]) if np.ndim(X) == 2 else 1
        self.kernel = _gp_rbf_white(length_scale=float(np.sqrt(max(d, 1))))
        return super().fit(X, y)


def _get_gp_regressor():
    # normalize_y=True centers targets so LBFGS starts near the optimum;
    # alpha=1e-6 regularizes Cholesky on ill-conditioned kernels.
    # Widened kernel bounds let the optimizer escape poor initial length_scale
    # on high-dimensional rep inputs without being clipped at the defaults.
    # The length scale starts at sqrt(features) at fit time (WidthScaledGPR).
    return WidthScaledGPR(
        kernel=_gp_rbf_white(),
        n_restarts_optimizer=3,
        normalize_y=True,
        alpha=1e-6,
        random_state=42)


def _get_gp_classifier():
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF
    return GaussianProcessClassifier(kernel=RBF(), random_state=42)


class TanimotoKernel(__import__('sklearn.gaussian_process.kernels',
                                fromlist=['Kernel']).Kernel):
    """Tanimoto (Jaccard) kernel for binary fingerprint vectors.

    k(x, x') = <x, x'> / (||x||^2 + ||x'||^2 - <x, x'>)

    Returns 1 for identical non-zero vectors, 0 for zero vectors.
    No learnable hyperparameters.
    """

    def __init__(self):
        super().__init__()

    def __call__(self, X, Y=None, eval_gradient=False):
        X = np.asarray(X, dtype=np.float64)
        if Y is None:
            Y = X
        else:
            Y = np.asarray(Y, dtype=np.float64)

        XY = X @ Y.T
        X_sq = np.sum(X ** 2, axis=1)
        Y_sq = np.sum(Y ** 2, axis=1)

        # denom[i,j] = ||x_i||^2 + ||y_j||^2 - <x_i, y_j>
        denom = X_sq[:, None] + Y_sq[None, :] - XY
        K = np.where(denom > 0, XY / denom, 0.0)

        if eval_gradient:
            return K, np.empty((X.shape[0], Y.shape[0], 0))
        return K

    def diag(self, X):
        X = np.asarray(X, dtype=np.float64)
        norms = np.sum(X ** 2, axis=1)
        return np.where(norms > 0, 1.0, 0.0)

    def is_stationary(self):
        return False

    @property
    def hyperparameter_names(self):
        return []

    @property
    def theta(self):
        return np.empty(0)

    @theta.setter
    def theta(self, value):
        pass

    @property
    def bounds(self):
        return np.empty((0, 2))

    def clone_with_theta(self, theta):
        return TanimotoKernel()


def _get_dnn_regressor():
    from kirby.models.dnn import DNNRegressor
    return DNNRegressor()


def _get_dnn_classifier():
    from kirby.models.dnn import DNNClassifier
    return DNNClassifier()


def _get_cnn_regressor():
    from kirby.models.cnn import CNNRegressor
    return CNNRegressor()


def _get_cnn_classifier():
    from kirby.models.cnn import CNNClassifier
    return CNNClassifier()


DEFAULT_MODELS = {
    'rf': {
        'regressor': lambda: __import__('sklearn.ensemble', fromlist=['RandomForestRegressor']).RandomForestRegressor(
            n_estimators=100, max_features='sqrt', random_state=42, n_jobs=-1),
        'classifier': lambda: __import__('sklearn.ensemble', fromlist=['RandomForestClassifier']).RandomForestClassifier(
            n_estimators=100, max_features='sqrt', random_state=42, n_jobs=-1),
        'tier': 'fast',
    },
    'xgboost': {
        'regressor': _get_xgb_regressor,
        'classifier': _get_xgb_classifier,
        'tier': 'full',
    },
    'knn': {
        'regressor': lambda: __import__('sklearn.neighbors', fromlist=['KNeighborsRegressor']).KNeighborsRegressor(
            n_neighbors=5, n_jobs=-1),
        'classifier': lambda: __import__('sklearn.neighbors', fromlist=['KNeighborsClassifier']).KNeighborsClassifier(
            n_neighbors=5, n_jobs=-1),
        'tier': 'extra',
        '_adaptive_k': True,
    },
    'lightgbm': {
        'regressor': _get_lgbm_regressor,
        'classifier': _get_lgbm_classifier,
        'tier': 'fast',
    },
    'mlp': {
        'regressor': lambda: __import__('sklearn.neural_network', fromlist=['MLPRegressor']).MLPRegressor(
            hidden_layer_sizes=(256,), random_state=42, max_iter=500,
            early_stopping=True, validation_fraction=0.1),
        'classifier': lambda: __import__('sklearn.neural_network', fromlist=['MLPClassifier']).MLPClassifier(
            hidden_layer_sizes=(256,), random_state=42, max_iter=500,
            early_stopping=True, validation_fraction=0.1),
        # ⛔ CUT BY THE OWNER 2026-09-18, AND CLOSED THE SAME DAY: keep dnn,
        # drop mlp. She was shown both sides, including the two datasets where
        # mlp scored higher as an internal evaluator (see the f31 note at
        # tests/experiments/framework/f31_internal_evaluator_tuning.py), and
        # chose dnn. Do not re-open it and do not move this tier back.
        #
        # Her reason: it did not perform and it was slow.
        # Tier 'off', so no search selects it and nothing in the suite plans a
        # run with it. dnn is the neural model everywhere it was used. The
        # factory stays, per the tier-table rule, so a caller can still name it.
        #
        # WHAT THE RECORD ACTUALLY SHOWS, from the f29 survey's completed runs
        # (tests/results/framework/f29_*_full__*.json), untuned arm, 10
        # representations per dataset, best score over those 10:
        #
        #   dataset                   metric      mlp      dnn      winner
        #   buchwald_hartwig          rmse     15.0872  14.3238    dnn
        #   caco2                     rmse      0.3018   0.2936    dnn
        #   flab_expression_koenig    spearman  0.5850   0.7224    dnn
        #   logd                      rmse      0.4895   0.4475    dnn
        #   tcga_brca_pam50           f1        0.8346   0.8820    dnn
        #
        # dnn wins all five. The SPEED half of the reason is not one-directional:
        # median seconds per fit over the same 10 representations has mlp cheaper
        # on caco2 (1.96 against 3.78), logd (6.76 against 37.86) and
        # tcga_brca_pam50 (0.21 against 1.22), and dearer on buchwald_hartwig
        # (139.17 against 5.88) and flab_expression_koenig (12.37 against 8.11).
        # What is one-directional is the tail: on buchwald_hartwig mlp's slowest
        # representation cost 816.66 seconds per fit against dnn's 10.76.
        #
        # Those rows carry rebuilt_from_log, which the result files state: their
        # score_std and fold_scores were lost and only score_mean and
        # sec_per_fit survived. The scores and the seconds are usable; the spread
        # around them is not recoverable from these files.
        'tier': 'off',
    },
    'svm': {
        'regressor': lambda: __import__('kirby.hybrid', fromlist=['SVRScaledTarget']).SVRScaledTarget(),
        'classifier': lambda: __import__('sklearn.svm', fromlist=['SVC']).SVC(probability=True),
        'tier': 'full',
        # 10,000 training rows. The reason is the kernel cache, not wall time.
        # SVR/SVC keep `cache_size=200` MB of kernel columns; one column at n
        # rows is n * 8 bytes, so about 2,500 columns fit at n=10,000. Once the
        # support vectors outgrow that, libsvm recomputes columns instead of
        # reading them and the cost stops being quadratic.
        #
        # Measured 2026-09-10, one fit, dense Gaussian features (which maximise
        # the support vector count, so read these as an upper bound):
        #     1,130 rows x 8,000 features     5.3 s
        #     5,000 rows x 8,000 features   121.9 s   (23x for 4.4x the rows)
        #    20,000 rows x 2,000 features    >600 s   timed out
        # Quadratic scaling off the 5,000-row point predicts 488 s for that last
        # one. It exceeded 600 s, which is the cache thrashing.
        #
        # This is a cap on a search that stops terminating, not on one that is
        # merely expensive: at 5,028 molecules the budget-8,000 svm arm alone is
        # ~46 hours over 5 outer folds, and that is FINE, it stays. The 20 sets
        # above 10,000 molecules are all nucleotide, 18,244 to 100,000 rows.
        '_max_samples': 10000,
    },
    # Diagnostic-only. The ONE model whose fitted parameter count equals the
    # feature budget: one weight per selected feature and nothing else. Every
    # other model here carries capacity the budget does not control -- the dnn's
    # three hidden layers are 41,024 weights at any budget, and an rf with 100
    # unpruned trees can grow one leaf per training row -- so for them "budget
    # equals training rows" is not the point where the fit can first reproduce
    # the training labels exactly, and a peak there is not predicted by anything.
    # For this model it IS that point, which is what makes the interpolation
    # threshold in c33 a real threshold rather than an arbitrary line.
    #
    # alpha is 1e-6 rather than 0 so the solve stays numerically defined; at
    # p > n sklearn's 'auto' solver takes the dual, giving the minimum-norm
    # least-squares fit -- the classical double-descent setting.
    #
    # NOT 'ridge' below, which already exists and is a different thing. Two
    # reasons it cannot be used here. Its alpha=1.0 is real regularisation, and
    # shrinkage is exactly what flattens the peak at the interpolation
    # threshold -- scoring the threshold with it would answer the question in
    # the negative by construction. And its classifier is RidgeClassifier,
    # which has no predict_proba, so it cannot be scored under auc.
    #
    # tier 'extra', not 'off'. Both are excluded from AUTO_SELECTED_TIERS, so
    # neither is ever auto-selected and no existing run, cache key or result
    # changes by this model's presence. The labels differ in what they promise a
    # reader: 'off' is "not part of the experimental suite at all" (ridge,
    # catboost, cnn, bnn), 'extra' is "available by name". c33 names this one,
    # so it is 'extra'.
    #
    # It has to live in DEFAULT_MODELS rather than being handed in as an
    # instance: _resolve_models' dict branch is a passthrough with no
    # _check_max_samples and no skip policy, so a caller passing instances would
    # silently disable svm's 10,000-row cap on the same call.
    #
    # NO _max_samples, deliberately. It self-bounds -- sklearn's Ridge
    # factorises whichever of rows or features is smaller, so with budgets
    # capped at 8,000 the matrix it holds never exceeds 8,000 square whatever
    # the dataset size. Measured 2026-09-10, one fit, dense Gaussian features:
    #     1,130 rows x 8,000 features    0.3 s
    #     5,000 rows x 8,000 features    4.9 s
    #    20,000 rows x 2,000 features    1.7 s
    # The 20,000-row fit is faster than svm's 1,130-row fit.
    'linear': {
        'regressor': lambda: __import__('sklearn.linear_model', fromlist=['Ridge']).Ridge(
            alpha=1e-6, random_state=42),
        'classifier': lambda: __import__('sklearn.linear_model', fromlist=['LogisticRegression']).LogisticRegression(
            C=1e6, max_iter=1000, random_state=42),
        'tier': 'extra',
    },
    'gp': {
        'regressor': _get_gp_regressor,
        'classifier': _get_gp_classifier,
        'tier': 'extra',
        # 1,000 training rows. Unlike svm there is no cache to tune: a Gaussian
        # process materialises the full n x n kernel and Cholesky-factorises it,
        # once per hyperparameter restart -- O(n^3) time with the matrix held,
        # not streamed. It fires on 25 of the 38 datasets with a recorded size.
        # Not re-measured 2026-09-10; kept on the algorithm, not on a timing.
        '_max_samples': 1000,
    },
    'catboost': {
        'regressor': _get_catboost_regressor,
        'classifier': _get_catboost_classifier,
        'tier': 'off',
    },
    'dnn': {
        'regressor': _get_dnn_regressor,
        'classifier': _get_dnn_classifier,
        # 'fast' since 2026-09-12, owner's decision off f33. Both labels are in
        # AUTO_SELECTED_TIERS, so this does not change what a full search runs —
        # it only adds dnn to speed='fast'. Measured on the f33 record, over the
        # five datasets recorded: adding dnn to the fast model list moves logd
        # from 0.4930 to 0.4273 rmse (the full grid's best is 0.4170) and takes
        # tcga_brca_pam50 to the full grid's best exactly, for 0.20 h of logd's
        # 14.45 h. It was the largest single gain of any one member added to any
        # of the four fast lists.
        'tier': 'fast',
    },
    # The same network at two other sizes, as downstream models (2026-11-05, for
    # the meta-learner over models with their own hybrids; Adelaide's list says
    # "nets of different sizes"). The widths are the internal evaluators' of the
    # same names in hybrid.py. Tier 'extra': never auto-selected, so no existing
    # search, cache key or result changes.
    'dnn_small': {
        'regressor': lambda: __import__('kirby.models.dnn', fromlist=['DNNRegressor']).DNNRegressor(hidden_sizes=(64, 32)),
        'classifier': lambda: __import__('kirby.models.dnn', fromlist=['DNNClassifier']).DNNClassifier(hidden_sizes=(64, 32)),
        'tier': 'extra',
    },
    'dnn_wide': {
        'regressor': lambda: __import__('kirby.models.dnn', fromlist=['DNNRegressor']).DNNRegressor(hidden_sizes=(512, 256, 128)),
        'classifier': lambda: __import__('kirby.models.dnn', fromlist=['DNNClassifier']).DNNClassifier(hidden_sizes=(512, 256, 128)),
        'tier': 'extra',
    },
    'cnn': {
        'regressor': _get_cnn_regressor,
        'classifier': _get_cnn_classifier,
        'tier': 'off',
    },
    'bnn': {
        'regressor': lambda: __import__('kirby.models.bnn', fromlist=['BNNRegressor']).BNNRegressor(),
        'classifier': lambda: __import__('kirby.models.bnn', fromlist=['BNNClassifier']).BNNClassifier(),
        'tier': 'off',
    },
    'ngboost': {
        'regressor': lambda: __import__('ngboost', fromlist=['NGBRegressor']).NGBRegressor(
            n_estimators=500, learning_rate=0.05, random_state=42, verbose=False),
        'classifier': lambda: __import__('ngboost', fromlist=['NGBClassifier']).NGBClassifier(
            n_estimators=500, learning_rate=0.05, random_state=42, verbose=False),
        'tier': 'extra',
    },
    # ── ROBUST LOSSES. Added 2026-09-23. ───────────────────────────────────
    # Nothing in src/kirby/ reached criterion='absolute_error' or LightGBM's
    # huber objective -- zero hits before this. So every cleaning result the
    # noise suite has produced was measured against squared error alone, and the
    # comparison it never made is whether changing the LOSS gets the same gain
    # for free. If it does, a cleaning method has to beat that, not the plain
    # baseline. This is prediction P3 in tests/experiments/noise/PREDICTIONS.md,
    # written before either entry existed.
    #
    # Both are tier 'extra': never auto-selected, available by name. So
    # AUTO_SELECTED_TIERS does not change and no cached search is invalidated.
    # Both are regression only; see _robust_loss_classifier.
    'lightgbm_huber': {
        'regressor': _get_lgbm_huber_regressor,
        'classifier': _robust_loss_classifier('lightgbm_huber', 'the huber objective'),
        'tier': 'extra',
    },
    'rf_l1': {
        # A random forest that splits on absolute error rather than squared
        # error, and whose leaves therefore predict the median of the molecules
        # in them instead of the mean.
        'regressor': lambda: __import__('sklearn.ensemble', fromlist=['RandomForestRegressor']).RandomForestRegressor(
            n_estimators=100, max_features='sqrt', criterion='absolute_error',
            random_state=42, n_jobs=-1),
        'classifier': _robust_loss_classifier('rf_l1', "the 'absolute_error' split criterion"),
        'tier': 'extra',
        # 5,000 training molecules. sklearn evaluates the absolute-error
        # criterion in time linear in the molecules at a node where squared
        # error is constant-time, so the cost per fit does not merely rise, its
        # RATIO to the ordinary forest rises. Measured 2026-09-23, one fit, 500
        # dense Gaussian features, seconds, squared against absolute:
        #       448 molecules     1.00      4.57     4.6x
        #     1,000 molecules     1.89     18.27     9.6x
        #     2,000 molecules     5.94     58.20     9.8x
        #     5,000 molecules    15.27    401.44    26.3x
        # At 5,000 one fit is 6.7 minutes, and a noise experiment fits per
        # (cleanup, flag rate, strength, fold). This is a cap on a model nothing
        # auto-selects, in the same place svm's 10,000 and gp's 1,000 sit. Raise
        # or delete the number if the owner wants the larger datasets measured.
        '_max_samples': 5000,
    },
    'ridge': {
        # Linear baseline. tier 'off' since 2026-09-09: never auto-selected
        # anywhere, including nt_*/gb_*, where it used to be injected. The
        # owner calls it separately when they want it.
        'regressor': lambda: __import__('sklearn.linear_model', fromlist=['Ridge']).Ridge(alpha=1.0),
        'classifier': lambda: __import__('sklearn.linear_model', fromlist=['RidgeClassifier']).RidgeClassifier(alpha=1.0),
        'tier': 'off',
    },
}

# Model-inclusion categories (NOT a speed tier). Set by the owner 2026-09-04,
# closed by the owner 2026-09-09. Four labels, and AUTO_SELECTED_TIERS below is
# the only thing that decides what a search runs:
#
#   'fast'  rf, lightgbm            — the default set, and the whole of speed='fast'
#   'full'  xgboost, svm, dnn       — the rest of the default set
#   'extra' mlp, gp, knn, ngboost   — never auto-selected; available by name
#   'off'   catboost, cnn, bnn, ridge — never auto-selected, and not part of the
#           experimental suite at all. The code stays so a caller can still ask
#           for one by name; nothing in the suite is to plan a run with them.
#           ridge is called separately by whoever wants it — it used to be
#           injected here for nt_*/gb_*, and that injection is gone.
#
# The membership test is an explicit set, not a rank comparison. It used to be
# `_TIER_ORDER.get(tier, 0) <= _TIER_ORDER['full']`, where an unrecognised tier
# scored 0 and was therefore INCLUDED — so a new label meant to hold a model out
# would have let it in.
#
# Every model name is part of the search cache key, so this list changing
# invalidates every cached search.
AUTO_SELECTED_TIERS = frozenset({'fast', 'full'})
_TIER_ORDER = {'full': 1, 'extra': 2, 'off': 3}

# ── WHAT EACH COMPUTE LEVER IS FOR. Owner's framing, 2026-09-12. ────────────
#
# Three different things in this file reduce how much a search costs, and they
# are NOT interchangeable. Confusing them produces settings that look defensible
# in a table and are wrong for the job.
#
#   SPEED TIER (`speed='fast'`) — for when compute is the constraint.
#     A shorter list on four axes, fixed BEFORE the search starts from prior
#     measurement, the same for every dataset. It knowingly accepts a worse
#     answer in exchange for a much smaller grid. That is the whole trade: a
#     member that is expensive AND wins belongs in `full` and not in `fast`
#     (that is why wglobal_power2 is not in FAST_ALLOCATION_METHODS, despite
#     winning 60 of 125 measured cells). A member that is expensive and does
#     NOT win belongs in neither.
#
#   ADAPTIVE PRUNING (`adaptive_pruning`, `DEFAULT_PRUNING_SCHEDULE`) — for
#     finding the best answer, not for saving time.
#     It decides DURING the search, from this dataset's own fold scores, which
#     recipes are far enough behind that the remaining folds would be spent
#     confirming a loss. Hours saved is incidental; the only thing a pruning
#     threshold is judged on is whether it ever deletes something that would
#     have won. If wglobal_power2 is what is winning on this dataset, adaptive
#     pruning keeps searching it — it is never the thing cut.
#     So a threshold is chosen from the settings that lose NO winner, and among
#     those, for the widest margin either side, never for the largest saving.
#
#   AUGMENTATION (`augmentations`, `augmentation_strategy`) — for asking whether
#     features from outside the representation pool earn a place.
#     Not a compute lever at all. Extra feature blocks are offered to the hybrid
#     after the base recipe is built and admitted only if they beat keeping
#     nothing on the internal split, where k=0 is always reachable and wins
#     ties. `augmentation_strategy='none'` turns it off; 'capped' makes the
#     extras displace base features so the total stays inside the budget, and
#     'uncapped' appends them outside it. A run comparing recipes must hold this
#     fixed, because the two strategies are answering different questions.
#
# ── SPEED TIERS. Set by the owner 2026-09-06. ───────────────────────────────
# `speed='fast'` cuts the three axes searched INSIDE find_best_hybrid, plus the
# downstream model list. `speed='full'` (the default) is the existing behaviour
# and nothing changes.
#
#   axis                     fast                                full
#   downstream model         rf, lightgbm, dnn                   + xgboost, svm
#   internal evaluator       match, rf, dnn, lightgbm            (the whole default list)
#   importance method        lightgbm_gain                       + deeplift, treeshap
#   allocation               performance_weighted, power_2,      + softmax_T1,
#                            rank_exp_d0.3                         wglobal_power2
#
# The model, evaluator and importance rows moved 2026-09-12, owner's decision off
# the f33 record (five datasets, 1275 configurations each, five folds, every
# configuration's fold scores stored and every rule replayed off them — nothing
# refitted). What was measured, per dataset, in each dataset's own metric:
#
#   deeplift was half of the fast run's hours on all five datasets and won 0 of
#   the 6 (model, budget) cells on four of them. It won 4 of 6 on logd only.
#   Dropping it costs 0.0024 rmse on logd and nothing anywhere else.
#
#   adding dnn as a downstream model closed the largest gap of any single
#   addition: logd 0.4930 -> 0.4273 rmse and tcga_brca_pam50 to the full grid's
#   best exactly. Adding svm instead closed herg_ki 0.5776 -> 0.5599 rmse.
#   Adding xgboost closed nothing on any of the five.
#
#   with only rf and lightgbm downstream, widening the allocation or evaluator
#   list moved almost nothing — there was too little left to reach.
#
# The downstream tier already existed as a LABEL on each DEFAULT_MODELS entry
# ('fast'/'full'/'extra', set 2026-09-04) but nothing branched on it — the
# comment above records that. `speed='fast'` is what makes it select.
#
# The fast allocations are the top three by the c32 criterion (how often a
# weighting|mechanism pair lands in the top three of its cell, 54 cells =
# dataset x model x budget, qm9 excluded, each pair scored by its best over N):
#   linear|quota 30/54, power_2|quota 27/54, rank_exp_d0.3|quota 26/54,
#   softmax_T1|quota 25/54, softmax_T1|global 18/54, power_2|global 14/54.
# The fast importance pair is from the f30 bake-off on caco2 — see the comment
# on FAST_IMPORTANCE_METHODS.
#
# ⛔ EVERY ONE OF THESE IS IN THE SEARCH CACHE KEY (_make_search_meta), so a
# fast run files separately from a full one. It cannot be topped up into a full
# result later; it is a different search, not a subset of one.
FAST_MODEL_TIER = 'fast'
# ⛔ I will not make ridge the default for everything. Do not add 'ridge' here.
FAST_INTERNAL_EVALUATORS = ['rf', 'match', 'dnn', 'lightgbm']
# How many base representations a configuration may use. None = the whole pool.
# A searched axis since 2026-09-12: the whole grid runs once per entry, each
# time restricted to the N representations this fold's allocation scores rank
# highest. It replaces the retired top_2/top_3/top_5 allocation names, which
# welded a representation count into the weighting so only one weighting could
# ever be paired with a count.
DEFAULT_REP_COUNTS: List[Optional[int]] = [2, 3, 5, None]
FAST_REP_COUNTS: List[Optional[int]] = [3, None]
FAST_ALLOCATION_METHODS = ['performance_weighted', 'power_2', 'rank_exp_d0.3']

# SVM (SVR/SVC) is O(n^2)-O(n^3) in the number of training rows, and under the
# 'uncapped' augmentation strategy the training matrix is expanded by full
# augmentation, so the effective row count SVM fits is well above the raw n.
# This map lowers SVM's effective _max_samples for that strategy so the uncapped
# condition is skipped above the cutoff while capped/none keep the blanket guard
# (DEFAULT_MODELS['svm']['_max_samples']). _check_max_samples takes the stricter
# of the two limits. Changing which models are present for ('svm','uncapped') at
# 5000<n<=10000 invalidates cached hybrid metadata for those cells; smaller-n and
# capped/none cells, and all non-svm cache keys, are untouched.
_STRATEGY_MAX_SAMPLES = {
    ('svm', 'uncapped'): 5000,
}


# Dataset-specific model-skip policy is injected by the caller (the experiment
# layer), so the framework ships with none. fn(dataset_name, strategy) -> list[str].
_MODEL_SKIP_POLICY = None


def register_model_skip_policy(fn):
    """Register a callable fn(dataset_name, strategy) -> list[str] of model
    names to drop for that dataset/strategy. None means no skips."""
    global _MODEL_SKIP_POLICY
    _MODEL_SKIP_POLICY = fn


def _applied_skips(dataset_name, strategy):
    if _MODEL_SKIP_POLICY is None or not dataset_name:
        return set()
    try:
        return set(_MODEL_SKIP_POLICY(dataset_name, strategy) or [])
    except Exception:
        return set()


# Per-dataset budget policy, injected by the experiment layer (mirrors the
# model-skip policy above). fn(dataset_name, budgets) -> budgets. Applied INSIDE
# find_best_hybrid so BOTH precompute and experiment-time calls cap the budget
# list identically — the budget is part of the cache key, so a shared cap keeps
# precompute and experiments requesting the same rows (no on-the-fly recompute).
_BUDGET_POLICY = None


def register_budget_policy(fn):
    """Register a callable fn(dataset_name, budgets) -> budgets that caps or
    transforms the budget list for a dataset. None means no transform."""
    global _BUDGET_POLICY
    _BUDGET_POLICY = fn


def _apply_budget_policy(dataset_name, budgets):
    if _BUDGET_POLICY is None or not dataset_name or budgets is None:
        return budgets
    try:
        out = _BUDGET_POLICY(dataset_name, list(budgets))
    except Exception as e:
        # Was a bare `return budgets`. A policy that raised looked exactly like
        # a policy that changed nothing, so a dataset ran at the wrong budget
        # list with no sign of it.
        print(f"  !! budget policy raised for {dataset_name!r}: "
              f"{type(e).__name__}: {e} — running at the caller's budgets "
              f"{sorted(budgets)}.")
        return budgets
    # Fall back to the original list if the policy filtered everything out
    # (e.g. a single native-dim budget above the cap) — never zero budgets.
    out = list(out) if out else budgets
    _dropped = [b for b in budgets if b not in out]
    _added = [b for b in out if b not in budgets]
    if _dropped or _added:
        print(f"  budget policy for {dataset_name!r}: "
              + (f"dropped {sorted(_dropped)}; " if _dropped else "")
              + (f"added {sorted(_added)}; " if _added else "")
              + f"searching {sorted(out)}.")
    return out


def _model_fingerprint(estimator) -> str:
    """Short, stable text for WHICH ESTIMATOR this is, settings included.

    Class module and name, plus every hyperparameter `get_params` reports, in
    sorted order. Two estimators that would fit identically produce the same
    string; two that would not, do not.
    """
    try:
        cls = type(estimator)
        base = f'{cls.__module__}.{cls.__qualname__}'
        try:
            params = sorted((str(k), repr(v))
                            for k, v in estimator.get_params(deep=False).items())
        except Exception:
            params = sorted((str(k), repr(v))
                            for k, v in vars(estimator).items()
                            if not str(k).startswith('_'))
        return hashlib.sha1(
            (base + '|' + repr(params)).encode()).hexdigest()[:10]
    except Exception:
        return 'unfingerprintable'


def _model_cache_name(name: str, estimator, task_type: str) -> str:
    """The model's name as it appears in a cache key.

    A model is filed under its NAME and nothing else, so two different
    estimators handed the same name share every stored score. That is not
    hypothetical: `tests/complexity_theory_experiments.py` names the fourth
    setting of every model family 'depth=None', so the random forest's
    max_depth=None and XGBoost's max_depth=0 wrote and read one set of files
    and XGBoost was never fitted.

    An estimator that IS what the registry builds for that name keeps the bare
    name, so `models=['rf']` and every list caller are byte-identical to before.
    Anything else gets a short settings fingerprint appended, so the two
    separate instead of colliding. `name#<hex>` -- the '#' is not a character
    any registry name uses.
    """
    if estimator is None:
        return name
    spec = DEFAULT_MODELS.get(name)
    if spec is not None:
        key = 'classifier' if task_type == 'classification' else 'regressor'
        try:
            if (_model_fingerprint(spec[key]())
                    == _model_fingerprint(estimator)):
                return name
        except Exception:
            pass
    return f'{name}#{_model_fingerprint(estimator)}'


def _ts_models():
    """`kirby.models.ts_defaults`, imported on first use.

    Imported here and not at the top of the file because `kirby.models` imports
    `kirby.hybrid`, which imports this module. The module itself pulls in
    neither torch, aeon nor lightgbm: each of the four model classes is imported
    inside its own factory.
    """
    from .models import ts_defaults
    return ts_defaults


def ts_model_names() -> Tuple[str, ...]:
    """The four placeholder per-series and per-time-step model names."""
    return _ts_models().TS_MODEL_NAMES


def _is_ts_model(name) -> bool:
    return isinstance(name, str) and name in _ts_models().TS_MODELS


def _build_named_model(name: str, task_type: str, **settings):
    """One model by name, from DEFAULT_MODELS or from the placeholder four.

    The four placeholder models are NOT in DEFAULT_MODELS: an entry there
    carrying the tier 'fast' or 'full' is fitted on every molecular dataset,
    because `_resolve_models` selects on the tier and nothing else. They are
    reached by name instead, here and in `get_model`, which is why
    `_resolve_models(['quant'], 'classification')` used to raise
    "Unknown model 'quant'".
    """
    if _is_ts_model(name):
        return _ts_models().build_model(name, task_type, **settings)
    key = 'classifier' if task_type == 'classification' else 'regressor'
    return DEFAULT_MODELS[name][key]()


def _model_spec(name: str) -> Optional[Dict[str, Any]]:
    """One model's entry, from either table, or None when there is no such name."""
    spec = DEFAULT_MODELS.get(name)
    if spec is None and _is_ts_model(name):
        spec = _ts_models().TS_MODELS[name]
    return spec


def _known_model_names(input_kind: str = INPUT_KIND_VECTOR) -> List[str]:
    """Every model name a search of this kind of input accepts, for an error."""
    names = list(DEFAULT_MODELS.keys())
    if input_kind != INPUT_KIND_VECTOR:
        names += list(_ts_models().TS_MODEL_NAMES)
    return names


def _resolve_models(models, task_type: str,
                     n_samples: Optional[int] = None,
                     dataset_name: Optional[str] = None,
                     strategy: Optional[str] = None,
                     speed: str = 'full',
                     input_kind: str = INPUT_KIND_VECTOR,
                     model_settings: Optional[Dict[str, Any]] = None,
                     ) -> Dict[str, Any]:
    """Resolve model spec to dict of {name: sklearn_model_instance}.

    models can be:
    - None: use the default ('full'-category) model set
    - List[str]: lookup by name
    - Dict[str, model]: custom models (passthrough)
    - Single model instance: wrap as {'custom': model}

    Models with _max_samples are auto-skipped when n_samples exceeds the limit.

    `input_kind` chooses WHICH default list models=None resolves to. Vector
    input keeps DEFAULT_MODELS and its tiers, untouched. Per-series input
    resolves to QUANT + FCN and per-time-step input to LightGBM + LSTM, in both
    tiers, from `kirby.models.ts_defaults` -- her placeholder pair, "kept in
    their own list so no vector run changes". A name is looked up in both
    tables either way, so a caller naming 'quant' gets QUANT whatever the kind.

    `model_settings` is passed to each placeholder model's constructor: the
    dataset's `epochs`, which is per dataset in her words ("It's dataset
    sepcific - there is no rule"), and its `label_horizon`, which the
    walk-forward carve inside training needs. A vector model takes neither and
    is built as it always was.
    """
    key = 'classifier' if task_type == 'classification' else 'regressor'
    skip_set = _applied_skips(dataset_name, strategy)
    _settings = dict(model_settings or {})

    def _check_max_samples(name, spec):
        max_s = spec.get('_max_samples')
        # A (model, strategy) override may lower the effective cap below the
        # blanket _max_samples (e.g. SVM uncapped at n>5000). Take the stricter
        # limit.
        strat_cap = _STRATEGY_MAX_SAMPLES.get((name, strategy))
        if strat_cap is not None:
            max_s = strat_cap if max_s is None else min(max_s, strat_cap)
        if max_s is not None and n_samples is not None and n_samples > max_s:
            print(f"  Skipping {name}: n_samples={n_samples} > _max_samples={max_s}"
                  f" (strategy={strategy!r})")
            return False
        return True

    def _check_skip(name):
        if name in skip_set:
            print(f"  Skipping {name}: empirical skip for "
                  f"dataset={dataset_name!r} strategy={strategy!r}")
            return False
        return True

    if models is None:
        resolved = {}
        if input_kind != INPUT_KIND_VECTOR:
            # Her placeholder pair for this kind of input. Both tiers are the
            # same pair until her framework experiments choose the real
            # defaults, so `speed` changes nothing here.
            for name in _ts_models().default_models_for(input_kind, speed):
                if _check_skip(name):
                    resolved[name] = _build_named_model(name, task_type,
                                                        **_settings)
            return resolved
        for name, spec in DEFAULT_MODELS.items():
            # speed='fast' keeps ONLY the models labelled 'fast' (rf, lightgbm).
            if speed == 'fast' and spec['tier'] != FAST_MODEL_TIER:
                continue
            if spec['tier'] in AUTO_SELECTED_TIERS:
                if _check_max_samples(name, spec) and _check_skip(name):
                    resolved[name] = spec[key]()
        return resolved

    if isinstance(models, list):
        resolved = {}
        for name in models:
            spec = _model_spec(name)
            if spec is None:
                raise ValueError(
                    f"Unknown model '{name}'. "
                    f"Available: {_known_model_names(input_kind)}"
                )
            if _check_max_samples(name, spec) and _check_skip(name):
                resolved[name] = _build_named_model(name, task_type,
                                                    **_settings)
        return resolved

    if isinstance(models, dict):
        return {name: deepcopy(m) for name, m in models.items()}

    # Single model instance
    if hasattr(models, 'fit') and hasattr(models, 'predict'):
        return {'custom': deepcopy(models)}

    raise TypeError(
        f"models must be None, list of names, dict of models, or a single model. "
        f"Got {type(models)}"
    )


def get_model(name: str, task_type: str = 'regression',
              n_samples: Optional[int] = None, **settings) -> Any:
    """Return a fresh model instance by name.

    Returns None (with warning) if n_samples exceeds the model's _max_samples.
    Useful for survey scripts to avoid duplicating model definitions.

    Args:
        name: Model name (e.g. 'lightgbm', 'gp', 'dnn'), or one of the four
            per-series and per-time-step placeholder models ('quant', 'fcn',
            'lightgbm_per_time_step', 'lstm'), which live in
            `kirby.models.ts_defaults` and not in DEFAULT_MODELS.
        task_type: 'regression' or 'classification'.
        n_samples: Dataset size — models with _max_samples auto-skip if exceeded.
        **settings: passed to a placeholder model's constructor (`epochs`,
            `label_horizon`); a vector model takes none and ignores them.

    Returns:
        Model instance, or None if skipped due to size guard.
    """
    spec = _model_spec(name)
    if spec is None:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available: {_known_model_names(INPUT_KIND_PER_TIME_STEP)}")

    max_s = spec.get('_max_samples')
    if max_s is not None and n_samples is not None and n_samples > max_s:
        print(f"  Skipping {name}: n_samples={n_samples} > _max_samples={max_s}")
        return None

    return _build_named_model(name, task_type, **settings)


def _predict_for_metric(model, X, metric_fn):
    """Predict using predict_proba for binary AUC, else predict (class labels).

    Only returns probabilities when metric_fn is the built-in AUC metric.
    Other binary classification metrics (accuracy, f1, mcc) need class labels.
    """
    _auc_fn = BUILTIN_METRICS.get('auc', (None,))[0]
    needs_proba = (metric_fn is _auc_fn)

    if needs_proba and os.environ.get('KIRBY_PAPERS_RUN'):
        return _ranking.binary_scores(model, X)
    if needs_proba and hasattr(model, 'predict_proba'):
        try:
            y_prob = model.predict_proba(X)
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                return y_prob[:, 1]
        except Exception:
            pass
    return model.predict(X)


# The task-type guess was taken off the search path on 2026-12-16. It returned
# classification when the labels held 20 or fewer integral values, which
# disagreed with hybrid.py's own guess (threshold 10) in the 10-to-20-class
# band and with any registered task_type above that. Every caller in this
# module now reads task_type, and falls back to 'regression' when nothing was
# threaded. task_type='classification' is the flag.
#
# The function itself stays here as an importable name for one framework
# experiment script that imports it and that the standing rules forbid editing:
# tests/experiments/framework/f00_rep_screening.py. Nothing in src/kirby calls
# it.
def _detect_task_type(labels: np.ndarray) -> str:
    """Guess regression or classification from the labels.

    NOT USED by src/kirby. The search path threads task_type instead
    ('regression' by default, 'classification' as the flag). This function
    exists only so tests/experiments/framework/f00_rep_screening.py, which
    imports it at its line 47 and calls it at its line 102, still imports.
    """
    unique = np.unique(labels)
    if len(unique) <= 20 and np.allclose(labels, labels.astype(int)):
        return 'classification'
    return 'regression'


# =============================================================================
# HYPERPARAMETER TUNING
# =============================================================================

_HP_SEARCH_SPACES = {
    'rf': {
        'n_estimators': [50, 100, 200, 500],
        'max_depth': [5, 10, 20, None],
        'max_features': ['sqrt', 'log2', 0.3, 0.5],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
    },
    'xgboost': {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7, 10],
        'learning_rate': [0.01, 0.05, 0.1, 0.3],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.3, 0.5, 0.7, 1.0],
    },
    'lightgbm': {
        'n_estimators': [50, 100, 200],
        'max_depth': [-1, 5, 10, 20],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [31, 63, 127],
    },
    # KNN — the settled grid, 2026-09-04. Two blocks rather than one, because a
    # single dict would take the cartesian product of `metric` and `p`, and
    # sklearn SILENTLY IGNORES `p` unless metric='minkowski'. euclidean at
    # p=0.5, p=1 and p=2 are then three identical cells wearing different
    # labels. euclidean IS minkowski p=2 and manhattan IS minkowski p=1, so the
    # first block is one family at three exponents and the second is the one
    # metric outside it.
    #
    # weights: 'distance' only. Measured across 100 paired cells on 4 datasets:
    # distance beat uniform in 96, median +0.0129. The 4 exceptions were all
    # one dataset at k=3, largest margin 0.0039 against a fold spread of 0.026.
    # The gap widens with k (median +0.0059 at k=3, +0.0284 at k=15).
    #
    # NOTE the cost: p=0.5 is not a true metric (the triangle inequality fails),
    # so sklearn drops to brute force and computes all pairs. Measured 7-50s per
    # representation for 5 folds against 0.1-2s for the tree-backed metrics.
    # ‖x−y‖_p^p, the same quantity without the outer root, IS a metric for
    # p <= 1 and gives an identical neighbour set; it scores 0.003-0.007 lower
    # under distance weights. Use it where something reasons about the SHAPE of
    # a neighbourhood rather than just retrieving one.
    'knn': [
        {
            'n_neighbors': [3, 5, 7, 11, 15],
            'weights': ['distance'],
            'metric': ['minkowski'],
            'p': [0.5, 1, 2],
        },
        {
            'n_neighbors': [3, 5, 7, 11, 15],
            'weights': ['distance'],
            'metric': ['cosine'],
        },
    ],
    'mlp': {
        'hidden_layer_sizes': [(128,), (256,), (256, 128), (512,)],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate_init': [0.001, 0.01],
    },
    'svm': {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto'],
    },
    'gp': {
        'kernel': [
            __import__('sklearn.gaussian_process.kernels', fromlist=['RBF']).RBF(),
            __import__('sklearn.gaussian_process.kernels', fromlist=['RBF', 'WhiteKernel']).RBF()
            + __import__('sklearn.gaussian_process.kernels', fromlist=['WhiteKernel']).WhiteKernel(),
            __import__('sklearn.gaussian_process.kernels', fromlist=['Matern']).Matern(nu=1.5),
            __import__('sklearn.gaussian_process.kernels', fromlist=['Matern']).Matern(nu=2.5),
            TanimotoKernel(),
        ],
        'alpha': [1e-10, 1e-5, 1e-2, 0.1],
    },
    'catboost': {
        'iterations': [200, 500, 1000],
        'depth': [4, 6, 8],
        'learning_rate': [0.01, 0.05, 0.1],
        'l2_leaf_reg': [1, 3, 5, 10],
    },
    # dnn: skip — too slow for RandomizedSearchCV
    # cnn: skip — too slow for RandomizedSearchCV
}


def _count_grid_size(param_grid) -> int:
    """Count total combinations in a parameter grid.

    Accepts one dict, or a LIST of dicts. sklearn's search takes either, and a
    list is how a grid avoids illegal or duplicate combinations: KNN's `p` is
    only read when metric='minkowski', so metric and p cannot be crossed.
    """
    if isinstance(param_grid, (list, tuple)):
        return sum(_count_grid_size(block) for block in param_grid)
    size = 1
    for values in param_grid.values():
        size *= len(values)
    return size


def _filter_grid_to_model(param_grid, model):
    """Drop grid entries the estimator does not accept, keeping the shape.

    Returns None when nothing tunable survives, which the callers read as
    "skip this model". A block that empties out is dropped; if every block
    empties, the whole grid is None.
    """
    valid = (model.get_params().keys()
             if hasattr(model, 'get_params') else set())
    if isinstance(param_grid, (list, tuple)):
        blocks = [b for b in (_filter_grid_to_model(x, model) for x in param_grid)
                  if b]
        return blocks or None
    filtered = {k: v for k, v in param_grid.items() if k in valid}
    return filtered or None


def _prefix_grid(param_grid, prefix='model__'):
    """Rename every parameter for a Pipeline step, preserving dict-or-list."""
    if isinstance(param_grid, (list, tuple)):
        return [_prefix_grid(b, prefix) for b in param_grid]
    return {f'{prefix}{k}': v for k, v in param_grid.items()}


def tune_models(
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    groups: Optional[np.ndarray] = None,
    task_type: Optional[str] = None,
    n_iter: int = 20,
    n_folds: int = 3,
    seed: int = 42,
    model_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Tune model hyperparameters via RandomizedSearchCV on concatenated reps.

    Runs RandomizedSearchCV for each requested model
    using the concatenation of all base_reps as features. Returns a dict of
    tuned model instances ready to pass to find_best_hybrid(models=...).

    ★ LEAKAGE WARNING — read before calling this directly.
    This tunes on EVERY row of whatever you hand it. If you tune on the full
    dataset and then cross-validate that same dataset and report the fold
    scores, the hyperparameters were chosen using the folds you are reporting.
    That is tuning on the test fold, and it is exactly what the CLI drivers used
    to do with --tune.

    The supported way to tune is `find_best_hybrid(tune=True)`, which calls this
    on the data find_best_hybrid was handed. Under nested_cv_evaluate that data
    is outer-train ONLY, so tuning never sees the outer test fold and the
    reported score stays honest. Do not hand-roll a pre-tune.

    Args:
        base_reps: Dict of {name: ndarray} base representations.
        labels: Target values.
        groups: Group labels for GroupKFold (optional).
        task_type: 'regression' or 'classification' (auto-detected if None).
        n_iter: Max RandomizedSearchCV iterations per model.
        model_names: Tune only these models. find_best_hybrid passes the list
            it actually resolved. None tunes every default, which is what a
            direct caller used to get whether it wanted it or not.
        n_folds: Number of CV folds for tuning.
        seed: Random seed.

    Returns:
        Dict[str, model] — tuned model instances keyed by model name.
    """
    from sklearn.model_selection import (
        RandomizedSearchCV, GroupKFold, KFold, StratifiedKFold,
    )

    if task_type is None:
        task_type = 'regression'

    # Concatenate all base reps into a single feature matrix
    # NOTE: scaling is done inside Pipeline per CV fold (no pre-scaling leakage)
    #
    # On the LAST axis, which is the feature axis for a 2-D and for a 3-D view
    # alike. np.hstack concatenates axis 1, which on a 3-D view is the TIME-STEP
    # axis: two views of (samples, 100 time steps, 40 features) came back as
    # (samples, 200 time steps, 40 features), with nothing raising because the
    # feature counts matched, and the tuned hyperparameters were chosen on a
    # doubled time axis. On 2-D, axis 1 IS the last axis, so this is bit for bit
    # what np.hstack did.
    _view_names = sorted(base_reps.keys())
    # A lazy per-time-step view holds the panel plus one entity and one time
    # step per sample; concatenating it here would gather every window into one
    # array (21 GiB on FI-2010). RandomizedSearchCV cannot run on a lazy view,
    # so say that rather than materialise it. Reachable only with tune=True,
    # which defaults to False.
    from kirby.timeseries import WindowedView as _WindowedView
    _lazy = [n for n in _view_names
             if isinstance(base_reps[n], _WindowedView)]
    if _lazy:
        raise TypeError(
            "tune_models was given lazy per-time-step view(s) "
            f"{_lazy}: RandomizedSearchCV fits on one concatenated array, and "
            "gathering every window of a WindowedView into one array costs the "
            "whole panel in memory (21 GiB on FI-2010). Tune on materialised "
            "views, or leave tune=False.")
    X = np.concatenate([base_reps[name] for name in _view_names], axis=-1)
    y = labels

    # Build CV splitter
    if groups is not None:
        n_unique_groups = len(np.unique(groups))
        actual_folds = min(n_folds, n_unique_groups)
        cv = GroupKFold(n_splits=actual_folds)
        cv_args = {'groups': groups}
    elif task_type == 'classification':
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        cv_args = {}
    else:
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        cv_args = {}

    # Scoring metric
    if task_type == 'classification':
        scoring = 'accuracy'
    else:
        scoring = 'r2'

    # Resolve which models to tune (pass n_samples for size guards).
    # model_names restricts it to the models the CALLER will actually search.
    # Without that this tuned all ten defaults even for models=['knn'], and
    # RandomizedSearchCV on svm/mlp/catboost over a 15k-wide concatenation cost
    # far more than the search it was preparing. None keeps the old full list.
    default_models = _resolve_models(None, task_type,
                                      n_samples=len(y))
    if model_names is not None:
        _want = set(model_names)
        default_models = {k: v for k, v in default_models.items() if k in _want}

    tuned = {}
    for model_name, model in default_models.items():
        if model_name in ('dnn', 'dnn_small', 'dnn_wide', 'cnn'):
            # DNN/CNN too slow for RandomizedSearchCV — uses internal early stopping
            tuned[model_name] = model
            print(f"  {model_name}: skip (uses internal early stopping)")
            continue

        param_grid = _HP_SEARCH_SPACES.get(model_name)
        if param_grid is not None:
            # Drop params the actual estimator does not accept (e.g. a catboost
            # fallback to LightGBM has no 'iterations'). Handles the list-of-
            # blocks shape too — see _filter_grid_to_model.
            param_grid = _filter_grid_to_model(param_grid, model)
        if param_grid is None:
            tuned[model_name] = model
            print(f"  {model_name}: skip (no search space defined)")
            continue

        # Cap n_iter at total grid size to avoid sampling duplicates
        grid_size = _count_grid_size(param_grid)
        actual_iter = min(n_iter, grid_size)

        try:
            # Wrap model in Pipeline so StandardScaler fits per CV fold
            from sklearn.pipeline import Pipeline as _Pipeline
            pipe = _Pipeline([('scaler', FeatureScaler()), ('model', deepcopy(model))])
            pipe_grid = _prefix_grid(param_grid)

            search = RandomizedSearchCV(
                pipe, pipe_grid,
                n_iter=actual_iter,
                cv=cv,
                scoring=scoring,
                random_state=seed,
                n_jobs=1,
                error_score=np.nan,
            )
            search.fit(X, y, **cv_args)

            # Extract the tuned model from the Pipeline (caller's _evaluate_single
            # does its own per-fold scaling, so we return the raw model)
            best_model = search.best_estimator_.named_steps['model']

            # Silence verbosity on tuned estimators
            # LightGBM: verbose=-1 (silent), RF/MLP: verbose=0 (silent)
            if 'LGBM' in type(best_model).__name__:
                best_model.set_params(verbose=-1)
            elif hasattr(best_model, 'verbose'):
                best_model.set_params(verbose=0)
            if hasattr(best_model, 'verbosity'):
                best_model.set_params(verbosity=0)

            tuned[model_name] = best_model
            # Report best params without 'model__' prefix for readability
            clean_params = {k.replace('model__', ''): v
                           for k, v in search.best_params_.items()}
            print(f"  {model_name}: {search.best_score_:.4f} "
                  f"({actual_iter} iters, best: {clean_params})")

        except Exception as e:
            print(f"  {model_name}: tuning FAILED ({e}), using defaults")
            tuned[model_name] = model

    return tuned


# =============================================================================
# DEFAULT SEARCH CONFIGURATION
# =============================================================================

# Search defaults as flat module constants. There is ONE search configuration;
# cheaper searches go through the multi-stage adaptive_pruning_schedule (see
# PRUNING_MODES), which keeps the cache key identical to production rather than
# diverging it via a separate configuration.
# DEFAULT_ALLOCATION_METHODS is where the allocation-strategy set is configured.
# Feature importance scoring. USER DECISION 2026-09-06, from the f30 bake-off
# (28 methods on caco2; IMPORTANCE_SCORING_TRIAGE_2026_09_03.md and
# F30_LOCAL_RUN_NOTES_2026_09_05.md).
#
#   FAST  = lightgbm_gain          (deeplift removed 2026-09-12, see below)
#   FULL  = that, + deeplift + treeshap
#
# ⛔ compute_feature_importance implements ELEVEN methods, and f30 implements 31.
# Only these three are ever run by default. information_coefficient, ic_ratio and
# clustered_permutation (added 2026-11-04) have not been measured against them and
# run only when named in importance_methods=. The rest exist so they can be measured, not used:
# every one of them was beaten on caco2 by a method already in this list, and the
# best new method (lasso, +0.0135) lost to all three neural incumbents.
#
# Why these three, measured on caco2 (3 scaffold-grouped folds, budget 100, delta
# against the best single representation, positive = hybrid better):
#   deeplift       +0.0144   271s   best of the three in ALL FOUR cells
#   lightgbm_gain  +0.0100    42s   6x cheaper than deeplift, second in all four
#   treeshap       +0.0067   542s   last in all four, and the dearest of the three
# treeshap is in FULL and not in FAST because it is the one that does not earn its
# cost; the ordering above held in every cell, though with 3 folds the gap between
# deeplift and lightgbm_gain is inside fold noise.
#
# deeplift left FAST on 2026-09-12, owner's decision, on the f33 record — five
# datasets, five folds, importance measured against what an unpruned search
# returns rather than against the best single representation. In the fast run
# deeplift was 50.1%, 49.9%, 50.5%, 51.6% and 50.5% of the hours and won 0 of the
# 6 (model, budget) cells on flab_thermo_tresanco, herg_ki, humanness_therapeutic
# and tcga_brca_pam50. It won 4 of 6 on logd. Removing it leaves every dataset's
# answer unchanged except logd, which moves from 0.4905 to 0.4930 rmse.
# treeshap was offered as the replacement and declined: it gains 0.0182 spearman
# on flab_thermo_tresanco and 0.0010 rmse on herg_ki for deeplift's hours, and
# gives up the same logd 0.0024 rmse that dropping deeplift does.
#
# NOTE this list is part of the search cache key (_make_search_meta), so changing it
# yields new keys rather than silently reusing a search run under a different list.
FAST_IMPORTANCE_METHODS = ['lightgbm_gain']
DEFAULT_IMPORTANCE_METHODS = ['deeplift', 'lightgbm_gain', 'treeshap']
# Opt-in importance methods whose score depends on the group labels.
_GROUP_READING_IMPORTANCE = ('information_coefficient', 'ic_ratio', 'clustered_permutation')
# The five surviving allocations, chosen 2026-09-01 from the c32 cross sweep
# (weighting x mechanism x N; see CHANGES_BEFORE_RERUN.md "Allocation set cut to
# five"). Each is one (weighting x mechanism) pair; the number-of-reps knob is a
# SEPARATE axis, swept elsewhere, and is deliberately NOT encoded here (that is
# why top_2/top_3/top_5 are gone — they welded a rep-count into the weighting
# slot). wglobal_power2 is the one global-pooling arm that stayed competitive;
# the four others are per-rep quota. See the EXTRA_ALLOCATION_METHODS note below
# for the cache caveat wglobal_power2 carries.
DEFAULT_ALLOCATION_METHODS = [
    'performance_weighted',   # linear      | quota
    'power_2',                # power_law^2 | quota
    'softmax_T1',             # softmax T=1 | quota
    'rank_exp_d0.3',          # rank_exp d=0.3 | quota
    'wglobal_power2',         # power_law^2 | global (weighted_global)
]
# Set by the owner 2026-09-04: mlp -> dnn, and svm dropped. 'match' resolves to
# the downstream model type; the other three test robustness across inductive
# biases — tree ensemble, boosted, neural.
#
# ⛔ THIS WAS APPLIED IN ONE OF TWO MIRRORED PLACES FOR SIX DAYS.
# tests/experiments/_shared.py:580 took the new list; this one kept the old
# five, and THIS is the list get_config hands every experiment. The internal
# evaluator is a key column of the row database and part of the search file's
# metadata, so a precompute asking for dnn and an experiment asking for svm
# never touched the same stored row: the precompute filled rows nothing read,
# and every experiment recomputed from scratch. Corrected 2026-09-10.
#
# Changing this list invalidates every cached search — the resolved list rides
# in the search metadata.
#
# ⛔ I will not make ridge the default for everything. Do not add 'ridge' here.
# It works when a run names it, internal_evaluators=['ridge', ...], and that is
# the only way it is ever used.
DEFAULT_INTERNAL_EVALUATORS = ['match', 'rf', 'lightgbm', 'dnn']
DEFAULT_N_FOLDS = 5


# ── the per-series and per-time-step importance methods ───────────────────────
#
# Brief section 7: "With the flag off, the default importance list for S or T,
# in both fast and full, is every method above for that kind. She has not chosen
# her final 3 yet. These S and T lists are separate from the vector lists."
#
# One method is computed on TWO networks: "Network: compute the scores on two
# networks, as she said: 'try both in the framework tests' ... If a method
# cannot run on one network, record it as failed for that network with its
# error, and keep its scores from the other network." A method's scores on two
# networks are two different score vectors, so each (method, network) pair is
# its own entry of the search's importance axis, written `method@network`. The
# three that make each time step a sample read no network and keep their bare
# name. Grad-CAM on XCM and on MTEX-CNN bring their own network and carry it.
#
# The `@network` spelling is a code name, not one of hers: the set of score
# vectors it names is her decision, the string is this file's.
_TS_IMPORTANCE_SEPARATOR = '@'


def _ts_importance():
    """`kirby.importance.ts_methods`, imported on first use.

    The module holds names and keys only -- no torch, no captum -- so reading a
    list of method names costs nothing. `ts_attribution`, which computes them,
    is imported inside the one function that calls it.
    """
    from .importance import ts_methods
    return ts_methods


def split_ts_importance_name(name: str) -> Tuple[str, Optional[str]]:
    """`'ts_saliency_abs@fcn_dec02'` -> `('ts_saliency_abs', 'fcn_dec02')`.

    A bare name answers `(name, None)`: the three flattened methods take no
    network.
    """
    if _TS_IMPORTANCE_SEPARATOR in name:
        method, network = name.split(_TS_IMPORTANCE_SEPARATOR, 1)
        return method, network
    return name, None


def is_ts_importance_name(name) -> bool:
    """True for a per-series or per-time-step importance method name."""
    if not isinstance(name, str):
        return False
    method, _ = split_ts_importance_name(name)
    try:
        return _ts_importance().is_ts_importance_method(method)
    except Exception:
        return False


def _ts_failed_method_memory(input_kind: str):
    """One search's memory of which (view, method, network) triples failed.

    None for vector input, which has no such memory and keeps the behaviour it
    has always had.
    """
    if input_kind == INPUT_KIND_VECTOR:
        return None
    from .importance.ts_deadline import FailedMethodMemory
    return FailedMethodMemory()


def _ts_network_store(input_kind: str):
    """One fold's fitted networks, so no network is fitted twice.

    Her words: "Train each network once per (view, fold, network) and reuse it
    for all its methods. 21 methods x 2 networks must not mean 42 fits." The
    store belongs to ONE FOLD, because each network is fitted on that fold's
    training samples; a new one is made for each fold. None for vector input.
    """
    if input_kind == INPUT_KIND_VECTOR:
        return None
    from .importance.ts_networks import NetworkStore
    return NetworkStore()


def _ts_importance_store_token(name: str, *, input_kind: str,
                               task_type: str = 'regression',
                               n_time_steps: Optional[int] = None,
                               preprocessing_id: Optional[str] = None,
                               epochs: Optional[int] = None,
                               label_horizon: Optional[int] = None) -> str:
    """The name one method's scores are filed under in the per-fold store.

    Brief section 7: "The importance store key (03 section 5) must include
    every setting that changes a score, including the network." 03 section 5
    says the store keys on (dataset, kind, fold, METHOD NAME, input hash) and
    that "any importance setting not folded into the method name is not in the
    key", so every one of them is folded into this token.

    The parts are the ones that can differ between two runs of this code: the
    method, the kind of input, the network, the dataset's own epochs and label
    horizon, the window N, the fold's fitted scaling and fill, the task type and
    captum's version. The constants inside the attribution code -- the batch
    budget, the seed, TIMING's longest segment, which output the attribution
    explains -- are read from `ts_attribution.store_token` when the scores are
    computed and cannot differ between two runs of one checkout, so this token
    is built without importing torch to ask for them.
    """
    from .importance.ts_methods import importance_key_token
    method, network = split_ts_importance_name(name)
    settings = {k: v for k, v in (('epochs', epochs),
                                  ('label_horizon', label_horizon))
                if v is not None}
    return importance_key_token(
        method, input_kind=input_kind, network=network,
        network_settings=settings or None, n_time_steps=n_time_steps,
        task_type=task_type, captum_version=_captum_version(),
        preprocessing_id=preprocessing_id)


def _captum_version() -> str:
    """captum's version, read without importing captum (or torch with it).

    captum 0.8.0 removes an LRP rule after every attribute call and 0.7.0 was
    never run, so two attributions made under the two cannot be assumed to
    agree; the version is in the store key for that reason.
    """
    try:
        from importlib.metadata import version
        return str(version('captum'))
    except Exception:
        return 'unknown'


def ts_importance_methods_for(input_kind: str,
                              speed: str = 'full') -> List[str]:
    """Every (method, network) name a search of this kind of input runs.

    Her full list for the kind, each network method once per network.

    Per-series input: 23 methods x 2 networks, + XCM Grad-CAM and MTEX-CNN
    Grad-CAM, which carry a network of their own and so appear once each
    (brief line 144: they "use their own networks from the 2 December scripts
    only"), + 3 flattened = 51 names. Per-time-step input: 21 x 2 + 3 = 45
    names, with no own-network method in the list. Both counts measured from
    this function, 2026-12-16; the docstring said 53 for per-series, which
    counted the two own-network methods twice.

    Both tiers are the same list, as her decision says.
    """
    M = _ts_importance()
    out: List[str] = []
    for method in M.default_importance_methods_for(input_kind, speed):
        if M.is_flattened_method(method):
            out.append(method)
            continue
        own = M.OWN_NETWORK.get(method)
        networks = (own,) if own else M.networks_for(input_kind)
        for network in networks:
            out.append(f'{method}{_TS_IMPORTANCE_SEPARATOR}{network}')
    return out

# Remaining global-pooling variants, IMPLEMENTED in the engine (create_hybrid /
# hybrid.py) and callable through the search via `allocation_methods=[...]`, but
# NOT in the default set above. They are opt-in: adding one enlarges EVERY
# default search's config space, so experiments request them explicitly, e.g.
#     find_best_hybrid(..., allocation_methods=['weighted_global'])
# or _run_search(..., allocation_methods=['weighted_global']).
# (The c32-chosen global arm, 'wglobal_power2', was promoted INTO the default
# set above on 2026-09-01; these are the ones that did NOT survive that cut.)
#
# 'weighted_global' = global feature-pooling allocator (hybrid.py
# allocate_weighted_global). It sizes each representation's slice of a feature
# candidate pool by that rep's performance weight (same weighting families as
# the quota allocators), glues the per-rep candidates into ONE pool, then runs a
# SINGLE global importance ranking over the whole pool to pick the budget —
# replacing the per-rep quota that gives each rep a fixed slice. Extra params
# (weighting_scheme, weighting_params, pool_total_mult) ride in through the
# NAMED_ALLOCATIONS extra dict in hybrid.py; this file needs no signature change
# to thread them. NOTE: no weighted_global name starts with 'top_', so it
# bypasses the hybrid_eval persistent cache (find_best_hybrid.py:2787) by design
# — safe (no mis-cache), but every fold recomputes (no cross-invocation dedup).
# ★ This caveat now applies to a DEFAULT method too ('wglobal_power2'): its
# global arm recomputes each fold rather than reusing the persistent cache.
EXTRA_ALLOCATION_METHODS = ['weighted_global']


def _validate_allocation_names(names: Sequence[str]) -> None:
    """Raise unless every name dispatches in create_hybrid.

    Valid = a key of hybrid.NAMED_ALLOCATIONS, or one of the five base names
    create_hybrid branches on directly.
    """
    from kirby.hybrid import NAMED_ALLOCATIONS
    valid = set(NAMED_ALLOCATIONS) | {
        'greedy', 'performance_weighted', 'fixed', 'dominant_greedy',
        'weighted_global',
    }
    unknown = [n for n in names if n not in valid]
    if unknown:
        raise ValueError(
            f"Unknown allocation_methods {unknown}. The default set is "
            f"{DEFAULT_ALLOCATION_METHODS}; every other dispatchable name is a "
            f"key of hybrid.NAMED_ALLOCATIONS "
            f"({', '.join(sorted(NAMED_ALLOCATIONS))}).")


# Per-model maximum budget. EMPTY SINCE 2026-09-10 — every model is searched at
# every budget the caller asks for (owner's decision, FRAMEWORK_FINALIZATION.md
# 3.3: "Remove cap", for both the fast and the full model set).
#
# What the caps were and what they bought. svm was held to 500 features and gp,
# mlp, bnn, dnn and cnn to 1000, knn to 2000; rf, xgboost, lightgbm, catboost
# and ngboost had none. Of those eight, six were on models no default search
# selects any more (the 2026-09-09 tier table), so only svm and dnn were live.
# Measured on caco2 (2158 molecules, 2350 stored configurations, 27.5 hours):
# over the whole budget list the two live caps removed 2.3 hours of 25.7 — 9% —
# while 17.6 of those hours are lightgbm and xgboost, which were never capped.
# Above 4096 features the three dearest models per fit are catboost, xgboost and
# lightgbm; dnn at 1000 costs 12.9 seconds a fit where lightgbm costs 25.5.
# The lever on a full search is the top budget, not which models are capped.
#
# The dict stays (f15 and f27/f28 import it, and a caller can put a cap back by
# name) and every reader below still honours whatever is in it. Empty = no cap.
MODEL_MAX_BUDGET: Dict[str, int] = {}


# ADAPTIVE PRUNING — what it is for, and what it is NOT for. See the
# "WHAT EACH COMPUTE LEVER IS FOR" block above. In one line: it exists to stop
# the search spending folds on recipes this dataset has already shown will lose,
# WITHOUT ever making the winning recipe unreachable. It is not a compute tier.
#
# ⛔ EVERY NUMBER IN THIS SCHEDULE IS UNCALIBRATED AGAINST THE CURRENT SEARCH
# SPACE. They were fitted in April (f15/f16) over 13 allocation methods, of
# which two are still in the default set, on a grid with no representation-count
# axis. f33 is re-measuring them; until it lands, treat the values below as
# inherited, not as chosen.
#
# Default adaptive-pruning schedule. Empty checkpoints + tail_drop=0 makes the
# fold-0 mid-flight pruning a no-op, so behavior is identical to the legacy
# single-stage adaptive_pruning=0.15 path. Callers wanting more aggressive
# pruning override this with an explicit schedule (see f16_multistage_pruning
# for calibrated schedules).
DEFAULT_PRUNING_SCHEDULE: Dict[str, Any] = {
    # How many folds are evaluated before anything is pruned. 1 is what shipped
    # until 2026-09-16 and means the evidence is fold 0 alone. 2 means folds 0
    # and 1, and every rule below then ranks on the mean of the two.
    #
    # Measured on the f33 record, five datasets, 25 (model, budget) conditions
    # each, where SAFE means every condition's best 5-fold score is unchanged:
    # on the representation-count axis NO setting of top_n x threshold is safe
    # after fold 0 alone. The first setting that cuts anything damages 22 of
    # tcga_brca_pam50's 25 conditions by 0.0081 f1_weighted, because 726 of that
    # fold's 1020 groups have every member scoring the identical number and the
    # sort then ranks by list order. After two folds the same axis has three
    # safe settings.
    'vote_folds': 2,
    # Per-axis vote rules. Group by every OTHER axis — so members compete only
    # against each other for the same model at the same budget — rank them on
    # the voting folds, give a point to the best top_n, and delete a member
    # scoring in fewer than `threshold` of the groups.
    #
    # rep_count: top-1 at 10%, set 2026-09-16 off the f33 record. It cuts N=5 on
    # logd and N=2 on tcga_brca_pam50 and changes no answer on any of the five
    # datasets. top-1 at 15% damages flab_thermo_tresanco (2 of 25 conditions,
    # 0.0079 spearman); top-2 reaches only tcga. top-3 and top-4 cut nothing at
    # any threshold from 5% to 40%.
    #
    # The allocation axis is NOT here: it keeps the separate
    # strategy_top_n / final_strategy_threshold pair below until it is
    # recalibrated in its own right.
    # importance_method: best-of-2 at 20%, set 2026-09-17, measured after the
    # representation-count and allocation rules have fired. It deletes deeplift
    # on flab_thermo_tresanco and herg_ki and treeshap on logd, and changes no
    # answer on any of the five datasets. The safe band runs 10% to 25% — four
    # cut-offs wide, the widest of any axis — and breaks at 30%, where it also
    # deletes deeplift on tcga_brca_pam50 (1 of 25 conditions, 0.0004
    # f1_weighted). Best-of-1 at 5% makes the same three cuts but is a single
    # safe setting with 10% breaking immediately.
    #
    # After fold 0 alone nothing is safe and the damage is the worst of any
    # axis: best-of-1 deletes lightgbm_gain AND treeshap on tcga_brca_pam50 and
    # every one of its 25 conditions gets 0.0502 f1_weighted worse.
    #
    # This is the axis that prunes. It reaches three of the five datasets, and
    # it deletes the methods that dominate the cost — treeshap is 71% of logd's
    # fitting time and wins none of its conditions; deeplift wins none on
    # flab_thermo_tresanco or herg_ki.
    'axis_vote_rules': {
        'rep_count': {'top_n': 1, 'threshold': 0.10},
        'importance_method': {'top_n': 2, 'threshold': 0.20},
        # internal_evaluator: best-of-3 at 10%, set 2026-09-17, measured after
        # the three rules above have fired. It deletes svm as an evaluator on
        # logd and changes no answer on any of the five datasets. 'match'
        # resolves to the model's own type, so five evaluators are in play even
        # though DEFAULT_INTERNAL_EVALUATORS lists four.
        #
        # ⚠ This is the narrowest and sharpest rule of the four. Only two
        # settings anywhere in the sweep cut without damage -- this one and
        # best-of-2 at 5% -- and both make the same single cut. One cut-off
        # above either, flab_thermo_tresanco loses conditions at 0.0219 to
        # 0.0269 spearman, which is fifty times the worst neighbouring damage on
        # the importance axis. And that cliff is on a dataset where this rule
        # cuts nothing at the safe setting, so its only failure mode is on a
        # dataset it never helps. 10% was chosen over best-of-2 at 5% because it
        # has a tested do-nothing setting below it.
        #
        # After fold 0 alone nothing is safe: best-of-1 deletes four of the five
        # on tcga_brca_pam50 and all 25 of its conditions get 0.0247 worse.
        'internal_evaluator': {'top_n': 3, 'threshold': 0.10},
    },
    # Set 2026-09-16 off the f33 record. [100] at 0.5, ranked on folds 0 and 1,
    # is safe on all five datasets — every (model, budget) condition's best
    # 5-fold score is unchanged. [100] holds from 0.1 to 0.5 and breaks at 0.6
    # (humanness_therapeutic, 1 of 25 conditions, 0.0004 auc). [50] holds only
    # to 0.2. [25], [25,50] and [25,50,100] — the list `aggressive_pruning`
    # ships — damage tcga_brca_pam50 at 0.1, the gentlest fraction tested.
    # The drop never removes a whole axis member from a condition; it prunes
    # configurations inside each one.
    'checkpoints': [100],               # budgets at which to mid-flight prune
    'tail_drop_per_checkpoint': 0.5,    # bottom X% of (alloc, imp) pairs to drop
    # The allocation vote. Settled 2026-09-17 off the f33 record, measured AFTER
    # the representation-count rules above have already fired, which is what the
    # vote sees in a real search. Best-of-2 at 20% deletes softmax_T1 on logd and
    # changes no answer on any of the five datasets. Best-of-1 at 5% makes the
    # same single cut but the next step up (10%) damages flab_thermo_tresanco
    # (2 of 25 conditions, 0.0045 spearman) and logd (4 of 25, 0.0014 rmse);
    # best-of-2 has 15% doing nothing below it. Best-of-3 and best-of-4 delete
    # nothing at any cut-off from 5% to 40%.
    #
    # After fold 0 alone NO setting is safe: even best-of-4, the gentlest in the
    # sweep, deletes wglobal_power2 on tcga_brca_pam50 and damages 24 of its 25
    # conditions by 0.0122 f1_weighted.
    #
    # The previous values were best-of-3 at 15% on fold 0. On this record that
    # deletes rank_exp_d0.3 and wglobal_power2 on tcga_brca_pam50 -- the two
    # methods that win most of its conditions -- and damages 17 of 25 by 0.0069.
    'final_strategy_threshold': 0.20,   # allocation vote cut-off
    'min_configs_per_model': 1,         # floor — best_by_model[m] always exists
    # How many allocation methods score a point per group in the end-of-fold-0
    # strategy prune. 3 = the historical hardcoded value. Lower it to prune a
    # short allocation list: with 3 methods searched and this at 3, every method
    # places every time and nothing is ever dropped.
    'strategy_top_n': 2,                # came in the best 2 of 5
}


def _normalize_pruning_schedule(
    adaptive_pruning: Union[bool, float, None] = True,
    adaptive_pruning_schedule: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Translate legacy adaptive_pruning + new schedule into a canonical dict.

    Precedence: explicit schedule wins. If only legacy adaptive_pruning is
    given, build a schedule with empty checkpoints (current behavior).

    Returns a dict with all four schedule fields present.
    """
    def _coerce(out: Dict[str, Any]) -> Dict[str, Any]:
        out['checkpoints'] = sorted(int(float(b)) for b in out.get('checkpoints', []))
        out['tail_drop_per_checkpoint'] = float(
            out.get('tail_drop_per_checkpoint', 0.0))
        out['final_strategy_threshold'] = float(
            out.get('final_strategy_threshold', 0.15))
        out['min_configs_per_model'] = int(
            out.get('min_configs_per_model', 1))
        out['strategy_top_n'] = max(1, int(out.get('strategy_top_n', 3)))
        out['vote_folds'] = max(1, int(out.get('vote_folds', 1)))
        out['axis_vote_rules'] = dict(out.get('axis_vote_rules') or {})
        return out

    if adaptive_pruning_schedule is not None:
        out = dict(DEFAULT_PRUNING_SCHEDULE)
        out.update(adaptive_pruning_schedule)
        return _coerce(out)

    # Legacy path: translate adaptive_pruning to schedule.final_strategy_threshold
    out = dict(DEFAULT_PRUNING_SCHEDULE)
    if adaptive_pruning is True:
        # `True` means "the calibrated default", not a hard-coded number. It
        # held the literal 0.15 and so silently overrode the schedule every time
        # the calibrated value moved.
        out['final_strategy_threshold'] = DEFAULT_PRUNING_SCHEDULE[
            'final_strategy_threshold']
    elif not adaptive_pruning:
        out['final_strategy_threshold'] = 0.0
        # A caller asking for no adaptive pruning must get none of it: the
        # per-axis votes and the mid-flight drop go off with the allocation
        # vote, or `adaptive_pruning=False` would still delete representation
        # counts and still drop half the grid at budget 100.
        out['axis_vote_rules'] = {}
        out['checkpoints'] = []
        out['tail_drop_per_checkpoint'] = 0.0
    elif isinstance(adaptive_pruning, (int, float)):
        out['final_strategy_threshold'] = float(adaptive_pruning)
    return out


def _resolve_model_schedule(
    model_name: str,
    global_schedule: Dict[str, Any],
    model_overrides: Optional[Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Merge per-model override on top of the global schedule for one model.

    Models not listed in `model_overrides` use the global schedule unchanged.
    Override fields are shallow-merged (e.g. an override can specify only
    `checkpoints` and inherit the rest from the global schedule).
    """
    if not model_overrides or model_name not in model_overrides:
        return global_schedule
    merged = dict(global_schedule)
    merged.update(model_overrides[model_name])
    # Re-coerce in case override supplied wrongly-typed values
    merged['checkpoints'] = sorted(int(float(b)) for b in merged.get('checkpoints', []))
    merged['tail_drop_per_checkpoint'] = float(
        merged.get('tail_drop_per_checkpoint', 0.0))
    merged['final_strategy_threshold'] = float(
        merged.get('final_strategy_threshold', 0.15))
    merged['min_configs_per_model'] = int(
        merged.get('min_configs_per_model', 1))
    merged['strategy_top_n'] = max(1, int(merged.get('strategy_top_n', 3)))
    merged['vote_folds'] = max(1, int(merged.get('vote_folds', 1)))
    merged['axis_vote_rules'] = dict(merged.get('axis_vote_rules') or {})
    return merged


def _compute_tail_prunes(
    fold0_results: List[Tuple[Tuple, Dict[str, Any]]],
    checkpoint_budget: int,
    tail_drop: float,
    min_configs: int,
    lower_is_better: bool,
    model_filter: Optional[set] = None,
) -> Dict[Tuple[str, str], set]:
    """At a checkpoint budget, compute (alloc, imp) pairs to drop per group.

    Within each (model_name, evaluator) group restricted to fold-0 results
    at budget <= checkpoint_budget:
      1. Rank by fold-0 score_mean (NaN sinks to bottom).
      2. Keep top max(min_configs, round(n * (1 - tail_drop))).
      3. Identify dropped (alloc, imp) pairs.

    Args:
        model_filter: if set, only consider groups whose model_name is in this
            set. Used by per-model schedules so e.g. an aggressive GP-specific
            checkpoint at b=10 only fires on GP groups.

    Returns: {(model_name, evaluator): {(alloc, imp), ...}} for dropped pairs.
    Configs at higher budgets in the same group with these (alloc, imp) pairs
    will never be evaluated.
    """
    from collections import defaultdict
    if tail_drop <= 0.0:
        return {}
    by_group: Dict[Tuple[str, str], List] = defaultdict(list)
    for ck, result in fold0_results:
        # ck = (rep_set_name, alloc, bgt, imp, model_name, eval_name, rep_count)
        _, alloc, bgt, imp, model_name, eval_name, n_rep = ck
        if bgt > checkpoint_budget:
            continue
        if model_filter is not None and model_name not in model_filter:
            continue
        by_group[(model_name, eval_name, n_rep)].append((alloc, imp, result))

    dropped: Dict[Tuple[str, str], set] = {}
    sentinel = float('inf') if lower_is_better else float('-inf')
    for grp, entries in by_group.items():
        if not entries:
            continue
        def _score(e):
            s = e[2].get('score_mean')
            if s is None or (isinstance(s, float) and np.isnan(s)):
                return sentinel
            return s
        entries_sorted = sorted(entries, key=_score, reverse=not lower_is_better)
        n = len(entries_sorted)
        n_keep = max(min_configs, int(round(n * (1 - tail_drop))))
        kept = {(a, i) for a, i, _ in entries_sorted[:n_keep]}
        all_pairs = {(a, i) for a, i, _ in entries_sorted}
        dropped_for_grp = all_pairs - kept
        if dropped_for_grp:
            dropped[grp] = dropped_for_grp
    return dropped


# =============================================================================
# INTERNAL EVALUATION FUNCTIONS
# =============================================================================

def _make_cv_splitter(groups: Optional[np.ndarray], n_folds: int, seed: int,
                      cv_splitter=None, task_type: Optional[str] = None,
                      input_kind: str = INPUT_KIND_VECTOR,
                      label_horizon: Optional[int] = None,
                      shrink_to_fit: bool = False):
    """Return (splitter, use_groups).

    Group-aware always. For classification the full-fold case uses
    StratifiedGroupKFold so classes stay balanced across folds WHILE groups are
    respected (TCGA clf folds were previously unstratified → imbalanced folds →
    noisy clf metrics). NEVER falls back to a random k-fold split (the
    non-negotiable no-random-splits rule): a groupless / single-group request
    for k-fold RAISES so the caller fixes the upstream grouping instead of
    silently random-splitting. task_type defaults to None → GroupKFold
    (backward-compatible for the ~callers that don't thread it).

    PER-TIME-STEP INPUT GETS THE WALK-FORWARD SPLITTER, built here. The
    splitter is "chosen by the input kind, never per dataset": a caller passes
    input_kind='per_time_step' and the number of periods the label horizon
    reaches over, and gets kirby.timeseries.WalkForwardGroupSplit over the
    ordered periods, which arrive as `groups`. It is built HERE rather than
    handed in through cv_splitter= because a caller-supplied splitter comes
    back with use_groups=False, and a walk-forward splitter with no groups has
    no periods to order. Vector and per-series input are untouched: they take
    the branches below, byte for byte.
    """
    if input_kind == INPUT_KIND_PER_TIME_STEP and cv_splitter is None:
        from kirby.timeseries import (DEFAULT_N_WALK_FORWARD_FOLDS,
                                      WalkForwardGroupSplit)
        if groups is None:
            raise ValueError(
                "_make_cv_splitter: per-time-step input needs each sample's "
                "period as groups (the trading day for FI-2010, LOBench, Qlib "
                "and MASTER, the month for the corporate bond panel and the "
                "option panel). groups is None, and there is no random-split "
                "fallback.")
        if n_folds == 1:
            raise ValueError(
                "_make_cv_splitter: the single 80/20 quick-check split is not "
                "defined for per-time-step input. Walk-forward folds are "
                f"{DEFAULT_N_WALK_FORWARD_FOLDS} over the ordered periods; "
                "pass that fold count, or use walk_forward_holdout for one "
                "train/held-out carve.")
        # ⛔ NO GAP OF ZERO BY DEFAULT. The gap is the dataset's label horizon
        # in periods, and dropping it is the leak brief section 2 exists to
        # prevent: "drop the training samples whose label reaches into the test
        # period (one label horizon before each test fold)". A horizon of 0 is
        # a real value (FI-2010's label is read on the same trading day), so 0
        # cannot be the error -- not having been told is. label_horizon
        # defaults to None everywhere in this file for that reason, and a
        # caller that never threaded it is refused here rather than given a
        # silent gap of 0 periods.
        if label_horizon is None:
            raise ValueError(
                "_make_cv_splitter: per-time-step input needs label_horizon, "
                "the number of periods the label reaches over, which is the "
                "gap dropped from the end of every training block. It comes "
                "from the loader as data['label_horizon']; thread it through "
                "the search call. There is no default, because a gap of 0 "
                "periods is a real value for a dataset whose label is known "
                "within its own period and a silent 0 for every other dataset "
                "is a leak.")
        # shrink_to_fit=True is passed by the INNER split of one outer fold's
        # training block, and never by the outer split of the whole dataset.
        # FI-2010 holds 10 trading days, so outer fold 0 trains on 5 and her
        # five inner folds need 6; refusing there would drop that outer fold,
        # and her standing rule is that a fold is never cut. The outer split
        # keeps the refusal: a dataset with too few periods for five folds is a
        # fault. Adelaide, 2026-12-16, on the two readings: her own rule
        # settles it.
        return WalkForwardGroupSplit(n_splits=n_folds,
                                     gap=int(label_horizon),
                                     shrink_to_fit=shrink_to_fit), True
    if cv_splitter is not None:
        return cv_splitter, False
    _is_clf = (task_type == 'classification')
    if n_folds == 1:
        # Single 80/20 split (intermediary quick-check mode, NOT production CV).
        if groups is not None:
            return GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed), True
        # No groups → a leak-free split is impossible. NO random ShuffleSplit
        # fallback (forbidden); mirror the production branch below and raise
        # instead.
        raise ValueError(
            "_make_cv_splitter: cannot build a group-aware single 80/20 "
            "quick-check split — groups is None. Supply scaffold/site/identity/"
            "complex groups. No random-split fallback."
        )
    if groups is not None:
        n_unique = len(np.unique(groups))
        if n_unique >= n_folds:
            if _is_clf:
                return StratifiedGroupKFold(
                    n_splits=n_folds, shuffle=True, random_state=seed), True
            return GroupKFold(n_splits=n_folds), True
        # Not enough groups for requested n_folds — reduce folds to match groups
        # (group-aware; stratification with very few groups is unreliable, so the
        # reduced case stays GroupKFold for both task types).
        if n_unique >= 2:
            import warnings
            warnings.warn(
                f"Only {n_unique} unique groups for {n_folds}-fold CV. "
                f"Reducing to {n_unique}-fold GroupKFold to preserve group structure.",
                stacklevel=2,
            )
            return GroupKFold(n_splits=n_unique), True
    # groups is None, or only 1 unique group → a leak-free split is impossible.
    # NO random fallback (forbidden). Raise so the upstream grouping is fixed.
    raise ValueError(
        "_make_cv_splitter: cannot build a group-aware "
        f"{n_folds}-fold split — "
        f"{'groups is None' if groups is None else 'only 1 unique group'}. "
        "Supply scaffold/site/identity/complex groups. No random-split "
        "fallback."
    )


def _precompute_fold_reps(
    rep_factories: Dict[str, Callable],
    labels: np.ndarray,
    groups: Optional[np.ndarray],
    n_folds: int,
    seed: int,
    cv_splitter=None,
    verbose: bool = True,
    dataset_name: Optional[str] = None,
    factory_ids: Optional[Dict[str, str]] = None,
    cv_splitter_id: Optional[str] = None,
    task_type: Optional[str] = None,
    # The kind of input, and how many periods the label horizon reaches over.
    # 'vector' is what every existing caller gets; see _make_cv_splitter.
    input_kind: str = INPUT_KIND_VECTOR,
    label_horizon: Optional[int] = None,
    # Filled with (view name, fold, what it raised) for every per-fold view
    # that failed, when the input is not vector. See the end of this function.
    view_failures: Optional[list] = None,
    # How many views the caller holds outside the per-fold factories. Read only
    # when every factory failed on non-vector input, to tell "nothing left to
    # search" from "the raw view is still there".
    n_frozen_views: int = 0,
) -> Tuple[Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]], List[Tuple[np.ndarray, np.ndarray]]]:
    """Pre-compute fine-tuned representations for each fold.

    Calls each factory once per fold. This happens BEFORE the search grid,
    so fine-tuning cost is n_folds × n_factories (NOT per search config).

    When dataset_name and factory_ids are supplied, per-fold embeddings are
    cached to ~/.cache/kirby/ft_embeddings/ so subsequent calls with the
    same factory_id, fold indices, and labels hit the cache. Different
    factory versions (different id) don't collide.

    Args:
        rep_factories: {rep_name: factory_callable}
        labels: Target values.
        groups: Group labels for GroupKFold.
        n_folds: Number of CV folds.
        seed: Random seed.
        verbose: Print progress.
        dataset_name: Optional — required for FT cache.
        factory_ids: Optional {rep_name: factory_id_string} — required for
            FT cache. Caller-supplied identifier, typically a version
            string. Mismatched id = cache miss; no id = cache skipped.
        cv_splitter_id: Optional identifier for a custom splitter (used
            by the folds cache layer; not the FT cache directly).

    Returns:
        (fold_reps, precomputed_folds)
        fold_reps: {fold_idx: {rep_name: (train_embs, val_embs)}}
        precomputed_folds: [(train_idx, val_idx), ...] — materialized splits
    """
    if not rep_factories:
        return {}, []

    if verbose:
        print(f"\nPre-computing fine-tuned representations "
              f"({len(rep_factories)} factories × {n_folds} folds)...")

    # Materialize fold splits (cached when dataset_name is supplied)
    splitter, use_groups = _make_cv_splitter(groups, n_folds, seed,
                                             cv_splitter=cv_splitter, task_type=task_type,
                                             input_kind=input_kind,
                                             label_horizon=label_horizon,
                                             shrink_to_fit=True)
    precomputed_folds = _load_or_compute_folds(
        dataset_name=dataset_name, splitter=splitter, use_groups=use_groups,
        labels=labels, groups=groups, n_folds=n_folds, seed=seed,
        cv_splitter_id=cv_splitter_id, verbose=verbose, task_type=task_type,
        input_kind=input_kind)

    _labels_hash = _hash_bytes(_canonical_bytes(labels))
    _groups_hash = (_hash_bytes(_canonical_bytes(groups))
                    if groups is not None else None)

    fold_reps = {}
    n_cache_hits = 0
    n_cache_misses = 0
    _factory_failures = []
    for fold_idx, (train_idx, val_idx) in enumerate(precomputed_folds):
        fold_reps[fold_idx] = {}
        train_labels = labels[train_idx]

        for rep_name, factory in rep_factories.items():
            # Attempt cache hit first. Gated on (dataset_name, factory_id).
            fid = (factory_ids or {}).get(rep_name) if factory_ids else None
            ft_cache_path = None
            if dataset_name and fid:
                ft_cache_path = _ft_embeddings_cache_path(
                    dataset_name, fid, rep_name, fold_idx, n_folds, seed)
                ft_meta = _make_ft_embedding_meta(
                    dataset_name, fid, rep_name, fold_idx, n_folds, seed,
                    train_idx, val_idx, _labels_hash, _groups_hash)
                cached = _load_cache_with_meta(
                    ft_cache_path, ft_meta, kind='search', verbose=False)
                if cached is not None:
                    fold_reps[fold_idx][rep_name] = cached
                    n_cache_hits += 1
                    if verbose:
                        shape_msg = (f"{cached[0].shape[-1]}D"
                                     if isinstance(cached, tuple) else '?')
                        print(f"  Fold {fold_idx+1}/{n_folds}, {rep_name}: "
                              f"loaded from FT cache ({shape_msg}).")
                    continue

            start = time.time()
            if verbose:
                print(f"  Fold {fold_idx+1}/{n_folds}, {rep_name}...", end=' ', flush=True)

            try:
                train_embs, val_embs = factory(train_idx, val_idx, train_labels)
                fold_reps[fold_idx][rep_name] = (train_embs, val_embs)
                elapsed = time.time() - start
                if verbose:
                    print(f"done ({train_embs.shape[-1]}D, {elapsed:.1f}s)")
                # Persist to cache when we have an id for it.
                if ft_cache_path is not None:
                    _save_cache_with_meta(
                        ft_cache_path, ft_meta, (train_embs, val_embs))
                    n_cache_misses += 1
            except Exception as e:
                if verbose:
                    print(f"FAILED: {e}")
                _factory_failures.append(
                    (rep_name, fold_idx, f'{type(e).__name__}: {e}'))

    if verbose and (n_cache_hits or n_cache_misses):
        print(f"  FT embeddings: {n_cache_hits} cache hits, "
              f"{n_cache_misses} computed + cached")

    # PER-SERIES AND PER-TIME-STEP INPUT: a failed view is recorded and the run
    # goes on with the other views, which is what brief section 5 asks for --
    # "A transformation too large to compute, or one that returns 0 features
    # (tsfresh selected on Speck), is recorded as failed for that dataset with
    # its size, and the run continues with the other views."
    #
    # The failed view is dropped from EVERY fold, not only the fold that
    # raised. That is what keeps the thing the refusal below protects: a view
    # present on some folds and absent on others makes the fold mean an average
    # over different view pools. Dropped everywhere, the remaining views are
    # the same on every fold and the mean is one quantity again.
    if _factory_failures and input_kind != INPUT_KIND_VECTOR:
        _failed_views = sorted({r for r, _, _ in _factory_failures})
        for _fold in fold_reps:
            for _r in _failed_views:
                fold_reps[_fold].pop(_r, None)
        for _r, _f, _m in _factory_failures:
            # The size the view would have had, where a fold did build it, so
            # the record carries the width as well as the error.
            _w = None
            for _built in fold_reps.values():
                if _r in _built:
                    _w = int(_built[_r][0].shape[-1])
                    break
            print(f"  VIEW FAILED, recorded and dropped from every fold: "
                  f"{_r} on fold {_f}: {_m}"
                  + (f' (width {_w} features where it did build)'
                     if _w is not None else ''))
            if view_failures is not None:
                view_failures.append((_r, _f, _m))
        _survivors = sorted({r for f in fold_reps.values() for r in f})
        if not _survivors and n_frozen_views <= 0:
            raise RuntimeError(
                f"Every per-fold view failed on {input_kind} input, so there "
                f"is nothing left to search. Failures: "
                + '; '.join(f'{r} on fold {f}: {m}'
                            for r, f, m in _factory_failures[:8]))
        _factory_failures = []

    # A factory that raised used to leave that ONE fold without that
    # representation, silently under verbose=False. The search then averaged
    # folds built from different representation pools and reported the mean as
    # one number. Refuse instead: a per-fold representation either exists on
    # every fold or the run is not comparable.
    if _factory_failures:
        _lines = '; '.join(f'{r} on fold {f}: {m}'
                           for r, f, m in _factory_failures[:8])
        raise RuntimeError(
            f"{len(_factory_failures)} per-fold representation build(s) failed "
            f"across {n_folds} folds. A fold missing a representation makes the "
            f"fold mean an average over different representation pools, so this "
            f"is refused rather than skipped. Failures: {_lines}"
            + (' ...' if len(_factory_failures) > 8 else ''))

    return fold_reps, precomputed_folds


def _extract_full_embeddings(
    rep_factories: Dict[str, Callable],
    labels: np.ndarray,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """Fine-tune each factory on ALL data and return full-dataset embeddings.

    Each factory is called with train_idx=val_idx=all_idx so it trains on the
    full dataset and extracts embeddings for every sample.

    ★ NEVER feed these back in as base_reps and then cross-validate.
    These embeddings were fine-tuned on EVERY row's labels, including whatever
    you later hold out. Scoring them under CV — or under nested CV — reports a
    number the model already saw the answers for. It is a total leak, and no
    outer fold loop can undo it, because the leak is baked into the features.

    (An earlier version of this docstring recommended exactly that use. It was
    wrong. If you need fine-tuned reps inside an evaluation, pass `rep_factories`
    to find_best_hybrid so they are re-fit per fold on training rows only —
    see _precompute_fold_reps.)

    This exists ONLY to build the full-data product artifact (FittedResult /
    SearchResult.finetuned_embeddings) that ships a trained model to a user.
    """
    if not rep_factories:
        return {}

    if verbose:
        print(f"\nExtracting full-dataset embeddings "
              f"({len(rep_factories)} factories)...")

    all_idx = np.arange(len(labels))
    full_embeddings = {}

    for rep_name, factory in rep_factories.items():
        start = time.time()
        if verbose:
            print(f"  {rep_name}...", end=" ", flush=True)
        try:
            # Train on all data, extract for all data
            train_embs, _ = factory(all_idx, all_idx, labels)
            full_embeddings[rep_name] = train_embs
            elapsed = time.time() - start
            if verbose:
                print(f"done ({train_embs.shape[-1]}D, {elapsed:.1f}s)")
        except Exception as e:
            if verbose:
                print(f"FAILED: {e}")

    return full_embeddings


#: High-dim rep filter — applied only in _evaluate_single standalone baseline scoring.
#: Reps with more than HIGH_DIM_THRESHOLD features get cut down per-fold via
#: LightGBM feature importance fit on the train fold only (no label leakage
#: into val). Does NOT affect hybrid search feature selection — hybrid still
#: sees the full-dim rep. Only the allocation-input baseline score is filtered.
#: Version is baked into the baseline cache key so old unfiltered scores are
#: automatically invalidated.
HIGH_DIM_FILTER_THRESHOLD = 5000
HIGH_DIM_FILTER_VERSION = 1


def _select_top_features_per_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    target_n: int,
    task_type: str,
) -> np.ndarray:
    """Fit LightGBM on train fold, return indices of top-N features.

    Per-fold: no val-fold labels leak into feature selection. Falls back
    to sklearn RandomForest if lightgbm is unavailable.
    """
    if _is_grid_view(X_train):
        # ⛔ This filter reads a 2-D matrix and nothing else. `np.nan_to_num`
        # below gathers a lazy `WindowedView` into every window it stands for,
        # and the caller then does `X_train[:, top_idx]`, which on a
        # (samples, time steps, features) view indexes the TIME-STEP axis -- it
        # would cut time steps and call them features, and nothing would raise
        # because the shapes still line up. Refused here as well as skipped at
        # the call site, so no later caller can mis-index in silence.
        raise ValueError(
            '_select_top_features_per_fold reads a 2-D (samples, features) '
            f'matrix; this one has shape {tuple(X_train.shape)}. On a '
            'per-series or per-time-step view the top-N cut would index the '
            'time-step axis, not the feature axis.')
    X_clean = np.nan_to_num(X_train, nan=0.0, posinf=1e6, neginf=-1e6)
    try:
        from kirby.hybrid import lgbm_n_jobs
        if task_type == 'classification':
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(n_estimators=50, max_depth=5,
                                    random_state=42, n_jobs=lgbm_n_jobs(), verbose=-1)
        else:
            from lightgbm import LGBMRegressor
            model = LGBMRegressor(n_estimators=50, max_depth=5,
                                   random_state=42, n_jobs=lgbm_n_jobs(), verbose=-1)
    except ImportError:
        if task_type == 'classification':
            from sklearn.ensemble import RandomForestClassifier as _M
        else:
            from sklearn.ensemble import RandomForestRegressor as _M
        model = _M(n_estimators=50, max_depth=5, random_state=42, n_jobs=-1)
    model.fit(X_clean, y_train)
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-target_n:]
    top_idx.sort()
    return top_idx


def _scorer_for_metric_fn(metric_fn, task_type):
    """sklearn scorer for the metric this run reports.

    metric_fn is one of the callables in BUILTIN_METRICS, so its direction is
    looked up there rather than guessed. Falls back to accuracy / r2 when the
    caller passes nothing or hands in a callable from outside that table —
    which is what every call site did before 2026-09-04.
    """
    if metric_fn is not None:
        for _name, (_fn, _lower) in BUILTIN_METRICS.items():
            if _fn is metric_fn:
                from sklearn.metrics import make_scorer
                # Metrics that need a RANKING, not a thresholded class label.
                # make_scorer defaults to response_method='default', which
                # resolves to predict — so before 2026-09-10 the hyperparameters
                # on every auc dataset were chosen on AUROC computed from hard
                # 0/1 labels, while the number reported for that same estimator
                # comes from _predict_for_metric, which returns
                # predict_proba[:, 1]. Two different quantities, and the search
                # never saw the one that gets reported.
                # Fixed 2026-09-10 (metric-direction audit).
                if _name in ('auc',):
                    try:
                        return make_scorer(
                            _fn, greater_is_better=not _lower,
                            response_method=('predict_proba', 'decision_function'))
                    except TypeError:
                        # sklearn < 1.4 spells it needs_proba=True and has no
                        # fallback chain. Better a probability scorer than a
                        # thresholded one.
                        return make_scorer(_fn, greater_is_better=not _lower,
                                           needs_proba=True)
                return make_scorer(_fn, greater_is_better=not _lower)
    return 'accuracy' if task_type == 'classification' else 'r2'


def _tune_on_training_fold(model, X_train, y_train, task_type,
                           groups=None, n_iter: int = 20, seed: int = 42,
                           model_name: Optional[str] = None,
                           metric_fn: Optional[Callable] = None):
    """Tune one estimator on the rows and FEATURES it is about to be fitted on.

    Every score KIRBy reports comes from a model fitted on ONE feature matrix:
    a single representation for a baseline, or the hybrid's selected features
    for a hybrid cell. tune_models tunes on the hstack of every base
    representation instead, so before 2026-09-03 a tuned hyperparameter was
    chosen on a 15k-wide matrix the model is never fitted on. This tunes on
    the matrix that is actually used.

    X_train / y_train are the TRAINING rows of the current fold, so the
    validation rows this estimator is scored on are not seen here.

    Returns a new estimator with the chosen parameters, or the original when
    there is no search space, too few rows, or the search raises. Never
    fatal — an untuned estimator is a worse estimator, not a wrong one.
    """
    from sklearn.model_selection import RandomizedSearchCV, GroupKFold, KFold
    from sklearn.pipeline import Pipeline as _Pipeline

    name = model_name or _model_name_for_search_space(model)
    grid = _HP_SEARCH_SPACES.get(name)
    if grid is None or model is None:
        return model
    grid = _filter_grid_to_model(grid, model)
    if not grid:
        return model

    n_tune_folds = 3
    if len(y_train) < n_tune_folds * 2:
        return model

    cv_args = {}
    if groups is not None and len(np.unique(groups)) >= n_tune_folds:
        cv = GroupKFold(n_splits=n_tune_folds)
        cv_args['groups'] = groups
    else:
        cv = KFold(n_splits=n_tune_folds, shuffle=True, random_state=seed)

    # Score the inner folds on the RUN'S metric, not on r2/accuracy. Same
    # ranking for an RMSE dataset; a different one for spearman and
    # f1_weighted, which would otherwise tune to a target nobody reports.
    scoring = _scorer_for_metric_fn(metric_fn, task_type)
    try:
        # NO StandardScaler here. Every caller hands in the matrix it is about
        # to fit on, already prepared: _evaluate_single leaves a binary
        # representation RAW and scales a continuous one, _evaluate_hybrid_config
        # and _outer_fit_score scale. Re-scaling inside the search picked
        # parameters on a standardised ECFP that were then applied to a raw one,
        # and double-scaled everything else.
        pipe = _Pipeline([('model', deepcopy(model))])
        search = RandomizedSearchCV(
            pipe, _prefix_grid(grid),
            n_iter=min(n_iter, _count_grid_size(grid)), cv=cv, scoring=scoring,
            random_state=seed, n_jobs=1, error_score=np.nan)
        search.fit(X_train, y_train, **cv_args)
        # error_score=np.nan turns a scoring failure into a NaN rather than an
        # exception, so the `except` below never fires for it. One NaN fold makes
        # a candidate's mean NaN; if EVERY candidate is NaN, sklearn's
        # best_index_ falls back to 0 and this would return the first randomly
        # sampled combination as if it had won. Say so and keep the untuned
        # estimator. Added 2026-09-10 (metric-direction audit).
        if not np.isfinite(getattr(search, 'best_score_', np.nan)):
            print(f"  !! tuning {name or type(model).__name__} scored NaN on every "
                  f"sampled combination; keeping the untuned estimator")
            return model
        best = search.best_estimator_.named_steps['model']
    except Exception:
        return model
    if 'LGBM' in type(best).__name__:
        best.set_params(verbose=-1)
    elif hasattr(best, 'verbose'):
        try:
            best.set_params(verbose=0)
        except Exception:
            pass
    # Carry the stamp so _set_knn_k keeps the k this search chose. Without it
    # the k is overwritten with 5 two lines later and the tuning is discarded.
    for _attr in (KNN_TUNED_K_ATTR,):
        if getattr(model, _attr, False):
            setattr(best, _attr, True)
    return best


def _model_name_for_search_space(model) -> Optional[str]:
    """Map an estimator to its _HP_SEARCH_SPACES key by class name."""
    if model is None:
        return None
    c = type(model).__name__.lower()
    if 'randomforest' in c:
        return 'rf'
    if 'xgb' in c:
        return 'xgboost'
    if 'lgbm' in c or 'lightgbm' in c:
        return 'lightgbm'
    if 'kneighbors' in c:
        return 'knn'
    if 'mlp' in c:
        return 'mlp'
    if c.startswith('sv'):
        return 'svm'
    if 'gaussianprocess' in c:
        return 'gp'
    if 'catboost' in c:
        return 'catboost'
    return None


# Attribute stamped on a KNN estimator whose n_neighbors was chosen by
# tune_models and must therefore survive to the fit. It rides on the object,
# so it reaches every scorer that deep-copies the model — including the 21
# _evaluate_allocation sites in hybrid.py — without threading a flag through
# any of them. deepcopy preserves it; sklearn's clone would not, and nothing
# on this path clones.
#
# MIRRORED in hybrid.py, which by convention imports nothing from this file.
# The two strings must stay equal or hybrid.py's own KNN evaluator falls back
# to k=5 and a tuned run reads as an untuned one.
KNN_TUNED_K_ATTR = '_kirby_tuned_k'


def _set_knn_k(m, n_train: int) -> None:
    """Choose n_neighbors on a KNN estimator immediately before it is fitted.

    Default: k = min(5, sqrt(n_train)). That is exactly 5 for any training
    fold of 25 rows or more, so it is the constant behind every KNN number
    KIRBy has reported. Unchanged unless the estimator is stamped.

    Stamped (find_best_hybrid(tune=True, tune_knn_k=True)): the n_neighbors
    tune_models chose is kept, clamped to n_train - 1 so the fit cannot raise.

    No-op on any estimator without n_neighbors.
    """
    if not (hasattr(m, 'n_neighbors') and hasattr(m, 'set_params')):
        return
    if getattr(m, KNN_TUNED_K_ATTR, False):
        k = int(getattr(m, 'n_neighbors', 5) or 5)
    else:
        k = min(5, max(1, int(np.sqrt(n_train))))
    # Clamp is a no-op on the default path: k is at most 5 and at most
    # sqrt(n_train), so k <= n_train - 1 already for every n_train >= 2.
    k = max(1, min(k, max(1, n_train - 1)))
    m.set_params(n_neighbors=k)


def _evaluate_single(
    X: np.ndarray,
    y: np.ndarray,
    model,
    groups: Optional[np.ndarray],
    n_folds: int,
    metric_fn: Callable,
    seed: int = 42,
    cv_splitter=None,
    secondary_metric_fns: Optional[Dict[str, Callable]] = None,
    task_type: Optional[str] = None,
    return_fold_scores: bool = False,
    train_labels: Optional[np.ndarray] = None,
    tune_per_fold: bool = False,
    tune_n_iter: int = 20,
    score_on_noisy_labels: bool = False,
    # The kind of input, threaded from _find_best_hybrid_inner. 'vector' is
    # what every existing caller gets, and the whole 2-D path ignores it.
    input_kind: str = INPUT_KIND_VECTOR,
    # How many periods the label horizon reaches over, for the walk-forward
    # folds of per-time-step input. 0 drops no training period.
    label_horizon: Optional[int] = None,
    # The per-fold scaling and missing-value fill of a per-series or
    # per-time-step view: a callable giving a fresh PerFoldPreprocessing
    # (grid_preprocessing_factory). None with a 2-D view is every vector
    # caller, and the 2-D path never looks at it.
    prep_factory=None,
    dataset_name: Optional[str] = None,
    # The downstream model's name, which chooses the missing-value policy of a
    # grid view: a tree model that reads a missing value itself gets it as it
    # is where its source does that. None is every vector caller.
    model_name: Optional[str] = None,
) -> Union[Tuple[float, float], Tuple[float, float, Dict[str, Tuple[float, float]]]]:
    """Evaluate one (X, model) with CV.

    train_labels: optional noisy full-length label column. When given, the model
    TRAINS on train_labels[train_idx] but is always SCORED on the clean y[val_idx].
    None (the default) means train_labels is y — byte-identical to the old behaviour.

    score_on_noisy_labels: score the validation rows on train_labels too, so a
    run under label noise has no clean label anywhere. Off by default.

    Returns (mean_score, std_score) if no secondary metrics.
    Returns (mean_score, std_score, {name: (mean, std)}) if secondary metrics provided.

    When return_fold_scores=True, the raw per-fold primary-metric score list is
    appended as the FINAL tuple element (i.e. (mean, std, folds) with no
    secondary metrics, or (mean, std, sec_results, folds) with them). Additive:
    the sole caller (_evaluate_baselines) opts in; the default keeps the
    historical 2-/3-tuple return for any other reader.

    When X has more than HIGH_DIM_FILTER_THRESHOLD features, a per-fold
    LightGBM feature importance filter is applied (train fold only → top N,
    applied to both train and val for that fold). Target N is 500 if the
    dataset has >= 1000 samples else 200. This is a standalone-eval-only
    safeguard — hybrid search itself is unaffected.
    """
    splitter, use_groups = _make_cv_splitter(groups, n_folds, seed,
                                             cv_splitter=cv_splitter, task_type=task_type,
                                             input_kind=input_kind,
                                             label_horizon=label_horizon,
                                             shrink_to_fit=True)
    split_args = (X, y, groups) if use_groups else (X, y)
    # For per-time-step input `groups` holds each sample's period, which the
    # daily rank correlation needs; None for every other kind, which opens no
    # context and leaves the vector path as it was.
    _periods = groups if input_kind == INPUT_KIND_PER_TIME_STEP else None
    scores = []
    sec_scores = {name: [] for name in (secondary_metric_fns or {})}

    # Reuse the filter parameters, but check the training width on each fold.
    #
    # ⛔ NEVER ON A PER-SERIES OR PER-TIME-STEP VIEW. The cut is
    # `X_train[:, top_idx]`, which on a (samples, time steps, features) view
    # indexes the TIME-STEP axis, so the baseline would be scored on a handful
    # of time steps of every feature and stored as a feature cut. The widest
    # view of her two lists is MASTER's full 8-day window at 1,768 features, so
    # the threshold of 5,000 fires on none of them today and this guard changes
    # no number; the five other per-fold sites in this loop already have it.
    # The baseline is scored at the view's full width instead, which is what
    # every narrower representation gets.
    _hd_grid_view = _is_grid_view(X)
    if _hd_grid_view and X.shape[-1] > HIGH_DIM_FILTER_THRESHOLD:
        warn_once(
            f'a per-series or per-time-step view of {int(X.shape[-1])} '
            f'features is wider than the high-dimension baseline filter\'s '
            f'{HIGH_DIM_FILTER_THRESHOLD}, and that filter cuts the LAST axis '
            f'of a 2-D matrix only. The baseline for this view is scored at '
            f'its full width; nothing is cut.')
    _hd_target_n = 500 if len(y) >= 1000 else 200
    _hd_task_type = (task_type
                     if task_type in ('classification', 'regression')
                     else 'regression')

    # 0/1 features are left raw and the rest standardised, feature by feature,
    # decided on each fold's training rows (kirby.scaling.FeatureScaler,
    # Adelaide 2026-10-05). Until then this tested the WHOLE matrix: a uint8
    # matrix was left raw whatever its values, and one count feature in an
    # otherwise 0/1 matrix standardised every bit.

    # Label-noise contract: TRAIN labels may be noisy, VALIDATION labels never are.
    # `train_labels` is the noisy full column (or None / `y` itself when clean), so
    # y_train comes from it while y_val always comes from the clean `y`.
    _y_tr_src = y if train_labels is None else train_labels
    # score_on_noisy_labels lifts the validation half of that contract too: the
    # winner is then picked without a clean label anywhere, which is what a
    # practitioner holding noisy labels actually has.

    for train_idx, val_idx in splitter.split(*split_args):
        X_train, X_val = _training_split(X, train_idx, val_idx)
        y_train = label_rows(_y_tr_src, train_idx)
        y_val = (_noisy_held_out(train_labels, val_idx, train_idx)
                 if (score_on_noisy_labels and train_labels is not None)
                 else y[val_idx])

        # Per-fold high-dim filter — fit LGBM on train only, pick top N
        # features, apply to this fold's train and val.
        if (not _hd_grid_view and X_train.shape[-1] > HIGH_DIM_FILTER_THRESHOLD
                and X_train.shape[-1] > _hd_target_n):
            top_idx = _select_top_features_per_fold(
                X_train, y_train, _hd_target_n, _hd_task_type)
            X_train = X_train[:, top_idx]
            X_val = X_val[:, top_idx]

        # A per-series or per-time-step view is scaled and filled on this
        # fold's training samples before the model sees it; a 2-D matrix goes
        # through FeatureScaler and _impute_nan exactly as it did.
        if _is_grid_view(X_train):
            _p, _ = fit_fold_preprocessing(
                {'x': X_train}, prep_factory=prep_factory,
                dataset_name=dataset_name)
            X_train_s = _transform_one_view(X_train, _p.get('x'),
                                            model_name=model_name)
            X_val_s = _transform_one_view(X_val, _p.get('x'),
                                          model_name=model_name)
        else:
            X_train_s, X_val_s, _ = _scale_and_fill_fold(X_train, X_val)

        m = deepcopy(model)
        _fg = groups[train_idx] if groups is not None else None
        if tune_per_fold:
            # Tune on THIS representation's training rows, not on the hstack
            # of every representation. This is the matrix m is fitted on.
            m = _tune_on_training_fold(m, X_train_s, y_train, task_type,
                                       groups=_fg, n_iter=tune_n_iter,
                                       seed=seed, metric_fn=metric_fn)
        _set_knn_k(m, len(train_idx))
        _fit_model(m, X_train_s, y_train, groups=_fg)
        y_pred = _predict_for_metric(m, X_val_s, metric_fn)
        # One block over the primary metric AND the secondary ones: they are
        # scored on the same y_val rows, so they need the same periods.
        with _period_rows(_periods, val_idx):
            scores.append(metric_fn(y_val, y_pred))

            if secondary_metric_fns:
                y_pred_labels = m.predict(X_val_s)
                for sec_name, sec_fn in secondary_metric_fns.items():
                    try:
                        sec_scores[sec_name].append(sec_fn(y_val, y_pred_labels))
                    except Exception:
                        pass

    mean, std = float(np.mean(scores)), float(np.std(scores))
    _folds_out = [float(s) for s in scores]
    if secondary_metric_fns is None:
        return (mean, std, _folds_out) if return_fold_scores else (mean, std)

    sec_results = {}
    for sec_name, vals in sec_scores.items():
        if vals:
            sec_results[sec_name] = (float(np.mean(vals)), float(np.std(vals)))
    if return_fold_scores:
        return mean, std, sec_results, _folds_out
    return mean, std, sec_results


def _hash_feature_selection(feature_info: dict) -> str:
    """Share a score only for the same ordered features within a model and fold."""
    # apply_feature_selection and apply_augmentation_selection both use
    # insertion order. Donors can appear in a different order on another fit.
    parts = []
    demoted = feature_info.get('demoted_reps') or {}
    for donor, source in ((False, feature_info),
                          (True, feature_info.get('augmentation_info') or {})):
        for name, info in source.items():
            if not isinstance(info, dict) or 'selected_indices' not in info:
                continue
            indices = np.asarray(info['selected_indices']).ravel()
            # A donor taken from a restricted representation uses positions
            # within that selection. Record which original features they are.
            if donor and name in demoted and indices.size:
                indices = np.asarray(demoted[name])[indices]
            parts.append((donor, name, tuple(int(i) for i in indices)))
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def _reraise_if_environment(exc, where):
    """Let a missing-library error out of a per-configuration handler.

    ⛔ THE RULE, already stated for the dnn evaluator at hybrid.py:2925-2930:
    "A missing library is an environment mistake and now stops the run; a failed
    fit is still a fallback, because it is a property of those rows."

    The search loop did not follow it. Its per-configuration handlers catch
    Exception and DROP the configuration, which is right for a fit that blew up
    on one fold's rows and wrong for an absent import — that fails every
    configuration identically. Measured 2026-09-18: a run of
    compare_nested_vs_reselection.py on a node without lightgbm caught the same
    ImportError on every configuration of the grid, printed the traceback
    thousands of times, produced zero rows and exited as though it had searched.
    Under speed='fast' lightgbm_gain is the ONLY importance method, so not one
    configuration could survive.

    A per-configuration handler cannot tell those apart by itself. This can:
    ImportError and ModuleNotFoundError are properties of the environment, never
    of a configuration, so they stop the run where they are raised.
    """
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        raise RuntimeError(
            f"{where}: {type(exc).__name__}: {exc}\n"
            f"  A missing library is not a property of this configuration — it "
            f"fails EVERY configuration in the grid identically. Stopping here "
            f"rather than dropping {type(exc).__name__} once per configuration "
            f"and finishing with no rows. Check the environment (on ARC: "
            f"`. setup.sh`, and confirm the conda env is the one with the "
            f"dependencies, not `base`)."
        ) from exc


def _training_split_detail(model, train):
    """Count thresholds meeting the leaf size on the actual training features, before binning."""
    params = model.booster_.params
    minimum = params.get('min_data_in_leaf', params.get('min_child_samples'))
    if not isinstance(minimum, (int, np.integer)) or minimum < 1:
        return None
    train = np.asarray(train)
    if train.ndim != 2 or not np.issubdtype(train.dtype, np.number) or not np.isfinite(train).all():
        return None
    n, width = train.shape
    varying = np.count_nonzero(train.min(axis=0) < train.max(axis=0)) if n else 0
    usable = 0
    if n >= 2 * minimum:
        # The middle values must differ. Equal feature values cannot be split across leaves.
        low, high = minimum - 1, n - minimum
        samples = np.partition(train, [low, high], axis=0)
        usable = np.count_nonzero(samples[low] < samples[high])
    return (f'{n} training samples, {varying} of {width} features vary, '
            f'{usable} allow at least {minimum} samples on each side before binning')


def _prediction_failure(model, X, labels, predictions, *, train=None):
    """Describe an undefined score without printing any labels or predictions."""
    def counts(values, name):
        values = np.asarray(values).ravel()
        finite = values[np.isfinite(values)]
        return (f'{np.unique(finite).size} distinct finite {name} '
                f'({len(finite)} of {len(values)} finite)')

    detail = [counts(labels, 'labels'), counts(predictions, 'predictions')]
    if type(model).__name__ == 'LGBMRegressor' and hasattr(model, 'booster_'):
        splits = model.booster_.feature_importance(importance_type='split')
        detail.append(f'{int(splits.sum())} LightGBM splits using '
                      f'{np.count_nonzero(splits)} of {len(splits)} features')
        if train is not None and not np.any(splits):
            thresholds = _training_split_detail(model, train)
            if thresholds:
                detail.append(thresholds)
    if isinstance(model, _SkGPR) and hasattr(model, 'kernel_'):
        detail.append(f'fitted kernel {model.kernel_}')
        # A very small difference can disappear when adding the training mean.
        # Count differences before that addition. Never score these values here.
        kernel = model.kernel_(X, model.X_train_)
        detail.append(f'{np.count_nonzero(kernel)} of {kernel.size} nonzero kernel values')
        detail.append(counts(kernel @ model.alpha_, 'predictions before restoring the training scale'))
        if not np.any(kernel) and isinstance(model, WidthScaledGPR) and kernel.size:
            from scipy.spatial.distance import cdist

            # The fitted RBF uses exp(-distance**2 / (2 * length_scale**2)).
            # Measure separation even when that expression has rounded to zero.
            scale = float(model.kernel_.k1.length_scale)
            nearest = min(cdist(X[i:i + 32], model.X_train_).min() for i in range(0, len(X), 32))
            detail.append(f'closest training and validation samples {nearest:.6g} apart, '
                          f'{nearest / scale:.6g} fitted length scales')
    return ', '.join(detail)


def _papers_spearman(require_complete_search, metric_name, metric_fn, task_type, objective, input_kind):
    """Limit the constant prediction rule to the Papers predictive Spearman searches."""
    return (require_complete_search and bool(os.environ.get('KIRBY_PAPERS_RUN'))
            and metric_name == 'spearman' and metric_fn is BUILTIN_METRICS['spearman'][0]
            and task_type == 'regression' and objective == OBJECTIVE_PREDICTIVE
            and input_kind == INPUT_KIND_VECTOR)


def _constant_allocation(error, views, labels, groups, dataset, fold, evaluator, cache, memo):
    """Confirm every selected view, without inferring the cause from missing scores."""
    if not views or cache is None or memo is None or set(error.scores) != set(views):
        return None
    scores = cache.get((fold, evaluator, 'spearman'), {})
    if any(k not in scores or not np.isnan(scores[k]) or not np.isnan(error.scores[k])
           for k in views):
        return None

    # Earlier allocation files have no prediction evidence. Repeat each required
    # internal fit at most once per search, on the same samples. A fresh failure
    # has a memo entry of None and cannot qualify by retrying.
    unknown = [k for k in views if (fold, evaluator, k) not in memo]
    if unknown:
        from kirby.hybrid import _evaluate_allocation, internal_holdout_split
        defaults = cache.get((fold, evaluator), {})
        it, iv = internal_holdout_split(len(labels), labels, groups, dataset_name=dataset)
        for name in unknown:
            if name not in defaults or not np.isfinite(defaults[name]):
                return None
            x = views[name]
            x_train, x_val, _ = _scale_and_fill_fold(x[it].copy(), x[iv].copy())
            score, predictions = _evaluate_allocation(
                x_train, x_val, labels[it], labels[iv], internal_evaluator=evaluator,
                return_predictions=True, is_clf=False, graded_out={}, groups_train=None)
            if not np.isfinite(score) or max(score, 0.) != defaults[name]:
                return None
            memo[fold, evaluator, name] = _undefined_spearman.constant(labels[iv], predictions)

    checked = [memo[fold, evaluator, k] for k in views]
    if not checked[0] or any(item != checked[0] for item in checked):
        return None
    return dict(checked[0], allocation_views=sorted(views))


def _evaluate_hybrid_config(
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    allocation_method: str,
    budget: int,
    importance_method: str,
    model,
    model_name: str,
    internal_evaluator: str = 'match',
    tune_per_fold: bool = False,
    tune_n_iter: int = 20,
    groups: Optional[np.ndarray] = None,
    n_folds: int = 5,
    metric_fn: Callable = None,
    metric_name: Optional[str] = None,
    seed: int = 42,
    step_size: int = 5,
    augmentations: Optional[Dict[str, np.ndarray]] = None,
    augmentation_strategy: str = 'uncapped',
    augmentation_threshold: Optional[float] = None,
    augmentation_budget: int = 20,
    aug_per_source_budget: Optional[int] = None,
    # Names in `augmentations` that go into every hybrid whole, outside the
    # budget, with no test (Adelaide 2026-11-05). Part of every cache key and
    # of the Blueprint.
    forced_augmentations: Optional[List[str]] = None,
    candidate_ranking: str = 'residual_correlation',
    lower_is_better: bool = False,
    # Direction of the quantity `baselines` holds, which is NOT always
    # lower_is_better: under a blend containing prediction the winner is scored
    # on a correlation and lower_is_better is flipped to False, while the
    # per-representation baselines stay in the dataset's own metric. None means
    # "same as lower_is_better", which is every caller that does not blend.
    # Added 2026-09-10 (metric-direction audit).
    baselines_lower_is_better: Optional[bool] = None,
    fold_reps: Optional[Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = None,
    precomputed_folds: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    cv_splitter=None,
    importance_cache: Optional[Dict] = None,
    alloc_cache: Optional[Dict] = None,
    # How many base representations this configuration is allowed to use.
    # None = all of them. An integer N keeps the N best on THIS fold, ranked by
    # the fold's own allocation scores — the per-representation score the chosen
    # internal evaluator gives under the chosen objective, computed on the
    # internal carve inside the fold's training rows. Ranking on the whole
    # dataset's single-representation baselines instead would let the choice see
    # every fold's validation rows, so that is not done.
    rep_count: Optional[int] = None,
    selection_dedup: Optional[Dict] = None,
    greedy_tolerance: float = 0.0,
    augmentation_margin: float = 0.0,
    augmentation_fraction: Optional[float] = None,
    objective: str = OBJECTIVE_PREDICTIVE,
    fold_indices: Optional[List[int]] = None,
    # Persistent hybrid_eval dedup cache. Active only for top_k
    # allocations where the selected rep subset is predictable from
    # per-fold alloc scores. `dataset_name` and `task_type` are required
    # for the cache to activate; if either is missing the cache silently
    # no-ops and behaviour is identical to pre-D.2.
    dataset_name: Optional[str] = None,
    task_type: Optional[str] = None,
    baselines: Optional[Dict[str, Dict[str, float]]] = None,
    use_hybrid_eval_cache: bool = True,
    train_labels: Optional[np.ndarray] = None,
    noise_id: Optional[str] = None,
    score_on_noisy_labels: bool = False,
    row_index: Optional[np.ndarray] = None,
    structural_pairs: Optional[dict] = None,
    # The kind of input, threaded from _find_best_hybrid_inner. 'vector' is
    # what every existing caller gets, and the whole 2-D path ignores it.
    input_kind: str = INPUT_KIND_VECTOR,
    tabular_transformation: bool = False,
    # How many periods the label horizon reaches over, for the walk-forward
    # folds of per-time-step input. 0 drops no training period.
    label_horizon: Optional[int] = None,
    # The per-fold scaling and missing-value fill of a grid view. See
    # grid_preprocessing_factory; None is every vector caller.
    prep_factory=None,
    require_complete_search: bool = False,
    allocation_constants: Optional[Dict] = None,
) -> dict:
    """Evaluate a single hybrid configuration. Returns result dict.

    row_index / structural_pairs: MCS structural fidelity inside the search.
    `structural_pairs` is {'I','J','mcs'}, where I and J are row numbers into
    the WHOLE dataset. `row_index` gives the whole-dataset row number of each
    row of `base_reps`, in order. Under nested CV the search only sees the
    outer-training rows and renumbers them from 0, so without `row_index` a
    stored pair "molecule 4012 against molecule 88" cannot be located and MCS
    fidelity was computable only at the outer test fold. With it, each fold's
    validation rows are mapped back to whole-dataset numbers and structural
    fidelity rides along as a per-fold secondary metric named
    'struct_fidelity'. Same trick nested_cv_evaluate already uses to give the
    per-fold representation factories whole-dataset row numbers.

    Supplying them does NOT change which configuration wins -- the returned
    score is still the objective's own statistic. Structure is recorded, not
    optimised.

    train_labels / noise_id: label-noise support. The hybrid is constructed and the
    model fitted on train_labels[train_idx] (noisy when a NoiseSpec is active), while
    scoring always uses the clean labels[val_idx]. `noise_id` namespaces the
    hybrid_eval dedup cache, whose path carries no labels hash and would otherwise
    return clean-label results for a noisy run.

    Args:
        fold_indices: If set, only evaluate these fold indices (0-based).
            None (default) evaluates all folds.
    """
    from kirby.hybrid import (ConstantAugmentation, NoAllocationScores, create_hybrid,
                              apply_feature_selection, apply_augmentation_selection)

    start_time = time.time()
    _step_seconds = {'build hybrid': 0.0, 'tune model': 0.0,
                     'fit model': 0.0, 'predict': 0.0}

    # Identity of the MCS pair set, so a run that records structural fidelity
    # and a run that does not cannot be served each other's cached folds.
    _struct_pairs_id = None
    if structural_pairs is not None and row_index is not None:
        try:
            _struct_pairs_id = _hash_bytes(
                np.ascontiguousarray(
                    np.asarray(structural_pairs['I'], dtype=np.int64)).tobytes()
                + np.ascontiguousarray(
                    np.asarray(structural_pairs['J'], dtype=np.int64)).tobytes()
                + np.ascontiguousarray(
                    np.asarray(row_index, dtype=np.int64)).tobytes())
        except Exception:
            _struct_pairs_id = 'unhashable'

    # Use precomputed folds if available (ensures identical splits with fine-tuned reps)
    if precomputed_folds is not None:
        fold_splits = precomputed_folds
    else:
        # task_type MUST be threaded: for classification it selects
        # StratifiedGroupKFold. The baseline arm (_evaluate_single) already
        # passes it, so omitting it here gave the two arms DIFFERENT fold
        # partitions on every classification dataset — making hybrid and
        # baseline fold_scores non-comparable fold-for-fold.
        splitter, use_groups = _make_cv_splitter(groups, n_folds, seed,
                                                 cv_splitter=cv_splitter,
                                                 task_type=task_type,
                                                 shrink_to_fit=True,
                                                 input_kind=input_kind,
                                                 label_horizon=label_horizon)
        sample_X = next(iter(base_reps.values()))
        split_args = (sample_X, labels, groups) if use_groups else (sample_X, labels)
        fold_splits = list(splitter.split(*split_args))

    # Each sample's period, for the daily rank correlation. None for every kind
    # but per-time-step, which opens no context and leaves the vector path as
    # it was.
    _periods = groups if input_kind == INPUT_KIND_PER_TIME_STEP else None

    fold_scores = []
    fold_n_features = []
    fold_metric_dicts = []   # full classic metric set per fold
    constant_folds = {}
    constant_message = None
    # (fold number, what it raised) for every fold this configuration lost.
    # A configuration that lost any fold is refused below.
    _failed_folds: List[Tuple[int, str]] = []
    # Which extra features each fold actually kept: {fold: {donor: [indices]}}.
    # Nothing recorded this before, so a winning recipe could not be explained
    # or checked afterwards -- the stored recipe named the strategy and the
    # per-donor cap, never the features that survived. Recorded as DATA on the
    # blueprint, not as part of the cache key, so no stored result changes
    # identity and no result database has to be rebuilt.
    fold_kept_aug = {}
    # {fold: {rep_name: n_features}} — the base budget split this fold used.
    fold_allocation = {}
    any_imputation = False

    _eval_fold_indices = range(len(fold_splits)) if fold_indices is None else fold_indices

    # Precompute shared cache-key components for this call.
    # Only built when the hybrid_eval cache is actually active — every
    # other call path short-circuits _hybrid_cache_enabled below.
    _sim_mode = _is_geometry_objective(objective)
    # A blend that contains 'predictive' is neither: a model IS fitted, and its
    # prediction is then combined with the geometry numbers on the same rows.
    _blend_with_model = _blend_needs_model(objective)
    _is_clf_task = (task_type == 'classification')
    # RETIRED 2026-09-11, by the owner's decision. The per-fold store is off.
    #
    # It was off already, in two ways at once, and had been since the top_N
    # allocation methods left the searched set on 2026-09-01. It turned on only
    # for a method whose name begins 'top_', and the five methods a search uses
    # are performance_weighted, power_2, softmax_T1, rank_exp_d0.3 and
    # wglobal_power2. Forced on with top_2 it still stored nothing: it guesses
    # which representations the allocation will pick, then refuses to store
    # unless the guess was right, and on every fold measured it guessed two and
    # the allocation picked three.
    #
    # It also keyed on the wrong thing. The filename named the representations
    # the allocation picked, not the ones it picked them FROM — and the pool
    # sets the shift applied to the scores, so the same three winners take
    # different feature counts out of different pools. Measured on five
    # representations at budget 60: the full pool gave 22, 20 and 18 features,
    # and dropping one representation should have given 25, 20 and 15. Sharing
    # one cache directory, the second run was handed the first's fold scores.
    #
    # What it would have bought, had it worked: a job killed by its time limit
    # keeps the folds it finished, because a configuration's score is stored
    # only once every fold is done. The owner's call is that the suite's
    # searches do not die that way often enough to pay for three fixes.
    #
    # The path builders and metadata builder below are left in place, unused, so
    # reviving this is one flag rather than a rewrite.
    _hybrid_cache_enabled = False
    if _hybrid_cache_enabled:
        # Hash the TRAIN-side label column. Under train-only noise the clean `labels`
        # array is identical between a clean and a noisy run, so hashing it would make
        # the meta blind to the very thing that changed.
        _labels_hash = _hash_bytes(_canonical_bytes(
            labels if train_labels is None else train_labels))
        _aug_names_t = (tuple(sorted(augmentations.keys()))
                        if augmentations else ())
        _aug_hashes_t = (_hash_rep_dict(augmentations)
                         if augmentations else ())

    for fold_idx in _eval_fold_indices:
        train_idx, val_idx = fold_splits[fold_idx]
        train_reps, val_reps = {}, {}
        for k, v in base_reps.items():
            train_reps[k], val_reps[k] = _training_split(v, train_idx, val_idx)
        # Label-noise contract: the hybrid is BUILT and the model TRAINED on
        # (possibly noisy) train labels; scoring at the bottom of this loop always
        # uses the clean val labels.
        y_train = (labels[train_idx] if train_labels is None
                   else label_rows(train_labels, train_idx))
        # score_on_noisy_labels lifts the validation half of that contract too,
        # so a run under label noise picks its winner with no clean label
        # anywhere. Off by default; find_best_hybrid rides it on `tier` and on
        # noise_id, so a run with it on never reads a run with it off.
        y_val = (_noisy_held_out(train_labels, val_idx, train_idx)
                 if (score_on_noisy_labels and train_labels is not None)
                 else labels[val_idx])

        # Merge fine-tuned reps into train/val reps for this fold
        if fold_reps and fold_idx in fold_reps:
            for rep_name, (ft_train, ft_val) in fold_reps[fold_idx].items():
                train_reps[rep_name] = ft_train
                val_reps[rep_name] = ft_val

        # A per-series or per-time-step view is scaled and its missing values
        # filled here, on this fold's training samples, before the budget is
        # split -- two of her sources scale inside a period and a period is a
        # property of the panel, which the gathered windows no longer carry.
        # Every vector view comes back untouched and is scaled where it always
        # was, below the hybrid build.
        #
        # The policy here is the DOWNSTREAM MODEL's, because that is the model
        # fitted on the features this configuration selects. The configuration's
        # internal evaluator can want the other one -- `lightgbm_per_time_step`
        # as the model and `lstm` as the evaluator is one of the four pairs her
        # placeholder set makes -- and the evaluator asks the view for its own
        # policy where it is scored (`hybrid.view_for_consumer`, called in
        # allocate_performance_weighted and allocate_weighted_global). Both
        # policies come off this one fitted object, so the second one costs an
        # object and gathers nothing.
        _fold_preps, _ = fit_fold_preprocessing(
            train_reps, prep_factory=prep_factory, dataset_name=dataset_name)
        if _fold_preps:
            train_reps = transform_fold_views(train_reps, _fold_preps,
                                              model_name=model_name)
            val_reps = transform_fold_views(val_reps, _fold_preps,
                                            model_name=model_name)

        # Split augmentations per fold
        train_augs = None
        val_augs = None
        if augmentations is not None:
            train_augs = {name: X[train_idx] for name, X in augmentations.items()}
            val_augs = {name: X[val_idx] for name, X in augmentations.items()}

        # Look up precomputed importance for this (fold, importance_method)
        fold_importance = None
        if importance_cache is not None:
            fold_importance = importance_cache.get((fold_idx, importance_method))
            # The pre-pass recorded this method as failed on this fold. Refuse
            # the configuration rather than hand create_hybrid a None, which it
            # reads as "not precomputed" and answers by computing the same
            # method again -- once per configuration that names it. The refusal
            # is recorded in the search's config_failures with this reason, as
            # every other raising configuration is.
            if (input_kind != INPUT_KIND_VECTOR
                    and isinstance(fold_importance, ImportanceFailed)):
                raise ValueError(
                    f"importance method {importance_method!r} failed on fold "
                    f"{fold_idx} in this search's pre-pass "
                    f"({fold_importance.error}), so it has no scores and is "
                    f"not computed again for the rest of the search. Every "
                    f"configuration using it is refused.")

        # Look up precomputed allocation scores for this (fold, evaluator).
        # Prefer metric-specific scores when available.
        # In similarity mode the precomputed alloc scores are model-prediction
        # based (and the 'sac' entry is a no-op 0.0 from the metric guard), so
        # they must NOT be reused — force the allocators to compute live SAC
        # per rep instead. This is what makes performance_weighted/top_* pick a
        # DIFFERENT rep composition under the similarity objective.
        # A BLEND must not use them either, for the same reason and with a
        # sharper failure: allocate_performance_weighted prefers
        # precomputed_scores over its own blend branch, so a blend handed
        # precomputed scores would split its budget by PREDICTION ALONE while
        # reporting itself under the blend's name. Nothing would raise.
        fold_alloc_scores = None
        if alloc_cache is not None and not _sim_mode and not _blend_with_model:
            if metric_name:
                fold_alloc_scores = alloc_cache.get((fold_idx, internal_evaluator, metric_name))
            if fold_alloc_scores is None:
                fold_alloc_scores = alloc_cache.get((fold_idx, internal_evaluator))

        # ── Top-N representation restriction ──
        # Keep only the N representations this fold's allocation scores rank
        # highest, then let the allocation method split the budget across those.
        # The scores are higher-is-better whatever the dataset's metric is
        # (_evaluate_allocation converts), so this sorts descending always.
        #
        # No silent fallback: a configuration that asked for N and cannot be
        # given a per-fold ranking would quietly run on the whole pool and be
        # stored under N, which is the kind of row that cannot be spotted later.
        if rep_count is not None and rep_count < len(train_reps):
            # In geometry and blend mode fold_alloc_scores is None on purpose —
            # the allocators compute their own scores live — so the ranking
            # comes from the geometry score find_best_hybrid computed once per
            # fold. It ranks only; the budget split is untouched.
            _rank_scores = fold_alloc_scores
            if not _rank_scores and alloc_cache is not None:
                _rank_scores = alloc_cache.get((fold_idx, _GEOMETRY_RANK_KEY))
            if not _rank_scores:
                raise ValueError(
                    f"rep_count={rep_count} needs this fold's allocation scores "
                    f"to rank the representations, and none were available "
                    f"(fold {fold_idx}, evaluator {internal_evaluator}). The "
                    f"similarity objective and blended objectives deliberately "
                    f"do not precompute them, and no geometry ranking was "
                    f"computed for this fold either.")
            _ranked = _view_order.ranked(train_reps, _rank_scores)
            _keep = set(_ranked[:rep_count])
            train_reps = {k: v for k, v in train_reps.items() if k in _keep}
            val_reps = {k: v for k, v in val_reps.items() if k in _keep}
            # None in geometry and blend mode, and it stays None: the
            # allocators score the surviving representations live.
            if fold_alloc_scores:
                fold_alloc_scores = {k: v for k, v in fold_alloc_scores.items()
                                     if k in _keep}

        # Persistent hybrid_eval cache — probe before compute.
        # Dedup applies when `alloc` is top_k and the predicted subset
        # equals another run's subset (e.g. two conditions whose top_3
        # both pick the same 3 reps). Miss cases pay only the
        # cost of predicting + hashing + one file stat.
        _he_cache_path = None
        _he_expected_meta = None
        if _hybrid_cache_enabled:
            _predicted_subset = _predict_top_k_subset(
                allocation_method, sorted(base_reps.keys()),
                fold_alloc_scores=fold_alloc_scores, baselines=baselines,
                evaluator_for_baseline=internal_evaluator,
                # The baselines' own direction, not the search's — see the
                # parameter note on baselines_lower_is_better above.
                lower_is_better=(lower_is_better
                                 if baselines_lower_is_better is None
                                 else baselines_lower_is_better),
            )
            if _predicted_subset is not None:
                # Identify the subset by NAME, not by neural-rep VALUE hash
                # (embeddings aren't bit-reproducible -> filename churned every
                # run -> cache never hit). subset_hashes is kept for the meta
                # record only and is now in ignore_keys, so value drift no longer
                # rejects the cache either.
                # Feature width is part of the subset's identity — see
                # _subset_name_hex. Taken from the live matrices, so it reflects
                # what this run will actually evaluate.
                _subset_widths = {
                    n: int(train_reps[n].shape[-1])
                    for n in _predicted_subset if n in train_reps
                }
                _subset_hex = _subset_name_hex(_predicted_subset, _subset_widths)
                _subset_hashes = tuple((name, 0) for name in sorted(_predicted_subset))
                _he_cache_path = _hybrid_eval_cache_path(
                    dataset_name=dataset_name,
                    subset_hash=_subset_hex,
                    alloc=allocation_method, imp=importance_method,
                    evaluator=internal_evaluator, budget=budget,
                    fold_idx=fold_idx, n_folds=len(fold_splits),
                    seed=seed, model_name=model_name,
                    aug_strategy=augmentation_strategy,
                    aug_names=_aug_names_t,
                    aug_per_source_budget=aug_per_source_budget,
                    forced_augmentations=forced_augmentations,
                    noise_id=noise_id,
                    objective=objective,
                    tune=tune_per_fold,
                    tune_n_iter=tune_n_iter,
                )
                _he_expected_meta = _make_hybrid_eval_meta(
                    dataset_name=dataset_name,
                    subset_names=_predicted_subset,
                    subset_hashes=_subset_hashes,
                    alloc=allocation_method, imp=importance_method,
                    evaluator=internal_evaluator, budget=budget,
                    fold_idx=fold_idx, n_folds=len(fold_splits), seed=seed,
                    model_name=model_name,
                    train_idx=train_idx, val_idx=val_idx,
                    labels_hash=_labels_hash,
                    aug_strategy=augmentation_strategy,
                    aug_names=_aug_names_t, aug_hashes=_aug_hashes_t,
                    step_size=step_size,
                    candidate_ranking=candidate_ranking,
                    greedy_tolerance=greedy_tolerance,
                    augmentation_margin=augmentation_margin,
                    augmentation_fraction=augmentation_fraction,
                    augmentation_threshold=augmentation_threshold,
                    augmentation_budget=augmentation_budget,
                    aug_per_source_budget=aug_per_source_budget,
                    forced_augmentations=forced_augmentations,
                    metric_name=metric_name, task_type=task_type,
                    subset_widths=_subset_widths,
                    struct_pairs_id=_struct_pairs_id,
                    objective=objective,
                )
                _training_ids = _training_view_ids(base_reps)
                if _training_ids:
                    _he_expected_meta['training_view_ids'] = _training_ids
                _cached_eval = _load_cache_with_meta(
                    _he_cache_path, _he_expected_meta,
                    kind='hybrid_eval', verbose=False)
                # A disk entry WITHOUT a stored metric set (an older file) is
                # treated as a MISS so the fold recomputes the full set — never
                # mix metric-bearing and metric-less folds in one config.
                if _cached_eval is not None and _cached_eval.get('metrics') is not None:
                    fold_scores.append(_cached_eval['score'])
                    fold_n_features.append(_cached_eval['n_features'])
                    fold_metric_dicts.append(_cached_eval['metrics'])
                    if _cached_eval.get('had_imputation'):
                        any_imputation = True
                    # Also feed the in-memory selection_dedup so sibling
                    # configs within this call benefit.
                    if (selection_dedup is not None
                            and _cached_eval.get('selection_hash')):
                        selection_dedup[(fold_idx, model_name,
                                         _cached_eval['selection_hash'])] = (
                            _cached_eval['score'], _cached_eval['n_features'],
                            _cached_eval['metrics'])
                    continue

        try:
            # Pass fold-level groups for group-aware internal split
            fold_groups = groups[train_idx] if groups is not None else None
            _t_step = time.time()
            X_train, feature_info = create_hybrid(
                train_reps, y_train,
                allocation_method=allocation_method,
                budget=budget,
                step_size=step_size,
                importance_method=importance_method,
                internal_evaluator=internal_evaluator,
                augmentations=train_augs,
                augmentation_strategy=augmentation_strategy,
                augmentation_threshold=augmentation_threshold,
                augmentation_budget=augmentation_budget,
                aug_per_source_budget=aug_per_source_budget,
                forced_augmentations=forced_augmentations,
                candidate_ranking=candidate_ranking,
                model=model,
                metric_fn=metric_fn,
                lower_is_better=lower_is_better,
                precomputed_importance=fold_importance,
                precomputed_alloc_scores=fold_alloc_scores,
                greedy_tolerance=greedy_tolerance,
                augmentation_margin=augmentation_margin,
                augmentation_fraction=augmentation_fraction,
                groups=fold_groups,
                objective=objective,
                is_clf=_is_clf_task,
                # Whole-dataset row numbers of THIS fold's training rows, so a
                # struct_fid objective can split the budget by MCS fidelity
                # instead of by whatever else was to hand.
                row_index=(np.asarray(row_index)[train_idx]
                           if row_index is not None else None),
                structural_pairs=structural_pairs,
                # Per-time-step input carves create_hybrid's internal holdout
                # walk-forward, with the label horizon as the gap, so it holds
                # out the SAME rows the budget-score precompute measured on.
                input_kind=input_kind,
                label_horizon=label_horizon,
                dataset_name=dataset_name,
            )
            _step_seconds['build hybrid'] += time.time() - _t_step

            # A view can have fewer positive importances than its share of
            # the budget. Capped augmentation can then replace features.
            # Count the positions still present after both choices.
            fold_allocation[int(fold_idx)] = {
                str(name): int(np.size(feature_info.get(name, {}).get('selected_indices', ())))
                for name in train_reps
            }

            # Record the selected augmentation features separately.
            _kept_here = feature_info.get('augmentation_info') or {}
            if _kept_here:
                fold_kept_aug[int(fold_idx)] = {
                    str(_dn): [int(i) for i in
                               np.asarray(_di.get('selected_indices', []))]
                    for _dn, _di in _kept_here.items()
                }
            # base_only: the extras are selected and appended a few lines
            # below, so this call is the base block ON PURPOSE. Without the flag
            # apply_feature_selection warns that what comes back is a different
            # feature set from the one that was fitted -- the loudest line in an
            # augmented run, saying the opposite of what happened.
            X_val = apply_feature_selection(val_reps, feature_info,
                                            base_only=True)

            # Apply augmentation selection to val set.
            # Auto-demote (top_k) may have added demoted base reps to the
            # augmentation pool inside create_hybrid. train_augs was mutated
            # to include full-data slices (n_samples, n_top_features) for
            # demoted reps, so val indexing works directly.
            aug_info = feature_info.get('augmentation_info')
            if aug_info and train_augs is not None:
                # Rebuild val_augs to pick up any demoted reps added by auto-demote.
                # train_augs[name] for demoted reps is (n_full, top_k_features)
                # from create_hybrid, so val_idx slicing is safe.
                val_augs = {}
                for name in train_augs:
                    arr = train_augs[name]
                    if arr.shape[0] == len(labels):
                        # Full-data array (from auto-demote mutation)
                        val_augs[name] = arr[val_idx]
                    elif augmentations is not None and name in augmentations:
                        val_augs[name] = augmentations[name][val_idx]
                    else:
                        # No honest source for this augmentation's validation
                        # rows. Falling back to the full base representation was
                        # silently WRONG: an auto-demoted rep was trained on its
                        # top-importance columns and would then be validated on
                        # the FIRST columns of the same rep, because the stored
                        # indices are positions into the demoted block and the
                        # bounds check passes on the wider matrix.
                        raise KeyError(
                            f"augmentation {name!r} has no validation-side "
                            f"source: it is not in the augmentation dict and "
                            f"carries no full-length array. Its training "
                            f"columns cannot be located on the held-out rows.")
                aug_val_features = apply_augmentation_selection(val_augs, aug_info)
                if aug_val_features is not None:
                    X_val = np.concatenate([X_val, aug_val_features], axis=-1)
        except Exception as _fold_err:
            if _papers_spearman(require_complete_search, metric_name, metric_fn,
                                task_type, objective, input_kind):
                stats, width = None, None
                if isinstance(_fold_err, NoAllocationScores):
                    stats = _constant_allocation(
                        _fold_err, train_reps, y_train, fold_groups, dataset_name, fold_idx,
                        internal_evaluator, alloc_cache, allocation_constants)
                elif (isinstance(_fold_err, ConstantAugmentation)
                      and _fold_err.method == augmentation_strategy):
                    stats, width = _fold_err.stats, _fold_err.width
                if stats:
                    constant_folds[str(fold_idx)] = stats
                    constant_message = constant_message or str(_fold_err)
                    fold_scores.append(None)
                    fold_n_features.append(width)
                    continue
            if require_complete_search:
                raise ValueError(
                    f'{dataset_name} inner fold {fold_idx} failed to build a hybrid '
                    f'with representation count {rep_count or "all"}, '
                    f'internal evaluator {internal_evaluator}. {_fold_err}') from _fold_err
            import traceback
            traceback.print_exc()
            # Recorded, not just printed: a configuration that lost a fold is
            # refused after the loop, and the refusal names the folds and what
            # they raised.
            _failed_folds.append(
                (int(fold_idx), f'{type(_fold_err).__name__}: {_fold_err}'))
            continue

        # Dedup: if identical feature selection was already evaluated with
        # the same downstream model on this fold, reuse the score.
        sel_hash = None
        if selection_dedup is not None:
            sel_hash = _hash_feature_selection(feature_info)
            dedup_key = (fold_idx, model_name, sel_hash)
            cached = selection_dedup.get(dedup_key)
            if cached is not None:
                fold_scores.append(cached[0])
                fold_n_features.append(cached[1])
                # cached is (score, n_features, metric_dict) post-D6.
                fold_metric_dicts.append(cached[2] if len(cached) > 2 else {})
                selection_dedup['_hits'] = selection_dedup.get('_hits', 0) + 1
                continue

        # The hybrid's own two matrices. A grid view reaches here already
        # scaled and filled under this configuration's model policy, which is
        # applied on the views above; this call is the 2-D path alone.
        X_train_s, X_val_s, _fold_imputed = _scale_and_fill_fold(X_train, X_val)
        if _fold_imputed:
            any_imputation = True

        if _sim_mode:
            # Geometry objective: score the held-out fold GEOMETRY directly
            # (higher-is-better). No downstream model is fit, so
            # _predict_for_metric / _compute_classic_metrics are skipped —
            # there is no y_pred. Selecting features on train (inside
            # create_hybrid) and scoring on val keeps this honest (not the
            # in-sample, definitional score of the older s02 path).
            #   similarity  -> each held-out molecule's property predicted from
            #                  its five nearest neighbours, Spearman'd against
            #                  truth, scaffold-grouped.
            #   struct_fid  -> Spearman between pairwise distance and MCS
            #                  distance.
            #   a dict      -> weighted mean of the two.
            # BOTH numbers are recorded on every geometry fold; _geometry_primary
            # says which one the objective selects on. MCS used to be impossible
            # here: the pairs store row numbers into the whole dataset, the
            # search renumbers each fold's rows from 0, and nothing carried the
            # original numbers in, so a pair could not be located. `row_index`
            # carries them (2026-08-26).
            _g_val = groups[val_idx] if groups is not None else None
            _fold_metrics = {}
            _ra = _readacross_objective_score(
                X_val_s, y_val, _g_val, _is_clf_task, seed=seed)
            if np.isfinite(_ra):
                _fold_metrics['readacross'] = float(_ra)
            if structural_pairs is not None and row_index is not None:
                _sfd = _structural_fidelity_scores(
                    X_val_s, np.asarray(row_index)[val_idx], structural_pairs)
                _sf = _sfd['struct_fidelity']
                if np.isfinite(_sf):
                    _fold_metrics['struct_fidelity'] = float(_sf)
                # Reported beside it, never selected on: the same correlation
                # with the pair's combined heavy-atom count partialled out.
                _sfc = _sfd['struct_fidelity_size_controlled']
                if np.isfinite(_sfc):
                    _fold_metrics['struct_fidelity_size_controlled'] = float(_sfc)
            score = _geometry_primary(objective, _fold_metrics)
            fold_scores.append(score)
            fold_n_features.append(X_train.shape[-1])
            fold_metric_dicts.append(_fold_metrics)
            if selection_dedup is not None and sel_hash is not None:
                selection_dedup[(fold_idx, model_name, sel_hash)] = (
                    score, X_train.shape[-1], _fold_metrics)
            continue

        m = deepcopy(model)
        _fg = groups[train_idx] if groups is not None else None
        if tune_per_fold:
            # Tune on the hybrid's SELECTED features for this fold — the
            # budget-many columns m is about to be fitted on.
            _t_step = time.time()
            m = _tune_on_training_fold(m, X_train_s, y_train, task_type,
                                       groups=_fg, n_iter=tune_n_iter,
                                       seed=seed, model_name=model_name,
                                       metric_fn=metric_fn)
            _step_seconds['tune model'] += time.time() - _t_step
        _set_knn_k(m, len(train_idx))
        _t_step = time.time()
        _fit_model(m, X_train_s, y_train, groups=_fg)
        _step_seconds['fit model'] += time.time() - _t_step
        _t_step = time.time()
        y_pred = _predict_for_metric(m, X_val_s, metric_fn)
        _step_seconds['predict'] += time.time() - _t_step
        with _period_rows(_periods, val_idx):
            score = metric_fn(y_val, y_pred)
        if require_complete_search and not _blend_with_model and not np.isfinite(score):
            message = (
                f'No finite score for {model_name}/{allocation_method}/{importance_method}/'
                f'b={budget}/ev={internal_evaluator} | {dataset_name} inner fold {fold_idx} | '
                f'representation count {rep_count or "all"} | {metric_name} | '
                f'{_prediction_failure(m, X_val_s, y_val, y_pred, train=X_train_s)}')
            if not (np.isnan(score) and _papers_spearman(
                    require_complete_search, metric_name, metric_fn, task_type, objective, input_kind)):
                raise ValueError(message)
            stats = _undefined_spearman.constant(y_val, y_pred)
            if stats is None:
                raise ValueError(message)
            # Finish checking the requested folds. A later fit error must still stop the search.
            constant_folds[str(fold_idx)] = stats
            constant_message = constant_message or message
            fold_scores.append(None)
            fold_n_features.append(X_train.shape[-1])
            continue
        fold_scores.append(score)
        fold_n_features.append(X_train.shape[-1])
        # Full classic metric set for this fold, plus the designated
        # ranking metric itself (so the row is self-describing even when the
        # ranking metric is non-classic — spearman/ci/mcc).
        _fold_metrics = _compute_classic_metrics(
            m, X_val_s, y_val, y_pred, task_type,
            primary_auc=score if os.environ.get('KIRBY_PAPERS_RUN') and metric_name == 'auc' else None)
        if metric_name and np.isfinite(score):
            _fold_metrics.setdefault(metric_name, float(score))

        if _blend_with_model:
            # A blend containing 'predictive'. The model above supplied the
            # prediction; the other two components are read off the SAME
            # held-out rows, and the fold's score is the weighted mean. The
            # dataset's own metric cannot go into that mean — RMSE against two
            # correlations — so the prediction component is its correlation
            # form. The raw metric stays in _fold_metrics either way.
            _fold_metrics['predictive_corr'] = _prediction_correlation(
                y_val, y_pred, task_type)
            _g_val = groups[val_idx] if groups is not None else None
            _ra = _readacross_objective_score(
                X_val_s, y_val, _g_val, _is_clf_task, seed=seed)
            if np.isfinite(_ra):
                _fold_metrics['readacross'] = float(_ra)
            if structural_pairs is not None and row_index is not None:
                _sfd = _structural_fidelity_scores(
                    X_val_s, np.asarray(row_index)[val_idx], structural_pairs)
                _sf = _sfd['struct_fidelity']
                if np.isfinite(_sf):
                    _fold_metrics['struct_fidelity'] = float(_sf)
                # Reported beside it, never selected on: the same correlation
                # with the pair's combined heavy-atom count partialled out.
                _sfc = _sfd['struct_fidelity_size_controlled']
                if np.isfinite(_sfc):
                    _fold_metrics['struct_fidelity_size_controlled'] = float(_sfc)
            score = _blend_score(objective, _fold_metrics)
            fold_scores[-1] = score

        fold_metric_dicts.append(_fold_metrics)

        # Store in dedup cache (in-memory, per-call)
        if selection_dedup is not None and sel_hash is not None:
            selection_dedup[(fold_idx, model_name, sel_hash)] = (
                score, X_train.shape[-1], _fold_metrics)

        # Persist to disk for cross-invocation dedup. Skipped
        # if the predicted subset disagreed with the actual picked
        # subset (rare — only happens if baselines/alloc_scores lied
        # about top-k ordering).
        if _he_cache_path is not None and _he_expected_meta is not None:
            # Cross-check: the reps the allocator actually picked match
            # what we predicted. feature_info has per-rep sub-dicts
            # (with 'selected_indices') plus bookkeeping entries like
            # 'allocation' and 'augmentation_info' that we must exclude.
            _nonrep_keys = {'allocation', 'augmentation_info'}
            _actual_picked = sorted(
                name for name, info in feature_info.items()
                if name not in _nonrep_keys
                and isinstance(info, dict)
                and 'selected_indices' in info
                and len(info['selected_indices']) > 0
            )
            _predicted_sorted = sorted(_predicted_subset)
            if _actual_picked == _predicted_sorted:
                _payload = {
                    'score': float(score),
                    'n_features': int(X_train.shape[-1]),
                    'selection_hash': sel_hash,
                    'had_imputation': bool(_fold_imputed),
                    'metrics': _fold_metrics,   # full classic set for this fold
                }
                _save_cache_with_meta(
                    _he_cache_path, _he_expected_meta, _payload)

    if not fold_scores:
        raise ValueError("All folds failed")

    # A configuration that scored fewer folds than it was asked for is REFUSED
    # (2026-09-09 decision). A fold goes missing two ways: it raised and
    # appended nothing, or it appended NaN -- an undefined correlation under a
    # geometry objective or a blend. Counting finite entries covers both.
    _n_folds_asked = (len(fold_splits) if fold_indices is None
                      else len(list(fold_indices)))
    if _sim_mode or _blend_with_model:
        _n_folds_scored = _geometry_fold_mean(fold_scores)[1]
    else:
        _n_folds_scored = len(fold_scores)
    if _n_folds_scored < _n_folds_asked:
        _lost = ', '.join(f'fold {i} ({why})' for i, why in _failed_folds)
        _undef = _n_folds_asked - _n_folds_scored - len(_failed_folds)
        if _undef > 0:
            _lost = ((_lost + '; ' if _lost else '')
                     + f'{_undef} fold(s) scored an UNDEFINED correlation (NaN)')
        raise ValueError(
            f"{model_name}/{allocation_method}/{importance_method}/"
            f"b={budget}/ev={internal_evaluator} scored "
            f"{_n_folds_scored} of the {_n_folds_asked} folds it was asked "
            f"for, and is refused rather than ranked on a shorter mean "
            f"against configurations that scored all of them. "
            f"Lost: {_lost or 'no exception recorded'}. "
            f"GET BETTER GROUPS: the usual cause is a fold whose held-out "
            f"rows are one group, are too few to fit, or carry one class only. "
            f"That is the dataset's grouping, not the recipe.")

    # Forced views use their own features outside the budget. Papers compares
    # the original, capped and uncapped searches without any forced views.
    record_widths = bool(os.environ.get('KIRBY_PAPERS_RUN')) and not forced_augmentations
    if record_widths and augmentation_strategy == 'capped' and any(
            n is not None and n > budget for n in fold_n_features):
        raise ValueError(f'Capped augmentation exceeded the budget of {budget} features')

    elapsed = time.time() - start_time
    if constant_folds:
        if len(fold_scores) != _n_folds_asked or any(
                v is not None and not np.isfinite(v) for v in fold_scores):
            raise ValueError('Incomplete inner folds alongside a constant prediction')
        raise _undefined_spearman.ConstantPredictions(constant_message, dict(
            phase='pruning' if fold_indices is not None else 'all',
            inner_folds=len(fold_splits), constant=constant_folds, views=None,
            fold_scores=[None if x is None else float(x) for x in fold_scores],
            features_by_fold=[None if n is None else int(n) for n in fold_n_features],
            time_seconds=elapsed))
    # Seconds per step, summed over the inner folds; printed to the log only,
    # never stored. "other" is the rest of the configuration's seconds.
    _other = elapsed - sum(_step_seconds.values())
    print(f"      step seconds: " + ", ".join(
        f"{k} {v:.1f}" for k, v in _step_seconds.items())
        + f", other {_other:.1f}, total {elapsed:.1f}", flush=True)
    # Include both frozen and fine-tuned rep names
    rep_names = list(base_reps.keys())
    if fold_reps:
        # Add factory rep names from first fold
        first_fold = next(iter(fold_reps.values()), {})
        for name in first_fold:
            if name not in rep_names:
                rep_names.append(name)

    blueprint = Blueprint(
        reps=rep_names,
        allocation_method=allocation_method,
        importance_method=importance_method,
        internal_evaluator=internal_evaluator,
        budget=budget,
        step_size=step_size,
        augmentation_strategy=augmentation_strategy,
        aug_per_source_budget=aug_per_source_budget,
        forced_augmentations=forced_augmentations,
        augmentation_margin=augmentation_margin,
        augmentation_fraction=augmentation_fraction,
        # All three are columns of the stored result's KEY, so the search files
        # two values as two rows. Recording them here is what makes a rebuild
        # reproduce the row: without them build_fold_hybrid fell back to
        # create_hybrid's defaults ('residual_correlation', None, 20) whatever
        # the search ran under.
        candidate_ranking=candidate_ranking,
        augmentation_threshold=augmentation_threshold,
        augmentation_budget=augmentation_budget,
        # The search always ranks against a 50-long candidate list — it has no
        # parameter for this and deliberately gains none, because the length is
        # NOT in the key and two searches at different lengths would overwrite
        # each other's row. Recorded so the value is on the recipe rather than
        # implied.
        aug_max_candidates=50,
        metric=metric_name or 'r2',
        lower_is_better=lower_is_better,
        objective=objective,
        # Stamped here, not only after the search aggregates. The recipe is
        # pickled into result_db from inside _run_search, which runs BEFORE
        # find_best_hybrid patches these three onto every blueprint in
        # `all_results` — so every recipe on disk said 5 folds were 0 and every
        # classification recipe said 'regression' (checked in
        # result_db/tz_her2_binary.db and humanness_therapeutic.db, both scored
        # in auc). The in-process object was always right; the stored one was
        # not, and it is the stored one a later reader publishes.
        n_folds=n_folds,
        seed=seed,
        task_type=(task_type if task_type in ('classification', 'regression')
                   else 'regression'),
        kept_augmentations=(fold_kept_aug or None),
        allocation_per_fold=(fold_allocation or None),
        allocation_is_selected=bool(fold_allocation),
        rep_count=rep_count,
        # Stamped here for the same reason n_folds / seed / task_type are: a
        # recipe is pickled into result_db from inside _run_search, which runs
        # BEFORE the patch loop in _find_best_hybrid_inner, so a field set only
        # there is wrong on disk. Set in both places.
        input_kind=input_kind,
        tabular_transformation=tabular_transformation,
    )

    return {
        'blueprint': blueprint,
        'model': model_name,
        # Under a geometry objective a fold's correlation can be UNDEFINED
        # (NaN) — too few held-out rows, one scaffold group, constant labels.
        # np.mean turns one such fold into a NaN for the whole configuration,
        # while the baseline arm has always used _geometry_fold_mean and kept
        # the folds that WERE defined. The two arms were averaging differently,
        # so a hybrid lost a comparison it never actually lost. Same rule on
        # both sides now. Predictive runs are unaffected: their fold scores are
        # finite, and _geometry_fold_mean over finite values IS np.mean.
        'score_mean': (float(np.mean(fold_scores)) if not _sim_mode
                       else _geometry_fold_mean(fold_scores)[0]),
        'score_std': float(np.std(fold_scores)),
        'fold_scores': [float(s) for s in fold_scores],
        'n_folds_scored': _n_folds_scored,
        'n_folds_asked': _n_folds_asked,
        # The full classic metric set (regression r2/mae/mse/rmse OR
        # classification accuracy/balanced_accuracy/precision/recall/f1/roc_auc),
        # plus the designated ranking metric, each {'mean','std'} over folds.
        # Ranking still uses score_mean; this is stored alongside.
        'metrics': _aggregate_fold_metrics(fold_metric_dicts),
        'n_features': int(np.mean(fold_n_features)),
        **({'features_by_fold': [int(n) for n in fold_n_features]}
           if record_widths else {}),
        'time_seconds': elapsed,
        'allocation_method': allocation_method,
        'importance_method': importance_method,
        'internal_evaluator': internal_evaluator,
        'budget': budget,
        'step_size': step_size,
        'had_imputation': any_imputation,
        # Stamped on the row itself so a tuned and an untuned run of the same
        # config are never mistaken for each other in a results file.
        'tune': bool(tune_per_fold),
    }


def _evaluate_baselines(
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    models: Dict[str, Any],
    groups: Optional[np.ndarray],
    n_folds: int,
    metric_fn: Callable,
    seed: int = 42,
    verbose: bool = True,
    fold_reps: Optional[Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = None,
    precomputed_folds: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    secondary_metric_fns: Optional[Dict[str, Callable]] = None,
    cv_splitter=None,
    dataset_name: Optional[str] = None,
    metric_name: Optional[str] = None,
    use_baseline_cache: bool = True,
    task_type: Optional[str] = None,
    objective: str = OBJECTIVE_PREDICTIVE,
    train_labels: Optional[np.ndarray] = None,
    noise_id: Optional[str] = None,
    score_on_noisy_labels: bool = False,
    tune_per_fold: bool = False,
    tune_n_iter: int = 20,
    # Whether the tuned neighbour count was kept instead of being forced to 5.
    # It changes which estimator the kNN baseline is, and it reached neither this
    # layer's filename nor its meta, so both fits were written to and read from
    # one file. Emitted as an opt-in meta key below, so every baseline on disk
    # keeps hitting.
    tune_knn_k: bool = False,
    # The MCS pair set and the whole-dataset row number of each row. Needed
    # ONLY under objective='struct_fid' (or a blend containing it): without
    # them this function scored every representation by nearest-neighbour
    # activity and filed the number under structural fidelity, so the baseline
    # arm and the hybrid arm were two different quantities.
    structural_pairs: Optional[dict] = None,
    row_index: Optional[np.ndarray] = None,
    # The kind of input, threaded from _find_best_hybrid_inner. 'vector' is
    # what every existing caller gets, and the whole 2-D path ignores it.
    input_kind: str = INPUT_KIND_VECTOR,
    # How many periods the label horizon reaches over, for the walk-forward
    # folds of per-time-step input. 0 drops no training period.
    label_horizon: Optional[int] = None,
    # The per-fold scaling and missing-value fill of a grid view. See
    # grid_preprocessing_factory; None is every vector caller.
    prep_factory=None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, list]]]:
    """Evaluate full-dimension baselines for each rep x model.

    train_labels / noise_id: label-noise support. Baselines MUST be trained on the
    same noisy labels as the hybrid candidates — otherwise a noisy hybrid search
    would be compared against CLEAN-label baselines, which does not remove the
    clean-label advantage, it hands it to the base representations instead.
    `noise_id` namespaces the per-rep baseline cache; without it a noisy run would
    HIT the clean baseline cache (its path carries no labels hash) and silently
    return clean scores.

    Returns (baselines, baseline_fold_scores):
      - baselines: the historical {rep: {model: mean_score, 'dimension': d,
        ['_secondary': ...]}} dict (unchanged shape/types).
      - baseline_fold_scores: additive parallel {rep: {model: [f0, f1, ...]}}
        holding the raw per-fold primary-metric scores, so a leave-one-fold-out
        per-fold reselection can tax baseline reps the same way as hybrid candidates.
        Only carries entries for the models actually evaluated. Entries served
        from an OLD per-rep baseline cache (written before per-fold caching) are
        simply absent — readers must tolerate a missing (rep, model).

    Factory reps (from fold_reps) are evaluated per-fold since they have
    different train/val embeddings per fold.

    If secondary_metric_fns is provided, stores secondary metrics under
    '_secondary' key per rep: {f'{model}_{metric}': {'mean': ..., 'std': ...}}.

    Per-rep baseline caching:
        When dataset_name and metric_name are provided, individual (rep, model)
        baseline scores are cached to ~/.cache/kirby/baselines/ and reused across
        find_best_hybrid calls that share the same dataset. This is the main
        "dedup across conditions" win — 6 precompute conditions per dataset all
        hit the same baseline cache.

        Secondary metrics are cached too: their names go into the cache key
        (filename + meta) and their per-model values ride in the payload under
        'secondary'. A run requesting secondary metrics will not accept an entry
        written without them.

        Cache invalidates when rep content, labels, groups, n_folds, or seed
        changes (content-validated on load).
    """
    if verbose:
        # Name the quantity and which way it points. Without it these ten
        # numbers carry no units, and a geometry run's correlation reads as
        # though it were the dataset's own metric -- 0.44 looks like a bad rmse
        # and is a good correlation. Added 2026-09-13 after exactly that.
        if _is_geometry_objective(objective):
            print(f"\nEvaluating full-dimension baselines "
                  f"[objective={objective}: each molecule's property predicted "
                  f"from its five nearest neighbours, BIGGER IS BETTER; no "
                  f"downstream model is fitted, so every model shows the same "
                  f"number]...")
        else:
            _lb = BUILTIN_METRICS.get(metric_name, (None, False))[1]
            _dir = ('SMALLER IS BETTER' if _lb else 'BIGGER IS BETTER')
            print(f"\nEvaluating full-dimension baselines "
                  f"[{metric_name or 'metric'}, {_dir}]...")

    baselines = {}
    # Additive parallel structure: per-(rep, model) raw per-fold scores.
    # Kept OUT of the `baselines` dict (which many downstream readers iterate)
    # so their value-type assumptions are untouched.
    baseline_fold_scores: Dict[str, Dict[str, list]] = {}

    auc_folds = None
    if (os.environ.get('KIRBY_PAPERS_RUN') and metric_name == 'auc'
            and not _is_geometry_objective(objective)):
        splitter, grouped = _make_cv_splitter(
            groups, n_folds, seed, cv_splitter=cv_splitter, task_type=task_type,
            input_kind=input_kind, label_horizon=label_horizon, shrink_to_fit=True)
        auc_folds = splitter.get_n_splits(next(iter(base_reps.values())), labels,
                                          groups if grouped else None)

    def _record_folds(_rep, _model, _folds):
        if _folds is not None and len(_folds) > 0:
            baseline_fold_scores.setdefault(_rep, {})[_model] = [
                float(s) for s in _folds]

    # Which geometry quantity a baseline is scored on. Both branches below used
    # to call the read-across scorer unconditionally, so under
    # objective='struct_fid' every per-representation baseline held a
    # nearest-neighbour activity correlation while the hybrid arm held an MCS
    # correlation -- and the two were subtracted from each other.
    _geo_components = None
    if _is_geometry_objective(objective):
        _geo_components = (dict(objective) if isinstance(objective, dict)
                           else {objective: 1.0})
        if OBJECTIVE_STRUCT_FID in _geo_components and (
                structural_pairs is None or row_index is None):
            raise ValueError(
                "_evaluate_baselines: objective %r scores MCS structural "
                "fidelity, which needs structural_pairs ({'I','J','mcs'}) and "
                "row_index (whole-dataset row number of each row). Without "
                "them the baselines silently held nearest-neighbour activity "
                "scores instead, which is a different quantity from the one "
                "the hybrid arm was scored on." % (objective,))

    # Held-out labels the geometry score reads. Clean by default; the noisy
    # column when the caller asked for a run with no clean label anywhere.
    _geo_noisy_val = score_on_noisy_labels and train_labels is not None

    def _geo_fold_score(X_val_scaled, val_idx, _is_clf, train_idx):
        """One fold's geometry score under the objective actually requested."""
        _parts = {}
        if OBJECTIVE_SIMILARITY in _geo_components:
            _g_va = groups[val_idx] if groups is not None else None
            _parts[OBJECTIVE_SIMILARITY] = _readacross_objective_score(
                X_val_scaled,
                (_noisy_held_out(train_labels, val_idx, train_idx)
                 if _geo_noisy_val else labels[val_idx]),
                _g_va, _is_clf,
                seed=seed)
        if OBJECTIVE_STRUCT_FID in _geo_components:
            _parts[OBJECTIVE_STRUCT_FID] = _structural_fidelity_score(
                X_val_scaled, np.asarray(row_index)[val_idx], structural_pairs)
        if len(_parts) == 1:
            return float(next(iter(_parts.values())))
        # A blend of the two geometry components. Any component undefined on
        # this fold makes the fold undefined, the same rule _blend_score uses.
        _tot = float(sum(_geo_components.values()))
        _acc = 0.0
        for _k, _w in _geo_components.items():
            _v = _parts.get(_k, float('nan'))
            if not np.isfinite(_v):
                return float('nan')
            _acc += float(_w) * float(_v)
        return _acc / _tot if _tot else float('nan')

    # Only enable baseline caching when it's safe:
    #   - dataset_name + metric_name both known
    # Secondary metrics used to disable this cache entirely, which meant every
    # CLI wrapper (all four pass secondary_metrics) recomputed the full CV
    # baseline for every rep on every run. They are now part of the cache
    # identity (filename + meta) and their values ride along in the payload.
    _sec_names = (tuple(sorted(secondary_metric_fns))
                  if secondary_metric_fns else None)
    _baseline_cache_enabled = (
        use_baseline_cache
        and dataset_name is not None
        and metric_name is not None
    )
    _training_ids = dict(_training_view_ids(base_reps)) if _baseline_cache_enabled else {}

    # Frozen reps: standard global-array evaluation
    for rep_name, X in base_reps.items():
        baselines[rep_name] = {'dimension': X.shape[-1]}
        # A representation wider than HIGH_DIM_FILTER_THRESHOLD is not scored at
        # its full width: _evaluate_single fits a per-fold LightGBM importance
        # filter and keeps 500 features (200 under 1000 rows). 'dimension' still
        # reported the full width, so a table read "esm3, 5120 features" for a
        # score measured on 500. The width actually scored is recorded beside it
        # -- absent when no filter fired, so a full-width baseline is unchanged.
        if X.shape[-1] > HIGH_DIM_FILTER_THRESHOLD:
            _scored_w = 500 if len(labels) >= 1000 else 200
            if _scored_w < X.shape[-1]:
                baselines[rep_name]['dimension_scored'] = int(_scored_w)
                if verbose:
                    print(f"  {rep_name}: {X.shape[-1]} features, scored on the "
                          f"top {_scored_w} per fold (high-dimension filter). "
                          f"This is NOT a full-dimension baseline.")
        sec_all = {}
        # Hash rep once per rep (reused for every model)
        _rep_hash = _hash_array(X) if _baseline_cache_enabled else None

        for model_name, model in models.items():
            # --- Per-(rep, model) baseline cache lookup ---
            _cached_score = None
            _cached_sec = {}
            _cached_fold = None
            _cache_path = None
            _baseline_meta = None
            if _baseline_cache_enabled:
                # WHICH estimator, not just what it is called. A caller that
                # hands in a dict of its own estimators can give two of them one
                # name -- 'depth=None' for both the random forest's and
                # XGBoost's fourth setting -- and they then shared this file.
                # An estimator that is what the registry builds for its name
                # keeps the bare name, so every list caller is unchanged.
                _model_key = _model_cache_name(model_name, model, task_type)
                _cache_path = _baseline_cache_path(
                    dataset_name=dataset_name,
                    rep_name=rep_name,
                    model_name=_model_key,
                    metric_name=metric_name,
                    n_folds=n_folds,
                    seed=seed,
                    secondary_names=_sec_names,
                    noise_id=noise_id,
                    objective=objective,
                    tune=tune_per_fold,
                    tune_n_iter=tune_n_iter,
                )
                _baseline_meta = _make_baseline_meta(
                    dataset_name=dataset_name,
                    rep_name=rep_name,
                    rep_shape=X.shape,
                    model_name=_model_key,
                    metric_name=metric_name,
                    n_folds=n_folds,
                    seed=seed,
                    # Hash the TRAIN-side label column: under noise this is the
                    # noisy one, so the meta actually distinguishes the conditions
                    # (the clean `labels` array would be identical in both).
                    labels=(labels if train_labels is None else train_labels),
                    groups=groups,
                    secondary_names=_sec_names,
                    objective=objective,
                )
                if noise_id:
                    _baseline_meta['noise_id'] = noise_id
                # Both keys below are in _OPT_IN_META_KEYS, so they are written
                # only when the feature is on and rejected when a stored file
                # carries one the caller did not ask for. Every baseline already
                # on disk lacks both and keeps hitting; nothing is deleted.
                #
                # struct_pairs_id — under objective='struct_fid' this number is a
                # correlation against ONE MCS pair set, and neither the filename
                # nor the meta said which, so a run using a second pair set was
                # served the first one's correlations.
                # tune_knn_k — the kNN baseline fitted with the tuned neighbour
                # count and the one fitted with the fixed 5 shared one file.
                _bl_pairs_id = _struct_pairs_hash(structural_pairs, row_index)
                if _bl_pairs_id is not None:
                    _baseline_meta['struct_pairs_id'] = _bl_pairs_id
                # Only when tuning is ON. tune_knn_k does nothing without tune
                # (it only marks the kNN estimator inside `if tune:` below), but
                # precompute_hybrids.py passes tune_knn_k=True on its UNTUNED
                # passes too (its default). Stamping it there made every
                # untuned baseline carry an opt-in no untuned experiment asks
                # for, so each experiment rejected the precompute's baseline,
                # refitted it and wrote it back unstamped, and the next
                # precompute pass did the reverse. Seen 2026-09-27 as "stored
                # opt-in 'tune_knn_k'=True was not requested". Tuned baselines
                # already sit in their own __tuned<n> file (_baseline_cache_path).
                if tune_per_fold and tune_knn_k:
                    _baseline_meta['tune_knn_k'] = True
                _baseline_meta['rep_hash'] = _rep_hash
                if rep_name in _training_ids:
                    _baseline_meta['training_view_id'] = _training_ids[rep_name]
                _cached = _load_cache_with_meta(
                    _cache_path, _baseline_meta,
                    kind='baseline', verbose=verbose)
                if auc_folds is not None and not _ranking.baseline_complete(
                        _cached, auc_folds, X.shape[-1]):
                    _cached = None
                if _cached is not None and isinstance(_cached, dict):
                    # A secondary-metric run must not be served an entry that
                    # predates secondary caching — it would silently drop the
                    # secondary block. Treat as a miss and rewrite.
                    if _sec_names is not None and 'secondary' not in _cached:
                        _cached_score = None
                    elif not _cached.get('fold_scores'):
                        # Entries written before per-fold baseline caching carry
                        # only the mean. Serving them would leave the held-out
                        # baseline arm with no folds to select on, so force a
                        # miss and rewrite rather than silently degrade.
                        _cached_score = None
                    else:
                        _cached_score = _cached.get('score')
                        _cached_sec = _cached.get('secondary') or {}
                        _cached_fold = _cached.get('fold_scores')

            if _cached_score is not None:
                baselines[rep_name][model_name] = _cached_score
                for _sec_name, _entry in _cached_sec.items():
                    sec_all[f'{model_name}_{_sec_name}'] = _entry
                _record_folds(rep_name, model_name, _cached_fold)
                continue

            # --- Geometry objective: per-rep baseline (no model fit) ---
            # Model-independent — score the rep's own held-out geometry per fold
            # and average. This is also the "best single rep by geometry"
            # comparator. Avoids invoking the geometry metric guard.
            #   similarity -> activity read-across.
            if _is_geometry_objective(objective):
                _is_clf_b = (task_type == 'classification')
                _spl, _use_g = _make_cv_splitter(groups, n_folds, seed,
                                                 cv_splitter=cv_splitter,
                                                 task_type=task_type,
                                                 shrink_to_fit=True,
                                                 input_kind=input_kind,
                                                 label_horizon=label_horizon)
                _sargs = (X, labels, groups) if _use_g else (X, labels)
                _sac_folds = []
                for _tr, _va in _spl.split(*_sargs):
                    _Xtr, _Xva = _training_split(X, _tr, _va)
                    _sc = FeatureScaler().fit(_Xtr)
                    # Impute, like the fine-tuned geometry branch below and like
                    # _evaluate_single. This was the only one of the three that
                    # did not: a representation carrying NaN gave a NaN distance
                    # matrix, a NaN correlation on every fold and a NaN baseline,
                    # and dropped out of the comparator pool without a word.
                    # Fixed 2026-09-10 (metric-direction audit).
                    _Xt_b, _Xv_b, _ = _impute_nan(_sc.transform(_Xtr),
                                                  _sc.transform(_Xva))
                    _sac_folds.append(_geo_fold_score(_Xv_b, _va, _is_clf_b, _tr))
                _m, _nd, _nt = _geometry_fold_mean(_sac_folds)
                rounded_score = round(_m, 4) if np.isfinite(_m) else float('nan')
                if _nd < _nt and verbose:
                    print(f"    {rep_name}: geometry score defined on {_nd}/{_nt} "
                          f"folds; the mean is over those {_nd}")
                baselines[rep_name][model_name] = rounded_score
                _record_folds(rep_name, model_name, _sac_folds)
                if _baseline_cache_enabled and _cache_path is not None:
                    _baseline_meta['code_timestamp'] = time.time()
                    # SAC scores never populate secondary metrics; store an
                    # empty block so a secondary-metric run reads a hit rather
                    # than looping on the 'secondary' missing-key miss above.
                    _save_cache_with_meta(
                        _cache_path, _baseline_meta,
                        {'score': rounded_score, 'dimension': X.shape[-1],
                         'secondary': {},
                         'fold_scores': [float(s) for s in _sac_folds]})
                continue

            # --- Compute (cache miss) ---
            result = _evaluate_single(
                X, labels, model, groups, n_folds, metric_fn, seed,
                cv_splitter=cv_splitter,
                secondary_metric_fns=secondary_metric_fns,
                task_type=task_type,
                return_fold_scores=True,
                train_labels=train_labels,
                score_on_noisy_labels=score_on_noisy_labels,
                tune_per_fold=tune_per_fold,
                tune_n_iter=tune_n_iter,
                input_kind=input_kind,
                label_horizon=label_horizon,
                prep_factory=prep_factory,
                dataset_name=dataset_name,
                model_name=model_name,
            )
            _sec_for_model = {}
            if secondary_metric_fns is not None:
                mean_score, _, sec_dict, _fold_scores = result
                for sec_name, (sec_mean, sec_std) in sec_dict.items():
                    _entry = {'mean': round(sec_mean, 4),
                              'std': round(sec_std, 4)}
                    sec_all[f'{model_name}_{sec_name}'] = _entry
                    _sec_for_model[sec_name] = _entry
            else:
                mean_score, _, _fold_scores = result
            rounded_score = round(mean_score, 4)
            if auc_folds is not None and not _ranking.baseline_complete(
                    dict(score=rounded_score, fold_scores=_fold_scores, dimension=X.shape[-1]),
                    auc_folds, X.shape[-1]):
                raise _ranking.AUROCError(f'Incomplete AUROC baseline for {rep_name}, {model_name}')
            baselines[rep_name][model_name] = rounded_score
            _record_folds(rep_name, model_name, _fold_scores)

            # --- Write to per-rep baseline cache (on miss only) ---
            if _baseline_cache_enabled and _cache_path is not None:
                _baseline_meta['code_timestamp'] = time.time()
                _save_cache_with_meta(
                    _cache_path, _baseline_meta,
                    {'score': rounded_score, 'dimension': X.shape[-1],
                     'secondary': _sec_for_model,
                     'fold_scores': [float(s) for s in _fold_scores]},
                )

        if sec_all:
            baselines[rep_name]['_secondary'] = sec_all

        if verbose:
            scores_str = ", ".join(
                f"{m}={baselines[rep_name][m]:.3f}" for m in models
            )
            print(f"  {rep_name} (dim={X.shape[-1]}): {scores_str}")

    # Factory reps: per-fold evaluation
    if fold_reps and precomputed_folds:
        factory_rep_names = set()
        for fold_data in fold_reps.values():
            factory_rep_names.update(fold_data.keys())

        for rep_name in sorted(factory_rep_names):
            # Get dimension from first fold
            first_fold = next(iter(fold_reps.values()))
            if rep_name not in first_fold:
                continue
            dim = first_fold[rep_name][0].shape[-1]
            baselines[rep_name] = {'dimension': dim}
            sec_all = {}

            # Per-fold high-dim filter for factory reps — same policy as
            # _evaluate_single. Currently no factory rep exceeds 5000D so
            # this is future-proofing; turns on automatically if that changes.
            _apply_hd_filter = dim > HIGH_DIM_FILTER_THRESHOLD
            if _apply_hd_filter:
                _hd_target_n = 500 if len(labels) >= 1000 else 200
                if _hd_target_n >= dim:
                    _apply_hd_filter = False
                else:
                    _hd_task_type = (task_type
                                     if task_type in ('classification', 'regression')
                                     else 'regression')

            # --- Geometry objective: per-fold factory baseline (no model fit) ---
            # The base-rep loop above has this branch; without the same branch
            # here every factory rep fell through to _fit_model + metric_fn, and
            # under a geometry objective metric_fn is the deliberate raising
            # guard (_sac_not_a_prediction_metric). That made every factory rep
            # — including all nine structure-tuned sim_* recipes, which ARE
            # factory reps — crash the run under objective='similarity'. Scores the fold's own val embedding geometry and
            # averages, exactly as the base-rep branch does. Model-independent,
            # so it is computed once and written under every model key.
            if _is_geometry_objective(objective):
                _is_clf_f = (task_type == 'classification')
                _geo_folds = []
                for fold_idx, (train_idx, val_idx) in enumerate(precomputed_folds):
                    if fold_idx not in fold_reps or rep_name not in fold_reps[fold_idx]:
                        continue
                    ft_train, ft_val = fold_reps[fold_idx][rep_name]
                    _sc = FeatureScaler().fit(ft_train)
                    _Xt, _Xv, _ = _impute_nan(_sc.transform(ft_train),
                                              _sc.transform(ft_val))
                    _geo_folds.append(_geo_fold_score(_Xv, val_idx, _is_clf_f,
                                                      train_idx))
                if _geo_folds:
                    _gm, _gnd, _gnt = _geometry_fold_mean(_geo_folds)
                    _geo_mean = round(_gm, 4) if np.isfinite(_gm) else float('nan')
                    if _gnd < _gnt and verbose:
                        print(f"    {rep_name}: geometry score defined on "
                              f"{_gnd}/{_gnt} folds; the mean is over those {_gnd}")
                    for model_name in models:
                        baselines[rep_name][model_name] = _geo_mean
                        _record_folds(rep_name, model_name, _geo_folds)
                if verbose:
                    print(f"  {rep_name} (dim={dim}, geometry): "
                          f"{baselines[rep_name].get(next(iter(models)), float('nan'))}")
                continue

            for model_name, model in models.items():
                fold_scores = []
                fold_sec_scores = {name: [] for name in (secondary_metric_fns or {})}
                for fold_idx, (train_idx, val_idx) in enumerate(precomputed_folds):
                    if fold_idx not in fold_reps or rep_name not in fold_reps[fold_idx]:
                        continue
                    ft_train, ft_val = fold_reps[fold_idx][rep_name]
                    # Train on (possibly noisy) train labels; ALWAYS score on clean val.
                    y_train = (labels[train_idx] if train_labels is None
                               else label_rows(train_labels, train_idx))
                    y_val = labels[val_idx]

                    if _apply_hd_filter:
                        top_idx = _select_top_features_per_fold(
                            ft_train, y_train, _hd_target_n, _hd_task_type)
                        ft_train = ft_train[:, top_idx]
                        ft_val = ft_val[:, top_idx]

                    # Same missing-value fill the base-rep path gets in
                    # _evaluate_single: training median per feature, applied to
                    # both sides. Without it a per-fold rep carrying NaN reached
                    # the model untouched — lightgbm absorbs that, RF/SVR/GP
                    # raise, so the same rep scored or crashed depending only on
                    # which model it was paired with.
                    if _is_grid_view(ft_train):
                        _p, _ = fit_fold_preprocessing(
                            {'x': ft_train}, prep_factory=prep_factory,
                            dataset_name=dataset_name)
                        X_train_s = _transform_one_view(
                            ft_train, _p.get('x'), model_name=model_name)
                        X_val_s = _transform_one_view(
                            ft_val, _p.get('x'), model_name=model_name)
                    else:
                        X_train_s, X_val_s, _ = _scale_and_fill_fold(
                            ft_train, ft_val)

                    m = deepcopy(model)
                    _fg = groups[train_idx] if groups is not None else None
                    # Tune and set k on the same terms as the base-rep branch
                    # (_evaluate_single). This loop predates per-fold tuning and
                    # was not updated, so under tune=True the per-fold
                    # label-fitted representations were scored untuned while the
                    # base representations were scored tuned — and both land in
                    # the same `baselines` dict that one argmax runs over.
                    # Fixed 2026-09-10 (metric-direction audit).
                    if tune_per_fold:
                        m = _tune_on_training_fold(
                            m, X_train_s, y_train, task_type,
                            groups=_fg, n_iter=tune_n_iter, seed=seed,
                            metric_fn=metric_fn)
                    _set_knn_k(m, len(train_idx))
                    _fit_model(m, X_train_s, y_train, groups=_fg)
                    y_pred = _predict_for_metric(m, X_val_s, metric_fn)
                    # The periods of these held-out rows, for a period-aware
                    # metric; nothing is opened for any other kind of input.
                    with _period_rows(
                            groups if input_kind == INPUT_KIND_PER_TIME_STEP
                            else None, val_idx):
                        fold_scores.append(metric_fn(y_val, y_pred))

                        if secondary_metric_fns:
                            y_pred_labels = m.predict(X_val_s)
                            for sec_name, sec_fn in secondary_metric_fns.items():
                                try:
                                    fold_sec_scores[sec_name].append(sec_fn(y_val, y_pred_labels))
                                except Exception:
                                    pass

                if fold_scores:
                    baselines[rep_name][model_name] = round(float(np.mean(fold_scores)), 4)
                    _record_folds(rep_name, model_name, fold_scores)

                if secondary_metric_fns:
                    for sec_name, vals in fold_sec_scores.items():
                        if vals:
                            sec_all[f'{model_name}_{sec_name}'] = {
                                'mean': round(float(np.mean(vals)), 4),
                                'std': round(float(np.std(vals)), 4),
                            }

            if sec_all:
                baselines[rep_name]['_secondary'] = sec_all

            if verbose:
                scores_str = ", ".join(
                    f"{m}={baselines[rep_name].get(m, 'N/A')}" for m in models
                )
                print(f"  {rep_name} (dim={dim}, fine-tuned): {scores_str}")

    return baselines, baseline_fold_scores


# =============================================================================
# SEARCH LOOP
# =============================================================================

# How many freshly-computed configs to buffer before flushing to the per-dataset
# SQLite store. Small enough that a killed job loses little; large enough to
# avoid a commit per config. Each flush is its own transaction (crash-safe).
_DB_FLUSH_INTERVAL = 25
# During slow Papers searches, also save completed work at the five-minute
# progress interval. The next save still waits for the current fit to finish.
_PAPERS_SAVE_SECONDS = 5 * 60


def _papers_final_save_window(*, within_seconds=_PAPERS_SAVE_SECONDS):
    """Keep finished scores when the next timed write may fall after the job ends."""
    for key in ('SLURM_JOB_END_TIME', 'KIRBY_PAPERS_TIMEOUT_AT'):
        value = os.environ.get(key)
        if value and value.isascii() and value.isdigit() and len(value) <= 16:
            end = int(value)
            if 0 < end <= time.time() + within_seconds:
                return True
    return False


# The step_size the main search loop uses (it does not pass step_size into
# _evaluate_hybrid_config, so the default applies). MUST match that default;
# two-phase refinement is the only path that varies step_size per result.
_DEFAULT_STEP_SIZE = 5

# Keep pruning scores separate from complete fits, even if they share all
# settings. Older pruning records stored the mean as if it were one fold.
# Only a record with the actual fold indices can safely supply individual scores.
_PRUNING_FOLDS = '_kirby_pruning_folds'
PRUNED_FOLD0_SUBSET = '__prunedf0__'


def _valid_pruning_score(result, n_folds):
    """Check a saved vote. Earlier checkpoints sometimes kept only the verified mean."""
    import math

    def finite(value):
        return (isinstance(value, (float, int, np.integer, np.floating))
                and not isinstance(value, bool) and math.isfinite(value))

    if not isinstance(result, dict) or not finite(result.get('score_mean')):
        return False
    if 'fold_scores' not in result:
        return True
    values = result['fold_scores']
    return (isinstance(values, (list, tuple)) and len(values) == n_folds
            and all(finite(v) for v in values)
            and result['score_mean'] == float(np.mean(values))
            and ('score_std' not in result or result['score_std'] == float(np.std(values))))


def _pruned_keys_sha256(keys):
    """Identify the configurations selected for all folds, independent of order."""
    import json
    from .result_cache import canon

    ordered = sorted(tuple(map(canon, key)) for key in keys)
    return hashlib.sha256(json.dumps(ordered, separators=(',', ':')).encode()).hexdigest()


def _pruning_times(results, model_names):
    """Time the early fits, including settings evaluated again on all inner folds."""
    import math

    groups = {}
    seen = set()
    for key, result in results:
        if key in seen:
            raise ValueError(f'Repeated pruning score for {key}')
        seen.add(key)
        model, budget = model_names.get(key[4], key[4]), str(key[2])
        times = groups.setdefault(model, {}).setdefault(budget, [])
        seconds = result.get('time_seconds')
        # A vote reconstructed from a final score has no separate timing.
        # Its time on all folds must not be counted again.
        if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0:
            seconds = None
        times.append(seconds)
    return {model: {budget: {'evaluated': len(times), 'timed': len(times) - times.count(None),
                             'seconds': math.fsum(times) if None not in times else None}
                    for budget, times in budgets.items()}
            for model, budgets in groups.items()}


def _write_pruning_record(path, text):
    """An interrupted Papers write must leave the previous complete record intact."""
    from tempfile import NamedTemporaryFile

    if path.parent.is_symlink() or path.is_symlink() or (
            path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
        raise ValueError(f'Expected a private pruning record at {path}')
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        try:
            stream.write(text)
            stream.close()
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def _rep_pool_key(rep_shapes) -> str:
    """Canonical text for the representations a search ran over.

    `rep_shapes` is the sorted ((name, (rows, features)), ...) tuple
    _make_search_meta builds. Only the name and the feature count matter here:
    the row count is the dataset, which the labels hash already pins, and the
    feature count is what decides how much of the budget a representation can
    absorb. repr(tuple(...)) rather than a join, so no name containing a comma
    can make two different pools read the same.
    """
    if not rep_shapes:
        return repr(())
    out = []
    for name, shape in rep_shapes:
        try:
            width = int(shape[-1])
        except (TypeError, IndexError, ValueError):
            width = -1
        out.append((str(name), width))
    return repr(tuple(sorted(out)))


def _resolve_tune(tune: Optional[bool]) -> bool:
    """Whether this search tunes. None = ask KIRBY_TUNE; True/False always win.

    ⛔ WHY THE SWITCH IS GLOBAL AND NOT PER EXPERIMENT.

    `tune` is an IDENTITY column of the result database, so a tuned score and an
    untuned score are different rows that never meet. An experiment compares a
    hybrid against the single representations it was built from, and it reaches
    those two numbers through different calls. Turn tuning on for some of those
    calls and not others and the experiment silently compares a tuned hybrid
    against an untuned baseline -- a methodological error with no error message
    and a plausible-looking delta.

    So it is one switch for the whole process, read here, in the one function
    every path goes through: the 111 pool and search calls in tests/experiments,
    the precompute, and nested_cv_evaluate. There is no way to half-enable it.

    An explicit argument still wins, which is what keeps n15 working -- it asks
    for tune=True by name (n15_clean_vs_noisy_hybrid.py:129-160, owner's
    decision 2026-09-12) and must stay tuned whatever the environment says. And
    tests/precompute_hybrids.py passes tune=args.tune explicitly, so a
    precompute is never tuned by accident.
    """
    if tune is not None:
        return bool(tune)
    raw = os.environ.get('KIRBY_TUNE', '').strip().lower()
    if raw in ('1', 'true', 'yes', 'on'):
        if not _resolve_tune._announced:
            print("[KIRBY_TUNE] tuning is ON for every search in this process. "
                  "`tune` is an identity column, so these rows are a separate "
                  "set from the untuned ones and nothing untuned is reused.")
            _resolve_tune._announced = True
        return True
    return False


_resolve_tune._announced = False


def _tune_identity_token(tune: bool, tune_n_iter: int,
                         tune_knn_k: bool = False) -> str:
    """Canonical text for whether a stored score came from tuned models.

    Empty when tuning is off, which is what every untuned run writes.
    """
    if not tune:
        return ''
    return f'tuned{int(tune_n_iter)}' + ('_k' if tune_knn_k else '')


def _distance_identity_token() -> str:
    """Which pairwise distance this process computes neighbours under.

    One of manhattan / euclidean / cosine / minkowski_p0.5. Unlike the tuning
    token above, the default is written out in full rather than as '': every
    result_db/*.db predating this column raises on open and has to be deleted
    anyway (there is no migration), so there is no set of old rows for a blank
    to keep matching.
    """
    from kirby.similarity.distance_config import get_distance_metric
    return str(get_distance_metric())


def _result_to_db_row(identity: Dict[str, Any], result: dict,
                      ranking_metric: Optional[str],
                      config_const: Optional[Dict[str, Any]] = None,
                      rep_pool: Optional[str] = None) -> Dict[str, Any]:
    """Build a result_cache row dict from an `identity` + a result dict.

    The SWEPT config columns are read from the RESULT (which carries every one
    of them), so this works for both the main loop and two-phase refinement
    (which varies step_size). `config_const` supplies the invocation-constant
    config columns (the aug recipe + greedy/candidate knobs). `rep_subset`
    defaults to 'all' (the engine only sets result['rep_subset'] for
    leave-one-out subsets).

    `rep_pool` is now part of `identity`, not a separate argument -- it stopped
    being recorded data and became a matched column on 2026-09-10. The argument
    is kept so the two call sites do not have to change shape, and it is
    ignored when `identity` already carries the pool.
    """
    row = dict(identity)
    if config_const:
        row.update(config_const)
    if rep_pool is not None and not row.get('rep_pool'):
        row['rep_pool'] = rep_pool
    row['rep_subset'] = result.get('rep_subset', 'all')
    row['allocation_method'] = result.get('allocation_method')
    row['budget'] = result.get('budget')
    row['importance_method'] = result.get('importance_method')
    row['model'] = result.get('model')
    row['internal_evaluator'] = result.get('internal_evaluator')
    row['step_size'] = result.get('step_size')
    # None (the whole pool) canonicalises to '' in the key, so a run that never
    # asked for a count still matches a row written by one that did.
    row['rep_count'] = result.get('rep_count')
    row['score_mean'] = result.get('score_mean')
    row['score_std'] = result.get('score_std')
    row['ranking_metric'] = ranking_metric
    row['fold_scores'] = result.get('fold_scores')
    row['metrics'] = result.get('metrics')  # full metric set (None on older rows)
    # NOTE: per-fold HYBRID-candidate scores ride in 'fold_scores' above (they
    # survive the result_cache DB via fold_scores_json). Per-fold BASELINE
    # scores are NOT per-config rows — they persist via the per-rep baseline
    # cache payload ('fold_scores' key) and SearchResult.baseline_fold_scores.
    # No baseline column is added here: RESULT_COLS in result_cache.py (owned
    # elsewhere) is fixed, so an extra key would be silently dropped on upsert.
    # `tune` is set from the IDENTITY, not from the result. This line used to
    # read result.get('tune', False) and upsert_rows silently discarded it,
    # because there was no such column -- so it read as though tuning were
    # recorded when nothing was. It is an identity column since 2026-09-10 and
    # arrives through `identity` above; overwriting it here would undo that.
    row['n_features'] = result.get('n_features')
    if 'features_by_fold' in result:
        row['features_by_fold'] = result['features_by_fold']
    row['time_seconds'] = result.get('time_seconds')
    row['had_imputation'] = result.get('had_imputation')
    row['blueprint'] = result.get('blueprint')
    return row


def _db_row_to_result(row: Dict[str, Any]) -> dict:
    """Reconstruct an `all_results`-shaped dict from a stored result_cache row.

    Key columns come back as canonical TEXT, so the numeric config fields
    (budget, step_size) are coerced back to int to match what `_eval_cfg`
    produces and what `_aggregate_results` / `best_by_model_budget` compare on.
    """
    def _as_int(v):
        s = '' if v is None else str(v).strip()
        return int(s) if s not in ('', 'None') else None

    # The stored model name carries a settings fingerprint after a '#' when the
    # caller handed in an estimator that is not what the registry builds for
    # that name. Strip it: what a result REPORTS is the name the caller used,
    # so best_by_model_budget still keys on 'rf'.
    _m = row.get('model')
    if isinstance(_m, str) and '#' in _m:
        _m = _m.split('#', 1)[0]
    r = {
        'blueprint': row.get('blueprint'),
        'model': _m,
        'score_mean': row.get('score_mean'),
        'score_std': row.get('score_std'),
        'fold_scores': row.get('fold_scores'),
        'n_features': _as_int(row.get('n_features')),
        'time_seconds': row.get('time_seconds'),
        'allocation_method': row.get('allocation_method'),
        'importance_method': row.get('importance_method'),
        'internal_evaluator': row.get('internal_evaluator'),
        'budget': _as_int(row.get('budget')),
        'step_size': _as_int(row.get('step_size')),
        'had_imputation': bool(row.get('had_imputation')),
        'metrics': row.get('metrics'),
    }
    # A freshly computed result carries these; a stored row predates the column,
    # so they are recovered from the fold scores it does store. Without them a
    # reader that checks the fold count would KeyError on a cached row and not
    # on a computed one.
    _fs = row.get('fold_scores')
    r['n_folds_scored'] = len(_fs) if _fs else None
    r['n_folds_asked'] = None
    # A blank value means all views. Older records may only carry the
    # requested count in the blueprint, which readers check separately.
    if 'rep_count' in row:
        r['rep_count'] = _as_int(row['rep_count'])
    # The engine attaches 'rep_subset' only for non-'all' rep sets.
    if row.get('rep_subset') not in ('all', '', None):
        r['rep_subset'] = row['rep_subset']
    if 'features_by_fold' in row:
        r['features_by_fold'] = list(row['features_by_fold'])
    return r


def _run_search(
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    groups: Optional[np.ndarray],
    models: Dict[str, Any],
    metric_fn: Callable,
    budgets: List[int],
    allocation_methods: Optional[List[str]] = None,
    importance_methods: Optional[List[str]] = None,
    internal_evaluators: Optional[List[str]] = None,
    # How many base representations each configuration may use. A list, because
    # it is a searched axis like budget: [2, 3, 5, None] runs the whole grid four
    # times, once restricted to the best 2 representations on each fold, once to
    # the best 3, once to the best 5, and once to all of them. None means all.
    # The ranking is per fold, from that fold's allocation scores — see the
    # rep_count note on _evaluate_hybrid_config. A count at or above the pool
    # size resolves to None so it does not file as a separate configuration.
    rep_counts: Optional[List[Optional[int]]] = None,
    # 'full' (default, unchanged behaviour) or 'fast'. Selects the DEFAULTS for
    # the three searched axes and for the downstream model list; an explicitly
    # passed list always wins over the tier. See the SPEED TIERS block near
    # _TIER_ORDER. Part of the cache key via the lists it selects.
    speed: str = 'full',
    objective: str = OBJECTIVE_PREDICTIVE,
    n_folds: Optional[int] = None,
    tune_per_fold: bool = False,
    tune_n_iter: int = 20,
    test_rep_subsets: bool = False,
    seed: int = 42,
    verbose: bool = True,
    augmentations: Optional[Dict[str, np.ndarray]] = None,
    augmentation_strategy: str = 'uncapped',
    augmentation_threshold: Optional[float] = None,
    augmentation_budget: int = 20,
    aug_per_source_budget: Optional[int] = None,
    # Names in `augmentations` that go into every hybrid whole, outside the
    # budget, with no test (Adelaide 2026-11-05). Part of every cache key and
    # of the Blueprint.
    forced_augmentations: Optional[List[str]] = None,
    candidate_ranking: str = 'residual_correlation',
    lower_is_better: bool = False,
    # Direction of the quantity `baselines` holds, which is NOT always
    # lower_is_better: under a blend containing prediction the winner is scored
    # on a correlation and lower_is_better is flipped to False, while the
    # per-representation baselines stay in the dataset's own metric. None means
    # "same as lower_is_better", which is every caller that does not blend.
    # Added 2026-09-10 (metric-direction audit).
    baselines_lower_is_better: Optional[bool] = None,
    fold_reps: Optional[Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = None,
    precomputed_folds: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    cv_splitter=None,
    greedy_tolerance: float = 0.0,
    augmentation_margin: float = 0.0,
    augmentation_fraction: Optional[float] = None,
    metric_name: Optional[str] = None,
    # OFF BY DEFAULT since 2026-09-13, owner's decision. The precompute does not
    # prune; an experiment that wants it passes it explicitly. It was on, and
    # f15's own analysis prints UNSAFE on abagym_EGFR -- the shipped rule loses
    # 13 of the 24 model-by-budget winning allocation methods there. It can only
    # bite when more allocation methods are searched than `strategy_top_n` (3),
    # so it was a no-op on a fast search of three methods and live on a full
    # search of five.
    adaptive_pruning: Union[bool, float] = False,
    adaptive_pruning_schedule: Optional[Dict[str, Any]] = None,
    model_pruning_aggressiveness: Optional[Dict[str, Dict[str, Any]]] = None,
    checkpoint_path: Optional[Path] = None,
    checkpoint_meta: Optional[Dict[str, Any]] = None,
    # hybrid_eval cache context.
    dataset_name: Optional[str] = None,
    task_type: Optional[str] = None,
    baselines: Optional[Dict[str, Dict[str, float]]] = None,
    # Caller-supplied importance_cache (skips the expensive per-fold/method
    # rebuild when non-empty). Used by experiments that reuse precompute's
    # importance scores.
    importance_cache_override: Optional[Dict] = None,
    # Per-dataset SQLite result store. When identity+dataset are
    # given, prior configs are loaded from the DB and skipped, and newly
    # computed configs are written back. Replaces the searches/*.pkl bundle.
    result_db_identity: Optional[Dict[str, Any]] = None,
    result_db_dataset: Optional[str] = None,
    result_db_cache_dir: Optional[Path] = None,
    result_db_config_const: Optional[Dict[str, Any]] = None,
    result_db_rep_pool: Optional[str] = None,
    # Label noise. `train_labels` is the noisy FULL label column (fold-independent,
    # deterministic — see kirby.noise_spec). Everything the model is allowed to see
    # (importance, allocation, hybrid construction, model fit) reads train-fold rows
    # from it; scoring always reads the clean `labels`.
    train_labels: Optional[np.ndarray] = None,
    noise_id: Optional[str] = None,
    score_on_noisy_labels: bool = False,
    row_index: Optional[np.ndarray] = None,
    structural_pairs: Optional[dict] = None,
    # Filled with (configuration, why) for every configuration that raised
    # and was dropped, so the SearchResult can carry the reasons.
    failure_sink: Optional[list] = None,
    # The kind of input, recorded at load time and threaded down from
    # _find_best_hybrid_inner. 'vector' is what every existing caller gets.
    input_kind: str = INPUT_KIND_VECTOR,
    tabular_transformation: bool = False,
    # How many periods the label horizon reaches over, for the walk-forward
    # folds of per-time-step input. 0 drops no training period.
    label_horizon: Optional[int] = None,
    # The per-fold scaling and missing-value fill of a grid view. See
    # grid_preprocessing_factory; None is every vector caller.
    prep_factory=None,
    # The number of epochs a per-series or per-time-step network trains for,
    # per dataset. None leaves each model at its own table value.
    epochs: Optional[int] = None,
    require_complete_search: bool = False,
) -> Tuple[List[dict], Dict, Dict]:
    """Main search loop over all configurations.

    Adaptive pruning (Phase 2 multi-stage version):

    - Default schedule = empty checkpoints + final_strategy_threshold=0.15
      (matches legacy adaptive_pruning=True behavior bit-for-bit).
    - When schedule['checkpoints'] is non-empty AND tail_drop_per_checkpoint>0,
      mid-flight pruning fires after fold 0 has finished evaluating all configs
      at each checkpoint budget. Within each (model, evaluator) group, configs
      with fold-0 scores in the bottom tail_drop fraction are dropped — their
      (alloc, importance) pair is excluded from higher budgets in the same
      group AND from full-eval. min_configs_per_model is the floor: every
      model retains at least N surviving configs so best_by_model[m] is
      always populated.
    - End-of-fold-0 strategy pruning at final_strategy_threshold (top-3 in
      <X% of groups) runs after mid-flight pruning, on whatever survives.

    Backwards compat: legacy `adaptive_pruning` param is translated into a
    schedule with empty checkpoints. Callers passing the new
    `adaptive_pruning_schedule` override the legacy param.

    If checkpoint_path is set, periodically saves progress so the search
    can resume after a SLURM timeout without losing work.
    """
    search_importance = importance_methods if importance_methods is not None else DEFAULT_IMPORTANCE_METHODS
    search_allocation = allocation_methods if allocation_methods is not None else DEFAULT_ALLOCATION_METHODS
    _validate_allocation_names(search_allocation)
    search_evaluators = internal_evaluators if internal_evaluators is not None else DEFAULT_INTERNAL_EVALUATORS
    search_budgets = budgets
    search_folds = n_folds if n_folds is not None else DEFAULT_N_FOLDS

    # Resolve the representation-count axis. A count >= the pool size is the
    # whole pool, so it collapses onto None rather than filing twice under two
    # names for one search.
    _n_pool = len(base_reps) + (len(fold_reps.get(0, {})) if fold_reps else 0)
    if rep_counts is None:
        search_rep_counts = [None]
    else:
        _seen = set()
        search_rep_counts = []
        for _rc_n in rep_counts:
            _v = None if (_rc_n is None or int(_rc_n) >= _n_pool) else int(_rc_n)
            if _v is not None and _v < 1:
                raise ValueError(f"rep_counts must be >= 1 or None, got {_rc_n}")
            if _v in _seen:
                continue
            _seen.add(_v)
            search_rep_counts.append(_v)

    # Resolve 'match' evaluators: for each model, the evaluator IS that model
    use_matched = 'match' in search_evaluators
    explicit_evaluators = [e for e in search_evaluators if e != 'match']

    # Build list of rep sets to test
    rep_sets = [base_reps]
    rep_set_names = ['all']

    if test_rep_subsets and len(base_reps) >= 3:
        for leave_out in base_reps:
            subset = {k: v for k, v in base_reps.items() if k != leave_out}
            rep_sets.append(subset)
            rep_set_names.append(f'no_{leave_out}')

    # --- top_k guard: skip top_k strategies where k >= n_reps ---
    n_reps = len(base_reps) + (len(fold_reps.get(0, {})) if fold_reps else 0)
    _filtered_alloc = []
    for alloc in search_allocation:
        if alloc.startswith('top_'):
            try:
                k = int(alloc.split('_')[1])
                if k >= n_reps:
                    if verbose:
                        print(f"  Skipping {alloc}: k={k} >= n_reps={n_reps} "
                              f"(equivalent to performance_weighted)")
                    continue
            except (IndexError, ValueError):
                pass
        _filtered_alloc.append(alloc)
    search_allocation = _filtered_alloc

    # Build effective evaluator list per model
    def _evaluators_for_model(model_name):
        """Return list of evaluator names to test for a given downstream model."""
        evs = list(explicit_evaluators)
        if use_matched:
            # One map, module level: `_MATCH_MAP` plus
            # ts_defaults.MATCH_MAP_ADDITIONS for the four placeholder models.
            # _expected_config_count reads the same function, so the count and
            # the loop cannot disagree.
            matched_ev = _matched_evaluator_name(model_name)
            if matched_ev and matched_ev not in evs:
                evs.append(matched_ev)
        return evs if evs else ['rf']

    _budget_cap_notes = []

    def _budgets_for_model(model_name):
        """Return budgets filtered by per-model cap from MODEL_MAX_BUDGET."""
        cap = MODEL_MAX_BUDGET.get(model_name)
        if cap is None:
            return search_budgets
        kept = [b for b in search_budgets if b <= cap]
        dropped = [b for b in search_budgets if b > cap]
        if dropped:
            # Only reachable if a caller puts a cap back into
            # MODEL_MAX_BUDGET, which ships empty. The cap used to remove
            # budgets in silence, so a budget column compared a different set
            # of models in each row, and a model whose every budget exceeded
            # its cap simply had no entry anywhere with nothing said.
            _budget_cap_notes.append((model_name, cap, dropped, len(kept)))
        if not kept:
            raise ValueError(
                f"MODEL_MAX_BUDGET caps {model_name!r} at {cap} features, and "
                f"every requested budget {sorted(search_budgets)} is above it, "
                f"so {model_name!r} would be searched at zero configurations "
                f"and silently absent from every result. Drop the model, lower "
                f"a budget, or raise the cap in "
                f"find_best_hybrid.MODEL_MAX_BUDGET.")
        return kept

    # Compute effective config count (respects per-model budget caps)
    total = 0
    for alloc in search_allocation:
        n_imp = len(search_importance)
        for model_name in models:
            n_ev = len(_evaluators_for_model(model_name))
            n_bgt = len(_budgets_for_model(model_name))
            total += (len(rep_sets) * n_bgt * n_imp * n_ev
                      * len(search_rep_counts))

    if _budget_cap_notes:
        for _mn, _cap, _dropped, _n_kept in sorted(set(
                (m, c, tuple(d), k) for m, c, d, k in _budget_cap_notes)):
            print(f"  MODEL_MAX_BUDGET: {_mn} capped at {_cap} features — "
                  f"budgets {list(_dropped)} not searched for it, "
                  f"{_n_kept} budget(s) remain. Any budget column below "
                  f"therefore compares a different set of models per row.")

    if verbose:
        print(f"\nSearching {total} unique configurations...")

    # ── Label-noise source for every TRAIN-side quantity ──
    # When no noise is active this IS `labels`, so behaviour is byte-identical to
    # before. Note the fold BOUNDARIES above are always computed from the clean
    # labels — they must not move when the noise draw changes.
    _train_label_src = (labels if train_labels is None
                        else train_labels if isinstance(train_labels, TrainingNoise)
                        else np.asarray(train_labels).ravel())

    # ── Pre-compute importance scores for deduplication ──
    # Importance for a given (rep, fold_train_data, method) is identical across
    # all (alloc, budget, evaluator, model) configs. Compute once, reuse everywhere.
    from kirby.hybrid import compute_feature_importance, internal_holdout_split

    if precomputed_folds is not None:
        _fold_splits_for_cache = precomputed_folds
    else:
        _splitter, _use_groups = _make_cv_splitter(groups, search_folds, seed,
                                                   cv_splitter=cv_splitter,
                                                   task_type=task_type,
                                                   shrink_to_fit=True,
                                                   input_kind=input_kind,
                                                   label_horizon=label_horizon)
        _sample_X = next(iter(base_reps.values()))
        _split_args = (_sample_X, labels, groups) if _use_groups else (_sample_X, labels)
        _fold_splits_for_cache = list(_splitter.split(*_split_args))

    # ── The carve create_hybrid makes inside each fold's training rows ──
    # Both precomputes below feed create_hybrid, so both have to be measured on
    # the rows create_hybrid itself holds out. internal_holdout_split IS the
    # function create_hybrid calls, imported rather than copied: the copy that
    # used to live here stayed on a GroupShuffleSplit draw after create_hybrid
    # moved to the first fold of GroupKFold on 2026-08-20, under a comment
    # saying the two matched.
    #
    # PER-TIME-STEP INPUT CARVES IT WALK-FORWARD, her "yes walk forward" for the
    # splits inside training. internal_holdout_split's own group branch takes
    # the first fold of GroupKFold over the periods, which puts later periods in
    # the training part and earlier ones in the held-out part, and with fewer
    # than 2 distinct periods it falls back to
    # np.random.RandomState(42).permutation -- a random carve. Its per-time-step
    # branch takes the LAST share of the ordered periods instead, drops the
    # label-horizon periods before them, and raises rather than falling back.
    # That branch lives in internal_holdout_split rather than here, so
    # create_hybrid and this precompute cannot drift apart again.
    _internal_carve_by_fold = {}

    def _internal_carve(fold_idx, train_idx):
        if fold_idx not in _internal_carve_by_fold:
            # The walk-forward branch reads the periods, never the labels, and
            # `_train_label_src[train_idx]` INJECTS this fold's label noise
            # (TrainingNoise.__getitem__), so it is not evaluated there.
            _carve_labels = (None if input_kind == INPUT_KIND_PER_TIME_STEP
                             else _train_label_src[train_idx])
            _internal_carve_by_fold[fold_idx] = internal_holdout_split(
                len(train_idx),
                _carve_labels,
                groups[train_idx] if groups is not None else None,
                0.2,
                input_kind=input_kind, label_horizon=label_horizon,
                dataset_name=dataset_name)
        return _internal_carve_by_fold[fold_idx]

    # Both pre-search score sets are stored per (fold, method) on disk. Gated
    # on dataset_name, which is what every other persistent layer here is gated
    # on: without a name there is nothing to key a file by.
    _fold_score_cache_on = bool(dataset_name)

    # Use caller-supplied importance_cache if provided and non-empty;
    # otherwise build from scratch.
    if importance_cache_override:
        importance_cache = importance_cache_override
        if verbose:
            print(f"  Using caller-supplied importance_cache "
                  f"({len(importance_cache)} entries) — skipping rebuild")
    else:
        importance_cache = {}  # (fold_idx, imp_method) -> {rep_name: scores_array}
        # ONE memory of the failed (view, method, network) triples for the whole
        # search: "A method that times out gets no score, nothing partial is
        # saved, and it is not retried for the rest of that search." Without it
        # a method that spends its 20 minutes and fails spends them again on
        # every view of every later fold.
        _ts_failed_methods = _ts_failed_method_memory(input_kind)
        n_imp_total = len(_fold_splits_for_cache) * len(search_importance)
        if verbose:
            print(f"  Pre-computing importance: {len(search_importance)} methods × "
                  f"{len(_fold_splits_for_cache)} folds × {len(base_reps)} reps...")
        _imp_t0 = time.time()
        _n_imp_cached = 0
        for fold_idx, (train_idx, _) in enumerate(_fold_splits_for_cache):
            fold_train_reps = {k: _training_split(v, train_idx)[0]
                               for k, v in base_reps.items()}
            # Feature importance is a TRAIN-side quantity: under label noise it must
            # be computed from the noisy train labels, like everything else the model
            # is allowed to see.
            fold_train_labels = _train_label_src[train_idx]
            # Merge fine-tuned reps for this fold
            if fold_reps and fold_idx in fold_reps:
                for rep_name, (ft_train, _) in fold_reps[fold_idx].items():
                    fold_train_reps[rep_name] = ft_train
            # Only the rows create_hybrid keeps for training. Importance used to
            # be measured over every training row of the fold, held-out part
            # included -- and that held-out part is what then decides whether a
            # block of extra features beats the base features these scores
            # chose. create_hybrid computes it the same way now when nothing is
            # handed in.
            _imp_tr_idx, _ = _internal_carve(fold_idx, train_idx)
            fold_train_reps = {k: v[_imp_tr_idx]
                               for k, v in fold_train_reps.items()}
            fold_train_labels = fold_train_labels[_imp_tr_idx]
            _imp_fold_groups = (np.asarray(groups)[train_idx][_imp_tr_idx]
                                if groups is not None else None)
            # A per-series or per-time-step view is scaled and filled before a
            # network is trained on it: the networks these scores come from
            # cannot read a NaN, and an unscaled window gives a gradient that
            # is the feature's units and not its importance. The rule is this
            # fold's, fitted on these same importance rows and on nothing else.
            # The FILLED policy, because every method here reads a network or
            # hands the matrix to the vector importance code, and neither takes
            # a missing value.
            _imp_n_time_steps = next(
                (int(v.shape[1]) for v in fold_train_reps.values()
                 if _is_grid_view(v)), None)
            # This fold's fitted networks, shared by every method that reads
            # one: 25 per-series methods on 2 networks are 2 fits, not 50.
            _imp_network_store = _ts_network_store(input_kind)
            _imp_preps, _imp_prep_id = fit_fold_preprocessing(
                fold_train_reps, prep_factory=prep_factory,
                dataset_name=dataset_name)
            if _imp_preps:
                # model_name=None is the FILLED policy: every method here reads
                # a network or hands the matrix to the vector importance code,
                # and neither takes a missing value.
                fold_train_reps = transform_fold_views(fold_train_reps,
                                                       _imp_preps)
            _imp_in_hash = _fold_input_hash(fold_train_reps, fold_train_labels)
            from kirby import hybrid as _hyb
            for imp_method in search_importance:
                # Her per-series and per-time-step methods take the kind of
                # input, the memory of what has already failed this search, and
                # the dataset's own epochs and label horizon; a vector method
                # takes none of them.
                _ts_imp_names = is_ts_importance_name(imp_method)
                _imp_extra = ({} if not _ts_imp_names else dict(
                    input_kind=input_kind,
                    failed_memory=_ts_failed_methods,
                    network_store=_imp_network_store,
                    epochs=epochs,
                    label_horizon=label_horizon,
                ))
                _ip = _im = None
                # A method that scores differently under batch mode must not
                # share a cache entry with its unbatched self. The flag is the
                # module switch find_best_hybrid(batch_mode=...) sets
                # (hybrid.batch_mode_enabled); _run_search is not handed it.
                # 2026-10-30: `batch_mode` here was an undefined name and
                # every per-fold search failed with NameError.
                _imp_key = (f'{imp_method}_batch'
                            if _hyb.BATCH_MODE and imp_method in _hyb.BATCH_MODE_METHODS
                            else imp_method)
                # A per-series or per-time-step method's scores change with the
                # network they were computed on, with the window N, with the
                # batch budget, with the output the attribution explains, with
                # the seed, with the task type and with captum's version. The
                # bare method name is in the key for a vector method only;
                # `store_token` folds every one of those settings into the name
                # this fold's scores are filed under, so two runs that differ
                # anywhere cannot read each other's stored scores (brief
                # section 7: "The importance store key must include every
                # setting that changes a score, including the network").
                if _ts_imp_names:
                    _imp_key = _ts_importance_store_token(
                        imp_method, input_kind=input_kind,
                        task_type=task_type,
                        n_time_steps=_imp_n_time_steps,
                        preprocessing_id=_imp_prep_id,
                        epochs=epochs, label_horizon=label_horizon)
                if _fold_score_cache_on:
                    # A score read off the groups is filed under them too. Every
                    # other method keeps the key it has always had.
                    _imp_hash_m = _imp_in_hash
                    if (imp_method in _GROUP_READING_IMPORTANCE
                            and _imp_fold_groups is not None):
                        _imp_hash_m = (f'{_hash_bytes(_imp_in_hash.encode() + _canonical_bytes(_imp_fold_groups)):016x}')
                    _ip = _fold_score_cache_path(
                        dataset_name, 'importance', fold_idx, _imp_key,
                        _imp_hash_m, noise_id)
                    _im = {'kind': 'fold_importance', 'method': _imp_key,
                           'fold_idx': fold_idx, 'input_hash': _imp_hash_m}
                    _hit = _load_cache_with_meta(_ip, _im, kind='search',
                                                 verbose=False)
                    if _hit is not None:
                        importance_cache[(fold_idx, imp_method)] = _hit
                        _n_imp_cached += 1
                        continue
                try:
                    if _hyb.BATCH_MODE and _ip is not None:
                        # Batch mode: saved after every representation, so a run
                        # stopped partway through a (fold, method) keeps its work.
                        _pp = _ip.with_name(_ip.stem + '.partial' + _ip.suffix)
                        _imp_scores = _load_cache_with_meta(
                            _pp, _im, kind='search', verbose=False) or {}
                        for _rn, _rx in fold_train_reps.items():
                            if _rn in _imp_scores:
                                continue
                            _imp_scores[_rn] = compute_feature_importance(
                                {_rn: _rx}, fold_train_labels, method=imp_method,
                                groups=_imp_fold_groups,
                                is_clf=(task_type == 'classification'),
                                **_imp_extra)[_rn]
                            _save_cache_with_meta(_pp, _im, _imp_scores)
                    else:
                        _imp_scores = compute_feature_importance(
                            fold_train_reps, fold_train_labels, method=imp_method,
                            groups=_imp_fold_groups,
                            is_clf=(task_type == 'classification'),
                            **_imp_extra)
                    importance_cache[(fold_idx, imp_method)] = _imp_scores
                    if _ip is not None:
                        _save_cache_with_meta(_ip, _im, _imp_scores)
                except Exception as e:
                    _reraise_if_environment(
                        e, f"importance pre-pass {imp_method} fold {fold_idx}")
                    if verbose:
                        print(f"    importance {imp_method} fold {fold_idx}: FAILED ({e})")
                    # THE METHOD IS NOT TRIED AGAIN FOR THE REST OF THIS SEARCH
                    # (per-series and per-time-step input only). Storing nothing
                    # leaves importance_cache.get((fold, method)) at None, and
                    # None means "not precomputed", so create_hybrid computes
                    # the same method again in EVERY configuration that names it
                    # -- a method that took its 20 minutes and failed then costs
                    # 20 minutes per configuration. The sentinel says "this one
                    # failed", and _evaluate_hybrid_config refuses the
                    # configuration instead of recomputing.
                    if input_kind != INPUT_KIND_VECTOR:
                        importance_cache[(fold_idx, imp_method)] = (
                            ImportanceFailed(imp_method, fold_idx,
                                             f'{type(e).__name__}: {e}'))
        if verbose:
            _n_imp_ok = sum(1 for _v in importance_cache.values()
                            if not isinstance(_v, ImportanceFailed))
            print(f"  Importance pre-computed in {time.time() - _imp_t0:.1f}s "
                  f"({_n_imp_ok}/{n_imp_total} successful, "
                  f"{_n_imp_cached} read from disk)")

    # ── Pre-compute allocation baseline scores for deduplication ──
    # allocate_performance_weighted trains the internal evaluator on each rep
    # to score them. For a given (fold, evaluator), these scores are identical
    # across all (budget, importance, model) configs. Compute once, reuse.
    from kirby.hybrid import _evaluate_allocation, RANKING_METRICS

    alloc_cache = {}  # (fold_idx, evaluator) -> {rep_name: score}  (R²/accuracy, backward compat)
                      # (fold_idx, evaluator, metric_name) -> {rep_name: comparable_score}
    handle_constants = _papers_spearman(
        require_complete_search, metric_name, metric_fn, task_type, objective, input_kind)
    allocation_constants = {} if handle_constants else None
    allocation_labels = {}
    _alloc_t0 = time.time()
    _alloc_seconds_by_evaluator = {}   # printed to the log only, never stored
    _n_alloc_cached = 0

    # Collect ALL unique evaluator names that will actually be used.
    # This includes explicit evaluators AND matched evaluators (resolved per model).
    _all_evaluator_names = set(explicit_evaluators)
    if use_matched:
        for model_name in models:
            for ev in _evaluators_for_model(model_name):
                _all_evaluator_names.add(ev)

    # Metrics to pre-compute from each evaluator's predictions
    # Every entry of the metric table EXCEPT the three whose scorer is a guard
    # that raises -- 'sac', 'readacross' and 'struct_fidelity' are read off
    # geometry, never off predictions. Including them raised and caught one
    # exception per representation per fold per evaluator and stored three
    # all-NaN vectors in every cached file, which nothing reads.
    #
    # A metric that needs each sample's period is also left out when there are
    # no periods to give it -- every kind of input but per-time-step. It would
    # raise once per representation per fold per evaluator, be caught into NaN
    # by the handler below, and store a column nothing can read.
    _alloc_metrics = {}
    _periods_available = (input_kind == INPUT_KIND_PER_TIME_STEP
                          and groups is not None)
    for mname, (mfn, mlib) in BUILTIN_METRICS.items():
        if mfn is _sac_not_a_prediction_metric:
            continue
        if mname in _PERIOD_AWARE_METRIC_NAMES and not _periods_available:
            continue
        _alloc_metrics[mname] = (mfn, mlib)

    # Geometry mode does not use model-prediction alloc scores — the
    # allocators compute live geometry per rep instead. Skip the precompute (it
    # would only fit models whose geometry metric is a no-op guard) and leave
    # alloc_cache empty; _evaluate_hybrid_config forces fold_alloc_scores=None
    # in geometry mode.
    # A BLEND is skipped too: its budget split scores representations under
    # every component and combines those scores, so a per-rep prediction score
    # is not the quantity it needs. Precomputing them would be wasted model fits at best,
    # and a silently wrong budget split at worst.
    _skip_alloc_precompute = (_is_geometry_objective(objective)
                              or _is_blend_objective(objective))
    _papers_auc = bool(os.environ.get('KIRBY_PAPERS_RUN') and metric_name == 'auc')

    for fold_idx, (train_idx, _) in (
            [] if _skip_alloc_precompute else enumerate(_fold_splits_for_cache)):
        fold_train_reps = {k: _training_split(v, train_idx)[0]
                           for k, v in base_reps.items()}
        # Allocation scores are fitted inside the train fold (they get split again
        # internally), so under label noise they too must see only noisy labels.
        fold_train_labels = _train_label_src[train_idx]
        if fold_reps and fold_idx in fold_reps:
            for rep_name, (ft_train, _) in fold_reps[fold_idx].items():
                fold_train_reps[rep_name] = ft_train

        # create_hybrid's own internal train/val carve, from the one function
        # that defines it.
        _tr_idx, _va_idx = _internal_carve(fold_idx, train_idx)
        _train_labels = fold_train_labels[_tr_idx]
        _val_labels = fold_train_labels[_va_idx]
        if handle_constants:
            allocation_labels[fold_idx] = (len(_val_labels), len(np.unique(_val_labels)),
                                           bool(np.isfinite(_val_labels).all()))
        # The period of each row the metrics below are scored on, which is
        # train_idx[_va_idx] of the whole dataset. None for every kind of input
        # but per-time-step, and then no context is opened at all.
        _alloc_val_periods = (np.asarray(groups)[train_idx][_va_idx]
                              if (input_kind == INPUT_KIND_PER_TIME_STEP
                                  and groups is not None) else None)
        # The split key of the rows each evaluator below is FITTED on, which is
        # train_idx[_tr_idx] of the whole dataset: each row's period on
        # per-time-step input and its group on per-series input. Three of the
        # four placeholder models split the part they are handed again -- the
        # LSTM and lightgbm_per_time_step stop early on an internal holdout and
        # the per-series FCN carves one -- and her decision of 2026-12-14 on
        # those splits is "yes walk forward", with the label-horizon gap at
        # every boundary, "inner splits included" (brief lines 90-91). The gap
        # is counted in PERIODS, so without this the carve made every sample
        # its own period and dropped the last few SAMPLES from training instead.
        # ⛔ None on a vector run, so no vector fit is handed an argument it was
        # not handed before.
        _alloc_train_groups = (np.asarray(groups)[train_idx][_tr_idx]
                               if (input_kind != INPUT_KIND_VECTOR
                                   and groups is not None) else None)

        # The scaling and missing-value fill of a per-series or per-time-step
        # view, fitted on the carve's own training samples -- the ones these
        # allocation scores are fitted on. Fitted once for the fold; which
        # missing values a model is handed is chosen per evaluator below.
        _alloc_preps, _ = fit_fold_preprocessing(
            {k: v[_tr_idx] for k, v in fold_train_reps.items()
             if _is_grid_view(v)},
            prep_factory=prep_factory, dataset_name=dataset_name)

        _alloc_in_hash = _fold_input_hash(fold_train_reps, fold_train_labels,
                                          _tr_idx, _va_idx)
        for ev in _all_evaluator_names:
            _ap = _am = None
            _cached_alloc = None
            if _fold_score_cache_on:
                _ap = _fold_score_cache_path(dataset_name, 'alloc', fold_idx,
                                             ev, _alloc_in_hash, noise_id)
                _am = {'kind': 'fold_alloc', 'evaluator': ev,
                       'fold_idx': fold_idx, 'input_hash': _alloc_in_hash,
                       'metrics': tuple(sorted(_alloc_metrics)),
                       # A file written before 2026-09-13 holds an 'auc' read
                       # off hard classes. It is a MISS now, not a hit.
                       'ranking_metrics_graded': tuple(RANKING_METRICS)}
                if _papers_auc:
                    _am.update(_ranking.identity(metric_name))
                _cached_alloc = _load_cache_with_meta(_ap, _am, kind='search',
                                                      verbose=False)
                if _papers_auc and not _ranking.allocation_complete(
                        _cached_alloc, fold_train_reps, expected_metrics=_alloc_metrics):
                    _cached_alloc = None
            if _cached_alloc is not None:
                # Stored and served UNSHIFTED, exactly as computed. The
                # non-negative shift that used to sit here and on the miss path
                # was REMOVED 2026-09-10 -- see the note on the miss branch.
                default_scores = _cached_alloc['default_scores']
                metric_scores = _cached_alloc['metric_scores']
                _n_alloc_cached += 1
                alloc_cache[(fold_idx, ev)] = default_scores
                for mn, rep_scores in metric_scores.items():
                    alloc_cache[(fold_idx, ev, mn)] = rep_scores
                continue

            default_scores = {}   # R²/accuracy (backward compat)
            metric_scores = {mn: {} for mn in _alloc_metrics}

            # Batch mode: saved after every representation (see the importance
            # pre-pass above).
            from kirby import hybrid as _hyb_alloc
            _alloc_pp = (_ap.with_name(_ap.stem + '.partial' + _ap.suffix)
                         if _hyb_alloc.BATCH_MODE and _ap is not None else None)
            if _alloc_pp is not None:
                _alloc_part = _load_cache_with_meta(_alloc_pp, _am, kind='search',
                                                    verbose=False)
                if _papers_auc and not _ranking.allocation_complete(
                        _alloc_part, fold_train_reps, partial=True, expected_metrics=_alloc_metrics):
                    _alloc_part = None
                if _alloc_part is not None:
                    default_scores = _alloc_part['default_scores']
                    metric_scores = _alloc_part['metric_scores']

            for rep_name, X_full in fold_train_reps.items():
                if rep_name in default_scores:
                    continue
                if handle_constants:
                    allocation_constants[fold_idx, ev, rep_name] = None
                # `.copy()` on a 2-D matrix is what _impute_nan's in-place fill
                # needs. On a lazy per-time-step view it is 13.5 GiB of
                # gathered windows on FI-2010 and 3.4 GiB on the option panel,
                # for a function that then refuses the 3-D array anyway; the
                # grid branch of _scale_and_fill_fold gathers nothing.
                _grid = _is_grid_view(X_full)
                X_tr = X_full[_tr_idx] if _grid else X_full[_tr_idx].copy()
                X_va = X_full[_va_idx] if _grid else X_full[_va_idx].copy()
                if _grid:
                    _p = _alloc_preps.get(rep_name)
                    X_tr = _transform_one_view(X_tr, _p, model_name=ev)
                    X_va = _transform_one_view(X_va, _p, model_name=ev)
                else:
                    X_tr, X_va, _ = _scale_and_fill_fold(X_tr, X_va)
                try:
                    # Two vectors from the ONE fitted model. auc is a ranking
                    # and has to be read off graded predictions; accuracy,
                    # f1_weighted and mcc need the hard classes and raise on a
                    # graded vector. Until 2026-09-13 only the hard classes came
                    # back and every metric was read off them, so on a
                    # classification dataset whose metric is auc the number
                    # stored here under the name 'auc' -- the number that SIZES
                    # EACH REPRESENTATION'S SHARE OF THE BUDGET and decides
                    # which representations survive the top-N restriction -- was
                    # (sensitivity + specificity) / 2, not AUROC. The direction
                    # was never wrong; the quantity was.
                    _graded = {'require_auc': True} if _papers_auc else {}
                    _t_ev = time.time()
                    default_score, y_pred = _evaluate_allocation(
                        X_tr, X_va, _train_labels, _val_labels,
                        internal_evaluator=ev, return_predictions=True,
                        # Passed since 2026-12-16. _evaluate_allocation used to
                        # guess the task from the labels and ignore this flag,
                        # so this pre-pass and its twin below (which already
                        # passed it) agreed by accident. These are the scores
                        # that size every view's share of the budget.
                        is_clf=(task_type == 'classification'),
                        graded_out=_graded,
                        groups_train=_alloc_train_groups)
                    _alloc_seconds_by_evaluator[ev] = (
                        _alloc_seconds_by_evaluator.get(ev, 0.0)
                        + time.time() - _t_ev)
                    default_scores[rep_name] = max(default_score, 0.0)
                    _y_graded = _graded.get('y')
                    if _papers_auc and (_y_graded is None or y_pred is None):
                        raise _ranking.AUROCError(
                            f'Missing AUROC predictions for {rep_name}, {ev}, fold {fold_idx}')

                    # Compute all metrics from same predictions
                    if y_pred is not None:
                        for mn, (mfn, mlib) in _alloc_metrics.items():
                            try:
                                _y_for_metric = (
                                    _y_graded
                                    if (mn in RANKING_METRICS
                                        and _y_graded is not None)
                                    else y_pred)
                                # These are the scores that size every view's
                                # share of the budget, and the `except
                                # Exception` below turns a raising metric into
                                # NaN -- so a period-aware metric scored with
                                # no context open would not fail loudly: it
                                # would store NaN for every view and the budget
                                # split would fall back to default_scores.
                                with _period_rows(_alloc_val_periods):
                                    raw = mfn(_val_labels, _y_for_metric)
                                if _papers_auc and mn == 'auc':
                                    raw = _ranking.checked_auc(raw)
                                # Convert to "higher = better" comparable form.
                                # No max(,0) clipping: negated RMSE=-0.5 means
                                # "RMSE of 0.5" and must stay negative so reps
                                # can be ranked correctly.
                                metric_scores[mn][rep_name] = -raw if mlib else raw
                                if (handle_constants and mn == 'spearman' and np.isnan(raw)
                                        and np.isfinite(default_score)):
                                    allocation_constants[fold_idx, ev, rep_name] = (
                                        _undefined_spearman.constant(_val_labels, _y_for_metric))
                            except Exception:
                                if _papers_auc and mn == 'auc':
                                    raise
                                # NaN, not 0.0. See the block below.
                                metric_scores[mn][rep_name] = float('nan')
                    else:
                        for mn in _alloc_metrics:
                            metric_scores[mn][rep_name] = float('nan')
                except Exception:
                    if _papers_auc:
                        raise
                    # A REPRESENTATION THAT COULD NOT BE SCORED IS NaN, NOT 0.0.
                    # 0.0 is a real score -- on an r2 or a correlation it means
                    # "no better than the mean", and after the shift below it is
                    # simply the smallest number in the vector. So a fold where
                    # every representation failed came out as ten identical 0.0s,
                    # every weight became equal, and the budget was split EQUALLY
                    # and filed under whatever allocation method was asked for --
                    # the exact failure _require_scored_reps exists to refuse,
                    # and it could not fire because a finite 0.0 is not a failure.
                    # NaN reaches the allocator as non-finite, which the sanitiser
                    # drops and the guard counts. Fixed 2026-09-10.
                    if handle_constants:
                        allocation_constants[fold_idx, ev, rep_name] = None
                    default_scores[rep_name] = float('nan')
                    for mn in _alloc_metrics:
                        metric_scores[mn][rep_name] = float('nan')
                if _alloc_pp is not None:
                    _save_cache_with_meta(_alloc_pp, _am,
                                          {'default_scores': default_scores,
                                           'metric_scores': metric_scores})

            if _ap is not None:
                _save_cache_with_meta(_ap, _am,
                                      {'default_scores': default_scores,
                                       'metric_scores': metric_scores})

            alloc_cache[(fold_idx, ev)] = default_scores
            for mn, rep_scores in metric_scores.items():
                # NO SHIFT HERE. Removed 2026-09-10. It used to subtract the
                # vector minimum before the scores reached create_hybrid, for
                # the same reason _sanitize_baseline_scores does it one layer
                # down: the weighting schemes need non-negative numbers. Two
                # problems with doing it twice.
                #
                # It made the number meaningless. On an RMSE dataset the stored
                # score is -RMSE, so after the shift what create_hybrid received
                # was "the largest RMSE among these representations minus this
                # one's" -- a difference of errors whose origin is whichever
                # representation happened to be worst in the pool. The RMSE
                # itself was unrecoverable, so the per-metric normalisation rule
                # decided in FRAMEWORK_FINALIZATION.md §3.5 could not be applied
                # anywhere downstream: it would have converted a difference as
                # if it were an error and inverted the ordering.
                #
                # And it could not carry a failure. A representation that could
                # not be scored is NaN (see above), and min() over a vector
                # containing NaN is not defined.
                #
                # Behaviour is unchanged today: _sanitize_baseline_scores applies
                # exactly this shift, so the vector the allocator weights is the
                # same one it was before. _predict_top_k_subset only sorts, and
                # a shift does not change order.
                alloc_cache[(fold_idx, ev, mn)] = rep_scores

    # THE RUN'S OWN METRIC MUST HAVE SCORED SOMETHING HERE, on per-series and
    # per-time-step input. The per-metric `except Exception` above stores NaN,
    # which cannot be removed without changing the vector path, so a metric
    # that raised for every view and every fold -- the daily rank correlation
    # with no period context open, for instance -- leaves a complete set of
    # NaNs, and _evaluate_hybrid_config then sizes the budget from the
    # r2/accuracy default_scores with nothing raising. This is the loud failure
    # that cannot otherwise happen.
    if (input_kind != INPUT_KIND_VECTOR and metric_name and not _skip_alloc_precompute
            and metric_name in _alloc_metrics):
        _m_rows = [v for (k, scores) in alloc_cache.items()
                   if len(k) == 3 and k[2] == metric_name
                   for v in scores.values()]
        if _m_rows and not any(np.isfinite(v) for v in _m_rows):
            raise RuntimeError(
                f"the allocation pre-pass scored no view under "
                f"{metric_name!r}: all {len(_m_rows)} (fold, evaluator, view) "
                f"entries are NaN, so the budget split would silently fall "
                f"back to the r2/accuracy default scores. Every call of "
                f"{metric_name!r} raised. For the daily rank correlation that "
                f"means no period reached it: the splitter's groups are each "
                f"sample's period for per-time-step input.")

    if verbose:
        # Say when the pass was SKIPPED rather than printing a timing and a
        # count for work that never ran. A geometry objective reads live
        # geometry instead and a blend scores its components across
        # representations, so neither uses these. Printing "0.0s (3 evaluators x
        # 13 metrics)" over a skipped pass read as though 150 model fits had
        # taken no time. The count is the metrics actually computed, not the
        # size of the metric table -- three of its entries are geometry guards
        # that raise and are not computed here.
        if _skip_alloc_precompute:
            print(f"  Allocation scores NOT pre-computed: objective="
                  f"{objective!r} splits the budget without a per-representation "
                  f"prediction score.")
        else:
            print(f"  Allocation scores pre-computed in "
                  f"{time.time() - _alloc_t0:.1f}s "
                  f"({len(_all_evaluator_names)} evaluators × "
                  f"{len(_alloc_metrics)} metrics, "
                  f"{_n_alloc_cached} read from disk, "
                  f"evaluators: {sorted(_all_evaluator_names)})")
            if _alloc_seconds_by_evaluator:
                print("    seconds per internal evaluator (all folds and "
                      "representations): " + ", ".join(
                          f"{k} {v:.1f}" for k, v in
                          sorted(_alloc_seconds_by_evaluator.items())),
                      flush=True)

    # ── Per-fold representation ranking for the rep_count axis, geometry mode ──
    #
    # Two things disagreed. The pass above is skipped under a geometry or
    # blended objective on purpose, because the number it computes is a
    # prediction score and those objectives split the budget by geometry
    # instead. The rep_count axis then read the same empty cache, found
    # nothing, and raised — so every configuration that asked for the N best
    # representations failed on fold 0 while every whole-pool configuration
    # ran. Under objective='similarity' with rep_counts [3, None] that is half
    # the grid, on every dataset, and the failures are stored as rows rather
    # than raising the run.
    #
    # The number rep_count needs is one score per representation on this fold,
    # higher is better, and under a geometry objective that is the geometry
    # score — the same quantity the allocators compute live, from the same
    # function, on create_hybrid's own internal carve. It does not depend on
    # the allocation method, the budget or the augmentation settings
    # (hybrid.py:1674), so it is computed once per fold here.
    #
    # It is used for the ranking ONLY. fold_alloc_scores stays None in geometry
    # mode, so the allocators still compute their own scores over whichever
    # representations survive this restriction, and nothing about how the
    # budget is split changes.
    _needs_geom_rank = (_skip_alloc_precompute
                        and any(rc is not None for rc in search_rep_counts))
    if _needs_geom_rank:
        _geom_t0 = time.time()
        for fold_idx, (train_idx, _) in enumerate(_fold_splits_for_cache):
            fold_train_reps = {k: _training_split(v, train_idx)[0]
                               for k, v in base_reps.items()}
            fold_train_labels = _train_label_src[train_idx]
            if fold_reps and fold_idx in fold_reps:
                for rep_name, (ft_train, _) in fold_reps[fold_idx].items():
                    fold_train_reps[rep_name] = ft_train
            _tr_idx, _va_idx = _internal_carve(fold_idx, train_idx)
            _train_labels = fold_train_labels[_tr_idx]
            _val_labels = fold_train_labels[_va_idx]
            _groups_val = (groups[train_idx][_va_idx]
                           if groups is not None else None)
            _row_index_val = (np.asarray(row_index)[train_idx][_va_idx]
                              if row_index is not None else None)
            _scores = {}
            _geom_ev = (explicit_evaluators[0] if explicit_evaluators
                        else 'rf')
            # Scaled and filled on the carve's training samples, as the pass
            # above does.
            _geom_preps, _ = fit_fold_preprocessing(
                {k: v[_tr_idx] for k, v in fold_train_reps.items()
                 if _is_grid_view(v)},
                prep_factory=prep_factory, dataset_name=dataset_name)
            for rep_name, X_full in fold_train_reps.items():
                # No gathered copy of a lazy view, for the reason the pass
                # above gives.
                _grid = _is_grid_view(X_full)
                X_tr = X_full[_tr_idx] if _grid else X_full[_tr_idx].copy()
                X_va = X_full[_va_idx] if _grid else X_full[_va_idx].copy()
                if _grid:
                    _gp = _geom_preps.get(rep_name)
                    X_tr = _transform_one_view(X_tr, _gp, model_name=_geom_ev)
                    X_va = _transform_one_view(X_va, _gp, model_name=_geom_ev)
                else:
                    X_tr, X_va, _ = _scale_and_fill_fold(X_tr, X_va)
                try:
                    _scores[rep_name] = float(_evaluate_allocation(
                        X_tr, X_va, _train_labels, _val_labels,
                        internal_evaluator=_geom_ev,
                        objective=objective,
                        is_clf=(task_type == 'classification'),
                        groups_val=_groups_val,
                        row_index_val=_row_index_val,
                        structural_pairs=structural_pairs))
                except Exception:
                    # NaN, not 0.0, for the same reason the pass above uses it:
                    # 0.0 is a real score and would still earn a rank.
                    _scores[rep_name] = float('nan')
            alloc_cache[(fold_idx, _GEOMETRY_RANK_KEY)] = _scores
        if verbose:
            print(f"  Representation ranking for the rep_count axis computed "
                  f"in {time.time() - _geom_t0:.1f}s "
                  f"({len(_fold_splits_for_cache)} folds × "
                  f"{len(base_reps)} representations, geometry score, "
                  f"no model fitted)")

    # ── Build flat list of all configs to evaluate ──
    configs = []
    for rep_set, rep_set_name in zip(rep_sets, rep_set_names):
        for alloc in search_allocation:
            effective_importance = search_importance

            for model_name, model in models.items():
                model_budgets = _budgets_for_model(model_name)
                model_evaluators = _evaluators_for_model(model_name)
                for bgt in model_budgets:
                    for imp in effective_importance:
                        for eval_name in model_evaluators:
                            for n_rep in search_rep_counts:
                                configs.append((
                                    rep_set, rep_set_name, alloc, bgt, imp,
                                    model_name, model, eval_name, n_rep,
                                ))

    # ── Optional expensive-first ordering (opt-in; default OFF) ──
    # When KIRBY_EXPENSIVE_FIRST / KIRBY_PRECOMPUTE_EXPENSIVE_FIRST is set, sort
    # the flat config list so the costliest cells (slow models, largest budgets)
    # run FIRST. This is the inner-loop complement to the precompute reverse flag
    # (which only reorders the OUTER condition list). On a wall-clock TIMEOUT it
    # makes the cheap, fast-to-recompute cells the casualties instead of the
    # gp/svm/large-budget cells you most want to keep. RESULT-NEUTRAL on a
    # complete run: the best config is chosen by max score regardless of
    # iteration order, and checkpoint/resume keys on config identity not index.
    # Default (no env var) leaves `configs` in its original build order.
    if os.environ.get('KIRBY_EXPENSIVE_FIRST') or \
            os.environ.get('KIRBY_PRECOMPUTE_EXPENSIVE_FIRST'):
        # Lower rank == more expensive == sorted earlier. Budget DESC within a model.
        _MODEL_COST_RANK = {
            'gp': 0, 'svm': 1, 'cnn': 2, 'dnn': 3, 'bnn': 3, 'mlp': 4,
            'catboost': 5, 'lightgbm': 6, 'xgboost': 7, 'rf': 8,
            'knn': 9,
        }
        # config tuple = (rep_set, rep_set_name, alloc, bgt, imp, model_name,
        #                 model, eval_name, rep_count)
        configs.sort(key=lambda c: (_MODEL_COST_RANK.get(c[5], 5), -c[3]))

    # ── Evaluate configs sequentially ──
    # sklearn models use n_jobs=-1 internally for C-level parallelism.
    # Python-level threading on top causes CPU oversubscription and GIL contention.
    selection_dedup = {'_hits': 0}

    _common_kwargs = dict(
        tune_per_fold=tune_per_fold, tune_n_iter=tune_n_iter,
        labels=labels, groups=groups, n_folds=search_folds,
        metric_fn=metric_fn, metric_name=metric_name, seed=seed,
        augmentations=augmentations, augmentation_strategy=augmentation_strategy,
        augmentation_threshold=augmentation_threshold,
        augmentation_budget=augmentation_budget,
        aug_per_source_budget=aug_per_source_budget,
        forced_augmentations=forced_augmentations,
        candidate_ranking=candidate_ranking, lower_is_better=lower_is_better,
        baselines_lower_is_better=baselines_lower_is_better,
        fold_reps=fold_reps, precomputed_folds=precomputed_folds,
        cv_splitter=cv_splitter, importance_cache=importance_cache,
        alloc_cache=alloc_cache, selection_dedup=selection_dedup,
        allocation_constants=allocation_constants,
        greedy_tolerance=greedy_tolerance,
        augmentation_margin=augmentation_margin,
        augmentation_fraction=augmentation_fraction,
        objective=objective,
        # Cross-invocation dedup cache activates only when the caller
        # passes dataset_name + task_type. Otherwise no-ops.
        dataset_name=dataset_name,
        task_type=task_type,
        baselines=baselines,
        train_labels=train_labels,
        noise_id=noise_id,
        score_on_noisy_labels=score_on_noisy_labels,
        row_index=row_index,
        structural_pairs=structural_pairs,
        input_kind=input_kind,
        tabular_transformation=tabular_transformation,
        label_horizon=label_horizon,
        prep_factory=prep_factory,
    )

    _changed_views = _view_order.changes(
        dict(zip(rep_set_names, rep_sets)), {c[7] for c in configs}, search_rep_counts,
        len(_fold_splits_for_cache), alloc_cache, metric_name,
        fold_reps=fold_reps, geometry_key=_GEOMETRY_RANK_KEY)

    def _eval_cfg(cfg, fold_indices=None):
        (rep_set, rep_set_name, alloc, bgt, imp,
         model_name, model, eval_name, n_rep) = cfg
        result = _evaluate_hybrid_config(
            base_reps=rep_set, allocation_method=alloc, budget=bgt,
            importance_method=imp, model=model, model_name=model_name,
            internal_evaluator=eval_name, fold_indices=fold_indices,
            rep_count=n_rep, require_complete_search=require_complete_search, **_common_kwargs,
        )
        if require_complete_search and (result.get('score_mean') is None
                                        or not np.isfinite(result['score_mean'])):
            raise ValueError(f'No finite score for {model_name}/{alloc}/{imp}/b={bgt}/ev={eval_name}')
        if rep_set_name != 'all':
            result['rep_subset'] = rep_set_name
        result['rep_count'] = n_rep
        selected = _changed_views.get((rep_set_name, eval_name, n_rep))
        if selected and fold_indices is None:
            result['blueprint']._corrected_view_sets = selected
        return result

    # ── Checkpoint helpers ──
    _CHECKPOINT_INTERVAL = 100  # save every N configs

    _ckpt_write_failed = []

    def _save_checkpoint(data):
        if checkpoint_path is None:
            return
        try:
            import tempfile
            # ⛔ THE DIRECTORY WAS NEVER CREATED. The checkpoint sits at
            # <cache>/searches/, and nothing has written a search pickle there
            # since searches moved to result_db, so on the server the directory
            # did not exist, mkstemp raised, and the bare `except: pass` below
            # hid it. Fold-0 progress was never saved: a pass whose fold 0
            # outlasts one 12-hour link (flab_binding_adams, 6.5 s a
            # configuration x 8,160) restarted fold 0 from zero on every link
            # and stored nothing in 48 hours. Found 2026-09-24.
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            # Wrap payload with meta (same envelope as _save_cache_with_meta)
            # so _load_checkpoint can validate parameter alignment.
            wrapper = {
                '_cache_meta': checkpoint_meta or {},
                'payload': (dict(data, corrected_view_sets=_changed_views)
                            if _changed_views else data),
            }
            fd, tmp = tempfile.mkstemp(dir=str(checkpoint_path.parent), suffix='.tmp')
            with os.fdopen(fd, 'wb') as f:
                f.write(pickle.dumps(wrapper))
            os.replace(tmp, str(checkpoint_path))
        except Exception as _ckpt_err:
            # Printed once per search, never silent: a checkpoint that cannot
            # be written means an interrupted run loses everything since the
            # last one that could.
            if not _ckpt_write_failed:
                _ckpt_write_failed.append(True)
                print(f"  !! CHECKPOINT NOT WRITTEN to {checkpoint_path}: "
                      f"{type(_ckpt_err).__name__}: {_ckpt_err}. An interrupted "
                      f"run will restart fold 0 from zero.")

    def _load_checkpoint():
        """Load checkpoint, validating that its meta matches the current run.

        Returns None on missing file, unpickle error, missing envelope, or
        meta mismatch. A mismatched checkpoint is deleted so a crashed
        resume can't pick up an incompatible partial result.
        """
        if checkpoint_path is None or not checkpoint_path.exists():
            return None
        try:
            wrapper = pickle.loads(checkpoint_path.read_bytes())
        except Exception:
            return None
        # Legacy un-wrapped checkpoints: treat as invalid (can't verify).
        if not isinstance(wrapper, dict) or 'payload' not in wrapper:
            if verbose:
                print(f"  Checkpoint {checkpoint_path.name}: un-validated "
                      f"legacy format — discarding.")
            try:
                checkpoint_path.unlink()
            except Exception:
                pass
            return None
        stored = wrapper.get('_cache_meta') or {}
        if checkpoint_meta is not None:
            def _discard(reason):
                if verbose:
                    print(f"  Checkpoint {checkpoint_path.name} stale "
                          f"({reason}) — discarding and recomputing.")
                try:
                    checkpoint_path.unlink()
                except Exception:
                    pass

            for k, v in checkpoint_meta.items():
                if k in ('code_timestamp',):
                    continue
                if k not in stored or stored[k] != v:
                    _discard(f"{k} drifted")
                    return None
            # The other direction. A pruning field is written only when it
            # differs from the default, so a default run's expected meta simply
            # omits it — and without this check that run would accept, and
            # resume from, an aggressively-pruned run's checkpoint, inheriting
            # its dropped configurations while reporting a full search.
            for k in _OPT_IN_META_KEYS:
                if k in stored and k not in checkpoint_meta:
                    _discard(f"{k} set in the stored checkpoint but not here")
                    return None
        return _view_order.resume(wrapper['payload'], _changed_views)

    def _cfg_key(cfg):
        """Hashable key for a config tuple (excludes model callable)."""
        # rep_set_name, alloc, bgt, imp, model_name, eval_name, rep_count
        return (cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[7], cfg[8])

    # A checkpoint includes pruning decisions across models. It must use the
    # same settings as the individual scores, even when two models share a name.
    _model_db_names = {name: _model_cache_name(name, model, task_type or 'regression')
                       for name, model in (models or {}).items()}
    if checkpoint_path is not None:
        checkpoint_meta = dict(checkpoint_meta or {})
        custom = tuple(sorted((key, value) for key, value in _model_db_names.items()
                              if key != value))
        if custom:
            checkpoint_meta['custom_models'] = custom
    ckpt = _load_checkpoint()

    # ── Durable cross-run reuse: per-dataset SQLite result store ──
    # Opened and read ONCE, here, because both stages below need it: the fold-0
    # pruning pass (which reads each stored row's fold-0 score instead of
    # re-fitting it) and the full evaluation further down.
    _rc = None
    _rc_rows = []              # every stored row for this identity
    _rc_key = None
    _rc_done = set()           # canonical config keys already in the DB
    _rc_new_rows = []          # freshly computed rows pending flush
    _rc_ranking_metric = metric_name
    _rc_cfg_const = result_db_config_const or {}

    def _rc_cfg_dict(rep_subset, alloc, bgt, imp, model_name, eval_name, step,
                     rep_count=None):
        # The full per-row config: the 7 swept fields + the invocation-constant
        # aug/candidate/greedy fields. cfg_key() reads it by column NAME.
        d = {'rep_subset': rep_subset, 'allocation_method': alloc, 'budget': bgt,
             'importance_method': imp, 'model': model_name,
             'internal_evaluator': eval_name, 'step_size': step,
             'rep_count': rep_count}
        d.update(_rc_cfg_const)
        return d

    if result_db_identity is not None and result_db_dataset is not None:
        from .result_cache import ResultCache as _ResultCache, cfg_key as _rc_key
        _rc = _ResultCache(result_db_dataset, cache_dir=result_db_cache_dir)
        _rc_rows = list(_rc.fetch_rows(result_db_identity))

    def _finish_store():
        """Keep earlier scores on an interrupted search and release the database."""
        if _rc is not None:
            try:
                if _rc_new_rows:
                    _rc.upsert_rows(_rc_new_rows)
                    _rc_new_rows.clear()
            finally:
                _rc.close()

    def _rc_key_for(cfg):
        # Refinement runs separately. Only reuse a score from the exact
        # configuration, including the step size and augmentation fraction.
        return _rc_key(_rc_cfg_dict(
            cfg[1], cfg[2], cfg[3], cfg[4],
            _model_db_names.get(cfg[5], cfg[5]), cfg[7], _DEFAULT_STEP_SIZE, cfg[8]))

    def _check_saved_views(row):
        if not _changed_views and not getattr(row.get('blueprint'), '_corrected_view_sets', None):
            return True
        n = int(row['rep_count']) if row.get('rep_count') else None
        name = row['rep_subset'].removeprefix(PRUNED_FOLD0_SUBSET)
        selected = _changed_views.get((name, row['internal_evaluator'], n))
        if row['rep_subset'] != name:
            # A single saved vote has no blueprint. Repeat the vote if needed.
            return not selected
        _view_order.check(row.get('blueprint'), selected, result_db_dataset)
        return True

    # ── Adaptive pruning (multi-stage): mid-flight + end-of-fold-0 ──
    pruned_strategies = set()
    dropped_pairs: Dict[Tuple[str, str], set] = {}  # (model, eval) -> {(alloc, imp)}

    # Resolve the global schedule once. Default = legacy single-stage behavior.
    _global_schedule = _normalize_pruning_schedule(
        adaptive_pruning=adaptive_pruning,
        adaptive_pruning_schedule=adaptive_pruning_schedule,
    )
    _prune_frac = _global_schedule['final_strategy_threshold']
    _strategy_top_n = _global_schedule['strategy_top_n']
    # Which folds every pruning decision in this run is allowed to see. The
    # search evaluates folds in order, so N folds of evidence IS folds 0..N-1;
    # there is no setting that votes on fold 1 without having run fold 0.
    _vote_fold_idx = list(range(min(int(_global_schedule.get('vote_folds', 1)),
                                    search_folds)))
    _axis_vote_rules = dict(_global_schedule.get('axis_vote_rules') or {})

    # Build per-model effective schedules. Models with no override use the
    # global schedule; overridden models (e.g. {'gp': {'checkpoints': [10,25]}})
    # have their schedule fields shallow-merged.
    _model_schedules: Dict[str, Dict[str, Any]] = {}
    for mname in models.keys():
        _model_schedules[mname] = _resolve_model_schedule(
            mname, _global_schedule, model_pruning_aggressiveness)

    # Union of all checkpoints across global + per-model schedules. The fold-0
    # loop fires the pruning step at each checkpoint; per-model filters inside
    # _compute_tail_prunes ensure each schedule only prunes its own models.
    _all_checkpoints = sorted(set(_global_schedule['checkpoints']) |
                              set(b for s in _model_schedules.values()
                                  for b in s['checkpoints']))
    # Per-checkpoint: which models is this checkpoint active for?
    _models_at_ckpt: Dict[int, set] = {b: set() for b in _all_checkpoints}
    for mname, s in _model_schedules.items():
        for b in s['checkpoints']:
            if s['tail_drop_per_checkpoint'] > 0:
                _models_at_ckpt.setdefault(b, set()).add(mname)
    _mid_flight_active = bool(_all_checkpoints) and any(
        _models_at_ckpt[b] for b in _all_checkpoints)

    # Adaptive pruning runs only when there are enough strategies AND folds > 1.
    # The legacy 'truthy adaptive_pruning' check is preserved via threshold > 0
    # OR mid-flight active.
    # More methods than get a point per group, or the prune can never drop one.
    # The allocation vote needs more methods than get a place, or it can never
    # delete one. That test used to gate the WHOLE pruning pass, so a search over
    # two allocation methods also skipped the mid-flight drop and every per-axis
    # vote — neither of which has anything to do with how long that list is.
    _alloc_vote_on = (_prune_frac > 0
                      and len(search_allocation) > _strategy_top_n)
    _axis_votes_on = bool(_axis_vote_rules)
    _pruning_enabled = (search_folds > 1
                        and (_alloc_vote_on or _axis_votes_on or _mid_flight_active))
    # Returned to the caller and stored on the SearchResult. When this is True
    # the candidate list all_results carries was filtered using fold 0's scores
    # — mid-flight at each checkpoint, and again by the end-of-fold-0 strategy
    # prune — so fold 0's own held-out score is measured over survivors fold 0
    # picked. A leave-one-fold-out re-score must drop fold 0's term; the single
    # representations never go through this cut, so keeping it makes the two
    # arms pay different taxes. Read by _shared.build_fold_reselection_input.

    required_pairs = {(cfg[5], cfg[3]) for cfg in configs} if handle_constants else set()
    undefined = {}

    def _selected(cfg):
        return _undefined_spearman.view_sets(_changed_views.get((cfg[1], cfg[7], cfg[8])))

    def _check_allocation_record(cfg, evidence):
        """Reject a resumed exclusion when the view selection or allocation has changed."""
        ev, count = cfg[7:9]
        for inner, stats in evidence['constant'].items():
            if 'allocation_views' not in stats:
                continue
            i = int(inner)
            scores = alloc_cache.get((i, ev, 'spearman'), {})
            defaults = alloc_cache.get((i, ev), {})
            names = dict.fromkeys(cfg[0])
            if fold_reps:
                names.update(dict.fromkeys(fold_reps.get(i, {})))
            chosen = sorted(_view_order.ranked(names, scores)[:count])
            recorded = {k: v for k, v in stats.items() if k != 'allocation_views'}
            if (chosen != stats['allocation_views']
                    or allocation_labels[i] != (stats['samples'], stats['distinct_labels'], True)
                    or any(k not in scores or not np.isnan(scores[k])
                           or k not in defaults or not np.isfinite(defaults[k])
                           or allocation_constants.get((i, ev, k), recorded) != recorded
                           for k in chosen)):
                raise ValueError(f'Changed allocation for undefined Spearman at {_cfg_key(cfg)} '
                                 f'on inner fold {i}')

    def _remember_constant(cfg, exc):
        # Keep diagnostics separate from scores, including on a restart.
        key = _cfg_key(cfg)
        evidence = dict(exc.evidence, views=_selected(cfg))
        _check_allocation_record(cfg, evidence)
        if _rc is not None:
            from .result_cache import CONFIG_COLS
            settings = dict(result_db_identity, **dict(zip(CONFIG_COLS, _rc_key_for(cfg))))
            _undefined_spearman.save(_rc.conn, settings, evidence)
        undefined[key] = evidence
        details = ', '.join(
            f"{i} ({stats['extra_features_tested']} augmentation features tested)"
            if 'extra_features_tested' in stats else
            f"{i} (cannot divide feature budget among {', '.join(stats['allocation_views'])})"
            if 'allocation_views' in stats else i
            for i, stats in evidence['constant'].items())
        print(f"  Undefined Spearman | {dataset_name} | {evidence['phase']} | "
              f"{key} | constant predictions on inner folds {details} | excluded from ranking",
              flush=True)

    if handle_constants and _rc is not None:
        from .result_cache import cfg_key
        try:
            requested = {_rc_key_for(c): c for c in configs}
            stored = {r['_cfg_key'] for r in _rc_rows}
            for key, evidence in _undefined_spearman.read(
                    _rc.conn, result_db_identity, inner_folds=len(_fold_splits_for_cache),
                    vote_folds=len(_vote_fold_idx)):
                k = cfg_key(key)
                if k not in requested:
                    continue
                cfg = requested[k]
                if (k in stored or _selected(cfg) != evidence['views']
                        or (not _pruning_enabled and evidence['phase'] == 'pruning')):
                    raise ValueError(f'Conflicting saved fit for undefined Spearman at {_cfg_key(cfg)}')
                _check_allocation_record(cfg, evidence)
                undefined[_cfg_key(cfg)] = evidence
        except Exception:
            _finish_store()
            raise

    early_undefined = {}
    if _pruning_enabled:
        _n_configs_before_pruning = total
        _verify_pruning = (handle_constants or bool(_changed_views) or
                           (bool(os.environ.get('KIRBY_PAPERS_RUN'))
                            and os.environ.get('KIRBY_STANDARD_PRUNED') == '1'))
        # Use the same test for saving eliminated scores and choosing the surviving fits.
        _AXIS_CFG_POS = {'allocation_method': 2, 'importance_method': 4,
                         'internal_evaluator': 7, 'rep_count': 8}

        def _survives_pruning(cfg):
            if cfg[2] in pruned_strategies:
                return False
            for _ax, _cut in pruned_by_axis.items():
                if cfg[_AXIS_CFG_POS[_ax]] in _cut:
                    return False
            grp = (cfg[5], cfg[7], cfg[8])
            if grp in dropped_pairs and (cfg[2], cfg[4]) in dropped_pairs[grp]:
                return False
            return True

        # Recompute pruning decisions from the saved scores in search order.
        # A completion marker alone cannot confirm the individual votes.
        if ckpt and ckpt.get('fold0_done') and not _verify_pruning:
            fold0_results_saved = ckpt['fold0_results']  # list of (cfg_key, result)
            pruned_strategies = ckpt.get('pruned_strategies', set())
            pruned_by_axis = {k: set(v) for k, v in
                              (ckpt.get('pruned_by_axis') or {}).items()}
            # Restore mid-flight pruning state (Phase 2). Lists from JSON-style
            # serialization are converted back to sets for fast membership.
            saved_drops = ckpt.get('dropped_pairs') or {}
            dropped_pairs = {tuple(k) if isinstance(k, list) else k:
                             set(tuple(p) for p in v)
                             for k, v in saved_drops.items()}
            if verbose:
                print(f"\n  Resumed from checkpoint: fold 0 complete "
                      f"({len(fold0_results_saved)} results, "
                      f"{len(pruned_strategies)} strategies pruned, "
                      f"{sum(len(v) for v in dropped_pairs.values())} mid-flight pairs dropped)")
        else:
            if verbose:
                print(f"\n  Adaptive pruning: evaluating fold 0 for {total} configs...")
                if _mid_flight_active:
                    print(f"    Schedule: global checkpoints={_global_schedule['checkpoints']} "
                          f"global tail_drop={_global_schedule['tail_drop_per_checkpoint']:.0%}")
                    overrides_active = [m for m, s in _model_schedules.items()
                                        if s != _global_schedule]
                    if overrides_active:
                        print(f"    Per-model overrides active for: {sorted(overrides_active)}")

            # Resume fold 0 from partial checkpoint
            fold0_done_keys = set()
            fold0_results = []
            if ckpt and 'fold0_results' in ckpt:
                fold0_results = ckpt['fold0_results']
                fold0_done_keys = {r[0] for r in fold0_results}
                if verbose:
                    print(f"    fold 0: RESUMED from checkpoint -- "
                          f"{len(fold0_done_keys)}/{total} already scored "
                          f"({checkpoint_path})")
                # Resume mid-flight drops too
                saved_drops = ckpt.get('dropped_pairs') or {}
                dropped_pairs = {tuple(k) if isinstance(k, list) else k:
                                 set(tuple(p) for p in v)
                                 for k, v in saved_drops.items()}
                if verbose:
                    print(f"    Resuming fold 0: {len(fold0_done_keys)}/{total} already done")

            # Seed fold 0 from the result database. Every stored row carries
            # its per-fold scores, so fold 0 of a config the database already
            # holds is on disk and does not need re-fitting. Without this the
            # fold-0 pass re-fits one fold of EVERY stored config on any run
            # whose model or budget list moved: those two lists are in the
            # checkpoint's validation key, so the checkpoint is discarded while
            # the rows themselves survive.
            if _rc_rows:
                _f0_by_key = {}
                _requested = {_rc_key_for(c) for c in configs}
                for _row in _rc_rows:
                    _fs = _row.get('fold_scores')
                    if not _fs:
                        continue
                    # The vote reads `score_mean`, which for a run over
                    # _vote_fold_idx is the mean of those folds — so seed it
                    # with the mean of the same folds, not fold 0 alone.
                    _vv = [_fs[i] for i in _vote_fold_idx if i < len(_fs)]
                    if (len(_vv) < len(_vote_fold_idx)
                            or any(x is None or not np.isfinite(x) for x in _vv)):
                        continue
                    _v = float(np.mean(_vv))
                    _k = _row['_cfg_key']
                    # A recipe pruned at fold 0 by an earlier run is stored under
                    # a marked rep_subset so it can never be read back as a
                    # finished result — it holds one fold. Un-mark it here: its
                    # fold-0 score is exactly what this vote needs, and reading
                    # it is what stops every later run re-fitting fold 0 for
                    # every recipe it has already rejected.
                    _early = str(_k[0]).startswith(PRUNED_FOLD0_SUBSET)
                    if _early:
                        _k = (str(_k[0])[len(PRUNED_FOLD0_SUBSET):],) + _k[1:]
                        _meta = _row.get('metrics') or {}
                        if (not isinstance(_meta, dict)
                                or _meta.get(_PRUNING_FOLDS) != list(range(len(_fs)))
                                or not all(x is not None and np.isfinite(x) for x in _fs)
                                or _row.get('score_mean') != float(np.mean(_fs))
                                or _row.get('score_std') != float(np.std(_fs))):
                            continue
                    try:
                        if (_k in _requested and (not _early or _k not in _f0_by_key)
                                and _check_saved_views(_row)):
                            _f0_by_key[_k] = dict(score_mean=_v, fold_scores=_vv)
                    except ValueError:
                        _finish_store()
                        raise
                _n_seed = 0
                for _cfg in configs:
                    _ck = _cfg_key(_cfg)
                    if _ck in fold0_done_keys:
                        continue
                    _f0 = _f0_by_key.get(_rc_key_for(_cfg))
                    if _f0 is None:
                        continue
                    fold0_results.append((_ck, _f0))
                    fold0_done_keys.add(_ck)
                    _n_seed += 1
                if _n_seed and verbose:
                    print(f"    fold 0: {_n_seed}/{total} read from the result "
                          f"database instead of re-fitted")

            # When mid-flight pruning is active, iterate configs by ascending
            # budget so we can fire the checkpoint pruning step after the LAST
            # config at each checkpoint budget completes. Order within the same
            # budget is preserved (model, evaluator, alloc, importance).
            if _mid_flight_active:
                _iter_configs = sorted(
                    configs,
                    key=lambda c: (c[3], c[5], c[7], c[2], c[4]))
            else:
                _iter_configs = configs

            # The pruning sorts are stable. On exact ties, appending all
            # database hits before fresh scores would let a restart change
            # which configurations survive. Replay the same traversal and
            # checkpoint decisions as a fresh Papers search, using each
            # stored score only where the fit would have been evaluated.
            _votes_to_replay = {}
            if _verify_pruning:
                # A duplicate or inconsistent vote needs another fit. The same
                # scores must produce the same cuts as an uninterrupted run.
                _duplicates = set()
                for _key, _result in fold0_results:
                    if _key in _votes_to_replay:
                        _duplicates.add(_key)
                    _votes_to_replay[_key] = _result
                for _key in _duplicates:
                    _votes_to_replay.pop(_key)
                fold0_results = []
                dropped_pairs = {}

            def _is_dropped(cfg):
                grp = (cfg[5], cfg[7], cfg[8])
                if grp not in dropped_pairs:
                    return False
                return (cfg[2], cfg[4]) in dropped_pairs[grp]

            n_iter = len(_iter_configs)
            _f0_failures = []
            _timed_votes = bool(checkpoint_path is not None and os.environ.get('KIRBY_PAPERS_RUN'))
            _last_vote_save = time.monotonic() if _timed_votes else None
            # Only count a saved score when it actually enters this pruning decision.
            _report_reuse = bool(verbose and _verify_pruning and fold0_done_keys
                                 and os.environ.get('KIRBY_PAPERS_RUN'))
            _reused_votes = 0
            for idx, cfg in enumerate(_iter_configs, 1):
                ck = _cfg_key(cfg)
                # A config already scored (resume) or already dropped is not
                # re-evaluated -- but the checkpoint-crossing test below MUST
                # still run for it. It used to sit after two `continue`s, so a
                # resumed run whose last config at a checkpoint budget was
                # already done never fired that checkpoint's tail prune, and
                # went on to evaluate a DIFFERENT set of configurations than the
                # same run uninterrupted.
                _skip = _is_dropped(cfg)
                if _verify_pruning:
                    _saved_vote = _votes_to_replay.pop(ck, None)
                    prior = undefined.get(ck)
                    if not _skip and prior and prior['phase'] == 'pruning':
                        if _saved_vote is not None:
                            _finish_store()
                            raise ValueError(f'Both a pruning score and undefined Spearman for {ck}')
                        early_undefined[ck] = prior
                        _skip = True
                    if not _skip and _saved_vote is None and prior:
                        # A later fold may have been constant after a complete pruning score.
                        values = prior['fold_scores'][:len(_vote_fold_idx)]
                        if len(values) == len(_vote_fold_idx) and None not in values:
                            _saved_vote = dict(score_mean=float(np.mean(values)), fold_scores=values)
                    if not _skip and _valid_pruning_score(_saved_vote, len(_vote_fold_idx)):
                        fold0_results.append((ck, _saved_vote))
                        _reused_votes += 1
                        _skip = True
                    if _report_reuse and (not _votes_to_replay or idx == n_iter):
                        print(f"    Pruning restart | {_reused_votes} scores reused")
                        _report_reuse = False
                elif ck in fold0_done_keys:
                    _skip = True
                if not _skip:
                    try:
                        result = _eval_cfg(cfg, fold_indices=_vote_fold_idx)
                        fold0_results.append((ck, result))
                    except _undefined_spearman.ConstantPredictions as exc:
                        if not handle_constants:
                            _finish_store()
                            raise
                        try:
                            _remember_constant(cfg, exc)
                        except Exception:
                            _finish_store()
                            raise
                        early_undefined[ck] = undefined[ck]
                    except Exception as _f0_err:
                        # Was `pass`. A config that raises on fold 0 contributes
                        # no score, so its allocation method loses a placement
                        # in the end-of-fold-0 vote below and can be pruned out
                        # of the whole run on the strength of a crash nobody
                        # saw. Always printed, never verbose-gated.
                        _f0_failures.append((ck, f'{type(_f0_err).__name__}: {_f0_err}'))
                        print(f"  !! fold-0 eval FAILED [{cfg[5]}/{cfg[2]}/"
                              f"{cfg[4]}/b={cfg[3]}/ev={cfg[7]}]: "
                              f"{type(_f0_err).__name__}: {_f0_err}")
                        if require_complete_search:
                            # A missing score would change the vote and every
                            # later checkpoint. Leave the last good one alone.
                            _finish_store()
                            raise

                # Mid-flight pruning: fires on transition out of a checkpoint budget.
                # Each per-model schedule with tail_drop>0 can fire at its OWN
                # checkpoints; the union is _all_checkpoints. _models_at_ckpt[b]
                # tells us which models to prune at budget b.
                if _mid_flight_active:
                    cur_b = cfg[3]
                    is_last = idx == n_iter
                    next_b = _iter_configs[idx][3] if not is_last else None
                    crossing = is_last or next_b != cur_b
                    if cur_b in _all_checkpoints and crossing:
                        active_models = _models_at_ckpt.get(cur_b, set())
                        if active_models:
                            # Group active models by their (tail_drop, min_configs)
                            # so we make one _compute_tail_prunes call per unique
                            # (frac, floor, model_subset).
                            from collections import defaultdict as _dd
                            buckets = _dd(set)
                            for mname in active_models:
                                s = _model_schedules[mname]
                                if cur_b not in s['checkpoints']:
                                    continue
                                bucket_key = (s['tail_drop_per_checkpoint'],
                                              s['min_configs_per_model'])
                                buckets[bucket_key].add(mname)
                            new_drops_total = {}
                            for (td, mc), mset in buckets.items():
                                drops = _compute_tail_prunes(
                                    fold0_results, cur_b, td, mc,
                                    lower_is_better, model_filter=mset)
                                for grp, pairs in drops.items():
                                    new_drops_total.setdefault(grp, set()).update(pairs)
                            for grp, pairs in new_drops_total.items():
                                dropped_pairs.setdefault(grp, set()).update(pairs)
                            if verbose and new_drops_total:
                                n_new = sum(len(v) for v in new_drops_total.values())
                                print(f"    checkpoint b={cur_b}: "
                                      f"pruned {n_new} (alloc, imp) pairs across "
                                      f"{len(new_drops_total)} (model, eval) groups "
                                      f"[active models: {sorted(active_models)}]")

                _vote_due = False
                if _timed_votes and not _skip:
                    # Each pruning checkpoint rewrites all the scores. As the job
                    # ends, save when the time left is shorter than the work
                    # since the last save, without rewriting after every fit.
                    elapsed = time.monotonic() - _last_vote_save
                    _vote_due = (elapsed >= _PAPERS_SAVE_SECONDS
                                 or _papers_final_save_window(within_seconds=elapsed))
                # A retry can traverse thousands of saved scores before the first new fit.
                if verbose and (_vote_due or (idx % 200 == 0 and not (_verify_pruning and _skip))):
                    print(f"    fold 0: {idx}/{total}")
                if idx % _CHECKPOINT_INTERVAL == 0 or _vote_due:
                    _save_checkpoint({
                        'fold0_done': False,
                        # Keep later scores across a second interruption.
                        'fold0_results': (fold0_results + list(_votes_to_replay.items())
                                          if _votes_to_replay else fold0_results),
                        # Keep tuple keys (pickle-safe, hashable). Load side
                        # accepts either tuple or list keys.
                        'dropped_pairs': {k: list(v)
                                          for k, v in dropped_pairs.items()},
                    })
                    if _timed_votes:
                        _last_vote_save = time.monotonic()

            if _f0_failures:
                print(f"  !! fold 0: {len(_f0_failures)} of {n_iter} configs "
                      f"raised and scored nothing. The allocation-method vote "
                      f"below counts only configs that scored, so a method "
                      f"whose configs crashed can be pruned for crashing.")

            # End-of-fold-0 strategy pruning (top-3 in <X% of groups).
            # Runs on whatever survives mid-flight pruning. Skipped if
            # _prune_frac == 0 (caller explicitly disabled strategy prune).
            from collections import defaultdict

            # NaN sorts as if it beat every real score, so a configuration that
            # failed could take a top place from one that scored. Sink it to the
            # worst possible value, the same sentinel _compute_tail_prunes uses.
            _f0_sentinel = (float('inf') if lower_is_better else float('-inf'))

            def _f0_score(e):
                sc = e[1]
                if sc is None or (isinstance(sc, float) and np.isnan(sc)):
                    return _f0_sentinel
                return sc

            if _alloc_vote_on:
                groups_f0 = defaultdict(list)
                for ck, result in fold0_results:
                    _, alloc, bgt, imp, model_name, eval_name, n_rep = ck
                    _grp = (model_name, eval_name, n_rep)
                    if _grp in dropped_pairs and \
                       (alloc, imp) in dropped_pairs[_grp]:
                        continue  # don't count tail-pruned configs
                    key = (imp, eval_name, model_name, bgt, n_rep)
                    groups_f0[key].append((alloc, result['score_mean']))

                n_groups_f0 = len(groups_f0)
                threshold = n_groups_f0 * _prune_frac

                place_counts = defaultdict(int)
                for key, entries in groups_f0.items():
                    ranked = sorted(entries, key=_f0_score,
                                    reverse=not lower_is_better)
                    for alloc, _ in ranked[:_strategy_top_n]:
                        place_counts[alloc] += 1

                pruned_strategies = {s for s in search_allocation
                                     if place_counts.get(s, 0) < threshold}

            # ── Per-axis votes ──
            # Same shape as the allocation vote above, for any OTHER axis the
            # schedule names. The group is every axis except the one being
            # pruned, so members compete only against each other for the same
            # model at the same budget — which is what stops a member that is
            # the best choice for rf at budget 25 being deleted for losing to a
            # dnn at budget 300.
            #
            # cfg_key = (rep_subset, alloc, budget, importance, model,
            #            evaluator, rep_count)
            _AXIS_CK_POS = {'allocation_method': 1, 'importance_method': 3,
                            'internal_evaluator': 5, 'rep_count': 6}
            pruned_by_axis: Dict[str, set] = {}
            for _ax, _rule in _axis_vote_rules.items():
                _pos = _AXIS_CK_POS.get(_ax)
                if _pos is None:
                    raise ValueError(
                        f"axis_vote_rules names {_ax!r}, which is not a prunable "
                        f"axis. Choose from {sorted(_AXIS_CK_POS)}.")
                _tn = max(1, int(_rule.get('top_n', 1)))
                _thr = float(_rule.get('threshold', 0.0))
                if _thr <= 0:
                    continue
                _groups = defaultdict(list)
                _members = set()
                for ck, result in fold0_results:
                    _tg = (ck[4], ck[5], ck[6])       # model, evaluator, rep_count
                    if _tg in dropped_pairs and (ck[1], ck[3]) in dropped_pairs[_tg]:
                        continue
                    _members.add(ck[_pos])
                    _groups[tuple(v for i, v in enumerate(ck) if i != _pos)].append(
                        (ck[_pos], result['score_mean']))
                if len(_members) <= _tn or not _groups:
                    continue
                _need = len(_groups) * _thr
                _pc = defaultdict(int)
                for _entries in _groups.values():
                    for _m, _ in sorted(_entries, key=_f0_score,
                                        reverse=not lower_is_better)[:_tn]:
                        _pc[_m] += 1
                _cut = {m for m in _members if _pc.get(m, 0) < _need}
                # Never delete every member of an axis.
                if len(_cut) >= len(_members):
                    _cut = set(sorted(_cut, key=str)[:len(_members) - 1])
                if _cut:
                    pruned_by_axis[_ax] = _cut
                    if verbose:
                        print(f"  Pruned {len(_cut)}/{len(_members)} on the {_ax} "
                              f"axis (top-{_tn} in <{_thr:.0%} of {len(_groups)} "
                              f"groups, folds {_vote_fold_idx}): "
                              f"{sorted(_cut, key=str)}")

            # Store every evaluated configuration removed by pruning. A
            # checkpoint can already have the mean but lack individual scores.
            # Never pass that mean off as a score from a single fold.
            if (_rc is not None and result_db_identity
                    and (pruned_strategies or pruned_by_axis or dropped_pairs)):
                _cfg_by_key = {_cfg_key(c): c for c in configs}
                _f0_by_ck = {k: r for k, r in fold0_results}
                _pruned_rows = []
                for _ck, _c in _cfg_by_key.items():
                    if _survives_pruning(_c):
                        continue
                    _r = _f0_by_ck.get(_ck)
                    if not _r:
                        continue
                    _s = _r.get('score_mean')
                    _scores = _r.get('fold_scores') or []
                    if (len(_scores) != len(_vote_fold_idx)
                            or not all(x is not None and np.isfinite(x) for x in _scores)
                            or _s != float(np.mean(_scores))):
                        continue
                    _pruned_rows.append(_result_to_db_row(
                        result_db_identity,
                        {'rep_subset': PRUNED_FOLD0_SUBSET + str(_c[1]),
                         'allocation_method': _c[2], 'budget': _c[3],
                         'importance_method': _c[4], 'model': _model_db_names[_c[5]],
                         'internal_evaluator': _c[7],
                         'rep_count': _c[8],
                         'step_size': _DEFAULT_STEP_SIZE,
                         'score_mean': float(_s), 'score_std': float(np.std(_scores)),
                         'fold_scores': list(_scores), 'metrics': {_PRUNING_FOLDS: _vote_fold_idx},
                         'n_features': None, 'blueprint': None},
                        _rc_ranking_metric, _rc_cfg_const, result_db_rep_pool))
                if _pruned_rows:
                    try:
                        _rc.upsert_rows(_pruned_rows)
                        if verbose:
                            print(f"    saved scores from folds {_vote_fold_idx} "
                                  f"for {len(_pruned_rows)} configurations removed by pruning")
                    except Exception as _e:
                        print(f"    Could not save pruning scores. {_e}")

            # Save completed fold 0 + pruning decisions
            _save_checkpoint({
                'fold0_done': True,
                **({'papers_ordered_votes': True} if _verify_pruning else {}),
                'fold0_results': fold0_results,
                'pruned_strategies': pruned_strategies,
                'pruned_by_axis': {k: list(v) for k, v in pruned_by_axis.items()},
                # Keep tuple keys (pickle-safe, hashable). Load side
                # accepts either tuple or list keys.
                'dropped_pairs': {k: list(v)
                                  for k, v in dropped_pairs.items()},
                'full_results': [],
                'full_done_keys': set(),
            })

        if pruned_strategies and verbose:
            print(f"  Pruned {len(pruned_strategies)}/{len(search_allocation)} strategies "
                  f"(top-{_strategy_top_n} in <{_prune_frac:.0%} of groups): "
                  f"{sorted(pruned_strategies)}")

        # ⛔ pruned_by_axis MUST be in this condition. It was not until
        # 2026-09-18, so whenever the only thing a run pruned was a per-axis
        # vote -- no allocation method dropped, no tail pair dropped -- the
        # rebuild never ran. The vote was computed, printed, and thrown away,
        # and the full grid was evaluated anyway.
        #
        # Seen in the wild: "Pruned 1/4 on the rep_count axis ... [2]" followed
        # by "Evaluating 10800 configs", the same 10800 the fold-0 pass had
        # just walked. Three of the calibrated schedule's four votes --
        # rep_count, importance_method, internal_evaluator -- are per-axis, so
        # on any run where the allocation prune and the checkpoint tail-drop
        # happened to cut nothing, the whole axis half of the 2026-09-16/17
        # calibration was a no-op.
        if pruned_strategies or dropped_pairs or pruned_by_axis or early_undefined:
            configs = [cfg for cfg in configs
                       if _cfg_key(cfg) not in early_undefined and _survives_pruning(cfg)]
            total = len(configs)
            if verbose:
                print(f"  Remaining: {total} configs")

        # What the pruning dropped, as a file beside the checkpoint
        # (<cache>/searches/<name>.pruning.json), so a run can report it per
        # dataset and fold without parsing logs (papers ledger, 2026-11-03).
        # The SearchResult only carries fold0_pruned, a yes/no.
        if checkpoint_path is not None:
            try:
                import json as _json
                from datetime import datetime as _dt
                _rec = {
                    'search': Path(checkpoint_path).name.replace('.ckpt.pkl', ''),
                    'written': _dt.now().isoformat(timespec='seconds'),
                    'vote_folds': list(_vote_fold_idx),
                    'configs_before': int(_n_configs_before_pruning),
                    'configs_after': int(total),
                    'allocation_methods_dropped': sorted(map(str, pruned_strategies)),
                    'dropped_by_axis': {k: sorted(map(str, v))
                                        for k, v in pruned_by_axis.items()},
                    'tail_pairs_dropped': int(sum(len(v) for v in dropped_pairs.values())),
                    'schedule': {k: v for k, v in _global_schedule.items()
                                 if isinstance(v, (int, float, str, list, dict))},
                }
                if _verify_pruning:
                    # Save the requested keys before reading completed results.
                    # A stale score can hide a missing score in the count.
                    _rec['survivors_sha256'] = _pruned_keys_sha256(_cfg_key(c) for c in configs)
                    _rec['early_scoring'] = _pruning_times(
                        fold0_results + list(early_undefined.items()), _model_db_names)
                    if early_undefined:
                        _rec['undefined_spearman'] = len(early_undefined)
                        _rec['undefined_sha256'] = _pruned_keys_sha256(early_undefined)
                _p = Path(checkpoint_path).with_name(
                    Path(checkpoint_path).name.replace('.ckpt.pkl', '.pruning.json'))
                _p.parent.mkdir(parents=True, exist_ok=True)
                if _verify_pruning:
                    _write_pruning_record(_p, _json.dumps(_rec, indent=1, default=str))
                else:
                    _p.write_text(_json.dumps(_rec, indent=1, default=str))
            except Exception as _e:
                if _verify_pruning:
                    raise RuntimeError(f'Could not save the requested Papers configurations. {_e}') from _e
                print(f"  could not write the pruning record: {_e}")

    # ── Full evaluation (all folds) ──
    # Resume from checkpoint if available
    results = []
    full_done_keys = set()
    # (config, what it raised) for every configuration that produced no result.
    # Summarised at the end of the search: a run that drops configurations must
    # say how many and why, or a table silently compares a different set of
    # recipes than the one that was asked for.
    _config_failures: List[Tuple[str, str]] = []

    # ── Durable cross-run reuse (store opened above) ──
    # The DB is the persistence layer. When active it SUPERSEDES the file
    # checkpoint's full-results resume (which would otherwise double-count): we
    # seed `results` from the DB instead. Only the per-config model fits are
    # skipped — the upfront per-fold importance/alloc caches are read from
    # disk when they are there, so the returned importance_cache/alloc_cache
    # are always populated.
    if _rc is not None:
        # This database can hold other budgets and augmentation settings.
        _asked = {_rc_key_for(c) for c in configs}
        _n_stored = 0
        _n_other = 0
        for _row in _rc_rows:
            _n_stored += 1
            _rk = _row['_cfg_key']
            if _rk not in _asked:
                _n_other += 1
                continue
            try:
                _check_saved_views(_row)
            except ValueError:
                _finish_store()
                raise
            # The store files rows under the search identity, which includes
            # whether the models were tuned (result_db identity 'tune'), so a
            # stored row has this search's tune setting. Stamped back on, so
            # top_hybrids never meets stored and computed rows of one search
            # with and without 'tune' (2026-10-06: n09 on herg_ki raised on
            # exactly that when two jobs shared a per-fold search).
            results.append(dict(_db_row_to_result(_row),
                                tune=bool(tune_per_fold)))
            _rc_done.add(_rk)
        if verbose and _n_stored:
            print(f"  ResultCache: {len(_rc_done)} stored configs reused; "
                  f"computing only the remainder of {total}"
                  + (f" ({_n_other} further stored rows are other "
                     f"configurations and are not reported here)"
                     if _n_other else ""))
    elif ckpt and 'full_results' in ckpt:
        # File-checkpoint resume only when the DB is NOT the store.
        results = ckpt['full_results']
        full_done_keys = ckpt.get('full_done_keys', set())
        if full_done_keys and verbose:
            print(f"  Resuming full eval: {len(full_done_keys)}/{total} already done")

    if verbose:
        print(f"\n  Evaluating {total} configs (all {search_folds} folds)...")

    # KIRBY_SEARCH_REVERSE=1 (set by the job scripts for every category that
    # starts after complexity): work through the configurations from the end.
    # A job that starts later on the same search then fits different
    # configurations from the one already running, and each picks up the
    # other's at every 25-configuration write, instead of the two fitting the
    # same configuration side by side. Which configurations are scored is
    # unchanged.
    _walk = (list(reversed(configs))
             if os.environ.get('KIRBY_SEARCH_REVERSE') == '1' else configs)
    _since_db_read = 0
    _timed_writes = bool(_rc is not None and os.environ.get('KIRBY_PAPERS_RUN'))
    _last_db_write = time.monotonic() if _timed_writes else None
    for idx, cfg in enumerate(_walk, 1):
        (_, rep_set_name, alloc, bgt, imp,
         model_name, _, eval_name, n_rep) = cfg
        ck = _cfg_key(cfg)
        if ck in full_done_keys or ck in undefined:
            continue
        if _rc is not None and _rc_key_for(cfg) in _rc_done:
            continue
        try:
            result = _eval_cfg(cfg)
            results.append(result)
            full_done_keys.add(ck)
            # Persist to the DB ONLY when the score is finite. A NaN score (a
            # metric undefined on some/all folds — not an exception) is treated
            # like a transient failure: not stored, so it RE-ATTEMPTS next run
            # rather than being frozen as a permanent skip (matches the old
            # path's refusal to cache empty searches: missing = recompute).
            # It is still in `results` for THIS run's aggregation.
            _sm = result.get('score_mean')
            if _rc is not None and _sm is not None and np.isfinite(_sm):
                # File the row under the model's cache name (bare name for a
                # registry estimator, name + settings fingerprint otherwise) so
                # two different estimators sharing one name cannot share a row.
                # _db_row_to_result strips it again on read.
                _row_result = dict(result)
                _row_result['model'] = _model_db_names.get(
                    result.get('model'), result.get('model'))
                _rc_new_rows.append(
                    _result_to_db_row(result_db_identity, _row_result,
                                      _rc_ranking_metric, _rc_cfg_const,
                                      result_db_rep_pool))
                _rc_done.add(_rc_key(_rc_cfg_dict(
                    cfg[1], cfg[2], cfg[3], cfg[4],
                    _model_db_names.get(cfg[5], cfg[5]), cfg[7],
                    result.get('step_size', _DEFAULT_STEP_SIZE), cfg[8])))
                _since_db_read += 1
                if (_since_db_read >= _DB_FLUSH_INTERVAL
                        or (_timed_writes and (time.monotonic() - _last_db_write >= _PAPERS_SAVE_SECONDS
                                               or _papers_final_save_window()))):
                    _rc.upsert_rows(_rc_new_rows)
                    _rc_new_rows.clear()
                    if _timed_writes:
                        _last_db_write = time.monotonic()
                if _since_db_read >= _DB_FLUSH_INTERVAL:
                    _since_db_read = 0
                    # After 25 new scores, skip any configurations completed by
                    # another job. Earlier timed saves need no additional reads.
                    try:
                        _n_new = 0
                        for _row in _rc.fetch_rows(result_db_identity):
                            _rk = _row['_cfg_key']
                            if _rk in _rc_done or _rk not in _asked:
                                continue
                            _check_saved_views(_row)
                            results.append(dict(_db_row_to_result(_row),
                                                tune=bool(tune_per_fold)))
                            _rc_done.add(_rk)
                            _n_new += 1
                        if _n_new and verbose:
                            print(f"  ResultCache: {_n_new} recipes stored by "
                                  f"another job since this one started; "
                                  f"skipping them")
                    except Exception as _e:
                        print(f"  ResultCache: could not re-read the store "
                              f"mid-run ({_e}); continuing without it")

            if verbose:
                print(
                    f"  [{idx}/{total}] {model_name}/{alloc}/{imp}/b={bgt}/ev={eval_name}: "
                    f"score={result['score_mean']:.4f}+/-{result['score_std']:.3f}, "
                    f"dim={result['n_features']}"
                )

        except _undefined_spearman.ConstantPredictions as exc:
            if not handle_constants:
                _finish_store()
                raise
            try:
                _remember_constant(cfg, exc)
            except Exception:
                _finish_store()
                raise
        except Exception as e:
            if require_complete_search:
                _finish_store()
                raise RuntimeError(
                    f'Incomplete search at {model_name}/{alloc}/{imp}/b={bgt}/ev={eval_name}: {e}'
                ) from e
            _reraise_if_environment(
                e, f"search configuration {model_name}/{alloc}/{imp}/b={bgt}")
            # Always printed, never verbose-gated. A configuration that raises
            # is DROPPED from the search — since 2026-09-10 that includes one
            # that lost a fold — so a quiet run would end with fewer
            # configurations than it started with and say nothing.
            print(
                f"  [{idx}/{total}] {model_name}/{alloc}/{imp}/b={bgt}/"
                f"ev={eval_name}: FAILED - {type(e).__name__}: {e}"
            )
            _config_failures.append(
                (f'{model_name}/{alloc}/{imp}/b={bgt}/ev={eval_name}',
                 f'{type(e).__name__}: {e}'))

        if idx % _CHECKPOINT_INTERVAL == 0 and _rc is None:
            _save_checkpoint({
                'fold0_done': True,
                'fold0_results': ckpt.get('fold0_results', []) if ckpt else [],
                'pruned_strategies': pruned_strategies,
                'full_results': results,
                'full_done_keys': full_done_keys,
            })

    # Final flush of any buffered rows + ALWAYS close the DB handle (a flush
    # failure must not leak the connection / -journal).
    _finish_store()

    if undefined:
        unranked = sum(_cfg_key(c) in undefined for c in configs)
        print(f"  Undefined Spearman | {dataset_name} | {len(early_undefined)} configurations "
              f"during pruning | {unranked} on all inner folds | {len(results)} ranked")
        missing = required_pairs - {(r['model'], r['budget']) for r in results}
        if missing:
            message = f'No complete score for required model and budget {sorted(missing)}'
            # A Reduced search can still test the other augmentation choices.
            # Require evidence for every configuration of each missing result.
            if not _pruning_enabled and all(
                    _cfg_key(c) in undefined for c in configs if (c[5], c[3]) in missing):
                raise _undefined_spearman.NoCompleteScore(message)
            raise ValueError(message)

    if failure_sink is not None:
        failure_sink.extend(_config_failures)
    if _config_failures:
        from collections import Counter as _Counter
        _by_kind = _Counter(why.split(':')[0] for _, why in _config_failures)
        print(f"  !! {len(_config_failures)} of {total} configurations "
              f"produced no result and are absent from every table below "
              f"({', '.join(f'{k} x{n}' for k, n in _by_kind.most_common())}). "
              f"First: {_config_failures[0][0]} — {_config_failures[0][1]}")

    if verbose and selection_dedup:
        dedup_hits = selection_dedup.get('_hits', 0)
        dedup_entries = len(selection_dedup) - 1
        if dedup_hits > 0:
            print(f"  Feature selection dedup: {dedup_hits} fold evaluations skipped "
                  f"({dedup_entries} unique selections cached)")

    return results, importance_cache, alloc_cache, bool(_pruning_enabled)


# =============================================================================
# TWO-PHASE REFINEMENT
# =============================================================================

# Allocation methods where step_size has an effect (greedy-based methods)
_STEP_SIZE_SENSITIVE = {'greedy', 'dominant_greedy'}



def _run_refinement_phase(
    phase1_results: List[dict],
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    groups: Optional[np.ndarray],
    models: Dict[str, Any],
    metric_fn: Callable,
    n_folds: int,
    seed: int = 42,
    top_n: int = 5,
    step_sizes: Optional[List[int]] = None,
    verbose: bool = True,
    augmentations: Optional[Dict[str, np.ndarray]] = None,
    augmentation_strategy: str = 'uncapped',
    augmentation_threshold: Optional[float] = None,
    augmentation_budget: int = 20,
    aug_per_source_budget: Optional[int] = None,
    # Names in `augmentations` that go into every hybrid whole, outside the
    # budget, with no test (Adelaide 2026-11-05). Part of every cache key and
    # of the Blueprint.
    forced_augmentations: Optional[List[str]] = None,
    candidate_ranking: str = 'residual_correlation',
    lower_is_better: bool = False,
    # None means "same as lower_is_better"; find_best_hybrid passes the
    # dataset metric's own direction so the baselines are ranked on their own
    # scale under a blend. Added 2026-09-10 (metric-direction audit).
    baselines_lower_is_better: Optional[bool] = None,
    fold_reps: Optional[Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = None,
    precomputed_folds: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    cv_splitter=None,
    metric_name: Optional[str] = None,
    task_type: Optional[str] = None,
    objective=None,
    train_labels: Optional[np.ndarray] = None,
    score_on_noisy_labels: bool = False,
    row_index: Optional[np.ndarray] = None,
    structural_pairs: Optional[dict] = None,
    # The kind of input, threaded from _find_best_hybrid_inner. 'vector' is
    # what every existing caller gets, and the whole 2-D path ignores it.
    input_kind: str = INPUT_KIND_VECTOR,
    tabular_transformation: bool = False,
    # How many periods the label horizon reaches over, for the walk-forward
    # folds of per-time-step input. 0 drops no training period.
    label_horizon: Optional[int] = None,
    # The per-fold scaling and missing-value fill of a grid view.
    prep_factory=None,
) -> List[dict]:
    """Phase 2: re-evaluate top configs from Phase 1 with alternative step_sizes.

    Filters to greedy-based allocations only (step_size irrelevant for
    performance_weighted/fixed). Deduplicates by (model, alloc, budget, importance)
    before picking top N.

    Returns list of result dicts (same shape as _run_search output).
    """
    from kirby.hybrid import NAMED_ALLOCATIONS

    if step_sizes is None:
        step_sizes = [1, 2, 5, 10, 25]

    # Resolve named allocations to find which are step-size sensitive
    def _is_step_sensitive(alloc_name):
        base = alloc_name
        if alloc_name in NAMED_ALLOCATIONS:
            base = NAMED_ALLOCATIONS[alloc_name][0]
        return base in _STEP_SIZE_SENSITIVE

    # Filter to step-size sensitive configs
    sensitive = [r for r in phase1_results if _is_step_sensitive(r['allocation_method'])]
    if not sensitive:
        if verbose:
            print("  Refinement: no step-size-sensitive allocations to refine.")
        return []

    # Sort by best score first, deduplicate by (model, alloc, budget, importance).
    # Normalize importance for insensitive allocations to avoid duplicate entries.
    sensitive.sort(
        key=lambda r: _score_to_comparable(r['score_mean'], lower_is_better),
        reverse=True)
    seen = set()
    unique = []
    for r in sensitive:
        dedup_imp = r['importance_method']
        key = (r['model'], r['allocation_method'], r['budget'], dedup_imp)
        if key not in seen:
            seen.add(key)
            unique.append(r)
            if len(unique) >= top_n:
                break

    # Phase 1's step size, which is _DEFAULT_STEP_SIZE = 5 (line 5252) and the
    # default of _evaluate_hybrid_config. This name held the literal 10, so the
    # count of refinement evaluations printed below was wrong whenever 5 and 10
    # were both in step_sizes, and the "already evaluated in phase 1" test fell
    # back to the wrong step for any result dict missing 'step_size'.
    # Fixed 2026-09-10 (metric-direction audit).
    phase1_step = _DEFAULT_STEP_SIZE

    # Evaluate each top config with alternative step_sizes
    refinement_results = []
    total = len(unique) * len([s for s in step_sizes if s != phase1_step])

    if verbose:
        print(f"\nRefinement phase: {len(unique)} configs x "
              f"{len(step_sizes) - (1 if phase1_step in step_sizes else 0)} step_sizes "
              f"= {total} evaluations")

    idx = 0
    _refine_failures: List[Tuple[str, str]] = []
    for r in unique:
        model_name = r['model']
        model = models[model_name]
        for ss in step_sizes:
            if ss == r.get('step_size', phase1_step):
                continue  # Already evaluated in phase 1
            idx += 1
            try:
                result = _evaluate_hybrid_config(
                    base_reps=base_reps,
                    labels=labels,
                    allocation_method=r['allocation_method'],
                    budget=r['budget'],
                    importance_method=r['importance_method'],
                    model=model,
                    model_name=model_name,
                    internal_evaluator=r.get('internal_evaluator', 'match'),
                    groups=groups,
                    n_folds=n_folds,
                    metric_fn=metric_fn,
                    metric_name=metric_name,
                    seed=seed,
                    step_size=ss,
                    augmentations=augmentations,
                    augmentation_strategy=augmentation_strategy,
                    augmentation_threshold=augmentation_threshold,
                    augmentation_budget=augmentation_budget,
                    aug_per_source_budget=aug_per_source_budget,
                    forced_augmentations=forced_augmentations,
                    candidate_ranking=candidate_ranking,
                    lower_is_better=lower_is_better,
                    baselines_lower_is_better=baselines_lower_is_better,
                    fold_reps=fold_reps,
                    precomputed_folds=precomputed_folds,
                    cv_splitter=cv_splitter,
                    # Phase 1 passes all of these. Without them a classification
                    # dataset gets GroupKFold here against phase 1's
                    # StratifiedGroupKFold, and the two phases' rows are then
                    # ranked together as if they came from the same folds.
                    task_type=task_type,
                    **({'objective': objective} if objective is not None else {}),
                    **({'train_labels': train_labels}
                       if train_labels is not None else {}),
                    score_on_noisy_labels=score_on_noisy_labels,
                    **({'row_index': row_index} if row_index is not None else {}),
                    **({'structural_pairs': structural_pairs}
                       if structural_pairs is not None else {}),
                    input_kind=input_kind,
                    tabular_transformation=tabular_transformation,
                    label_horizon=label_horizon,
                    prep_factory=prep_factory,
                )
                result['refinement_phase'] = True
                refinement_results.append(result)

                if verbose:
                    print(
                        f"  [refine {idx}/{total}] {model_name}/"
                        f"{r['allocation_method']}/b={r['budget']}/step={ss}: "
                        f"score={result['score_mean']:.4f}+/-{result['score_std']:.3f}"
                    )
            except Exception as e:
                _reraise_if_environment(
                    e, f"refine {model_name}/{r['allocation_method']}")
                # Always printed, never verbose-gated — the same rule the main
                # loop and the fold-0 pass follow. A configuration that raises
                # is DROPPED, and since 2026-09-10 that includes one that lost
                # a fold, so a quiet run would refine fewer configurations than
                # it listed and say nothing.
                print(
                    f"  [refine {idx}/{total}] {model_name}/"
                    f"{r['allocation_method']}/b={r['budget']}/step={ss}: "
                    f"FAILED - {type(e).__name__}: {e}"
                )
                _refine_failures.append(
                    (f"{model_name}/{r['allocation_method']}/b={r['budget']}/"
                     f"step={ss}", f'{type(e).__name__}: {e}'))

    if _refine_failures:
        print(f"  !! refinement: {len(_refine_failures)} of {total} "
              f"evaluations produced no result and are absent from the "
              f"refinement table. First: {_refine_failures[0][0]} — "
              f"{_refine_failures[0][1]}")

    return refinement_results


# =============================================================================
# RESULT AGGREGATION
# =============================================================================

def _aggregate_results(
    results: List[dict],
    baselines: Dict[str, Dict[str, float]],
    lower_is_better: bool,
    dimension_tiers: List[int],
) -> dict:
    """Aggregate results into best_by_model, best_by_dimension, performance_matrix."""
    if not results:
        return {
            'best_by_model': {},
            'best_by_dimension': {},
            'best_by_budget': {},
            'best_by_model_budget': {},
            'performance_matrix': {},
        }

    def _key(r):
        return _score_to_comparable(r['score_mean'], lower_is_better)

    # EVERY configuration scoring NaN is a broken run, not a close contest.
    # max() over an all-NaN list returns the first element, so the search
    # reported a "best" recipe picked by nothing at all and every number
    # downstream was arithmetic on an arbitrary choice.
    # How it happens under a geometry objective: MCS fidelity is NaN when fewer
    # than 10 sampled pairs have BOTH molecules inside the fold being scored, so
    # too few pairs for the fold size silently voids every score. Found
    # 2026-08-27 running a similarity/struct_fid blend on 400 pairs, where an
    # inner validation fold holds about 10.
    _finite = [r for r in results
               if r.get('score_mean') is not None
               and np.isfinite(r['score_mean'])]
    if not _finite:
        raise RuntimeError(
            f"find_best_hybrid: all {len(results)} configurations scored NaN, "
            "so the winner would be whichever one came first. Refusing to "
            "report it. Under a geometry objective the usual cause is too few "
            "MCS pairs for the fold size: structural fidelity needs at least "
            "10 pairs with BOTH molecules inside the scored fold, and a fold "
            "holds roughly n_pairs * (fold_fraction ** 2) of them. Raise "
            "n_pairs, or check that structural_pairs and row_index index the "
            "same row order.")

    # From here on EVERY winner is picked out of `_finite`, never out of
    # `results`. A NaN score compares False against everything, so a NaN sitting
    # first in a list wins max() outright and nothing after it can displace it.
    # The all-NaN case above is a crash; a PARTLY-NaN list used to hand back a
    # winner chosen by list order, which is the same defect one config at a
    # time. `results` is still what gets stored and returned — only the argmax
    # is restricted.
    if len(_finite) < len(results):
        _lost = sorted(set(r['model'] for r in results)
                       - set(r['model'] for r in _finite))
        print(f"  !! {len(results) - len(_finite)} of {len(results)} "
              f"configurations scored NaN and cannot win anything."
              + (f" No configuration scored for {_lost}, so "
                 f"{'they are' if len(_lost) > 1 else 'it is'} absent from "
                 f"every table below." if _lost else ""))

    # Best by model
    model_names = sorted(set(r['model'] for r in _finite))
    best_by_model = {}
    for mname in model_names:
        model_results = [r for r in _finite if r['model'] == mname]
        if model_results:
            best_by_model[mname] = max(model_results, key=_key)

    # Best by dimension tier
    best_by_dimension = {}
    for tier in dimension_tiers:
        eligible = [r for r in _finite if r['n_features'] <= tier]
        if eligible:
            best_by_dimension[tier] = max(eligible, key=_key)

    # Best by budget
    budget_values = sorted(set(r['budget'] for r in _finite))
    best_by_budget = {}
    for bgt in budget_values:
        budget_results = [r for r in _finite if r['budget'] == bgt]
        if budget_results:
            best_by_budget[bgt] = max(budget_results, key=_key)

    # Best by (model, budget) — primary selection unit.
    # For each downstream model, find the best feature config per budget.
    # Avoids selection overfitting by not picking across models.
    best_by_model_budget = {}
    for mname in model_names:
        best_by_model_budget[mname] = {}
        for bgt in budget_values:
            eligible = [r for r in _finite
                        if r['model'] == mname and r['budget'] == bgt]
            if eligible:
                best_by_model_budget[mname][bgt] = max(eligible, key=_key)

    # Performance matrix: model x dimension
    performance_matrix = {}
    for mname in model_names:
        performance_matrix[mname] = {}
        for tier in dimension_tiers:
            eligible = [
                r for r in _finite
                if r['model'] == mname and r['n_features'] <= tier
            ]
            if eligible:
                best = max(eligible, key=_key)
                performance_matrix[mname][str(tier)] = round(best['score_mean'], 4)

    return {
        'best_by_model': best_by_model,
        'best_by_dimension': best_by_dimension,
        'best_by_budget': best_by_budget,
        'best_by_model_budget': best_by_model_budget,
        'performance_matrix': performance_matrix,
    }


# =============================================================================
# FITTED RESULT
# =============================================================================

def _compute_fitted_result(
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    blueprint: Blueprint,
    weight_method: Optional[str] = 'lightgbm_gain',
    augmentations: Optional[Dict[str, np.ndarray]] = None,
    augmentation_strategy: str = 'uncapped',
    augmentation_threshold: Optional[float] = None,
    augmentation_budget: int = 20,
    aug_per_source_budget: Optional[int] = None,
    # Names in `augmentations` that go into every hybrid whole, outside the
    # budget, with no test (Adelaide 2026-11-05). Part of every cache key and
    # of the Blueprint.
    forced_augmentations: Optional[List[str]] = None,
    candidate_ranking: str = 'residual_correlation',
    finetuned_embeddings: Optional[Dict[str, np.ndarray]] = None,
    lower_is_better: bool = False,
    objective: str = OBJECTIVE_PREDICTIVE,
    is_clf: bool = False,
    groups: Optional[np.ndarray] = None,
    # The downstream estimator INSTANCE this recipe was searched for, and the
    # dataset's own metric. Both were missing until 2026-09-03, so the full-data
    # refit took _evaluate_allocation's OTHER branch: it scored allocations with
    # the internal evaluator on r2/accuracy instead of the real model on the
    # real metric, and internal_evaluator='match' (the Blueprint default)
    # resolved to lightgbm whatever the search had matched it to. The published
    # feature list was therefore a different recipe from the one that won.
    model=None,
    metric_fn: Optional[Callable] = None,
    # The kind of input, threaded from _find_best_hybrid_inner. 'vector' is
    # what every existing caller gets, and the whole 2-D path ignores it.
    input_kind: str = INPUT_KIND_VECTOR,
    # How many periods the label horizon reaches over, and the dataset's name.
    # create_hybrid needs both to carve its internal holdout walk-forward for
    # per-time-step input: the horizon is the gap, and the name goes into the
    # error message. 0 drops no training period, which is what every vector
    # caller gets.
    label_horizon: Optional[int] = None,
    dataset_name: Optional[str] = None,
) -> FittedResult:
    """Fit on full data and return concrete feature indices + optional weights.

    In similarity mode (objective='similarity') the allocation is rebuilt
    with the SAC objective so the fitted feature composition matches what the
    search actually selected (otherwise the full-data refit would silently fall
    back to predictive allocation).

    `groups` feeds create_hybrid's INTERNAL train/validation split, matching
    what _run_search already does per fold (groups=fold_groups). Without it
    that split falls back to np.random.RandomState(42).permutation — a random
    20% carve. Scope of the effect: every recipe. The split drives the greedy /
    dominant_greedy allocators, every augmentation strategy other than 'none',
    the per-representation scores that set the budget split, and the feature
    importance those splits then spend — all four are measured on the training
    part of this carve since 2026-09-04. Caveat: create_hybrid only takes the
    group-aware branch when the array holds >= 2 distinct groups; otherwise it
    silently uses the random fallback."""
    from kirby.hybrid import create_hybrid, compute_feature_importance

    # Use only the reps in the blueprint (frozen + factory)
    reps_to_use = {k: v for k, v in base_reps.items() if k in blueprint.reps}
    if finetuned_embeddings:
        for k, v in finetuned_embeddings.items():
            if k in blueprint.reps:
                reps_to_use[k] = v

    _, feature_info = create_hybrid(
        reps_to_use, labels,
        allocation_method=blueprint.allocation_method,
        budget=blueprint.budget,
        step_size=blueprint.step_size,
        importance_method=blueprint.importance_method,
        internal_evaluator=blueprint.internal_evaluator,
        augmentations=augmentations,
        augmentation_strategy=augmentation_strategy,
        augmentation_threshold=augmentation_threshold,
        augmentation_budget=augmentation_budget,
        aug_per_source_budget=aug_per_source_budget,
        forced_augmentations=forced_augmentations,
        candidate_ranking=candidate_ranking,
        lower_is_better=lower_is_better,
        objective=objective,
        is_clf=is_clf,
        groups=groups,
        model=model,
        metric_fn=metric_fn,
        # Per-time-step input carves the internal holdout walk-forward, with
        # the label horizon as the gap, instead of taking the first fold of
        # GroupKFold over the periods (which holds out the EARLIER periods).
        input_kind=input_kind,
        label_horizon=label_horizon,
        dataset_name=dataset_name,
    )

    selected_indices = {}
    total_features = 0
    for rep_name, info in feature_info.items():
        if not isinstance(info, dict) or 'selected_indices' not in info:
            continue
        selected_indices[rep_name] = info['selected_indices']
        total_features += len(info['selected_indices'])

    feature_weights = None
    if weight_method is not None:
        try:
            importance = compute_feature_importance(
                reps_to_use, labels, method=weight_method, is_clf=is_clf
            )
            feature_weights = {}
            for rep_name, indices in selected_indices.items():
                if rep_name in importance:
                    feature_weights[rep_name] = importance[rep_name][indices]
        except Exception:
            pass

    # Preserve augmentation info if present
    aug_info = feature_info.get('augmentation_info')

    return FittedResult(
        blueprint=blueprint,
        selected_indices=selected_indices,
        feature_weights=feature_weights,
        n_features=total_features,
        augmentation_info=aug_info,
    )


def find_best_single_rep_augmented(
    primary_rep: str,
    primary_features: np.ndarray,
    augmentation_pool: Dict[str, np.ndarray],
    labels: np.ndarray,
    groups: Optional[np.ndarray] = None,
    **kwargs,
) -> 'SearchResult':
    """Find the best augmented version of a single representation.

    Wraps find_best_hybrid for the single-rep augmentation pattern:
    one primary rep gets 100% of the budget, and all other reps are
    tested as augmentations (their best features added if they help).

    Args:
        primary_rep: Name of the primary representation.
        primary_features: Feature matrix for the primary rep (n_samples, n_features).
        augmentation_pool: Dict of {rep_name: features} to test as augmentations.
            The primary rep is automatically excluded if present.
        labels: Target values.
        groups: Group labels for CV.
        **kwargs: Passed to find_best_hybrid. Defaults:
            budgets=[primary_features.shape[-1]] (use full base dimension),
            augmentation_strategy='uncapped'.

    Returns:
        SearchResult from find_best_hybrid.
    """
    base_reps = {primary_rep: primary_features}
    augmentations = {k: v for k, v in augmentation_pool.items() if k != primary_rep}

    kwargs.setdefault('budgets', [primary_features.shape[-1]])
    kwargs.setdefault('augmentation_strategy', 'uncapped')

    return find_best_hybrid(
        base_reps=base_reps,
        labels=labels,
        groups=groups,
        augmentations=augmentations,
        **kwargs,
    )


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def find_best_hybrid(
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    groups: Optional[np.ndarray] = None,
    **kwargs,
) -> 'SearchResult':
    """Search entry point. See `_find_best_hybrid_inner` for the full contract.

    This wrapper exists for ONE reason: `cache_dir` used to reroot only the
    search pickle and the result database, while per-representation baselines,
    fold splits, per-fold hybrid evaluations and fine-tuned embeddings kept
    reading the default cache root. A run pointed at a second cache therefore
    read half its inputs from the first one. Every cache path resolves through
    _cache_base(), so pointing that at cache_dir for the duration of the call
    reroots all of them at once.
    """
    from kirby.hybrid import batch_mode_enabled
    with _cache_root_override(kwargs.get('cache_dir')), \
            batch_mode_enabled(kwargs.get('batch_mode', False)):
        result = _find_best_hybrid_inner(base_reps, labels, groups, **kwargs)
        if kwargs.get('match_unaugmented_models'):
            expected = set(kwargs['models'])
            actual = set(result.best_by_model)
            if expected != actual:
                raise ValueError(f"{kwargs.get('dataset_name')} {kwargs.get('augmentation_strategy')} "
                                 f"expected scores for {sorted(expected)}, found {sorted(actual)}")
        return result


def _find_best_hybrid_inner(
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    groups: Optional[np.ndarray] = None,
    *,
    # THE BUDGET IS A MAXIMUM, NOT A TARGET — see the block of the same name in
    # kirby/hybrid.py. Each entry is the most features a hybrid built for this
    # (dataset, model, budget) cell may use; a hybrid that scores better on
    # fewer is the better answer and comes back narrower. `best_by_model` takes
    # the argmax across every budget, so a lower budget winning is a result the
    # grid expresses rather than a shortfall.
    budgets: Optional[List[int]] = None,
    models: Optional[Any] = None,
    # REQUIRED, 2026-09-10 (FRAMEWORK_FINALIZATION.md 4). It used to default to
    # 'r2', so a caller who forgot it ran an RMSE dataset -- or a set of class
    # codes -- under r2 and cached the result under a metric nobody asked for.
    # src/ does NOT look the dataset up to fill this in: the registry is the
    # experiment layer's job (tests/experiments/_shared._resolve_dataset_metric).
    # Declared with a default and then refused below, the same shape task_type
    # already had.
    metric: Union[str, Callable, Tuple[Callable, bool], None] = None,
    task_type: str = '',
    allocation_methods: Optional[List[str]] = None,
    importance_methods: Optional[List[str]] = None,
    internal_evaluators: Optional[List[str]] = None,
    # How many base representations each configuration may use, as a list —
    # a searched axis. None inside the list means the whole pool. Passing None
    # for the whole parameter takes DEFAULT_REP_COUNTS, or FAST_REP_COUNTS
    # under speed='fast'. In the search cache key via the search meta.
    rep_counts: Optional[List[Optional[int]]] = None,
    # 'full' (the default) or 'fast'. Picks the DEFAULT allocation, importance
    # and evaluator lists and the downstream model list; any list passed
    # explicitly wins over it (that is the 'custom' case). It needs no cache
    # key of its own -- the lists it selects are already in the search meta.
    #
    # This parameter was missing while the body below read `speed`, so every
    # call raised NameError at the `speed not in ('fast', 'full')` check
    # before any search work. Introduced 59341e2 (2026-09-08), fixed the
    # same day; the 'fast' lists themselves are older (FAST_ALLOCATION_METHODS
    # and its neighbours).
    speed: str = 'full',
    # Batch mode, owner's decision 2026-10-29. One switch for anything that
    # must be done in pieces on a dataset with hundreds of thousands of rows;
    # see BATCH_MODE in kirby/hybrid.py for what it switches today (treeshap
    # scores SHAP on a sample of BATCH_MODE_SHAP_ROWS rows). Goes into the
    # search meta only when on, so every existing cache file still matches.
    batch_mode: bool = False,
    # Objective: 'predictive' (downstream model performance, the default) or
    # 'similarity' (held-out activity read-across — finds a DIFFERENT hybrid
    # whose geometry makes near neighbours share properties). In sim mode no
    # downstream model is fit; scoring is read-across on the held-out fold.
    objective: str = OBJECTIVE_PREDICTIVE,
    # Whole-dataset row number of each row of base_reps, in order, plus the
    # cached MCS pairs {'I','J','mcs'} whose I/J are whole-dataset row
    # numbers. Supply both to record MCS structural fidelity per fold
    # ('struct_fidelity' in each result's metrics). Neither changes which
    # configuration wins. Under nested CV, nested_cv_evaluate fills
    # row_index with the outer-training row numbers automatically.
    row_index: Optional[np.ndarray] = None,
    structural_pairs: Optional[dict] = None,
    n_folds: Optional[int] = None,
    test_rep_subsets: bool = False,
    return_fitted: bool = False,
    weight_method: Optional[str] = None,
    dimension_tiers: Optional[List[int]] = None,
    augmentations: Optional[Dict[str, np.ndarray]] = None,
    augmentation_strategy: str = 'uncapped',
    augmentation_threshold: Optional[float] = None,
    augmentation_budget: int = 20,
    aug_per_source_budget: Optional[int] = None,
    # Names in `augmentations` that go into every hybrid whole, outside the
    # budget, with no test (Adelaide 2026-11-05). Part of every cache key and
    # of the Blueprint.
    forced_augmentations: Optional[List[str]] = None,
    candidate_ranking: str = 'residual_correlation',
    two_phase: bool = False,
    refinement_top_n: int = 5,
    refinement_step_sizes: Optional[List[int]] = None,
    rep_factories: Optional[Dict[str, Callable]] = None,
    secondary_metrics: Optional[List[str]] = None,
    cv_splitter=None,
    seed: int = 42,
    verbose: bool = True,
    cache: bool = False,
    cache_dir: Optional[str] = None,
    greedy_tolerance: float = 0.0,
    augmentation_margin: float = 0.0,
    augmentation_fraction: Optional[float] = None,
    # OFF BY DEFAULT since 2026-09-13, owner's decision. The precompute does not
    # prune; an experiment that wants it passes it explicitly. It was on, and
    # f15's own analysis prints UNSAFE on abagym_EGFR -- the shipped rule loses
    # 13 of the 24 model-by-budget winning allocation methods there. It can only
    # bite when more allocation methods are searched than `strategy_top_n` (3),
    # so it was a no-op on a fast search of three methods and live on a full
    # search of five.
    adaptive_pruning: Union[bool, float] = False,
    adaptive_pruning_schedule: Optional[Dict[str, Any]] = None,
    model_pruning_aggressiveness: Optional[Dict[str, Dict[str, Any]]] = None,
    dataset_name: Optional[str] = None,
    tier: Optional[str] = None,
    # Caller-supplied identifiers for objects that can't be hashed. Required
    # when cache=True AND the corresponding object is non-None.
    cv_splitter_id: Optional[str] = None,
    rep_factories_id: Optional[str] = None,
    condition_suffix: Optional[str] = None,
    # Namespaces every CACHE PATH (search pickle, per-rep baselines, folds,
    # hybrid-eval dedup, fine-tuned embeddings, result DB) WITHOUT touching
    # `dataset_name`, which stays the true registry name so the per-dataset
    # budget and model-skip policies still resolve.
    #
    # Required by nested_cv_evaluate: each outer fold searches a DIFFERENT
    # training subset under the same dataset name. The metas are content-checked
    # (labels_hash / rep_hashes), so a wrong result can never be served — but
    # without a namespace all outer folds map to the SAME filenames and evict
    # each other, so nothing is ever reused.
    #
    # Do NOT namespace by mangling dataset_name instead: that silently bypasses
    # _apply_budget_policy / _applied_skips, changing the budget list and model
    # set for the run.
    cache_namespace: Optional[str] = None,
    # Hyperparameter tuning. When True, tune_models() runs on the data THIS call
    # was handed, and the tuned estimators are used for the search.
    #
    # This is the ONLY sanctioned way to tune. Under nested_cv_evaluate the data
    # handed here is outer-train only, so tuning never sees the outer test fold.
    # The old pattern — tune once on the full dataset in a CLI driver, then pass
    # models=<tuned> — chose hyperparameters using the folds it then reported.
    #
    # `tune` is part of the cache key: a tuned and an untuned run are different
    # searches and must not share a cache file.
    #
    # DEFAULT IS None, NOT False, since 2026-09-16, so that "the caller said
    # nothing" can be told apart from "the caller said no". None takes the
    # KIRBY_TUNE environment variable; an explicit True or False always wins.
    # See _resolve_tune for why the switch is global.
    tune: Optional[bool] = None,
    tune_n_iter: int = 20,
    # Let a tuned n_neighbors survive to the fit. OFF by default, and OFF is
    # exactly the old behaviour: k = min(5, sqrt(N_train)), i.e. 5 for any
    # training fold of 25 rows or more.
    #
    # Four scorers here and one in hybrid.py used to overwrite n_neighbors
    # AFTER the model was built, so tune=True moved `weights` and nothing
    # else. With this on, find_best_hybrid stamps the tuned KNN and every
    # scorer keeps its k. Needs tune=True to do anything — on its own there is
    # no tuned value to keep.
    #
    # In the cache key: a run that keeps its tuned k is a different search.
    tune_knn_k: bool = False,
    # An experiment whose design IS its own search: a subset of the rows
    # (c05, c07), one outer fold's training rows (c33). Nothing the precompute
    # stores can ever match it, so KIRBY_NO_COLD_SEARCH must not refuse it.
    # Owner's decision 2026-09-29. Not part of any cache key.
    own_search: bool = False,
    # A budget above the training-fold row count is SEARCHED, not swapped.
    # DEFAULT FLIPPED 2026-09-10 (FRAMEWORK_FINALIZATION.md 4). It used to be
    # False, which dropped any budget above n_samples and appended the fold's
    # own row count in its place -- and every outer fold has a different row
    # count, so each fold could invent a budget of its own and a budget row
    # ended up scored on fewer folds than its neighbours. Measured over the 38
    # registry entries that record a row count: model-and-budget combinations
    # go from 1284 to 1406, 1.10x, and only 14 datasets move at all.
    #
    # What it exposes: fitting 2000 features on 75 training molecules. svm and
    # dnn raise on some of those, and a configuration that loses a fold is now
    # refused, so those configurations stop rather than score short.
    allow_budget_exceeds_n: bool = True,
    # Caller-supplied importance_cache (skips _run_search's per-fold importance
    # rebuild when non-empty). Pass `search.importance_cache` from a
    # previously-cached SearchResult to reuse precompute's importance.
    importance_cache: Optional[Dict[Tuple[int, str], Dict[str, np.ndarray]]] = None,
    # Label noise (kirby.noise_spec.NoiseSpec). When set, the search TRAINS on a
    # deterministic noisy copy of the labels and SCORES on the clean ones — the
    # honest setting, in which the hybrid has no more access to ground truth than
    # a base representation does. See the `tier` note below.
    label_noise: Optional[Any] = None,
    # Scaffold family per molecule, from kirby.noise_spec.assign_noise_groups
    # (dataset_policy.noise_groups_for) -- NOT `groups`, the fold grouping.
    # Needed only when label_noise is grouped_wider or grouped_shifted, which
    # corrupt whole scaffold families; without it those two conditions raise.
    # Every other condition ignores it.
    noise_groups: Optional[np.ndarray] = None,
    # An already-built training label column, full length, that the search TRAINS
    # on while it is still SCORED on `labels`. This is the same thing label_noise
    # produces, except the caller built it instead of a NoiseSpec drawing it — a
    # column of REPAIRED or SHRUNK labels, say, so that the feature ranking and
    # the budget split see the cleaning rather than only the downstream fit.
    #
    # Refused together with label_noise: both write the column the search trains
    # on, and one silently winning would make a run unreadable. Refused together
    # with rep_factories for the reason label_noise gives below — fine-tuned
    # embeddings are fitted on `labels` and would carry the uncleaned ones back in.
    #
    # It rides on `tier` through a hash of the column itself, the same way
    # label_noise does, so a search on one column can never read another's
    # stored rows.
    train_labels: Optional[np.ndarray] = None,
    # Score the inner validation folds on the NOISY labels too, so the winning
    # configuration is chosen with no clean label anywhere. Requires
    # label_noise. Default False keeps the split contract above: train noisy,
    # score clean.
    #
    # What it is for. With it off, both a clean-label search and a noisy-label
    # search pick their winner against the same clean validation labels, so the
    # difference between their scores is the head start from FITTING on clean
    # labels and nothing else. A practitioner holding noisy labels has no clean
    # label to select a configuration with either. Turn this on for the noisy
    # arm and the difference covers both head starts.
    #
    # It rides on `tier` and on the noise id, so a run with it on never reads a
    # cached baseline, hybrid-eval fold or stored result row from a run with it
    # off.
    score_on_noisy_labels: bool = False,
    # Feature blacklist: {rep_or_aug_name: iterable of ORIGINAL column indices
    # to DROP}. Applied ONCE to base_reps AND augmentations before anything
    # consumes them, so blacklisted columns can never be ranked or selected in
    # any allocation/augmentation path. Index-based (the matrices carry no
    # names — the CALLER resolves names -> indices). Default None = no-op, zero
    # behaviour change. NOTE: rep NAMES are unchanged by a column drop and
    # rep/aug hashes are in the cache ignore-keys, so a blacklisted run shares
    # cache paths with a full-width run — pass a distinct cache_namespace /
    # condition_suffix (or wipe the cache) so the two do not collide.
    feature_blacklist: Optional[Dict[str, Sequence[int]]] = None,
    # The kind of input: 'vector', 'per_series' or 'per_time_step'. RECORDED AT
    # LOAD TIME and threaded in — never inferred here. By the time the arrays
    # reach this function `labels` has been ravelled and a per-time-step panel
    # has been windowed, so the two grid kinds are indistinguishable from the
    # shapes (detect_input_kind says why). The walk-forward folds and the
    # label-horizon gap follow the recorded kind, not the shape after
    # windowing. Default 'vector' = what every molecular and materials caller
    # already does, and it changes no cache key.
    input_kind: str = INPUT_KIND_VECTOR,
    # Transformation into vectors (S->V, T->V). With it on the whole run is
    # vector input, with the vector defaults. It keeps the same samples and the
    # same folds. Rides on `tier` with input_kind so the four modes get their
    # own result-database rows. Ignored when input_kind is 'vector'.
    tabular_transformation: bool = False,
    # HOW MANY PERIODS THE LABEL HORIZON REACHES OVER, for per-time-step input:
    # the number of training periods the walk-forward splitter drops before
    # each test block, and before each internal holdout. It comes from the
    # dataset's loader (the label at month t is the return during month t+1, so
    # the corporate bond panel's is 1 month), never from a guess here. 0 drops
    # nothing, which is what every vector and per-series caller gets, and the
    # vector path never reads it.
    label_horizon: Optional[int] = None,
    # HOW MANY EPOCHS a per-series or per-time-step network trains for. Her
    # words: "It's dataset sepcific - there is no rule, it will have to be
    # determined for each dataste we test." So it is a named input with no rule
    # behind it: None leaves each model at the value her hyperparameter table
    # gives, which is the placeholder until each dataset's intake sets its own.
    # No vector model reads it.
    epochs: Optional[int] = None,
    # What `kirby.timeseries.preprocess.preprocessing_for` needs beyond the
    # dataset's name: the source's `meta`, its `entities`, and LOBench's
    # `lobench_source_scaling`, which defaults to Adelaide's choice of
    # 2026-12-16, undoing the source's own scaling and refitting it per fold.
    # Empty for every other dataset and for every vector run.
    preprocessing_settings: Optional[Dict[str, Any]] = None,
    # What her transformation table is built with when tabular_transformation
    # is on: 'max_feature_matrix_gb' (f41's size check, None for no limit),
    # 'transformations' (the rows to build, every row by default), 'n_jobs',
    # 'feature_names', and 'meta' -- the loader's own record, which the lagged
    # targets and the calendar variables are computed from. Read only with the
    # flag on.
    transformation_settings: Optional[Dict[str, Any]] = None,
    # A caller publishing the winners must stop before any unsuccessful
    # configuration can affect pruning or disappear from the final comparison.
    require_complete_search: bool = False,
    # Compare the same named models under different feature budgets. Preserve
    # the original search's sample limits and dataset exclusions in every fit.
    match_unaugmented_models: bool = False,
) -> SearchResult:
    """
    Find the best hybrid representation configuration.

    Domain-agnostic: works with any pre-computed feature matrices.

    Args:
        base_reps: Dict of {rep_name: np.ndarray} feature matrices (all same n_samples).
        labels: Target values (n_samples,).
        groups: Group labels for GroupKFold (n_samples,). If None, uses random KFold.
        models: Model specification. None=the default model set.
            List[str] for named models. Dict[str, model] for custom models.
        metric: Evaluation metric. String ('r2','rmse','mae','accuracy','auc',
            'spearman','pearson','ci','f1_weighted')
            or callable(y_true, y_pred)->float, or (callable, lower_is_better).
        task_type: 'regression' or 'classification'. Required — no auto-detect.
        input_kind: 'vector' (the default), 'per_series' or 'per_time_step'.
            Recorded at load time and threaded in; this function never infers
            it. It rides on `tier` into the result database and is an opt-in
            key of the search pickle's meta, so a vector call writes exactly
            the keys it always did.
        tabular_transformation: True when the run went through the
            transformation into vectors (S->V, T->V). Rides on `tier` with
            input_kind. Ignored for vector input.
        objective: 'predictive' (default; fit model, score predictions), or
            'similarity' (select by held-out ACTIVITY READ-ACROSS — scaffold-
            grouped kNN Spearman on the hybrid's distance matrix, no model fit;
            groups are required). 'similarity_sac' was CUT on 2026-08-26 and
            now raises. For 'similarity' the honest outer fold
            (nested_cv_evaluate) additionally reports MCS structural fidelity
            when structural_pairs are supplied there. Inside this inner search
            structural fidelity is recorded per configuration only when BOTH
            row_index and structural_pairs are passed; row_index carries the
            whole-dataset row number of each row, which is what a stored pair
            needs to be located.
        feature_blacklist: Optional {rep_or_aug_name: [ORIGINAL col idx to
            DROP]}. Applied once to base_reps AND augmentations before the hybrid
            is built, so blacklisted columns never enter ranking/selection in any
            path. Index-based; the caller resolves names -> indices. Default
            None = no-op. NOTE (cache): rep names are unchanged by a drop, so
            pass a distinct cache_namespace/condition_suffix (or wipe the cache)
            to keep blacklisted and full-width runs from colliding.
        budgets: List of feature budgets to search over (required).
        allocation_methods: Override the default allocation methods
            (DEFAULT_ALLOCATION_METHODS: the per-rep quota family —
            top_*/performance_weighted/power_2/rank_*/entropy_*). Opt-in methods
            that are implemented but NOT in the default set are listed in
            EXTRA_ALLOCATION_METHODS — e.g. pass allocation_methods=['weighted_global']
            to run the global feature-pooling allocator (hybrid.py
            allocate_weighted_global) instead of / alongside the default. Names
            flow through generically; the only gatekeeper is create_hybrid's dispatch.
        importance_methods: Override the default importance methods (DEFAULT_IMPORTANCE_METHODS).
        internal_evaluators: Override the default internal evaluator list
            (default ['match'], matched to the downstream model).
        n_folds: Override the number of CV folds (default DEFAULT_N_FOLDS).
        adaptive_pruning_schedule: Override any field of
            DEFAULT_PRUNING_SCHEDULE; unnamed fields keep their default. All
            five, and what each one changes:
              strategy_top_n (3) — after fold 0 every configuration has a
                score. They are grouped, one group per (importance method,
                evaluator, model, budget). Inside a group the allocation
                methods are ranked and the best `strategy_top_n` each get a
                point. Set it BELOW the number of allocation methods searched
                or no method can ever lose a point, and nothing is dropped.
              final_strategy_threshold (0.15) — an allocation method is dropped
                from the remaining folds when it scored a point in fewer than
                this fraction of the groups.
              checkpoints ([]) and tail_drop_per_checkpoint (0.0) — with both
                set, fold 0 stops at each listed budget and drops the worst
                `tail_drop_per_checkpoint` of (allocation, importance) pairs
                per (model, evaluator) before continuing.
              min_configs_per_model (1) — floor on how many configurations
                survive per model, so best_by_model always has an entry.
            Every field that differs from its default goes into the search
            cache key, so a pruned run and an unpruned one do not collide.
        test_rep_subsets: Also test leave-one-rep-out subsets (when >=3 reps).
        return_fitted: If True, fit best config on full data and return FittedResult.
        weight_method: Importance method for feature weights (only if return_fitted=True).
        dimension_tiers: Dimension breakpoints for best_by_dimension.
            Defaults to [50, 100, 200, 500].
        augmentations: Dict of {aug_name: np.ndarray} supplementary feature arrays.
            These are small feature sets (e.g. developability, humanness) that augment
            the hybrid after main feature selection. Each is independently evaluated
            and only kept if it improves validation performance.
        augmentation_strategy: How to handle augmentations. 'uncapped' (default)
            adds features beyond budget if they help. 'capped' fills then replaces within
            budget. 'greedy_ablation' tests each rep-level. 'all' includes all. 'none' ignores.
        augmentation_threshold: Minimum improvement to keep an augmentation (default: any).
        augmentation_budget: Max features per augmentation to select (default: 20).
        rep_factories: Dict of {rep_name: factory_callable} for per-fold fine-tuned
            representations. Each factory is called with (train_idx, val_idx, train_labels)
            and returns (train_embeddings, val_embeddings). Fine-tuning happens once per
            fold (NOT per search config). The resulting embeddings are merged with frozen
            base_reps during evaluation. Requires peft + torch for actual fine-tuning
            (but the interface itself is dependency-free).
        secondary_metrics: List of metric names (e.g. ['spearman', 'rmse']) to compute
            alongside the primary metric. Only computed for baselines (not during search
            to avoid overhead). Results stored in baselines[rep]['_secondary'].
        seed: Random seed.
        verbose: Print progress.
        cache: If True, cache results to disk (filename-based, content-validated).
            Requires dataset_name and tier to be set. Loading an existing cache
            validates that the stored metadata matches the current call; a
            mismatch triggers silent recompute + rewrite.
        cache_dir: Optional override root for cache files. Defaults to
            $KIRBY_CACHE_DIR or ~/.cache/kirby. Cache subdirectories
            (searches/, baselines/, folds/) are created under this root.
        dataset_name: Required when cache=True. Part of the cache filename.
        tier: Required when cache=True. Condition name (e.g. 'general',
            'top', 'general_distance'). Part of the cache filename.
        cv_splitter_id: Caller-supplied string that identifies the
            `cv_splitter` object. Required when cache=True AND
            cv_splitter is not None. Arbitrary splitter objects cannot
            be compared for cache validation; the caller must supply a
            stable identifier (e.g., "ginkgo_hierarchical_5fold_v1"). A
            different id invalidates the cache.
        rep_factories_id: Same contract as cv_splitter_id but for
            `rep_factories`. Required when cache=True AND rep_factories
            is not None. Use a per-factory version string
            (e.g., "lora_esm2_v3_2026_04_10").
        condition_suffix: Optional extra label appended to the cache
            filename. Use for synthetic variations on a registered
            dataset (e.g. "n500" for a subsample, "loo_additive" for a
            leave-one-out split, "asymmetric" for a synthetic silo).
            Registry-backed metric resolution still uses dataset_name;
            only the cache key differs. Distinct suffixes never
            collide.

    Returns:
        SearchResult with best configs, baselines, and optional fitted result.
    """
    # --- Validate inputs ---
    if budgets is None:
        import warnings
        warnings.warn(
            "budgets not specified — using default [50, 150, 300]. "
            "Pass budgets= explicitly for reproducible results.",
            stacklevel=2,
        )
        budgets = [50, 150, 300]

    # Per-dataset budget cap (e.g. drop 1000/2000 on large datasets). Applied
    # here so precompute and experiment-time calls share the capped list and
    # cache keys stay aligned.
    budgets = _apply_budget_policy(dataset_name, budgets)

    # Checked BEFORE the ravel below, which would flatten a (samples, time
    # steps) label matrix and make per-time-step input look like per-series.
    if not base_reps:
        raise ValueError("base_reps cannot be empty")
    check_input_kind(input_kind, base_reps, labels,
                     tabular_transformation=bool(tabular_transformation))

    labels = np.asarray(labels).ravel()

    # ── her flag for transformation into vectors (brief section 5) ─────────
    # "Add a flag for tabular transformation (S-> tabular or T -> tabular)".
    # With the flag on the grid view is not searched as a grid view at all:
    # each transformation in her table becomes its own VECTOR view of the same
    # samples, and the budget is split across those views. The samples and the
    # folds are unchanged -- `input_kind` still carries the walk-forward folds
    # and the label-horizon gap to the splitter -- while the models, the
    # internal evaluators and the importance methods are the vector ones
    # (`_defaults_kind` below).
    _transformation_failures: List[Tuple[str, str]] = []
    # A run whose views are ALREADY her table: nested_cv_evaluate builds the
    # transformations on each outer fold and calls this function with the
    # outer fold's vector views and the kind unchanged, so there is no grid
    # view left to transform and nothing to do here. Without this branch the
    # count below was 0 and every inner search of an S->V and T->V run raised
    # "turns ONE per-series or per-time-step view ... this run holds 0 of
    # them". The kind still names the fold rule, which the splitter reads.
    _already_transformed = (tabular_transformation
                            and input_kind != INPUT_KIND_VECTOR
                            and not any(_is_grid_view(v)
                                        for v in base_reps.values()))
    if tabular_transformation and input_kind != INPUT_KIND_VECTOR \
            and not _already_transformed:
        _grid_named = {k: v for k, v in base_reps.items() if _is_grid_view(v)}
        if len(_grid_named) != 1:
            raise ValueError(
                f'tabular_transformation turns ONE per-series or '
                f'per-time-step view into her table of vector views, and this '
                f'run holds {len(_grid_named)} of them '
                f'({sorted(_grid_named)}). Hand the raw view alone.')
        _grid_name, _grid_view_in = next(iter(_grid_named.items()))
        _tsettings = dict(transformation_settings or {})
        _t_factories = tabular_transformation_views(
            _grid_view_in, input_kind=input_kind,
            max_feature_matrix_gb=_tsettings.pop('max_feature_matrix_gb',
                                                 None),
            transformations=_tsettings.pop('transformations', None),
            task_type=task_type,
            prepare=fold_preprocessing_hook(
                grid_preprocessing_factory(dataset_name,
                                           **(preprocessing_settings or {}))
                if dataset_name else None, dataset_name),
            feature_names=_tsettings.pop('feature_names', None),
            n_jobs=int(_tsettings.pop('n_jobs', 1)),
            meta=_tsettings.pop('meta', None),
            failures=_transformation_failures,
            verbose=bool(_tsettings.pop('verbose', verbose)))
        if _tsettings:
            raise ValueError(
                f'transformation_settings holds {sorted(_tsettings)}, which '
                f'tabular_transformation_views does not read.')
        if not _t_factories:
            raise ValueError(
                'tabular_transformation is on and not one transformation of '
                'her table could be built: ' + '; '.join(
                    f'{n}: {w}' for n, w in _transformation_failures))
        base_reps = {k: v for k, v in base_reps.items()
                     if k not in _grid_named}
        rep_factories = dict(rep_factories or {})
        rep_factories.update(_t_factories)
        # The id of what these factories compute. `rep_factories` with
        # cache=True is refused without one, and the caller of a run with the
        # flag on passes no factories at all -- this function builds them --
        # so without this line every S->V and T->V run raised
        # "requires rep_factories_id" before its first fold. The parts are what
        # can differ between two runs: the kind of input, the dataset whose
        # preprocessing rule the per-fold hook applies, the grid view that is
        # transformed with its shape, the task type (tsfresh's own feature
        # selection reads it), and the transformations built. A caller's own id
        # is kept and this is appended to it, so both invalidate together.
        # Spelled with no character a file name cannot hold: it reaches
        # `_precompute_fold_reps` as part of each factory's cache key.
        _t_id = '_'.join([
            'tabulartransformation', str(input_kind),
            str(dataset_name or 'nodataset'), str(_grid_name),
            'x'.join(str(int(s)) for s in getattr(_grid_view_in, 'shape', ())),
            str(task_type), '-'.join(sorted(_t_factories))])
        rep_factories_id = (f'{rep_factories_id}__{_t_id}'
                            if rep_factories_id else _t_id)
        if verbose:
            print(f"Transformation into vectors: {len(_t_factories)} views of "
                  f"{_grid_name} ({', '.join(sorted(_t_factories))})")
            for _n, _why in _transformation_failures:
                print(f"  {_n}: not built — {_why}")

    total_reps = len(base_reps) + (len(rep_factories) if rep_factories else 0)
    n_aug = len(augmentations) if augmentations else 0
    # One view is allowed for per-series and per-time-step input (brief
    # section 8: "Allow a single view for S and T"). With one view the
    # allocation gives it the whole budget and the hybrid is the budget-many
    # top-importance features of that one view. The 2-view minimum stays for
    # vector input, where it has always held.
    if total_reps < 2 and n_aug == 0 and input_kind == INPUT_KIND_VECTOR:
        raise ValueError("Need at least 2 representations for a hybrid "
                         "(or 1 base rep + augmentations)")

    n_samples_list = [X.shape[0] for X in base_reps.values()]
    if not n_samples_list and tabular_transformation:
        # Her flag took the one grid view out of base_reps and put a vector
        # view of the same samples in rep_factories, so the sample count is
        # the view's own.
        n_samples_list = [int(_grid_view_in.shape[0])]
    if len(set(n_samples_list)) > 1:
        raise ValueError(f"All representations must have same n_samples. Got: {n_samples_list}")
    n_samples = n_samples_list[0]

    if len(labels) != n_samples:
        raise ValueError(f"labels length ({len(labels)}) != n_samples ({n_samples})")

    # --- Feature blacklist: drop named columns before ANYTHING consumes the
    # matrices. Applied once here (after the n_samples check, before the
    # aug-strategy normalization / budget filter / any cache-meta hash / the
    # baselines and importance precompute) so blacklisted columns can never be
    # ranked or selected in any allocation or augmentation path. The reduced
    # matrices flow unchanged everywhere downstream; selected_indices returned
    # by create_hybrid are already in reduced-column space and are re-applied to
    # the same reduced val_reps, so no index remapping is needed. Guarded by
    # `if feature_blacklist:` so the default path leaves both dicts untouched. ---
    if feature_blacklist:
        def _drop_blacklisted(dct):
            out = {}
            for name, X in dct.items():
                drop = feature_blacklist.get(name)
                if not drop:
                    out[name] = X
                    continue
                drop_idx = np.asarray(sorted({int(i) for i in drop}), dtype=int)
                if drop_idx.size and (drop_idx.min() < 0
                                      or drop_idx.max() >= X.shape[-1]):
                    raise ValueError(
                        f"feature_blacklist index out of range for {name!r} "
                        f"(width {X.shape[-1]}).")
                keep = np.setdiff1d(np.arange(X.shape[-1]), drop_idx)
                if keep.size == 0:
                    raise ValueError(
                        f"feature_blacklist removes ALL columns of {name!r}.")
                out[name] = X[..., keep]
            return out
        base_reps = _drop_blacklisted(base_reps)
        if augmentations:
            augmentations = _drop_blacklisted(augmentations)
        if verbose:
            print(f"  feature_blacklist applied to "
                  f"{sorted(feature_blacklist.keys())} — columns dropped "
                  f"before hybrid build.")

    # --- Normalize augmentation_strategy when there are no augmentations ---
    # With augmentations=None the aug logic in hybrid.create_hybrid never fires,
    # so 'uncapped' and 'none' are identical. But the strategy is in the cache
    # key, so normalize to 'none' to avoid a meta mismatch — otherwise a no-aug
    # caller that left the 'uncapped' default would write a no-aug result into
    # the same filename space as a real uncapped run with different aug_names.
    # Behaviour-preserving: only the cache key changes; scores are unaffected
    # because no augmentation is ever applied when augmentations is falsy.
    if not augmentations and augmentation_strategy != 'none':
        if verbose:
            print(f"  No augmentations supplied — normalizing "
                  f"augmentation_strategy={augmentation_strategy!r} -> 'none' "
                  f"for cache key.")
        augmentation_strategy = 'none'

    # --- Budget filter (before cache key) ---
    # Rule: drop any caller-supplied budget > n_samples. If anything was
    # dropped, also append n_samples as an at-n boundary test point so
    # the hybrid is evaluated at the largest budget that still fits the
    # dataset. Without this, _evaluate_single's baselines use full native
    # rep dim while the hybrid stops at the largest pre-existing budget
    # below n — unfair on small-n datasets.
    #
    # allow_budget_exceeds_n=True (the default since 2026-09-10) passes the
    # requested budgets through unchanged, so no fold invents a budget of its
    # own. The False branch below is the old behaviour, kept for a caller that
    # wants it.
    if allow_budget_exceeds_n:
        filtered = sorted(set(budgets))
    else:
        filtered = [b for b in budgets if b <= n_samples]
        added_at_n = False
        if any(b > n_samples for b in budgets) and n_samples not in filtered:
            filtered.append(n_samples)
            added_at_n = True
        if not filtered:
            filtered = [n_samples]
        filtered = sorted(set(filtered))
        if filtered != list(budgets) and verbose:
            dropped = [b for b in budgets if b > n_samples]
            parts = []
            if dropped:
                parts.append(f"Dropped budgets > n={n_samples}: {dropped}")
            if added_at_n:
                parts.append(f"added n={n_samples} as at-n boundary")
            if parts:
                print("; ".join(parts))
    budgets = filtered

    # --- Normalize parameters for cache key alignment ---
    # Resolve defaults from the module DEFAULT_* constants so that None and
    # explicit default values produce identical cache keys.
    _norm_alloc = (allocation_methods if allocation_methods is not None
                   else (FAST_ALLOCATION_METHODS if speed == 'fast'
                         else DEFAULT_ALLOCATION_METHODS))
    # Reject an unknown allocation name HERE. Without this the name survives
    # until create_hybrid's dispatch, which is inside the fold loop — after the
    # reps are loaded and the importance scores are computed. On a cluster that
    # is a wasted job for a typo.
    _validate_allocation_names(_norm_alloc)
    if speed not in ('fast', 'full'):
        raise ValueError(f"speed must be 'fast' or 'full', got {speed!r}")
    # The importance methods, the internal evaluators and the downstream models
    # come from the lists of THIS KIND OF INPUT. Vector input keeps the vector
    # lists, bit for bit. Per-series and per-time-step input take the lists in
    # kirby.models.ts_defaults and kirby.importance.ts_methods, which are
    # separate files so that no vector run changes. The allocation methods and
    # the representation counts above keep the vector lists for every kind, as
    # her decision says.
    #
    # With the transformation flag on "the whole run is vector input, with the
    # vector defaults: vector models, vector internal evaluators, vector
    # importance methods" (brief section 5), so the flag sends every one of the
    # three back to the vector list.
    _defaults_kind = (INPUT_KIND_VECTOR if tabular_transformation
                      else input_kind)
    _norm_imp = (importance_methods if importance_methods is not None
                 else (ts_importance_methods_for(_defaults_kind, speed)
                       if _defaults_kind != INPUT_KIND_VECTOR
                       else (FAST_IMPORTANCE_METHODS if speed == 'fast'
                             else DEFAULT_IMPORTANCE_METHODS)))
    # Refused here so a search does not start and then lose every configuration
    # that asked for one of these.
    from kirby.hybrid import IMPORTANCE_METHODS_NEEDING_GROUPS as _needs_groups
    if groups is None and any(m in _needs_groups for m in _norm_imp):
        raise ValueError(
            f"importance_methods {[m for m in _norm_imp if m in _needs_groups]} are "
            f"computed within groups, and this search was given groups=None.")
    _norm_eval = (internal_evaluators if internal_evaluators is not None
                  else (_ts_models().default_internal_evaluators_for(
                            _defaults_kind, speed)
                        if _defaults_kind != INPUT_KIND_VECTOR
                        else (FAST_INTERNAL_EVALUATORS if speed == 'fast'
                              else DEFAULT_INTERNAL_EVALUATORS)))
    _norm_rep_counts = (list(rep_counts) if rep_counts is not None
                        else (FAST_REP_COUNTS if speed == 'fast'
                              else DEFAULT_REP_COUNTS))
    _norm_folds = n_folds if n_folds is not None else DEFAULT_N_FOLDS

    # Normalize models to sorted list of names. Apply the same _max_samples
    # and empirical skips that _resolve_models uses, so cached metadata
    # matches the actual model list this run will produce.
    # Apply one model policy to the cache identity and the fits. Only the
    # model list is matched. Feature selection and all saved scores still
    # describe the actual augmentation strategy.
    if match_unaugmented_models and (not isinstance(models, list) or not models):
        raise ValueError('A matched augmentation comparison requires named models')
    model_policy = 'none' if match_unaugmented_models else augmentation_strategy
    _skip_set = _applied_skips(dataset_name, model_policy)

    # Cache-path dataset key. Every policy lookup above this line uses the TRUE
    # dataset_name; every cache path below uses _ds_cache. See cache_namespace.
    # Resolve tuning ONCE, before anything reads it: the cache metadata, the
    # result-database identity token and the estimator every scorer fits all
    # depend on it, and they must not disagree. None here means "the caller said
    # nothing", which is when KIRBY_TUNE applies.
    tune = _resolve_tune(tune)

    _ds_cache = dataset_name
    if dataset_name and cache_namespace:
        _ds_cache = f'{dataset_name}__{_sanitize_filename_part(cache_namespace)}'
    if os.environ.get('KIRBY_PAPERS_RUN'):
        # All searches for one task and fold share the same database.
        # Use the task metric before the geometry objective changes it.
        _ds_cache = _ranking.search_key(_ds_cache, metric)

    def _passes_max_samples(name, spec):
        max_s = spec.get('_max_samples')
        # Keep this in lockstep with _check_max_samples so the cache-key model
        # list matches the models actually run (otherwise a stale cache built
        # with SVM present could be reused for an uncapped large-n cell that now
        # skips SVM).
        strat_cap = _STRATEGY_MAX_SAMPLES.get((name, model_policy))
        if strat_cap is not None:
            max_s = strat_cap if max_s is None else min(max_s, strat_cap)
        return not (max_s is not None and n_samples is not None
                    and n_samples > max_s)

    if models is None:
        # speed='fast' keeps only the 'fast'-tier models. This must stay in
        # lockstep with _resolve_models or the cache key names a model list the
        # run does not produce.
        if _defaults_kind != INPUT_KIND_VECTOR:
            _norm_models = sorted(
                name for name
                in _ts_models().default_models_for(_defaults_kind, speed)
                if name not in _skip_set
            )
        else:
            _norm_models = sorted(
                name for name, spec in DEFAULT_MODELS.items()
                if (speed != 'fast' or spec['tier'] == FAST_MODEL_TIER)
                and spec['tier'] in AUTO_SELECTED_TIERS
                and _passes_max_samples(name, spec)
                and name not in _skip_set
            )
    elif isinstance(models, dict):
        _norm_models = sorted(
            n for n in models.keys() if n not in _skip_set
        )
    elif isinstance(models, list):
        _norm_models = sorted(
            n for n in models
            if _model_spec(n) is not None
            and _passes_max_samples(n, _model_spec(n))
            and n not in _skip_set
        )
    else:
        _norm_models = None  # single model instance
    if match_unaugmented_models and _norm_models != sorted(models):
        missing = sorted(set(models) - set(_norm_models))
        raise ValueError(f'{dataset_name} {augmentation_strategy} cannot compare '
                         f'{missing} on {n_samples} training samples with the original model limits')

    # Normalize adaptive_pruning to float threshold. `True` means the calibrated
    # default, not a literal — this line held 0.15 and silently overrode the
    # schedule, which is why a run with the schedule set to 0.20 still printed
    # and used 15%.
    if adaptive_pruning is True:
        _norm_pruning = DEFAULT_PRUNING_SCHEDULE['final_strategy_threshold']
    elif not adaptive_pruning:
        _norm_pruning = 0.0
    else:
        _norm_pruning = float(adaptive_pruning)

    # --- Validate task_type (required, no auto-detect) ---
    if task_type not in ('classification', 'regression'):
        raise ValueError(
            f"find_best_hybrid: task_type={task_type!r}. "
            f"Must be 'classification' or 'regression' — explicit, no auto."
        )
    _task_type_for_meta = task_type

    # --- Validate objective; in geometry mode force the matching geometry
    # metric so the stored metric_name and comparison direction are always
    # consistent (all of them are higher-is-better; no downstream model is fit).
    #   similarity -> 'readacross', struct_fid -> 'struct_fidelity',
    #   a dict     -> 'blend_<component><weight>_...' ---
    if isinstance(objective, dict):
        objective = _validate_blend_objective(objective)
    elif objective not in _VALID_OBJECTIVES:
        if objective == OBJECTIVE_SIMILARITY_SAC:
            raise ValueError(
                "find_best_hybrid: objective='similarity_sac' was CUT on "
                "2026-08-26. Nothing selects by SAC any more. Use "
                f"objective='{OBJECTIVE_SIMILARITY}' (each molecule's property "
                "predicted from its five nearest neighbours). See the block "
                "above OBJECTIVE_PREDICTIVE for the numbers on both sides."
            )
        raise ValueError(
            f"find_best_hybrid: objective={objective!r}. "
            f"Must be one of {_VALID_OBJECTIVES}, or a dict blending "
            f"{tuple(_BLEND_COMPONENT_KEY)}."
        )
    # MCS fidelity cannot be computed without the pairs and the whole-dataset
    # row numbers. Without them _structural_fidelity_score returns NaN on every
    # fold, every configuration ties at NaN, and the search reports a winner
    # picked by nothing. Refuse instead. Checked OUTSIDE the geometry branch: a
    # blend containing both 'predictive' and 'struct_fid' is not a geometry
    # objective and would otherwise skip the check.
    if _objective_needs_pairs(objective) and (
            structural_pairs is None or row_index is None):
        raise ValueError(
            f"find_best_hybrid: objective={objective!r} scores MCS "
            "structural fidelity, which needs BOTH structural_pairs "
            "({'I','J','mcs'}) and row_index (whole-dataset row number of "
            "each row, in order). "
            f"structural_pairs={'given' if structural_pairs is not None else 'None'}, "
            f"row_index={'given' if row_index is not None else 'None'}. "
            "nested_cv_evaluate fills row_index itself; pass "
            "structural_pairs to it.")
    if _is_geometry_objective(objective):
        _geo_metric = _objective_metric_name(objective)
        if metric != _geo_metric:
            if verbose:
                print(f"[objective={objective}] overriding metric={metric!r} -> "
                      f"{_geo_metric!r} (geometry objective, no downstream "
                      f"model fit).")
            metric = _geo_metric

    # --- Validate metric (required, no registry lookup, no default) ---
    # Checked HERE, after the geometry override above, not before it. A run
    # under objective='similarity' or 'struct_fid' fits no downstream model and
    # scores its own geometry, so the override installs 'readacross' or
    # 'struct_fidelity' whatever the caller passed — demanding a metric the run
    # then discards would refuse every geometry caller for nothing. A blend
    # containing 'predictive' is NOT a geometry objective and does not reach the
    # override, so it still has to supply a real one: the model is fitted and
    # scored with it.
    if metric is None:
        raise ValueError(
            "find_best_hybrid: metric= is required. It decides what every "
            "stored score MEANS and which direction is better, and it is part "
            "of the cache filename and of the result database's identity, so a "
            "wrong one is not recoverable from a stored result. Pass the "
            "dataset's own metric (a name from BUILTIN_METRICS, a callable, or "
            "(callable, lower_is_better)). The experiment layer resolves it "
            "from the registry: "
            "tests/experiments/_shared._resolve_dataset_metric(dataset_name). "
            "Only a geometry objective ('similarity', 'struct_fid') may omit "
            "it — that path scores its own quantity and installs its own "
            "metric name."
        )

    # Metric name as it appears in cached metadata. Callables can't be
    # filename-encoded, so when metric is a callable the caller is expected
    # to also use cache=False (caching a custom metric has no safe key).
    _metric_name_for_meta = metric if isinstance(metric, str) else 'custom'
    # This used to overwrite the metric with the blend's name whenever the
    # objective was a blend containing prediction. The reasoning was sound at
    # the time -- a blend and a plain predictive run recorded the same metric,
    # so one satisfied the other's check -- but the remedy cost the dataset's
    # own metric, which is what `score_mean` is a number IN. Two blends on one
    # dataset asking for rmse and for spearman then recorded the same thing.
    # `objective` became a column of its own on 2026-09-10 and carries the
    # blend's stable sorted name everywhere: the search metadata, the
    # per-representation filenames (`__obj-`), the per-fold filenames, and the
    # stored row. So the separation the overwrite existed for is already there,
    # and `metric` can go back to meaning the metric.

    # --- Label noise -------------------------------------------------------
    # ONE deterministic noisy copy of the label column, drawn here and reused by
    # every fold (kirby.noise_spec guarantees reproducibility — a fresh injector
    # per call, because NoiseInject's RNG advances on each inject()).
    #
    # The noise condition is carried by `tier`, and it MUST be: label noise is
    # applied to TRAINING rows only, so the global label array is byte-identical
    # to the clean run and `labels_hash` — which is in the SQLite identity — cannot
    # tell the two apart. Without a distinct tier, a "noisy" search would read the
    # CLEAN rows straight back out of the result DB and never recompute. `tier` is
    # IDENTITY_COLS[0] and is already used exactly this way by general_distance /
    # top_distance, so this needs no schema change.
    _noise_id: Optional[str] = None
    _train_labels: Optional[np.ndarray] = None
    # None unless one of the two branches below sets it: a search over the
    # dataset's own labels has no separate training column to identify.
    _train_labels_id = None

    if score_on_noisy_labels and label_noise is None and train_labels is None:
        raise ValueError(
            "find_best_hybrid: score_on_noisy_labels=True needs label_noise or "
            "train_labels. With neither there is one label column, so scoring "
            "the validation rows on it is what already happens.")
    if label_noise is not None and train_labels is not None:
        raise ValueError(
            "find_best_hybrid: pass label_noise= or train_labels=, not both. "
            "Both write the full-length column the search trains on, and one "
            "of them winning silently would leave a run that cannot be read: "
            "the stored rows would say which noise setting was asked for while "
            "the model trained on a column nothing recorded.")
    if train_labels is not None:
        if rep_factories:
            # Same leak label_noise refuses below, for the same reason:
            # _precompute_fold_reps fine-tunes embeddings on labels[train_idx]
            # and does not take this column, so the representations would be
            # built from the UNCLEANED labels and hand them straight back.
            raise ValueError(
                "find_best_hybrid: train_labels is not supported together with "
                "rep_factories — fine-tuned embeddings would still be trained "
                "on `labels`, putting back the very labels this column exists "
                "to replace. Precompute the fine-tuned reps separately and "
                "pass them as base_reps.")
        # A TrainingNoise (kirby.noise_spec) is a per-fold noise source: it
        # corrupts whichever rows are the training set, from those rows alone.
        _train_labels = (train_labels if isinstance(train_labels, TrainingNoise)
                         else np.asarray(train_labels).ravel())
        if len(_train_labels) != len(labels):
            raise ValueError(
                f"find_best_hybrid: train_labels has {len(_train_labels)} "
                f"entries and labels has {len(labels)}. They index the same "
                f"rows, so a mismatch means every row after the first gap "
                f"would be trained on another row's label.")
        if (not isinstance(_train_labels, TrainingNoise)
                and not np.all(np.isfinite(_train_labels))):
            raise ValueError(
                "find_best_hybrid: train_labels holds non-finite values. A "
                "repair that could not be computed has to be left at the "
                "original label, not written as NaN.")
        # The column itself, not a name for it. Same eight hex characters
        # label_noise rides on, and for the same reason: `labels` is
        # byte-identical between a cleaned run and an uncleaned one, so nothing
        # else in any cache key could tell the two apart.
        _label_col_id = f'{_hash_bytes(_canonical_bytes(_train_labels)):016x}'[:8]
        _noise_id = f'trainlabels__lb{_label_col_id}'
        _train_labels_id = _label_col_id
        if tier:
            tier = f'{tier}__trainlabels__lb{_label_col_id}'
        if score_on_noisy_labels:
            _noise_id = f'{_noise_id}__selnoisy'
            if tier:
                tier = f'{tier}__selnoisy'
        if verbose and isinstance(_train_labels, TrainingNoise):
            print(f"[train_labels] {_noise_id} — training on "
                  f"{_train_labels.spec.spec_id}, injected per fold on the "
                  f"training rows only. tier={tier!r}")
        elif verbose:
            _moved = int(np.count_nonzero(
                np.asarray(labels).ravel() != _train_labels))
            print(f"[train_labels] {_noise_id} — training on a caller-supplied "
                  f"column, {_moved} of {len(_train_labels)} rows different "
                  f"from `labels`; scoring on "
                  f"{'that column' if score_on_noisy_labels else '`labels`'}. "
                  f"tier={tier!r}")

    if label_noise is not None:
        if rep_factories:
            # _precompute_fold_reps fine-tunes embeddings on labels[train_idx] and
            # does NOT take the noisy column. Running it under label noise would
            # fine-tune the representations on CLEAN labels and hand the hybrid
            # exactly the ground-truth advantage this parameter exists to remove.
            # Refuse rather than leak silently.
            raise ValueError(
                "find_best_hybrid: label_noise is not supported together with "
                "rep_factories — fine-tuned embeddings would still be trained on "
                "the clean labels, reintroducing the leak. Precompute the "
                "fine-tuned reps separately and pass them as base_reps.")
        _is_clf_noise = (task_type == 'classification'
                         if task_type in ('classification', 'regression')
                         else False)
        # Injected per fold on each fold's training rows, from those rows alone
        # (kirby.noise_spec.inject_training_rows). It used to be one column drawn
        # over every label, so the held-out labels set the amount of noise.
        if noise_groups is not None and len(noise_groups) != len(labels):
            raise ValueError(
                f"find_best_hybrid: noise_groups has {len(noise_groups)} entries "
                f"and labels has {len(labels)}; pass one scaffold family per "
                f"molecule, for the whole dataset.")
        _train_labels = TrainingNoise(labels, label_noise, is_clf=_is_clf_noise,
                                      groups=noise_groups)
        # The corrupted label column itself, not just the condition's NAME.
        # spec_id records the strategy, the level and the seeds; it records
        # nothing about the numbers those produced. So a change to the injector
        # that keeps the strategy name -- a different draw, a recalibration, a
        # reordered call into the RNG -- left every stored score reachable under
        # the same key, and a later run trained on the new column and read back
        # the old column's numbers. The clean `labels` array is byte-identical
        # between the two, so nothing else in any key could tell them apart.
        # Eight hex characters, appended to the id that already rides on tier
        # and on the per-representation and per-fold filenames.
        _label_col_id = f'{_hash_bytes(_canonical_bytes(_train_labels)):016x}'[:8]
        _noise_id = f'{label_noise.spec_id}__lb{_label_col_id}'
        _train_labels_id = _label_col_id
        if tier:
            tier = f'{label_noise.tier_name(tier)}__lb{_label_col_id}'
        if score_on_noisy_labels:
            # Same tier-riding trick the noise spec itself uses. Both the
            # filename-level caches (baseline, hybrid_eval) and the result
            # database key on these, so the two modes cannot serve each other.
            _noise_id = f'{_noise_id}__selnoisy'
            if tier:
                tier = f'{tier}__selnoisy'
        if verbose:
            print(f"[label_noise] {_noise_id} — training on noisy labels, "
                  f"scoring on "
                  f"{'noisy' if score_on_noisy_labels else 'clean'}. "
                  f"tier={tier!r}")

    # objective namespaces the SAME data+folds so a similarity/geometry search and
    # a predictive one never share a result-DB identity or a searches/*.pkl file
    # (both key on tier). Predictive leaves tier byte-identical, so existing rows
    # keep matching. Same tier-riding trick as label_noise above and as
    # general_distance / top_distance. The baseline and hybrid-eval caches carry no
    # tier, so they get the objective marker threaded into their own filenames.
    if tier and objective and objective != OBJECTIVE_PREDICTIVE:
        tier = f'{tier}__obj-{_objective_cache_token(objective)}'

    # condition_suffix reached the search-pickle FILENAME and the search meta,
    # but neither the result database's filename nor its row identity — so two
    # arms of one experiment that differ ONLY by condition_suffix shared rows,
    # and whichever ran first answered for both. Riding it on `tier` fixes that
    # with no schema change and no wipe: `tier` is IDENTITY_COLS[0] and already
    # carries the noise condition and the objective the same way. A run that
    # passes no condition_suffix leaves `tier` byte-identical, so every stored
    # row keeps matching.
    if tier and condition_suffix:
        tier = f'{tier}__cond-{_sanitize_filename_part(condition_suffix)}'

    # The kind of input, and the transformation flag, on `tier`.
    #
    # THE RESULT DATABASE HAS ITS OWN COLUMN FOR THIS since 2026-12-16
    # (result_cache.IDENTITY_COLS 'input_kind', her "A field in the result
    # store for the input kind (V, S, S->V, T, T->V): yes"), so the rider is no
    # longer what separates the five modes there. It stays because `tier` is
    # also the searches/*.pkl FILENAME -- _search_cache_path builds
    # '<dataset>__<tier>__<aug_strategy>.pkl' -- and that file has no columns.
    # Without the rider a per-series run and a vector run on the same dataset
    # and tier write to one pickle and each reads the other's SearchResult. The
    # same holds for the .ckpt.pkl checkpoint beside it. A vector run leaves
    # `tier` byte-identical, so every stored vector row and pickle keeps
    # matching.
    if tier and input_kind != INPUT_KIND_VECTOR:
        tier = f'{tier}__kind-{input_kind}'
        if tabular_transformation:
            tier = f'{tier}__tab'

    # --- Check cache (filename-based, content-validated) ---
    cache_path = None
    expected_search_meta: Optional[Dict[str, Any]] = None
    result_db_identity: Optional[Dict[str, Any]] = None
    result_db_config_const: Optional[Dict[str, Any]] = None
    result_db_rep_pool: Optional[str] = None
    if cache:
        # Required when cache=True. Raise loudly instead of silently
        # falling back to a hash-based key — we don't have one anymore.
        if not dataset_name:
            raise ValueError(
                "find_best_hybrid(cache=True) requires dataset_name=... "
                "and tier=... (filename-based cache has no fallback key)"
            )
        if not tier:
            raise ValueError(
                "find_best_hybrid(cache=True) requires tier=... "
                "(e.g. 'general', 'top', 'general_distance')"
            )
        # Custom metric callables cannot be cache-validated safely.
        if not isinstance(metric, str):
            raise ValueError(
                "find_best_hybrid(cache=True) requires a string metric "
                "(callable metrics cannot be filename-encoded)"
            )
        # Identity must be caller-supplied for objects we can't hash.
        if cv_splitter is not None and not cv_splitter_id:
            raise ValueError(
                "find_best_hybrid(cache=True) with a custom cv_splitter "
                "requires cv_splitter_id=... A stable identifier is the "
                "caller's responsibility — arbitrary splitter objects "
                "cannot be compared for cache validation."
            )
        if rep_factories and not rep_factories_id:
            raise ValueError(
                "find_best_hybrid(cache=True) with rep_factories requires "
                "rep_factories_id=... A stable per-version identifier is "
                "the caller's responsibility — factory callables cannot "
                "be introspected safely."
            )

        cache_path = _search_cache_path(
            _ds_cache, tier, augmentation_strategy,
            condition_suffix=condition_suffix)
        # cache_dir is now handled by _cache_base() for EVERY cache path (see
        # the find_best_hybrid wrapper), so the search pickle lands at
        # <cache_dir>/searches/<name>.pkl like every other layer. It used to be
        # rerooted flat to <cache_dir>/<name>.pkl while the result database
        # already used <cache_dir>/result_db/, so the two halves of one cache
        # sat in different shapes. A pickle written flat under an old cache_dir
        # is now a MISS, which recomputes; the result database is untouched.

        # Hash of the MCS pair set + the whole-dataset row numbers, so a search
        # that recorded structural fidelity cannot be served one that did not.
        _search_struct_pairs_id = None
        if structural_pairs is not None and row_index is not None:
            try:
                _search_struct_pairs_id = _hash_bytes(
                    np.ascontiguousarray(
                        np.asarray(structural_pairs['I'], dtype=np.int64)).tobytes()
                    + np.ascontiguousarray(
                        np.asarray(structural_pairs['J'], dtype=np.int64)).tobytes()
                    + np.ascontiguousarray(
                        np.asarray(row_index, dtype=np.int64)).tobytes())
            except Exception:
                _search_struct_pairs_id = 'unhashable'

        expected_search_meta = _make_search_meta(
            objective=objective,
            tune=tune,
            tune_n_iter=tune_n_iter,
            tune_knn_k=tune_knn_k,
            batch_mode=batch_mode,
            struct_pairs_id=_search_struct_pairs_id,
            dataset_name=_ds_cache,
            tier=tier,
            aug_strategy=augmentation_strategy,
            base_reps=base_reps,
            labels=labels,
            groups=groups,
            model_names=_norm_models,
            metric_name=_metric_name_for_meta,
            task_type=_task_type_for_meta,
            n_folds=_norm_folds,
            seed=seed,
            budgets=budgets,
            augmentations=augmentations,
            augmentation_strategy=augmentation_strategy,
            internal_evaluators=_norm_eval,
            allocation_methods=_norm_alloc,
            importance_methods=_norm_imp,
            rep_counts=_norm_rep_counts,
            adaptive_pruning=_norm_pruning,
            augmentation_threshold=augmentation_threshold,
            augmentation_budget=augmentation_budget,
            aug_per_source_budget=aug_per_source_budget,
            forced_augmentations=forced_augmentations,
            candidate_ranking=candidate_ranking,
            greedy_tolerance=greedy_tolerance,
            augmentation_margin=augmentation_margin,
            augmentation_fraction=augmentation_fraction,
            two_phase=two_phase,
            refinement_top_n=refinement_top_n,
            refinement_step_sizes=refinement_step_sizes,
            test_rep_subsets=test_rep_subsets,
            dimension_tiers=dimension_tiers,
            weight_method=weight_method,
            step_size=5,  # currently hardcoded in _evaluate_hybrid_config
            secondary_metrics=secondary_metrics,
            cv_splitter_id=cv_splitter_id,
            rep_factories_id=rep_factories_id,
            pruning_schedule=adaptive_pruning_schedule,
            model_pruning_overrides=model_pruning_aggressiveness,
            input_kind=input_kind,
            tabular_transformation=tabular_transformation,
        )
        # condition_suffix is in the filename but also goes in meta so
        # validation catches accidental collisions. Explicit None stored.
        expected_search_meta['condition_suffix'] = condition_suffix

        # --- Per-dataset SQLite result store --------------------------------
        # The DB is the only search-result store. Values come from
        # expected_search_meta so they match its deterministic, type-coerced
        # form; aug_names/rep_pool use repr(tuple(...)) so two name sets can't
        # collide via a comma join.
        _esm = expected_search_meta
        # KEY: data + fold split + tier (the pool + grouping handle). Never
        # the sweep (models/rankers/budgets) nor the aug recipe — those are
        # per-row config, so reuse on a changed list is a SELECT, not a rebuild.
        result_db_identity = {
            'tier': tier,
            # What the row's score MEASURES. It used to reach the identity only
            # by riding on `tier`, a free-text string that already carries the
            # noise condition and the experiment arm, so a caller passing no
            # tier marker could read a predictive row into a geometry run.
            # An identity column of its own since 2026-09-10.
            'objective': _esm.get('objective'),
            # Which pairwise distance the neighbours and the budget split were
            # computed under. Read from the process-wide setting rather than
            # from expected_search_meta, because that is the one place
            # --distance-metric and KIRBY_DISTANCE_METRIC land. Nothing carried
            # it into the identity before 2026-09-20, so a euclidean run read a
            # manhattan run's rows.
            'distance_metric': _distance_identity_token(),
            'labels_hash': _esm.get('labels_hash'),
            'groups_hash': _esm.get('groups_hash'),
            'n_folds': _esm.get('n_folds'),
            'seed': _esm.get('seed'),
            'cv_splitter_id': _esm.get('cv_splitter_id'),
            # score_mean is a number IN a metric, and task_type picks the fold
            # splitter (StratifiedGroupKFold for classification, GroupKFold
            # otherwise). Without these two a run asking for rmse could be
            # served rows scored with spearman, and a classification run could
            # be served rows computed on differently-split folds.
            'metric': _esm.get('metric_name'),
            'task_type': _esm.get('task_type'),
            # WHICH REPRESENTATIONS were searched, as sorted (name, width)
            # pairs. Set to the pre-screen pool here and OVERWRITTEN with the
            # post-screen pool just before the search runs, because a screened
            # run must not key on representations it did not search. Names alone
            # would not do: the same name at two widths absorbs a different
            # share of the budget.
            'rep_pool': _rep_pool_key(_esm.get('rep_shapes')),
            # Whether the models were tuned. '' when off, so a run that does not
            # tune writes the same value it always did.
            'tune': _tune_identity_token(tune, tune_n_iter, tune_knn_k),
            # The version of any per-fold, label-fitted representation builder.
            # It is a required argument when caching is on and reached nothing,
            # so bumping it moved the fine-tuned embeddings and left every
            # stored score readable.
            'rep_factories_id': rep_factories_id or '',
            # WHICH KIND OF INPUT the search ran on, as one of her five values
            # (V, S, S->V, T, T->V), her answer of 2026-12-14. An identity
            # column of its own, not a rider on free-text `tier`: a hybrid of
            # per-series input and a hybrid of the same samples transformed
            # into vectors are different answers to the same recipe, and a
            # caller that passes no tier marker must not be handed the other
            # mode's row. A vector run writes 'V', so every vector row is
            # byte-identical apart from this column.
            'input_kind': result_input_kind_token(input_kind,
                                                  tabular_transformation),
        }
        # Per-row config that is CONSTANT for this invocation: the augmentation
        # recipe + the greedy/candidate knobs. Constant across rows here, but
        # part of each row's config key, so a different aug strategy (or
        # candidate ranking) coexists in the same DB instead of overwriting.
        # The per-source cap changes WHICH augmentation columns are candidates,
        # so two runs differing only in it are different recipes. It has no
        # column of its own (the DB has no migration path — adding a key column
        # would force wiping every result_db), so it rides in aug_names as a
        # suffix, and ONLY when set. Unset -> the string is byte-identical to
        # what previous runs wrote, so existing rows keep matching. Same
        # convention as the hybrid-eval filename suffix (_hybrid_eval_cache_path).
        _psb_key = _canon_per_source_budget(aug_per_source_budget)
        result_db_config_const = {
            'aug_strategy': augmentation_strategy,
            'aug_names': (repr(tuple(_esm.get('aug_names') or ()))
                          + (f'|ps={_psb_key!r}' if _psb_key else '')),
            'aug_threshold': _esm.get('augmentation_threshold'),
            'aug_budget': _esm.get('augmentation_budget'),
            'candidate_ranking': _esm.get('candidate_ranking'),
            'greedy_tolerance': _esm.get('greedy_tolerance'),
            'augmentation_margin': _esm.get('augmentation_margin'),
            'augmentation_fraction': _esm.get('augmentation_fraction'),
        }
        # The pool now lives in result_db_identity above, keyed on (name, width)
        # rather than name alone. Kept as its own variable because two call
        # sites still pass it positionally; it carries the same string.
        result_db_rep_pool = result_db_identity['rep_pool']

    if groups is not None:
        groups = np.asarray(groups).ravel()
        if len(groups) != n_samples:
            raise ValueError(f"groups length ({len(groups)}) != n_samples ({n_samples})")

    if dimension_tiers is None:
        dimension_tiers = [50, 100, 200, 500]

    # --- Validate augmentations ---
    if augmentations is not None:
        for aug_name, X_aug in augmentations.items():
            if X_aug.shape[0] != n_samples:
                raise ValueError(
                    f"Augmentation '{aug_name}' has {X_aug.shape[0]} samples, "
                    f"expected {n_samples}"
                )
        if verbose:
            aug_dims = {k: v.shape[-1] for k, v in augmentations.items()}
            print(f"Augmentations: {aug_dims} (strategy={augmentation_strategy})")

    # --- Infer n_folds from cv_splitter ---
    if cv_splitter is not None and n_folds is None:
        n_folds = cv_splitter.get_n_splits()


    # --- Resolve metric ---
    # No registry lookup here. `metric` is required (validated above) and an
    # explicit metric always wins -- f18 sweeps the metric on purpose. The
    # 2026-09-03 warning that fired when the 'r2' DEFAULT disagreed with the
    # registry is gone with the default it was watching.
    metric_fn, lower_is_better = _resolve_metric(metric)
    # The direction of the quantity `baselines` holds, kept before the blend flip
    # below overwrites `lower_is_better`. Under a blend containing prediction the
    # per-representation baselines are still scored with the dataset's own metric,
    # so ranking them by the flipped flag took max() over a set of RMSEs and named
    # the WORST representation. nested_cv_evaluate has carried this guard since
    # 2026-09-04; find_best_hybrid had not. Added 2026-09-10 (metric-direction audit).
    _baselines_lower_is_better = lower_is_better
    if _blend_needs_model(objective):
        # A blend containing 'predictive' still needs a real metric function:
        # something has to fit the model and turn it into predictions. But the
        # WINNER is chosen on the blend, which is a weighted mean of three
        # correlations and is always higher-is-better. Leaving lower_is_better
        # at the dataset metric's value (True on every RMSE set here) would make
        # the search take the max of the NEGATED blend and pick the worst
        # configuration in the grid, with nothing raising.
        lower_is_better = False

    # --- Resolve secondary metrics ---
    resolved_secondary = None
    if secondary_metrics:
        resolved_secondary = {name: _resolve_metric(name)[0] for name in secondary_metrics}
        if verbose:
            print(f"Secondary metrics: {secondary_metrics}")

    # --- Resolve models ---
    # The two settings the DATASET owns, offered to every model and taken by
    # the ones that have them. A vector model takes neither and is built
    # exactly as it was.
    # The per-fold scaling and missing-value fill of a per-series or
    # per-time-step view. One factory for the whole search; each fold builds a
    # fresh object from it and fits it on that fold's training samples. None
    # for vector input, where FeatureScaler and _impute_nan do the same job
    # and every number stays what it was.
    _prep_factory = (None if input_kind == INPUT_KIND_VECTOR
                     else grid_preprocessing_factory(dataset_name,
                                                     **(preprocessing_settings
                                                        or {})))
    _model_settings = {'epochs': epochs}
    if _defaults_kind == INPUT_KIND_PER_TIME_STEP:
        _model_settings['label_horizon'] = label_horizon
    # The same two settings for the INTERNAL evaluator, which is one of the same
    # four models. _evaluate_allocation is called from six places that carry no
    # dataset of their own, so they are set on the module for this search, the
    # way BATCH_MODE is. A vector run sets them empty, so nothing leaks from a
    # grid search into a vector one in the same process.
    from kirby.hybrid import set_ts_evaluator_settings as _set_ts_eval
    _set_ts_eval(_model_settings if _defaults_kind != INPUT_KIND_VECTOR
                 else None)
    resolved_models = _resolve_models(models, task_type,
                                       n_samples=n_samples,
                                       dataset_name=dataset_name,
                                       strategy=model_policy,
                                       speed=speed,
                                       input_kind=_defaults_kind,
                                       model_settings=_model_settings)
    if match_unaugmented_models and sorted(resolved_models) != _norm_models:
        raise ValueError(f'{dataset_name} {augmentation_strategy} models differ from the request')
    if verbose:
        print(f"Models: {list(resolved_models.keys())}")
        print(f"Representations: {list(base_reps.keys())} "
              f"(dims: {[X.shape[-1] for X in base_reps.values()]})")
        if rep_factories:
            print(f"Fine-tuning factories: {list(rep_factories.keys())}")

    # --- Hyperparameter tuning ---
    # Tuning happens PER FOLD, inside the scorers, on the feature matrix the
    # model is actually fitted on: one representation for a baseline, the
    # budget-many selected features for a hybrid cell. See
    # _tune_on_training_fold.
    #
    # It used to happen once here, over np.hstack of every base representation
    # — a 15k-wide matrix no reported score is ever produced on. A
    # hyperparameter chosen there is chosen for the wrong space, and for KNN
    # the wrong space is the whole point: the hybrid exists to change the
    # distance. Removed 2026-09-03.
    #
    # All this block does now is mark the KNN estimator, so the k each fold's
    # search chooses survives _set_knn_k instead of being overwritten with 5.
    if tune:
        if tune_knn_k:
            for _mdl in resolved_models.values():
                if hasattr(_mdl, 'n_neighbors'):
                    setattr(_mdl, KNN_TUNED_K_ATTR, True)
        if verbose:
            _tuning = sorted(
                _mn for _mn, _m in resolved_models.items()
                if _HP_SEARCH_SPACES.get(_model_name_for_search_space(_m)))
            print(f"Tuning per fold on the fitted features: {_tuning}"
                  f"{' (keeping tuned k)' if tune_knn_k else ' (k stays 5)'}")

    # --- Pre-compute fine-tuned reps ---
    fold_reps = {}
    precomputed_folds = []
    # (view name, fold, what it raised) for every per-fold view that failed on
    # per-series or per-time-step input. Merged into the search's
    # config_failures below, so the finished SearchResult names it.
    _view_failures: List[Tuple[str, int, str]] = [
        # A transformation that could not be built at all -- the calendar
        # variables of FI-2010, which she gives none -- is a view lost on every
        # fold, which is what -1 says here.
        (_n, -1, _why) for _n, _why in _transformation_failures]
    if rep_factories:
        actual_folds_for_ft = n_folds if n_folds is not None else DEFAULT_N_FOLDS
        # Per-factory ids for the FT embeddings cache: compose the single
        # caller-supplied rep_factories_id with each factory's name.
        # Different rep_factories_id values invalidate independently.
        _factory_ids = None
        if rep_factories_id:
            _factory_ids = {
                name: f'{rep_factories_id}__{name}'
                for name in rep_factories.keys()
            }
        fold_reps, precomputed_folds = _precompute_fold_reps(
            rep_factories, labels, groups, actual_folds_for_ft, seed,
            cv_splitter=cv_splitter, verbose=verbose,
            dataset_name=_ds_cache,
            factory_ids=_factory_ids,
            cv_splitter_id=cv_splitter_id,
            task_type=task_type,
            input_kind=input_kind,
            label_horizon=label_horizon,
            # On per-series and per-time-step input a failed view is recorded
            # and dropped from every fold instead of failing the run (brief
            # section 5). The record goes into the search's own failure list,
            # so a finished search says which view was lost and why.
            view_failures=_view_failures,
            n_frozen_views=len(base_reps),
        )
    else:
        fold_reps = None
        precomputed_folds = None

    # --- Evaluate baselines ---
    baseline_folds = n_folds if n_folds is not None else DEFAULT_N_FOLDS
    baselines, baseline_fold_scores = _evaluate_baselines(
        base_reps, labels, resolved_models, groups,
        baseline_folds, metric_fn, seed, verbose,
        fold_reps=fold_reps,
        precomputed_folds=precomputed_folds,
        secondary_metric_fns=resolved_secondary,
        cv_splitter=cv_splitter,
        # Pass through for per-rep baseline caching. _evaluate_baselines
        # will only cache if these are non-None and no secondary metrics
        # are requested (safe fallback to uncached otherwise).
        dataset_name=_ds_cache,
        metric_name=_metric_name_for_meta,
        task_type=task_type,
        objective=objective,
        # Baselines MUST train on the same noisy labels as the hybrid candidates.
        # Leaving them clean would not remove the ground-truth advantage — it would
        # hand it to the base representations instead.
        train_labels=_train_labels,
        noise_id=_noise_id,
        score_on_noisy_labels=score_on_noisy_labels,
        tune_per_fold=tune,
        tune_n_iter=tune_n_iter,
        tune_knn_k=tune_knn_k,
        # Only read under objective='struct_fid' (or a blend containing it),
        # where the per-representation baseline has to be an MCS correlation
        # like the hybrid arm's, not a nearest-neighbour one.
        structural_pairs=structural_pairs,
        row_index=row_index,
        input_kind=input_kind,
        label_horizon=label_horizon,
        prep_factory=_prep_factory,
    )

    # --- Run search ---
    # Resolve metric name string for alloc cache lookup
    _metric_name_str = metric if isinstance(metric, str) else None

    # Derive checkpoint path from cache path (if caching enabled)
    _ckpt_path = None
    if cache and cache_path is not None:
        _ckpt_path = cache_path.with_suffix('.ckpt.pkl')

    # Refuse to build a precompute-owned search from nothing, when asked to.
    # Before any model is fitted and before the per-representation baselines.
    # No-op unless KIRBY_NO_COLD_SEARCH is set; never fires on a label-noise
    # tier, a tuned run or an experiment-local tier. See _refuse_cold_search.
    # A dataset name carrying '__' is an experiment-local search by the
    # naming convention in _shared._apply_dataset_search_speed (c15c's
    # <dataset>__c15c_b<budget>, c16's <dataset>__c16_...); base dataset names
    # never contain it. Until 2026-09-29 the refusal read only the tier, so
    # those, and c05/c07's subset searches, were refused too.
    # A per-fold search (it always carries cache_namespace, e.g. ocv5f2s42) is
    # built by the experiment that needs it, never refused: the owner's rule
    # since 2026-10-03 is that experiments run their own per-fold searches and
    # nothing precomputes them.
    _own = (own_search or '__' in str(dataset_name or '')
            or cache_namespace is not None)
    if _own and verbose and os.environ.get('KIRBY_NO_COLD_SEARCH'):
        print(f"[KIRBY_NO_COLD_SEARCH] {dataset_name}: the experiment's own "
              f"search, built here by design -- not refused.")
    if cache and not _own:
        _refuse_cold_search(
            tier=tier, objective=objective, dataset_name=dataset_name,
            result_db_identity=result_db_identity,
            result_db_dataset=(_ds_cache if result_db_identity is not None else None),
            result_db_cache_dir=cache_dir,
            base_reps=base_reps, models=resolved_models,
            evaluators=_norm_eval, allocation_methods=_norm_alloc,
            importance_methods=_norm_imp, budgets=budgets,
            rep_counts=_norm_rep_counts, tune=tune,
            augmentation_strategy=augmentation_strategy, verbose=verbose)

    _config_failures = []
    # A view that failed is one line in the same list the refused
    # configurations go into, named as a view so the two cannot be confused.
    for _vn, _vf, _vm in _view_failures:
        _config_failures.append((f'view {_vn} on fold {_vf}',
                                 f'view build failed: {_vm}'))
    all_results, _imp_cache, _alloc_cache, _fold0_pruned = _run_search(
        base_reps, labels, groups, resolved_models,
        metric_fn,
        budgets=budgets,
        # The NORMALISED lists, not the raw params. _run_search falls back to
        # DEFAULT_* on None, so passing None here made speed='fast' silently
        # search the full lists while the cache meta recorded the short ones.
        allocation_methods=_norm_alloc,
        importance_methods=_norm_imp,
        internal_evaluators=_norm_eval,
        rep_counts=_norm_rep_counts,
        objective=objective,
        n_folds=n_folds,
        tune_per_fold=tune,
        tune_n_iter=tune_n_iter,
        test_rep_subsets=test_rep_subsets,
        seed=seed,
        verbose=verbose,
        augmentations=augmentations,
        augmentation_strategy=augmentation_strategy,
        augmentation_threshold=augmentation_threshold,
        augmentation_budget=augmentation_budget,
        aug_per_source_budget=aug_per_source_budget,
        forced_augmentations=forced_augmentations,
        candidate_ranking=candidate_ranking,
        lower_is_better=lower_is_better,
        # The baselines keep the dataset metric's own direction even when
        # lower_is_better has been flipped for a blend. Added 2026-09-10.
        baselines_lower_is_better=_baselines_lower_is_better,
        fold_reps=fold_reps,
        precomputed_folds=precomputed_folds,
        cv_splitter=cv_splitter,
        greedy_tolerance=greedy_tolerance,
        augmentation_margin=augmentation_margin,
        augmentation_fraction=augmentation_fraction,
        row_index=row_index,
        structural_pairs=structural_pairs,
        metric_name=_metric_name_str,
        # Pass the NORMALISED float, not the raw param. The inline
        # normaliser inside _run_search tripped on bool-is-int for True
        # (would prune 100% of strategies after fold 0, so only fold-0
        # scores reached best_by_model).
        adaptive_pruning=_norm_pruning,
        adaptive_pruning_schedule=adaptive_pruning_schedule,
        model_pruning_aggressiveness=model_pruning_aggressiveness,
        checkpoint_path=_ckpt_path,
        # Validate checkpoint payload against the same meta used for the
        # final cache file. Resume only when parameters match.
        checkpoint_meta=expected_search_meta,
        # hybrid_eval cache context. Activates the persistent
        # per-(subset, config, fold, model) cache for top_k allocations
        # so general-tier and top-tier runs share the identical-subset
        # computation. Gated on dataset_name being set (i.e. caller
        # wants persistent caching at all).
        dataset_name=_ds_cache,
        task_type=_task_type_for_meta,
        baselines=baselines,
        importance_cache_override=importance_cache,
        # Per-dataset SQLite result store. None when caching is off
        # or KIRBY_RESULT_DB=0 (then _run_search uses no durable store).
        result_db_identity=(result_db_identity
                            if (cache and cache_path is not None) else None),
        result_db_dataset=(_ds_cache
                           if (cache and cache_path is not None) else None),
        result_db_cache_dir=cache_dir,
        result_db_config_const=(result_db_config_const
                                if (cache and cache_path is not None) else None),
        result_db_rep_pool=(result_db_rep_pool
                            if (cache and cache_path is not None) else None),
        train_labels=_train_labels,
        noise_id=_noise_id,
        score_on_noisy_labels=score_on_noisy_labels,
        failure_sink=_config_failures,
        require_complete_search=require_complete_search,
        input_kind=input_kind,
        tabular_transformation=tabular_transformation,
        label_horizon=label_horizon,
        epochs=epochs,
        prep_factory=_prep_factory,
    )

    # --- Two-phase refinement ---
    if two_phase and all_results:
        actual_folds_for_refine = n_folds if n_folds is not None else DEFAULT_N_FOLDS
        refinement_results = _run_refinement_phase(
            phase1_results=all_results,
            base_reps=base_reps,
            labels=labels,
            groups=groups,
            models=resolved_models,
            metric_fn=metric_fn,
            n_folds=actual_folds_for_refine,
            seed=seed,
            top_n=refinement_top_n,
            step_sizes=refinement_step_sizes,
            verbose=verbose,
            augmentations=augmentations,
            augmentation_strategy=augmentation_strategy,
            augmentation_threshold=augmentation_threshold,
            augmentation_budget=augmentation_budget,
            aug_per_source_budget=aug_per_source_budget,
            forced_augmentations=forced_augmentations,
            candidate_ranking=candidate_ranking,
            lower_is_better=lower_is_better,
            # The baselines keep the dataset metric's own direction even when
            # lower_is_better has been flipped for a blend. Added 2026-09-10.
            baselines_lower_is_better=_baselines_lower_is_better,
            fold_reps=fold_reps,
            precomputed_folds=precomputed_folds,
            cv_splitter=cv_splitter,
            score_on_noisy_labels=score_on_noisy_labels,
            metric_name=_metric_name_str,
            task_type=task_type,
            objective=objective,
            train_labels=_train_labels,
            row_index=row_index,
            structural_pairs=structural_pairs,
            input_kind=input_kind,
            tabular_transformation=tabular_transformation,
            label_horizon=label_horizon,
            prep_factory=_prep_factory,
        )
        all_results.extend(refinement_results)
        # Persist refinement rows to the DB too (they run AFTER _run_search has
        # closed its handle). Each carries its own step_size — a config column —
        # so they never collide with their phase-1 siblings. Finite-score guard
        # mirrors the main loop (NaN configs re-attempt next run).
        if result_db_identity is not None and refinement_results:
            from .result_cache import ResultCache as _ResultCache
            _ref_rows = [
                _result_to_db_row(result_db_identity, _r, _metric_name_str,
                                  result_db_config_const, result_db_rep_pool)
                for _r in refinement_results
                if _r.get('score_mean') is not None
                and np.isfinite(_r.get('score_mean'))
            ]
            if _ref_rows:
                with _ResultCache(_ds_cache, cache_dir=cache_dir) as _ref_db:
                    _ref_db.upsert_rows(_ref_rows)

    # --- Aggregate ---
    agg = _aggregate_results(all_results, baselines, lower_is_better, dimension_tiers)

    # --- Extract full-data factory embeddings ---
    finetuned_embeddings = None
    if rep_factories:
        finetuned_embeddings = _extract_full_embeddings(
            rep_factories, labels, verbose
        )

    # --- Per-model fitted results ---
    fitted_results = {}
    if return_fitted and agg['best_by_model']:
        if verbose:
            print(f"\nFitting best configs on full data ({len(agg['best_by_model'])} models)...")
        for model_name, best_r in agg['best_by_model'].items():
            try:
                fitted_results[model_name] = _compute_fitted_result(
                    base_reps, labels, best_r['blueprint'], weight_method,
                    augmentations=augmentations,
                    augmentation_strategy=augmentation_strategy,
                    augmentation_threshold=augmentation_threshold,
                    augmentation_budget=augmentation_budget,
                    aug_per_source_budget=aug_per_source_budget,
                    forced_augmentations=forced_augmentations,
                    candidate_ranking=candidate_ranking,
                    finetuned_embeddings=finetuned_embeddings,
                    lower_is_better=lower_is_better,
                    objective=objective,
                    is_clf=(task_type == 'classification'),
                    # Full-data refit: `groups` is find_best_hybrid's own
                    # parameter, already length-checked against n_samples
                    # above, and base_reps here is the full dataset — so the
                    # rows line up.
                    groups=groups,
                    # The real estimator and the real metric, so the refit
                    # reproduces the recipe the search selected instead of an
                    # internal-evaluator r2 stand-in. Under a geometry
                    # objective no model is fitted at all, so pass neither —
                    # a model without a metric marks every allocation
                    # infeasible.
                    model=(None if _is_geometry_objective(objective)
                           else resolved_models.get(model_name)),
                    metric_fn=(None if _is_geometry_objective(objective)
                               else metric_fn),
                    input_kind=input_kind,
                    label_horizon=label_horizon,
                    dataset_name=dataset_name,
                )
            except Exception as e:
                if verbose:
                    print(f"  WARNING: fitted result for {model_name} failed: {e}")


    # --- Resolve metric name for display ---
    metric_name = metric if isinstance(metric, str) else 'custom'
    if _blend_needs_model(objective):
        # The flag was flipped to False above, because the winner is picked on
        # the blend. The NAME has to move with it. Left as 'rmse' it said
        # lower-is-better while the flag said the opposite, and every reader
        # that cross-checks the two -- build_fold_reselection_input in
        # tests/experiments/_shared.py, fold_reselection beside it -- refused the
        # search outright. nested_cv_evaluate has renamed it at the same moment
        # it flips the flag since 2026-09-04; this path had not. Same name
        # nested_cv_evaluate and the cache filenames use, so a blend search and
        # its cached copy still agree. Added 2026-09-17.
        metric_name = _objective_metric_name(objective)
    actual_folds = n_folds if n_folds is not None else DEFAULT_N_FOLDS

    # --- Build per-rep best baseline scores (for Blueprint.rep_scores) ---
    # For each rep, take its best score across models (direction-aware).
    # Stored in "higher is better" convention (negated for lower-is-better
    # metrics) to match what _evaluate_allocation returns.
    #
    # These are measured over EVERY row the search ran on. apply_blueprint no
    # longer feeds them to a labelled rebuild — a fold that did would set its
    # budget split from a number that saw its own held-out rows. They are kept
    # as provenance, and used for one thing: a rebuild on unlabelled rows,
    # where nothing can be scored.
    _rep_best = {}
    for rep_name, model_scores in baselines.items():
        vals = [v for k, v in model_scores.items()
                if k not in _BASELINE_NON_SCORE_KEYS
                and isinstance(v, (int, float)) and np.isfinite(v)]
        if vals:
            raw_best = float(min(vals) if _baselines_lower_is_better
                             else max(vals))
            _rep_best[rep_name] = (-raw_best if _baselines_lower_is_better
                                   else raw_best)

    # --- Populate Blueprint reproducibility fields ---
    for r in all_results:
        bp = r['blueprint']
        bp.n_folds = actual_folds
        bp.seed = seed
        bp.metric = metric_name
        bp.task_type = task_type
        bp.lower_is_better = lower_is_better
        bp.input_kind = input_kind
        bp.tabular_transformation = tabular_transformation
        # Attach per-rep scores for the reps in this blueprint
        bp.rep_scores = {rn: _rep_best[rn] for rn in bp.reps if rn in _rep_best}

    search_result = SearchResult(
        best_by_model=agg['best_by_model'],
        best_by_dimension=agg['best_by_dimension'],
        best_by_budget=agg['best_by_budget'],
        best_by_model_budget=agg['best_by_model_budget'],
        performance_matrix=agg['performance_matrix'],
        baselines=baselines,
        all_results=all_results,
        metric_name=metric_name,
        lower_is_better=lower_is_better,
        fitted_results=fitted_results,
        finetuned_embeddings=finetuned_embeddings,
        dataset_name=dataset_name,
        importance_cache=_imp_cache,
        alloc_cache=_alloc_cache,
        baseline_fold_scores=baseline_fold_scores,
        tuned_models=(dict(resolved_models) if tune else {}),
        tune=bool(tune),
        tune_n_iter=int(tune_n_iter),
        tune_knn_k=bool(tune_knn_k),
        # 8 hex of the training label column, or None when the search ran on
        # the dataset's own labels. n15 asserts its drawn column against this.
        train_labels_id=_train_labels_id,
        fold0_pruned=bool(_fold0_pruned),
        config_failures=list(_config_failures),
        input_kind=input_kind,
        tabular_transformation=tabular_transformation,
    )

    # --- Print per-model-budget summary (primary selection unit) ---
    if verbose and agg['best_by_model_budget']:
        model_names = sorted(agg['best_by_model_budget'].keys())
        budget_values = sorted(set(
            bgt for mb in agg['best_by_model_budget'].values() for bgt in mb.keys()))
        print(f"\nBest features per model x budget ({metric_name}):")
        header = f"  {'model':<12s}" + "".join(f"  b={b:<5d}" for b in budget_values)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for mname in model_names:
            parts = [f"  {mname:<12s}"]
            for bgt in budget_values:
                r = agg['best_by_model_budget'][mname].get(bgt)
                if r:
                    parts.append(f"  {r['score_mean']:.4f}")
                else:
                    parts.append(f"  {'—':>6s}")
            print("".join(parts))

    # --- How the winner actually split the budget -------------------------
    # The question the whole hybrid rebuild turns on, and until now unanswerable
    # from a real run: which representations fed the hybrid, how many features
    # each got, and whether the best one was cut to dust. On a large pool of
    # near-tied representations a proportional split hands the best one a
    # handful of features out of the whole budget and everything else two or
    # three — nothing raises, nothing warns, and the recipe reads normal.
    # Earlier blueprints recorded the requested allocation, which could
    # exceed the number selected. Keep those counts distinct in the log.
    if verbose and agg['best_by_model']:
        for mname in sorted(agg['best_by_model']):
            _bp = agg['best_by_model'][mname].get('blueprint')
            _apf = getattr(_bp, 'allocation_per_fold', None) or {}
            _first = min(_apf) if _apf else None
            _f0 = _apf.get(_first)
            if not _f0:
                continue
            _used = {k: v for k, v in _f0.items() if v > 0}
            if not _used:
                continue
            _tot = sum(_f0.values())
            _kind = 'selected' if getattr(_bp, 'allocation_is_selected', False) else 'recorded allocation'
            _added = sum(len(v) for v in ((getattr(_bp, 'kept_augmentations', None)
                                            or {}).get(_first) or {}).values())
            _rank = sorted(_used.items(), key=lambda kv: -kv[1])
            _top = ', '.join(f'{k}={v}' for k, v in _rank[:4])
            _share = (100.0 * _rank[0][1] / _tot) if _tot else 0.0
            print(f"  budget split [{mname}, {_bp.allocation_method}, "
                  f"budget {_bp.budget}]: {_kind} {_tot} original features across "
                  f"{len(_used)} of {len(_f0)} representations; the largest "
                  f"share is {_rank[0][1]} ({_share:.0f}%). {_top}"
                  + (' ...' if len(_rank) > 4 else '')
                  + f" | {_added} augmentation features")

    # --- Persistence ---
    # The per-config rows were already written to the per-dataset SQLite store
    # inside _run_search (including the two-phase refinement rows below). There
    # is no monolithic-pickle save.

    # End-of-run cache observability. Always print so cache hit/miss is visible
    # in SLURM logs.
    _s = _CACHE_STATS
    if any(_s.values()):
        print(f"[cache] {_cache_stats_summary()}")

    return search_result


# =============================================================================
# PUBLIC API: APPLY A PUBLISHED BLUEPRINT
# =============================================================================

def restrict_to_rep_count(reps, blueprint, scores=None, *, context=''):
    """The representations a recipe was searched over, when it used fewer
    than the whole pool. Returns (reps kept, note or None).

    DEFAULT_REP_COUNTS is a searched axis: a configuration can win on the top
    2, 3 or 5 representations of the pool, ranked by that fold's allocation
    scores, and is stored with rep_count=N. build_fold_hybrid rebuilt that
    subset (since 2026-09-18); apply_blueprint and the whole-data builders in
    _shared did not, so such a recipe was rebuilt over every representation --
    different features from the configuration that won, under its name. Found
    2026-10-02 when two different stored recipes rebuilt to the same matrix.

    Ranked the way build_fold_hybrid ranks: `scores` when the caller has this
    fold's allocation scores, else blueprint.rep_scores (the search's own,
    carried on the recipe). Score first, then name. No silent fallback: a
    recipe that asks for N and cannot be ranked raises.
    """
    rc = getattr(blueprint, 'rep_count', None)
    if rc is None or int(rc) >= len(reps):
        return reps, None
    rc = int(rc)
    src = 'fold_alloc_scores' if scores else 'blueprint.rep_scores'
    scores = scores or getattr(blueprint, 'rep_scores', None)
    if not scores:
        raise ValueError(
            f"{context}: the recipe was searched over {rc} of the pool's "
            f"representations (rep_count={rc}) and no allocation scores are "
            f"available to say which {rc}. Rebuilding on all {len(reps)} "
            f"would give a different hybrid from the one that won.")
    have = [r for r in reps if r in scores]
    if len(have) < rc:
        raise ValueError(
            f"{context}: the recipe asks for {rc} representations and only "
            f"{len(have)} of the {len(reps)} given carry a score ({src}).")
    ranked = _view_order.ranked(have, scores, by_name=True)
    keep = set(ranked[:rc])
    return ({k: v for k, v in reps.items() if k in keep},
            {'rep_count_applied': rc, 'rep_count_ranked_by': src,
             'rep_count_kept': sorted(keep)})


def apply_blueprint(
    base_reps: Dict[str, np.ndarray],
    blueprint: Union[Blueprint, dict],
    labels: Optional[np.ndarray] = None,
    augmentations: Optional[Dict[str, np.ndarray]] = None,
    groups: Optional[np.ndarray] = None,
    model=None,
    metric_fn=None,
    lower_is_better: Optional[bool] = None,
    row_index: Optional[np.ndarray] = None,
    structural_pairs: Optional[dict] = None,
    is_clf: bool = False,
    # How many periods the label horizon reaches over, and the dataset's name.
    # Per-time-step input (read off the blueprint's own `input_kind`) carves
    # create_hybrid's internal holdout walk-forward and takes the horizon as
    # the gap; the horizon is not on the Blueprint, so a per-time-step rebuild
    # passes it here. None is refused for per-time-step input rather than
    # guessed, and is what every vector rebuild gets.
    label_horizon: Optional[int] = None,
    dataset_name: Optional[str] = None,
) -> Tuple[np.ndarray, dict]:
    """Create a hybrid representation from a published blueprint.

    This is the user-facing "product" entry point.  Given a blueprint
    (from a search, JSON lookup, or the registry), produce the hybrid
    feature matrix.  No search is performed — the blueprint specifies
    exactly which allocation, importance method, evaluator, and budget
    to use.

    Each rebuild scores the representations on the rows it is given, so the
    budget split for a fold comes from that fold's own rows. A blueprint's
    stored rep_scores are never read here: they are provenance.

    Args:
        base_reps: {rep_name: np.ndarray} feature matrices.
            Must contain at least the reps listed in blueprint.reps.
        blueprint: A Blueprint instance or dict (from Blueprint.to_dict() / JSON).
        labels: Target values.  REQUIRED.  They score each representation's
            share of the budget on these rows and they choose the features
            inside each representation.  None is refused: there was a
            no-labels branch until 2026-09-10 and it did not do what its
            comment claimed — see the raise below.  For unlabelled molecules,
            reuse the columns a labelled fit chose:
            kirby.hybrid.apply_feature_selection(new_reps, feature_info).
        augmentations: Optional augmentation reps.
        groups: Group labels (n_samples,) for create_hybrid's INTERNAL
            train/validation split.  Must be aligned with the rows of
            base_reps.  When omitted, create_hybrid falls back to a random
            20% split, so a scaffold-grouped dataset is rebuilt under a
            different split than _run_search used (it passes groups[train_idx]
            per fold).  Pass the same groups slice the search saw; None only
            when the dataset genuinely has none.  Every recipe consults the
            split now that each rebuild scores its own representations, so this
            is no longer confined to the greedy allocators and to augmentation.
            create_hybrid only takes its group-aware branch when the array
            holds >= 2 distinct groups.
        model: The downstream estimator INSTANCE this rebuild is for (not a
            factory).  _run_search passes the real model into create_hybrid, so
            every greedy allocation trial and every augmentation keep/drop
            during the SEARCH was scored by fitting that model and calling
            metric_fn.  Omitting it here does not lose a little precision — it
            scores those with internal_evaluator on r2_score / accuracy_score
            instead, and it silently resolves internal_evaluator='match' (the
            Blueprint default) to 'lightgbm'.  Requires metric_fn.  The budget
            split itself is scored by internal_evaluator whether or not a model
            is given — see _score_rep_for_budget in hybrid.py.
        metric_fn: The dataset's real metric, called as metric_fn(y_true,
            y_pred).  Only consulted when `model` is also given.
        lower_is_better: Direction for metric_fn.  None (default) takes the
            direction off the blueprint, which is the metric the search used.
            Pass explicitly only when metric_fn is not the blueprint's metric —
            a wrong direction silently inverts every accept decision.

    Returns:
        (X_hybrid, feature_info) — same contract as create_hybrid().
    """
    from kirby.hybrid import create_hybrid

    if isinstance(blueprint, dict):
        blueprint = Blueprint.from_dict(blueprint)

    # Filter base_reps to only the reps in the blueprint
    bp_reps = {k: base_reps[k] for k in blueprint.reps if k in base_reps}
    missing = set(blueprint.reps) - set(bp_reps)
    if missing:
        raise ValueError(
            f"base_reps is missing representations required by the blueprint: "
            f"{sorted(missing)}")

    # The recipe's representation count (restrict_to_rep_count, 2026-10-02).
    bp_reps, _rc_note = restrict_to_rep_count(bp_reps, blueprint,
                                              context='apply_blueprint')

    n_samples = next(iter(bp_reps.values())).shape[0]

    # A misaligned groups array would silently produce the WRONG internal
    # split (e.g. whole-dataset groups handed to a per-fold train slice).
    # Fail loudly instead.
    if groups is not None:
        groups = np.asarray(groups).ravel()
        if len(groups) != n_samples:
            raise ValueError(
                f"apply_blueprint: groups length ({len(groups)}) != number of "
                f"rows in base_reps ({n_samples}). Pass the groups slice that "
                f"matches the rows you are rebuilding on.")

    # create_hybrid's model branch scores with metric_fn(y_val, y_pred) and its
    # except clause swallows TypeError, so a model with no metric_fn would mark
    # EVERY allocation infeasible (-inf) in silence rather than raising.
    if model is not None and metric_fn is None:
        raise ValueError(
            "apply_blueprint: model was given without metric_fn. create_hybrid "
            "scores the model branch with metric_fn(y_val, y_pred) and treats "
            "the resulting TypeError as an infeasible allocation, so pass both "
            "or neither.")

    # Direction defaults to the blueprint's own metric direction — the metric
    # the search itself used. Pass it explicitly only when metric_fn is not the
    # blueprint's metric: a wrong direction silently inverts every accept.
    if lower_is_better is None:
        # Resolve from the blueprint's own metric NAME first, and fall back to
        # its stored flag only when the name is not a builtin. apply_blueprint
        # accepts a plain dict (Blueprint.from_dict above), and from_dict drops
        # any key the dataclass does not declare, so a dict written without
        # 'lower_is_better' used to arrive here as False = higher-is-better and
        # invert every accept on an rmse dataset with nothing raising. Same
        # resolution order as hr_direction. Fixed 2026-09-10 (metric-direction audit).
        # EXCEPT under a blend containing 'predictive'. There the search fits
        # the model with the dataset's own metric but picks the winner on a
        # weighted mean of correlations, which is always higher-is-better, so it
        # sets lower_is_better=False while the metric NAME stays 'rmse'. Reading
        # the name would rebuild in the opposite direction from the search that
        # chose the recipe. The blueprint's own flag is the one the search used.
        # Added 2026-09-13.
        _bp_metric = getattr(blueprint, 'metric', None)
        _bp_objective = getattr(blueprint, 'objective', 'predictive')
        if _blend_needs_model(_bp_objective):
            lower_is_better = bool(getattr(blueprint, 'lower_is_better', False))
        elif _bp_metric in BUILTIN_METRICS:
            lower_is_better = BUILTIN_METRICS[_bp_metric][1]
        else:
            lower_is_better = bool(getattr(blueprint, 'lower_is_better', False))

    if labels is None:
        # REFUSED since 2026-09-10. This branch used to hand create_hybrid an
        # all-zero label vector and force importance_method='lightgbm_gain',
        # under a comment saying variance selection would take over. It does
        # not: the precomputed scores replace the per-REPRESENTATION scores
        # that split the budget, and nothing replaces the per-FEATURE
        # importance. LightGBM fitted on a constant target returns 0.0 gain
        # for every feature (measured on caco2's pdv: all 50 scores equal,
        # and the label guess that hybrid.py ran until 2026-12-16 also read the
        # constant vector as a single class), so the top-k pick inside each
        # representation degenerates to
        # argsort of a tie — the FIRST columns by index. On caco2 that put the
        # budget on avalon, ecfp4, graph_kernel and atom_pair, where the same
        # recipe applied WITH labels puts it on mhg_gnn, grover and pdv.
        #
        # Applying a recipe to unlabelled molecules is a real use, and the
        # working path already exists: fit once on labelled rows, keep the
        # `feature_info` this function returns (or FittedResult.selected_indices
        # from find_best_hybrid(return_fitted=True)), then call
        # kirby.hybrid.apply_feature_selection(new_reps, feature_info). That
        # takes the SAME columns the fit chose, which is what a downstream
        # model trained on those columns requires. Re-selecting features on the
        # new rows would hand the model a different feature set whatever the
        # selection rule.
        raise ValueError(
            "apply_blueprint(labels=None) is refused: with no labels there is "
            "nothing to score features with, and the per-feature importance "
            "silently collapses to column order (LightGBM on a constant "
            "target returns 0.0 for every feature). To apply a recipe to "
            "unlabelled molecules, fit it once on labelled rows and reuse the "
            "columns: X, info = apply_blueprint(train_reps, bp, labels=y); "
            "X_new = kirby.hybrid.apply_feature_selection(new_reps, info, "
            "augmentations=new_augs) — pass the donor arrays too when the "
            "recipe admitted extra features, or the matrix comes back "
            "narrower than the fit.")
    importance_method = blueprint.importance_method

    # A top_k recipe that zeroes a representation moves its top columns into
    # the augmentation pool INSIDE create_hybrid, by writing them into this very
    # dict — and never removes them. Callers that hand the SAME augmentation
    # dict to several rebuilds (nested_cv_evaluate builds train_augs once per
    # outer fold and rebuilds every model against it) had model 2 rebuilt with
    # model 1's demoted representation already in the pool, so the result
    # depended on model ordering. Rebuild against a copy.
    if augmentations is not None:
        augmentations = dict(augmentations)

    kwargs = dict(
        base_reps=bp_reps,
        labels=labels,
        allocation_method=blueprint.allocation_method,
        budget=blueprint.budget,
        step_size=blueprint.step_size,
        importance_method=importance_method,
        internal_evaluator=blueprint.internal_evaluator,
        augmentations=augmentations,
        augmentation_strategy=blueprint.augmentation_strategy,
        # Without this the rebuild pools EVERY column of every augmentation
        # source instead of the top-N the search selected, so the honest
        # nested-CV arms scored a different feature set than the one chosen.
        # getattr guards blueprints unpickled from caches written before the
        # field existed (same guard as _shared.build_fold_hybrid).
        aug_per_source_budget=getattr(blueprint, 'aug_per_source_budget', None),
        forced_augmentations=getattr(blueprint, 'forced_augmentations', None),
        # Same guard: blueprints pickled before the field existed have no
        # attribute, and 0.0 reproduces the old accept-any-improvement rule.
        augmentation_margin=float(getattr(blueprint, 'augmentation_margin', 0.0) or 0.0),
        augmentation_fraction=getattr(blueprint, 'augmentation_fraction', None),
        # These four were missing until 2026-08-26 and each one silently
        # substituted create_hybrid's own default. Three of them
        # (candidate_ranking, augmentation_threshold, augmentation_budget) are
        # columns of the stored result's KEY, so a search that filed a row under
        # 'rf_importance' was rebuilt here under 'residual_correlation' with
        # nothing raising. Same shape as the 24 August grouping/model/metric
        # defect. Recipes pickled before the fields existed report the old
        # defaults, which is exactly what they ran under.
        candidate_ranking=getattr(blueprint, 'candidate_ranking',
                                  'residual_correlation'),
        augmentation_threshold=getattr(blueprint, 'augmentation_threshold', None),
        augmentation_budget=int(getattr(blueprint, 'augmentation_budget', 20)),
        aug_max_candidates=int(getattr(blueprint, 'aug_max_candidates', 50)),
        # Without this create_hybrid's internal train/val split falls back to
        # np.random.RandomState(42).permutation — a random 20% carve — while
        # _run_search built the same recipe under groups[train_idx]. Matters
        # for greedy/dominant_greedy allocation and for augmentation
        # strategies other than 'none'; a no-op for the precomputed-scores
        # top_k path below (see the `groups` docstring entry).
        groups=groups,
        # The search scores every greedy allocation trial and every
        # augmentation keep/drop with the REAL downstream model and the REAL
        # metric (_evaluate_hybrid_config passes model/metric_fn/lower_is_better
        # into create_hybrid). Omitting them here does not merely lose
        # precision — those decisions fall back to internal_evaluator on
        # r2_score/accuracy_score. It also changes which evaluator that is:
        # internal_evaluator='match' is the Blueprint default and resolves off
        # `model`, so with model=None it silently becomes 'lightgbm' whatever
        # the search matched it to. So a rebuild without these reproduces a
        # DIFFERENT recipe than the one the search selected, with nothing
        # raising.
        model=model,
        metric_fn=metric_fn,
        lower_is_better=lower_is_better,
        # Carried on the Blueprint since the geometry-objective work: a
        # blueprint searched under a geometry objective ranks allocations by
        # held-out SAC and fits no model at all. Rebuilding it under the
        # predictive default silently re-selects features by prediction.
        objective=getattr(blueprint, 'objective', 'predictive'),
        # A blueprint searched under 'struct_fid' (or a blend containing it)
        # splits its budget by MCS fidelity. Rebuilding without the pairs and
        # the whole-dataset row numbers raises instead of quietly splitting the
        # budget by something else.
        row_index=row_index,
        structural_pairs=structural_pairs,
        # Never passed until 2026-09-03, so a classification recipe was rebuilt
        # under regression scoring: the geometry components score class codes
        # as a continuous target and the augmentation accept/reject test picks
        # a regressor. No effect on a predictive rebuild that supplies model +
        # metric_fn, which never consults it.
        is_clf=is_clf,
        # The kind of input the recipe was searched on, read off the blueprint
        # so a rebuild carves its internal holdout the way the search did.
        # Per-time-step input carves walk-forward over the periods with the
        # label horizon as the gap; without this a rebuild took the first fold
        # of GroupKFold, which holds out the EARLIER periods and trains on the
        # later ones. The horizon is not on the Blueprint, so it is this
        # function's own argument and has no default.
        input_kind=getattr(blueprint, 'input_kind', INPUT_KIND_VECTOR),
        label_horizon=label_horizon,
        dataset_name=dataset_name,
    )

    # blueprint.rep_scores is NOT injected when labels are given.
    #
    # Those scores are each representation's best cross-validated score over
    # every row the search ran on, so a per-fold rebuild used to set that fold's
    # budget split from a number measured on the fold's own held-out rows. The
    # engine's own nested outer-fold rebuild had a second version of the same
    # problem: the inner search split each inner fold's budget by a score
    # measured on that inner fold's training rows, while the rebuild used one
    # mean taken across the whole inner search.
    #
    # Each fold now scores its own representations on its own training rows,
    # signed off 2026-09-04. It costs one internal-evaluator fit per
    # representation per rebuild.
    #
    # They are now injected NOWHERE. The one case that still injected them was
    # a rebuild with no labels at all, and that branch is refused above: the
    # scores fixed the budget split while the choice of features INSIDE each
    # representation fell back to column order, so the recipe was reproduced in
    # name only. `rep_scores` stays on the Blueprint as provenance — what each
    # representation scored on its own, over every row the search ran on.

    X_h, _finfo = create_hybrid(**kwargs)
    if _rc_note and isinstance(_finfo, dict):
        _finfo.update(_rc_note)
    return X_h, _finfo


def get_best_hybrid(
    dataset_name: str,
    model: str = 'rf',
    budget: Optional[int] = None,
    tier: str = 'general',
    aug_condition: str = 'uncapped',
    registry_path: Optional[str] = None,
    objective: Any = OBJECTIVE_PREDICTIVE,
) -> dict:
    """Look up the best published hybrid config for a dataset.

    Reads from the hybrid registry (populated by a precompute pass)
    and returns a self-contained dict with the blueprint, scores, and
    metric direction.

    This is the "product" lookup — one line to get the recommended hybrid
    configuration for any dataset KIRBy has been run on.

    Args:
        dataset_name: Dataset name as used in DATASET_REPS (e.g. 'caco2').
        model: Downstream model name (e.g. 'rf', 'lightgbm', 'knn').
        budget: Specific budget (None = best across all budgets for this model).
        tier: Rep tier ('general' or 'top').
        aug_condition: Augmentation condition ('none', 'uncapped', 'capped').
        registry_path: Override path to hybrid_registry.json.
        objective: Which search objective's hybrid to look up. Defaults to
            'predictive', which reads exactly what it always did. A geometry or
            blend objective reads a separate config key, because a hybrid chosen
            to make its distances track MCS distance is a different hybrid from
            one chosen to predict, and the two are scored on different
            quantities.

    Returns:
        Dict with keys:
          - 'blueprint': Blueprint instance (ready for apply_blueprint())
          - 'score_mean': float
          - 'score_std': float
          - 'metric': str (e.g. 'rmse', 'r2', 'ci')
          - 'lower_is_better': bool
          - 'budget': int
          - 'model': str
          - 'dataset': str
          - 'n_features': int

    Raises:
        KeyError if dataset/model/budget not found in registry.
    """
    import json as _json

    if registry_path is None:
        # Use the single _cache_base() helper instead of re-reading
        # KIRBY_CACHE_DIR inline, so this site can never drift from the rest
        # of the module's cache-root resolution. Behaviour-identical (same
        # env var, same ~/.cache/kirby default).
        reg_path = _cache_base() / 'hybrid_registry.json'
    else:
        reg_path = Path(registry_path)

    if not reg_path.exists():
        raise FileNotFoundError(
            f"Hybrid registry not found at {reg_path}. "
            f"Build the hybrid registry first.")

    registry = _json.loads(reg_path.read_text())

    if dataset_name not in registry:
        available = sorted(registry.keys())
        raise KeyError(
            f"Dataset '{dataset_name}' not in registry. "
            f"Available: {available}")

    ds_entry = registry[dataset_name]

    # The objective is part of the key, exactly as it is part of the cache tier
    # above (see the tier suffixing before _search_cache_path). 'predictive'
    # leaves the key untouched, so every registry written before objectives
    # existed reads back unchanged.
    _tier = tier
    if tier and objective and objective != OBJECTIVE_PREDICTIVE:
        _tier = f'{tier}__obj-{_objective_cache_token(objective)}'

    config_key = f"{_tier}/{aug_condition}"
    if config_key not in ds_entry.get('configs', {}):
        available = sorted(ds_entry.get('configs', {}).keys())
        raise KeyError(
            f"Config '{config_key}' not found for '{dataset_name}'. "
            f"Available: {available}")

    config_entry = ds_entry['configs'][config_key]

    # Each config carries its own metric. The dataset-level pair belongs to the
    # predictive objective and is the fallback for registries written before
    # per-config metrics existed. Reading the dataset-level metric for a
    # geometry config is what made a geometry precompute silently mis-rank every
    # predictive blueprint.
    metric_name = config_entry.get('_metric', ds_entry.get('metric'))
    lower_is_better = config_entry.get('_lower_is_better',
                                       ds_entry.get('lower_is_better'))
    if metric_name is None or lower_is_better is None:
        raise ValueError(
            f"'{dataset_name}/{config_key}' has no metric recorded. The "
            f"registry entry predates per-config metrics and no predictive run "
            f"has written the dataset-level pair. Re-run the precompute.")

    if model not in config_entry:
        available = sorted(k for k in config_entry if not k.startswith('_'))
        raise KeyError(
            f"Model '{model}' not found for '{dataset_name}/{config_key}'. "
            f"Available: {available}")

    model_entry = config_entry[model]

    if budget is not None:
        bgt_key = str(budget)
        if bgt_key not in model_entry:
            available = sorted(model_entry.keys(), key=int)
            raise KeyError(
                f"Budget {budget} not found for "
                f"'{dataset_name}/{config_key}/{model}'. "
                f"Available: {available}")
        best = model_entry[bgt_key]
    else:
        # Pick the best budget (direction-aware)
        candidates = list(model_entry.items())
        if lower_is_better:
            bgt_key, best = min(candidates, key=lambda kv: kv[1]['score_mean'])
        else:
            bgt_key, best = max(candidates, key=lambda kv: kv[1]['score_mean'])

    bp_dict = best.get('blueprint')
    if bp_dict is None:
        raise ValueError(
            f"No blueprint stored for '{dataset_name}/{config_key}/{model}/"
            f"{bgt_key}'. Cache may need rebuilding.")

    bp = Blueprint.from_dict(bp_dict)

    return {
        'blueprint': bp,
        'score_mean': best['score_mean'],
        'score_std': best.get('score_std', 0.0),
        'metric': metric_name,
        'lower_is_better': lower_is_better,
        'objective': (dict(objective) if isinstance(objective, dict)
                      else objective),
        'budget': int(bgt_key) if budget is None else budget,
        'model': model,
        'dataset': dataset_name,
        'n_features': best.get('n_features', 0),
    }


# =============================================================================
# NESTED CROSS-VALIDATION (HONEST EVALUATION)
# =============================================================================

@dataclass
class NestedCVResult:
    """Honest evaluation via nested cross-validation.

    The ONLY sanctioned way to compare a hybrid against base representations.

    Structure (this is the whole point — read it):

        outer group-aware CV over the dataset
        for each outer fold i:
            outer_test  = fold i                (the search NEVER sees this)
            outer_train = every other fold
            inner: find_best_hybrid(outer_train)   <- its own inner CV lives here
            hybrid arm:   blueprint picked on outer_train -> rebuilt on
                          outer_train -> scored on outer_test
            baseline arm: best single rep picked on outer_train (by the inner
                          search's own baselines) -> refit on outer_train ->
                          scored on outer_test
            every individual rep is ALSO scored on outer_test, for per-rep
            reporting (baselines are individual reps; never a mean of reps)
        report the mean across outer folds

    Both arms pay the identical held-out tax: each picks its winner using only
    outer_train, and is judged on an outer_test it never touched. That is what
    makes the delta meaningful. `bias` (search_mean - reselected_mean) is the
    selection-overfitting the old whole-dataset path was silently reporting.
    """
    # {model: {'hybrid_fold_scores', 'best_single_fold_scores', 'per_fold_delta',
    #          'hybrid_mean', 'hybrid_std', 'best_single_mean', 'best_single_std',
    #          'delta_mean_of_folds', 'n_paired_folds',
    #          'blueprints_per_fold', 'best_single_reps_per_fold',
    #          'search_mean', 'bias'}}
    by_model: Dict[str, dict]
    # EVERY rep scored individually on the outer test folds:
    # {model: {rep: {'fold_scores': [...], 'mean': float, 'std': float}}}
    baselines_by_model: Dict[str, Dict[str, dict]]
    metric_name: str
    lower_is_better: bool
    n_outer_folds: int
    # Per-(model, budget) honest scores, for experiments that report by budget.
    # {model: {budget: {'reselected_mean','reselected_std','fold_scores','search_mean','bias'}}}
    by_model_budget: Dict[str, Dict[int, dict]] = field(default_factory=dict)
    # The inner SearchResult from each outer fold, for inspection / blueprint
    # reporting (rep_sparsity, chosen reps, ...). One per outer fold.
    inner_searches: List[Optional[SearchResult]] = field(default_factory=list)
    # ---- the other two numbers, recorded for every winner since 2026-08-27 ---
    # Under a geometry objective no model decides the winner, so a prediction
    # score has to be fitted separately to put that hybrid on the same table as
    # a predictive-picked one. This names the metric that was used and its
    # direction. Under objective='predictive' both mirror metric_name /
    # lower_is_better, and side_predictive_* repeats the primary.
    side_metric_name: Optional[str] = None
    side_metric_lower_is_better: bool = False
    # {side_metric_name: {model: {budget: {'mean','fold_scores'}}}}
    by_model_budget_side: Dict[str, Dict[str, Dict[int, dict]]] = field(
        default_factory=dict)

    # ---- SearchResult-compatible views -------------------------------------
    # These deliberately mirror SearchResult's field names so existing reporting
    # code keeps working — but every number they return is the HONEST outer-fold
    # score, not the selection-leaked inner one. Swapping find_best_hybrid for
    # nested_cv_evaluate therefore upgrades a report in place.

    @property
    def best_by_model(self) -> Dict[str, dict]:
        """{model: {...}} with score_mean = the honest outer-fold hybrid score.

        `blueprint` is the winner from the FIRST outer fold that produced one —
        a representative, NOT "the" blueprint: nested CV legitimately picks a
        different recipe per outer fold. Use `blueprints_per_fold` when the
        per-fold identity matters (rep_sparsity, transfer, stability).

        The flat recipe fields (allocation_method / importance_method / budget /
        internal_evaluator / n_features) are ALSO surfaced, read off that
        representative blueprint, because every existing report reads them
        straight off a SearchResult row. They describe fold 0's winner only —
        the SCORE is the honest cross-fold mean, the RECIPE is representative.
        """
        out: Dict[str, dict] = {}
        for m, e in (self.by_model or {}).items():
            bps = [b for b in (e.get('blueprints_per_fold') or []) if b]
            bp = bps[0] if bps else None
            bpd = (bp.to_dict() if hasattr(bp, 'to_dict')
                   else (bp if isinstance(bp, dict) else {})) or {}
            out[m] = {
                'model': m,
                'score_mean': e['hybrid_mean'],
                'score_std': e['hybrid_std'],
                'fold_scores': e['hybrid_fold_scores'],
                'blueprint': bp,
                'blueprints_per_fold': e.get('blueprints_per_fold'),
                'search_mean': e.get('search_mean'),
                'bias': e.get('bias'),
                'allocation_method': bpd.get('allocation_method'),
                'importance_method': bpd.get('importance_method'),
                'internal_evaluator': bpd.get('internal_evaluator'),
                'budget': bpd.get('budget'),
                # The width recorded on the outer folds. None when no fold
                # scored — never silently substitute the requested budget,
                # which is what this used to do.
                'n_features': e.get('n_features'),
            }
        return out

    @property
    def baselines(self) -> Dict[str, Dict[str, float]]:
        """{rep: {model: honest mean}} — SearchResult.baselines shape."""
        out: Dict[str, Dict[str, float]] = {}
        for m, reps in (self.baselines_by_model or {}).items():
            for r, e in reps.items():
                out.setdefault(r, {})[m] = e['mean']
        return out

    @property
    def baseline_fold_scores(self) -> Dict[str, Dict[str, list]]:
        """{rep: {model: [per-outer-fold score]}} — SearchResult shape."""
        out: Dict[str, Dict[str, list]] = {}
        for m, reps in (self.baselines_by_model or {}).items():
            for r, e in reps.items():
                out.setdefault(r, {})[m] = e['fold_scores']
        return out

    @property
    def all_results(self) -> List[dict]:
        """Every config the INNER searches evaluated, across all outer folds.

        WARNING: these carry the inner search's own CV scores, which are
        selection-side diagnostics — NOT honest held-out scores. Use them for
        search-behaviour questions (which importance method wins, grid ANOVA),
        never as a reported hybrid performance number. For that, use
        best_by_model / by_model, which are scored on the untouched outer fold.

        Each row is tagged with 'outer_fold'.
        """
        rows: List[dict] = []
        for fold_i, s in enumerate(self.inner_searches or []):
            if s is None:
                continue
            for r in (s.all_results or []):
                rr = dict(r)
                rr['outer_fold'] = fold_i
                rows.append(rr)
        return rows

    @property
    def best_by_model_budget(self) -> Dict[str, Dict[int, dict]]:
        """{model: {budget: {'score_mean': honest, ...}}} — SearchResult shape."""
        out: Dict[str, Dict[int, dict]] = {}
        for m, bd in (self.by_model_budget or {}).items():
            out[m] = {}
            for b, e in bd.items():
                bp = e.get('blueprint')
                bpd = (bp.to_dict() if hasattr(bp, 'to_dict')
                       else (bp if isinstance(bp, dict) else {})) or {}
                out[m][b] = {
                    'model': m,
                    'score_mean': e['reselected_mean'],
                    'score_std': e['reselected_std'],
                    'fold_scores': e['fold_scores'],
                    'search_mean': e.get('search_mean'),
                    'bias': e.get('bias'),
                    # Recipe fields, mirroring a SearchResult row so per-budget
                    # reporting code (c06's capacity gradient) reads the same
                    # keys. Representative of one outer fold — see the note in
                    # nested_cv_evaluate.
                    'blueprint': bp,
                    'blueprints_per_fold': e.get('blueprints_per_fold'),
                    'allocation_method': bpd.get('allocation_method'),
                    'importance_method': bpd.get('importance_method'),
                    'internal_evaluator': bpd.get('internal_evaluator'),
                    'budget': bpd.get('budget', b),
                    # The per-budget arm records no rebuilt width, so there is
                    # nothing honest to put here. It used to repeat the budget,
                    # which reads as a measured column count.
                    'n_features': None,
                }
        return out

    def _bp_json(self, bp):
        if bp is None:
            return None
        return bp.to_dict() if hasattr(bp, 'to_dict') else bp

    def to_dict(self) -> Dict[str, Any]:
        """JSON-serialisable summary. Experiments dump this directly under the
        top-level key "nested_cv"."""
        by_model = {}
        for m, e in (self.by_model or {}).items():
            d = dict(e)
            d['blueprints_per_fold'] = [
                self._bp_json(b) for b in (e.get('blueprints_per_fold') or [])]
            by_model[m] = d
        return {
            'metric_name': self.metric_name,
            'lower_is_better': bool(self.lower_is_better),
            'n_outer_folds': int(self.n_outer_folds),
            'by_model': by_model,
            'baselines_by_model': self.baselines_by_model,
            'by_model_budget': {
                m: {str(b): self._budget_json(e) for b, e in bd.items()}
                for m, bd in (self.by_model_budget or {}).items()
            },
        }

    def _budget_json(self, e: dict) -> dict:
        """Serialise one by_model_budget entry (Blueprints -> dicts)."""
        d = dict(e)
        d['blueprint'] = self._bp_json(e.get('blueprint'))
        d['blueprints_per_fold'] = [
            self._bp_json(b) for b in (e.get('blueprints_per_fold') or [])]
        return d


def nested_cv_cache_namespace(fold_i: int, n_outer_folds: int, seed: int) -> str:
    """The cache namespace for one outer fold's inner search.

    SINGLE SOURCE OF TRUTH. nested_cv_evaluate and the precompute layer must
    agree on this string exactly, or precompute warms cache entries the
    experiment never reads and every fold recomputes from scratch.
    """
    return f'ocv{int(n_outer_folds)}f{int(fold_i)}s{int(seed)}'


def _require_label_horizon(search_kwargs: Dict[str, Any], where: str) -> int:
    """The label horizon in periods, refusing to stand in 0 for 'not told'.

    Brief section 2: "T: drop the training samples whose label reaches into the
    test period (one label horizon before each test fold). This applies at
    every walk-forward boundary, inner splits included." A horizon of 0 periods
    is a real value -- FI-2010's label is read within the same trading day --
    so 0 cannot be the error. Never having been given one is, and it used to
    become a gap of 0 at every boundary with nothing printed.
    """
    horizon = search_kwargs.get('label_horizon')
    if horizon is None:
        raise ValueError(
            f"{where} is per-time-step and was given no label_horizon. It is "
            f"the number of periods the label reaches over, and it is dropped "
            f"from the end of every training block. It comes from the loader "
            f"as data['label_horizon'] (tests/experiments/_shared.py builds it "
            f"into search_input_kwargs). There is no default: a silent gap of "
            f"0 periods lets training labels reach into the test period.")
    return int(horizon)


def nested_cv_outer_folds(
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    groups: Optional[np.ndarray],
    n_outer_folds: int,
    seed: int,
    task_type: str,
    # ⛔ KEYWORD-ONLY, and every argument added here must be. This function has
    # 59 call sites that pass base_reps, labels, groups, n_outer_folds, seed and
    # task_type POSITIONALLY; a seventh positional parameter would be filled by
    # whatever a caller happened to pass next.
    *,
    input_kind: str = INPUT_KIND_VECTOR,
    label_horizon: Optional[int] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The outer (train_idx, test_idx) splits used by nested_cv_evaluate.

    SINGLE SOURCE OF TRUTH — precompute calls this so it searches exactly the
    training subsets the experiment will later ask for.

    input_kind='per_time_step' gives walk-forward folds over the ordered
    periods, which arrive as `groups`, with `label_horizon` periods dropped
    from the end of each fold's training block. Both default to what every
    vector caller already gets.
    """
    splitter, use_groups = _make_cv_splitter(
        groups, n_outer_folds, seed, task_type=task_type,
        input_kind=input_kind, label_horizon=label_horizon)
    # A splitter reads only the row count off X, never its values. base_reps can
    # be empty when every representation is fitted per fold and arrives through
    # outer_rep_builders — a pool of similarity recipes has no whole-dataset
    # matrix at all — so fall back to a zero-column stand-in of the right
    # length rather than raising StopIteration on the empty dict.
    sample_X = (next(iter(base_reps.values())) if base_reps
                else np.empty((len(labels), 0)))
    split_args = (sample_X, labels, groups) if use_groups else (sample_X, labels)
    return list(splitter.split(*split_args))


def _outer_fit_score(X_train, y_train, X_test, y_test, model_name, task_type,
                     metric_fn, seed=42, objective: str = OBJECTIVE_PREDICTIVE,
                     train_groups=None, structural_pairs=None, test_idx=None,
                     test_groups=None, side_metric_fn=None, tuned_model=None,
                     tune_per_fold=False, tune_n_iter=20, train_groups_for_tune=None,
                     # What a placeholder model is built with (epochs, and the
                     # label horizon for a per-time-step network). Empty for
                     # every vector caller.
                     dataset_name=None,
                     model_settings=None, score_training=False):
    """Score a feature matrix on the held-out outer fold.

    For a predictive comparison, score_training also reports the fitted model's
    metric on the outer training samples after scoring the held-out samples.

    Scaler and imputation are fit on outer_train ONLY. A grid view arrives here
    already scaled and filled, under the policy of the model named in
    `model_name`: `nested_cv_evaluate` transforms the outer fold's views per
    model before the blueprint's features are gathered. This function took a
    `prep_factory` until 2026-12-16 and never used it, which read as though the
    rule were applied here.

    tuned_model: the estimator this outer fold's INNER search tuned, when the
    caller ran find_best_hybrid(tune=True) and kept it. None (the default)
    builds the untuned default from model_name, which is what every KIRBy
    number before 2026-09-03 used. Passing it is the only way a tuned
    hyperparameter reaches the honest held-out score.

    THREE NUMBERS ARE RECORDED FOR EVERY WINNER, WHICHEVER OBJECTIVE PICKED IT.
    Only one of them is the RETURNED score — the one the objective selects on,
    so delta_mean_of_folds stays single-valued and well-defined. The other two
    ride along in the returned metric dict:

      'predictive'      the dataset's own metric from a fitted model
      'readacross'      each held-out molecule's property predicted from its
                        five nearest neighbours, Spearman'd against truth,
                        scaffold-grouped, higher is better
      'struct_fidelity' Spearman between pairwise distance and MCS distance,
                        higher is better

    Before 2026-08-27 a predictive run recorded none of the geometry numbers and
    a geometry run fitted no model, so two objectives could never be compared on
    one table. That is what this records.

    objective='predictive' (default): fit `model_name` on outer_train, predict
    outer_test, score with metric_fn. RETURNS that score. The two geometry
    numbers are computed on the same held-out features and stored.

    objective='similarity': no downstream model decides the winner. The features
    were selected on outer_train (inside the blueprint rebuild); the GEOMETRY of
    the untouched outer fold is scored directly and RETURNED. `side_metric_fn`,
    when given, fits `model_name` on the same features so the dataset's own
    metric is stored alongside.

    'struct_fidelity' needs `structural_pairs` and `test_idx`, and is only
    present when statistically meaningful — >=10 pairs with both molecules in
    this fold. 'readacross' needs `test_groups`.

    Returns (score, metric_dict) — (nan, {}) when the model is unavailable or
    the fit fails. A side number that fails is omitted; it never fails the fold.
    """
    X_tr, X_te, _ = _scale_and_fill_fold(X_train, X_test)
    _is_clf = (task_type == 'classification')
    # The periods of the held-out rows, for a metric that cannot be scored
    # without them (the daily rank correlation). This function is not told the
    # kind of input -- it has no input_kind parameter and its callers pass none
    # -- so the test is on the metric itself: for per-time-step input
    # `test_groups` holds each held-out sample's period, because that is what
    # the walk-forward splitter was given. Every other metric leaves this None
    # and no context is opened, so the vector path is untouched.
    _test_periods = (test_groups
                     if (_metric_reads_period(metric_fn)
                         or (side_metric_fn is not None
                             and _metric_reads_period(side_metric_fn)))
                     else None)

    def _geometry_metrics():
        """The two geometry numbers on the held-out features. Never raises."""
        out = {}
        try:
            ra = _readacross_objective_score(
                X_te, y_test, test_groups, _is_clf, seed=seed)
            if np.isfinite(ra):
                out['readacross'] = float(ra)
        except Exception:
            pass
        try:
            if structural_pairs is not None and test_idx is not None:
                sfd = _structural_fidelity_scores(
                    X_te, test_idx, structural_pairs)
                sf = sfd['struct_fidelity']
                if np.isfinite(sf):
                    out['struct_fidelity'] = float(sf)
                # Reported beside it, never selected on. NaN rather than absent
                # would read as a computed value downstream, so an unavailable
                # size control (a pair file written before 2026-08-27 carries no
                # heavy-atom counts) leaves the key out entirely.
                sfc = sfd['struct_fidelity_size_controlled']
                if np.isfinite(sfc):
                    out['struct_fidelity_size_controlled'] = float(sfc)
        except Exception:
            pass
        return out

    if _is_geometry_objective(objective):
        metrics = _geometry_metrics()
        score = _geometry_primary(objective, metrics)
        # The dataset's own metric, so a geometry-picked hybrid can be put on
        # the same table as a predictive-picked one. Stored, never selected on.
        if side_metric_fn is not None:
            try:
                _sm = tuned_model if tuned_model is not None else get_model(
                    model_name, task_type, n_samples=len(y_train),
                    **(model_settings or {}))
                if _sm is not None:
                    _sm = deepcopy(_sm)
                    if tune_per_fold:
                        _sm = _tune_on_training_fold(
                            _sm, X_tr, y_train, task_type,
                            groups=train_groups, n_iter=tune_n_iter, seed=seed,
                            metric_fn=side_metric_fn)
                    _set_knn_k(_sm, len(y_train))
                    _fit_model(_sm, X_tr, y_train, groups=train_groups)
                    _yp = _predict_for_metric(_sm, X_te, side_metric_fn)
                    with _period_rows(_test_periods):
                        _sv = float(side_metric_fn(y_test, _yp))
                    if np.isfinite(_sv):
                        metrics['predictive'] = _sv
                    # Same fit, read as a correlation, so a geometry-picked
                    # hybrid can be compared with a blend on the blend's terms.
                    _sc = _prediction_correlation(y_test, _yp, task_type)
                    if np.isfinite(_sc):
                        metrics['predictive_corr'] = float(_sc)
            except Exception:
                pass
        return float(score), metrics

    model = tuned_model if tuned_model is not None else get_model(
        model_name, task_type, n_samples=len(y_train),
        **(model_settings or {}))
    if model is None:
        return float('nan'), {}
    m = deepcopy(model)
    if tune_per_fold:
        # The honest number: tune on the outer-TRAIN rows of the very matrix
        # scored on the outer test fold. The test fold is not seen here.
        m = _tune_on_training_fold(m, X_tr, y_train, task_type,
                                   groups=train_groups, n_iter=tune_n_iter,
                                   seed=seed, model_name=model_name,
                                   metric_fn=metric_fn)
    _set_knn_k(m, len(y_train))
    # train_groups keeps the neural models' internal early-stopping carve
    # group-aware inside the outer training set.
    _fit_model(m, X_tr, y_train, groups=train_groups)
    y_pred = _predict_for_metric(m, X_te, metric_fn)
    with _period_rows(_test_periods):
        score = float(metric_fn(y_test, y_pred))
    papers_auc = os.environ.get('KIRBY_PAPERS_RUN') and metric_fn is BUILTIN_METRICS['auc'][0]
    metrics = _compute_classic_metrics(m, X_te, y_test, y_pred, task_type,
                                       primary_auc=score if papers_auc else None)
    metrics['predictive'] = score
    # Recorded for EVERY winner, not only for blends: without it the pure
    # 'predictive' objective has no entry in the correlation column and cannot
    # be compared with a blend on the column the blend was scored in.
    _pc = _prediction_correlation(y_test, y_pred, task_type)
    if np.isfinite(_pc):
        metrics['predictive_corr'] = float(_pc)
    metrics.update(_geometry_metrics())
    if score_training:
        predictions = _predict_for_metric(m, X_tr, metric_fn)
        metrics['training_score'] = float(metric_fn(y_train, predictions))
    if _blend_needs_model(objective):
        # The winner was chosen on the blend, so the honest outer fold has to
        # report the blend. `score` above is the dataset's own metric and stays
        # in metrics['predictive'] as one of the four recorded numbers.
        score = _blend_score(objective, metrics)
    return float(score), metrics


def _inner_settings_by_fold(settings, search, count):
    """Restrict the search methods separately on each outer training fold."""
    if not isinstance(settings, (list, tuple)) or len(settings) != count:
        raise ValueError("Expected settings for each outer fold being evaluated")
    fields = ('allocation_methods', 'importance_methods', 'internal_evaluators', 'rep_counts')
    checked = []
    for i, values in enumerate(settings):
        if not isinstance(values, dict) or values.keys() != {*fields, 'cache_namespace'}:
            raise ValueError(f"Unexpected inner search settings for outer fold {i}")
        key = values['cache_namespace']
        if (not isinstance(key, str) or not key.isascii() or not key.replace('_', '').isalnum()
                or search.get('cache_namespace')):
            raise ValueError(f"Invalid search cache name for outer fold {i}")
        fold = {'cache_namespace': key}
        for field in fields:
            subset = values[field]
            if (not isinstance(subset, list) or not subset or any(type(v) not in (int, str, type(None)) for v in subset)
                    or subset != [v for v in search.get(field, ()) if v in subset]):
                raise ValueError(f"Check {field} for outer fold {i} against the search grid")
            fold[field] = list(subset)
        checked.append(fold)
    return checked


def nested_cv_evaluate(
    base_reps: Dict[str, np.ndarray],
    labels: np.ndarray,
    groups: Optional[np.ndarray] = None,
    *,
    n_outer_folds: int = 5,
    first_outer_folds: Optional[int] = None,
    seed: int = 42,
    verbose: bool = True,
    dataset_name: Optional[str] = None,
    structural_pairs: Optional[dict] = None,
    outer_rep_builders: Optional[Dict[str, Callable]] = None,
    outer_rep_builders_id: Optional[str] = None,
    score_selected_training: bool = False,
    inner_settings_by_fold: Optional[Sequence[dict]] = None,
    **search_kwargs,
) -> NestedCVResult:
    """Nested CV: the honest hybrid-vs-baseline comparison.

    For each outer fold: search on outer_train only, then score BOTH the winning
    hybrid AND the base representations on the untouched outer_test fold.

    Every inner search is cached under its own `cache_namespace` (one per outer
    fold). Without that, all outer folds map to the same cache filenames and
    evict each other — the metas are content-checked so nothing WRONG is served,
    but nothing is reused either. `dataset_name` itself is passed through intact
    so the per-dataset budget / model-skip policies still resolve.

    Args:
        base_reps: {rep_name: matrix}. Full dataset — this function does the
            slicing. Do NOT pre-slice.
        labels: Full label vector.
        groups: Group labels for group-aware splitting. Required (no random
            splits).
        n_outer_folds: Number of outer held-out folds (the layout).
        first_outer_folds: run only the first K folds of that layout. The
            fold layout, the fold ids and the search namespaces
            (nested_cv_cache_namespace(k, n_outer_folds, seed)) are those of
            the full layout; every per-fold list is K long.
        seed: Seed for the outer splitter.
        dataset_name: Registry name. Needed for caching.
        structural_pairs: Optional {'I','J','mcs'} arrays for objective=
            'similarity'. I/J are integer indices into the SAME row order as
            `base_reps`/`labels` (built from the identical prepared arrays);
            'mcs' is the paired MCS distance. When supplied, MCS structural
            fidelity is reported (as secondary metric 'struct_fidelity') on each
            outer test fold ALONGSIDE the primary read-across score. Passing
            pairs built from a DIFFERENT row order silently mis-scores — an
            assert on max index below guards the gross case. Ignored unless
            objective='similarity'.
        outer_rep_builders: {rep_name: builder} for representations that are FIT
            ON THE TRAINING LABELS and so cannot be precomputed once. Each is
            called ONCE PER OUTER FOLD as builder(train_idx, y_train) where
            train_idx are GLOBAL row numbers into labels/base_reps and y_train is
            labels[train_idx]. It must return the full-length (n_samples, width)
            matrix: rows outside train_idx are featurised USING ONLY what was fit
            on train_idx, exactly as a fitted transform is applied to held-out
            rows. This function then slices it for the fold like any other rep,
            so the outer test fold never informs its own features.
            Name collisions with base_reps raise. Width may differ between folds.
            `base_reps` may be empty when builders supply every representation.
            Nothing here reaches the INNER folds — a builder fit on outer-train is
            reused across all inner folds of that outer fold, which is honest for
            the outer score but leaks within the inner search. For a rep that must
            also be rebuilt per inner fold, use `rep_factories` instead.
        outer_rep_builders_id: Stable identifier for what `outer_rep_builders`
            computes, in the same spirit as `rep_factories_id`. Required whenever
            builders are passed and caching is on: builder output changes per fold
            and per code version, while the cache key sees only rep_names and
            rep_shapes, so without it a changed builder would silently serve a
            stale search. Folded into each fold's cache namespace. Bump it
            whenever the builder's computation changes.
        score_selected_training: For a predictive vector search, save the training
            score from the same fit as the held-out score in by_model_budget.
            Only the budget selected by inner validation gets a training score
            on that fold. This option does not enter the search.
        inner_settings_by_fold: Optional ordered subsets of allocation methods,
            importance methods, internal evaluators and representation counts.
            Supply a separate cache name for each training fold. The models,
            budgets, splits and metric are shared by all folds.
        **search_kwargs: Forwarded to find_best_hybrid (budgets, metric,
            task_type, augmentations, ...).

    Returns:
        NestedCVResult.
    """
    from kirby.hybrid import apply_feature_selection, apply_augmentation_selection

    objective = search_kwargs.get('objective', OBJECTIVE_PREDICTIVE)
    if isinstance(objective, dict):
        objective = _validate_blend_objective(objective)
        search_kwargs = dict(search_kwargs, objective=objective)
    _sim_mode = _is_geometry_objective(objective)
    # A blend that contains 'predictive' is neither: a model IS fitted, and its
    # prediction is then combined with the geometry numbers on the same rows.
    _blend_with_model = _blend_needs_model(objective)

    # Alignment contract for structural pairs (see docstring): I/J must index
    # the full base_reps/labels row order. Guard the gross mis-alignment case.
    # Checked whichever objective is running: since 2026-08-27 a predictive run
    # records MCS fidelity too, so mis-aligned pairs would mis-score it as well.
    if structural_pairs is not None:
        _n = len(labels)
        _maxij = max(int(np.max(structural_pairs['I'])),
                     int(np.max(structural_pairs['J'])))
        if _maxij >= _n:
            raise ValueError(
                f"structural_pairs index {_maxij} >= n_samples {_n}: pairs are "
                f"not aligned to base_reps/labels row order.")

    # Label-fitted representations (see docstring). Validated here rather than in
    # the fold loop so a bad call fails before any search runs.
    if outer_rep_builders:
        _clash = sorted(set(outer_rep_builders) & set(base_reps))
        if _clash:
            raise ValueError(
                f"outer_rep_builders name(s) {_clash} also in base_reps. A "
                f"builder REPLACES nothing — give it its own name or drop the "
                f"precomputed copy.")
        if search_kwargs.get('cache', True) and not outer_rep_builders_id:
            raise ValueError(
                "nested_cv_evaluate(outer_rep_builders=...) with cache=True "
                "requires outer_rep_builders_id=... The cache key sees only "
                "rep_names and rep_shapes, so a changed builder would serve a "
                "stale search. Pass a stable id and bump it when the builder's "
                "computation changes.")

    # metric is required here for the same reason it is required in
    # find_best_hybrid (2026-09-10): it decides what the stored score means and
    # which direction is better. Refused HERE as well as in the inner search,
    # because an inner raise is caught per outer fold and reported as "inner
    # search FAILED" on every fold instead of once, at the top, in the caller's
    # own words.
    #
    # A geometry objective is exempt, exactly as it is in find_best_hybrid: it
    # fits no downstream model, scores its own quantity, and picks its own side
    # metric a few lines below. A blend containing 'predictive' is not exempt.
    if not _sim_mode and search_kwargs.get('metric') is None:
        raise ValueError(
            "nested_cv_evaluate: metric= is required. It decides what every "
            "stored score MEANS and which direction is better. Pass the "
            "dataset's own metric; the experiment layer resolves it from the "
            "registry (tests/experiments/_shared._resolve_dataset_metric). "
            "Only a geometry objective ('similarity', 'struct_fid') may omit "
            "it.")

    # The dataset's own metric. Under a geometry objective it does not decide
    # any winner; it is fitted and recorded so a geometry-picked hybrid lands on
    # the same table as a predictive-picked one. Under 'predictive' it IS the
    # winner's score and metric_fn already carries it.
    _side_metric_fn = None
    _side_metric_name = None
    _side_lower_is_better = False
    if _sim_mode:
        # Geometry objective: no predictor and no metric_fn. Force the direction
        # explicitly rather than letting _resolve_metric guess.
        metric_fn, lower_is_better = None, False
        metric_name = _objective_metric_name(objective)
        _raw_metric = search_kwargs.get('metric')
        if isinstance(_raw_metric, str) and (
                _raw_metric in BUILTIN_METRICS
                and _raw_metric not in ('sac', 'readacross', 'struct_fidelity')):
            _side_metric_name = _raw_metric
        else:
            _side_metric_name = (
                'accuracy' if search_kwargs.get('task_type') == 'classification'
                else 'spearman')
        _side_metric_fn, _side_lower_is_better = _resolve_metric(
            _side_metric_name)
    else:
        metric = search_kwargs['metric']
        metric_fn, lower_is_better = _resolve_metric(metric)
        metric_name = metric if isinstance(metric, str) else 'custom'
        # Under 'predictive' the side prediction number IS the primary, so it
        # carries the primary's direction. rmse is lower-is-better.
        _side_metric_name = metric_name
        _side_lower_is_better = lower_is_better
        if _blend_with_model:
            # A blend containing prediction. metric_fn stays the dataset's own
            # metric — the model has to be fitted and turned into predictions —
            # but the WINNER is the blend, which is a weighted mean of three
            # correlations and always higher-is-better. Leaving lower_is_better
            # at the dataset metric's value would orient every paired delta
            # backwards on an RMSE dataset.
            lower_is_better = False
            metric_name = _objective_metric_name(objective)

    # Direction of the quantity SearchResult.baselines holds, which is NOT
    # always the direction the winner is scored in. Under a blend containing
    # prediction the baselines are still the dataset's own metric (RMSE, lower
    # is better) while `lower_is_better` was just flipped to False for the
    # blend. The best-single-representation comparator reads the baselines, so
    # using `lower_is_better` there took the max of a set of RMSEs and handed
    # the hybrid the WORST representation to beat. Geometry baselines are
    # read-across / MCS correlations, higher-is-better, and _sim_mode already
    # sets lower_is_better False — so this differs from `lower_is_better` only
    # under a model-bearing blend.
    _baselines_lower_is_better = (_side_lower_is_better if _blend_with_model
                                  else lower_is_better)

    task_type = search_kwargs.get('task_type')
    if task_type not in ('classification', 'regression'):
        raise ValueError(
            f"nested_cv_evaluate: task_type={task_type!r}. Must be "
            f"'classification' or 'regression'. Pass it explicitly.")

    full_augs = search_kwargs.get('augmentations', None)

    # Outer splits via the shared helper, so precompute warms exactly the
    # training subsets we ask for here.
    outer_folds = nested_cv_outer_folds(
        base_reps, labels, groups, n_outer_folds, seed, task_type,
        # Keyword-only there, and read out of search_kwargs here because
        # nested_cv_evaluate forwards everything else to find_best_hybrid.
        # Without this the outer splits of a per-time-step run would be built
        # by the vector splitter while the inner search used the other one.
        input_kind=search_kwargs.get('input_kind', INPUT_KIND_VECTOR),
        # None, not 0, when the caller never threaded it: _make_cv_splitter
        # refuses a per-time-step split with no gap rather than taking one of 0
        # periods, which brief section 2 calls a leak.
        label_horizon=search_kwargs.get('label_horizon'))
    n_layout = len(outer_folds)           # names the namespaces below

    # What the held-out refit of each outer fold needs for a per-series or
    # per-time-step view: the per-fold scaling and missing-value fill, and the
    # two settings a placeholder model is built with. Read out of
    # search_kwargs, the same dict the inner search is given, so the outer refit
    # and the inner search cannot be handed two different rules. All three stay
    # empty for vector input.
    _outer_input_kind = search_kwargs.get('input_kind', INPUT_KIND_VECTOR)
    if score_selected_training and (objective != OBJECTIVE_PREDICTIVE
                                    or _outer_input_kind != INPUT_KIND_VECTOR):
        raise ValueError('Selected training scores require a predictive vector search')
    # `dataset_name` is this function's OWN named parameter, so it is bound
    # there and never lands in `search_kwargs`. Reading it out of
    # `search_kwargs` gave None on every call, and None has no preprocessing
    # rule: every per-series and per-time-step nested-CV run raised
    # "None has no preprocessing rule" before the first search started.
    _outer_dataset = dataset_name
    _outer_prep_factory = (
        None if _outer_input_kind == INPUT_KIND_VECTOR
        else grid_preprocessing_factory(
            _outer_dataset,
            **(search_kwargs.get('preprocessing_settings') or {})))
    # HER FLAG FOR TRANSFORMATION INTO VECTORS, ON THE OUTER FOLD. With the
    # flag on, find_best_hybrid turns the one grid view into one vector view
    # per transformation of her table INSIDE ITSELF, so a blueprint it returns
    # names catch22, quant, tsfresh_all and the rest. This function's own
    # `base_reps` still holds the grid view and nothing else, so the held-out
    # rebuild raised "base_reps is missing representations required by the
    # blueprint" on every S->V and T->V outer fold and no hybrid score was ever
    # produced. The views are built here too, on THIS fold's training samples
    # and applied to the held-out ones -- the same factories, the same
    # arguments, so the outer fold's views are the inner search's views.
    _outer_tabular = bool(search_kwargs.get('tabular_transformation')) and \
        _outer_input_kind != INPUT_KIND_VECTOR
    _outer_t_factories: Dict[str, Callable] = {}
    _outer_grid_views: List[str] = []
    if _outer_tabular:
        _outer_grid_views = [k for k, v in base_reps.items()
                             if _is_grid_view(v)]
        _ots = dict(search_kwargs.get('transformation_settings') or {})
        _outer_t_factories = tabular_transformation_views(
            base_reps[_outer_grid_views[0]],
            input_kind=_outer_input_kind,
            max_feature_matrix_gb=_ots.pop('max_feature_matrix_gb', None),
            transformations=_ots.pop('transformations', None),
            task_type=task_type,
            prepare=fold_preprocessing_hook(
                grid_preprocessing_factory(
                    _outer_dataset,
                    **(search_kwargs.get('preprocessing_settings') or {}))
                if _outer_dataset else None, _outer_dataset),
            feature_names=_ots.pop('feature_names', None),
            n_jobs=int(_ots.pop('n_jobs', 1)),
            meta=_ots.pop('meta', None),
            verbose=bool(_ots.pop('verbose', verbose)))
    _outer_model_settings: Dict[str, Any] = {}
    # With the flag on the run is vector input with the vector defaults, and a
    # vector model's constructor takes neither of these.
    if _outer_input_kind != INPUT_KIND_VECTOR and not _outer_tabular:
        _outer_model_settings['epochs'] = search_kwargs.get('epochs')
        if _outer_input_kind == INPUT_KIND_PER_TIME_STEP:
            _outer_model_settings['label_horizon'] = _require_label_horizon(
                search_kwargs, 'the held-out refit')
    _outer_fold_extras = dict(dataset_name=_outer_dataset,
                              model_settings=_outer_model_settings)
    # What the two blueprint rebuilds below need. apply_blueprint reads the
    # kind of input off the blueprint itself and carves create_hybrid's
    # internal holdout walk-forward for per-time-step input, with the label
    # horizon as the gap; the horizon is not on the Blueprint, so it has to be
    # passed. Neither rebuild passed it, so every per-time-step outer fold
    # raised "per-time-step input needs label_horizon" and both the hybrid arm
    # and the per-budget arm were lost on every fold.
    # Empty for vector input, so a vector rebuild is called with exactly the
    # arguments it was called with before.
    _outer_blueprint_extras: Dict[str, Any] = {}
    if _outer_input_kind != INPUT_KIND_VECTOR:
        _outer_blueprint_extras['dataset_name'] = _outer_dataset
    if _outer_input_kind == INPUT_KIND_PER_TIME_STEP:
        _outer_blueprint_extras['label_horizon'] = _require_label_horizon(
            search_kwargs, "the outer fold's blueprint rebuild")
    if first_outer_folds and first_outer_folds < n_layout:
        outer_folds = outer_folds[:int(first_outer_folds)]
        if verbose:
            print(f"Nested CV: running outer folds 0..{len(outer_folds) - 1} "
                  f"of the {n_layout}-fold layout")
    n_outer = len(outer_folds)
    if inner_settings_by_fold is not None:
        inner_settings_by_fold = _inner_settings_by_fold(inner_settings_by_fold, search_kwargs, n_outer)

    # {model: [per-outer-fold score]}
    hybrid_folds: Dict[str, List[Optional[float]]] = {}
    # Every OTHER number the hybrid scored on each outer test fold, whichever
    # objective picked it: {side_metric_name: {model: [per-outer-fold score]}}.
    # Keys are 'predictive', 'readacross', 'struct_fidelity'. A key is absent
    # when that quantity was not computable (no MCS pairs, no groups). This is
    # what lets two objectives be compared on one table.
    hybrid_side_folds: Dict[str, Dict[str, List[Optional[float]]]] = {}
    single_folds: Dict[str, List[Optional[float]]] = {}
    single_reps: Dict[str, List[Optional[str]]] = {}
    blueprints: Dict[str, List[Optional[dict]]] = {}
    search_means: Dict[str, List[float]] = {}
    # {model: {rep: [per-outer-fold score]}}
    per_rep: Dict[str, Dict[str, List[Optional[float]]]] = {}
    # One entry per outer fold whose inner search raised. All folds failing is
    # a crash, not a null result — see the guard after the fold loop.
    inner_failures: List[str] = []
    # {side_metric_name: {model: {rep: [per-outer-fold score]}}} — the same three
    # numbers as hybrid_side_folds, for every individual representation.
    per_rep_side: Dict[str, Dict[str, Dict[str, List[Optional[float]]]]] = {}
    # {model: {budget: [per-outer-fold score]}} and inner counterpart
    budget_folds: Dict[str, Dict[int, List[Optional[float]]]] = {}
    budget_training: Dict[str, Dict[int, List[Optional[float]]]] = {}
    # {side_metric_name: {model: {budget: [per-outer-fold score]}}}
    budget_side: Dict[str, Dict[str, Dict[int, List[Optional[float]]]]] = {}
    budget_search: Dict[str, Dict[int, List[float]]] = {}
    # {model: {budget: [per-outer-fold Blueprint]}} — the recipe each outer fold
    # picked AT that budget. Reporting code needs the recipe fields
    # (importance/allocation) alongside the honest score.
    budget_bps: Dict[str, Dict[int, List[Optional[Blueprint]]]] = {}
    budget_widths: Dict[str, Dict[int, dict]] = {}
    inner_searches: List[Optional[SearchResult]] = []
    hybrid_failures: List[Tuple[str, int, str]] = []
    # (model, rep, outer fold, message) for every baseline arm that raised.
    baseline_failures: List[Tuple[str, str, int, str]] = []
    # {model: [per-outer-fold hybrid width]} — the real column count.
    hybrid_widths: Dict[str, List[Optional[int]]] = {}
    # {model: [per-outer-fold width of the representation it was compared to]}.
    single_widths: Dict[str, List[Optional[int]]] = {}

    def _slot(d, model, default):
        if model not in d:
            d[model] = [default] * n_outer
        return d[model]

    for fold_i, (tr, te) in enumerate(outer_folds):
        if verbose:
            print(f"\n{'=' * 60}")
            print(f"Nested CV outer fold {fold_i + 1}/{n_outer} "
                  f"(train={len(tr)}, test={len(te)})")
            print(f"{'=' * 60}")

        y_train, y_test = labels[tr], labels[te]

        # A label-fitted rep cannot be precomputed once for the whole dataset —
        # doing so would fit on rows it is later scored on. Build it here, from
        # THIS fold's training rows only, then slice it like any other rep. The
        # builder sees global row numbers because it closes over full-length
        # sequence/SMILES lists, the same contract rep_factories uses.
        fold_reps = dict(base_reps)
        if outer_rep_builders:
            _n_rows = len(labels)
            for _name, _build in outer_rep_builders.items():
                _mat = np.asarray(_build(np.asarray(tr), y_train))
                if _mat.ndim != 2 or _mat.shape[0] != _n_rows:
                    raise ValueError(
                        f"outer_rep_builders[{_name!r}] returned shape "
                        f"{_mat.shape} on outer fold {fold_i}; expected "
                        f"({_n_rows}, width) — the FULL dataset, not the "
                        f"training subset. nested_cv_evaluate does the slicing.")
                fold_reps[_name] = _mat
            if verbose:
                print(f"  built {len(outer_rep_builders)} label-fitted rep(s) on "
                      f"{len(tr)} training rows: "
                      + ', '.join(f'{k}={fold_reps[k].shape[-1]}d'
                                  for k in outer_rep_builders))

        # The flag's vector views of this outer fold. Each factory takes the
        # training rows, the held-out rows and the training labels and answers
        # the two halves -- the same call the inner search makes -- so every
        # label-reading transformation (tsfresh's selected features, the lagged
        # targets) is fitted on this fold's training samples only. The two
        # halves are put back into one full-length matrix because the slicing
        # below is shared with every other representation; `tr` and `te` are
        # complementary, so every row is written exactly once. A view that is
        # too large or that returns no features is left out, and the rebuild
        # fails loudly if a blueprint names it.
        if _outer_t_factories:
            _n_rows = len(labels)
            _built, _lost = [], []
            for _name, _f in _outer_t_factories.items():
                try:
                    _tr_f, _te_f = _f(np.asarray(tr), np.asarray(te), y_train)
                except Exception as _t_err:
                    _lost.append(f'{_name}: {_t_err}')
                    continue
                _full = np.empty((_n_rows, int(_tr_f.shape[1])),
                                 dtype=_tr_f.dtype)
                _full[np.asarray(tr)] = _tr_f
                _full[np.asarray(te)] = _te_f
                fold_reps[_name] = _full
                _built.append(f'{_name}={_full.shape[-1]}d')
            for _g in _outer_grid_views:
                fold_reps.pop(_g, None)
            if verbose:
                print(f"  transformation into vectors, outer fold {fold_i}: "
                      + ', '.join(_built))
                for _why in _lost:
                    print(f"    not built — {_why}")

        train_reps, test_reps = {}, {}
        for name, view in fold_reps.items():
            train_reps[name], test_reps[name] = _training_split(view, tr, te)
        # A per-series or per-time-step view is scaled and filled on this OUTER
        # fold's training samples, before the inner search splits it again and
        # before the blueprint's features are gathered. The inner search then
        # finds its views already scaled, and its own per-fold fit on them is
        # idempotent in the only thing that matters here: it never reads a
        # sample outside the fold it is fitted on. A vector view is untouched.
        _outer_preps, _ = fit_fold_preprocessing(
            train_reps, prep_factory=_outer_prep_factory,
            dataset_name=_outer_dataset)
        # WHICH MISSING VALUES EACH MODEL IS HANDED IS THAT MODEL'S OWN
        # DECISION, out here as well as inside the search. This call used to
        # pass no model name at all, so `missing_policy_for_model(None)` gave
        # MISSING_FILLED to all four placeholder models and the per-time-step
        # LightGBM -- the one model brief line 102 exists for, whose source
        # hands a NaN to its own tree (03 section 15, Qlib and the corporate
        # bonds) -- was refitted on the held-out fold with every missing value
        # replaced. The inner search has passed `model_name` since the
        # preprocessing was written (`transform_fold_views(..., model_name=...)`
        # in _evaluate_hybrid_config), so the two disagreed. `_outer_views_for`
        # below hands each model in `models_here` its own policy, off this one
        # fitted object and with nothing gathered.
        _outer_raw_train, _outer_raw_test = train_reps, test_reps
        if _outer_preps:
            train_reps = transform_fold_views(train_reps, _outer_preps)
            test_reps = transform_fold_views(test_reps, _outer_preps)
        _outer_views_by_policy: Dict[str, Tuple[dict, dict]] = {}

        def _outer_views_for(_model_name):
            """This outer fold's views under `_model_name`'s own policy."""
            if not _outer_preps:
                return train_reps, test_reps
            from .timeseries.preprocess import missing_policy_for_model
            _policy = missing_policy_for_model(_model_name)
            if _policy not in _outer_views_by_policy:
                _outer_views_by_policy[_policy] = (
                    transform_fold_views(_outer_raw_train, _outer_preps,
                                         model_name=_model_name),
                    transform_fold_views(_outer_raw_test, _outer_preps,
                                         model_name=_model_name))
            return _outer_views_by_policy[_policy]

        train_groups = groups[tr] if groups is not None else None
        train_augs = ({k: v[tr] for k, v in full_augs.items()}
                      if full_augs else None)
        test_augs = ({k: v[te] for k, v in full_augs.items()}
                     if full_augs else None)

        inner_kwargs = dict(search_kwargs)
        if inner_settings_by_fold is not None:
            inner_kwargs.update(inner_settings_by_fold[fold_i])
        inner_kwargs['verbose'] = verbose
        inner_kwargs['augmentations'] = train_augs
        # Each outer fold searches a DIFFERENT training subset. Give each its
        # own cache namespace or they collide on one file and evict each other.
        _ns = nested_cv_cache_namespace(fold_i, n_layout, seed)
        # A label-fitted rep's VALUES change with the builder's code, but the
        # cache key sees only rep_names and rep_shapes (content hashes are
        # ignored — see _cache_lookup's ignore_keys). The id carries that change.
        if outer_rep_builders_id:
            _ns = f"{_ns}__orb_{outer_rep_builders_id}"
        inner_kwargs['cache_namespace'] = (
            f"{_ns}__{inner_kwargs['cache_namespace']}"
            if inner_kwargs.get('cache_namespace') else _ns)

        # --- rep_factories: remap indices into the ORIGINAL dataset ---
        # A factory is called factory(train_idx, val_idx, train_labels) and
        # closes over the FULL-dataset SMILES / sequence list, doing
        # full_data[train_idx]. But the inner search only sees outer-train rows,
        # so the indices it hands the factory are subset-local (0..len(tr)-1).
        # Passed through raw they would address the WRONG molecules — silently,
        # since the shapes still line up. Wrap each factory so subset-local
        # indices are lifted back to global dataset positions via `tr`.
        if inner_kwargs.get('rep_factories'):
            _tr_global = np.asarray(tr)

            def _lift(_fn):
                def _wrapped(train_idx, val_idx, train_labels):
                    return _fn(_tr_global[np.asarray(train_idx)],
                               _tr_global[np.asarray(val_idx)],
                               train_labels)
                return _wrapped

            inner_kwargs['rep_factories'] = {
                _name: _lift(_fn)
                for _name, _fn in inner_kwargs['rep_factories'].items()
            }
            # The factory outputs now depend on WHICH outer fold we are in, so
            # the fine-tuned-embedding cache must not be shared across folds.
            # cache_namespace above already covers the FT embedding path.
            if inner_kwargs.get('rep_factories_id'):
                inner_kwargs['rep_factories_id'] = (
                    f"{inner_kwargs['rep_factories_id']}__{_ns}")

        # --- structural pairs: give the inner search the ORIGINAL row numbers ---
        # The MCS pairs store row numbers into the whole dataset. The inner
        # search only sees the outer-training rows and renumbers them from 0, so
        # without `tr` a stored pair cannot be located and MCS fidelity was only
        # computable out here, on the outer test fold. Same lift already applied
        # to rep_factories a few lines above.
        if structural_pairs is not None:
            inner_kwargs['row_index'] = np.asarray(tr)
            inner_kwargs['structural_pairs'] = structural_pairs

        try:
            inner = find_best_hybrid(
                base_reps=train_reps,
                labels=y_train,
                groups=train_groups,
                dataset_name=dataset_name,
                **inner_kwargs,
            )
        except Exception as e:
            print(f"  Outer fold {fold_i}: inner search FAILED ({type(e).__name__}: {e})")
            inner_failures.append(f'outer fold {fold_i}: {type(e).__name__}: {e}')
            inner_searches.append(None)
            continue
        inner_searches.append(inner)

        models_here = sorted(inner.best_by_model.keys())
        if not models_here:
            # The search RAN and returned, but produced no winning recipe for
            # any model — every configuration it tried failed to build. It does
            # not raise, because _evaluate_hybrid_config catches per-config
            # failures and _finalize returns empty dicts when nothing survived.
            # Recorded so the all-folds guard below can tell an empty result
            # from a working one. Found 2026-08-27 by asking for a blended
            # objective on the greedy allocator, which refuses blends: every
            # configuration raised, every raise was swallowed, and the run came
            # back with no models and no error.
            inner_failures.append(
                f'outer fold {fold_i}: the search produced no recipe for any '
                f'model — every configuration failed to build')

        # The estimators THIS outer fold's inner search tuned, if any. Empty on
        # every untuned run, which keeps the held-out score identical to before.
        # Tuning happened on outer-train rows only, so re-using the estimator
        # here does not leak the outer test fold.
        _fold_tuned = getattr(inner, 'tuned_models', None) or {}
        # Resolved the SAME way the inner search resolves it. `.get('tune',
        # False)` read False whenever the caller said nothing, which since
        # KIRBY_TUNE exists is exactly the case where the inner search IS
        # tuning -- so the held-out fit would have been the one untuned step in
        # a tuned run, and the published number would not match the search that
        # chose the recipe. An explicit tune= in search_kwargs still wins.
        _tune_outer = _resolve_tune(search_kwargs.get('tune'))
        _tune_iter_outer = int(search_kwargs.get('tune_n_iter', 20))

        for model_name in models_here:
            _slot(hybrid_folds, model_name, None)
            _slot(single_folds, model_name, None)
            _slot(single_reps, model_name, None)
            _slot(blueprints, model_name, None)
            search_means.setdefault(model_name, [])
            per_rep.setdefault(model_name, {})
            # THIS model's own missing-value policy, on both halves of the
            # fold. Identical objects to train_reps / test_reps on every vector
            # run and for every model that takes the source's fill; see
            # _outer_views_for above.
            _m_train_reps, _m_test_reps = _outer_views_for(model_name)

            # ---- HYBRID ARM: blueprint chosen on outer_train only ----
            best = inner.best_by_model[model_name]
            bp = best['blueprint']
            search_means[model_name].append(float(best['score_mean']))
            try:
                # Rebuild the recipe under the SAME conditions the inner search
                # selected it under: group-aware internal split, real model,
                # real metric. get_model returns None for an unavailable model
                # (optional dependency); metric_fn is None only when the
                # objective is a geometry one, where _evaluate_allocation
                # ignores the model anyway — pass neither in that case, since a
                # model without a metric is worse than no model at all.
                _rb_model = get_model(model_name, task_type,
                                      n_samples=len(y_train),
                                      **_outer_model_settings)
                if metric_fn is None:
                    _rb_model = None
                X_tr_h, finfo = apply_blueprint(
                    _m_train_reps, bp, labels=y_train, augmentations=train_augs,
                    groups=train_groups, model=_rb_model,
                    metric_fn=(metric_fn if _rb_model is not None else None),
                    lower_is_better=lower_is_better,
                    row_index=np.asarray(tr),
                    structural_pairs=structural_pairs,
                    is_clf=(task_type == 'classification'),
                    **_outer_blueprint_extras)
                bp_obj = bp if isinstance(bp, Blueprint) else Blueprint.from_dict(bp)
                te_bp_reps = {k: _m_test_reps[k] for k in bp_obj.reps
                              if k in _m_test_reps}
                X_te_h = apply_feature_selection(te_bp_reps, finfo)

                aug_info = finfo.get('augmentation_info')
                if aug_info:
                    # A top_k allocation that zeroes a representation moves that
                    # representation's top features into the augmentation pool
                    # INSIDE create_hybrid ("auto-demote"), so its name appears
                    # in augmentation_info while `test_augs` — built from the
                    # caller's augmentation dict — has no entry for it.
                    # apply_augmentation_selection then raised, the whole outer
                    # fold was dropped from the HYBRID arm, and the BASELINE arm
                    # kept it. finfo['demoted_reps'] records exactly which
                    # columns were taken, so the test side takes the same ones.
                    _te_augs = dict(test_augs) if test_augs else {}
                    for _dn, _di in (finfo.get('demoted_reps') or {}).items():
                        if _dn in _m_test_reps:
                            _te_augs[_dn] = _m_test_reps[_dn][:, _di]
                    if _te_augs:
                        aug_te = apply_augmentation_selection(_te_augs, aug_info)
                        if aug_te is not None:
                            X_te_h = np.concatenate([X_te_h, aug_te], axis=-1)
                # The width the hybrid ACTUALLY had on this fold. Reporting used
                # to fall back to the requested budget, which is neither an
                # upper nor a lower bound: a representation narrower than its
                # quota gives fewer, and augmentation extras are appended
                # OUTSIDE the budget and give more.
                hybrid_widths.setdefault(model_name, [None] * n_outer)
                hybrid_widths[model_name][fold_i] = int(X_tr_h.shape[-1])

                score, _hyb_metrics = _outer_fit_score(
                    X_tr_h, y_train, X_te_h, y_test, model_name, task_type,
                    metric_fn, seed=seed, objective=objective,
                    train_groups=train_groups,
                    structural_pairs=structural_pairs,
                    test_idx=te,
                    test_groups=(groups[te] if groups is not None else None),
                    side_metric_fn=_side_metric_fn,
                    tuned_model=_fold_tuned.get(model_name),
                    tune_per_fold=_tune_outer, tune_n_iter=_tune_iter_outer,
                    **_outer_fold_extras)
                hybrid_folds[model_name][fold_i] = score
                for _side_key in _SIDE_METRIC_KEYS:
                    _side_val = _hyb_metrics.get(_side_key)
                    if _side_val is None or not np.isfinite(_side_val):
                        continue
                    _per_model = hybrid_side_folds.setdefault(_side_key, {})
                    _slot(_per_model, model_name, None)
                    _per_model[model_name][fold_i] = float(_side_val)
                # Store the Blueprint OBJECT (downstream reads .reps/.budget);
                # to_dict() serialises it at persist time.
                blueprints[model_name][fold_i] = bp_obj
            except Exception as e:
                # ALWAYS loud, never verbose-gated. A silently-swallowed hybrid
                # arm leaves hybrid_fold_scores all-None and delta = NaN, which
                # reads as "no effect" rather than "the arm never ran" — the
                # experiment would look like it succeeded with nothing in it.
                hybrid_failures.append((model_name, fold_i, f'{type(e).__name__}: {e}'))
                print(f"  !! hybrid outer-eval FAILED [{model_name}, outer fold "
                      f"{fold_i}]: {type(e).__name__}: {e}")

            # ---- BASELINE ARM: every rep scored on outer_test ----
            # Each rep gets the same three numbers the hybrid gets. Without the
            # side numbers here, a geometry-picked hybrid's prediction score has
            # nothing to be compared against and cannot be read.
            # fold_reps, not base_reps: a label-fitted rep exists only for THIS
            # fold, and skipping it here would let it into the hybrid while
            # leaving it out of the comparison it is supposed to beat.
            for rep_name, Xr in fold_reps.items():
                _rep_metrics = {}
                # A per-series or per-time-step view goes in SCALED AND FILLED,
                # on this outer fold's training samples and under this model's
                # own missing-value policy, which is what the hybrid arm above
                # is handed. `Xr[tr]` is the raw panel: `_scale_and_fill_fold`
                # inside _outer_fit_score is the 2-D path alone, so before
                # 2026-12-16 the view a hybrid is compared against was the one
                # arm of the comparison that was never scaled. On a vector run
                # `_m_train_reps[rep_name]` IS `Xr[tr]` -- the same slice of the
                # same dict -- so every vector number is unchanged.
                if rep_name in _m_train_reps and rep_name in _m_test_reps:
                    _b_tr, _b_te = _m_train_reps[rep_name], _m_test_reps[rep_name]
                else:
                    _b_tr, _b_te = Xr[tr], Xr[te]
                try:
                    s, _rep_metrics = _outer_fit_score(
                        _b_tr, y_train, _b_te, y_test, model_name, task_type,
                        metric_fn, seed=seed, objective=objective,
                        train_groups=train_groups,
                        structural_pairs=structural_pairs,
                        test_idx=te,
                        test_groups=(groups[te] if groups is not None else None),
                        side_metric_fn=_side_metric_fn,
                        tuned_model=_fold_tuned.get(model_name),
                        tune_per_fold=_tune_outer,
                        tune_n_iter=_tune_iter_outer,
                        **_outer_fold_extras)
                except Exception as _b_err:
                    # Was a bare `s = nan`. The hybrid arm has printed loudly
                    # since it was written; the baseline arm swallowed the same
                    # failure in silence, so a dead comparator read as
                    # delta = NaN — "no effect" rather than "the arm never ran".
                    s = float('nan')
                    baseline_failures.append(
                        (model_name, rep_name, fold_i,
                         f'{type(_b_err).__name__}: {_b_err}'))
                    print(f"  !! baseline outer-eval FAILED [{model_name}, "
                          f"{rep_name}, outer fold {fold_i}]: "
                          f"{type(_b_err).__name__}: {_b_err}")
                per_rep[model_name].setdefault(rep_name, [None] * n_outer)
                per_rep[model_name][rep_name][fold_i] = (
                    s if np.isfinite(s) else None)
                for _side_key in _SIDE_METRIC_KEYS:
                    _side_val = _rep_metrics.get(_side_key)
                    if _side_val is None or not np.isfinite(_side_val):
                        continue
                    (per_rep_side
                     .setdefault(_side_key, {})
                     .setdefault(model_name, {})
                     .setdefault(rep_name, [None] * n_outer))[fold_i] = (
                        float(_side_val))

            # The BEST SINGLE REP is picked using the inner search's own
            # baselines — i.e. outer_train only. Identical tax to the hybrid.
            # It is NOT the argmax over outer_test scores (that would be an
            # oracle, and would make the baseline arm unbeatable-by-construction).
            cand = []
            for rep_name, per_model in (inner.baselines or {}).items():
                v = (per_model or {}).get(model_name)
                if v is None or not np.isfinite(v):
                    continue
                cand.append((rep_name, float(v)))
            if cand:
                pick = (min(cand, key=lambda t: t[1])
                        if _baselines_lower_is_better
                        else max(cand, key=lambda t: t[1]))[0]
                single_reps[model_name][fold_i] = pick
                sv = per_rep[model_name].get(pick, [None] * n_outer)[fold_i]
                single_folds[model_name][fold_i] = sv
                # The comparator's width. The hybrid is held to `budget`
                # features; the representation it is compared against is scored
                # at its FULL native width, which on these datasets is routinely
                # ten times wider. Nothing recorded the two side by side, so a
                # delta could be read as a method result when it was partly a
                # width difference. Recorded, never acted on.
                if pick in fold_reps:
                    single_widths.setdefault(model_name, [None] * n_outer)
                    single_widths[model_name][fold_i] = int(
                        fold_reps[pick].shape[-1])

            # ---- per-budget honest scores ----
            bud = (inner.best_by_model_budget or {}).get(model_name, {}) or {}
            for budget, cfg in bud.items():
                budget_folds.setdefault(model_name, {}).setdefault(
                    int(budget), [None] * n_outer)
                budget_search.setdefault(model_name, {}).setdefault(
                    int(budget), [])
                budget_bps.setdefault(model_name, {}).setdefault(
                    int(budget), [None] * n_outer)
                budget_search[model_name][int(budget)].append(
                    float(cfg['score_mean']))
                try:
                    bbp = cfg['blueprint']
                    # Same rebuild conditions as the headline arm above.
                    _bb_model = get_model(model_name, task_type,
                                          n_samples=len(y_train),
                                          **_outer_model_settings)
                    if metric_fn is None:
                        _bb_model = None
                    Xb_tr, bfinfo = apply_blueprint(
                        _m_train_reps, bbp, labels=y_train,
                        augmentations=train_augs, groups=train_groups,
                        model=_bb_model,
                        metric_fn=(metric_fn if _bb_model is not None else None),
                        lower_is_better=lower_is_better,
                        row_index=np.asarray(tr),
                        structural_pairs=structural_pairs,
                        is_clf=(task_type == 'classification'),
                        **_outer_blueprint_extras)
                    bbp_obj = (bbp if isinstance(bbp, Blueprint)
                               else Blueprint.from_dict(bbp))
                    budget_bps[model_name][int(budget)][fold_i] = bbp_obj
                    # The width the hybrid ACTUALLY had at this budget, before
                    # augmentation columns are appended. Reporting substituted
                    # the REQUESTED budget, which the real width matches only by
                    # coincidence: create_hybrid cuts a quota to the features
                    # the importance method scored above zero. c33 labels its
                    # under/interpolation/over regions from this number, and on
                    # herg_ki a budget of 1,000 against 1,129 training rows
                    # realises 826 features -- 'interpolation' by the budget,
                    # 'under' by the width.
                    budget_widths.setdefault(model_name, {}).setdefault(
                        int(budget), {})[fold_i] = int(Xb_tr.shape[-1])
                    te_b = {k: _m_test_reps[k] for k in bbp_obj.reps
                            if k in _m_test_reps}
                    Xb_te = apply_feature_selection(te_b, bfinfo)
                    b_aug = bfinfo.get('augmentation_info')
                    if b_aug:
                        # Same auto-demote reconstruction as the headline arm.
                        _b_augs = dict(test_augs) if test_augs else {}
                        for _dn, _di in (bfinfo.get('demoted_reps') or {}).items():
                            if _dn in _m_test_reps:
                                _b_augs[_dn] = _m_test_reps[_dn][:, _di]
                        if _b_augs:
                            a_te = apply_augmentation_selection(_b_augs, b_aug)
                            if a_te is not None:
                                Xb_te = np.concatenate([Xb_te, a_te], axis=-1)
                    selected = blueprints[model_name][fold_i] if score_selected_training else None
                    score_training = selected is not None and selected.budget == int(budget)
                    bs, _bud_metrics = _outer_fit_score(
                        Xb_tr, y_train, Xb_te, y_test, model_name, task_type,
                        metric_fn, seed=seed, objective=objective,
                        train_groups=train_groups,
                        structural_pairs=structural_pairs,
                        test_idx=te,
                        test_groups=(groups[te] if groups is not None else None),
                        side_metric_fn=_side_metric_fn,
                        tuned_model=_fold_tuned.get(model_name),
                        tune_per_fold=_tune_outer,
                        tune_n_iter=_tune_iter_outer,
                        **({'score_training': True} if score_training else {}),
                        **_outer_fold_extras)
                    if np.isfinite(bs):
                        budget_folds[model_name][int(budget)][fold_i] = bs
                        if score_training:
                            training = budget_training.setdefault(model_name, {})
                            training.setdefault(int(budget), [None] * n_outer)[fold_i] = (
                                _bud_metrics['training_score'])
                    for _side_key in _SIDE_METRIC_KEYS:
                        _side_val = _bud_metrics.get(_side_key)
                        if _side_val is None or not np.isfinite(_side_val):
                            continue
                        (budget_side
                         .setdefault(_side_key, {})
                         .setdefault(model_name, {})
                         .setdefault(int(budget), [None] * n_outer))[fold_i] = (
                            float(_side_val))
                except Exception as _bud_err:
                    # Was a bare `pass`. The per-budget arm is a whole reported
                    # column; a budget that never rebuilt showed up as a blank
                    # cell indistinguishable from one that was never requested.
                    print(f"  !! per-budget rebuild FAILED [{model_name}, "
                          f"budget {budget}, outer fold {fold_i}]: "
                          f"{type(_bud_err).__name__}: {_bud_err}")

    # An inner search that failed on EVERY outer fold is a broken run too, and
    # it fails EARLIER than the hybrid arm below: no search means no blueprint,
    # so the hybrid loop never runs and hybrid_failures stays empty. Left alone
    # this returned an empty NestedCVResult with no models in it, which reads
    # downstream as a dataset that produced nothing rather than as a crash.
    # Found 2026-08-27 by asking for objective='struct_fid' with no MCS pairs.
    if inner_failures and len(inner_failures) == n_outer:
        _uniq_inner = sorted(set(inner_failures))
        raise RuntimeError(
            "nested_cv_evaluate: the inner search produced nothing on EVERY "
            f"outer fold ({n_outer} of {n_outer}), so no hybrid was ever "
            "built. Refusing to return an empty result. Distinct causes: "
            f"{_uniq_inner}")

    # A hybrid arm that never scored ANYTHING is a broken run, not a null
    # result. Left alone it produces hybrid_mean=NaN and delta=NaN, which reads
    # downstream as "the hybrid didn't help" — a scientific claim we would be
    # inventing out of a crash. Refuse to return it.
    if hybrid_failures and not any(
            v is not None
            for folds_ in hybrid_folds.values() for v in folds_):
        _uniq = sorted({msg for _, _, msg in hybrid_failures})
        raise RuntimeError(
            "nested_cv_evaluate: the hybrid arm failed on EVERY (model, outer "
            f"fold) — {len(hybrid_failures)} failures, no hybrid score was ever "
            "produced. Refusing to report NaN deltas as a null result. "
            f"Distinct errors: {_uniq}")

    if baseline_failures:
        _bf_by_rep = {}
        for _m, _r, _f, _msg in baseline_failures:
            _bf_by_rep.setdefault((_m, _r), []).append(_f)
        _dead = [(m, r) for (m, r), fs in _bf_by_rep.items()
                 if len(set(fs)) == n_outer]
        print(f"  !! baseline arm: {len(baseline_failures)} "
              f"(model, representation, outer fold) evaluations raised.")
        if _dead:
            print(f"  !! these never scored on ANY outer fold: "
                  f"{sorted(_dead)} — they cannot be the comparator, so the "
                  f"delta is against whatever else survived.")

    # A budget that exists on fewer outer folds than the rest. The cause used to
    # be find_best_hybrid appending n_samples as an at-n boundary budget when a
    # requested budget exceeded the row count, each outer fold having a
    # DIFFERENT training row count. That stopped on 2026-09-10, when
    # allow_budget_exceeds_n began defaulting to True and every fold searched
    # the budgets it was given. The check still earns its place for a different
    # reason: a configuration that loses a fold is now REFUSED, so a budget
    # whose every configuration was refused on one outer fold is absent there.
    # Its "honest mean" is then a mean over the remaining folds, printed in the
    # same table as five-fold means.
    for _m, _b_map in budget_folds.items():
        for _b, _folds in _b_map.items():
            _n_scored = sum(1 for v in _folds
                            if v is not None and np.isfinite(v))
            if 0 < _n_scored < n_outer:
                print(f"  !! budget {_b} for {_m} scored on {_n_scored}/"
                      f"{n_outer} outer folds. Its mean is over those "
                      f"{_n_scored} and is NOT comparable with the "
                      f"{n_outer}-fold budgets beside it.")

    # NO WIDTH WARNING. Removed 2026-09-13, owner's decision: a hybrid that beats
    # a wider representation on fewer features is the result, not a caveat.
    # "if it has better performance than the larger base reps who fucking cares,
    # it's the same internal logic." The budget is explored by running the search
    # at a range of budgets and reading the range, which is why it is not an axis
    # inside the search. Both widths are still RECORDED per fold
    # (n_features_per_fold and best_single_n_features_per_fold) for anyone who
    # wants them; nothing shouts about them.

    # ---- under a model-bearing blend, re-pick the comparator on the BLEND ----
    # Both arms are scored on the blend by _outer_fit_score. The comparator was
    # picked from the inner search's `baselines`, which under a blend still hold
    # the dataset's own metric — so the representation was chosen on one quantity
    # and scored on another, and delta_mean_of_folds inherited that.
    #
    # `per_rep[model][rep][fold]` already holds every representation's OUTER-fold
    # score under the run's own objective, so the comparator can be re-picked on
    # the same quantity the hybrid is scored on. Picking each fold's comparator
    # by its mean over the OTHER folds keeps the no-oracle property the inner
    # pick had: fold f's own score never enters fold f's choice. Same device as
    # _hr_lofo_score. Both picks are recorded, so the change is visible in the
    # result rather than silent. Added 2026-09-10 (metric-direction audit).
    single_reps_metric_pick: Dict[str, List[Optional[str]]] = {}
    if _blend_with_model:
        for model_name, rep_map in (per_rep or {}).items():
            single_reps_metric_pick[model_name] = list(
                single_reps.get(model_name, [None] * n_outer))
            for fold_i in range(n_outer):
                best_name, best_mean = None, None
                for rep_name, fold_vals in (rep_map or {}).items():
                    others = [float(v) for k, v in enumerate(fold_vals)
                              if k != fold_i and v is not None and np.isfinite(v)]
                    if not others:
                        continue
                    m = sum(others) / len(others)
                    # The blend is always higher-is-better (lower_is_better was
                    # set False for it), so a plain max is right here.
                    if best_mean is None or m > best_mean:
                        best_name, best_mean = rep_name, m
                if best_name is None:
                    continue
                sv = (rep_map.get(best_name) or [None] * n_outer)[fold_i]
                if sv is None or not np.isfinite(sv):
                    continue
                single_reps.setdefault(model_name, [None] * n_outer)[fold_i] = best_name
                single_folds.setdefault(model_name, [None] * n_outer)[fold_i] = float(sv)
        if single_reps_metric_pick:
            warn_once(
                "objective is a blend containing prediction: the best single "
                "representation is now picked on the BLEND, by its mean over the "
                "other outer folds, because both arms are scored on the blend. "
                "The pick the inner search's dataset-metric baselines would have "
                "made is recorded as best_single_reps_per_fold_metric_pick.")

    # ---------------- aggregate ----------------
    def _fin(xs):
        return [float(x) for x in xs if x is not None and np.isfinite(x)]

    by_model: Dict[str, dict] = {}
    for model_name in sorted(set(hybrid_folds) | set(single_folds)):
        hf = hybrid_folds.get(model_name, [None] * n_outer)
        sf = single_folds.get(model_name, [None] * n_outer)

        per_fold_delta: List[Optional[float]] = [None] * n_outer
        paired: List[float] = []
        for f in range(n_outer):
            hv, bv = hf[f], sf[f]
            if hv is None or bv is None or not np.isfinite(hv) or not np.isfinite(bv):
                continue
            d = (bv - hv) if lower_is_better else (hv - bv)
            per_fold_delta[f] = float(d)
            paired.append(float(d))

        hv_f, sv_f = _fin(hf), _fin(sf)
        sm = search_means.get(model_name) or []
        search_mean = float(np.mean(sm)) if sm else float('nan')
        hybrid_mean = float(np.mean(hv_f)) if hv_f else float('nan')
        # bias = how much the whole-dataset search score flattered itself,
        # direction-corrected so positive = optimistic. The two means must cover
        # the SAME outer folds: search_means gains an entry for every fold that
        # produced a recipe, while hv_f only keeps folds whose honest rebuild
        # scored finitely. When a rebuild fails on some folds and not others the
        # difference subtracts means over two different fold sets, so it is not
        # the paired quantity it is printed as.
        if (np.isfinite(search_mean) and np.isfinite(hybrid_mean)
                and len(sm) == len(hv_f)):
            bias = ((hybrid_mean - search_mean) if lower_is_better
                    else (search_mean - hybrid_mean))
        else:
            bias = float('nan')

        by_model[model_name] = {
            'hybrid_fold_scores': hf,
            'best_single_fold_scores': sf,
            # What the inner search's dataset-metric baselines would have
            # picked, kept beside the blend pick. Only present under a
            # model-bearing blend. Added 2026-09-10.
            **({'best_single_reps_per_fold_metric_pick':
                single_reps_metric_pick[model_name]}
               if model_name in single_reps_metric_pick else {}),
            'best_single_reps_per_fold': single_reps.get(model_name,
                                                         [None] * n_outer),
            'blueprints_per_fold': blueprints.get(model_name, [None] * n_outer),
            'hybrid_mean': hybrid_mean,
            # NaN, not 0.0, when one fold contributed: np.std of a single value
            # is exactly zero, which reads downstream as a measured spread of
            # zero rather than as no spread having been measured.
            'hybrid_std': (float(np.std(hv_f)) if len(hv_f) > 1
                           else float('nan')),
            'best_single_mean': float(np.mean(sv_f)) if sv_f else float('nan'),
            'best_single_std': (float(np.std(sv_f)) if len(sv_f) > 1
                                else float('nan')),
            'per_fold_delta': per_fold_delta,
            # THE number to report: mean of the paired per-fold differences.
            'delta_mean_of_folds': (float(np.mean(paired)) if paired
                                    else float('nan')),
            'n_paired_folds': len(paired),
            'search_mean': search_mean,
            'bias': bias,
            # The hybrid's real column count per outer fold, and its mean.
            # Reporting used to substitute the requested budget, which the real
            # width matches only by coincidence.
            'n_features_per_fold': hybrid_widths.get(model_name,
                                                     [None] * n_outer),
            # The comparator's own width, per fold, beside the hybrid's.
            'best_single_n_features_per_fold': single_widths.get(
                model_name, [None] * n_outer),
            'n_features': (int(round(float(np.mean(
                [w for w in hybrid_widths.get(model_name, []) if w is not None]))))
                if any(w is not None
                       for w in hybrid_widths.get(model_name, [])) else None),
        }
        # Every OTHER number this hybrid scored on the outer test folds, so a
        # hybrid picked by one objective can be read on the others' terms. The
        # objective's own number stays THE primary/delta metric above; these are
        # recorded, never selected on. A key is absent when the quantity was not
        # computable on any fold.
        #   'struct_fidelity_*' keep their old names so existing readers of a
        #   similarity run still find them.
        for _side_key, _per_model in hybrid_side_folds.items():
            _folds = _per_model.get(model_name)
            if _folds is None:
                continue
            _vals = _fin(_folds)
            _prefix = ('struct_fidelity' if _side_key == 'struct_fidelity'
                       else f'side_{_side_key}')
            by_model[model_name][f'{_prefix}_fold_scores'] = _folds
            by_model[model_name][f'{_prefix}_mean'] = (
                float(np.mean(_vals)) if _vals else float('nan'))
            # Paired against the SAME best single representation the delta above
            # uses, so a side number is a comparison and not a bare figure.
            _rep_side = per_rep_side.get(_side_key, {}).get(model_name, {})
            # Orient the difference so positive always means the hybrid is
            # better, exactly as delta_mean_of_folds above does. The two
            # geometry numbers are Spearman correlations and are always
            # higher-is-better; the prediction number carries the dataset's own
            # metric, so on rmse a SMALLER number is the better one. Without
            # this the prediction side-delta reported the opposite sign to the
            # primary delta on every lower-is-better dataset.
            _side_lower = (_side_lower_is_better
                           if _side_key == 'predictive' else False)
            _paired_side = []
            for _fi in range(n_outer):
                _pick = single_reps.get(model_name, [None] * n_outer)[_fi]
                if _pick is None:
                    continue
                _h = _folds[_fi]
                _b = _rep_side.get(_pick, [None] * n_outer)[_fi]
                if _h is None or _b is None:
                    continue
                _paired_side.append(float(_b) - float(_h) if _side_lower
                                    else float(_h) - float(_b))
            by_model[model_name][f'{_prefix}_delta_mean_of_folds'] = (
                float(np.mean(_paired_side)) if _paired_side else float('nan'))
            by_model[model_name][f'{_prefix}_n_paired_folds'] = len(_paired_side)

    baselines_by_model: Dict[str, Dict[str, dict]] = {}
    for model_name, reps_d in per_rep.items():
        baselines_by_model[model_name] = {}
        for rep_name, fs in reps_d.items():
            f = _fin(fs)
            baselines_by_model[model_name][rep_name] = {
                'fold_scores': fs,
                'mean': float(np.mean(f)) if f else float('nan'),
                'std': float(np.std(f)) if f else float('nan'),
            }
            # The other two numbers for this representation alone, so the
            # hybrid's side numbers have something to be compared against.
            for _side_key, _pm in per_rep_side.items():
                _sfs = _pm.get(model_name, {}).get(rep_name)
                if _sfs is None:
                    continue
                _sv = _fin(_sfs)
                _prefix = ('struct_fidelity' if _side_key == 'struct_fidelity'
                           else f'side_{_side_key}')
                baselines_by_model[model_name][rep_name][
                    f'{_prefix}_fold_scores'] = _sfs
                baselines_by_model[model_name][rep_name][f'{_prefix}_mean'] = (
                    float(np.mean(_sv)) if _sv else float('nan'))

    by_model_budget: Dict[str, Dict[int, dict]] = {}
    for model_name, bd in budget_folds.items():
        by_model_budget[model_name] = {}
        for budget, fs in sorted(bd.items()):
            f = _fin(fs)
            sm = budget_search.get(model_name, {}).get(budget, [])
            s_mean = float(np.mean(sm)) if sm else float('nan')
            h_mean = float(np.mean(f)) if f else float('nan')
            # Same fold-set requirement as the headline bias above.
            if (np.isfinite(s_mean) and np.isfinite(h_mean)
                    and len(sm) == len(f)):
                b = ((h_mean - s_mean) if lower_is_better else (s_mean - h_mean))
            else:
                b = float('nan')
            bps_b = [x for x in
                     (budget_bps.get(model_name, {}).get(budget) or []) if x]
            by_model_budget[model_name][budget] = {
                'reselected_mean': h_mean,
                'reselected_std': float(np.std(f)) if len(f) > 1 else float('nan'),
                'fold_scores': fs,
                'search_mean': s_mean,
                'bias': b,
                # Representative recipe (first outer fold that produced one).
                # The SCORE is the honest cross-fold mean; the RECIPE is one
                # fold's pick — nested CV may legitimately choose differently
                # per fold. blueprints_per_fold has them all.
                'blueprint': bps_b[0] if bps_b else None,
                'blueprints_per_fold': budget_bps.get(model_name, {}).get(budget),
                # See the note where budget_widths is filled: the requested
                # budget and the realised width are not the same number.
                'n_features_per_fold': [
                    budget_widths.get(model_name, {}).get(budget, {}).get(i)
                    for i in range(len(fs))],
                'n_features_mean': (
                    float(np.mean([v for v in
                                   (budget_widths.get(model_name, {})
                                    .get(budget, {}) or {}).values()
                                   if v is not None]))
                    if (budget_widths.get(model_name, {}).get(budget) or {})
                    else None),
            }

            if score_selected_training:
                by_model_budget[model_name][budget]['selected_training_scores'] = (
                    budget_training.get(model_name, {}).get(budget, [None] * n_outer))

    # The other two numbers per budget, same shape, so the budget question can
    # be asked of any of the three and not only of the one that picked.
    by_model_budget_side: Dict[str, Dict[str, Dict[int, dict]]] = {}
    for _side_key, _per_model in budget_side.items():
        by_model_budget_side[_side_key] = {}
        for model_name, bd in _per_model.items():
            by_model_budget_side[_side_key][model_name] = {}
            for budget, fs in sorted(bd.items()):
                f = _fin(fs)
                by_model_budget_side[_side_key][model_name][budget] = {
                    'mean': float(np.mean(f)) if f else float('nan'),
                    'std': float(np.std(f)) if f else float('nan'),
                    'fold_scores': fs,
                }

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"NESTED CV SUMMARY ({n_outer} outer folds) — metric={metric_name}")
        print(f"{'=' * 60}")
        for model_name in sorted(by_model):
            e = by_model[model_name]
            print(f"\n  {model_name}:")
            print(f"    hybrid (honest):      {e['hybrid_mean']:.4f} "
                  f"+/-{e['hybrid_std']:.3f}")
            print(f"    best single (honest): {e['best_single_mean']:.4f} "
                  f"+/-{e['best_single_std']:.3f}  "
                  f"reps={e['best_single_reps_per_fold']}")
            print(f"    paired delta:         {e['delta_mean_of_folds']:+.4f} "
                  f"(+ = hybrid better, over {e['n_paired_folds']} folds)")
            print(f"    selection bias:       {e['bias']:+.4f} "
                  f"(inner search said {e['search_mean']:.4f})")

    return NestedCVResult(
        by_model=by_model,
        baselines_by_model=baselines_by_model,
        metric_name=metric_name,
        lower_is_better=lower_is_better,
        n_outer_folds=n_outer,
        by_model_budget=by_model_budget,
        inner_searches=inner_searches,
        side_metric_name=_side_metric_name,
        side_metric_lower_is_better=_side_lower_is_better,
        by_model_budget_side=by_model_budget_side,
    )


def find_best_hybrid_with_aggregation(**kwargs):
    """TODO: Test aggregating importance from non-correlated cluster reps.
    Hypothesis: borda/avg of 6 cluster reps may improve feature selection.
    """
    raise NotImplementedError("Aggregation experiment — see benchmark_importance_aggregation.py")


def find_best_hybrid_low_dim(**kwargs):
    """TODO: Optimize for dim 25-50 for downstream similarity/clustering.
    Hypothesis: different methods work best at very low budgets.
    """
    raise NotImplementedError("Low-dim experiment")
