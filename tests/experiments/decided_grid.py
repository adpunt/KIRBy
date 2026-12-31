"""The owner's decided search grid per dataset (DECISIONS.md, 2026-10-03).

One question, answered in one place: for this dataset and this search
('general' or 'general_distance'), which downstream models, budgets,
importance methods, allocation methods, internal evaluators, representation
counts and augmentation conditions does a search run?

The answer comes from decided_grid.json, which build_decided_grid.py writes
from scratchpad/precompute_cuts/DECISIONS.md (uncommitted, so not on the
server). Every find_best_hybrid call an experiment makes goes through
apply_decided_grid(), via _shared._apply_dataset_search_speed, so the cuts
cannot differ between experiments or between the general and distance search.

A dataset or search the record does not cover raises UndecidedSearch. It does
not fall back to the engine defaults: those are the five-model, eight-budget
grid the record replaced.

The full search space (KIRBY_SEARCH_SPACE=full; Adelaide, 2026-11-02, for
Papers 2 and 3). The record's cuts were made by hand for the thesis deadline,
and two datasets cut differently cannot be compared. Under this switch only
the MODELS come from the record (each dataset's two, plus knn on the distance
search); every other axis is the code's complete list (full_space_lists),
the same for every dataset, and every dataset has a distance search. The
papers ledger (tests/experiments/papers/) sets it for every unit from the
run's settings file. KIRBY_SEARCH_SPACE=fast is the same with the engine's
fast lists (fast_space_lists). KIRBY_SEARCH_PRUNING names a _shared.PRUNING_MODES
entry the per-fold searches then run with ('calibrated'); KIRBY_SEARCH_AUG is
the comma list of augmentation conditions (default 'none').
decided_grid.json is then only a record of what the thesis runs used.
"""
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

GRID_FILE = Path(__file__).resolve().parent / 'decided_grid.json'

# The axes find_best_hybrid takes by name, in the order they are printed.
AXES = ('models', 'budgets', 'importance_methods', 'allocation_methods',
        'internal_evaluators', 'rep_counts')


class UndecidedSearch(KeyError):
    """The record has no decision for this dataset or this search."""


# A dataset that reads another's row, because it is the same antibodies, the
# same representations and the same question, split a different way. Added
# 2026-11-01 (Adelaide): cdr_flexibility became one dataset per loop, and
# DECISIONS.md was written before the split, so both loops read the row
# decided for the pooled name. Not a fallback — a named alias, and a name
# that is in neither the table nor this map still raises.
ROW_ALIASES = {
    'cdr_flexibility_h3': 'cdr_flexibility',
    'cdr_flexibility_l3': 'cdr_flexibility',
}


@lru_cache(maxsize=1)
def _table():
    return json.loads(GRID_FILE.read_text())['datasets']


def search_kind(tier) -> str:
    """'general_distance' for any distance-lineage tier, else 'general'.

    Any tier name containing 'distance' counts: experiment-local distance
    tiers (c15c_fast_distance, top_distance, ...) do not start with
    'general_distance' and would otherwise get the general grid.
    """
    return 'general_distance' if 'distance' in str(tier or '') else 'general'


def search_space_mode():
    """KIRBY_SEARCH_SPACE: 'decided' (default), 'full' or 'fast'."""
    v = (os.environ.get('KIRBY_SEARCH_SPACE') or 'decided').strip().lower()
    if v not in ('decided', 'full', 'fast'):
        raise ValueError(f'KIRBY_SEARCH_SPACE={v!r}: use decided, full or fast')
    return v


def _budgets_env(budgets):
    """KIRBY_SEARCH_BUDGETS narrows the code's budget list, in the one place
    the full and fast tiers both read it.

    Adelaide, 2026-11-18, on the eight-hybrid comparison: "Let's cut the 2K
    runs for this set of experiments". The budget is a number of features, so
    the cut is one list and not a flag: KIRBY_SEARCH_BUDGETS=10,25,50,100,250,
    500,1000 is that sentence. Unset, nothing changes. A value the code does
    not have raises here rather than running a budget no stored search is
    filed under, and the 'decided' mode is untouched -- a dataset's decided
    budgets are hers and are not narrowed by an environment variable.
    """
    raw = (os.environ.get('KIRBY_SEARCH_BUDGETS') or '').strip()
    if not raw:
        return list(budgets)
    from experiments._shared import FULL_BUDGETS, DISTANCE_BUDGETS
    want = [int(x) for x in raw.split(',') if x.strip()]
    known = set(FULL_BUDGETS) | set(DISTANCE_BUDGETS)
    unknown = [b for b in want if b not in known]
    if unknown:
        raise ValueError(
            f'KIRBY_SEARCH_BUDGETS={raw!r} names budgets {unknown} no search '
            f'in the code has; the standard search runs {list(FULL_BUDGETS)} '
            f'and the distance search {list(DISTANCE_BUDGETS)}.')
    # The two lists are not the same -- the distance search stops at 500 -- so
    # a value named here that one of them does not have is not an error, it is
    # just absent from that one.
    kept = [b for b in budgets if b in want]
    if not kept:
        raise ValueError(
            f'KIRBY_SEARCH_BUDGETS={raw!r} leaves this search no budget at '
            f'all; its list is {list(budgets)}.')
    return kept


def full_space_lists(kind='general', *, use_environment=True) -> dict:
    """Every axis but models at the code's complete list. 'general': budgets
    _shared.FULL_BUDGETS, internal evaluators find_best_hybrid's
    DEFAULT_INTERNAL_EVALUATORS. 'general_distance': _shared.DISTANCE_BUDGETS
    and _shared.DISTANCE_EVALUATORS. Both: DEFAULT_IMPORTANCE_METHODS,
    DEFAULT_ALLOCATION_METHODS, DEFAULT_REP_COUNTS, speed 'full'."""
    from kirby.find_best_hybrid import (
        DEFAULT_IMPORTANCE_METHODS, DEFAULT_ALLOCATION_METHODS,
        DEFAULT_INTERNAL_EVALUATORS, DEFAULT_REP_COUNTS)
    from experiments._shared import (FULL_BUDGETS, DISTANCE_BUDGETS,
                                     DISTANCE_EVALUATORS)
    dist = kind == 'general_distance'
    budgets = DISTANCE_BUDGETS if dist else FULL_BUDGETS
    raw = os.environ.get('KIRBY_SEARCH_AUG') if use_environment else None
    aug = [a.strip() for a in (raw or 'none').split(',') if a.strip()]
    if 'none' not in aug:
        aug = ['none'] + aug
    return {
        'budgets': _budgets_env(budgets) if use_environment else list(budgets),
        'importance_methods': list(DEFAULT_IMPORTANCE_METHODS),
        'allocation_methods': list(DEFAULT_ALLOCATION_METHODS),
        'internal_evaluators': list(DISTANCE_EVALUATORS if dist
                                    else DEFAULT_INTERNAL_EVALUATORS),
        'rep_counts': list(DEFAULT_REP_COUNTS),
        'aug_conditions': aug,
        'speed': 'full',
    }


def fast_space_lists(kind='general', *, use_environment=True) -> dict:
    """The engine's fast tier, written out: FAST_ALLOCATION_METHODS,
    FAST_IMPORTANCE_METHODS, FAST_REP_COUNTS, and for the standard search
    FAST_INTERNAL_EVALUATORS. Budgets are the same as full_space_lists. The
    distance search keeps DISTANCE_EVALUATORS: the engine has no fast list for
    it. The dataset's two models are named explicitly, so svm, gp or xgboost
    stay in when they are one of the two, although speed='fast' alone would
    leave them out."""
    from kirby.find_best_hybrid import (
        FAST_ALLOCATION_METHODS, FAST_IMPORTANCE_METHODS,
        FAST_INTERNAL_EVALUATORS, FAST_REP_COUNTS)
    out = full_space_lists(kind, use_environment=use_environment)
    out.update(allocation_methods=list(FAST_ALLOCATION_METHODS),
               importance_methods=list(FAST_IMPORTANCE_METHODS),
               rep_counts=list(FAST_REP_COUNTS), speed='fast')
    if kind != 'general_distance':
        out['internal_evaluators'] = list(FAST_INTERNAL_EVALUATORS)
    return out


def search_pruning_mode():
    """The PRUNING_MODES name per-fold searches run with, or None (off)."""
    if search_space_mode() == 'decided':
        return None
    v = (os.environ.get('KIRBY_SEARCH_PRUNING') or '').strip()
    return None if v in ('', 'none', 'off') else v


@lru_cache(maxsize=1)
def _builder_rep_names():
    """The names of the representation builders in get_representations.

    They are the keys of the rep_funcs dict at
    tests/find_best_hybrid_molecular.py, which is a local variable inside the
    function, so it cannot be imported. The names are read out of the source
    with ast rather than copied here, because a second copy would drift. Three of
    them -- dimenetpp, schnet and unimol -- have a builder and are in no
    dataset's list and in no preset, so without this they would read as typos.
    """
    import ast
    path = (Path(__file__).resolve().parent.parent / 'find_best_hybrid_molecular.py')
    try:
        tree = ast.parse(path.read_text())
    except Exception:
        return frozenset()
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if 'rep_funcs' not in targets or not isinstance(node.value, ast.Dict):
            continue
        for key in node.value.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                found.add(key.value)
    return frozenset(found)


def known_rep_names():
    """Every representation name the code has a place for.

    The union of the molecular survey list (tests/find_best_hybrid_molecular.py
    REP_PRESETS['all']) and every dataset's own two lists in DATASET_REPS. A name
    outside this set is a name no search could ever hand to find_best_hybrid, so
    it is a typo and not a cut.
    """
    names = set(_builder_rep_names())
    try:
        from find_best_hybrid_molecular import REP_PRESETS
        names |= set(REP_PRESETS.get('all', ()))
    except Exception:
        pass
    try:
        from experiments.complexity.complexity_helpers import DATASET_REPS
    except Exception:
        return names
    for entry in DATASET_REPS.values():
        if not isinstance(entry, dict):
            continue
        for key in ('general', 'augmentation', 'similarity'):
            value = entry.get(key)
            if isinstance(value, (list, tuple)):
                names |= set(value)
    return names


def reps_excluded_env():
    """KIRBY_SEARCH_REPS_EXCLUDE: the representation names a search leaves out.

    A comma list of names. Unset or empty, nothing is left out and every caller
    keeps the list it already had. This is the only way to narrow the candidate
    representations of a search: the representations are not one of the six
    settings a search covers (AXES above), so they cannot be cut by the search
    grid, only by the list the caller builds.

    Every name is checked against known_rep_names(). A name the code has no place
    for raises here, in the same shape as _budgets_env above, so a typo fails
    before a search runs rather than running a wider list than was asked for.
    """
    raw = (os.environ.get('KIRBY_SEARCH_REPS_EXCLUDE') or '').strip()
    if not raw:
        return []
    want = [x.strip() for x in raw.split(',') if x.strip()]
    known = known_rep_names()
    unknown = [r for r in want if r not in known]
    if unknown and known:
        raise ValueError(
            f'KIRBY_SEARCH_REPS_EXCLUDE={raw!r} names {unknown}, for which the '
            f'code has no builder, no dataset list entry and no preset entry. '
            f'A name the code has '
            f'no place for cannot be left out of a search, because no search '
            f'ever offers it. Check the spelling, or take the name out of the '
            f'list: leaving it in hides whether the cut it was meant to make '
            f'happened at all.')
    return want


def drop_excluded_reps(rep_names, dataset_name=None, which='general'):
    """`rep_names` with the names of KIRBY_SEARCH_REPS_EXCLUDE taken out.

    Returns a new list in the same order. A name that is excluded and that this
    list does not hold is printed rather than raised: a dataset whose list never
    had it is not an error (mordred is in nine of the eleven Papers 2 and 3
    molecular lists and not in caco2's). Unset, the list comes back unchanged and
    nothing is printed.

    Raises ValueError when the exclusion would leave no representation at all,
    so a search with an empty candidate list fails here instead of inside the
    engine.
    """
    excluded = reps_excluded_env()
    if not excluded:
        return list(rep_names)
    kept = [r for r in rep_names if r not in excluded]
    taken = [r for r in rep_names if r in excluded]
    absent = [r for r in excluded if r not in rep_names]
    where = f'{dataset_name} {which}' if dataset_name else which
    if taken:
        print(f'  [reps excluded] {where}: left out {taken}')
    if absent:
        print(f'  [reps excluded] {where}: {absent} named for exclusion and not '
              f'in this list anyway')
    if not kept:
        raise ValueError(
            f'KIRBY_SEARCH_REPS_EXCLUDE leaves {where} no representation at all; '
            f'its list is {list(rep_names)}.')
    return kept


_moleculeace_models = ContextVar('moleculeace_models', default=None)
_s08_budgets = ContextVar('s08_budgets', default=None)


@contextmanager
def moleculeace_models(models):
    """Use the explicit model pair only for MoleculeACE searches."""
    if (not isinstance(models, (tuple, list)) or len(set(models)) != 2
            or len(models) != 2 or not all(isinstance(m, str) and m for m in models)):
        raise ValueError('MoleculeACE requires two different model names')
    if search_space_mode() == 'decided':
        raise ValueError('MoleculeACE requires an explicit search space')
    token = _moleculeace_models.set(tuple(models))
    try:
        yield
    finally:
        _moleculeace_models.reset(token)


@contextmanager
def s08_budgets(budgets):
    """Supply the same budgets to the general search and the kNN search."""
    token = _s08_budgets.set(tuple(budgets))
    try:
        yield
    finally:
        _s08_budgets.reset(token)


def _per_series_defaults(models):
    if models == ['quant', 'fcn']:
        return True
    if not any(name.startswith('quant_') for name in models):
        return False
    from kirby.models.ts_defaults import DEFAULT_PER_SERIES_MODELS
    return models == DEFAULT_PER_SERIES_MODELS


def decided_search(dataset_name, tier='general') -> dict:
    """The decided grid for one dataset and one search, as a fresh dict.

    Keys: models, budgets, importance_methods, allocation_methods,
    internal_evaluators, rep_counts (None = the whole pool), aug_conditions,
    speed.
    """
    kind = search_kind(tier)
    entry = _table().get(ROW_ALIASES.get(dataset_name, dataset_name))
    if str(dataset_name).startswith('moleculeace_') and _moleculeace_models.get():
        entry = {'general': {'models': list(_moleculeace_models.get())}}
    if entry is None:
        raise UndecidedSearch(
            f'{dataset_name!r} has no row in DECISIONS.md (Step 1). Its two '
            f'models and its cuts are undecided, so no search is run for it.')
    mode = search_space_mode()
    # Per-series searches keep sequence importance methods in both tiers.
    # Older saved grids named the temporary QUANT and FCN pair explicitly.
    general = entry.get('general', {})
    if kind == 'general' and _per_series_defaults(general.get('models', [])):
        from kirby.models.ts_defaults import (
            default_models_for, default_internal_evaluators_for)
        speed = general['speed'] if mode == 'decided' else mode
        grid = json.loads(json.dumps(general))
        if mode != 'decided':
            lists = full_space_lists(kind) if mode == 'full' else fast_space_lists(kind)
            grid.update(lists, importance_methods=list(general['importance_methods']))
        grid['models'] = default_models_for('per_series', speed)
        grid['internal_evaluators'] = default_internal_evaluators_for('per_series', speed)
        return grid
    if mode != 'decided':
        # Models from the record's general row; everything else from the code.
        models = list(entry['general']['models'])
        if kind == 'general_distance' and 'knn' not in models:
            models.append('knn')
        lists = full_space_lists(kind) if mode == 'full' else fast_space_lists(kind)
        return _knn_only_distance(dict(lists, models=models), kind)
    if kind not in entry:
        raise UndecidedSearch(
            f'{dataset_name!r}: DECISIONS.md Step 7 has no row for the distance '
            f'search, so its distance search is undecided.')
    return _knn_only_distance(json.loads(json.dumps(entry[kind])), kind)


# Adelaide, 2026-11-04: "this should literally just search over knn and nothing
# else". Applied here, in the one place every find_best_hybrid call reaches
# (_shared._apply_dataset_search_speed -> apply_decided_grid -> decided_search),
# so the distance search cannot be scored by another model in one experiment and
# by knn in the next. DECISIONS.md Step 7's own lists for this search -- svm,
# dnn and knn on hERG Ki, with five internal evaluators -- are superseded by her
# sentence; the record stays as written and is narrowed on the way out.
def _knn_only_distance(grid, kind):
    if kind != 'general_distance':
        return grid
    grid['models'] = ['knn']
    grid['internal_evaluators'] = ['knn']
    return grid


def decided_models(dataset_name, tier='general'):
    return decided_search(dataset_name, tier)['models']


def decided_aug_conditions(dataset_name, tier='general'):
    return decided_search(dataset_name, tier)['aug_conditions']


def is_decided(dataset_name, tier='general') -> bool:
    try:
        decided_search(dataset_name, tier)
        return True
    except UndecidedSearch:
        return False


def apply_decided_grid(kwargs, dataset_name, verbose=True):
    """Fill or narrow a find_best_hybrid kwargs dict to the decided grid.

    An axis the caller left as None gets the decided list. An axis the caller
    named is narrowed to the decided members it contains; what was dropped is
    printed. A named axis with no decided member left raises ValueError, so a
    caller asking for something the record cut fails at once instead of
    running a different search.

    speed is set to the dataset's class (fast for the ten fast-tier datasets).
    With every axis named it only labels the search; it changes no list.
    """
    grid = decided_search(dataset_name, kwargs.get('tier'))
    if _s08_budgets.get():
        grid['budgets'] = list(_s08_budgets.get())
    for axis in AXES:
        want = grid[axis]
        have = kwargs.get(axis)
        if have is None:
            kwargs[axis] = list(want)
            continue
        if isinstance(have, dict):
            # A {name: estimator} models dict: narrow by name, keep the objects.
            kept_d = {k: v for k, v in have.items() if k in want}
            dropped = [k for k in have if k not in want]
            if not kept_d:
                raise ValueError(
                    f'{dataset_name}: models={list(have)} has nothing '
                    f'DECISIONS.md keeps (decided: {want}).')
            if dropped and verbose:
                print(f'  [decided grid] {dataset_name}: models {dropped} not '
                      f'in DECISIONS.md; searching {list(kept_d)}')
            kwargs[axis] = kept_d
            continue
        have = list(have)
        kept = [x for x in have if x in want]
        dropped = [x for x in have if x not in want]
        if not kept:
            raise ValueError(
                f'{dataset_name} {search_kind(kwargs.get("tier"))}: {axis}={have} '
                f'has nothing DECISIONS.md keeps (decided: {want}).')
        if dropped and verbose:
            print(f'  [decided grid] {dataset_name}: {axis} {dropped} not in '
                  f'DECISIONS.md; searching {kept}')
        kwargs[axis] = kept
    kwargs['speed'] = grid['speed']
    return kwargs


def fast_model_search_kwargs(dataset_name, model, tier='general'):
    """find_best_hybrid axes for ONE extra model on the fast tier, inside the
    dataset's decided cuts.

    Adelaide, 2026-10-05, for n09: its methods train neural networks, so dnn is
    fixed by the question. On a dataset whose two models do not include dnn,
    n09 runs a per-fold dnn search on "the fast tier with whatever cuts are
    already in place for that dataset". Each axis is the fast list intersected
    with the decided list; where that leaves nothing, the decided list is used
    and the axis is named in 'fast_fell_back'. Budgets are the decided ones.
    The model list is [model] only, and speed is 'fast'.

    Pass the result to find_best_hybrid directly (or through
    search_on_fold(..., fixed_grid=...)); do NOT run it through
    apply_decided_grid, which refuses a model outside the decided two.
    """
    return fast_model_grid(decided_search(dataset_name, tier), model, tier)


def fast_model_grid(grid, model, tier):
    """Use the same Fast restrictions for a worker and an independent check."""
    from kirby.find_best_hybrid import (
        FAST_ALLOCATION_METHODS, FAST_IMPORTANCE_METHODS,
        FAST_INTERNAL_EVALUATORS, FAST_REP_COUNTS)
    fast = {'allocation_methods': FAST_ALLOCATION_METHODS,
            'importance_methods': FAST_IMPORTANCE_METHODS,
            'internal_evaluators': FAST_INTERNAL_EVALUATORS,
            'rep_counts': FAST_REP_COUNTS}
    kw, fell_back = {}, []
    for axis, fast_list in fast.items():
        kept = [x for x in grid[axis] if x in fast_list]
        if not kept:
            kept = list(grid[axis])
            fell_back.append(axis)
        kw[axis] = kept
    kw.update(models=[model], budgets=list(grid['budgets']), speed='fast',
              tier=tier)
    return kw, fell_back

