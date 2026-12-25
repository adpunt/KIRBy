"""What the Papers 2 and 3 run holds: its datasets, the steps of each, the
units of each step, what each unit waits for, and the command it runs.

Built 2026-11-03 on Adelaide's plan (HANDOFF_PAPERS_2_3_LEDGER.md (in git history), and her
answers of 2026-11-03). It runs on the experiments' ledger code
(tests/experiments/orchestrate/ledger.py) the way the screening ledger does:
same lock, claims, liveness, retries and heartbeats; only the plan differs.

Each prediction task has a separate search and results.

    reps            build and check the dataset's representation files
                    (tests/precompute_reps.py DATASET)
    search_pruned   the full search space with calibrated pruning
    search_fast     the engine's fast tier
    reduced_check   one general search per model and outer fold across all budgets
                    after every standard pruned fold on the prediction task
    full_check      one unpruned general search per model and outer fold at
                    the best budget from the corresponding pruned search
    pretraining_searches  pruned, full and reduced searches with exclusions.
                    Each outer fold uses only its own pruned scores.
    search_reps_excluded  a search with three representations left out of the
                    candidate list: mordred, graph_kernel and dimenetpp
                    (Adelaide, 2026-12-15). The three names are in
                    RUN_SETTINGS.json searches.reps_excluded.reps_excluded and
                    reach the unit as KIRBY_SEARCH_REPS_EXCLUDE.
                    Use the full search without pruning on the 11 pretraining
                    prediction tasks (Adelaide, 2026-12-16).
    paper2          the Paper 2 run list's experiments that run on one dataset.
                    One of them, the meta-learner over models with their own
                    hybrids (meta_learner_own_hybrids.py), has one unit per outer
                    fold, and each is held until Adelaide names the dataset in
                    RUN_SETTINGS.json, chosen from results and runtime (2026-11-05)
    pretraining     one unit per objective per outer fold for 4 objectives
                    on 11 prediction tasks. Every unit reads the corresponding
                    DNN blueprint for the selected search. pretraining_inputs.py
                    checks each required setting before the worker starts.
    paper3          the Paper 3 run list's experiments that run on one dataset.
                    The noise grid (n43-n47) runs fold 0 only here
    paper3_noise_rest  folds 1-4 of the same noise-grid units, at the back of
                    the queue: none starts while any dataset has other work a
                    job could start. Adelaide cuts the grid on the fold-0
                    results meanwhile (2026-12-14)

Each main search step has one unit per outer fold. A unit runs the three kinds of
search the experiments read back (_shared.fold_neighbour_space_recipes:
predicting the label, the distance-based evaluators, the five nearest
neighbours). Adelaide, 2026-11-04: all three searches run on most datasets,
then she picks the one the experiments use. So each has its own cache and its
own empty score store, and no search reuses another's scores: the hours the
ledger records per fold are that search's real time.

The GATE is the run's settings file, <run>/RUN_SETTINGS.json, which only
Adelaide edits. Its "open" block names which steps may start at all. A step
that is not open is held on every dataset and starts by itself at the next
claim after she sets it open. "experiments_search" names the search the
experiments read: paper2 and paper3 stay held until it is set, and then wait
for that search's folds on the dataset. "future_work" lists datasets she moved
out: every unit not yet ok is held (never deleted).

A prediction task waits for its registered models in tests/experiments/decided_grid.json.
The check runs at every claim. To include newly finalized prediction tasks,
use ledger.py extend --all once their loaders and representations are registered.
"""
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.orchestrate import plan as OP   # noqa: E402
from experiments.papers import paper2 as P2  # noqa: E402
from experiments.papers import model_sweep  # noqa: E402

# The fourth search leaves three representations out of the candidate list.
# Its name here is what it does; Adelaide has not named it.
REPS_EXCLUDED_SEARCH = 'reps_excluded'
SEARCHES = ('pruned', 'fast', 'full', REPS_EXCLUDED_SEARCH)
SEARCH_STEPS = tuple(f'search_{t}' for t in SEARCHES)
# Preserve the November records for audit. New plans have no all-budget full search.
LEGACY_FULL_STEP = 'search_full'
ACTIVE_SEARCH_STEPS = tuple(step for step in SEARCH_STEPS if step != LEGACY_FULL_STEP)
FULL_CHECK_STEP = 'full_check'
REDUCED_STEP = 'reduced_check'
COMPARISON_STEPS = (FULL_CHECK_STEP, REDUCED_STEP)
REDUCED_UNIT_RE = re.compile(r'^reduced__([a-zA-Z0-9_]+)__f([0-4])$')
FULL_CHECK_UNIT = 'full__{model}__f{fold}'
FULL_CHECK_UNIT_RE = re.compile(r'^full__([a-zA-Z0-9_]+)__f(\d+)$')
# The names left out of that search's candidate list (Adelaide, 2026-12-15),
# and the settings key that holds them.
REPS_EXCLUDED_KEY = 'reps_excluded'
REPS_EXCLUDED_REPS = ('mordred', 'graph_kernel', 'dimenetpp')
# Settings of a search that have no value from her. A unit of that search
# raises when one of them is still null (ledger.settings_env).
#
# Empty since 2026-12-16: the fourth search's space and pruning are hers now --
# space 'full' and pruning none, the same two values search_full runs, so the
# only difference between the two searches is the three representations left out
# of the candidate list. The raise stays in settings_env for a search added
# later whose settings she has not written.
SEARCH_SETTINGS_UNDECIDED = {}
# The step beside paper2 that reads the DNN blueprint. Adelaide named it
# 'pretraining' on 2026-12-16: "i don't know what there is to name. maybe
# "pretraining"?".
#
# One unit per outer fold, decided by her 2026-12-15 on being shown that a single
# fixed hybrid is chosen using molecules that are held-out molecules in the other
# four folds: "okay if that looks good then implement it like that". So each fold
# keeps its own blueprint, applies it to its own training molecules, pretrains a
# network on those features and is scored on its own held-out molecules. Nothing
# chooses between the five folds, because nothing has to.
#
# The script each unit runs is pretraining.py beside this file. The step is gated
# and closed by default, and each unit is also held while the objective or the
# file of pretraining molecules has no value in RUN_SETTINGS.json
# (ledger.pretraining_hold).
PRETRAINING_COMPARISON = 'pretraining_searches'
BLUEPRINT_SEARCHES = ('pruned', 'full', 'reduced')


def blueprint_search(settings):
    """Preserve earlier runs only while the comparison is closed and no source is specified."""
    pt = settings.get('pretraining') or {}
    if 'blueprint_search' not in pt and not (settings.get('open') or {}).get(PRETRAINING_COMPARISON):
        return REPS_EXCLUDED_SEARCH
    source = pt.get('blueprint_search')
    if source not in BLUEPRINT_SEARCHES:
        raise ValueError('Set pretraining.blueprint_search to pruned, full or reduced')
    return source


PRETRAINING_STEP = 'pretraining'
PRETRAINING_UNIT = '{objective}__f{fold}'
PRETRAINING_UNIT_RE = re.compile(r'^([a-z_]+)__f(\d+)$')
PRETRAINING_DIR = 'pretraining'
# The settings of the pretraining step that have no value from her. A unit is
# held, not failed, while one of them is null (ledger.pretraining_hold).
PRETRAINING_SETTINGS_UNDECIDED = ('molecule_lists',)
# What the network is trained to predict while it is pretrained. One unit per
# outer fold per objective, so all four run (Adelaide, 2026-12-16: all four
# parallels run; the GraphMVP one is dropped, so there is no fifth).
PRETRAINING_OBJECTIVES = ('chembl_activity', 'rdkit_descriptors',
                          'rdkit_functional_groups', 'hidden_features')
# The eleven datasets a network is pretrained for (Adelaide, 2026-12-15: "I mean
# it's a single training task for each, why not all?", naming these eleven). The
# step sits beside paper2, whose datasets are 39, so the list is named here
# rather than taken from the step's position.
PRETRAINING_DATASETS = (
    'logd', 'caco2', 'herg_ki', 'herg_ic50', 'adme_hlm', 'adme_rlm',
    'adme_mdr1', 'chembl_qsar_d2', 'chembl_qsar_fxa', 'chembl_qsar_mpro', 'qm9',
)
# The meta-learner's units in the paper2 step: one per outer fold.
META_UNIT = 'meta_f{fold}'
META_UNIT_RE = re.compile(r'^meta_f(\d+)$')
META_DIR = 'meta_learner'
# The noise grid after fold 0 (Adelaide, 2026-12-14): "after 1 fold run of the noise
# grid its paused and I have to make additional cuts", then "you don't need a formal
# pause, just after fold 0 the queue gets shifted". paper3 runs the five noise-grid
# experiments on fold 0 only; their other folds are this step's units, which start
# only when no dataset has any other work a job could start. She cuts on the fold-0
# results while the queue drains.
NOISE_REST_STEP = 'paper3_noise_rest'
NOISE_FIRST_FOLDS = (0,)
# Steps that start only when no dataset has any other work a job could start
# (Adelaide, 2026-12-16: "it doesn't hurt to add it to the bottom of the queue
# now, and keep it at the bottom so stuff chips away at this massive task").
# The noise grid's folds 1-4 were already there (2026-12-14).
BACK_OF_QUEUE = (NOISE_REST_STEP, PRETRAINING_COMPARISON, f'search_{REPS_EXCLUDED_SEARCH}', PRETRAINING_STEP)
STEPS = ('reps', 'search_pruned', 'search_fast', *COMPARISON_STEPS,
         PRETRAINING_COMPARISON, f'search_{REPS_EXCLUDED_SEARCH}', 'paper2', PRETRAINING_STEP, 'paper3', NOISE_REST_STEP)
# Steps the settings file can hold. reps is never held.
GATED_STEPS = ACTIVE_SEARCH_STEPS + (PRETRAINING_COMPARISON, *COMPARISON_STEPS, 'paper2', PRETRAINING_STEP,
                                     'paper3', model_sweep.STEP)
# Steps whose units each write one result file the ledger checks.
RESULT_STEPS = (PRETRAINING_COMPARISON, *COMPARISON_STEPS, 'paper2', PRETRAINING_STEP, 'paper3',
                NOISE_REST_STEP, model_sweep.STEP)
# Steps that read the search experiments_search names and wait for its folds.
EXPERIMENT_STEPS = ('paper2', 'paper3', NOISE_REST_STEP)
# The search whose folds a step waits for on its own dataset. None: the one
# experiments_search names. The pretraining comparison has its own dependency
# in PapersLedger.searches_ready when a blueprint source is selected.
STEP_SEARCH = dict({s: None for s in EXPERIMENT_STEPS},
                   **{PRETRAINING_STEP: REPS_EXCLUDED_SEARCH})
SEARCH_UNIT = OP.SEARCH_UNIT
SEARCH_UNIT_RE = OP.SEARCH_UNIT_RE

# ── Datasets ───────────────────────────────────────────────────────────────
# From the outlines, read 2026-11-03: PAPER_2_OUTLINE.md "Datasets" (lines
# 85-131) and PAPER_3_OUTLINE.md "Datasets (Adelaide, 2026-11-01)" (56-66).
# Names are the loader's. Patient data is never listed.
PAPER3_DATASETS = (
    'qm9', 'qm9_mu', 'qm9_alpha', 'herg_ki', 'herg_ic50', 'caco2', 'logd',
    'adme_rlm', 'adme_hlm', 'adme_mdr1', 'herg',
    'chembl_qsar_d2', 'chembl_qsar_fxa', 'chembl_qsar_mpro',
    'flab_expression_koenig', 'flab_binding_koenig',
    # The two Adams scans (Adelaide, 2026-12-15: "why would you limit it to
    # small molecule only? And can you see the list of the datasets? The
    # outline is closer to the source of truth than the code"). They were in
    # PAPER2_ONLY until 2026-12-16; PAPER_3_OUTLINE.md's dataset paragraph
    # names them "added 2026-11-03", so Paper 3 runs on 30 datasets.
    'flab_expression_adams', 'flab_binding_adams',
    'ddg_combined',
    'abagym_EGFR', 'abagym_Ang2', 'ginkgo_titer', 'ginkgo_acsins',
    'ginkgo_colloidal', 'ginkgo_hic', 'cdr_flexibility_h3',
    'cdr_flexibility_l3', 'abcov_kd', 'tz_her2_binary', 'tz_her2_multiclass',
)
PAPER2_ONLY = (
    'humanness_therapeutic',
    'nt_H3K27me3', 'nt_H3K4me3', 'nt_H3K9ac', 'nt_H3K9me3',
    'nt_promoter_tata', 'gb_human_enhancers_cohn',
    'buchwald_hartwig', 'bh_doyle_plates',
)
PAPER2_DATASETS = PAPER3_DATASETS + PAPER2_ONLY

# ── Experiments per paper, from the run lists ─────────────────────────────
# PAPER_2_OUTLINE.md "Experiments to run" (line 588). Only those that run on
# one prediction task at a time, including comparisons with independent results.
PAPER2_EXPERIMENTS = {
    'complexity': ('c01', 'c02', 'c04', 'c06', 'c08', 'c09', 'c11', 'c16',
                   'c17', 'c18', 'c19', 'c21', 'c22', 'c23', 'c24', 'c33'),
    'similarity': ('s03',),
    # meta_learner_own_hybrids.py, one unit per outer fold.
    'meta_learner': None,
}
# PAPER_3_OUTLINE.md, experiments to run.
#
# n15, n20 and n36 were here until 2026-12-16 because this list was built from
# the outline PLUS the noise experiments of HANDOFF_NOISE_RESTRUCTURE.md (in
# git history), which carried them. The outline asks for nothing any of the
# three produces: n15 compares a hybrid searched on clean labels against one
# searched on the damaged labels, n20 asks whether the cleaning has to come
# before the hybrid search, and n36 asks which molecules a lab should measure a
# second time. The outline's one bullet in that area, "Repeat measurements on
# hERG IC_50", is produced by n43, n45, n46 and n47, which build that dataset's
# replicate groups themselves. Adelaide, 2026-12-16, on seeing that the three
# came from the handoff and not from her: "okay then delete them from the
# ledger". They stay in noise_helpers.SINGLE_DATASET_EXPERIMENTS and can still
# be run by hand; they get no ledger unit.
PAPER3_EXPERIMENTS = {
    'similarity': ('s01', 's02', 's05', 's08', 's10', 's09'),
    'noise': ('n43', 'n44', 'n45', 'n46', 'n47'),
    # The activity-cliff study (HANDOFF_AC_STUDY.md (in git history), her outline of
    # 2026-11-04). None: every unit of the category, in dependency order.
    'cliffs': None,
}
# The five noise experiments her Paper 3 noise grid covers. They run that
# grid, not the one-fold screen: all five folds (Adelaide, 2026-10-30), four
# levels on datasets of 5,000 molecules or fewer and two on larger ones
# ("LARGE DATASETS EXCLUDING QM9 RUN LESS"; QM9 loads 5,000 molecules, so the
# size rule keeps its four). PAPER_3_NOISE_EXPERIMENTS.md section 1. The worker
# promotes each of these units by its own name (KIRBY_NOISE_PROMOTE); n15, n20
# and n36 keep the screen, their grids being open.
PAPER3_FULL_GRID_NOISE = PAPER3_EXPERIMENTS['noise']
PAPER3_KIND_ORDER = ('gaussian', 'outlier_p05', 'outlier_only_p05', 'grouped_shifted', 'censoring',
                     'shift_only_p10')
CHECKPOINT = ('herg_ki', 'caco2', 'qm9', 'logd')
CLIFF_EXPERIMENTS = ('cliff_sets', 'definition_agreement', 'error_by_cliff_status',
                     'cliff_aware_cleanup')
MOLECULEACE_CHECKS = ('build_moleculeace', 'moleculeace_agreement',
                      'moleculeace_cliff_model', 'cliff_classifier_sweep')
METRICS = 'hybrid_metric_scores'
RECOVERY = 'hybrid_metric_recovery'
METRIC_UNITS = (METRICS, RECOVERY)
COMPARISONS = {
    'opig_activity_cliff_qsar': ('chembl_qsar_d2', 'chembl_qsar_fxa', 'chembl_qsar_mpro'),
    'opig_moleculeace_cliff_check': (),
    METRICS: CHECKPOINT,
    RECOVERY: CHECKPOINT,
}


def comparison_rows(names):
    for exp, datasets in COMPARISONS.items():
        if datasets and not set(datasets).issubset(names):
            continue
        if not datasets and not set(PAPER3_DATASETS).issubset(names):
            continue
        kind = 'opig' if exp.startswith('opig_') else 'cross'
        after = [[ds, 'reps'] for ds in datasets]
        if exp == RECOVERY:
            after.append([f'cross:{METRICS}', 'paper3'])
        yield f'{kind}:{exp}', dict(
            kind=kind, dataset=exp, datasets=list(datasets), papers=[3],
            mem='small', priority=500 if kind == 'opig' else 600, claim=None,
            stages=[OP._stage('paper3', [exp], after=after)])


def paper3_noise_kinds(exp, task_type):
    if task_type == 'classification':
        # Both experiments require numeric label differences.
        if exp in ('n46', 'n47'):
            return []
        from experiments.noise import noise_helpers as nh
        return list(nh.conditions_for_task({'task_type': task_type}, promoted=True))
    return list(PAPER3_KIND_ORDER)


def _paper3_noise_units(ds, exps):
    domain, task_type, _ = dataset_info(ds)
    keys = []
    for exp in exps:
        # noise_groups_for needs SMILES. Antibody sequences have no scaffolds.
        keys.extend(f'{exp}__{c}' for c in paper3_noise_kinds(exp, task_type)
                    if domain != 'antibody' or c not in ('grouped_shifted', 'grouped_flip'))
        if exp == 'n46' and task_type == 'regression':
            keys.append(exp)
    return keys


# Units in one step that read another unit's result (orchestrate.plan.AFTER).
AFTER = {'s09': ('s02', 's05', 's08', 's10'), 'definition_agreement': ('cliff_sets',), 'c09': ('c02', 'c06')}
# Where a unit's result goes: <run>/<category>/<exp dir>/<ds>[__<cond>].json
CATEGORY_DIR = {'comparisons': 'comparisons', 'complexity': 'complexity', 'similarity': 'similarity',
                'noise': 'noise', 'cliffs': 'cliffs', 'meta_learner': META_DIR,
                'pretraining': PRETRAINING_DIR,
                'noise_rest': 'noise_rest'}


#: Which category each unit key belongs to. Read from the category's own list
#: rather than from the first letter of the name: the activity-cliff units are
#: named for what they compute, and `cliff_sets` begins with a c.
_BY_NAME = None


def experiment_category(exp):
    global _BY_NAME
    if exp in COMPARISONS or exp in P2.SCRIPTS or exp in ('c03', 'opig_blueprint_transfer'):
        return 'comparisons'
    if META_UNIT_RE.match(exp):
        return 'meta_learner'
    if _BY_NAME is None:
        from experiments.cliffs.cliffs_helpers import (
            SINGLE_DATASET_EXPERIMENTS as CLIFF_UNITS)
        _BY_NAME = {name: 'cliffs' for name in CLIFF_UNITS}
    if exp in _BY_NAME:
        return _BY_NAME[exp]
    return {'c': 'complexity', 's': 'similarity', 'n': 'noise'}[exp[0]]


def dataset_info(ds):
    """(domain, task_type, n_samples) with the registry populated first.

    kirby.registry starts empty and is filled by the experiment layer, so
    OP.dataset_info returns its default ('molecular', 'regression', None) for
    every dataset until something imports dataset_policy. Found 2026-12-16
    while checking the two Adams scans as Paper 3 datasets: a row built in a
    fresh process recorded domain 'molecular' for all 14 antibody datasets,
    and whether a dataset got activity-cliff units depended on the order the
    plan's functions were called in. Importing dataset_policy registers the
    table (it calls register_datasets at import).
    """
    import experiments.dataset_policy  # noqa: F401  (registers the datasets)
    return OP.dataset_info(ds)


def _suite_filter(category, ds, exps):
    """The suite's own skips (nucleotide, large-n), as the old ledger applied
    them: orchestrate.plan.category_experiments, in the suite's order."""
    allowed = OP.category_experiments(category, ds)
    if exps is None:
        return allowed
    return [e for e in allowed if e in exps]


def paper_units(paper, ds, n_folds=None, *, settings=None):
    """[(unit_key, category)] for one paper on one dataset, in run order."""
    table = PAPER2_EXPERIMENTS if paper == 2 else PAPER3_EXPERIMENTS
    domain, task, _ = dataset_info(ds)
    out = []
    for category, exps in table.items():
        if category == 'meta_learner':
            out += [(name, 'comparisons') for name in P2.scripts_for(ds, domain, settings)]
            out += [(META_UNIT.format(fold=i), category)
                    for i in range(int(n_folds or OP.n_outer_folds()))]
            continue
        if category == 'similarity' and domain == 'nucleotide':
            continue
        if category == 'cliffs' and domain != 'molecular':
            # Adelaide, 2026-11-04 (PAPER_3_OUTLINE.md): "Scope of the activity
            # cliff work: small molecules only, while the paper as a whole
            # keeps both small molecules and antibodies." Until 2026-11-18 this
            # also gave cliff units to antibody datasets. Nucleotide and
            # reaction sets were never given them: no cliff criterion exists.
            continue
        if category == 'noise':
            if ds in OP.NOISE_SKIP_DATASETS:
                continue
            if paper == 3:
                out += [(k, 'noise') for k in _paper3_noise_units(ds, exps)]
            else:
                out += [(k, 'noise') for k, _, _ in OP.noise_units(ds, experiments=exps)]
            continue
        if paper == 3 and category == 'similarity':
            out.extend((exp, category) for exp in exps)
            continue
        out += [(e, category) for e in _suite_filter(category, ds, exps)
                if not (paper == 2 and e == 'c04' and task == 'classification')]
    return out


def pretraining_units(ds, n_folds=None):
    """[unit_key] for the pretraining step on one dataset.

    One unit per outer fold per objective, named '<objective>__f<fold>'. A
    dataset outside her eleven gets none.
    """
    if ds not in PRETRAINING_DATASETS:
        return []
    n = int(n_folds or OP.n_outer_folds())
    return [PRETRAINING_UNIT.format(objective=o, fold=i)
            for o in PRETRAINING_OBJECTIVES for i in range(n)]


def noise_condition_hold(task, key):
    """Keep the requested comparison visible when its label rule is undefined."""
    exp, _, rest = key.partition('__')
    if exp not in ('n43', 'n44', 'n45', 'n44_cutoff_sweep', 'n44_variant_cleanups'):
        return None
    if rest.partition('__')[0] != 'binary_asymmetric':
        return None
    from experiments.dataset_policy import MULTICLASS_DATASETS
    classes = MULTICLASS_DATASETS.get(task)
    if classes and classes > 2:
        return f'{task} has {classes} classes. binary_asymmetric requires 2.'
    return None


def noise_rest_units(ds):
    """The paper3 noise-grid units (n43-n47) whose folds after fold 0 wait for
    her cuts. Same keys as in paper3; the step tells them apart."""
    return [k for k, c in paper_units(3, ds)
            if c == 'noise' and k.split('__', 1)[0] in PAPER3_FULL_GRID_NOISE]


def noise_rest_folds(n_folds):
    return tuple(f for f in range(int(n_folds)) if f not in NOISE_FIRST_FOLDS)


def unit_category(unit_key):
    return experiment_category(unit_key.split('__', 1)[0])


def _cleanup_names(names, field):
    if (not isinstance(names, list) or not names
            or not all(isinstance(name, str) and name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError(f'Expected a nonempty list of distinct names for {field}')
    return names


def _cleanup_conditions(ds):
    return [key.split('__')[1] for key in _paper3_noise_units(ds, ('n44',))]


def cleanup_cutoff(ds, settings):
    """The exact selection to send to n44 and hash for this prediction task."""
    cutoff = (settings.get('paper3') or {}).get('cutoff_sweep')
    if cutoff is None:
        return None
    from experiments.noise import n44_detect_and_clean as n44
    if not isinstance(cutoff, dict) or set(cutoff) != {'fold', 'conditions', 'levels', 'cleanups'}:
        raise ValueError('cutoff_sweep requires only fold, conditions, levels and cleanups')
    fold = cutoff['fold']
    if type(fold) is not int or fold not in range(5):
        raise ValueError('Select one outer fold from 0 to 4')
    conditions = _cleanup_names(cutoff['conditions'], 'cutoff_sweep.conditions')
    cleanups = _cleanup_names(cutoff['cleanups'], 'cutoff_sweep.cleanups')
    levels = cutoff['levels']
    if (not isinstance(levels, list) or not levels
            or any(type(x) not in (int, float) or x < 0 or not math.isfinite(x) for x in levels)
            or len(set(levels)) != len(levels)):
        raise ValueError('Select distinct finite nonnegative noise levels')
    by_task = {name: _cleanup_conditions(name) for name in n44.CUTOFF_DATASETS}
    unknown = set(conditions).difference(*by_task.values())
    if unknown:
        raise ValueError(f'Unknown cutoff sweep conditions {sorted(unknown)}')
    if set(cleanups).difference(n44.CLEANUPS):
        raise ValueError(f'Unknown cutoff sweep cleanups {sorted(set(cleanups).difference(n44.CLEANUPS))}')
    selected = None
    used = set()
    for name, allowed in by_task.items():
        applicable = [c for c in conditions if c in allowed]
        if not applicable:
            continue
        classification = dataset_info(name)[1] == 'classification'
        if classification and max(levels) > 1 or 'censoring' in applicable and max(levels) >= 1:
            raise ValueError(f'Invalid noise level for {name} in the cutoff sweep')
        if not any(levels) and any(c not in ('gaussian', 'uniform') for c in applicable):
            raise ValueError('Only gaussian and uniform have measurements at level 0 alone')
        available = n44.cleanups_for(classification, takes_weight=True)
        methods = [c for c in cleanups if c in available]
        if not methods:
            raise ValueError(f'No selected cleanup applies to {name}')
        used.update(methods)
        if name == ds:
            selected = dict(cutoff, conditions=applicable, cleanups=methods)
    if set(cleanups) - used:
        raise ValueError(f'No selected condition supports {sorted(set(cleanups) - used)}')
    if settings.get('paper3_smoke') and fold != 0:
        return None
    return selected


def _cleanup_variants(ds, path):
    from experiments.noise import n44_detect_and_clean as n44
    try:
        spec = json.loads(Path(path).read_text())
    except (TypeError, OSError, ValueError) as exc:
        raise ValueError(f'Cannot read variant_cleanups file: {exc}') from exc
    if not isinstance(spec, dict) or set(spec) != {'cliff_definitions', 'results'}:
        raise ValueError('variant_cleanups requires only cliff_definitions and results')
    if spec['cliff_definitions'] != 'all':
        _cleanup_names(spec['cliff_definitions'], 'cliff_definitions')
    if not isinstance(spec['results'], list) or not spec['results']:
        raise ValueError('Name the results for variant_cleanups')
    flags = ('oracle', n44.TWO_LEARNER_DETECTOR)
    detectors = (n44.REGISTRY_DETECTORS + n44.RESIDUAL_DETECTORS + n44.N41_DETECTORS
                 + n44.CONTROL_DETECTORS + flags + ('none',))
    allowed = {name: _cleanup_conditions(name) for name in PAPER3_DATASETS}
    selected = set()
    for item in spec['results']:
        if (not isinstance(item, dict) or set(item) - {'dataset', 'method', 'condition'}
                or not isinstance(item.get('method'), str)):
            raise ValueError('Each variant requires a method with optional dataset and condition')
        detector, _, cleanup = item['method'].partition('/')
        if detector not in detectors or cleanup not in n44.CLEANUPS:
            raise ValueError(f"Unknown variant method {item['method']!r}")
        if detector == 'none':
            compatible = cleanup in n44.SCORE_FREE_CLEANUPS
        else:
            compatible = n44._pairs_with(cleanup, detector, detector in flags)
            if detector in flags and cleanup in n44.NEIGHBOUR_CLEANUPS:
                compatible = False
        if not compatible:
            raise ValueError(f"Incompatible detector and cleanup {item['method']!r}")
        matched = False
        for name, conditions in allowed.items():
            if item.get('dataset', name) != name:
                continue
            classification = dataset_info(name)[1] == 'classification'
            if classification and (detector in n44.REGRESSION_ONLY_DETECTORS
                                   or detector == n44.TWO_LEARNER_DETECTOR):
                continue
            if cleanup not in n44.cleanups_for(classification, takes_weight=True):
                continue
            for condition in conditions:
                if item.get('condition', condition) != condition:
                    continue
                if detector == 'oracle' and condition not in n44.DETECTION_IS_DEFINED:
                    continue
                matched = True
                if name == ds:
                    selected.add(condition)
        if not matched:
            raise ValueError('No Paper 3 prediction task and condition match a selected variant')
    return spec, [c for c in allowed.get(ds, ()) if c in selected]


def cleanup_selections(ds, settings):
    """Use the same selection and active cliff definitions as n44.sweep_output."""
    from experiments.cliffs.required import n44_needs_definitions, n44_request_id
    from experiments.papers import cliff_settings

    opts = settings.get('paper3') or {}
    cutoff = cleanup_cutoff(ds, settings)
    requests = {}
    if cutoff is not None:
        requests['cutoff_sweep'] = (cutoff, None, cutoff['conditions'])
    if opts.get('variant_cleanups') is not None:
        spec, conditions = _cleanup_variants(ds, opts['variant_cleanups'])
        requests['variant_cleanups'] = (None, spec, conditions)
    planned = {}
    for label, (cut, variants, conditions) in requests.items():
        if not conditions:
            continue
        stored = cliff_settings.read(opts, ds) if n44_needs_definitions(variants) else None
        digest = n44_request_id(cut, variants, stored)
        for condition in conditions:
            key = f'n44_{label}__{condition}__{digest}'
            planned[key] = (label, condition, digest, cut, variants)
    return planned


def cleanup_requests(ds, settings):
    """Keep selected cleanups separate from the standard run."""
    return {key: selection[:3] for key, selection in cleanup_selections(ds, settings).items()}


def build_row(ds, n_folds=None, settings=None):
    """Each name is a prediction task, including each property of the same dataset."""
    if ds not in PAPER2_DATASETS:
        raise ValueError(f'Prediction task outside the Papers run list: {ds}')
    n = int(n_folds or (settings or {}).get('n_outer_folds') or OP.n_outer_folds())
    domain, task_type, n_samples = dataset_info(ds)
    papers = [2] if ds in PAPER2_DATASETS else []
    if ds in PAPER3_DATASETS:
        papers.append(3)
    stages = [OP._stage('reps', ['reps'])]
    for st in STEPS[1:STEPS.index('paper2')]:
        if st in COMPARISON_STEPS:
            stages.append(OP._stage(st, comparison_units(st, ds, n)))
            continue
        if st == PRETRAINING_COMPARISON:
            if ds in PRETRAINING_DATASETS:
                stages.append(OP._stage(st, [SEARCH_UNIT.format(fold=i) for i in range(n)]))
            continue
        if st == 'search_pruned' and settings:
            from experiments.papers import main_augmentation
            stages.append(OP._stage(st, main_augmentation.keys(settings, ds, range(n))))
            continue
        applicable = st != f'search_{REPS_EXCLUDED_SEARCH}' or ds in PRETRAINING_DATASETS
        stages.append(OP._stage(st, [SEARCH_UNIT.format(fold=i) for i in range(n)]
                                if applicable else []))
    stages.append(OP._stage('paper2', [k for k, _ in paper_units(2, ds, n, settings=settings)]
                            if 2 in papers else []))
    # One unit per outer fold per objective, on her eleven datasets only.
    stages.append(OP._stage(PRETRAINING_STEP, pretraining_units(ds, n)))
    stages.append(OP._stage('paper3', [k for k, _ in paper_units(3, ds)]
                            if 3 in papers else []))
    stages.append(OP._stage(NOISE_REST_STEP, noise_rest_units(ds) if 3 in papers else []))
    if settings and 3 in papers:
        selected = (settings.get('paper3') or {}).get('cliff_experiments')
        if selected is not None and not settings.get('paper3_smoke'):
            if not isinstance(selected, list) or set(selected).difference(CLIFF_EXPERIMENTS):
                raise ValueError('Expected a list of named cliff experiments')
            keep = set(selected)
            if 'definition_agreement' in keep:
                keep.add('cliff_sets')
            for key in set(CLIFF_EXPERIMENTS).difference(keep):
                stages[-2]['units'].pop(key, None)
        for key, (label, _, _) in cleanup_requests(ds, settings).items():
            stages[-2]['units'][key] = OP._unit()
            if label == 'variant_cleanups':
                stages[-1]['units'][key] = OP._unit()
    return {'kind': 'dataset', 'dataset': ds, 'domain': domain,
            'task_type': task_type, 'n_samples': n_samples, 'papers': papers,
            'mem': OP.mem_class(ds), 'priority': OP.default_priority(ds),
            'claim': None, 'stages': stages}


def sweep_rows(settings):
    """Only approved task-specific fits. A sweep never enrolls a task in Paper 2."""
    if settings.get('paper3_smoke') or (settings.get('worker_smoke') and model_sweep.SMOKE not in settings):
        return
    for task in model_sweep.tasks(settings):
        name = model_sweep.PREFIX + task
        fits = model_sweep.units(task, settings)
        options = settings[model_sweep.STEP][task]
        mem = options.get('mem', OP.mem_class(task))
        priority = options.get('priority', OP.default_priority(task))
        if mem not in OP.MEM_GB or type(priority) is not int:
            raise ValueError(f'Check memory and priority for {task}')
        yield name, dict(kind=model_sweep.STEP, dataset=task, papers=[2], mem=mem,
                         priority=priority, claim=None, stages=[OP._stage(model_sweep.STEP, fits)])


def build_rows(datasets=None):
    names = list(PAPER2_DATASETS if datasets is None else datasets)
    unknown = [d for d in names if d not in PAPER2_DATASETS]
    if unknown:
        raise SystemExit(f'not in either paper: {unknown}')
    if not names or len(names) != len(set(names)):
        raise ValueError('Expected a nonempty list of distinct prediction tasks')
    return {**{d: build_row(d) for d in names}, **dict(comparison_rows(names))}


# ── Holds ──────────────────────────────────────────────────────────────────

_GRID_SEEN = {'mtime': None, 'names': frozenset(), 'models': {}}


def _model_names(entry):
    """An empty tuple means no choice. None marks an invalid entry for this task."""
    if not isinstance(entry, dict) or not isinstance(entry.get('general', {}), dict):
        return None
    names = entry.get('general', {}).get('models')
    if names is None:
        return ()
    if (not isinstance(names, list)
            or any(not isinstance(m, str) or not re.fullmatch('[a-zA-Z0-9_]+', m) for m in names)
            or len(set(names)) != len(names)):
        return None
    return tuple(names)


def _registered_models(ds):
    """A task may lack a model choice. An unreadable grid cannot define a plan."""
    import json
    from experiments.decided_grid import GRID_FILE, ROW_ALIASES, _table
    try:
        st = os.stat(GRID_FILE)
        mt = st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size
        if mt != _GRID_SEEN['mtime']:
            data = json.loads(Path(GRID_FILE).read_text())['datasets']
            if not isinstance(data, dict) or not data:
                raise ValueError('Expected prediction tasks')
            _GRID_SEEN['models'] = {key: _model_names(entry) for key, entry in data.items()}
            _GRID_SEEN['names'] = frozenset(data)
            _GRID_SEEN['mtime'] = mt
            _table.cache_clear()
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f'Cannot read model lists from {GRID_FILE}. {exc}') from exc
    requested = _GRID_SEEN['models'].get(ROW_ALIASES.get(ds, ds), ())
    if requested is None:
        raise ValueError(f'Cannot read model lists from {GRID_FILE}. Invalid model list for {ds}')
    return requested


def models_recorded(ds):
    return bool(_registered_models(ds))


def comparison_units(step, ds, n):
    keys = full_check_units(ds, n)
    if step == REDUCED_STEP:
        return [key.replace('full__', 'reduced__', 1) for key in keys]
    if step != FULL_CHECK_STEP:
        raise ValueError(f'Unknown comparison {step}')
    return keys


def full_check_units(ds, n):
    """A separate comparison for every registered model on every outer fold."""
    models = _registered_models(ds)
    return [FULL_CHECK_UNIT.format(model=m, fold=i) for i in range(n) for m in models]


def model_hold(ds):
    """A worker cannot complete the requested search if an exclusion removes a model."""
    from experiments.dataset_policy import resolve_model_skips

    try:
        if not models_recorded(ds):
            return 'models not recorded in decided_grid.json'
        requested = _registered_models(ds)
    except ValueError as exc:
        return str(exc)
    excluded = sorted(set(resolve_model_skips(ds, 'none')).intersection(requested))
    if excluded:
        return f"{ds} requires {', '.join(excluded)} but the dataset policy excludes the model"
    return None


def unit_deps(stage_name, unit_key):
    return list(AFTER.get(unit_key.split('__', 1)[0], ()))


# ── Commands ───────────────────────────────────────────────────────────────

def result_file(run_root, stage_name, ds, unit_key):
    """The unit's final result file, or None (reps and search units write
    into the cache, not the run)."""
    if stage_name not in RESULT_STEPS:
        return None
    if stage_name == PRETRAINING_COMPARISON:
        if ds not in PRETRAINING_DATASETS or unit_key not in {SEARCH_UNIT.format(fold=i) for i in range(5)}:
            raise ValueError(f'Invalid pretraining comparison for {ds} {unit_key}')
        return Path(run_root) / stage_name / ds / f'{unit_key}.json'
    if stage_name in COMPARISON_STEPS:
        pattern = REDUCED_UNIT_RE if stage_name == REDUCED_STEP else FULL_CHECK_UNIT_RE
        if ds not in PAPER2_DATASETS or not pattern.fullmatch(unit_key):
            raise ValueError(f'Invalid comparison for {ds} {unit_key}')
        return Path(run_root) / stage_name / ds / f'{unit_key}.json'
    if stage_name == model_sweep.STEP:
        if not ds.startswith(model_sweep.PREFIX):
            raise ValueError('A model sweep needs a separate prediction task entry')
        return model_sweep.result_file(run_root, ds[len(model_sweep.PREFIX):], unit_key)
    if unit_key.startswith(('n44_cutoff_sweep__', 'n44_variant_cleanups__')):
        label, condition, digest = unit_key[4:].split('__')
        folder = 'noise_rest' if stage_name == NOISE_REST_STEP else 'noise'
        return (Path(run_root) / folder / label / digest / 'n44_detect_and_clean'
                / f'{ds}__{condition}.json')
    if stage_name == 'paper2':
        from experiments.papers import paper2_comparisons
        if paper2_comparisons.named(unit_key):
            return paper2_comparisons.result_file(run_root, unit_key)
    if stage_name == 'paper2' and unit_key in P2.SCRIPTS:
        return P2.result_file(run_root, ds, unit_key)
    if unit_key in MOLECULEACE_CHECKS:
        return Path(run_root) / 'comparisons' / (unit_key + '.json')
    if unit_key in COMPARISONS:
        base = Path(run_root) / 'comparisons'
        if unit_key in METRIC_UNITS:
            return base / unit_key / 'scores.jsonl'
        return base / f'{unit_key}.json'
    if unit_key in CLIFF_EXPERIMENTS:
        return Path(run_root) / 'cliffs' / unit_key / f'{ds}.json'
    if stage_name == PRETRAINING_STEP:
        return Path(run_root) / PRETRAINING_DIR / f'{ds}__{unit_key}.json'
    if META_UNIT_RE.match(unit_key):
        return Path(run_root) / META_DIR / f'{ds}__{unit_key}.json'
    exp = unit_key.split('__', 1)[0]
    cond = unit_key.split('__', 1)[1] if '__' in unit_key else None
    name = f'{ds}__{cond}.json' if cond else f'{ds}.json'
    base = Path(run_root) / (CATEGORY_DIR['noise_rest'] if stage_name == NOISE_REST_STEP
                             else CATEGORY_DIR[unit_category(unit_key)])
    dirs = sorted(d for d in base.glob(f'{exp}_*') if d.is_dir()) if base.is_dir() else []
    for d in dirs:
        if (d / name).exists():
            return d / name
    return (dirs[0] if dirs else base / f'{exp}_?') / name
