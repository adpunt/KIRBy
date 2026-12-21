"""Dataset-specific cost/skip policy and the dataset registry.

These live in the experiment layer, NOT in the published framework.
Importing this module registers the policy + registry with kirby via
injection hooks.
"""

import os
from typing import List, Optional

from kirby.find_best_hybrid import (
    register_model_skip_policy,
    register_budget_policy,
)
from kirby.registry import DatasetInfo, register_datasets, QM9_EXTRA_PROPERTIES


# =============================================================================
# MODEL SKIP POLICY
# =============================================================================
#
# Datasets / conditions where a model is verified unfinishable under the
# SLURM wall. Filenames are unchanged; cache metadata reflects the reduced
# list, so old caches built with the skipped model present will be
# invalidated and rebuilt.

_DOMAIN_MODEL_SKIPS = {
    # Ridge is INTENTIONALLY retained for nucleotide (user decision 2026-07-18):
    # classical linear models are competitive with trees on nucleotide one-hot/
    # k-mer reps, and ridge is allowed ONLY here (removed everywhere else). It is
    # injected by _resolve_models for nt_*/gb_* datasets; do not re-add it to this
    # skip list. NOTE the cost: ridge at n=20k-33k x wide rep x 1080 configs runs
    # ~22-37h per condition on the largest nucleotide sets -- budget for it.
    # knn dropped: 13% of time per condition, weakest contributor to nucleotide
    # hybrids in prior surveys. xgboost dropped: near-redundant with lightgbm
    # (both gradient-boosted trees); keeping lightgbm as the faster of the two.
    # svm: never run on any nucleotide dataset (Adelaide, 2026-12-09: "ensure
    # SVM is never run"). Measured that day on nt_promoter_tata at 5,000
    # sequences: an svm configuration took 42 s at budget 500 and 81 s at
    # budget 1000, against 8 s and 14 s for lightgbm.
    'nucleotide': ['knn', 'xgboost', 'svm'],
}

# Per (domain, strategy) extra skips, applied on top of _DOMAIN_MODEL_SKIPS.
# Use this when the same model-pruning rule applies to every dataset in a
# domain for a specific augmentation strategy (avoids enumerating 20+ rows
# in _DATASET_STRATEGY_SKIPS).
_DOMAIN_STRATEGY_SKIPS = {
    # Nucleotide capped at n=20k-100k blew the wall. Domain already skips
    # ridge/knn/xgboost. svm auto-skipped at n>10000. Dropping mlp leaves
    # [rf, lightgbm] -- both tree-based, hybrid stays methodologically
    # defensible while capped becomes feasible (~40% cut).
    ('nucleotide', 'capped'): ['mlp'],
    # uncapped mirrors capped: uncapped runs the A/B refit loop (>= as
    # expensive per row as capped) and currently left mlp in -- drop it so
    # nucleotide uncapped also leaves [rf, lightgbm].
    ('nucleotide', 'uncapped'): ['mlp'],
}

_DATASET_STRATEGY_SKIPS = {
    # Augmentation reps blow these up under the wall.
    ('flab_thermo_tresanco', 'uncapped'): ['gp', 'mlp'],
    ('tcga_luad_vs_lusc',    'uncapped'): ['gp'],
    ('ddg_combined',         'uncapped'): ['gp'],
    # tcga_brca_pam50 n=821 sits under the n>1000 GP cap, but GP still
    # dominated 72% of general/uncapped (44h of 60h). Skip across all
    # strategies to make capped fit the wall.
    ('tcga_brca_pam50',      'none'):     ['gp'],
    ('tcga_brca_pam50',      'uncapped'): ['gp'],
    ('tcga_brca_pam50',      'capped'):   ['gp'],

    # --- Capped restrictions for large-n datasets ---
    # Capped at n>=2k did not finish under the wall. Per-model timing on
    # adme_hlm general/capped (7 models): rf 30-50%, xgboost 16-25%,
    # lightgbm 17%, mlp 15%, svm 12%, knn 13%. Dropping mlp/svm/knn keeps
    # tree-based ensemble + ridge baseline. Both precompute and
    # experiment-time find_best_hybrid calls route through the skip policy
    # so cache keys match -- no on-the-fly recompute. Direct
    # create_hybrid(..., 'capped', ...) callers use a single model for
    # augmentation selection (default RF), so they are unaffected.

    # n=2k-5k molecular/reaction: skip [mlp, svm, knn]
    ('adme_hlm',          'capped'): ['mlp', 'svm', 'knn'],
    ('adme_mdr1',         'capped'): ['mlp', 'svm', 'knn'],
    ('adme_rlm',          'capped'): ['mlp', 'svm', 'knn'],
    ('caco2',             'capped'): ['mlp', 'svm', 'knn'],
    ('logd',              'capped'): ['mlp', 'svm', 'knn'],
    ('bh_doyle_plates',   'capped'): ['mlp', 'svm', 'knn'],

    # n=5k-10k molecular: also skip rf (slowest per config at this scale)
    ('herg',              'capped'): ['mlp', 'svm', 'knn', 'rf'],
    ('qm9',               'capped'): ['mlp', 'svm', 'knn', 'rf'],

    # DTA n>50k: svm auto-skipped at n>10000 by _max_samples.
    # Keep gradient boosters + ridge only.
    ('bindingdb_kd',      'capped'): ['mlp', 'rf', 'knn'],
    ('kiba',              'capped'): ['mlp', 'rf', 'knn'],
    ('davis',             'capped'): ['mlp', 'rf', 'knn'],  # n~29k, mirrors kiba

    # --- uncapped mirrors capped for the large datasets ---
    # uncapped is the A/B-refit loop (>= capped's per-row cost) but
    # previously dropped far fewer models than capped, so it stalled on the
    # same big sets. Mirror each dataset's capped row into uncapped. svm is
    # already auto-cut at n>5000, so it is not re-listed here. Scoped to the
    # genuinely large sets only -- the 2k-5k molecular/reaction sets finish
    # uncapped fine and are deliberately omitted.
    # Large molecular (n>5k): keep the existing [mlp,knn,rf] cut AND add ridge
    # (ridge is single-threaded and was 25-33% of uncapped — the thread-fix
    # does nothing for it). Leaves [xgboost, lightgbm] only, both multi-core.
    # (2026-06-21 cost-cut plan, "wall-safe" choice. logd added to match.)
    ('herg',              'uncapped'): ['mlp', 'knn', 'rf', 'ridge'],
    ('qm9',               'uncapped'): ['mlp', 'knn', 'rf', 'ridge'],
    ('logd',              'uncapped'): ['mlp', 'knn', 'rf', 'ridge'],
    # bindingdb_kd / kiba now skip uncapped ENTIRELY (UNCAPPED_SKIP_DATASETS in
    # precompute_hybrids.py); these rows are harmless leftovers. davis keeps
    # uncapped (just budget-capped) with the original [mlp,rf,knn] cut.
    ('bindingdb_kd',      'uncapped'): ['mlp', 'rf', 'knn'],
    ('kiba',              'uncapped'): ['mlp', 'rf', 'knn'],
    ('davis',             'uncapped'): ['mlp', 'rf', 'knn'],  # n~29k, mirrors kiba

    # Antibody-large (Group D): drop the single-threaded models (svm/gp/mlp/
    # ridge) from uncapped — the thread-fix can't help them and they dominate
    # the tail. Leaves [xgboost, lightgbm, rf, knn], all multi-core.
    # (2026-06-21 cost-cut plan, Lever 1.)
    ('flab_binding_koenig',     'uncapped'): ['svm', 'gp', 'mlp', 'ridge'],
    ('flab_expression_koenig',  'uncapped'): ['svm', 'gp', 'mlp', 'ridge'],
    ('flab_binding_adams',      'uncapped'): ['svm', 'gp', 'mlp', 'ridge'],
    ('flab_expression_adams',   'uncapped'): ['svm', 'gp', 'mlp', 'ridge'],
    ('flab_binding_phillips_h3','uncapped'): ['svm', 'gp', 'mlp', 'ridge'],
}


def _domain_for_skip(dataset_name: Optional[str]) -> Optional[str]:
    """Cheap inline copy of precompute_hybrids._get_domain for skip lookups."""
    if not dataset_name:
        return None
    if dataset_name.startswith(('nt_', 'gb_')):
        return 'nucleotide'
    return None  # other domains have no current skips


# knn is never skipped (owner's decision, 2026-09-12). The lists above still
# name it on nucleotide, on herg/qm9/logd in both capped and uncapped, on
# caco2/bh_doyle_plates/the three adme sets when capped, and on
# bindingdb_kd/kiba/davis in both. Two reasons are written beside those entries:
# saving time, and a belief that knn is the weakest contributor. The measurement
# says otherwise — tuning knn helps on 6 of 8 datasets and makes the search pick
# a different recipe — so the belief is contradicted, and time is not a reason to
# cut. The entries are left in place so the record of what was cut, and when,
# survives; this set removes knn from whatever they resolve to.
#
# This changes nothing for the ordinary precompute. knn is model tier 'extra', so
# models=None never scores it and the skip list never had anything to remove. It
# matters only where a caller names knn explicitly: MAIN_MODELS_WITH_KNN (the
# --with-knn pass s02 needs) and DISTANCE_MODELS (the distance lineage). Before
# this, the strip collapsed that six-name request back to the five-name one on
# herg, qm9 and logd in both conditions, leaving only the un-augmented condition
# able to answer s02's question on those datasets.
_NEVER_SKIPPED = {'knn'}


def resolve_model_skips(dataset_name: Optional[str],
                        strategy: Optional[str]) -> List[str]:
    """List of model names to skip for this (dataset, strategy) combo."""
    skip: set = set()
    domain = _domain_for_skip(dataset_name)
    if domain and domain in _DOMAIN_MODEL_SKIPS:
        skip.update(_DOMAIN_MODEL_SKIPS[domain])
    if domain and strategy:
        ds_key = (domain, strategy)
        if ds_key in _DOMAIN_STRATEGY_SKIPS:
            skip.update(_DOMAIN_STRATEGY_SKIPS[ds_key])
    if dataset_name and strategy:
        key = (dataset_name, strategy)
        if key in _DATASET_STRATEGY_SKIPS:
            skip.update(_DATASET_STRATEGY_SKIPS[key])
    skip -= _NEVER_SKIPPED
    return list(skip)


register_model_skip_policy(resolve_model_skips)


# =============================================================================
# BUDGET POLICY  (REMOVED 2026-09-10 — owner's decision)
# =============================================================================
#
# There is no budget cap. `_BUDGET_CAP_MAX = 1000` and `resolve_budget_cap`
# stood here until 2026-09-10 and dropped every budget above 1000 features on
# 35 of the 70 datasets: adme_hlm, adme_mdr1, adme_rlm, caco2, herg, herg_ki,
# logd, qm9, flab_binding_koenig, flab_expression_koenig, flab_binding_adams,
# flab_expression_adams, flab_binding_phillips_h3, davis, and every nt_*/gb_*.
# It was raised 500 -> 1000 earlier the same day and then removed outright.
#
# WHY IT WENT. It was a cost cut (2026-06-21 plan), justified by "budgets above
# ~250 contributed dominant wall time" — a statement about hours, not about the
# budget axis being degenerate, broken or undefined there. It also removed
# exactly the measurement c33 exists to make: on herg_ki it dropped 1412, 1695,
# 2000, 2260, 4000 and 8000, every budget above that dataset's training row
# count, and herg_ki is the one local dataset with the power to show a small
# drop above the line. logd, caco2, nt_promoter_tata and flab_expression_koenig
# lost their above-the-line budgets the same way.
#
# WHAT IT COSTS TO HAVE REMOVED IT. The budget list is part of the search cache
# key, so every search on those 35 datasets now asks for a key it has never
# written. Nothing cached is wrong or lost; none of it is reused either. Those
# searches re-run, and they re-run over a longer budget axis than before.
#
# The `register_budget_policy` mechanism in find_best_hybrid is untouched and
# still works. Nothing registers a policy now, so `_apply_budget_policy` is a
# pass-through. Registering one again re-creates this defect — c33 checks for
# it explicitly and prints what a policy dropped (`budget_policy_cut`).


# =============================================================================
# DATASET REGISTRY
# =============================================================================
#
# Conventions used when populating:
# - Molecular regression -> 'rmse' (lower_is_better=True).
# - Antibody regression -> 'spearman' (lower_is_better=False).
#     Exception: graphinity_* uses 'pearson' to match the paper's reported
#     numbers (see opig_graphinity_ddg.py benchmark table).
# - DTA regression -> 'ci' (concordance index, lower_is_better=False).
# - TCGA binary classification -> 'auc'.
#     TCGA multi-class -> 'f1_weighted'.
# - Reaction regression -> 'rmse'.
# - Nucleotide classification -> 'mcc' (Matthews correlation coefficient).
# - Antibody binary classification -> 'auc'.
# - Per-series (sequence classification) -> 'accuracy', which is every per-series
#     source's own metric. RoBo6's source prints macro F1 beside it; the entry
#     carries accuracy and macro F1 is a second number to report.
# - Per-time-step (sequence labelling) -> each source's own metric: 'f1_macro'
#     (FI-2010, LOBench), 'daily_ic' (Qlib, MASTER), 'r2_uncentred' (corporate
#     bonds, the option panel). 'daily_ic' and 'r2_uncentred' are declared in
#     kirby.registry.EXTRA_METRICS, 'f1_macro' both there and in BUILTIN_METRICS.
#
# When the experiment requires a different metric (chembl_qsar was MAE until 2026-11-01),
# the registry reflects that -- the registry is descriptive of the dataset,
# not prescriptive of a family default.

DATASET_REGISTRY_DATA = {
    # -- Molecular regression --
    'herg_ki':      DatasetInfo('herg_ki',      'regression', 'rmse',     True,  'molecular', n_samples=1412, notes='ChEMBL Ki, pKi target. Not the TDC binary herg.'),
    # herg_ic50 had no entry before 2026-11-01. n_samples counts measurement
    # rows (what load_data returns): 12,008 measurements of 9,802 molecules.
    'herg_ic50':    DatasetInfo('herg_ic50',    'regression', 'rmse',     True,  'molecular', n_samples=12008, notes='ChEMBL hERG IC50, pIC50, one row per measurement; replicate_groups says which rows are one molecule.'),
    'caco2':        DatasetInfo('caco2',        'regression', 'rmse',     True,  'molecular'),
    'logd':         DatasetInfo('logd',         'regression', 'rmse',     True,  'molecular'),
    'qm9':          DatasetInfo('qm9',          'regression', 'rmse',     True,  'molecular', notes='Subsampled to 5,000 molecules (Adelaide, 2026-11-04), down from 10,000. Tried and reverted twice before (2026-10-06, 2026-11-04) because the stored representation files hold the 10,000-molecule sample and are refused until rebuilt.'),
    # The other QM9 properties as their own datasets (Adelaide, 2026-10-30, for
    # the blueprint transfer): same 10,000 molecules, same pool, another label.
    **{f'qm9_{p}': DatasetInfo(f'qm9_{p}', 'regression', 'rmse', True, 'molecular',
                               notes=f'QM9 property {p}; same sample as qm9.')
       for p in QM9_EXTRA_PROPERTIES},
    'adme_hlm':     DatasetInfo('adme_hlm',     'regression', 'rmse',     True,  'molecular', notes='Polaris ADME-Fang.'),
    'adme_rlm':     DatasetInfo('adme_rlm',     'regression', 'rmse',     True,  'molecular', notes='Polaris ADME-Fang.'),
    'adme_mdr1':    DatasetInfo('adme_mdr1',    'regression', 'rmse',     True,  'molecular', notes='Polaris ADME-Fang.'),

    # -- Molecular classification --
    'herg':         DatasetInfo('herg',         'classification', 'auc',  False, 'molecular', notes='TDC/Lhasa binary hERG blocker, ~10K. Distinct from herg_ki. Used by federated experiments.'),
    'lhasa_herg':   DatasetInfo('lhasa_herg',   'classification', 'auc',  False, 'molecular', notes="Lhasa's own curated binary hERG set. Same representation pool as 'herg' (owner, 2026-09-17). Loaded through federated_helpers.load_lhasa_herg_data, which supplies no augmentation representations, so it has the 'none' condition only."),

    # -- Antibody regression, inter-family --
    'flab_thermo_tresanco':         DatasetInfo('flab_thermo_tresanco',         'regression', 'spearman', False, 'antibody'),
    'flab_pk_jain_heprt':           DatasetInfo('flab_pk_jain_heprt',           'regression', 'spearman', False, 'antibody'),
    'flab_pk_jain_fcrnrt':          DatasetInfo('flab_pk_jain_fcrnrt',          'regression', 'spearman', False, 'antibody'),
    'flab_polyreact_jain_cic':      DatasetInfo('flab_polyreact_jain_cic',      'regression', 'spearman', False, 'antibody'),
    'flab_aggregation_jain_hicrt':  DatasetInfo('flab_aggregation_jain_hicrt',  'regression', 'spearman', False, 'antibody'),
    'flab_thermo_jain':             DatasetInfo('flab_thermo_jain',             'regression', 'spearman', False, 'antibody'),
    'abcov_kd':                     DatasetInfo('abcov_kd',                     'regression', 'spearman', False, 'antibody'),
    'flab_aggregation_jain':        DatasetInfo('flab_aggregation_jain',        'regression', 'spearman', False, 'antibody'),
    'flab_immunogenicity_marks':    DatasetInfo('flab_immunogenicity_marks',    'regression', 'spearman', False, 'antibody'),
    'flab_polyreact_jain_bvp':      DatasetInfo('flab_polyreact_jain_bvp',      'regression', 'spearman', False, 'antibody'),

    # -- Antibody regression, DMS / mutation-scan --
    'ddg_combined':                 DatasetInfo('ddg_combined',                 'regression', 'spearman', False, 'antibody', notes='AB-Bind + SKEMPI combined DDG.'),
    'flab_binding_koenig':          DatasetInfo('flab_binding_koenig',          'regression', 'spearman', False, 'antibody'),
    'flab_expression_koenig':       DatasetInfo('flab_expression_koenig',       'regression', 'spearman', False, 'antibody'),
    # adams-binding and phillips are CENSORED assays (65.6% clamped at the Tite-Seq
    # ceiling; 88.4% on the SPR floor), so they are scored as binder/non-binder.
    # The loader binarises them; these entries must agree or the metric dispatch
    # will ask for a Spearman on a 0/1 label.
    'flab_binding_adams':           DatasetInfo('flab_binding_adams',           'classification', 'auc', False, 'antibody'),
    'flab_expression_adams':        DatasetInfo('flab_expression_adams',        'regression', 'spearman', False, 'antibody'),
    'flab_binding_phillips_h3':     DatasetInfo('flab_binding_phillips_h3',     'classification', 'auc', False, 'antibody'),
    'abagym_Ang2':                  DatasetInfo('abagym_Ang2',                  'regression', 'spearman', False, 'antibody', n_samples=397),
    'abagym_EGFR':                  DatasetInfo('abagym_EGFR',                  'regression', 'spearman', False, 'antibody', n_samples=659),
    'abagym_HER2':                  DatasetInfo('abagym_HER2',                  'regression', 'spearman', False, 'antibody', n_samples=146),
    'abagym_lysozyme':              DatasetInfo('abagym_lysozyme',              'regression', 'spearman', False, 'antibody', n_samples=627),
    'abagym_VEGF':                  DatasetInfo('abagym_VEGF',                  'regression', 'spearman', False, 'antibody', n_samples=418),

    # -- Antibody classification --
    'tz_her2_binary':         DatasetInfo('tz_her2_binary',         'classification', 'auc',         False, 'antibody', n_samples=5000, notes='Trastuzumab-HER2 binary. Stratified subsample from 524K.'),
    'tz_her2_multiclass':     DatasetInfo('tz_her2_multiclass',     'classification', 'f1_weighted', False, 'antibody', n_samples=5000, notes='Trastuzumab-HER2 multi-class.'),
    'humanness_therapeutic':  DatasetInfo('humanness_therapeutic',  'classification', 'auc',         False, 'antibody', n_samples=564,  notes='IMGT/mAb-DB via BioPhi.'),
    'humanness_species':      DatasetInfo('humanness_species',      'classification', 'auc',         False, 'antibody', notes='OAS FASTA (Zenodo 10562968). Human vs non-human.'),

    # -- Antibody regression, Ginkgo developability --
    # Pre-computed 5-fold hierarchical cluster splits from GDPa1.
    'ginkgo_acsins':        DatasetInfo('ginkgo_acsins',      'regression', 'spearman', False, 'antibody', n_samples=242),
    'ginkgo_colloidal':     DatasetInfo('ginkgo_colloidal',   'regression', 'spearman', False, 'antibody', n_samples=242),
    'ginkgo_heparin':       DatasetInfo('ginkgo_heparin',     'regression', 'spearman', False, 'antibody', n_samples=94),
    'ginkgo_hic':           DatasetInfo('ginkgo_hic',         'regression', 'spearman', False, 'antibody', n_samples=242),
    'ginkgo_pr_cho':        DatasetInfo('ginkgo_pr_cho',      'regression', 'spearman', False, 'antibody', n_samples=197),
    'ginkgo_titer':         DatasetInfo('ginkgo_titer',       'regression', 'spearman', False, 'antibody', n_samples=239),
    # The remaining three of the nine properties opig_ginkgo_developability
    # sweeps. They were absent, so _resolve_dataset_metric raised on them, the
    # `except Exception` around the search swallowed it, and the run finished
    # and wrote a results file with no hybrid rows for those three. Same source
    # file, same loader, same task and metric as the six above — see
    # GINKGO_PROPERTIES in src/kirby/datasets/ginkgo_dev.py. n_samples is left
    # unset rather than guessed: the six above carry counts somebody measured,
    # and it is only used for reporting and the model caps.
    'ginkgo_tm2':           DatasetInfo('ginkgo_tm2',         'regression', 'spearman', False, 'antibody'),
    'ginkgo_purity':        DatasetInfo('ginkgo_purity',      'regression', 'spearman', False, 'antibody'),
    'ginkgo_aggregation':   DatasetInfo('ginkgo_aggregation', 'regression', 'spearman', False, 'antibody'),

    # -- TCGA classification --
    'tcga_luad_vs_lusc':    DatasetInfo('tcga_luad_vs_lusc',  'classification', 'auc',         False, 'tcga', n_samples=1016, notes='LUAD vs LUSC binary.'),
    'tcga_brca_pam50':      DatasetInfo('tcga_brca_pam50',    'classification', 'f1_weighted', False, 'tcga', n_samples=900,  notes='BRCA PAM50 4-class.'),

    # -- Reaction regression --
    'buchwald_hartwig':     DatasetInfo('buchwald_hartwig',   'regression', 'rmse', True, 'reaction'),
    'bh_doyle_plates':      DatasetInfo('bh_doyle_plates',    'regression', 'rmse', True, 'reaction', notes='Doyle HTE plates.'),
    'suzuki':               DatasetInfo('suzuki',             'regression', 'rmse', True, 'reaction', notes='Suzuki-Miyaura HTE yields. Registered 2026-09-12: opig_cgr_comparison loads it as its third reaction dataset and was already hardcoding rmse for all three. Matches the other two reaction sets.'),

    # -- Nucleotide classification --
    # NT Revised + Genomic Benchmarks.
    'nt_H2AFZ':                     DatasetInfo('nt_H2AFZ',                    'classification', 'mcc', False, 'nucleotide', n_samples=33000),
    'nt_H3K27ac':                   DatasetInfo('nt_H3K27ac',                  'classification', 'mcc', False, 'nucleotide', n_samples=31616),
    'nt_H3K27me3':                  DatasetInfo('nt_H3K27me3',                 'classification', 'mcc', False, 'nucleotide', n_samples=33000),
    'nt_H3K36me3':                  DatasetInfo('nt_H3K36me3',                 'classification', 'mcc', False, 'nucleotide', n_samples=33000),
    'nt_H3K4me1':                   DatasetInfo('nt_H3K4me1',                  'classification', 'mcc', False, 'nucleotide', n_samples=33000),
    'nt_H3K4me2':                   DatasetInfo('nt_H3K4me2',                  'classification', 'mcc', False, 'nucleotide', n_samples=32138),
    'nt_H3K4me3':                   DatasetInfo('nt_H3K4me3',                  'classification', 'mcc', False, 'nucleotide', n_samples=18244, notes='Saturated.'),
    'nt_H3K9ac':                    DatasetInfo('nt_H3K9ac',                   'classification', 'mcc', False, 'nucleotide', n_samples=24278, notes='Saturated.'),
    'nt_H3K9me3':                   DatasetInfo('nt_H3K9me3',                  'classification', 'mcc', False, 'nucleotide', n_samples=28288, notes='Hardest nt task.'),
    'nt_H4K20me1':                  DatasetInfo('nt_H4K20me1',                 'classification', 'mcc', False, 'nucleotide', n_samples=32270),
    'nt_promoter_all':              DatasetInfo('nt_promoter_all',             'classification', 'mcc', False, 'nucleotide', n_samples=31584, notes='Saturated.'),
    'nt_promoter_tata':             DatasetInfo('nt_promoter_tata',            'classification', 'mcc', False, 'nucleotide', n_samples=5274,  notes='Smallest nt dataset.'),
    'nt_promoter_no_tata':          DatasetInfo('nt_promoter_no_tata',         'classification', 'mcc', False, 'nucleotide', n_samples=31372, notes='Saturated.'),
    'gb_human_nontata_promoters':   DatasetInfo('gb_human_nontata_promoters',  'classification', 'mcc', False, 'nucleotide', n_samples=36131, notes='GB dataset, 5 groups. Classicals dominate.'),
    'gb_human_enhancers_cohn':      DatasetInfo('gb_human_enhancers_cohn',     'classification', 'mcc', False, 'nucleotide', n_samples=27791, notes='GB dataset, 5 groups.'),
    'nt_enhancers':                 DatasetInfo('nt_enhancers',                'classification', 'mcc', False, 'nucleotide', n_samples=33000),
    'nt_enhancers_types':           DatasetInfo('nt_enhancers_types',          'classification', 'mcc', False, 'nucleotide', n_samples=33000),
    'nt_splice_sites_acceptors':    DatasetInfo('nt_splice_sites_acceptors',   'classification', 'mcc', False, 'nucleotide', n_samples=33000),
    'nt_splice_sites_donors':       DatasetInfo('nt_splice_sites_donors',      'classification', 'mcc', False, 'nucleotide', n_samples=33000),
    'gb_demo_coding_vs_intergenomic_seqs': DatasetInfo('gb_demo_coding_vs_intergenomic_seqs', 'classification', 'mcc', False, 'nucleotide', n_samples=100000, notes='GB demo, 5 groups. Saturated task (n=100K).'),
    'gb_demo_human_or_worm':        DatasetInfo('gb_demo_human_or_worm',       'classification', 'mcc', False, 'nucleotide', n_samples=100000, notes='GB demo, 5 groups. Classicals win this task.'),

    # -- DTA regression --
    'davis':            DatasetInfo('davis',        'regression', 'ci', False, 'dta'),
    'kiba':             DatasetInfo('kiba',         'regression', 'ci', False, 'dta'),
    'bindingdb_kd':     DatasetInfo('bindingdb_kd', 'regression', 'ci', False, 'dta', notes='TDC BindingDB_Kd, ~52K pairs.'),
    'metz':             DatasetInfo('metz',         'regression', 'ci', False, 'dta', notes='TDC Metz kinase Ki, ~35K pairs. TDC name "Metz".'),

    # -- OPIG meta-entries --
    # These cover experiment "families" that use the same underlying loader
    # with a per-variant suffix. Use condition_suffix= on find_best_hybrid
    # to keep cache entries distinct while sharing metric/task semantics.
    # rmse since 2026-11-01 (Adelaide), like every other molecular regression
    # set; was mae. Every fit also stores mae, r2, spearman and pearson.
    'chembl_qsar':      DatasetInfo('chembl_qsar',     'regression',     'rmse', True, 'molecular', notes='Parent registry entry, read by opig_activity_cliff_qsar only: find_best_hybrid(dataset_name="chembl_qsar", condition_suffix="{target}"). The run list uses chembl_qsar_d2, chembl_qsar_fxa, chembl_qsar_mpro.'),
    # One dataset name per ChEMBL target (Adelaide, 2026-11-01), so the run
    # list plans one row per target and every experiment runs on each. Rows
    # are what kirby.datasets.chembl_qsar.load_chembl_qsar returns, counted
    # 2026-11-01. Loader: find_best_hybrid_molecular.load_dataset; pool and
    # decided grid are copies of chembl_qsar's (complexity_helpers,
    # build_decided_grid.py).
    'chembl_qsar_d2':   DatasetInfo('chembl_qsar_d2',   'regression', 'rmse', True, 'molecular', n_samples=6333, notes='Dablander et al. 2023, dopamine D2, pKi.'),
    'chembl_qsar_fxa':  DatasetInfo('chembl_qsar_fxa',  'regression', 'rmse', True, 'molecular', n_samples=3605, notes='Dablander et al. 2023, factor Xa, pKi.'),
    'chembl_qsar_mpro': DatasetInfo('chembl_qsar_mpro', 'regression', 'rmse', True, 'molecular', n_samples=1924, notes='Dablander et al. 2023, SARS-CoV-2 Mpro (PostEra), pIC50.'),
    'cdr_flexibility':  DatasetInfo('cdr_flexibility', 'classification', 'auc', False, 'antibody', notes='Parent registry entry for cdr_flexibility_{cdr_types}. Use condition_suffix={cdr_types}.'),
    # One loop per dataset (Adelaide, 2026-11-01): the two test sets Spoendlin
    # et al. ship separately. The pooled name gave one antibody two rows with
    # the same features and, for 10 antibodies, two different labels.
    'cdr_flexibility_h3':  DatasetInfo('cdr_flexibility_h3', 'classification', 'auc', False, 'antibody', notes='ITsFlexible CDRH3 test set (CDRH3_test_align_Fv.csv).'),
    'cdr_flexibility_l3':  DatasetInfo('cdr_flexibility_l3', 'classification', 'auc', False, 'antibody', notes='ITsFlexible CDRL3 test set (CDRL3_test_align_Fv.csv).'),

    # =========================================================================
    # PER-SERIES (sequence classification): one label for each whole series
    # =========================================================================
    #
    # input_kind='per_series'. The loader returns (samples, time steps,
    # features); the stored files are (samples, features, time steps) and are
    # reordered at load. One sample is one series. The published train/test
    # split of each source is dropped — KIRBy uses its own group-aware folds.
    # n_samples counts labelled samples.
    'lsst': DatasetInfo(
        'lsst', 'classification', 'accuracy', False, 'astronomy',
        input_kind='per_series', n_samples=4925,
        notes='PLAsTiCC light curves, UEA archive (lsst.npz): 36 time steps x 6 '
              'passbands as features, 14 classes. One sample is one light curve '
              'and one group. Raw flux, no missing values.'),
    'ucr_crop': DatasetInfo(
        'ucr_crop', 'classification', 'accuracy', False, 'agriculture',
        input_kind='per_series', n_samples=24000,
        notes='UCR Crop (Crop_TRAIN.txt + Crop_TEST.txt): satellite image series '
              'of crop pixels, 46 time steps x 1 feature (univariate, stored 2-D), '
              '24 balanced classes. Groups are her per-dataset intake, so the '
              'loader takes groups with no default: wired and registered, not run.'),
    'beans_bats': DatasetInfo(
        'beans_bats', 'classification', 'accuracy', False, 'bioacoustics',
        input_kind='per_series', n_samples=10000,
        notes='BEANS bats calls, 10 emitters x 1,000 calls. The grid is the '
              "source's own torchaudio MFCC before its summary statistics: 500 "
              'time steps x 20 coefficients as features. Groups: the group_60s '
              'column of calls.csv (7,634 values), recordings at most 60 s apart.'),
    'robo6': DatasetInfo(
        'robo6', 'classification', 'accuracy', False, 'astronomy',
        input_kind='per_series', n_samples=7080,
        notes='RoBo6 rocket-body light curves (arrays/mag.npy, arrays/phase.npy): '
              '10,000 time steps x 2 features, 6 classes. Macro F1 is the second '
              "number the source's table prints. Groups are her per-dataset "
              'intake, so the loader takes groups with no default: wired and '
              'registered, not run. 60.7% of values are exactly 0.0, and only '
              'non-zero values are standardised.'),
    # One entry per round count: a dataset with several tasks becomes one entry
    # per task, and the round counts are run separately. Gohr's sizes pooled for
    # KIRBy's folds: 10^7 training + 10^6 test pairs = 11,000,000 samples each.
    **{f'speck{_r}': DatasetInfo(
        f'speck{_r}', 'classification', 'accuracy', False, 'cryptography',
        input_kind='per_series', n_samples=11000000,
        notes=f'Speck32/64 ciphertext pairs at {_r} rounds, generated by '
              f'b11_speck_published.py (Gohr 2019): 16 bit positions as time '
              f'steps x 4 ciphertext words as features, two classes, balanced. '
              f'One group per sample, because each pair has its own key.')
       for _r in (5, 6, 7)},

    # =========================================================================
    # PER-TIME-STEP (sequence labelling): one label at every time step
    # =========================================================================
    #
    # input_kind='per_time_step'. The stored panels are (entities, time steps,
    # features) with labels (entities, time steps). One sample is one entity at
    # one time step: its input is that entity's last N time steps and its label
    # is the label at that time step. Samples with no label are dropped.
    # n_samples counts labelled samples. Folds are walk-forward over the ordered
    # periods, and the period named in each entry is what the splitter gets as
    # groups.
    #
    # FI-2010, five tasks: the mid-price direction at 10, 20, 30, 50 and 100
    # events ahead (meta['tasks'] mid_price_direction_<k>_events). Three classes:
    # 1 up, 2 stationary, 3 down.
    **{f'fi2010_k{_k}': DatasetInfo(
        f'fi2010_k{_k}', 'classification', 'f1_macro', False, 'finance',
        input_kind='per_time_step', n_samples=394337,
        notes=f'FI-2010 limit order book, task mid_price_direction_{_k}_events. '
              f'5 stocks x 147,155 time steps x 144 features; one time step is '
              f'one snapshot, taken every 10 events. Period: the trading day '
              f'(10 days). N = 100 time steps; the 495 samples with no full '
              f'window are dropped at load. No calendar variables.')
       for _k in (10, 20, 30, 50, 100)},
    'lobench': DatasetInfo(
        'lobench', 'classification', 'f1_macro', False, 'finance',
        input_kind='per_time_step', n_samples=279815,
        notes='LOBench A-share limit order book, task trend_h5_th0.0003: 50 assets '
              'x 47,410 time steps x 40 features, 3-second states, three classes '
              '(down, stationary, up). Period: the trading day (10 days). N = 100 '
              'time steps, windows kept inside one session. No dates exist, so no '
              'calendar variables can be built.'),
    'qlib_csi300_alpha158': DatasetInfo(
        'qlib_csi300_alpha158', 'regression', 'daily_ic', False, 'finance',
        input_kind='per_time_step', n_samples=859230,
        notes='Qlib CSI300 Alpha158, task LABEL0 = close(t+2)/close(t+1) - 1. '
              '682 stocks x 3,011 trading days x 158 features; the copy where '
              'VWAP0 is empty in every sample, never with_vwap/, so the '
              'all-missing feature is dropped and 157 remain. Period: the trading '
              'day. N = 20 days. Labels are the raw ones, not the per-day '
              'z-scores the source trains on.'),
    # MASTER, four tasks: the return horizon in trading days. The label is
    # close(t+h)/close(t+1) - 1, h from the entry. The raw view is
    # last_day/X.npy windowed with N = 8; window_8d/X.npy (20.9 GB) holds the
    # same values flattened and is never loaded for it.
    **{f'master_last_day_h{_h}': DatasetInfo(
        f'master_last_day_h{_h}', 'regression', 'daily_ic', False, 'finance',
        input_kind='per_time_step', n_samples=_n,
        notes=f'MASTER CSI300 last_day panel, {_h}-day return horizon '
              f'(y{"" if _h == 5 else f"_h{_h}"}.npy). 808 stocks x 3,649 trading '
              f'days x 221 features. Period: the trading day. N = 8 days. The '
              f'released files are already scaled by the source (median and MAD '
              f'over 2008-01-01 to 2020-03-31, clipped to [-3, 3]). Daily Pearson '
              f'IC is a second number to report beside the daily rank '
              f'correlation.')
       for _h, _n in ((5, 1056888), (2, 1052643), (7, 1050518), (10, 1047872))},
    'corporate_bonds': DatasetInfo(
        'corporate_bonds', 'regression', 'r2_uncentred', False, 'finance',
        input_kind='per_time_step', n_samples=106265,
        notes="Corporate bond panel, task nextretexcwins = next month's "
              'winsorised excess return. 1,207 bonds x 218 months x 81 features, '
              "which are the source's own selection (the 81 features of its "
              'meta.json; the loader reads that list, nothing is hard-coded). '
              'Period: the month. N = 12 months. Trained unweighted, where the '
              "source trains on each bond's market-value share."),
    # Option panel, ten tasks: meta['tasks'], all regression on the same 464,503
    # labelled samples. ret_long_60m is identical to ret_long_60 at every
    # labelled sample (measured), so their scores will be the same; both are kept
    # because both are her tasks.
    **{f'option_panel_{_t}': DatasetInfo(
        f'option_panel_{_t}', 'regression', 'r2_uncentred', False, 'finance',
        input_kind='per_time_step', n_samples=464503,
        notes=f'Goyal and Saretto option panel, task {_t}. 7,862 stocks x 323 '
              f'months x 46 features. Period: the month. N = 12 months. '
              f"Preprocessing is the source's own rank-to-normal-score transform "
              f'per month, with missing values set to 0, instead of mean-and-SD '
              f'scaling.')
       for _t in ('ret', 'ret_daily', 'ret_long_60_daily', 'ret_long_60m_daily',
                  'ret_short_60_daily', 'ret_short_60m_daily', 'ret_long_60',
                  'ret_long_60m', 'ret_short_60', 'ret_short_60m')},
}


# =============================================================================
# THE SAME 29 ENTRIES AGAIN, WITH THE TRANSFORMATION INTO VECTORS ON
# =============================================================================
#
# Her flag, 00 line 632: "Add a flag for tabular transformation (S-> tabular or
# T -> tabular)". In the code it is find_best_hybrid's `tabular_transformation`
# argument. Brief section 11: "The flag (S->V, T->V) is part of the row's
# settings, so S, S->V, T and T->V each have their own ledger rows or units."
#
# WHY A SECOND NAME AND NOT A SECOND UNIT. In the experiments ledger a row's key
# is the dataset name and nothing else (orchestrate/plan.build_dataset_row takes
# only a name; the key in state['rows'] is that name), and a search unit's key is
# `search_f{fold}` with no room for a mode (orchestrate/plan.py SEARCH_UNIT). The
# command a search unit runs is `search_unit.py DATASET --fold N`, whose only
# other arguments are --n-folds, --seed and --n-sequences. So the one place a
# mode can ride into the ledger without changing the row and unit grammar is the
# dataset name. One name per (dataset entry, mode): 'lsst' is per-series with the
# flag off, 'lsst_tabular' is the same samples with the flag on.
#
# The four modes of brief section 11 are then: every per-series entry under its
# own name (S) and under its _tabular name (S->V), and every per-time-step entry
# under its own name (T) and under its _tabular name (T->V).
#
# input_kind STAYS per_series or per_time_step on a _tabular entry. The loader
# returns the same (samples, time steps, features) view either way, and
# find_best_hybrid turns it into one vector view per transformation itself
# (find_best_hybrid.py:10204 reads `tabular_transformation and input_kind !=
# INPUT_KIND_VECTOR`). registry.crosscheck_input_kind compares the loader's value
# with this field, so writing 'vector' here would make every _tabular load raise.
#
# The metric, the task type, the labels, the folds and the sample count are the
# base entry's: the flag changes the views the search is given, not the question.
TABULAR_TRANSFORMATION_SUFFIX = '_tabular'

# The 29 dataset entries of brief section 9, read off the table above rather than
# written out again. One entry per task (FI-2010 5, the option panel 10, MASTER 4
# horizons, Speck 3 round counts).
PER_SERIES_DATASET_NAMES = tuple(
    n for n, i in DATASET_REGISTRY_DATA.items() if i.input_kind == 'per_series')
PER_TIME_STEP_DATASET_NAMES = tuple(
    n for n, i in DATASET_REGISTRY_DATA.items()
    if i.input_kind == 'per_time_step')
ST_DATASET_NAMES = PER_SERIES_DATASET_NAMES + PER_TIME_STEP_DATASET_NAMES

DATASET_REGISTRY_DATA.update({
    _n + TABULAR_TRANSFORMATION_SUFFIX: DatasetInfo(
        _n + TABULAR_TRANSFORMATION_SUFFIX, _i.task_type, _i.metric,
        _i.lower_is_better, _i.domain, input_kind=_i.input_kind,
        n_samples=_i.n_samples,
        notes=(f'{_n} with the transformation into vectors on: the same '
               f'samples, labels, groups and folds, and one vector view per '
               f'transformation of her table instead of the raw view. '
               f'Downstream models, internal evaluators and importance methods '
               f'are the vector defaults (00 line 89). Base entry: {_i.notes}'))
    for _n, _i in list(DATASET_REGISTRY_DATA.items())
    if _n in ST_DATASET_NAMES})

# Every row name of every mode, base first. 58 names: 29 entries x 2 modes.
TABULAR_TRANSFORMATION_DATASET_NAMES = tuple(
    _n + TABULAR_TRANSFORMATION_SUFFIX for _n in ST_DATASET_NAMES)
ST_ROW_NAMES = ST_DATASET_NAMES + TABULAR_TRANSFORMATION_DATASET_NAMES


def base_dataset_name(dataset_name):
    """The dataset entry a row name belongs to, with the mode suffix removed.

    'lsst_tabular' -> 'lsst'; every other name comes back unchanged, including
    every vector dataset. The suffix is only stripped when what is left is one
    of the 29 entries, so a molecular name that happened to end in '_tabular'
    would not be rewritten.
    """
    if (dataset_name
            and dataset_name.endswith(TABULAR_TRANSFORMATION_SUFFIX)
            and dataset_name[:-len(TABULAR_TRANSFORMATION_SUFFIX)]
            in ST_DATASET_NAMES):
        return dataset_name[:-len(TABULAR_TRANSFORMATION_SUFFIX)]
    return dataset_name


def tabular_transformation(dataset_name) -> bool:
    """True when this row name carries the flag, i.e. it is an S->V or T->V row.

    This is the value to pass as find_best_hybrid's `tabular_transformation`.
    """
    return base_dataset_name(dataset_name) != dataset_name


# The environment variable a caller sets when there is no Slurm job to read,
# for instance a run on her own machine. In gigabytes.
JOB_MEMORY_ENV = 'KIRBY_JOB_MEMORY_GB'


def job_memory_gb():
    """The memory of the job this process runs in, in GB, or None.

    Slurm's own `SLURM_MEM_PER_NODE` (megabytes) is read first, then
    `SLURM_MEM_PER_CPU` times `SLURM_CPUS_ON_NODE`, then `KIRBY_JOB_MEMORY_GB`.
    None outside a job and with that variable unset, which is what makes the
    size limit below absent rather than guessed.
    """
    per_node = os.environ.get('SLURM_MEM_PER_NODE')
    if per_node:
        try:
            return float(per_node) / 1024.0
        except ValueError:
            pass
    per_cpu = os.environ.get('SLURM_MEM_PER_CPU')
    cpus = os.environ.get('SLURM_CPUS_ON_NODE')
    if per_cpu and cpus:
        try:
            return float(per_cpu) * float(cpus) / 1024.0
        except ValueError:
            pass
    own = os.environ.get(JOB_MEMORY_ENV)
    if own:
        try:
            return float(own)
        except ValueError:
            pass
    return None


def transformation_settings(dataset_name, *, job_memory=None, data=None):
    """What `find_best_hybrid`'s `transformation_settings` takes for this row.

    None for a row without the flag, so a vector row and an S or T row are
    never touched.

    `data` is the loaded dataset (`load_data`'s result, or a per-time-step
    loader's `as_dict()`). Two rows of her per-time-step transformation table,
    the lagged targets and the calendar variables, are computed from the
    panel's labelled cells and its own time axis rather than from the windows,
    and the loader returns those under
    `kirby.datasets.per_time_step.LAGGED_AND_CALENDAR_INPUTS`. Given `data`
    this function hands that dict on as `meta`, which is what
    `find_best_hybrid.tabular_transformation_views` reads. Without `data`
    there is no `meta` key, and those two rows are recorded as not built with
    a reason naming this call -- the other six rows of her table are
    untouched, because they are computed from the windows alone.

    The other setting here is `max_feature_matrix_gb`, f41's size check. Its
    number is the job's own memory, from
    `kirby.timeseries.transform_base.size_limit_for_job_memory`: the check
    counts the matrix as float64 while the stored view is float32, so a view
    measured at the job's memory occupies half of it, and the search holds that
    view's training block and its held-out block, which together are the whole
    sample count.

    `tests/experiments/st_transformation_sizes.py --job-memory-gb <n>` prints
    which of her eight transformations each dataset gets at a given number.

    Raises when the job's memory cannot be read, naming `KIRBY_JOB_MEMORY_GB`:
    there is no default number of gigabytes anywhere, and a view silently
    computed with no limit is what fills a node.
    """
    if not tabular_transformation(dataset_name):
        return None
    from kirby.timeseries.transform_base import size_limit_for_job_memory
    memory = job_memory if job_memory is not None else job_memory_gb()
    if memory is None:
        raise ValueError(
            f'{dataset_name} carries the transformation flag, so its views '
            f'need f41\'s size check, and the check\'s limit is the job\'s own '
            f'memory. This process is not in a Slurm job (no '
            f'SLURM_MEM_PER_NODE and no SLURM_MEM_PER_CPU with '
            f'SLURM_CPUS_ON_NODE), so set {JOB_MEMORY_ENV} to the gigabytes '
            f'this run may use.')
    out = {'max_feature_matrix_gb': size_limit_for_job_memory(memory)}
    if data is not None:
        from kirby.datasets.per_time_step import LAGGED_AND_CALENDAR_INPUTS
        inputs = data.get(LAGGED_AND_CALENDAR_INPUTS)
        if inputs:
            out['meta'] = inputs
    return out


register_datasets(DATASET_REGISTRY_DATA)


# =============================================================================
# NOISE LEVELS
# =============================================================================
#
# NOISE_DESIGN.md section 6.4. Four of these datasets are endpoints the literature
# gives a measured error for, so their levels are chosen in the label's own units and
# bracket one unit of that error, running to roughly twice it. Every other dataset has
# no published assay error to anchor to, so a fraction of the label SD is the only
# honest axis -- the same ruling QM9 gets, and for the same reason. Both quantities are
# recorded on every row either way (kirby.noise_spec.noise_provenance_row).
#
# Which axis a dataset uses is _NOISE_DOSE_UNITS; the grids are _NOISE_LEVELS.
#
# One unit of real error, each with its source:
#   herg_ki  0.54 pKi units -- Kramer et al. 2012, J Med Chem 55(11):5165-5173. A
#            ChEMBL-wide figure used as a labelled STAND-IN: hERG has no
#            target-specific published standard deviation. Bracketed by Sato et al.
#            2018 (cross-assay-format RMSD 0.737, n=209) and Alvarez Baron et al. 2025
#            (standardised-protocol residual 0.18).
#   caco2    ~0.35 log10 (~2.2-fold) -- COMPUTED from 11 laboratories' digoxin efflux
#            ratios, Bentz et al. 2013, Drug Metab Dispos 41(7):1347-1366, Table 6.
#            Corroborated by Larregieu & Benet 2013 (median 0.33) and O'Hagan & Kell
#            2015 ("within a factor of 2-5" = 0.30-0.70).
#   logd     0.48 log units -- repeat-test error after curation, Niu et al. 2024
#            (PharmaBench, Table 5). Open access and source-verified. Chosen over
#            Wenlock et al. 2011's 0.15, which is a WITHIN-one-laboratory figure and
#            does not describe an aggregated public set, and over Bruneau & McElroy
#            2006's 0.27, which failed source verification. Measured on KIRBy's own
#            logd (OpenADMET, n=5028): at 0.15 log units XGBoost/ECFP4 moves Spearman
#            by 0.0006 against a fold spread of +-0.020 -- a level that produces a row
#            saying nothing. At 0.48 it moves 0.0202.
#   qm9      NONE. A quantum mechanical calculation has no random experimental error,
#            so the noise there is a controlled perturbation and k is the only honest
#            axis (Kolmar & Grulke).
#
# Two numbers that must NOT appear here: 0.68 is pIC50, not pKi, and the two get
# swapped constantly; and Bruneau & McElroy's 0.27 for logD failed source verification.
#
# SETTLED 2026-08-27 by the author. NOISE_DESIGN.md section 4a left the logd anchor
# open between its anchor table (Wenlock 0.15 / OECD 0.5) and its verified-quote layer
# (Niu et al. 2024, 0.48). Niu was taken: it is open access, source-verified, covers
# the endpoint directly, and it is the only one of the three that lands where the
# experiment has signal.

# ONE grid, every dataset, in fractions of the clean label SD. Author's decision,
# 2026-08-27. auc_norm is a summary of the curve of score against noise level, so it is
# only comparable between two datasets when both were swept over the SAME level axis
# meaning the SAME thing. Per-dataset grids in log units gave neither.
#
# The consequence, stated rather than buried: the published assay errors below are no
# longer grid entries. They stay as the realism anchor for the Methods, and
# reference_noise_level() reports each one as a fraction of that dataset's spread so
# the figure can mark where real error falls on the shared axis.
_NOISE_DOSE_UNITS = {}
_DEFAULT_NOISE_DOSE_UNITS = 'spread'

_NOISE_LEVELS = {}

# Fraction of that fold's clean training label spread. This is the shared ladder
# from NOISE_DESIGN.md section 6.4, which every dataset in the sibling study runs.
#
# ⛔ CORRECTED 2026-09-21. It read (0.0, 0.15, 0.3, 0.5, 0.75, 1.0) and its comment
# said it was "section 6.4's logD row". That section was replaced on 2026-08-27 by
# one shared ladder for every dataset, and the per-dataset rows were left at the
# bottom of it ONLY so the change would be visible. This had copied one of them.
# Two differences followed: the second rung was 0.15 where the ladder says 0.2, and
# the top rung 1.5 was missing entirely.
#
# 1.5 is the one that matters. The sibling study keeps it for a stated reason --
# "1.5 is kept because it is the only level where the noise types separate at all".
# This suite compares noise conditions and had dropped the level that makes that
# comparison readable. 0.2 rather than 0.15 is the same range-finding run: below
# 0.2 the models are indistinguishable from clean.
#
# The REPORTING level -- the one level a table quotes -- is 1.0, or 0.75 for a
# dataset whose clean score is low enough that it has less to lose. n07 was
# injecting at 0.5, half the reporting level, which is why its clean-to-corrupted
# gap on flab_thermo_tresanco came out at 3% of the clean score and negative on
# one run.
_DEFAULT_NOISE_LEVELS = (0.0, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)

# Censoring is swept on its own axis -- the fraction of labels clipped -- because it has
# no variance parameter and is not zero-mean. Same grid for every dataset. Set by the
# range-finding run: no sharp knee, damage becoming serious around 20% and severe past
# 30%. The 0 entry is the negative control for the one condition that biases labels.
CENSORING_LEVELS = (0.0, 0.10, 0.20, 0.25, 0.30, 0.40)
# 0.50 was dropped 2026-09-12 by the owner. The range-finding run measured 0.10, 0.25
# and 0.40; 0.50 was never measured, and clipping half a label column removes the top
# of the label range outright rather than corrupting individual values.

# The censored fractions the detect-and-repair experiments run: n09, n11 and n12.
# Owner's decision 2026-09-12 -- three levels, matching the three the range-finding run
# measured, plus 0.0. The 0.0 entry is the negative control and n09 requires it: it reads
# its clean baseline out of the level-0.0 slot of its own results.
# Every entry must also be in CENSORING_LEVELS, so the two grids cannot drift apart.
CENSORING_LEVELS_DETECT = (0.0, 0.10, 0.25, 0.40)
assert set(CENSORING_LEVELS_DETECT) <= set(CENSORING_LEVELS), (
    "CENSORING_LEVELS_DETECT must be a subset of CENSORING_LEVELS; a second level grid "
    "that drifts from the first is how the suite ended up with two that disagreed.")


def noise_dose_units(dataset_name: Optional[str]) -> str:
    """'label' where the literature anchors the endpoint, 'spread' otherwise."""
    return _NOISE_DOSE_UNITS.get(dataset_name, _DEFAULT_NOISE_DOSE_UNITS)


# The levels a CLASSIFICATION dataset is swept over. A classification level is a FLIP
# RATE -- the share of training labels switched to the wrong class -- not an amount of
# error, because a flipped class label has no magnitude.
#
# Added 2026-09-12, owner's decision, and this is why. Until today every experiment got
# the regression grid whatever the task, so a classification run swept
# (0.0, 0.15, 0.3, 0.5, 0.75, 1.0) read as flip rates. Three of those six cannot be
# learned from, and no run can change that:
#   0.5  -- exactly half the labels are wrong, so the label is independent of the
#           molecule by construction and there is nothing to learn.
#   0.75 -- more than half wrong, so the labels are inverted. A model that learns them
#           scores WORSE than chance.
#   1.0  -- every label inverted.
# Six numbers again, so a curve has the same number of points it always had, and all
# six of them learnable.
CLASSIFICATION_NOISE_LEVELS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40)


def noise_levels(dataset_name: Optional[str], strategy: Optional[str] = None,
                 detect_grid: bool = False, is_clf: bool = False,
                 n_molecules: Optional[int] = None):
    """The noise levels this dataset is swept over, read through noise_dose_units().

    is_clf=True returns the flip-rate grid instead. It wins over everything else here,
    because on a classification dataset the level IS a flip rate whatever condition is
    named -- `noise_spec_for` falls back to the symmetric flip model rather than hand a
    regression condition to the classification injector. Censoring in particular has no
    classification counterpart: it clips a value, and a class label has none.

    Pass strategy='censoring' for the censored-fraction axis instead.

    detect_grid=True asks for the shorter censored-fraction grid the detect-and-repair
    experiments run -- n09, n11 and n12. It changes nothing for any other condition,
    because only censoring has a second grid. n13 sweeps the full one.
    """
    if is_clf:
        return CLASSIFICATION_NOISE_LEVELS
    # THE DECIDED GRID, Adelaide 2026-10-05 (KNN_SEARCH_SPACE_RECORD, "The
    # noise grid"): 4 levels on full_knn, 2 on fast_knn, by molecule count.
    # detect_grid no longer changes anything; the old 7-level ladder and the
    # 6-level censoring grid are kept above for the record only. Pass
    # n_molecules: without it the group comes from the record's list of
    # eleven, which does not size herg_ic50, lhasa_herg or chembl_qsar.
    from experiments.noise.similarity_space import knn_group
    from experiments.noise.noise_helpers import (DECIDED_LEVELS,
                                                 DECIDED_CENSORING_LEVELS)
    g = knn_group(dataset_name, n_molecules)
    if strategy == 'censoring':
        return DECIDED_CENSORING_LEVELS[g]
    return DECIDED_LEVELS[g]


def noise_specs_for(dataset_name: Optional[str], strategies=None, noise_seed: int = 0,
                    levels=None):
    """Every NoiseSpec for one dataset: the conditions crossed with their level grid.

    Censoring is crossed with the censored-fraction grid instead of the dose grid, so
    the two axes stay separate as NOISE_DESIGN.md section 6.4 requires.
    """
    from kirby.noise_spec import NoiseSpec, REGRESSION_STRATEGIES
    strategies = tuple(strategies) if strategies is not None else REGRESSION_STRATEGIES
    units = noise_dose_units(dataset_name)
    out = []
    for s in strategies:
        grid = levels if levels is not None else noise_levels(dataset_name, strategy=s)
        for lvl in grid:
            out.append(NoiseSpec(strategy=s, target_effective_noise=float(lvl),
                                 noise_seed=int(noise_seed),
                                 dose_units=units))
    return out


_NOISE_GROUP_CACHE = {}


def noise_groups_for(data):
    """Scaffold groups for grouped noise, from the SMILES this dataset loaded.

    Returns (groups, n_groups, largest_group_share), or (None, 0, 0.0) when the
    dataset has no SMILES -- an antibody, nucleotide or expression set. The two
    grouped conditions are then dropped rather than run over invented groups, which
    would be uniform noise wearing a grouped name.

    Cached per label column: building Murcko scaffolds for 30k molecules is not free
    and every experiment in a wave asks for the same assignment.
    """
    import numpy as np
    from kirby.noise_spec import assign_noise_groups

    smiles = data.get('smiles') if isinstance(data, dict) else None
    if smiles is None or len(smiles) == 0:
        return None, 0, 0.0
    labels = data.get('labels')
    key = (id(data), len(smiles), None if labels is None else float(np.sum(labels)))
    if key not in _NOISE_GROUP_CACHE:
        _NOISE_GROUP_CACHE[key] = assign_noise_groups(list(smiles))
    return _NOISE_GROUP_CACHE[key]


# One unit of real error, in the label's own units. Not a grid entry any more -- the
# grid is shared and in fractions of the SD -- but still the realism anchor, and the
# point a figure should mark on the shared axis.
REFERENCE_ERROR_LABEL_UNITS = {
    'herg_ki': 0.54,   # pKi, Kramer et al. 2012, a labelled stand-in
    'caco2':   0.35,   # log10 efflux ratio, computed from Bentz et al. 2013 Table 6
    'logd':    0.48,   # Niu et al. 2024, PharmaBench Table 5, post-curation
}


def reference_error_as_fraction_of_spread(dataset_name, labels) -> Optional[float]:
    """Where one unit of real error falls on the shared axis, for this dataset.

    Needs the labels because it divides by their spread. Returns None where no assay
    error has been published -- QM9, the reaction sets, the antibody sets -- for which
    there is nothing to anchor to and the level is a controlled perturbation.
    """
    import numpy as np
    tau = REFERENCE_ERROR_LABEL_UNITS.get(dataset_name)
    if tau is None:
        return None
    sd = float(np.std(np.asarray(labels, dtype=float).ravel()))
    return tau / sd if sd > 0 else None


def reference_noise_level(dataset_name: Optional[str]) -> float:
    """The single level to use where an experiment needs one rather than a sweep.

    0.5 of the label SD -- the middle of the shared grid. It is deliberately NOT the
    published assay error any more: that figure is in the label's own units and the
    grid is in fractions of the spread, so the two cannot be the same number.
    Use reference_error_as_fraction_of_spread() to place the real error on this axis.
    """
    return 0.5


# =============================================================================
# WHERE THE SIMILARITY OBJECTIVE IS UNDEFINED
# =============================================================================
#
# objective='similarity' predicts each sample's label from its five nearest
# neighbours in the space the features define, then scores those predictions.
# For a classification dataset it scores them by AUROC, rescaled to 2*(AUROC-0.5)
# so it sits on the same zero point as the regression version
# (hybrid._score_component -> utils.noise_mitigation_methods.activity_readacross).
#
# AUROC is defined for two classes. activity_readacross checks the class count
# and returns "no score" for anything else, because a one-against-the-rest
# scheme over more than two classes is a choice it does not make for the caller
# (noise_mitigation_methods.py, the is_clf branch).
#
# So on a dataset with more than two classes EVERY representation comes back
# unscored on EVERY fold, and allocate_weighted_global raises
# "not one of the N representations could be scored". That error names three
# causes, all about the fold, and the real cause is not among them.
#
# UNDEFINED, which is one of the three reasons a cut is allowed. This is not a
# claim that the objective would lose here; it is that the number does not exist.
# Defining it -- AUROC of each class against the other three, averaged -- is a
# real option and would remove both entries below.
#
# The class counts are read from the loaders, not asserted here:
#   tcga_brca_pam50     datasets/tcga.py:478          LumA, LumB, Basal, Her2
#   tz_her2_multiclass  datasets/trastuzumab.py:149   low, mid, high
MULTICLASS_DATASETS = {
    'tcga_brca_pam50': 4,
    'tz_her2_multiclass': 3,
}

# The OTHER way the objective can be undefined: the held-out block cannot carry
# the comparison, whatever the label looks like. One sentence per dataset,
# printed as written.
#
# tz_her2_binary has TWO classes, so the AUROC rule above does not touch it.
# What stops it is the split. Its folds are cut on edit-distance shells from the
# wildtype CDRH3 -- 10 shells, distance 1 to 10, of very unequal size
# (DATASET_EXPANSION_2026_07_09.md:86). Predicting a sample from its five
# nearest neighbours only means anything if the neighbours can come from a
# different shell, so activity_readacross needs at least 2 shells inside the
# held-out block. Five folds over ten unequal shells lets one large shell fill a
# block on its own, and then nothing scores.
#
# The grouping is not negotiable -- it is the leakage control for a single-
# wildtype mutational library, and identity clustering on one collapses to a
# random split (antibody_baseline_survey._assign_groups says so and refuses).
# So the objective is undefined here rather than badly configured.
#
# CUT BY THE OWNER 2026-09-20, told that the "every fold" claim in
# hybrid._require_scored_reps' docstring was unmeasured, and choosing the cut
# over measuring it first.
SIMILARITY_UNDEFINED_OTHER = {
    'tz_her2_binary': (
        "tz_her2_binary cuts its folds on edit-distance shells from the "
        "wildtype CDRH3, and a held-out block can hold a single shell. "
        "objective='similarity' predicts each sample from its five nearest "
        "neighbours in another shell, so one shell scores nothing"),
    # Both outlines require random folds for the Adams scans. The loader
    # assigns their five random fold IDs as groups. Every outer training
    # split has four groups, one per inner validation fold. The similarity
    # objective needs at least two groups in the validation fold itself.
    **{name: (f"{name} uses 5 random folds as groups. Each inner validation "
              "fold contains 1 group. The similarity objective requires "
              "a neighbour from a different group.")
       for name in ('flab_binding_adams', 'flab_expression_adams')},
    # Added 2026-10-06 (Adelaide delegated). Every ginkgo set uses the
    # competition's own 5 folds as its groups (pre_split; 5 groups counted on
    # all 8 sets, 193 to 242 antibodies). Inside an outer fold's training rows
    # each inner held-out block is then one group, so no molecule has a
    # neighbour in another group to be predicted from. The folds are the
    # competition's and cannot be regrouped.
    **{_g: ("ginkgo sets use the competition's 5 folds as their 5 groups, so "
            "each held-out block inside a fold is one group and "
            "objective='similarity' has no neighbour outside it to predict "
            "from")
       for _g in ('ginkgo_hic', 'ginkgo_tm2', 'ginkgo_titer', 'ginkgo_pr_cho',
                  'ginkgo_acsins', 'ginkgo_purity', 'ginkgo_aggregation',
                  'ginkgo_colloidal')},
    # Added 2026-10-08 (Adelaide delegated). One protein complex holds 69 of
    # the 429 rows. On outer folds 1-4 it is in the training rows, GroupKFold
    # puts it alone in an inner held-out block, and the five-neighbour score
    # needs two complexes there, so every configuration is refused; only fold
    # 0 (where that complex is held out) built a similarity hybrid.
    'ddg_combined': (
        "ddg_combined has one complex of 69 of its 429 rows; on outer folds "
        "1-4 it is a held-out block of its own inside the search, and "
        "objective='similarity' has no neighbour outside it to predict from"),
}

# Every dataset the similarity objective is skipped on, by name. This is what a
# caller that has not loaded anything yet -- the submit script -- has to use.
SIMILARITY_OBJECTIVE_SKIP_DATASETS = frozenset(MULTICLASS_DATASETS) | frozenset(
    SIMILARITY_UNDEFINED_OTHER)

# The per-series and per-time-step classification entries with more than two
# classes, counted off each loader and recorded in that entry's registry note
# above: LSST 14 light-curve classes, UCR Crop 24, BEANS bats 10 emitters,
# RoBo6 6, FI-2010 3 (up, stationary, down), LOBench 3. Speck is two classes and
# is NOT here. The same count holds with the transformation into vectors on, so
# both row names of each entry are listed: the flag changes the views, not the
# labels.
#
# These are in the same position as tcga_brca_pam50 and tz_her2_multiclass
# above: activity_readacross scores classification by AUROC, AUROC is defined
# for two classes, so every view comes back unscored on every fold and
# allocate_weighted_global raises an error that names three causes, none of
# which is the real one. UNDEFINED, not cut for compute.
MULTICLASS_DATASETS.update({
    _n + _suffix: _k
    for _n, _k in (('lsst', 14), ('ucr_crop', 24), ('beans_bats', 10),
                   ('robo6', 6), ('fi2010_k10', 3), ('fi2010_k20', 3),
                   ('fi2010_k30', 3), ('fi2010_k50', 3), ('fi2010_k100', 3),
                   ('lobench', 3))
    for _suffix in ('', TABULAR_TRANSFORMATION_SUFFIX)})
SIMILARITY_OBJECTIVE_SKIP_DATASETS = frozenset(MULTICLASS_DATASETS) | frozenset(
    SIMILARITY_UNDEFINED_OTHER)


# =============================================================================
# WHICH LEDGER EXPERIMENTS CANNOT RUN ON PER-SERIES AND PER-TIME-STEP INPUT
# =============================================================================
#
# Brief section 11: "For each ledger experiment, record whether it runs on S and
# T input. An experiment that cannot run on S or T input is skipped for those
# rows the way the existing dataset skip lists work, and the reason is written
# in the report. Nothing is cut for compute."
#
# "Cannot run" means the experiment's own definition does not apply. Three
# things make that true here, and nothing else does:
#
#   (1) THE QUANTITY IS UNDEFINED ON A VIEW WITH A TIME AXIS. With the flag off
#       a view is (samples, time steps, features) and there is one raw view per
#       dataset (brief section 8). A distance between two samples, a per-feature
#       column statistic and an intrinsic dimension all need one value per
#       feature per sample, and this view holds one value per feature per time
#       step per sample. With the flag on every view is 2-D again, so these
#       experiments run unchanged.
#   (2) IT READS SOMETHING ONLY MOLECULES OR REPEAT MEASUREMENTS HAVE: SMILES,
#       scaffolds, ECFP4 Tanimoto, curator flags, databases, or two
#       measurements of one sample. No per-series or per-time-step source has
#       any of those, in either mode.
#   (3) IT HAS NO LIST TO RUN. c21 needs DATASET_REPS[ds]['augmentation'] and
#       c13 needs forward_compat_reps.py's candidate views; both are written per
#       domain and neither has a block for finance, astronomy, agriculture,
#       bioacoustics or cryptography. c06 runs only the model families whose
#       model is one of the dataset's two decided models, and its families are
#       RF, kNN, DNN, XGBoost, SVM, GP, Lasso and Logit, none of which is QUANT,
#       FCN, LSTM or the per-time-step LightGBM.
#
# NOT A SKIP, AND DELIBERATELY NOT LISTED: the experiments that run and whose
# number is empty until she adds the extra views (brief section 8 puts them
# last). c11 is an ensemble of one model per view, which is one model when there
# is one view; c18 asks how the budget spreads over views; c22 counts features
# per view; c09 reads c02 and c06. Each runs, so each stays planned; what it
# produces is not worth reading until the extra views exist. That is a reason not
# to read a number, never a reason to cut a unit.
#
# EVIDENCE LEVEL. Each verdict below was taken from that module's own docstring
# and a grep of that module for smiles, scaffold, rdkit, tanimoto, ecfp4,
# replicate and curator, read 2026-12-16. Experiment BODIES were not read in
# full, except c06's family table (c06_within_family_gradient.py:120-131) and
# forward_compat_reps.py's per-domain blocks, which were opened.
#
# HOW IT IS READ. Two halves, as the nucleotide sets have two:
#   - orchestrate/plan.category_experiments drops these ids from the planned
#     unit list, so the units are never created;
#   - _shared.should_skip_experiment returns the {'skipped': True, 'reason': ...}
#     marker that run_all writes as the result file, so a skip is a present,
#     readable result and not a missing one. THAT HALF IS NOT WIRED YET: today
#     should_skip_experiment reads data['domain'] and len(data['labels']) only.
#
# One entry is one experiment id and the sentence printed for it.
_UNDEFINED_ON_A_TIME_AXIS = {
    'c01': ('c01 profiles each view by its intrinsic dimension, its effective '
            'rank and the mutual information of each feature with the label, '
            'and each of those is computed on a matrix of one value per '
            'feature per sample'),
    'c04': ('c04 uses the importance scores as weights in a distance between '
            'two samples, and that distance needs one value per feature per '
            'sample'),
    'c15': ('c15 measures distance concentration, kernel degeneration, hubness '
            'and the interpolation threshold, and every one of them is a '
            'distance between two samples'),
    'c17': ('c17 compares the hybrid with PCA, mRMR and recursive elimination, '
            'each of which takes a matrix of one value per feature per sample'),
    's01': ('s01 builds the sample-by-sample similarity matrix the whole '
            'similarity suite rests on, and a distance between two samples '
            'with a time axis is undefined until something flattens it'),
    's02': 's02 is the similarity baseline on a hybrid, so it needs s01s matrix',
    's03': ('s03 measures how the signal concentrates in the space the '
            'features define, measured by distances between samples'),
    's05': ("s05 predicts each sample's label from its five nearest "
            'neighbours, and the neighbours are found by a distance between '
            'two samples'),
    's06': ('s06 decides whether a held-out sample is inside the applicability '
            'domain by its distance to the training samples'),
    's08': ('s08 looks for the dimension at which the distances between '
            'samples carry the most label information'),
    's10': ('s10 scores the importance methods by the neighbours they put '
            'together, which is a distance between two samples'),
    's13': ('s13 clusters the samples and retrieves neighbours of each, both '
            'by a distance between two samples'),
    'n44': ('n44 pairs every detector with every cleanup, and several of its '
            "detectors score a label by its sample's neighbours in the space "
            'the features define'),
}

_NEEDS_MOLECULES_OR_REPEATS = {
    'c07': ("c07 partitions the samples by scaffold frequency and molecular "
            "complexity, both read from the dataset's SMILES"),
    's04': ('s04 is the activity-cliff experiment: it needs pairs of molecules '
            'and their ECFP4 Tanimoto similarity'),
    's11': ('s11 runs Bayesian optimisation over a chemical space'),
    's12': ('s12 compares activity cliffs across chemical domains'),
    'n45': ('n45 grades each detector against curator flags and public '
            'databases, which exist for ChEMBL-type endpoints only'),
    'n46': ('n46 runs the fixes that need censoring, sources or two '
            'measurements of one sample, and no per-series or per-time-step '
            'source has repeat measurements'),
    'n36': ('n36 ranks samples for a second measurement, and no per-series or '
            'per-time-step source has a second measurement to give'),
}

_NO_LIST_TO_RUN = {
    'c21': ("c21 adds DATASET_REPS[ds]['augmentation'] to one base view, and "
            'every per-series and per-time-step entry has the one raw view and '
            'no augmentation views'),
    'c13': ('c13 needs the published candidate views of forward_compat_reps.py, '
            'which has one block per molecular, antibody, protein, nucleotide, '
            'reaction, omics and pathology domain and none for these subjects'),
    'c06': ('c06 runs the capacity variants of the model families whose model '
            "is one of the dataset's two decided models, and its families are "
            'RF, kNN, DNN, XGBoost, SVM, GP, Lasso and Logit, none of which is '
            'QUANT, FCN, LSTM or the per-time-step LightGBM'),
}

# The flag OFF: all three reasons apply.
PER_SERIES_SKIP_EXPERIMENTS = {**_UNDEFINED_ON_A_TIME_AXIS,
                               **_NEEDS_MOLECULES_OR_REPEATS,
                               **_NO_LIST_TO_RUN}
PER_TIME_STEP_SKIP_EXPERIMENTS = dict(PER_SERIES_SKIP_EXPERIMENTS)

# The flag ON (S->V, T->V): every view is 2-D and the models are the vector
# defaults, so reason (1) is gone and c06's families are back. What is left is
# the data the source does not have, and the two per-domain lists nobody has
# written a block in for.
TABULAR_TRANSFORMATION_SKIP_EXPERIMENTS = {
    **_NEEDS_MOLECULES_OR_REPEATS,
    'c21': _NO_LIST_TO_RUN['c21'],
    'c13': _NO_LIST_TO_RUN['c13'],
}


def experiment_skip_reason(exp_id, dataset_name=None, input_kind=None):
    """Why this ledger experiment cannot run on this row, as a sentence, or None.

    Ask with the row name: the kind of input and the mode are read from the
    registry entry and the name's mode suffix, the same two sources the ledger
    row reads. `input_kind` is there for a caller that has the loaded data and
    not the name.

    None for every vector dataset, so a vector row is never touched.
    """
    from kirby.registry import DATASET_REGISTRY
    exp = str(exp_id).lower()
    if input_kind is None:
        info = DATASET_REGISTRY.get(dataset_name)
        input_kind = getattr(info, 'input_kind', 'vector') if info else 'vector'
    if input_kind not in ('per_series', 'per_time_step'):
        return None
    if dataset_name is not None and tabular_transformation(dataset_name):
        return TABULAR_TRANSFORMATION_SKIP_EXPERIMENTS.get(exp)
    table = (PER_SERIES_SKIP_EXPERIMENTS if input_kind == 'per_series'
             else PER_TIME_STEP_SKIP_EXPERIMENTS)
    return table.get(exp)


# =============================================================================
# THE DATASETS SEARCHED AT speed='fast'
# =============================================================================
#
# WHAT speed='fast' IS. It shortens three of the axes find_best_hybrid sweeps:
# 3 allocation methods instead of 5, one importance method instead of 3, two
# representation counts instead of 4. Per condition that is 816 configurations
# against 8,160 at full speed. The downstream model list is NOT shortened --
# run_precompute_dataset.sh names all five explicitly, changed 2026-09-18.
#
# WHY THESE TWELVE. Each is past what four 12-hour links can reach at full
# speed, or past 10,000 rows where no full grid is sensible. The estimates the
# class was set from: qm9 ~103 h, flab_expression_koenig ~64 h, logd ~62 h,
# nt_promoter_tata ~39 h; nt_H3K27me3 33,000 rows, nt_H3K9me3 28,288,
# gb_human_enhancers_cohn 27,791, nt_H3K9ac 24,278, nt_H3K4me3 18,244,
# herg 7,772, tz_her2_binary and tz_her2_multiclass 5,000 each.
#
# ⛔ WHY IT LIVES HERE AND NOT IN THE SUBMIT SCRIPT. It was in
# run_precompute_dataset.sh alone until 2026-09-21, which meant the precompute
# searched these twelve at fast while every experiment asked the engine for the
# full grid -- the engine's own default. Two consequences, and the second is
# the one that cost the time:
#   1. an experiment could not be served a precomputed search, because speed is
#      in the search key;
#   2. KIRBY_NO_COLD_SEARCH counts stored configurations against the ones THIS
#      call would evaluate and refuses below half. A fast precompute supplies
#      about a tenth of a full-speed call, so every experiment on all twelve
#      refused, however many links were added.
# Measured 2026-09-20: six of them sat at exactly 432 stored configurations on
# general/predictive/none, 432 being the fast grid as it was before the model
# fix of 2026-09-18.
#
# So both sides read this one name. `_shared._dataset_search_speed` applies it
# to every find_best_hybrid call an experiment makes, and
# run_precompute_dataset.sh reads it for its LARGE class.
#
# ⛔ REMOVING A NAME FROM HERE MAKES THAT DATASET SEARCH THE FULL GRID in the
# precompute AND in every experiment. Adding one does the reverse. Neither is a
# cache question -- caches are wiped and everything re-runs -- it changes how
# many configurations get scored, so it is a compute decision, not a tidy-up.
# ⛔ SINCE 2026-10-04 THIS IS THE RECORD'S FAST-TIER TABLE (DECISIONS.md,
# "Fast-tier datasets: the stored grid is the cut"), ten datasets. It was
# fourteen: flab_expression_koenig, logd, bindingdb_kd and kiba were fast here
# but their stored searches ran the full grid, and the record decides their
# importance, allocation and representation counts from those full-grid rows.
# The searches themselves no longer read this set for any axis: every axis is
# named by decided_grid.py. It is kept for dataset_search_speed().
FAST_SPEED_DATASETS = frozenset({
    'gb_human_enhancers_cohn',
    'herg',
    'nt_H3K27me3',
    'nt_H3K4me3',
    'nt_H3K9ac',
    'nt_H3K9me3',
    'nt_promoter_tata',
    'qm9',
    *[f'qm9_{p}' for p in QM9_EXTRA_PROPERTIES],
    'tz_her2_binary',
    'tz_her2_multiclass',
})


# =============================================================================
# EXTRA-TIER MODELS ON THE SMALL DATASETS
# =============================================================================
# DEFAULT_MODELS labels five models 'extra': knn, linear, gp, ngboost and
# lightgbm_huber. AUTO_SELECTED_TIERS is {'fast', 'full'}, so an 'extra' model
# is scored ONLY when a caller names it in models=. knn is named today, through
# DISTANCE_MODELS, which the similarity experiments and the distance-lineage
# searches read. The other four are named by no experiment on any dataset.
#
# gp is added here on the datasets small enough to run it. The case for it: it
# is the only model in the set that returns a variance with its prediction, and
# its tuning grid at find_best_hybrid.py:3366 already carries a Tanimoto kernel
# alongside the RBF and Matern ones. Owner's decision 2026-09-27.
#
# ⛔ THE THRESHOLD IS THE ENGINE'S, NOT A COMPUTE CHOICE. gp carries
# '_max_samples': 1000 and is dropped above it with a printed skip, so 1,000 is
# where naming it stops doing anything.
#
# ⛔ NOT A PRUNE. Nothing is removed from any search by this. It adds one model
# to the model axis on the datasets that can run it.
#
# The other four extras are one name each in SMALL_DATASET_EXTRA_MODELS if they
# are ever wanted; none has been asked for.
SMALL_DATASET_EXTRA_MODELS = ('gp',)

# Under this many molecules an extra-tier model is added. Matches
# DEFAULT_MODELS['gp']['_max_samples'].
SMALL_DATASET_MAX_SAMPLES = 1000


def small_dataset_extra_models(dataset_name: Optional[str]):
    """Extra-tier model names to add for this dataset, as a list.

    Empty when the dataset is not registered, has no recorded n_samples, is at
    or above SMALL_DATASET_MAX_SAMPLES, or already skips the model through
    _DATASET_STRATEGY_SKIPS under any strategy.

    ⛔ tcga_brca_pam50 IS EXCLUDED BY THAT RULE AND MUST STAY EXCLUDED. It
    holds 900 molecules, under the cap, but the skip table records gp taking 44
    hours of the 60 that general/uncapped took there. That is a measurement, not
    a theory.

    ⛔ A DATASET WITH NO RECORDED n_samples GETS NOTHING. 38 of the registered
    datasets carry a count and 13 of those are under 1,000 molecules. A dataset
    whose count is absent is not guessed at -- add its n_samples to the table
    if it should be included.
    """
    if not dataset_name:
        return []
    from kirby.registry import DATASET_REGISTRY
    info = DATASET_REGISTRY.get(dataset_name)
    if info is None or info.n_samples is None:
        return []
    if info.n_samples >= SMALL_DATASET_MAX_SAMPLES:
        return []
    out = []
    for name in SMALL_DATASET_EXTRA_MODELS:
        skipped = any(
            name in v for k, v in _DATASET_STRATEGY_SKIPS.items()
            if isinstance(k, tuple) and k[0] == dataset_name)
        if not skipped:
            out.append(name)
    return out


def dataset_search_speed(dataset_name: Optional[str]) -> str:
    """'fast' for the fourteen above, 'full' for everything else.

    An unknown or missing name is 'full', which is the engine's own default --
    a dataset nobody has classified is never silently given a shorter search.
    """
    return 'fast' if dataset_name in FAST_SPEED_DATASETS else 'full'


def similarity_objective_undefined(dataset_name, labels=None,
                                   task_type=None) -> Optional[str]:
    """Why objective='similarity' cannot be scored here, as a sentence, or None.

    Two ways to ask, because the two callers know different things:

      With `labels` and `task_type`, the class count is COUNTED off the data.
      This is the authoritative form -- it catches a dataset nobody has added
      to MULTICLASS_DATASETS, and it catches a loader whose class count changed.

      With the name alone, it falls back to MULTICLASS_DATASETS. The submit
      script has to use this form: it decides which passes to launch before
      anything is loaded.

    SIMILARITY_UNDEFINED_OTHER is checked by name in BOTH forms, because those
    reasons do not show up in the labels.

    If the two ever disagree, the counted form wins and the run says so, so the
    cost of a stale name list is a wasted job, never a wrong result.
    """
    import numpy as np
    # Checked by NAME and first, because these reasons are invisible in the
    # labels -- tz_her2_binary's are a clean two-class vector.
    _other = SIMILARITY_UNDEFINED_OTHER.get(dataset_name)
    if _other is not None:
        return _other
    if labels is not None and task_type == 'classification':
        n = int(len(np.unique(np.asarray(labels).ravel())))
    elif labels is not None:
        return None          # regression: the objective scores by Spearman
    else:
        n = MULTICLASS_DATASETS.get(dataset_name)
        if n is None:
            return None
    if n <= 2:
        return None
    return (f"{dataset_name} has {n} classes. objective='similarity' scores "
            f"classification by AUROC, which is defined for 2 classes, so every "
            f"representation scores nothing on every fold")
