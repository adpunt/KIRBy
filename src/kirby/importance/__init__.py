"""
Feature importance and attribution methods.

This module provides various methods for computing feature importance:
- General methods in kirby.hybrid.compute_feature_importance
- Molecule-specific methods in kirby.importance.molecular
- Hybrid explainability in kirby.importance.hybrid
"""

from kirby.importance.molecular import (
    get_fingerprint_bit_info,
    explain_fingerprint_bits,
    explain_smiles_tokens,
    substructure_shap,
    compute_substructure_features,
    count_substructure_occurrences,
    DEFAULT_FUNCTIONAL_GROUPS,
)

from kirby.importance.hybrid import (
    explain_hybrid,
    interpret_pdv_index,
    interpret_ecfp_bit,
    draw_ecfp_bit,
    aggregate_importance_by_rep,
    format_explanation_summary,
    visualize_molecule_importance,
    FEATURE_NAME_REGISTRY,
)

from kirby.importance.feature_names import (
    get_pdv_names,
    get_pca_names,
    get_protein_aac_names,
    get_protein_descriptor_names,
    get_antibody_aac_names,
    get_structural_names,
    get_hallmark_names,
    get_progeny_names,
    get_immune_names,
    get_gene_stats_names,
    get_chromosome_arm_names,
    get_feature_description,
    FEATURE_DESCRIPTIONS,
)

__all__ = [
    # Molecular
    'get_fingerprint_bit_info',
    'explain_fingerprint_bits',
    'explain_smiles_tokens',
    'substructure_shap',
    'compute_substructure_features',
    'count_substructure_occurrences',
    'DEFAULT_FUNCTIONAL_GROUPS',
    # Hybrid
    'explain_hybrid',
    'interpret_pdv_index',
    'interpret_ecfp_bit',
    'draw_ecfp_bit',
    'aggregate_importance_by_rep',
    'format_explanation_summary',
    'visualize_molecule_importance',
    'FEATURE_NAME_REGISTRY',
    # Feature names (most commonly used)
    'get_pdv_names',
    'get_pca_names',
    'get_protein_aac_names',
    'get_protein_descriptor_names',
    'get_antibody_aac_names',
    'get_structural_names',
    'get_hallmark_names',
    'get_progeny_names',
    'get_immune_names',
    'get_gene_stats_names',
    'get_chromosome_arm_names',
    'get_feature_description',
    'FEATURE_DESCRIPTIONS',
]

# ── the per-series and per-time-step importance methods ──────────────────────
#
# Her lists for grid input (brief section 7) live in `ts_methods`, which is
# names and no numbers, and the scores themselves come from `ts_attribution`.
# Both are reached lazily: `ts_attribution` imports torch and captum at module
# level, and a vector run must not pay for either. `find_best_hybrid` dispatches
# a method name here through `kirby.hybrid.compute_feature_importance`.
import importlib as _importlib

_TS_HOME = {
    # the names and the lists
    'PER_SERIES_NETWORK_METHODS': 'ts_methods',
    'PER_TIME_STEP_NETWORK_METHODS': 'ts_methods',
    'TS_IMPORTANCE_METHODS': 'ts_methods',
    'DEFAULT_PER_SERIES_IMPORTANCE_METHODS': 'ts_methods',
    'FAST_PER_SERIES_IMPORTANCE_METHODS': 'ts_methods',
    'DEFAULT_PER_TIME_STEP_IMPORTANCE_METHODS': 'ts_methods',
    'FAST_PER_TIME_STEP_IMPORTANCE_METHODS': 'ts_methods',
    'NETWORKS_PER_SERIES': 'ts_methods',
    'NETWORKS_PER_TIME_STEP': 'ts_methods',
    'FLATTENED_METHODS': 'ts_methods',
    'OWN_NETWORK': 'ts_methods',
    'default_importance_methods_for': 'ts_methods',
    'methods_for': 'ts_methods',
    'networks_for': 'ts_methods',
    'network_of_method': 'ts_methods',
    'is_ts_importance_method': 'ts_methods',
    'is_flattened_method': 'ts_methods',
    'importance_key_parts': 'ts_methods',
    'importance_key_token': 'ts_methods',
    # the scores
    'ts_feature_importance': 'ts_attribution',
    'ts_feature_importance_scores': 'ts_attribution',
    'store_token': 'ts_attribution',
    # the limit and the memory of what failed
    'IMPORTANCE_TIMEOUT_SECONDS': 'ts_deadline',
    'Deadline': 'ts_deadline',
    'ImportanceTimeout': 'ts_deadline',
    'FailedMethodMemory': 'ts_deadline',
    # the networks the methods read
    'NetworkStore': 'ts_networks',
    'TrainedNetwork': 'ts_networks',
    'train_ts_network': 'ts_networks',
}

__all__ += sorted(_TS_HOME)


def __getattr__(name):
    """The grid importance names, each imported when it is first read."""
    module = _TS_HOME.get(name)
    if module is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    return getattr(_importlib.import_module(f'{__name__}.{module}'), name)


def __dir__():
    return sorted(set(list(globals()) + list(_TS_HOME)))
