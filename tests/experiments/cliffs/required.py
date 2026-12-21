"""Cliff settings consumed by each Papers unit, including dependent calculations."""

DEFINITIONS = (
    'coefficients', 'representations', 'similarity_cutoffs', 'pair_shares',
    'hybrid_overlap_cutoffs', 'moleculeace_cutoffs', 'target_cliff_shares',
    'hybrid_feature_kinds', 'definition_scope',
)
METHODS = ('outlier_detection_methods', 'label_handling_methods')
PAIR_SETTINGS = (
    'pair_classifier_kinds', 'pair_potency_cutoffs', 'pair_label_rules',
    'pair_inputs', 'pair_vector_models', 'pair_training_scope',
)
REQUIRED_SETTINGS = {
    'cliff_sets': DEFINITIONS,
    'n44_variant_cleanups': DEFINITIONS,
    'definition_agreement': ('definition_scope',),
    'error_by_cliff_status': (*DEFINITIONS, 'error_by_cliff_status_model_inputs',
                              'held_out_cliff_rule'),
    'cliff_aware_cleanup': (*DEFINITIONS, 'outlier_shares', *METHODS,
                            'cliff_aware_cleanup_model_inputs'),
    'moleculeace_agreement': (*DEFINITIONS, 'moleculeace_models'),
    'moleculeace_cliff_model': ('coefficients', 'moleculeace_models', 'representations', 'hybrid_feature_kinds',
                               'train_cliff_model_on_moleculeace', 'held_out_cliff_rule'),
    'cliff_classifier_sweep': PAIR_SETTINGS,
    'hybrid_metric_scores': ('coefficients',),
    'hybrid_metric_recovery': ('coefficients', *METHODS, 'recovery_inner_folds'),
}


def _coefficient_rules(stored):
    """Keep limits only for coefficients used in this comparison."""
    rules = stored.get('coefficient_rules')
    if rules is None:
        return {}
    if not isinstance(rules, dict):
        raise ValueError('Expected a mapping for coefficient_rules')
    names = stored['coefficients']
    if names == 'all':
        return rules
    if not isinstance(names, list):
        names = [names]
    return {name: rules[name] for name in names if name in rules}


def coefficient_choices(stored):
    """Resolved selection, with only the limits which apply to the selection."""
    from experiments.cliffs.settings import values
    selected = values('coefficients', stored)
    return dict(coefficients=selected, coefficient_rules=_coefficient_rules(dict(stored, coefficients=selected)))


def n44_needs_definitions(spec):
    """Only the earlier n25 rule is independent of the cliff study."""
    if spec is None:
        return False
    wanted = spec['cliff_definitions']
    return wanted == 'all' or bool(set(wanted) - {'n25_existing'})


def n44_request_id(cut, spec, stored=None):
    """Include the active cliff definitions only for Papers requests using them."""
    import hashlib
    import json

    request = [cut, spec]
    if stored is not None and n44_needs_definitions(spec):
        from experiments.cliffs.settings import values
        from experiments.noise.cliff_rules import GAP_COMPARISON

        # A held selection can be planned before all of its settings are known.
        choices = {key: values(key, stored) if stored.get(key) is not None else None
                   for key in DEFINITIONS}
        choices['coefficient_rules'] = _coefficient_rules(dict(stored, coefficients=choices['coefficients']))
        choices['gap_comparison'] = GAP_COMPARISON
        request.append(choices)
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def settings_mismatch(unit, current, recorded):
    """Compare two settings dictionaries. Return the first mismatch or None.

    Use hybrid_metric_scores to compare just the coefficient choices shared
    by the similarity and recovery calculations.
    """
    if not isinstance(current, dict) or not isinstance(recorded, dict):
        return f'Missing cliff settings for {unit}'
    # Agreement reads the per-molecule flags produced by cliff_sets.
    fields = DEFINITIONS if unit == 'definition_agreement' else REQUIRED_SETTINGS[unit]
    if unit == 'cliff_aware_cleanup':
        test = current.get('five_test_configurations')
        if test != recorded.get('five_test_configurations'):
            return 'Different five_test_configurations for cliff_aware_cleanup'
        if test:
            # The smoke writer derives the methods and model inputs from this
            # specification. The production choices do not enter these fits.
            fields = [k for k in fields if k not in (*METHODS, 'cliff_aware_cleanup_model_inputs')]
    for name in fields:
        if current.get(name) is None or recorded.get(name) is None:
            return f'Missing {name} for {unit}'
        if current[name] == recorded[name]:
            continue
        if name == 'coefficients':
            from experiments.cliffs.settings import values
            try:
                if values(name, current) == values(name, recorded):
                    continue
            except (TypeError, ValueError):
                return f'Invalid {name} for {unit}'
        return f'Different {name} for {unit}'
    if 'coefficients' in fields:
        try:
            if _coefficient_rules(current) != _coefficient_rules(recorded):
                return f'Different coefficient_rules for {unit}'
        except (TypeError, ValueError):
            return f'Invalid coefficient_rules for {unit}'
    return None


def result_settings_mismatch(unit, current, meta):
    """Compare the current choices with settings.record in a formal cliff result."""
    settings = meta.get('settings') if isinstance(meta, dict) else None
    recorded = settings.get('stored') if isinstance(settings, dict) else None
    if unit == 'cliff_aware_cleanup' and isinstance(recorded, dict):
        # This field is saved alongside settings.record in the cleanup summary.
        recorded = dict(recorded, five_test_configurations=meta.get('five_test_configurations'))
    return settings_mismatch(unit, current, recorded)
