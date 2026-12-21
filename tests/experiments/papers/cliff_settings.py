"""Use the same explicit cliff settings at claim, launch and output verification."""
from pathlib import Path

from experiments.cliffs.required import METHODS, REQUIRED_SETTINGS


def path(options, task):
    # A login shell can still point at a framework experiment. Select only
    # the file the Papers worker gets, including per-task overrides.
    from experiments.cliffs import settings

    raw = options.get('cliff_settings')
    if isinstance(raw, dict):
        raw = raw.get(task)
    if raw is None:
        return settings.SETTINGS_FILE
    if not isinstance(raw, str) or not raw.strip() or '\x00' in raw:
        raise ValueError(f'Expected a cliff settings filename for {task}')
    return Path(raw).absolute()


def read(options, task):
    from experiments.cliffs import settings

    filename = path(options, task)
    if not filename.is_file():
        raise ValueError(f'Missing cliff settings at {filename}')
    stored = settings.read(filename)
    if not isinstance(stored, dict):
        raise ValueError(f'Expected a settings object in {filename}')
    return stored


def _limits(stored, names):
    """Validate the optional restrictions used by settings.coefficients_for."""
    from experiments.cliffs import settings

    rules = stored.get('coefficient_rules')
    if rules is None:
        return
    if not isinstance(rules, dict):
        raise ValueError('Expected a mapping for coefficient_rules')
    unknown = set(rules).difference(settings.SETTINGS['coefficients']['candidates'])
    if unknown:
        raise ValueError(f'Unknown coefficients in coefficient_rules {sorted(unknown)}')
    for name in names:
        if name not in rules:
            continue
        rule = rules[name]
        if not isinstance(rule, dict) or set(rule).difference(('max_molecules', 'representations')):
            raise ValueError(f'Invalid coefficient_rules for {name}')
        if 'max_molecules' in rule:
            n = rule['max_molecules']
            if type(n) is not int or n <= 0:
                raise ValueError(f'Expected a positive integer max_molecules for {name}')
        if 'representations' in rule:
            reps = rule['representations']
            if (not isinstance(reps, list) or not reps
                    or not all(isinstance(v, str) and v.strip() for v in reps)
                    or len(set(reps)) != len(reps)):
                raise ValueError(f'Expected distinct representation names for {name}')


def _check_value(name, stored):
    from experiments.cliffs import settings

    raw = stored[name]
    if name == 'moleculeace_models':
        if (not isinstance(raw, list) or len(raw) != 2 or raw[0] == raw[1]
                or not all(isinstance(m, str) and m.strip() for m in raw)):
            raise ValueError('moleculeace_models requires two different model names')
    elif name == 'train_cliff_model_on_moleculeace':
        if settings.one(name, stored) is not True:
            raise ValueError('train_cliff_model_on_moleculeace does not request this fit')
    elif name == 'recovery_inner_folds':
        if type(raw) is not int or raw < 2:
            raise ValueError('recovery_inner_folds must be an integer of at least 2')
    elif name == 'definition_scope':
        if raw != 'per_fold' and raw != ['per_fold']:
            raise ValueError('Paper 3 requires per_fold cliff definitions')
    else:
        values = settings.values(name, stored)
        if values == settings.ALL:
            if name == 'representations':
                return
            raise ValueError(f'Expected one name for {name}')
        if (not values or any(type(v) not in (int, float, str) or
                              isinstance(v, str) and not v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f'Expected distinct nonempty values for {name}')
        if name in METHODS and len(values) != 1:
            raise ValueError(f'Expected one name for {name}')
        if name == 'coefficients':
            _limits(stored, values)
        if name == 'held_out_cliff_rule' and len(values) != 1:
            raise ValueError('Expected one held-out cliff rule for Papers')


def _formal_pair(stored, task):
    from experiments.cliffs import cliff_aware_cleanup as cleanup, settings
    from experiments.papers import plan

    is_clf = plan.dataset_info(task)[1] == 'classification'
    detector, = settings.methods_for(METHODS[0], cleanup.known_detectors(is_clf), stored)
    method, = settings.methods_for(METHODS[1], cleanup.known_cleanups(is_clf), stored)
    spec = cleanup.n44.CLEANUPS[method]
    if method == 'invvar_weight':
        raise ValueError('cliff_aware_cleanup supplies no measurement counts for invvar_weight')
    if spec['reads'] == 'none':
        return
    flag = detector in cleanup.FLAG_DETECTORS
    if not cleanup.n44._pairs_with(method, detector, flag) or flag and spec['neighbours']:
        raise ValueError(f'cliff_aware_cleanup cannot pair {detector} with {method}')
    if flag and len(set(plan._registered_models(task)).difference({'knn'})) < 2:
        raise ValueError(f'{detector} needs two downstream models for {task}')


def _test_issues(task, spec):
    if task not in ('herg_ki', 'qm9', 'logd'):
        yield 'outside the five test configurations'
    if not isinstance(spec, dict):
        yield 'Specify prediction_cleanup and shrink_cleanup'
        return
    if spec.get('prediction_cleanup') not in ('move_confidence', 'oof_smooth'):
        yield 'Specify prediction_cleanup as move_confidence or oof_smooth'
    if spec.get('shrink_cleanup') not in ('shrink_flagged_one_weight', 'shrink_flagged_per_row'):
        yield 'Specify shrink_cleanup as shrink_flagged_one_weight or shrink_flagged_per_row'


def issues(options, task, unit, *, smoke=False):
    """Report each missing field even while another setting is still open."""
    unit = unit.split('__', 1)[0]
    required = REQUIRED_SETTINGS.get(unit)
    if not required:
        return []
    try:
        if unit == 'n44_variant_cleanups' and options.get('variant_cleanups') is not None:
            from experiments.cliffs.required import n44_needs_definitions
            from experiments.papers.plan import _cleanup_variants
            spec, conditions = _cleanup_variants(task, options['variant_cleanups'])
            if conditions and not n44_needs_definitions(spec):
                return []
        stored = read(options, task)
        filename = path(options, task)
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        return [f'Check paper3.cliff_settings. {exc}']
    problems = []
    if not smoke and (filename.name == 'f42_cliff_coefficient_candidates.json'
                      or str(stored.get('_what', '')).startswith('FRAMEWORK RUN ONLY')):
        problems.append('Framework settings cannot supply a Papers production run')
    test = unit == 'cliff_aware_cleanup' and stored.get('five_test_configurations')
    if test:
        if not smoke:
            problems.append('five_test_configurations is for checks only')
        else:
            problems.extend(_test_issues(task, test))
            required = [k for k in required if k not in (*METHODS, 'cliff_aware_cleanup_model_inputs')]
    for name in required:
        if stored.get(name) is None:
            problems.append(f'{name} has no value in {filename}')
            continue
        try:
            _check_value(name, stored)
        except (ValueError, RuntimeError, TypeError, KeyError) as exc:
            from experiments.cliffs import settings
            reason = str(exc).replace(str(settings.path()), str(filename))
            problems.append(f'Check {name} in {filename}. {reason}')
    if not problems and not test and unit in ('hybrid_metric_recovery', 'cliff_aware_cleanup'):
        try:
            if unit == 'hybrid_metric_recovery':
                from experiments.papers.metric_recovery import validate_settings
                validate_settings(stored)
            else:
                _formal_pair(stored, task)
        except (ImportError, OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            from experiments.cliffs import settings
            reason = str(exc).replace(str(settings.path()), str(filename))
            problems.append(f'Check the detector and cleanup in {filename}. {reason}')
    return problems
