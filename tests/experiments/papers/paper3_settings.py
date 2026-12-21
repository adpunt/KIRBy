"""Show the Paper 3 settings each worker would read, independent of the open steps."""
from collections import defaultdict
import json
from pathlib import Path

from experiments.cliffs import required
from experiments.noise.noise_identity import hybrid_roles
from experiments.papers import cliff_settings, plan, similarity_settings


_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ImportError)


def _value(value):
    if value is None:
        return 'unset'
    if isinstance(value, list):
        return ', '.join(map(str, value)) or '[]'
    return value if isinstance(value, str) and value else json.dumps(value, sort_keys=True)


def _fields(values, *names):
    return ' | '.join(f'{name} {_value(values.get(name))}' for name in names)


def _scope(group, tasks):
    if len(group) == len(tasks) and len(group) > 1:
        return f'all {len(group)} prediction tasks'
    others = sorted(set(tasks).difference(group))
    if others and len(others) < len(group):
        return 'all except ' + ', '.join(others)
    return ', '.join(group)


def _grouped(label, tasks, values):
    groups = defaultdict(list)
    for task, text in values.items():
        groups[text].append(task)
    for text, members in groups.items():
        yield f'{label} | {_scope(members, tasks)} | {text}'


def _similarity(options, task, unit):
    keys = ('s05_selection', 's05_options') if unit == 's05' else (
        'importance_exponent', 'weight_convention')
    values = {k: similarity_settings._task_value(options, task, k) for k in keys}
    if unit == 's05' and values['s05_selection'] != 'equal':
        del values['s05_options']
    issues = similarity_settings.issues(options, task, unit)
    return ' | '.join([_fields(values, *values), *(s for s in issues if not s.endswith(' is unset'))])


def _roles(options, task):
    roles = hybrid_roles(task, options)
    saved = options.get('hybrid_roles') or {}
    if 'hybrid_bits' not in saved and saved.get(task) is None:
        return f"unset | worker uses {roles['hybrid_bits']} for hybrid_bits and all hybrid_counts"
    return _fields(roles, *sorted(roles))


def _cleanup(settings, tasks, name):
    value = settings.get('paper3', {}).get(name)
    if value is None:
        return [f'n44 {name} | unset'], {}
    lines = []
    selected = {}
    if name == 'cutoff_sweep':
        for task in tasks:
            request = plan.cleanup_cutoff(task, settings)
            if request:
                selected[task] = _fields(request, 'fold', 'conditions', 'levels', 'cleanups')
    else:
        for task in tasks:
            spec, conditions = plan._cleanup_variants(task, value)
            if conditions:
                selected[task] = 'conditions ' + ', '.join(conditions)
        methods = sorted({r['method'] for r in spec['results']})
        lines.append(f'n44 {name} | {Path(value).absolute()} | '
                     f"cliff_definitions {_value(spec['cliff_definitions'])} | methods {_value(methods)}")
    if not selected:
        lines.append(f'n44 {name} | no matching prediction tasks in this run')
    else:
        lines.extend(_grouped(f'n44 {name}', tasks, selected))
    return lines, selected


def _cliffs(options, tasks, variants):
    selected = options.get('cliff_experiments')
    extra = ''
    if isinstance(selected, list) and 'definition_agreement' in selected and 'cliff_sets' not in selected:
        extra = ' | also requires cliff_sets'
    yield f"cliff_experiments | {'none selected' if selected == [] else _value(selected)}{extra}"
    groups = defaultdict(list)
    comparisons = {}
    for task in (*tasks, *plan.METRIC_UNITS):
        try:
            groups[cliff_settings.path(options, task)].append(task)
        except _ERRORS as exc:
            yield f'Check cliff_settings for {task} | {exc}'
    for path, members in groups.items():
        names = [m for m in members if m in tasks]
        uses = []
        if names:
            uses.append(f'{len(names)} prediction tasks' if len(names) == len(tasks) > 1
                        else _scope(names, tasks))
        uses.extend(m for m in members if m in plan.METRIC_UNITS)
        yield f"Cliff file | {', '.join(uses)} | {path}"
        try:
            stored = cliff_settings.read(options, members[0])
            for name in members:
                if name in plan.METRIC_UNITS:
                    comparisons[name] = stored
            if path.name == 'f42_cliff_coefficient_candidates.json' or str(
                    stored.get('_what', '')).startswith('FRAMEWORK RUN ONLY'):
                yield '  Framework settings only'
            if stored.get('five_test_configurations'):
                yield '  five_test_configurations is for checks only'
            yield '  ' + _fields(stored, 'coefficients')
            if stored.get('coefficients') and stored.get('coefficient_rules'):
                yield '  coefficient_rules ' + _value(required._coefficient_rules(stored))
            if names:
                yield '  C2 ' + _fields(stored, 'held_out_cliff_rule', 'definition_scope')
            if names or plan.RECOVERY in members:
                yield (f"  M outlier_detection_methods {_value(stored.get(required.METHODS[0]))} | "
                       f"L label_handling_methods {_value(stored.get(required.METHODS[1]))}")
            if plan.RECOVERY in members:
                yield '  ' + _fields(stored, 'recovery_inner_folds')
            if names and (selected or variants.intersection(names)):
                yield '  ' + _fields(stored, 'representations', 'hybrid_feature_kinds')
                yield '  ' + _fields(stored, 'similarity_cutoffs', 'pair_shares',
                                      'hybrid_overlap_cutoffs', 'moleculeace_cutoffs', 'target_cliff_shares')
                if 'error_by_cliff_status' in (selected or []):
                    yield '  ' + _fields(stored, 'error_by_cliff_status_model_inputs')
                if 'cliff_aware_cleanup' in (selected or []):
                    yield '  ' + _fields(stored, 'cliff_aware_cleanup_model_inputs', 'outlier_shares')
        except _ERRORS as exc:
            yield f'  Check cliff_settings | {exc}'
    if len(comparisons) == 2 and all(c.get('coefficients') for c in comparisons.values()):
        why = required.settings_mismatch(plan.METRICS, comparisons[plan.METRICS], comparisons[plan.RECOVERY])
        if why:
            yield f'Check hybrid_metric_recovery | {why}'


def report(settings, tasks):
    """Return settings from the run and the resolved cliff files without changing either."""
    tasks = sorted(set(tasks).intersection(plan.PAPER3_DATASETS))
    if not tasks:
        return []
    options = settings.get('paper3', {})
    if not isinstance(options, dict):
        return ['Check paper3 | expected a settings object']
    complete = len(set(plan.CHECKPOINT).intersection(tasks))
    lines = [f'Hybrid comparison | {complete} of {len(plan.CHECKPOINT)} prediction tasks | '
             + _fields(options, 'metric_folds', 'metric_repetitions')]
    lines.extend(s for s in similarity_settings.issues(options, plan.METRICS, plan.METRICS)
                 if not s.endswith(' is unset'))
    cleanup_lines, variants = [], set()
    for label in ('cutoff_sweep', 'variant_cleanups'):
        try:
            details, selected = _cleanup(settings, tasks, label)
            cleanup_lines.extend(details)
            if label == 'variant_cleanups':
                variants.update(selected)
        except _ERRORS as exc:
            cleanup_lines.append(f'Check {label} | {exc}')
    # A request for variant cleanups also reads the task's cliff settings.
    cliff_tasks = [t for t in tasks if t in variants or plan.dataset_info(t)[0] == 'molecular']
    lines.extend(_cliffs(options, cliff_tasks, variants))
    for unit in ('s05', 's10', 'hybrid_roles'):
        values = {}
        for task in tasks:
            try:
                values[task] = (_roles(options, task) if unit == 'hybrid_roles'
                                else _similarity(options, task, unit))
            except _ERRORS as exc:
                values[task] = f'Check {unit} | {exc}'
        lines.extend(_grouped(unit, tasks, values))
    return lines + cleanup_lines
