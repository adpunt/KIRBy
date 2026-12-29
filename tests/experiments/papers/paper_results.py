"""Compare the two outlines with the calculations actually present in a Papers run."""
from collections import Counter, defaultdict
import sys

from experiments.papers import audit, augmentation, ledger, paper2_comparisons, plan


# Keep the outline independent of the saved run. A missing experiment must still
# appear in the report even when none of its calculations have been scheduled.
PAPER2 = {
    'c01': 'Properties of each view',
    'c02': 'Prediction at each feature budget',
    'c03': 'Feature budgets across groups of datasets',
    'c04': 'Using feature importance to measure distance',
    'c06': 'Changing model capacity within each family',
    'c08': 'Prediction intervals and sets',
    'c09': 'Analysis of the C02 and C06 results',
    'c11': 'Combining predictions or combining features',
    'c16': 'Feature selection and model regularisation',
    'c17': 'Comparing feature selection methods',
    'c18': 'More views or more features per view',
    'c19': 'Using feature importance during training',
    'c21': 'Augmenting a full view and a fixed hybrid',
    'c22': 'Which views contribute to a prediction',
    'c23': 'Choice of internal evaluator',
    'c24': 'Using a blueprint on another fold',
    'c33': 'Overfitting at large feature budgets',
    's03': 'Information in kept features on held-out samples',
    'meta': 'Combining models with their own hybrids',
    'opig_blueprint_transfer': 'Using a blueprint on another prediction task',
    'opig_cgr_comparison': 'Reaction fingerprints',
    'opig_modnet_feature_scores': 'MODNet on Matbench',
    'opig_scaffold_hybrid': 'Antibody sequence positions',
    'opig_shared_vectors_census': 'Samples with identical features',
    'opig_shared_vectors_remedy': 'Can two other views distinguish them?',
}

NOISE = {
    'n43': 'Training with noisy labels',
    'n44': 'Detecting and cleaning noisy labels',
    'n45': 'How well each detector finds noisy labels',
    'n46': 'Methods specific to the source of noise',
    'n47': 'Measurements of noise',
}

OPTIONAL = {'n44_cutoff_sweep': 'Choosing a cleanup cutoff',
            'n44_variant_cleanups': 'Variant cleanups'}

PAPER3 = {
    's01': 'Distances in single representations',
    's02': 'Distances in hybrids',
    's05': 'Prediction from nearest neighbours',
    's08': 'Best budget for prediction and for distance',
    's10': 'Weighting features by importance',
    's09': 'Comparison across prediction tasks',
    **NOISE,
    'cliff_sets': 'Molecules and pairs under each cliff definition',
    'definition_agreement': 'Agreement with reference sets',
    'coefficient_overlap': 'Overlap between coefficients',
    'error_by_cliff_status': 'Prediction error by cliff status',
    'cliff_aware_cleanup': 'Retaining cliffs during cleanup',
    'substitution_effects': 'Changes in potency after a substitution',
    'prediction_intervals': 'Prediction interval coverage and width',
    'opig_activity_cliff_qsar': 'Activity cliffs on three ChEMBL tasks',
    'opig_moleculeace_cliff_check': 'Independent MoleculeACE comparison',
    'hybrid_metric_scores': 'Four-task similarity comparison',
    'hybrid_metric_recovery': 'Recovery after introducing noise',
}


def _expected(settings, paper, tasks):
    for task in tasks:
        yield task, plan.build_row(task, settings=settings)
    if paper == 2:
        yield from paper2_comparisons.rows(tasks, settings)
    else:
        yield from plan.comparison_rows(tasks)
        if settings.get('paper3_smoke') and set(plan.PAPER3_DATASETS) <= set(tasks):
            for key in plan.MOLECULEACE_CHECKS:
                yield 'cross:' + key, {'stages': [{'name': 'paper3', 'units': {key: {}}}]}


def _entries(items, steps, settings=None):
    for name, item in items:
        if settings is None:
            pairs = ((s['name'], s['units']) for s in item['stages'])
        else:
            pairs = audit._expected(item, settings)
        for step, keys in pairs:
            if step in steps:
                for key in keys:
                    yield name, step, key


def _group(step, key):
    if plan.META_UNIT_RE.fullmatch(key):
        return step, 'meta'
    return step, key.split('__', 1)[0]


def gaps(state, settings):
    """Compare task and fold identities, including experiments only partly present."""
    rows = state['rows']
    for paper, titles, tasks in ((2, PAPER2, plan.PAPER2_DATASETS), (3, PAPER3, plan.PAPER3_DATASETS)):
        step = f'paper{paper}'
        steps = {step}
        if paper == 3:
            steps.add(plan.NOISE_REST_STEP)
        expected = set(_entries(_expected(settings, paper, sorted(tasks)), steps, settings))
        saved = set(_entries(rows.items(), steps))
        groups = defaultdict(set)
        for name, label, key in expected:
            groups[_group(label, key)].add((name, label, key))
        absent = [title for key, title in titles.items() if not groups[step, key].intersection(saved)]
        if absent:
            yield f"Paper {paper} | absent from this plan | " + ' | '.join(absent)
        for (label, key), wanted in sorted(groups.items()):
            missing = wanted - saved
            if not missing or (label == step and key in titles and missing == wanted):
                continue
            name, _, first = min(missing)
            title = f'later noise folds {key}' if label == plan.NOISE_REST_STEP else key
            yield (f"Paper {paper} | {title} | {len(missing)} of {len(wanted)} calculations missing "
                   f"from this plan | first missing {name} {first}")
        outside = saved - expected
        if outside:
            name, label, key = min(outside)
            count = '1 saved calculation' if len(outside) == 1 else f'{len(outside)} saved calculations'
            yield (f"Paper {paper} | {count} outside the current plan "
                   f"| first {name} {label} {key}")


def _count(current, expected, recorded, verify, problems):
    counts = defaultdict(Counter)
    c21 = defaultdict(list)
    for name, step, key in sorted(expected | recorded):
        group = counts[_group(step, key)]
        entry = name, step, key
        if entry not in expected:
            problems.append(f'Outside the current plan | {name} {step} {key}')
            continue
        if entry not in recorded:
            group['missing'] += 1
            problems.append(f'Missing | {name} {step} {key}')
            continue
        unit = current.stage_of(current.state['rows'][name], step)['units'][key]
        status = unit['status']
        if status not in ('ok', 'pending', 'running', 'failed', 'skipped'):
            raise ValueError(f'Unknown status for {name} {step} {key}')
        check_sources = verify and step == 'paper2' and key == 'c21'
        if status == 'ok' and verify:
            try:
                if check_sources:
                    gaps = augmentation.result_gaps(audit.checked_result(current, name, step, key))
                    if gaps:
                        status = 'incomplete'
                        c21['verified files', gaps].append(name)
                else:
                    audit.checked_result(current, name, step, key)
            except Exception as exc:
                status = 'invalid'
                problems.append(f'Invalid | {name} {step} {key} | {exc}')
        elif check_sources:
            other_views_only = not augmentation.views_for(name).get('augmentation')
            gaps = augmentation.writer_gaps(other_views_only=other_views_only)
            if gaps:
                c21['current writer', gaps].append(name)
        group[status] += 1
    for (evidence, gaps), tasks in c21.items():
        problems.append(f'Incomplete | C21 | {evidence} | {gaps} | ' + ', '.join(tasks))
    return counts


def _table(step, descriptions, counts, *, verify):
    total = Counter()
    missing = []
    print('Experiment | ' + ('verified' if verify else 'recorded complete') +
          ' / planned | marked running | failed | skipped | pending')
    keys = dict(descriptions)
    for name, exp in sorted(counts):
        if name == step:
            keys.setdefault(exp, OPTIONAL.get(exp, exp))
    for exp, title in keys.items():
        group = counts.get((step, exp))
        if not group:
            missing.append(f'{exp} {title}')
            continue
        total.update(group)
        _line(f'{exp} {title}' if title != exp else exp, group)
    _line('Total', total)
    if missing:
        print('Absent from this plan')
        for title in missing:
            print('  ' + title)


def _line(name, group):
    planned = sum(group.values()) - group['missing']
    extra = ''.join(f' | {group[k]} {k}' for k in ('missing', 'invalid', 'incomplete') if group[k])
    print(f"{name} | {group['ok']}/{planned} | {group['running']} | "
          f"{group['failed']} | {group['skipped']} | {group['pending']}{extra}")


def report(current, paper, verify=False):
    settings = current.settings(False)
    items = current.state['rows']
    registered = plan.PAPER2_DATASETS if paper == 2 else plan.PAPER3_DATASETS
    present = {name for name, entry in items.items() if entry['kind'] == 'dataset'}
    isolated = settings.get('worker_smoke') or settings.get('paper3_smoke')
    if (settings.get('moleculeace_check') or plan.model_sweep.SMOKE in settings
            or settings.get('paper3_smoke') and paper == 2):
        raise ValueError('Use audit for this isolated check')
    targets = set(registered)
    print(f'Paper {paper} | {len(targets & present)} of {len(targets)} registered prediction tasks')
    if isolated:
        print('Isolated check. These results cannot be used in the paper.')
        targets &= present
    problems = []
    if targets - present:
        problems.append('Missing prediction tasks | ' + ', '.join(sorted(targets - present)))
    steps = {f'paper{paper}'}
    if paper == 3 and not settings.get('paper3_smoke'):
        steps.add(plan.NOISE_REST_STEP)
    wanted = set(_entries(_expected(settings, paper, sorted(targets)), steps, settings))
    recorded = set(_entries(items.items(), steps))
    counts = _count(current, wanted, recorded, verify, problems)
    print('Counts are calculations. One calculation can contain several scores.')
    _table(f'paper{paper}', PAPER2 if paper == 2 else PAPER3, counts, verify=verify)
    if paper == 2:
        if counts.get(('paper2', 'c21'), {}).get('incomplete'):
            print('C21 counts a scored source comparison even when it kept zero augmentation features.')
        print('Tentative in the outline | molecule generation and trastuzumab–HER2 ranking')
        print('See search-report for the four searches and pretraining-report for pretraining.')
    elif plan.NOISE_REST_STEP in steps:
        print('Noise calculations for folds 1 to 4 after review of fold 0')
        _table(plan.NOISE_REST_STEP, NOISE, counts, verify=verify)
    print('Use audit --jobs to confirm running jobs.' +
          ('' if verify else ' Add --verify to check the saved results.'))
    for problem in problems:
        print(problem)
    return bool(problems)


def run(root, paper, verify=False, *, needs=None):
    current = audit.Snapshot(root)
    try:
        path = current.root / ledger.SETTINGS_NAME
        before = audit._stamp(current.path), audit._stamp(path)
        if current.load().get('kind') != 'papers':
            raise ValueError('Expected a Papers run')
        current.settings()
        if needs is None:
            problems = report(current, paper, verify)
        else:
            from experiments.papers import paper_requirements
            problems = paper_requirements.report(current, paper, needs)
        if audit._stamp(path) != before[1]:
            raise ValueError('Settings changed during the report')
        if audit._stamp(current.path) != before[0]:
            print('The ledger changed during the report. Counts describe the initial snapshot.')
        return 1 if problems else 0
    except (AttributeError, ValueError, OSError, KeyError, TypeError) as exc:
        print(f'Cannot read Paper {paper} results. {exc}', file=sys.stderr)
        return 2
