"""Paper 2 comparisons that combine more than one prediction task.

Settings select the C03 groups and the direction of each transfer. In an
isolated run, include only comparisons with all their requested inputs.
"""
from experiments.papers import c03, outline_comparisons, transfer


def named(key):
    return key == c03.KEY or transfer.is_transfer(key) or outline_comparisons.named(key)


def name(key):
    if not named(key):
        raise ValueError(f'Unknown Paper 2 comparison {key}')
    return ('cross:' if key == c03.KEY else 'opig:') + key


def rows(tasks, settings):
    from experiments.papers import plan

    if settings.get('paper3_smoke') or settings.get('moleculeace_check'):
        return
    present = set(tasks).intersection(plan.PAPER2_DATASETS)
    comparisons = {}
    group = c03.tasks(settings)
    if group:
        comparisons[c03.KEY] = group
    for key in transfer.units(settings):
        comparisons[key] = list(transfer.dependencies(key))
    for key in outline_comparisons.units(settings):
        comparisons[key] = list(outline_comparisons.dependencies(key))
    for key, deps in comparisons.items():
        # Show missing Matbench tasks and transfer-only QM9 properties in the
        # complete plan. Never use another task's folds in their place.
        needed = [ds for ds in deps if ds in plan.PAPER2_DATASETS]
        if not set(needed).issubset(present) or not present:
            continue
        if len(needed) != len(deps) and present != set(plan.PAPER2_DATASETS):
            continue
        label = name(key)
        kind = label.split(':')[0]
        yield label, dict(kind=kind, dataset=key, datasets=needed, papers=[2],
                          mem=plan.OP.mem_class(label), priority=500 if kind == 'opig' else 600,
                          claim=None, stages=[plan.OP._stage('paper2', [key],
                                                            after=[[ds, 'reps'] for ds in needed])])


def check(row, key, settings):
    if outline_comparisons.named(key):
        deps = list(outline_comparisons.dependencies(key))
    else:
        deps = c03.tasks(settings) if key == c03.KEY else list(transfer.dependencies(key))
    if (row['kind'] != name(key).split(':')[0] or row['dataset'] != key or row['papers'] != [2]
            or not deps or row.get('datasets') != deps):
        return 'Comparison needs its own prediction tasks and searches. Review the plan.'
    return None


def hold(root, settings, rows_by_name, row, key):
    if outline_comparisons.named(key):
        why = outline_comparisons.hold(root, settings, key, rows_by_name)
        if why:
            return why
    if transfer.is_transfer(key):
        why = transfer.hold(root, settings, key)
        if why:
            return why
    why = check(row, key, settings)
    if why:
        return why
    if key == c03.KEY:
        return c03.hold(settings, rows_by_name)
    return None


def result_file(root, key):
    if outline_comparisons.named(key):
        return outline_comparisons.result_file(root, key)
    return c03.result_file(root) if key == c03.KEY else transfer.result_file(root, key)


def command(python, root, row_name, row, key, settings, env, verify_only):
    from experiments.papers import ledger

    if name(key) != row_name:
        raise ValueError(f'Expected {name(key)}')
    why = check(row, key, settings)
    if not why and not verify_only:
        current = ledger.PapersLedger(root)
        current.load()
        if current.row(row_name).get('datasets') != row['datasets']:
            raise ValueError(f'Changed dependencies for {row_name}')
        why = hold(root, settings, current.state['rows'], row, key)
    if why:
        raise ValueError(why)
    env.pop('KIRBY_PAPERS_CLEAN_READ', None)
    if key == c03.KEY:
        cmd = c03.command(python, root)
    elif outline_comparisons.named(key):
        cmd = outline_comparisons.command(python, root, settings, key)
    else:
        env['KIRBY_SEARCH_AUG'] = 'none'
        cmd = transfer.command(python, root, key)
    return cmd, env, result_file(root, key).parent


def validate(data, root, key, settings):
    if data.get('result_status') != 'ok' or data.get('skipped'):
        raise ValueError(f'Incomplete comparison {key}')
    if key == c03.KEY:
        return c03.validate(data, root, settings)
    if outline_comparisons.named(key):
        return outline_comparisons.validate(data, root, settings, key)
    return transfer.validate(data, root, settings, key)


def report(current, settings):
    """Count the comparisons outside the original per-task experiment list."""
    from experiments.papers import reaction_comparison

    rows_by_name = current.state['rows']
    outline_comparisons.report(current, settings)
    groups = c03.tasks(settings)
    if groups:
        print(f'C03 | {len(groups)} prediction tasks | '
              f'{c03.hold(settings, rows_by_name) or "C02 results recorded"}')
    else:
        print('C03 | waiting for the groups of prediction tasks and minimum group size')
    units = transfer.units(settings)
    if units:
        print(f'Transfer | {len(units)} selected directions')
    else:
        print('Transfer | waiting for source and target prediction tasks')
    for ds in reaction_comparison.TASKS:
        if ds in rows_by_name:
            step = current.stage_of(rows_by_name[ds], 'paper2')
            if not step or reaction_comparison.KEY not in step['units']:
                print(f'{ds} | reaction comparison needs the B10 results and selected reaction views')
    for label, row in rows_by_name.items():
        if row['kind'] not in ('cross', 'opig') or row.get('papers') != [2]:
            continue
        key = row['dataset']
        step = current.stage_of(row, 'paper2')
        if step and step['units'].get(key, {}).get('status') == 'pending':
            reason = hold(current.root, settings, rows_by_name, row, key)
            if reason and key != c03.KEY:
                print(f'  {label} | {reason}')
