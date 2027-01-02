"""Read the December Paper 2 settings and preview the installed ledger's own checks."""
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys


RUN = Path('/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7')


def _names(tasks):
    names = sorted(tasks)
    shown = ', '.join(names[:5]) or 'none'
    return shown if len(names) <= 5 else f'{shown} and {len(names) - 5} more'


def _eligible(reader):
    result = defaultdict(set)
    for task, entry in reader.state['rows'].items():
        step = reader.stage_of(entry, 'paper2')
        if step and not reader.step_hold(entry, step):
            for key in reader.runnable_units(entry, step):
                result[key].add(task)
    return result


def progress(root):
    """Count the actual work offered by the saved settings, without opening a paper in memory."""
    from experiments.papers import audit, early_experiments, search_start

    current = audit.Snapshot(root)
    settings = current.settings()
    saved = current.load()
    live = search_start.preview_reader(current, settings)
    individual = early_experiments.chosen(settings, 'paper2')
    c33 = settings.get('c33_before_prediction') or {}
    all_open = settings['open']['paper2']
    opened = 'open' if all_open else 'partly open' if individual or c33 else 'closed'
    tasks = settings.get('early_experiments', {}).get('c01_tasks', {})
    available = _eligible(live)
    counts = defaultdict(Counter)
    totals = Counter()
    for entry in saved['rows'].values():
        step = live.stage_of(entry, 'paper2')
        if step:
            for key, unit in step['units'].items():
                counts[key][unit['status']] += 1
                totals[unit['status']] += 1

    def summary(label, count, ready):
        return (f"{label} | {ready} eligible | {count['running']} marked running | "
                f"{count['ok']} recorded complete | {count['failed']} failed")

    lines = [summary(f'Paper 2 {opened}', totals, sum(map(len, available.values())))]
    for key in ('c01', 'c04', 'c02', 'c33'):
        if key == 'c01' and tasks:
            scope = f'open on {len(tasks)} tasks without a DNN'
        elif key == 'c33' and c33 and not all_open:
            scope = f'open on {len(c33)} tasks'
        elif all_open or key in individual:
            scope = 'open for regression' if key == 'c04' else 'open'
        else:
            scope = 'closed'
        lines.append(summary(f'{key.upper()} {scope}', counts[key], len(available[key])))
    if current.settings() != settings:
        raise ValueError('Paper 2 settings changed. Check again.')
    if current.load() != saved:
        lines.append('Work changed during the check. Counts describe the initial reading.')
    lines.append('Ledger only. Eligibility precedes time and memory checks. Slurm and scores unchecked.')
    return lines


def report(root):
    from experiments.decided_grid import decided_models
    from experiments.papers import audit, early_experiments, main_augmentation, paper_start, plan, search_start

    current = audit.Snapshot(root)
    settings = current.settings()
    saved = current.load()
    # Hold both readings on one saved plan while other workers finish.
    live = search_start.preview_reader(current, settings)
    proposed = paper_start.proposal(live, 'paper2')
    if set(main_augmentation.choices(proposed)) != set(main_augmentation.METHODS):
        raise ValueError('Check the capped and uncapped searches in the December plan.')
    preview = search_start.preview_reader(current, proposed)
    statuses = Counter()
    complete = set()
    for task, entry in saved['rows'].items():
        step = live.stage_of(entry, 'paper2')
        if step:
            statuses.update(unit['status'] for unit in step['units'].values())
        if entry['kind'] == 'dataset' and preview.searches_ready(entry, 'paper2'):
            complete.add(task)

    individual = early_experiments.chosen(settings, 'paper2')
    budgets = settings.get('c33_before_prediction') or {}
    opened = ('open' if settings['open']['paper2'] else
              'partly open' if individual or budgets else 'closed')
    now = _eligible(live)
    possible = _eligible(preview)
    if current.settings() != settings:
        raise ValueError('Paper 2 settings changed during the check. Repeat the preview.')
    changed = current.load() != saved
    no_dnn = {task for task in possible['c01'] | possible['c02'] if 'dnn' not in decided_models(task)}
    single = possible['c01'] & no_dnn
    hybrid = possible['c02']
    if not hybrid <= complete:
        raise ValueError('Check which Pruned methods C02 requires.')
    examples = ('c01', 'c02', 'c04', 'c33')
    named = set(plan.PAPER2_EXPERIMENTS['complexity']) | set(plan.PAPER2_EXPERIMENTS['similarity'])
    others = [f'{key.upper()} {len(possible[key])}' for key in sorted(possible.keys() & named)
              if key not in examples and possible[key]]
    additional = sum(len(names) for key, names in possible.items() if key not in named)
    if additional:
        others.append(f'{additional} other calculations')
    together = len(hybrid & possible['c33'])
    lines = [
        f"Paper 2 {opened} | {statuses['ok']} complete | {statuses['running']} marked running | "
        f"{sum(map(len, now.values()))} eligible now | {statuses['failed']} failed",
        f'Tasks with all required Pruned searches recorded on five folds | {len(complete)} | {_names(complete)}',
        f"Preview by task if open | C01 {len(possible['c01'])} ({len(single)} without DNN) | "
        f"C04 {len(possible['c04'])} | C02 {len(hybrid)} | C33 {len(possible['c33'])}",
        "Also in the preview | " + (", ".join(others) or "none"),
        f'C02 without DNN | {_names(hybrid & no_dnn)}',
        f'C02 with DNN | {_names(hybrid - no_dnn)}',
        f'C33 selected before prediction | {_names(budgets)} | tasks offering C02 and C33 together in preview {together}',
        'Preview only. Counts precede time and memory checks. Scores and Slurm state unchecked.',
    ]
    if changed:
        lines.append('Work changed during the check. Counts describe the initial reading.')
    return lines


def main():
    if sys.argv[1:] not in ([], ['--progress']):
        sys.exit('Paper 2 preview accepts no options. Use --progress alone for saved settings.')
    tests = str(Path.cwd() / 'tests')
    if tests not in sys.path:
        sys.path.insert(0, tests)
    # Keep incidental diagnostics and lists of workers out of the terminal.
    try:
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            lines = progress(RUN) if sys.argv[1:] else report(RUN)
    except (OSError, ImportError, ValueError, KeyError, RuntimeError, TypeError, SystemExit) as exc:
        reason = ' '.join(str(exc).split())[:125]
        sys.exit(f'Paper 2 preview stopped | {type(exc).__name__} | {reason}')
    print(*lines, sep='\n')


if __name__ == '__main__':
    sys.exit(main())
