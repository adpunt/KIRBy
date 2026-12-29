"""Check a proposed C33 comparison against a saved run. Never open work or fit models."""
import argparse
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import (audit, budget_schedule, budget_training, ledger,
                                main_augmentation, paper2, verify_reduced)


class _Preview(audit.Snapshot):
    def settings(self, reload=True):
        """The worker may reload settings. This preview can only see its private proposal."""
        return super().settings(False)


def _counts(root, settings, task, row, folds):
    """Count effective configurations for one requested budget across the named folds."""
    from kirby.find_best_hybrid import _expected_config_count
    from experiments.papers import pruned_winners

    request = ledger.reduction_request(settings, row)
    sources = verify_reduced._sources(root, settings, [task])
    checked = verify_reduced._check_scores(root, settings, task, request)
    singles = budget_training._individual(task, request, len(folds))
    grid = checked['grid']
    counts = []
    for fold, single in zip(folds, singles):
        widths = pruned_winners.load(root, settings, task, fold, method='none')['input_record']['widths']
        options = single['lists']
        counts.append(_expected_config_count(
            widths, grid['models'], options['internal_evaluators'], options['allocation_methods'],
            options['importance_methods'], grid['budgets'][:1], options['rep_counts']))
    if sources != verify_reduced._sources(root, settings, [task]):
        raise ValueError('Pruned inputs changed during the preview')
    return counts


def preview(root, task):
    """Report the original plan, the checks still needed and no decision."""
    current = _Preview(root)
    path = current.root / ledger.SETTINGS_NAME
    before = audit._stamp(path)
    settings = current.settings()
    state = current.load()
    if state.get('kind') != 'papers':
        raise ValueError('Expected a Papers ledger')
    row = state['rows'][task]
    folds = paper2.comparison_folds(task, 'c33', settings['n_outer_folds'])
    opt = dict(folds=folds, settings_from='training_fold', c33_augmentation=['none'])
    current._settings = budget_schedule.proposal(current, choices={task: opt})
    pruned = current.stage_of(row, 'search_pruned')
    units = pruned['units']
    done = sum(work['status'] == 'ok' for work in units.values())
    paper = current.stage_of(row, 'paper2')
    why = current.step_hold(row, paper) or current.unit_hold(row, paper, 'c33')
    if not why and 'c33' not in current.runnable_units(row, paper, only_unit='c33'):
        why = 'C33 unavailable under current worker rules'
    methods = main_augmentation.methods(settings, task)
    missing = sorted(set(range(settings['n_outer_folds'])) - set(folds))
    lines = [f'{task} | Pruned {done}/{len(units)} recorded | C33 {len(folds)}/5 folds planned',
             'Pruned conditions in saved settings | ' + ', '.join(
                 'original' if m == 'none' else m for m in methods)]
    if missing:
        lines.append('Predictions would wait for a decision on C33 folds ' + ', '.join(map(str, missing)))
    if why:
        lines.append(f'C33 waiting | {why}')
    else:
        counts = _counts(current.root, settings, task, row, folds)
        lines.append(f'C33 could start | {sum(counts)} configurations per budget across '
                     f'{len(folds)} folds | in fold order ' + ', '.join(map(str, counts)))
    # A heartbeat on another task must not invalidate a completed check.
    latest = current.load()['rows'][task]
    if (before != audit._stamp(path) or row != latest):
        raise ValueError('Task or settings changed during the preview')
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--task', nargs='+', required=True, help='One or more prediction tasks')
    args = parser.parse_args(argv)
    print('Preview only | C33 using original views and the Pruned settings of each training fold')
    errors = 0
    for task in dict.fromkeys(args.task):
        try:
            for line in preview(args.run, task):
                print(line)
        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, sqlite3.Error) as exc:
            print(f'{task} | Cannot check C33 | {exc}', file=sys.stderr)
            errors += 1
    print('No models fitted, settings changed or work opened. Run time unmeasured.')
    return int(errors > 0)


if __name__ == '__main__':
    raise SystemExit(main())
