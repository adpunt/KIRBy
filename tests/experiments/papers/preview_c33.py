"""Check a proposed C33 comparison against a saved run. Never open work or fit models."""
import argparse
import json
from pathlib import Path
import re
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


def _samples(root, task, fold, record):
    """Use a logged size only when the latest attempt describes the verified training inputs."""
    from experiments.orchestrate import runner
    from experiments.papers import search_inputs, worker

    path = runner.log_path(root, task, 'search_pruned', f'search_f{fold}')
    if not path.is_file():
        return None
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f'{task} fold {fold} | check the Pruned log path')
    stamp = audit._stamp(path)
    prefix = search_inputs.PREFIX
    # A training input record can be longer than the score summary.
    saved = worker._latest_summary(path, prefix, limit=1024 * 1024)
    heading = f"{task}: per-fold searches, fold {fold} of {record['n_outer_folds']} "
    size = worker._latest_summary(path, heading)
    if stamp != audit._stamp(path):
        raise ValueError(f'{task} fold {fold} | Pruned log changed during the preview')
    if not saved or not size:
        return None
    match = re.fullmatch(r'\(train ([1-9]\d*), held out ([1-9]\d*), ([1-9]\d*) representations\)',
                         size[len(heading):])
    if (not match or json.loads(saved[len(prefix):]) != record
            or int(match[3]) != len(record['widths'])):
        raise ValueError(f'{task} fold {fold} | check logged counts and Pruned inputs')
    return int(match[1]), int(match[2])


def _budgets(sizes, available):
    from experiments.complexity import c33_budget_overfitting as c33

    fixed = set(c33.FULL_BUDGETS).union(c33.C33_SHIPPED_EXTRA_BUDGETS)
    minimum = min(train for train, _ in sizes)
    extra = c33.interpolation_budgets(minimum, available, fixed, c33.C33_SHIPPED_INTERPOLATION_RATIOS)
    return minimum, fixed.union(extra)


def _requests(sizes, widths, counts, planned):
    """Compare possible C33 settings before committing to a three- or five-fold comparison."""
    present = [size for size in sizes if size is not None]
    totals = {train + test for train, test in present}
    if len(totals) > 1 or (len(present) == 5 and sum(test for _, test in present) not in totals):
        raise ValueError('Check the training and held-out sample counts across folds')

    from experiments.papers.training_views import RULES

    def gap(n):
        missing = [str(i) for i, size in enumerate(sizes[:n]) if size is None]
        if missing:
            return 'missing matching Pruned log for folds ' + ', '.join(missing)
        for view in widths[1:n]:
            if (view.keys() != widths[0].keys()
                    or any(view[k] != widths[0][k] for k in view.keys() - RULES.keys())):
                return 'feature counts vary by fold for a fixed view or the view names differ'

    def requests(n):
        # C33 uses the widths before fitting. A fitted view can change on every fold.
        # If the fixed views suffice, every possible input width gives the same requests.
        if not RULES.keys() & widths[0].keys():
            return _budgets(sizes[:n], sum(widths[0].values())), []
        fixed = sum(w for k, w in widths[0].items() if k not in RULES)
        lower = _budgets(sizes[:n], fixed)
        _, upper = _budgets(sizes[:n], float('inf'))
        return lower, sorted(upper - lower[1])

    reason = gap(planned)
    if reason:
        yield 'C33 requests based on sample counts unavailable | ' + reason
        return
    (minimum, budgets), uncertain = requests(planned)
    totals_by_fold = [sum(w.values()) for w in widths[:planned]]
    if uncertain:
        yield ('C33 requests based on sample counts unavailable | check the original feature count for '
               + ', '.join(f'{b:,}' for b in uncertain))
        return
    lo, hi = min(totals_by_fold), max(totals_by_fold)
    label = ('available features' if not widths[0].keys() & RULES.keys()
             else 'features after fitting views on training samples')
    width = (f'{lo:,}' if lo == hi else f'{lo:,} to {hi:,}') + ' ' + label
    count = sum(counts[:planned])
    larger = sorted(b for b in budgets if b > 2000)
    yield (f'Pruned logs | smallest training set {minimum:,} samples | {width} '
           '| C33 requests above 2,000 features | ' + ', '.join(f'{b:,}' for b in larger))
    saturated = [sum(b >= total for b in larger) for total in totals_by_fold]
    saturation = (str(saturated[0]) if len(set(saturated)) == 1
                  else 'by fold ' + ', '.join(map(str, saturated)))
    yield (f'C33 | {len(budgets)} budgets | {count * len(budgets):,} possible configurations '
           f'including {count * len(larger):,} above 2,000 | '
           f'larger requests at or above available features {saturation}')
    if planned == len(counts):
        return
    reason = gap(len(counts))
    if reason:
        yield 'Five-fold option unavailable | ' + reason
        return
    (other_minimum, all_budgets), uncertain = requests(len(counts))
    if uncertain:
        yield ('Five-fold option unavailable | check the original feature count for '
               + ', '.join(f'{b:,}' for b in uncertain))
        return
    yield (f'If extended to five folds | smallest training set {other_minimum:,} samples '
           f'| {sum(counts) * len(all_budgets):,} possible configurations '
           f'including {sum(counts[planned:]) * len(all_budgets):,} on folds 3 and 4')
    if all_budgets != budgets:
        added = ', '.join(f'{b:,}' for b in sorted(all_budgets - budgets)) or 'none'
        removed = ', '.join(f'{b:,}' for b in sorted(budgets - all_budgets)) or 'none'
        yield (f'Folds 0 to 2 would change | feature requests only with five folds {added} '
               f'| only with three folds {removed}')
    else:
        yield 'Folds 0 to 2 would keep the same feature requests.'


def _timing(entries, count):
    """Compare only original Pruned settings also eligible for C33, paired within each fold."""
    from experiments.papers import budget_results

    data = budget_results.scoring_times(entries, 1000).get('2000', {})
    pairs, timed = data.get('pairs', 0), data.get('timed_pairs', 0)
    times = ('time unavailable' if not timed else
             f"{data['reference_seconds']:,.2f} s to {data['paired_seconds']:,.2f} s")
    return (f'Original Pruned | 1,000 to 2,000 features | {pairs:,} of {count:,} C33 settings scored '
            f'at both budgets | {timed:,} pairs timed | {times} | excludes pruning and shared work')


def _times(entries, counts, planned):
    # These are matched Pruned fits only. No larger-budget runtime is inferred.
    yield _timing([e for e in entries if e['identity']['fold'] < planned], sum(counts[:planned]))
    if planned == 3 and len(counts) == 5:
        more = [e for e in entries if e['identity']['fold'] >= planned]
        yield 'Optional folds 3 and 4 only | ' + _timing(more, sum(counts[planned:]))


def _counts(root, settings, task, row, folds):
    """Count effective configurations for one requested budget across the named folds."""
    from kirby.find_best_hybrid import _expected_config_count
    from experiments import reduction_record
    from experiments.papers import pruned_winners, saved_search

    request = ledger.reduction_request(settings, row)
    sources = verify_reduced._sources(root, settings, [task])
    checked = verify_reduced._check_scores(root, settings, task, request)
    # Report matching Pruned times for the two optional folds separately.
    # The proposed worker still uses exactly the requested folds.
    singles = budget_training._individual(task, request, settings['n_outer_folds'])
    grid = checked['grid']
    counts, sizes, widths, entries = [], [], [], []
    for fold, single in enumerate(singles):
        record = pruned_winners.load(root, settings, task, fold, method='none')['input_record']
        sizes.append(_samples(root, task, fold, record))
        reps = record['widths']
        widths.append(reps)
        options = budget_training._one(grid, task, fold, single)['settings']
        counts.append(_expected_config_count(
            reps, grid['models'], options['internal_evaluators'], options['allocation_methods'],
            options['importance_methods'], grid['budgets'][:1], options['rep_counts']))
        path = pruned_winners._database(settings, task, fold, 'none')
        original = reduction_record.standard_search(path, task, grid, verify_only=True)
        for model in grid['models']:
            settings_at_one_budget = saved_search._order(dict(options, budgets=[1000]), reps, model)
            allowed = {(imp, alloc, ev, n) for alloc, _, imp, ev, n in settings_at_one_budget}
            for score in original.scores:
                if score.model == model and score.budget in (1000, 2000) and score.values in allowed:
                    entries.append(dict(identity=dict(fold=fold, model=model, settings=score.values),
                                        budget=score.budget, time_seconds=score.seconds))
    if sources != verify_reduced._sources(root, settings, [task]):
        raise ValueError('Pruned inputs changed during the preview')
    current = counts[:len(folds)]
    return current, [*_requests(sizes, widths, counts, len(folds)), *_times(entries, counts, len(folds))]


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
    opt = budget_schedule.decisions(settings).get(task)
    if opt is None:
        folds = paper2.comparison_folds(task, 'c33', settings['n_outer_folds'])
        opt = dict(folds=folds, settings_from='training_fold', c33_augmentation=['none'])
    folds = opt['folds']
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
        counts, details = _counts(current.root, settings, task, row, folds)
        lines.append(f'C33 could start | {sum(counts)} configurations per budget across '
                     f'{len(folds)} folds | in fold order ' + ', '.join(map(str, counts)))
        lines.extend(details)
    # A heartbeat on another task must not invalidate a completed check.
    latest = current.load()['rows'][task]
    if (before != audit._stamp(path) or row != latest):
        raise ValueError('Task or settings changed during the preview')
    return lines


def _original_times(root, task):
    """Read completed folds without waiting for eligibility or changing settings."""
    from experiments.papers import budget_folds, plan

    if task not in plan.PAPER2_DATASETS:
        raise ValueError('Expected a Paper 2 prediction task')
    current = _Preview(root)
    path = current.root / ledger.SETTINGS_NAME
    before = audit._stamp(path)
    settings = current.settings()

    def completed():
        state = current.load()
        if state.get('kind') != 'papers':
            raise ValueError('Expected a Papers ledger')
        entry = state['rows'][task]
        step = current.stage_of(entry, 'search_pruned')
        if entry['kind'] != 'dataset' or not step:
            raise ValueError('Missing Pruned searches')
        return {k: u for k, u in step['units'].items() if u['status'] == 'ok'
                and main_augmentation.parse(settings, task, 'search_pruned', k)[1] == 'none'}

    saved = completed()
    line = budget_folds.comparison(current, task)
    if saved != completed() or before != audit._stamp(path):
        raise ValueError('Completed Pruned folds or settings changed during the check')
    return line


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--budget-times', action='store_true',
                        help='Compare saved original Pruned scores and times even on unfinished tasks')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--task', nargs='+', help='One or more prediction tasks')
    group.add_argument('--all', action='store_true', help='Check each existing Paper 2 task separately')
    args = parser.parse_args(argv)
    from experiments.papers import plan
    from slurm_scripts.papers_first_checks import _check_session

    try:
        _check_session(run=args.run, memory='64G')
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.budget_times:
        print('Original Pruned | completed folds only | best inner score across models at 2,000 '
              'against the best smaller budget and against 1,000. Positive gain means better.')
        print('Used features are for the best at 2,000. Seconds compare matching settings at '
              '1,000 and 2,000 across models, excluding pruning and shared work.')
    else:
        print('Preview only | C33 using original views and the Pruned settings of each training fold')
    errors = 0
    waiting = []
    tasks = dict.fromkeys(plan.PAPER2_DATASETS if args.all else args.task)
    for task in tasks:
        try:
            if args.budget_times:
                line = _original_times(args.run, task)
                if line is None:
                    waiting.append(task)
                else:
                    print(line)
                continue
            lines = preview(args.run, task)
            if args.all and any(s.startswith('C33 waiting |') for s in lines):
                waiting.append(task)
                continue
            for line in lines:
                print(line)
        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, sqlite3.Error) as exc:
            check = 'original Pruned budgets' if args.budget_times else 'C33'
            print(f'{task} | Cannot check {check} | {exc}', file=sys.stderr)
            errors += 1
    if args.budget_times:
        print(f'Original Pruned | tasks with results {len(tasks) - len(waiting) - errors} | '
              f'without a completed fold {len(waiting)} | could not verify {errors}')
        if waiting:
            print('Waiting | ' + ', '.join(waiting))
    elif args.all:
        ready = len(tasks) - len(waiting) - errors
        print(f'C33 preview | {len(tasks)} tasks checked individually | {ready} could start '
              f'| {len(waiting)} waiting | {errors} could not be checked')
        if waiting:
            print('Waiting | ' + ', '.join(waiting))
    print('No models fitted, settings changed or work opened. C33 run time unmeasured.')
    return int(errors > 0)


if __name__ == '__main__':
    raise SystemExit(main())
