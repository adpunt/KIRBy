"""Preview or open one paper, preserving the other paper and the saved searches."""
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.papers import (audit, ledger, paper2, plan, preview_extend, pruned_winners,
                                search_inputs, search_start)


STEPS = {'paper2': ('paper2',), 'paper3': ('paper3', plan.NOISE_REST_STEP)}


def _tasks(current, paper):
    if paper == 'paper3':
        return plan.PAPER3_DATASETS
    if paper != 'paper2':
        raise ValueError('Select Paper 2 or Paper 3')
    tasks = [key for key, row in current.state['rows'].items() if row['kind'] == 'dataset']
    if not tasks or set(tasks).difference(plan.PAPER2_DATASETS):
        raise ValueError('Check the Paper 2 prediction tasks')
    return tasks


def proposal(current, paper='paper3', *, only=None):
    tasks = _tasks(current, paper)
    settings = current.settings(False)
    state = current.state
    if (current.root.resolve().name == 'run_2026_11_03'
            or state.get('kind') != 'papers' or Path(state['root']).resolve() != current.root.resolve()
            or settings.get('worker_smoke') or settings.get('paper3_smoke')):
        raise ValueError('Expected the production Papers run')
    if settings.get('n_outer_folds') != 5 or settings.get('aug_conditions') != ['none']:
        raise ValueError('Expected five outer folds with the original as the common starting point')
    why = ledger.search_settings_hold(settings, 'pruned')
    if why:
        raise ValueError(why)
    if settings.get('experiments_search') not in (None, 'pruned'):
        raise ValueError('The run already selects a different experiment search')
    if any(type(settings['open'].get(key)) is not bool for key in STEPS):
        raise ValueError('Check the switches for Papers 2 and 3')
    other = 'paper3' if paper == 'paper2' else 'paper2'
    if settings.get('experiments_search') is None and settings['open'][other]:
        raise ValueError(f'Selecting pruned would also release Paper {other[-1]}')
    if settings['open'].get('search_pruned') is not True:
        raise ValueError('The standard pruned search is closed')
    if search_start.missing_settings(current, settings, (paper,)):
        raise ValueError(f'Preview extend --all before opening Paper {paper[-1]}')
    rows = state['rows']
    if any(current.stage_of(row, plan.LEGACY_FULL_STEP) for row in rows.values()):
        raise ValueError('Leave the November searches in their original run')
    ledger.check_extension_caches(settings)
    expected = {ds: plan.build_row(ds, settings=settings) for ds in tasks}
    if paper == 'paper3':
        expected.update(plan.comparison_rows(tasks))
    else:
        from experiments.papers import paper2_comparisons
        expected.update(paper2_comparisons.rows(tasks, settings))
    if any(key not in expected and any(s['name'] in STEPS[paper] and s['units']
                                       for s in row['stages']) for key, row in rows.items()):
        raise ValueError(f'Unexpected Paper {paper[-1]} work. Review extend --all --dry-run')
    from experiments.papers import early_experiments
    absent = (early_experiments.unplanned_cliffs(current, settings, expected)
              if only and paper == 'paper3' else {})
    required = ('reps', 'search_pruned', plan.FULL_CHECK_STEP, *STEPS[paper])
    for name, wanted in expected.items():
        row = rows.get(name)
        if not row or any(row.get(k) != wanted.get(k) for k in ('dataset', 'kind', 'datasets')):
            raise ValueError(f'Check {name} with extend --all --dry-run')
        for step in wanted['stages']:
            if step['name'] not in required:
                continue
            actual = current.stage_of(row, step['name'])
            keys = set(step['units'])
            if step['name'] == 'paper3' and name in absent:
                keys -= absent[name]
            if (not actual or set(actual['units']) != keys
                    or actual.get('after') != step.get('after')):
                raise ValueError(f"Check {name} {step['name']} with extend --all --dry-run")
    updated = early_experiments.update(settings, paper, only, expected)
    updated['experiments_search'] = 'pruned'
    return updated


def _paper2_choices(current, settings):
    """Count the first Paper 2 requirement independently of unfinished searches."""
    from experiments.papers.augmentation import views_for, writer_gaps

    counts = Counter()
    c21_scopes = set()
    missing_donors = []
    augmented = 0
    without = 0
    for task in _tasks(current, 'paper2'):
        row = current.row(task)
        step = current.stage_of(row, 'paper2')
        if 'c21' in step['units']:
            other_views_only = not views_for(task).get('augmentation')
            c21_scopes.add(other_views_only)
            if step['units']['c21']['status'] == 'pending':
                if other_views_only:
                    missing_donors.append(task)
                else:
                    augmented += 1
        for key, work in step['units'].items():
            if work['status'] != 'pending':
                continue
            why = paper2.hold(settings, row, step, key)
            if plan.META_UNIT_RE.fullmatch(key):
                why = why or ledger.meta_learner_hold(settings, task)
                key = 'meta_learner'
            if not why:
                without += 1
                continue
            reason = why.replace(f'paper2.c21_admission.{task}', 'paper2.c21_admission')
            reason = reason.replace(f'paper2.c21_comparison.{task}', 'paper2.c21_comparison')
            counts[key, reason.removesuffix(' on ' + task).removesuffix(' for ' + task)] += 1
    print(f'Paper 2 | {without} pending with no further Paper 2 settings required | '
          f'{sum(counts.values())} waiting for a choice or earlier experiment')
    if counts:
        print('First unmet Paper 2 requirement for each pending calculation')
    for (key, why), count in sorted(counts.items()):
        print(f'  {key} | {count} pending | {why}')
    if augmented or missing_donors:
        print(f'C21 pending | {augmented} tasks with engineered augmentation features | '
              f'{len(missing_donors)} without')
        if missing_donors:
            print('  No engineered augmentation features registered | ' + ', '.join(sorted(missing_donors)))
    for other_views_only in sorted(c21_scopes):
        gaps = writer_gaps(other_views_only=other_views_only)
        if gaps:
            print(f'Incomplete | C21 | current writer | {gaps}')
    print('See eligibility below for the searches and other requirements of each task.')


def _first(current, paper, selected):
    """Only the selected work, with the same holds the queue checks."""
    print(f'Paper {paper[-1]} | only these experiments will be open | {", ".join(selected)}')
    print('Experiment | planned | complete | running | failed | skipped | pending | eligible before memory and time checks')
    for key in selected:
        totals, ready, waits = Counter(), 0, Counter()
        for row in current.state['rows'].values():
            step = current.stage_of(row, paper)
            if not step or key not in step['units']:
                continue
            status = step['units'][key]['status']
            totals[status] += 1
            if status in ('ok', 'running', 'skipped'):
                continue
            why = current.step_hold(row, step)
            if not why and current.runnable_units(row, step, only_unit=key):
                ready += 1
            else:
                waits[why or current.unit_hold_reason(row, step, key) or 'waiting for inputs'] += 1
        print(f"{key} | {sum(totals.values())} | {totals['ok']} | {totals['running']} | "
              f"{totals['failed']} | {totals['skipped']} | {totals['pending']} | {ready}")
        for reason, count in waits.most_common(3):
            print(f'  {count} | {reason}')


def _noise_conditions(current):
    """Report incompatible label rules even before the searches finish."""
    from experiments.papers import n43_search

    held = {}
    model_settings, tasks = Counter(), set()
    for task, row in current.state['rows'].items():
        why = n43_search.prepare(current, row)
        if why:
            print(f'Waiting | {why}')
        for name in STEPS['paper3']:
            step = current.stage_of(row, name)
            if not step:
                continue
            for key, work in step['units'].items():
                if work['status'] not in ('pending', 'failed'):
                    continue
                if key.startswith('n43__') and plan.dataset_info(task)[1] == 'regression':
                    model_settings[name] += 1
                    tasks.add(task)
                reason = plan.noise_condition_hold(task, key)
                if reason:
                    held.setdefault(reason, Counter())[name] += 1
    for reason, counts in sorted(held.items()):
        print(f"Waiting | {reason} | {counts['paper3']} on fold 0 | "
              f"{counts[plan.NOISE_REST_STEP]} for folds 1–4")
    if model_settings:
        print(f"Review before opening N43 | {len(tasks)} regression tasks | "
              f"{model_settings['paper3']} on fold 0 | "
              f"{model_settings[plan.NOISE_REST_STEP]} for folds 1–4")
        print('  Two comparisons can tune model settings on the original and damaged training labels '
              'even when the worker disables tuning. Check both against the fixed model settings.')


def missing_methods(current, proposed, paper):
    """Keep an older plan readable while protecting new production predictions."""
    from experiments.papers import early_experiments, main_augmentation as aug
    if early_experiments.chosen(proposed, paper):
        return None
    missing = [method for method in aug.METHODS if method not in aug.choices(proposed)]
    if not missing:
        return None
    count = sum(bool(aug.donors(task)) for task in _tasks(current, paper))
    if count:
        return (f'Paper {paper[-1]} needs {" and ".join(missing)} Pruned searches '
                f'on {count} prediction tasks with donors. Review enable_augmentation.py '
                '--methods capped uncapped before opening the whole paper. '
                'Independent experiments can still open separately with --only.')
    return None


def describe(current, proposed, paper='paper3'):
    """Separate missing original inputs from unfinished work and later settings."""
    current = search_start.preview_reader(current, proposed)
    from experiments.papers import early_experiments, main_augmentation as aug
    selected = early_experiments.chosen(proposed, paper)
    if selected:
        return _first(current, paper, selected)
    counts = Counter()
    comparisons = Counter()
    ready = []
    tasks = _tasks(current, paper)
    for ds in sorted(tasks):
        row = current.row(ds)
        main = current.stage_of(row, 'search_pruned')
        full = current.stage_of(row, plan.FULL_CHECK_STEP)
        comparisons.update(u['status'] for u in full['units'].values())
        hold = current.step_hold(row, main)
        eligible = []
        for key in aug.keys(proposed, ds, range(5)):
            i, method = aug.parse(proposed, ds, 'search_pruned', key)
            unit = main['units'][key]
            if unit['status'] == 'ok':
                try:
                    pruned_winners.bound_inputs(current.root, proposed, ds, i, method=method)
                except (OSError, ValueError, KeyError, TypeError, RecursionError):
                    counts['recorded complete, original inputs unverified'] += 1
                else:
                    counts['recorded complete, inputs matched, scores still to verify'] += 1
            elif unit['status'] == 'running':
                counts['marked running, check Slurm'] += 1
            elif not current.unit_runnable(unit):
                counts['no remaining attempt or skipped'] += 1
            elif search_inputs.resume_hold(proposed, ds, 'pruned', i, method=method):
                counts['unverified earlier inputs'] += 1
            elif hold and 'representations' in hold.lower():
                counts['waiting for representations or their cache links'] += 1
            elif hold:
                counts['waiting for another prerequisite'] += 1
            else:
                counts['eligible before memory and wall checks'] += 1
                eligible.append(str(i) if method == 'none' else f'{i} {method}')
        if eligible:
            ready.append(f"{ds} ({','.join(eligible)})")
    label = 'pruned folds' if not aug.choices(proposed) else 'pruned searches across ' + str(5 * len(tasks)) + ' folds'
    print(f"Paper {paper[-1]} | {len(tasks)} prediction tasks | {sum(counts.values())} {label}")
    for reason, n in counts.items():
        print(f'  {n} {reason}')
    print(f"Full comparisons | {comparisons['ok']} of {sum(comparisons.values())} recorded complete")
    from experiments.papers import full_winners
    print(full_winners.prediction_source(proposed))
    if ready:
        title = 'Eligible pruned searches by fold' if aug.choices(proposed) else 'Eligible pruned folds'
        print(title + ' | ' + ', '.join(ready))
    if paper == 'paper2':
        _paper2_choices(current, proposed)
        from experiments.papers import paper2_comparisons
        paper2_comparisons.report(current, proposed)
    else:
        _noise_conditions(current)
    for name in STEPS[paper]:
        planned = finished = running = failed = 0
        available = []
        for task, row in current.state['rows'].items():
            step = current.stage_of(row, name)
            if not step:
                continue
            work = step['units']
            totals = Counter(u['status'] for u in work.values())
            planned += len(work)
            finished += totals['ok']
            running += totals['running']
            failed += totals['failed']
            if current.step_hold(row, step):
                continue
            choices = current.runnable_units(row, step)
            if choices:
                available.append((task, choices))
        print(f'{name} | {planned} planned | {finished} recorded complete | {running} marked running '
              f'| {failed} failed | {sum(len(keys) for _, keys in available)} eligible before memory and time checks')
        for task, keys in available:
            details = ' | ' + ', '.join(keys) if paper == 'paper2' else ''
            print(f'  {task} | {len(keys)} eligible{details}')
    print('Counts describe ledger status only. Verify completed scores per prediction task.')
    missing = missing_methods(current, proposed, paper)
    if missing:
        print(missing)
    elif full_winners.enabled(proposed):
        print(f'Paper {paper[-1]} would keep the earlier Full winners. Check the prediction source before applying.')
    else:
        print(f'Select pruned and open Paper {paper[-1]}. All other steps and experiment settings stay unchanged.')


def start(root, *, apply=False, paper='paper3', only=None, moleculeace=None):
    current = audit.Snapshot(root)
    path = current.root / ledger.SETTINGS_NAME
    if path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError('Expected a separate settings file')
    before = path.read_bytes()
    current.load()
    if not apply and search_start.missing_settings(current, current.settings(), (paper,)):
        future, additions = preview_extend.project(current)
        if additions or future.state != current.state:
            print('Showing the plan after extend --all. Review extend --all --dry-run before opening.')
            current.state = future.state
            current._settings = future.settings(False)
    proposed = proposal(current, paper, only=only)
    if moleculeace is not None:
        from experiments.papers import moleculeace_check
        if paper != 'paper3' or not only or moleculeace_check.UNIT not in only:
            raise ValueError('Use --moleculeace-check with --only opig_moleculeace_cliff_check')
        inputs = moleculeace_check.checked_inputs(current, moleculeace)
        print('MoleculeACE | 30 files checked. Only the inputs will be copied if missing.')
        print('The counts below describe the files currently in the production run, before any copy.')
    describe(current, proposed, paper)
    if not apply:
        print('Preview only. No changes or submissions.')
        return
    with current.locked(write=False):
        if (path.is_symlink() or path.stat().st_nlink != 1 or path.read_bytes() != before
                or proposal(current, paper, only=only) != proposed):
            raise ValueError('Plan or settings changed. Review the preview again.')
        missing = missing_methods(current, proposed, paper)
        if missing and json.loads(before) != proposed:
            raise ValueError(missing)
        if moleculeace is not None:
            moleculeace_check.copy_inputs(current, *inputs)
            print('MoleculeACE | verified 30 private input files for production')
        if json.loads(before) == proposed:
            print(f'Paper {paper[-1]} already open with the selected searches.' if not only
                  else 'The selected experiments were already open. No changes.')
            return
        store_settings(path, proposed, before)
    if only:
        print(f'Paper {paper[-1]} | opened the selected experiments only. No jobs submitted.')
    else:
        print(f'Paper {paper[-1]} open. Jobs can take eligible work. No jobs submitted.')


def store_settings(path, proposed, before):
    """Replace the settings once under the ledger lock after checking the saved copy."""
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        try:
            json.dump(proposed, tmp, indent=1, allow_nan=False)
            tmp.write('\n')
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.chmod(tmp.name, path.stat().st_mode & 0o777)
            if path.is_symlink() or path.stat().st_nlink != 1 or path.read_bytes() != before:
                raise ValueError('The settings changed during the update. Review the preview again.')
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
