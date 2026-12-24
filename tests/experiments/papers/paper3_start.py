"""Preview or open Paper 3 independently of Paper 2, retaining existing searches."""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.papers import (audit, ledger, plan, preview_extend, pruned_winners,
                                search_inputs, search_start)


def proposal(current):
    settings = current.settings(False)
    state = current.state
    if (current.root.resolve().name == 'run_2026_11_03'
            or state.get('kind') != 'papers' or Path(state['root']).resolve() != current.root.resolve()
            or settings.get('worker_smoke') or settings.get('paper3_smoke')):
        raise ValueError('Expected the production Papers run')
    if settings.get('n_outer_folds') != 5 or settings.get('aug_conditions') != ['none']:
        raise ValueError('Expected five outer folds without augmentation')
    why = ledger.search_settings_hold(settings, 'pruned')
    if why:
        raise ValueError(why)
    if settings.get('experiments_search') not in (None, 'pruned'):
        raise ValueError('The run already selects a different experiment search')
    if settings.get('experiments_search') is None and settings['open'].get('paper2'):
        raise ValueError('Selecting pruned would also release Paper 2')
    if settings['open'].get('search_pruned') is not True:
        raise ValueError('The standard pruned search is closed')
    if search_start.missing_settings(current, settings, ('paper3',)):
        raise ValueError('Preview extend --all before opening Paper 3')
    rows = state['rows']
    if any(current.stage_of(row, plan.LEGACY_FULL_STEP) for row in rows.values()):
        raise ValueError('Leave the November searches in their original run')
    ledger.check_extension_caches(settings)
    expected = {ds: plan.build_row(ds, settings=settings) for ds in plan.PAPER3_DATASETS}
    expected.update(plan.comparison_rows(plan.PAPER3_DATASETS))
    for name, wanted in expected.items():
        row = rows.get(name)
        if not row or any(row.get(k) != wanted.get(k) for k in ('dataset', 'kind', 'datasets')):
            raise ValueError(f'Check {name} with extend --all --dry-run')
        for step in wanted['stages']:
            if step['name'] not in ('reps', 'search_pruned', plan.FULL_CHECK_STEP, 'paper3', plan.NOISE_REST_STEP):
                continue
            actual = current.stage_of(row, step['name'])
            if (not actual or set(actual['units']) != set(step['units'])
                    or actual.get('after') != step.get('after')):
                raise ValueError(f"Check {name} {step['name']} with extend --all --dry-run")
    updated = deepcopy(settings)
    updated['experiments_search'] = 'pruned'
    updated['open']['paper3'] = True
    return updated


def describe(current, proposed):
    """Separate missing original inputs from unfinished work and later settings."""
    current = search_start.preview_reader(current, proposed)
    counts = Counter()
    comparisons = Counter()
    ready = []
    for ds in sorted(plan.PAPER3_DATASETS):
        row = current.row(ds)
        main = current.stage_of(row, 'search_pruned')
        full = current.stage_of(row, plan.FULL_CHECK_STEP)
        comparisons.update(u['status'] for u in full['units'].values())
        hold = current.step_hold(row, main)
        eligible = []
        for i in range(5):
            unit = main['units'][plan.SEARCH_UNIT.format(fold=i)]
            if unit['status'] == 'ok':
                try:
                    pruned_winners.bound_inputs(current.root, proposed, ds, i)
                except (OSError, ValueError, KeyError, TypeError, RecursionError):
                    counts['recorded complete, original inputs unverified'] += 1
                else:
                    counts['recorded complete, inputs matched, scores still to verify'] += 1
            elif unit['status'] == 'running':
                counts['marked running, check Slurm'] += 1
            elif not current.unit_runnable(unit):
                counts['no remaining attempt or skipped'] += 1
            elif search_inputs.resume_hold(proposed, ds, 'pruned', i):
                counts['unverified earlier inputs'] += 1
            elif hold and 'representations' in hold.lower():
                counts['waiting for representations or their cache links'] += 1
            elif hold:
                counts['waiting for another prerequisite'] += 1
            else:
                counts['eligible before memory and wall checks'] += 1
                eligible.append(str(i))
        if eligible:
            ready.append(f"{ds} ({','.join(eligible)})")
    print(f"Paper 3 | {len(plan.PAPER3_DATASETS)} prediction tasks | {sum(counts.values())} pruned folds")
    for reason, n in counts.items():
        print(f'  {n} {reason}')
    print(f"Full comparisons | {comparisons['ok']} of {sum(comparisons.values())} recorded complete")
    if ready:
        print('Eligible pruned folds | ' + ', '.join(ready))
    for name in ('paper3', plan.NOISE_REST_STEP):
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
                available.append((task, len(choices)))
        print(f'{name} | {planned} planned | {finished} recorded complete | {running} marked running '
              f'| {failed} failed | {sum(n for _, n in available)} eligible before memory and time checks')
        for task, count in available:
            print(f'  {task} | {count} eligible')
    print('Counts describe ledger status only. Verify completed scores per prediction task.')
    print('Select pruned and open Paper 3. All other steps and experiment settings stay unchanged.')


def start(root, *, apply=False):
    current = audit.Snapshot(root)
    path = current.root / ledger.SETTINGS_NAME
    if path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError('Expected a separate settings file')
    before = path.read_bytes()
    current.load()
    if not apply and search_start.missing_settings(current, current.settings(), ('paper3',)):
        future, additions = preview_extend.project(current)
        if additions or future.state != current.state:
            print('Showing the plan after extend --all. Review extend --all --dry-run before opening.')
            current.state = future.state
            current._settings = future.settings(False)
    proposed = proposal(current)
    describe(current, proposed)
    if not apply:
        print('Preview only. No changes or submissions.')
        return
    with current.locked(write=False):
        if (path.is_symlink() or path.stat().st_nlink != 1 or path.read_bytes() != before
                or proposal(current) != proposed):
            raise ValueError('Plan or settings changed. Review the preview again.')
        if json.loads(before) == proposed:
            print('Paper 3 already open with pruned searches.')
            return
        with NamedTemporaryFile('w', dir=current.root, delete=False) as tmp:
            try:
                json.dump(proposed, tmp, indent=1, allow_nan=False)
                tmp.write('\n')
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                os.chmod(tmp.name, path.stat().st_mode & 0o777)
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    print('Paper 3 open. Workers can claim eligible units. No jobs submitted.')
