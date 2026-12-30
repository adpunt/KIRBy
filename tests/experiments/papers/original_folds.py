"""Account for each original pruned fold once, independent of later search options."""
from collections import defaultdict

from experiments.papers import (audit, ledger, main_augmentation, pruned_winners,
                                 recover_search_summary as recovery, search_report)

STEP = 'search_pruned'
VERIFIED = 'Verified in the ledger'
RECOVER = 'Verified, awaiting ledger correction'
READY = 'Ready for a first attempt'
RETURNED = 'Ready after returning to pending'
TIMEOUT = 'Time limit reached, retry available'
ACTIVE = 'Running on a confirmed job'
VIEWS = 'Waiting for views'
FAILED = 'Failed, no automatic retry'
RETRY = 'Failed, eligible to retry'
INVALID = 'Check saved results'
MISSING = 'Missing from plan'
UNKNOWN = 'Job status unconfirmed'
HELD = 'Waiting for other requirements'
SKIPPED = 'Skipped'
ORDER = (VERIFIED, RECOVER, ACTIVE, READY, RETURNED, TIMEOUT, RETRY, VIEWS,
         FAILED, HELD, SKIPPED, UNKNOWN, INVALID, MISSING)


def verify(current, task, key):
    """Use the same three checks as search-report for the original search."""
    settings = current.settings(False)
    fold, method = main_augmentation.parse(settings, task, STEP, key)
    if method != 'none':
        raise ValueError(f'Expected an original search for {task} {key}')
    audit.verify_search_scores(settings, task, STEP, key)
    pruned_winners.bound_inputs(current.root, settings, task, fold, method=method)
    pruned_winners.load(current.root, settings, task, fold, method=method, verify=True)


def _recoverable(current, task, keys):
    # Bind the preview to this report's snapshot even if another worker starts.
    try:
        records, expected = recovery._snapshot(current, task)
        if set(keys) != {f'search_f{i}' for i in records}:
            raise ValueError('The list of summary errors changed')
        print(f'Checking saved results for {task}')
        token = recovery.review(current.root, task)
        if not token or token != expected:
            raise ValueError('The attempt or saved files changed during the preview')
    except search_report.ERRORS as exc:
        return str(exc)
    return None


def _state(current, row, step, key, work, job, available):
    state = work['status']
    if state == 'running':
        if job == 'active':
            return ACTIVE, ''
        if job != 'timeout':
            return UNKNOWN, job or 'no matching job'
        if available:
            return TIMEOUT, ''
        if work['attempts'] >= ledger.L_mod.MAX_ATTEMPTS_STALE:
            return HELD, 'time limit reached, attempts exhausted'
    elif state == 'failed':
        if available:
            return RETRY, ''
        if work['attempts'] >= ledger.L_mod.MAX_ATTEMPTS_FAILED and 'reviewed_antibody_retry' not in work:
            return FAILED, ''
    elif state == 'skipped':
        return SKIPPED, ''
    elif state == 'pending' and available:
        return (RETURNED if work['attempts'] else READY), ''
    elif state != 'pending':
        return INVALID, f'unrecognised status {state}'
    reps = current.stage_of(row, 'reps')
    if not reps or reps.get('status') != 'done':
        return VIEWS, ''
    reason = current.step_hold(row, step) or current.unit_hold(row, step, key)
    return HELD, reason or 'check the task and job restrictions'


def tally(current, checked, ready):
    """Read actual worker eligibility. Do not count timeouts from absence in squeue."""
    jobs = {(task, key): status for _, step, task, key, _, status, *_ in checked if step == STEP}
    offered = {(row['dataset'], key) for row, step, key in ready if step['name'] == STEP}
    n = current.settings(False)['n_outer_folds']
    counts = defaultdict(list)
    tasks = 0
    for task, row in current.state['rows'].items():
        if row['kind'] != 'dataset':
            continue
        step = current.stage_of(row, STEP)
        if not step and row.get('cut'):
            continue
        tasks += 1
        units = (step or {}).get('units', {})
        keys = {main_augmentation.key(fold, 'none'): fold for fold in range(n)}
        candidates = {k for k in keys if units.get(k, {}).get('status') == 'failed'
                      and units[k].get('error') == recovery._error(task, k)}
        if candidates:
            problem = _recoverable(current, task, candidates)
        for key, fold in keys.items():
            work = units.get(key)
            why = ''
            if work is None:
                category = MISSING
            elif key in candidates:
                category, why = (INVALID, problem) if problem else (RECOVER, '')
            elif work['status'] == 'ok':
                try:
                    verify(current, task, key)
                    category = VERIFIED
                except search_report.ERRORS as exc:
                    category, why = INVALID, str(exc)
            else:
                category, why = _state(current, row, step, key, work, jobs.get((task, key)),
                                       (task, key) in offered)
                if recovery.winner_failure(current.root, task, key, work):
                    try:
                        recovery.missing_winner(current.root, task, fold, report_work=work)
                    except search_report.ERRORS as exc:
                        category, why = INVALID, str(exc)
                    else:
                        # Keep the actual retry status until the ledger has a verified report.
                        why = ('Scores verified, winner report missing. Before repeating the search, '
                               f'preview recover_search_summary.py --dataset {task} --missing-winner {fold}')
            counts[category].append((task, fold, why))
    return tasks, n, counts


def report(current, checked, ready, *, details=False):
    tasks, n, counts = tally(current, checked, ready)
    total = sum(map(len, counts.values()))
    if total != n * tasks or total == 0:
        raise ValueError(f'Check the planned original folds for {tasks} tasks')
    verified = sum(len(counts[label]) for label in (VERIFIED, RECOVER))
    print(f'Original pruned folds | {tasks} prediction tasks × {n} folds | '
          f'{verified} of {total} verified | {total - verified} outstanding')
    for label in ORDER:
        items = counts[label]
        if not items:
            continue
        print(f'{label} | {len(items)}')
        if not details and label in (VERIFIED, READY):
            continue
        names = defaultdict(list)
        for task, fold, reason in items:
            names[task, reason].append(fold)
        for (task, reason), folds in sorted(names.items()):
            detail = f' | {reason}' if reason else ''
            print(f'  {task} | folds {", ".join(map(str, folds))}{detail}')
    return len(counts[INVALID]) + len(counts[MISSING])
