"""Review a corrected training fit before offering its failed original fold to a worker."""
import argparse
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import antibody_diagnostic as diag, enable_augmentation, full_check, ledger, search_inputs


STEP = 'search_pruned'


def approved(work):
    """Older workers still see a failed search with no automatic attempts left."""
    proof = work.get(diag.REVIEW)
    return (work.get('status') == 'failed'
            and type(work.get('attempts')) is int
            and work['attempts'] == ledger.L_mod.MAX_ATTEMPTS_FAILED
            and isinstance(proof, str) and bool(re.fullmatch(r'[0-9a-f]{64}', proof)))


def hold(root, settings, task, step, key, work):
    """Repeat the identity check at dispatch, including when a job names a fold."""
    if (not approved(work) or step != STEP or task not in diag.TASKS
            or not re.fullmatch(r'search_f[0-4]', key) or settings.get('worker_smoke')
            or settings.get('paper3_smoke')):
        return 'Check the reviewed attempt for this antibody search'
    fold = int(key[-1])
    try:
        inputs, _ = search_inputs._saved(settings, task, 'pruned', fold)
        if not inputs or work[diag.REVIEW] != diag.evidence(root, task, fold, work, inputs):
            return f'Changed failure or search inputs for {task} fold {fold}'
    except (OSError, TypeError, KeyError, ValueError, RecursionError) as exc:
        return f'Check the saved search inputs for {task} fold {fold}. {exc}'
    return None


def _confirmed(root, task, fold, lines):
    """Also check reports from the first version that saved paired fits."""
    from experiments.papers import check_ginkgo as check
    if not lines or not lines[0].startswith(f'Outer fold {fold} | '):
        raise ValueError(f'Unexpected outer fold in the antibody report for {task} fold {fold}')
    details, pruning, expected = check.recorded_failure(root, task, fold)
    model, alloc, imp, budget, ev = details
    which = 'pruning folds' if pruning else 'all inner folds'
    choice = (alloc, int(budget), imp, ev)
    if not lines[0].endswith(f' | {which} | {model} {choice}'):
        raise ValueError(f'Check the previous configuration for {task} fold {fold}')
    inner = None
    complete = False
    previous, current = {}, set()
    for line in lines:
        if line.startswith('  Inner fold '):
            index = int(line.split(' | ')[0].split()[-1])
            if index != (0 if inner is None else inner + 1):
                return False
            inner = index
        elif line.startswith('  Check | previous selection | representation count '):
            _, _, count, message = line.split(' | ', 3)
            reason = check._reason(message, details)
            if not reason or inner is None:
                return False
            failures = previous.setdefault(count.split()[-1], {})
            if inner in failures:
                return False
            failures[inner] = reason
        elif line.startswith('  Check |'):
            return False
        elif ' | highest scoring views | Spearman ' in line:
            count, _, score = line.split(' | ')
            if -1 <= float(score.split()[-1]) <= 1:
                current.add((count.split()[-1], inner))
        elif line.startswith('  Current selection | '):
            total = re.fullmatch(r'  Current selection \| ([1-9]\d*)/\1 fits with finite Spearman', line)
            complete = bool(total)
    return bool(expected and complete and inner is not None and any(
        check.matches(errors, expected, inner + 1)
        and all((count, i) in current for i in errors)
        for count, errors in previous.items()))


def _proofs(root, check):
    if not re.fullmatch(r'check_ginkgo_[A-Za-z0-9_-]+', check):
        raise ValueError('Use the name of a saved antibody check in this run')
    path = root / 'logs' / check / 'check.log'
    full_check._plain(root, path)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError('Expected the original check log')
    results, seen, lines = {}, set(), []
    title = None
    finished = False
    with path.open(errors='replace') as stream:
        for line in stream:
            line = line.rstrip()
            if line.startswith(diag.BEGIN):
                if finished:
                    raise ValueError('Several reports in the same log')
                title = line[len(diag.BEGIN):]
                lines = []
            elif line.startswith('Outer fold '):
                lines = [line]
            elif line.startswith(diag.RECOVERED):
                task, number, proof = line[len(diag.RECOVERED):].split(' | ')
                if (finished or task not in diag.TASKS or diag.TASKS[task] != title
                        or not re.fullmatch('[0-4]', number) or (task, number) in seen):
                    raise ValueError('Unexpected or repeated fit in the antibody report')
                seen.add((task, number))
                if _confirmed(root, task, number, lines):
                    results[task, number] = proof
                else:
                    print(f'{task} fold {number} | earlier error unconfirmed, no retry offered')
            elif line == diag.FINISH:
                finished = True
            elif lines and line.startswith(('  Check |', '  Inner fold ', '  Representation count ',
                                            '  Current selection | ')):
                lines.append(line)
    if not finished:
        raise ValueError('Incomplete antibody check. No retries released.')
    return results


def _proposal(current, check):
    cfg = current.settings()
    if (current.state.get('kind') != 'papers' or current.state.get('root') != str(current.root)
            or cfg.get('worker_smoke') or cfg.get('paper3_smoke')
            or Path(cfg['cache_dir']) != current.root / 'cache'):
        raise ValueError('Use the production Papers run for the saved check')
    selected = []
    for (task, number), proof in sorted(_proofs(current.root, check).items()):
        row = current.row(task)
        step = current.stage_of(row, STEP)
        key = f'search_f{number}'
        work = step['units'][key]
        if work.get(diag.REVIEW) == proof:
            continue
        if diag.REVIEW in work or row.get('cut') or row.get('claim'):
            raise ValueError(f'Check the current claim and earlier review for {task}')
        why = hold(current.root, cfg, task, STEP, key, dict(work, **{diag.REVIEW: proof}))
        if why:
            raise ValueError(why)
        selected.append((task, key, proof))
    return selected, diag.fingerprint([str(current.root), current.state['created'], check, selected])[:20]


def review(root, check, apply=None):
    current = ledger.PapersLedger(Path(root))
    enable_augmentation._paths(current)
    if any(p.is_symlink() or p.exists() and p.stat().st_nlink != 1
           for p in (current.path, current.lock_path, current.events, current.md)):
        raise ValueError('Use private ledger files')
    current.load()
    selected, token = _proposal(current, check)
    if not selected:
        print('No new corrected fits to release from this check. No changes.')
        return None
    for task, key, _ in selected:
        print(f'{task} | original fold {key[-1]} | earlier fit failed, changed fit had finite Spearman')
    if apply is None:
        print(f'Preview only | {len(selected)} reviewed retries | --apply {token}')
        print('Only a new attempt can verify the whole search. No changes or submissions.')
        return token
    if apply != token:
        raise ValueError('Review the current failed folds before releasing them')
    with current.locked():
        if _proposal(current, check) != (selected, token):
            raise ValueError('The reviewed search changed. Repeat the preview.')
        for task, key, proof in selected:
            step = current.stage_of(current.row(task), STEP)
            step['units'][key][diag.REVIEW] = proof
            if step['status'] == 'done_with_failures':
                step.update(status='running', ended=None)
        current.event(what='review_failed_searches', check=check, folds=selected)
    print(f'Approved one retry for each of {len(selected)} failed original folds.')
    print('Pauses, attempts, previous errors and scores retained. No job submitted.')
    return token


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--run', required=True, type=Path)
    args.add_argument('--check', required=True, help='check_ginkgo_... directory name in the run logs')
    args.add_argument('--apply', metavar='REVIEWED_PREVIEW')
    a = args.parse_args(argv)
    try:
        review(a.run, a.check, a.apply)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        args.error(str(exc))


if __name__ == '__main__':
    main()
