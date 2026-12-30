"""Review a corrected training fit before offering its failed fold to a worker."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import antibody_diagnostic as diag, enable_augmentation, full_check, ledger, search_inputs


STEP = 'search_pruned'


def _digest(proof):
    for prefix in (diag.CONSTANT_VERSION, diag.ALLOCATION_VERSION, diag.GROUP_VERSION):
        if proof.startswith(prefix):
            return proof[len(prefix):]
    return proof


def approved(work):
    """Older workers still see a failed search with no automatic attempts left."""
    proof = work.get(diag.REVIEW)
    return (work.get('status') == 'failed'
            and type(work.get('attempts')) is int
            and work['attempts'] == ledger.L_mod.MAX_ATTEMPTS_FAILED
            and isinstance(proof, str)
            and bool(re.fullmatch(r'[0-9a-f]{64}', _digest(proof))))


def hold(root, settings, task, step, key, work):
    """Repeat the identity check at dispatch, including when a job names a fold."""
    if approved(work) and work[diag.REVIEW].startswith(diag.GROUP_VERSION):
        from experiments.papers import augmentation_groups
        return augmentation_groups.hold(root, settings, task, step, key, work)
    if (not approved(work) or step != STEP or task not in diag.CHECKS
            or (task == diag.ANG2 and not work[diag.REVIEW].startswith(diag.CONSTANT_VERSION))
            or not re.fullmatch(r'search_f[0-4]', key) or settings.get('worker_smoke')
            or settings.get('paper3_smoke')):
        return 'Check the reviewed attempt for this antibody search'
    fold = int(key[-1])
    try:
        inputs, _ = search_inputs._saved(settings, task, 'pruned', fold)
        if work[diag.REVIEW].startswith(diag.ALLOCATION_VERSION) and task != 'ginkgo_acsins':
            return 'Internal GP checks belong to Ginkgo AC-SINS'
        digest = _digest(work[diag.REVIEW])
        if not inputs or digest != diag.evidence(root, task, fold, work, inputs):
            return f'Changed failure or search inputs for {task} fold {fold}'
    except (OSError, TypeError, KeyError, ValueError, RecursionError) as exc:
        return f'Check the saved search inputs for {task} fold {fold}. {exc}'
    return None


def _confirmed_constants(task, fold, details, lines, required, *, alternative=False, exhausted=False):
    """Require one recorded observation for each requested count and inner fold."""
    outer = re.match(r'Outer fold \d+ \| checked (\d+) training samples \| ', lines[0])
    if not outer:
        return False
    model, method, importance, budget, evaluator = details
    config = f'{model}/{method}/{importance}/b={budget}/ev={evaluator}'
    namespace = f'{task}__ocv5f{fold}s42'
    inner = -1
    observed, undefined = set(), set()
    for line in lines[1:-1]:
        header = re.fullmatch(r'  Inner fold (\d+) \| (\d+) training samples \| '
                              r'(\d+) validation samples \| (\d+) distinct validation labels', line)
        if header:
            i, train, samples, labels = map(int, header.groups())
            if (i != inner + 1 or i not in {j for _, j in required} or train < 1
                    or train + samples != int(outer[1]) or not 2 <= labels <= samples):
                return False
            inner = i
            continue
        if inner < 0:
            return False
        fit = re.fullmatch(r'  Representation count (\d+|all) \| same views \| Spearman (\S+)', line)
        if fit:
            count, value = fit.groups()
            try:
                if not -1 <= float(value) <= 1:
                    return False
            except ValueError:
                return False
        elif line.startswith(diag.UNDEFINED):
            count, _, message = line[len(diag.UNDEFINED):].partition(' | ')
            expected = (f'No finite score for {config} | {namespace} inner fold {inner} | '
                        f'representation count {count} | spearman | '
                        f'{labels} distinct finite labels ({samples} of {samples} finite), '
                        f'1 distinct finite predictions ({samples} of {samples} finite)')
            if message != expected and not message.startswith(expected + ', '):
                return False
            undefined.add((count, inner))
        else:
            return False
        pair = (count, inner)
        if pair not in required or pair in observed:
            return False
        observed.add(pair)
    excluded = {count for count, _ in undefined}
    extra = f' | {len(undefined)} with constant predictions' if undefined else ''
    complete = {count for count, _ in required} - excluded
    return (observed == required and (alternative or bool(excluded)) and bool(complete) != exhausted
            and lines[-1] == (f'  Current selection | {len(required)-len(undefined)}/{len(required)} '
                              f'fits with finite Spearman{extra}'))


def _gp_observations(lines, names, n):
    """Match the recorded predictions to each named view on the internal validation samples."""
    if not lines or not lines[-1].startswith(diag.GP_CHECKS):
        return None
    try:
        checks = json.loads(lines[-1][len(diag.GP_CHECKS):])
    except ValueError:
        return None
    if not isinstance(checks, dict) or not checks or not set(checks).issubset(map(str, range(n))):
        return None
    observations = []
    for i, info in checks.items():
        if (not isinstance(info, dict) or info.get('views') != sorted(names)
                or any(type(info.get(k)) is not int for k in
                       ('training', 'samples', 'distinct_labels', 'distinct_predictions'))
                or not 2 <= info['distinct_labels'] <= info['samples']
                or info['training'] < 1 or info['distinct_predictions'] != 1):
            return None
        observations.extend(names)
        observations.append(f"  Allocation check | Inner fold {i} | {len(names)} views | "
                            f"{info['training']} training samples | {info['samples']} validation samples | "
                            f"{len(names)} constant predictions | 0 finite Spearman | 0 other failures")
        if not any(line.startswith(f"  Inner fold {i} | {info['training'] + info['samples']} training samples | ")
                   for line in lines):
            return None
    actual = []
    for line in lines:
        if line.startswith('  Internal GP |'):
            parts = line.split(' | ')
            if len(parts) < 3 or parts[2] != 'constant predictions':
                return None
            actual.append(parts[1])
        elif line.startswith('  Allocation check |'):
            actual.append(line)
    return checks if actual == observations else None


def _confirmed_allocation(task, fold, details, lines, saved, logged, expected, required, n):
    """The original refusal and an alternative must use the same model, budget and folds."""
    from experiments.papers import check_ginkgo as check
    names = saved['view_order']
    observed = _gp_observations(lines, names, n)
    if task != check.TASK or not observed:
        return False
    lines = [line for line in lines[:-1] if not line.startswith(('  Internal GP |', '  Allocation check |'))]
    if expected == 'score':
        return _confirmed_constants(task, fold, details, lines, required)
    if (details[-1] != 'gp' or expected not in {f'allocation:{c or len(names)}' for c in logged[-1]}
            or len(observed) != n):
        return False
    # The old failure identified a count but omitted the selected views. The
    # new check must reproduce all matching counts on both pruning folds.
    outer = re.match(r'Outer fold [0-4] \| checked (\d+) training samples \| ', lines[0])
    if not outer:
        return False
    pos = 1
    for i in range(n):
        header = re.fullmatch(r'  Inner fold (\d+) \| (\d+) training samples \| '
                              r'(\d+) validation samples \| (\d+) distinct validation labels',
                              lines[pos] if pos < len(lines) else '')
        if not header:
            return False
        inner, train, samples, labels = map(int, header.groups())
        if (inner != i or train != observed[str(i)]['training'] + observed[str(i)]['samples']
                or train + samples != int(outer[1]) or not 2 <= labels <= samples):
            return False
        pos += 1
        for count in logged[-1]:
            if (pos >= len(lines) or lines[pos] !=
                    f'{diag.REFUSED}{count or "all"} | {json.dumps(sorted(names[:count]))}'):
                return False
            pos += 1
    if lines[pos:pos+1] != [f'  Current selection | {len(required)}/{len(required)} allocations undefined']:
        return False
    starts = [j for j, line in enumerate(lines) if line.startswith(diag.ALTERNATIVE)]
    choices = check._alternative_choices(saved, logged)
    if not starts or starts[0] != pos + 1 or len(starts) > len(choices):
        return False
    for j, start in enumerate(starts):
        stop = starts[j+1] if j+1 < len(starts) else len(lines)
        ev = choices[j]
        if (lines[start] != diag.ALTERNATIVE + ev
                or not _confirmed_constants(task, fold, (*details[:-1], ev),
                                            [lines[0], *lines[start+1:stop]], required,
                                            alternative=True, exhausted=stop < len(lines))):
            return False
    return True


def _confirmed(root, task, fold, lines, saved, *, constants=False, allocation=False):
    """Also check reports from the first version that saved paired fits."""
    from experiments.papers import check_ginkgo as check
    if not lines or not lines[0].startswith(f'Outer fold {fold} | '):
        raise ValueError(f'Unexpected outer fold in the antibody report for {task} fold {fold}')
    details, pruning, expected = check.recorded_failure(root, task, fold, saved)
    if not saved or saved.get('metric') != 'spearman':
        return False
    model, choice, counts = check._configuration(details, saved['general'], saved['view_order'])
    which = 'pruning folds' if pruning else 'all inner folds'
    if not lines[0].endswith(f' | {which} | {model} {choice}'):
        raise ValueError(f'Check the previous configuration for {task} fold {fold}')
    # Derive the required fits from the original search. The total in a log
    # can agree with a partial report and still miss most of the comparison.
    n = check.inner_count(saved, pruning)
    required = {(str(count or 'all'), i) for i in range(n) for count in counts}
    if allocation:
        return pruning and _confirmed_allocation(
            task, fold, details, lines, saved, (model, choice, counts), expected, required, n)
    if any(line.startswith((diag.GP_CHECKS, diag.REFUSED, diag.ALTERNATIVE, '  Allocation check |',
                            '  Internal GP |')) for line in lines):
        return False
    if constants:
        return expected == 'score' and _confirmed_constants(task, fold, details, lines, required)
    total = len(required)
    if not expected or not total or lines[-1] != (
            f'  Current selection | {total}/{total} fits with finite Spearman'):
        return False
    inner = -1
    failures, previous, current = {}, set(), set()
    for line in lines[1:-1]:
        if line.startswith('  Inner fold '):
            inner += 1
            if inner >= n or not line.startswith(f'  Inner fold {inner} | '):
                return False
            continue
        error = re.fullmatch(r'  Check \| previous selection \| representation count (\w+) \| (.+)', line)
        if error:
            count, message = error.groups()
            reason = check._reason(message, details)
            if not reason:
                return False
            failures.setdefault(count, {})[inner] = reason
            selection = 'previous selection'
        else:
            if re.fullmatch(r'  Representation count \w+ \| only the earlier selection failed on inner fold .*', line):
                continue
            result = re.fullmatch(r'  Representation count (\w+) \| ([^|]+) \| Spearman (\S+)', line)
            if not result:
                return False
            count, selection, value = result.groups()
            try:
                if not -1 <= float(value) <= 1:
                    return False
            except ValueError:
                return False
        pair = (count, inner)
        if pair not in required or pair in current:
            return False
        if selection == 'previous selection':
            if pair in previous:
                return False
            previous.add(pair)
        elif selection == ('highest scoring views' if pair in previous else 'same views'):
            current.add(pair)
        else:
            return False
    return current == required and any(
        check.matches(errors, expected, n, count) for count, errors in failures.items())


def _proofs(root, check, settings=None):
    if settings is None:
        settings = ledger.read_settings(root)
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
            elif line.startswith((diag.RECOVERED, diag.CONSTANTS, diag.ALLOCATIONS)):
                allocation = line.startswith(diag.ALLOCATIONS)
                constants = line.startswith(diag.CONSTANTS)
                marker = diag.ALLOCATIONS if allocation else diag.CONSTANTS if constants else diag.RECOVERED
                task, number, proof = line[len(marker):].split(' | ')
                if (proof.startswith(diag.CONSTANT_VERSION) != constants
                        or proof.startswith(diag.ALLOCATION_VERSION) != allocation):
                    raise ValueError('The antibody review does not match this kind of failure')
                if (finished or task not in diag.CHECKS or diag.CHECKS[task] != title
                        or (task == diag.ANG2 and not constants)
                        or not re.fullmatch('[0-4]', number) or (task, number) in seen):
                    raise ValueError('Unexpected or repeated fit in the antibody report')
                seen.add((task, number))
                saved, _ = search_inputs._saved(settings, task, 'pruned', int(number))
                if _confirmed(root, task, number, lines, saved, constants=constants, allocation=allocation):
                    results[task, number] = proof
                else:
                    print(f'{task} fold {number} | earlier error unconfirmed, no retry offered')
            elif line == diag.FINISH:
                finished = True
            elif lines and line.startswith(('  Check |', '  Inner fold ', '  Representation count ',
                                            '  Current selection | ', '  Undefined Spearman |',
                                            '  Internal GP |', '  Allocation check |', diag.GP_CHECKS,
                                            diag.REFUSED, diag.ALTERNATIVE)):
                lines.append(line)
    if not finished:
        raise ValueError('Incomplete antibody check. No retries released.')
    return results


def _eligible(current, check):
    cfg = current.settings()
    if (current.state.get('kind') != 'papers' or current.state.get('root') != str(current.root)
            or cfg.get('worker_smoke') or cfg.get('paper3_smoke')
            or Path(cfg['cache_dir']) != current.root / 'cache'):
        raise ValueError('Use the production Papers run for the saved check')
    selected = []
    for (task, number), proof in sorted(_proofs(current.root, check, cfg).items()):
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
    return selected


def _latest(root, selected):
    """A later partial check of the same task must never revive an earlier success."""
    logs = root / 'logs'
    if logs.is_symlink():
        raise ValueError('Use the original run logs')
    sources = {task: logs / folder / 'check.log' for (task, _), (folder, _) in selected.items()}
    if not sources:
        return
    times = {task: path.stat().st_mtime_ns for task, path in sources.items()}
    for path in logs.glob('check_ginkgo_*/check.log'):
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError('Check the original antibody logs for this run')
        modified = path.stat().st_mtime_ns
        affected = {task for task, original in sources.items()
                    if original != path and modified >= times[task]}
        if not affected:
            continue
        with path.open(errors='replace') as stream:
            titles = {line[len(diag.BEGIN):].rstrip() for line in stream
                      if line.startswith(diag.BEGIN)}
        if not titles or any(diag.CHECKS[task] in titles for task in affected):
            raise ValueError(f'Check the latest antibody report in {path.parent.name} before using earlier fits')


def _validate_run(current):
    enable_augmentation._paths(current)
    if any(p.is_symlink() or p.exists() and p.stat().st_nlink != 1
           for p in (current.path, current.lock_path, current.events, current.md)):
        raise ValueError('Use private ledger files')


def proposals(current, checks):
    """Match each reviewed failure to its own log and preserve the original attempt."""
    _validate_run(current)
    selected = {}
    if not checks:
        raise ValueError('Supply the name of a diagnostic log')
    if len(checks) != len(set(checks)):
        raise ValueError('Use each diagnostic log once')
    for check in checks:
        folds = _eligible(current, check)
        for task, key, proof in folds:
            if (task, key) in selected:
                raise ValueError(f'Two reports cover {task} {key}. Use one check for each fold.')
            if any(task == seen and check != origin for (seen, _), (origin, _) in selected.items()):
                raise ValueError(f'Use one complete report for {task}')
            selected[task, key] = (check, proof)
    _latest(current.root, selected)
    return selected


def _proposal(current, check):
    """Bind the preview to every diagnostic log and every eligible fold in the request."""
    checks = [check] if isinstance(check, str) else list(check)
    matched = proposals(current, checks)
    selected = [(task, key, proof) for (task, key), (_, proof) in sorted(matched.items())]
    reports = []
    for folder in sorted(checks):
        path = current.root / 'logs' / folder / 'check.log'
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for part in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(part)
        reports.append((folder, digest.hexdigest()))
    evidence = [str(current.root), current.state['created'], reports, selected]
    return selected, diag.fingerprint(evidence)[:20]


@contextmanager
def _checked_workers(current):
    """Check Slurm outside the ledger lock. Keep the installed code through the write."""
    from experiments.papers import job_status
    from slurm_scripts import papers_install, papers_tonight, queue_ledgers

    repo = Path(__file__).resolve().parents[3]
    lock = papers_install.protect_worker(repo)
    try:
        revision = papers_install.head(repo)
        papers_install.verify(repo, current.root, revision)
        jobs = queue_ledgers.my_jobs(strict=True)
        checked = list(job_status._checked_claims(current.state))
        papers_tonight.check_workers(current.root, repo, checked, jobs)
        if papers_install.head(repo) != revision:
            raise ValueError('The installed worker changed. Check the failed searches again.')
        yield
    finally:
        if lock is not None:
            lock.close()


def review(root, check, apply=None):
    current = ledger.PapersLedger(Path(root))
    _validate_run(current)
    current.load()
    selected, token = _proposal(current, check)
    if not selected:
        print('No new corrected fits to release from this check. No changes.')
        return None
    for task, key, proof in selected:
        reason = ('internal GP gave constant predictions, another configuration had finite Spearman'
                  if proof.startswith(diag.ALLOCATION_VERSION)
                  else 'constant predictions confirmed, other configurations had finite Spearman'
                  if proof.startswith(diag.CONSTANT_VERSION)
                  else 'earlier fit failed, changed fit had finite Spearman')
        print(f'{task} | original fold {key[-1]} | {reason}')
    if apply is None:
        label = 'retry' if len(selected) == 1 else 'retries'
        print(f'Preview only | {len(selected)} reviewed {label} | --apply {token}')
        print('Only a new attempt can verify the whole search. No changes or submissions.')
        return token
    if apply != token:
        raise ValueError('Review the current failed folds before releasing them')
    with _checked_workers(current), current.locked():
        _validate_run(current)
        if _proposal(current, check) != (selected, token):
            raise ValueError('The reviewed search changed. Repeat the preview.')
        for task, key, proof in selected:
            step = current.stage_of(current.row(task), STEP)
            step['units'][key][diag.REVIEW] = proof
            if step['status'] == 'done_with_failures':
                step.update(status='running', ended=None)
        reports = [check] if isinstance(check, str) else sorted(check)
        current.event(what='review_failed_searches', folds=selected, preview=token,
                      **({'check': reports[0]} if len(reports) == 1 else {'checks': reports}))
    print(f'Approved one retry for each of {len(selected)} failed original folds.')
    print('Pauses, attempts, previous errors and scores retained. No job submitted.')
    return token


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    args.add_argument('--run', required=True, type=Path, action='append')
    args.add_argument('--check', action='append', required=True,
                      help='check_ginkgo_... directory in the run logs, repeat for distinct tasks')
    args.add_argument('--apply', action='append', metavar='REVIEWED_PREVIEW')
    a = args.parse_args(argv)
    if len(a.run) != 1 or len(a.apply or ()) > 1:
        args.error('Use one --run and at most one --apply. Repeat --check for separate reports.')
    try:
        review(a.run[0], a.check, a.apply[0] if a.apply else None)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        args.error(str(exc))


if __name__ == '__main__':
    main()
