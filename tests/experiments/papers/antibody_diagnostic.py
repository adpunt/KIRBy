"""Read the failed fits we actually checked, including after an interrupted ARC session."""
import hashlib
import json
import re


TASKS = {'ginkgo_acsins': 'Ginkgo AC-SINS', 'ginkgo_hic': 'Ginkgo HIC', 'abcov_kd': 'AbCoV KD'}
# Ang2 can be reviewed for constant predictions after the last automatic attempt.
# Its earlier diagnostic alone cannot qualify a later failure for a retry.
ANG2 = 'abagym_Ang2'
CHECKS = {**TASKS, ANG2: 'AbAgym Ang2'}
FINISH = 'Diagnostic fits only. No changes to ledger attempts, saved scores or settings.'
BEGIN = 'Checking failed searches | '
IDENTITY = 'Original failed attempts | '
SUMMARY = tuple(f'{title} |' for title in CHECKS.values()) + ('No failed original ',)


RECOVERED = 'Reproduced failure and verified the changed fit | '
CONSTANTS = 'Verified constant predictions and complete alternatives | '
CONSTANT_VERSION = 'constant-v1-'
ALLOCATION_VERSION = 'allocation-v1-'
GROUP_VERSION = 'groups-v1-'
ALLOCATIONS = 'Verified constant predictions during allocation and a complete alternative | '
GP_CHECKS = '  Checked internal GP predictions | '
REFUSED = '  Cannot divide feature budget | representation count '
ALTERNATIVE = '  Check another internal evaluator | '
UNDEFINED = '  Undefined Spearman | same views | representation count '
REVIEW = 'reviewed_antibody_retry'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def evidence(root, task, fold, work, inputs, *, method='none'):
    """Bind the paired fits to one production failure and its original training inputs."""
    from experiments.papers import audit, full_check
    from experiments.reduced_search import clean_tier
    from experiments.reduction_record import source_path

    # A replay predating the cross-check of pruning scores cannot authorise
    # use of a different database or a different set of allocation scores.
    from experiments.papers import main_augmentation as aug
    key = aug.key(fold, method)
    cache = root / ('cache_pruned' if method == 'none' else 'cache_pruned_' + method)
    db = source_path(cache, task, 5, fold)
    report = audit._pruning_path(db, clean_tier(task), inputs['condition'])
    checkpoint = report.with_name(report.name.removesuffix('.pruning.json') + '.ckpt.pkl')
    folder = cache / 'fold_scores' / db.stem
    full_check._plain(root, folder)
    revisions = {}
    for path in (db, report, checkpoint, *sorted(folder.glob('*.pkl'))):
        full_check._plain(root, path)
        if not path.exists():
            continue
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f'Check the original search files at {path}')
        # Filesystem device numbers differ between ARC nodes.
        stamp = audit._search_stamp(path) if path == db else audit._stamp(path)
        revisions[str(path.relative_to(cache))] = stamp[1:]
    if task == ANG2 or method != 'none':
        log = root / 'logs' / f'{task}__search_pruned__{key}.log'
        full_check._plain(root, log)
        if not log.is_file() or log.stat().st_nlink != 1:
            raise ValueError(f'Check the failed search log at {log}')
        revisions['failure_log'] = audit._stamp(log)[1:]
    original = {k: v for k, v in work.items() if k != REVIEW}
    return fingerprint([str(root.resolve()), task, fold, original, inputs, revisions])


def attempts(units):
    """Only changes to the failed originals can make this comparison out of date."""
    failures = {name: unit for name, unit in units.items()
                if re.fullmatch(r'search_f[0-4]', name) and unit.get('status') == 'failed'}
    failures = {name: {k: v for k, v in work.items() if k != REVIEW}
                for name, work in failures.items()}
    return hashlib.sha256(json.dumps(failures, sort_keys=True).encode()).hexdigest()


def _observation(message):
    """Report measured failures without assigning a numerical score or guessing a cause."""
    if re.search(r'not one of the \d+ representations could be scored', message):
        return 'no view had a usable allocation score'
    counts = re.search(
        r'\b(\d+) distinct finite labels \((\d+) of (\d+) finite\), '
        r'1 distinct finite predictions \((\d+) of (\d+) finite\)', message)
    if (not counts or int(counts[1]) < 2 or int(counts[1]) > int(counts[2])
            or len(set(counts.groups()[1:])) != 1):
        return 'inspect the fit in the log'
    if re.search(r'\b0 of [1-9]\d* nonzero kernel values\b', message):
        return 'constant predictions, all kernel values zero'
    if re.search(r'\b0 LightGBM splits using 0 of [1-9]\d* features\b', message):
        return 'constant predictions, no LightGBM splits'
    earlier = re.search(
        r'\b(\d+) distinct finite predictions before restoring the training scale '
        r'\((\d+) of (\d+) finite\)', message)
    if (earlier and earlier[2] == earlier[3] == counts[2]
            and 1 < int(earlier[1]) <= int(counts[2])
            and re.search(r'\b[1-9]\d* of [1-9]\d* nonzero kernel values\b', message)):
        return 'constant predictions after restoring the training scale'
    return 'constant predictions'


def _observations(fits):
    by_task = {}
    for (title, outer, inner, count, alternative), reason in fits.items():
        by_task.setdefault((title, reason, alternative), []).append(outer)
    for (title, reason, alternative), failures in by_task.items():
        folds = sorted(set(failures))
        which = 'outer fold' if len(folds) == 1 else 'outer folds'
        n = len(failures)
        evaluator = f' | internal evaluator {alternative}' if alternative else ''
        yield (f'Observed | {title} | {which} {", ".join(folds)} | '
               f'{n} {"fit" if n == 1 else "fits"} | {reason}{evaluator}')


def read(stream, *, required=(), state=None):
    """Keep useful partial observations. Never mistake a partial log for a finished check."""
    lines, seen, complete, recorded = [], set(), set(), {}
    finished = problem = False
    fits, refused = {}, {}
    title_seen = outer = inner = alternative = None
    for raw in stream:
        line = raw.rstrip()
        if line.startswith(BEGIN):
            title_seen = line[len(BEGIN):]
            seen.add(title_seen)
            outer = inner = alternative = None
            finished = False
        elif line.startswith('Outer fold '):
            match = re.match(r'Outer fold ([0-4]) \| checked ', line)
            outer = match[1] if match else None
            inner = alternative = None
        elif line.startswith(ALTERNATIVE):
            alternative = line[len(ALTERNATIVE):]
            inner = None
        elif line.startswith('  Inner fold '):
            match = re.match(r'  Inner fold (\d+) \| ', line)
            inner = match[1] if match else None
        elif line.startswith(REFUSED) and title_seen and outer is not None and inner is not None:
            count, _, _ = line[len(REFUSED):].partition(' | ')
            if count == 'all' or count.isdecimal():
                refused.setdefault((title_seen, outer), set()).add((inner, count))
        elif line.startswith('  Allocation check |') and title_seen and outer is not None:
            # The saved allocations are checked after the earlier fit. Only
            # the allocation report itself can identify the inner fold.
            lines.append(f'{title_seen} | Outer fold {outer} | {line.strip()}')
        elif line.startswith('Cannot check ') and title_seen:
            lines.append(f'{title_seen} | {line}')
            problem = True
        elif line.startswith(('  Check | same views |', '  Check | highest scoring views |', UNDEFINED)):
            problem |= not line.startswith(UNDEFINED)
            check = re.fullmatch(
                r'  (?:Check|Undefined Spearman) \| [^|]+ \| representation count (\d+|all) \| (.+)', line)
            if title_seen in CHECKS.values() and outer is not None and inner is not None and check:
                key = title_seen, outer, inner, check[1], alternative
                reason = _observation(check[2])
                fits[key] = (reason if fits.get(key, reason) == reason
                             else 'inspect the fit in the log')
        elif line == FINISH:
            finished = True
        elif line.startswith(IDENTITY):
            key, _, value = line[len(IDENTITY):].partition(' | ')
            recorded[key] = value
        elif line.startswith(SUMMARY):
            lines.append(line)
            for title in CHECKS.values():
                if line == f'No failed original {title} folds to inspect.':
                    complete.add(title)
                elif line.startswith(f'{title} |'):
                    outcome = line.split(' | ', 1)[1]
                    match = re.fullmatch(r'checked ([1-5]) of ([1-5]) failed outer folds', outcome)
                    if match and match[1] == match[2]:
                        complete.add(title)
                    if outcome.startswith(('incomplete check', 'current fit still fails')):
                        problem = True
    expected = {CHECKS[key] for key in required} | seen
    if state is not None:
        changed, unknown = [], []
        no_failures = attempts({})
        for task, title in CHECKS.items():
            stages = state['rows'].get(task, {}).get('stages', [])
            units = next((s['units'] for s in stages if s['name'] == 'search_pruned'), {})
            current = attempts(units)
            if task in TASKS and current != no_failures:
                expected.add(title)
            if task in recorded and recorded[task] != current:
                changed.append(title)
            if title in complete and task not in recorded:
                unknown.append(title)
        if changed:
            lines.insert(0, 'Earlier check only | failed attempts have changed for ' + ', '.join(changed))
            problem = True
        if unknown:
            lines.insert(0, 'Earlier check only | saved attempt numbers unavailable for ' + ', '.join(unknown))
            problem = True
    missing = sorted(expected - complete)
    if not finished or missing or not complete:
        message = 'Antibody searches | incomplete diagnostic report'
        if missing:
            message += ' | no complete fold check for ' + ', '.join(missing)
        if not finished:
            message += ' | final message missing'
        lines.insert(0, message)
        problem = True
    for (task, fold), checks in refused.items():
        n = len({count for _, count in checks})
        noun = 'configuration' if n == 1 else 'configurations'
        unit = 'check' if len(checks) == 1 else 'checks'
        lines.append(f'Observed | {task} | outer fold {fold} | could not divide the feature budget '
                     f'for {n} {noun} | {len(checks)} inner fold {unit}')
    lines.extend(_observations(fits))
    return lines, not problem
