"""Read the failed fits we actually checked, including after an interrupted ARC session."""
import hashlib
import json
import re


TASKS = {'ginkgo_acsins': 'Ginkgo AC-SINS', 'ginkgo_hic': 'Ginkgo HIC', 'abcov_kd': 'AbCoV KD'}
FINISH = 'Diagnostic fits only. No changes to ledger attempts, saved scores or settings.'
BEGIN = 'Checking failed searches | '
IDENTITY = 'Original failed attempts | '
SUMMARY = tuple(f'{title} |' for title in TASKS.values()) + ('No failed original ',)


RECOVERED = 'Reproduced failure and verified the changed fit | '
REVIEW = 'reviewed_antibody_retry'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def evidence(root, task, fold, work, inputs):
    """Bind the paired fits to one production failure and its original training inputs."""
    from experiments.papers import audit, full_check
    from experiments.reduced_search import clean_tier
    from experiments.reduction_record import source_path

    # A replay predating the cross-check of pruning scores cannot authorise
    # use of a different database or a different set of allocation scores.
    cache = root / 'cache_pruned'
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
    original = {k: v for k, v in work.items() if k != REVIEW}
    return fingerprint([str(root.resolve()), task, fold, original, inputs, revisions])


def attempts(units):
    """Only changes to the failed originals can make this comparison out of date."""
    failures = {name: unit for name, unit in units.items()
                if re.fullmatch(r'search_f[0-4]', name) and unit.get('status') == 'failed'}
    failures = {name: {k: v for k, v in work.items() if k != REVIEW}
                for name, work in failures.items()}
    return hashlib.sha256(json.dumps(failures, sort_keys=True).encode()).hexdigest()


def read(stream, *, required=(), state=None):
    """Keep useful partial observations. Never mistake a partial log for a finished check."""
    lines, seen, complete, recorded = [], set(), set(), {}
    finished = problem = False
    for raw in stream:
        line = raw.rstrip()
        if line.startswith(BEGIN):
            seen.add(line[len(BEGIN):])
            finished = False
        elif line == FINISH:
            finished = True
        elif line.startswith(IDENTITY):
            key, _, value = line[len(IDENTITY):].partition(' | ')
            recorded[key] = value
        elif line.startswith(SUMMARY):
            lines.append(line)
            for title in TASKS.values():
                if line == f'No failed original {title} folds to inspect.':
                    complete.add(title)
                elif line.startswith(f'{title} |'):
                    outcome = line.split(' | ', 1)[1]
                    match = re.fullmatch(r'checked ([1-5]) of ([1-5]) failed outer folds', outcome)
                    if match and match[1] == match[2]:
                        complete.add(title)
                    if outcome.startswith(('incomplete check', 'current fit still fails')):
                        problem = True
    expected = {TASKS[key] for key in required} | seen
    if state is not None:
        changed, unknown = [], []
        no_failures = attempts({})
        for task, title in TASKS.items():
            stages = state['rows'].get(task, {}).get('stages', [])
            units = next((s['units'] for s in stages if s['name'] == 'search_pruned'), {})
            current = attempts(units)
            if current != no_failures:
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
    return lines, not problem
