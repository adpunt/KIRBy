"""Read the dated Papers checklist in Terminal. Nothing starts or changes on ARC."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import re
import sys
import textwrap

# A dated copy on ARC can read the checklist without importing the checkout used by jobs.
COPY = None
if __name__ == '__main__' and getattr(__loader__, 'archive', None):
    import zipfile
    COPY = Path(__loader__.archive).resolve()
    ROOT = zipfile.Path(str(COPY))
else:
    ROOT = Path(__file__).resolve().parents[3]

# A reader extracted from Git on ARC uses the same private scripts as a transferred copy.
ARC_HOME = Path('/data/stat-ecr/scat9264/papers')
if not COPY and __name__ == '__main__' and ROOT.parent == ARC_HOME:
    COPY = Path(__file__).resolve()

REVIEW = ROOT / 'PAPERS_LEDGER_REVIEW'
RESULTS = REVIEW / 'results.md'
SUMMARY = ROOT / 'PAPERS_TONIGHT.md'
QUESTIONS = ROOT / 'PAPERS_LEDGER_QUESTIONS.md'
ARC = ROOT / 'PAPERS_ARC_NEXT.md'
TASKS = REVIEW / 'tasks.tsv'
FOLDS = REVIEW / 'original_folds.tsv'
BUDGETS = REVIEW / 'pruned_budgets.tsv'
TIMES = REVIEW / 'budget_times.tsv'
EARLIER = REVIEW / 'c33_previous.tsv'
EARLIER_FOLDS = REVIEW / 'c33_by_fold.tsv'
EARLIER_CHOICES = REVIEW / 'c33_choices.tsv'
OUTCOMES = REVIEW / 'budget_outcomes.tsv'
PRETRAINING_FOLDS = REVIEW / 'pretraining_folds.tsv'


def terminal_copy(directory, *, prepare=False):
    """Include just the reader and its dated sources. Only explicit preparation writes a file."""
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr(zipfile.ZipInfo('__main__.py'), Path(__file__).read_bytes())
        for source in (SUMMARY, RESULTS, QUESTIONS, ARC, TASKS, FOLDS, PRETRAINING_FOLDS,
                       BUDGETS, TIMES, OUTCOMES, EARLIER, EARLIER_FOLDS, EARLIER_CHOICES):
            name = source.relative_to(ROOT).as_posix()
            archive.writestr(zipfile.ZipInfo(name), source.read_bytes())
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:12]
    path = directory / f'master_list_{digest}.pyz'
    if prepare and not path.exists():
        with path.open('xb') as stream:
            stream.write(data)
    if not path.is_file():
        return None
    if path.read_bytes() != data:
        raise ValueError(f'Check the saved master list at {path}.')
    return path


def _check_copy(source, digest):
    directory = ARC_HOME if COPY.suffix == '.py' else COPY.parent
    path = directory / source.name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'The ARC copy of {source.name} is missing or differs. '
                         'Repeat the transfer from Terminal on the Mac.')


def plain(text):
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    return text.replace('**', '').replace('`', '')


def table(text):
    result = {}
    paper = None
    for line in text.splitlines():
        if line.startswith('## '):
            paper = {'## Paper 2': 2, '## Paper 3': 3}.get(line)
        if not paper or not line.startswith('| `') or '` · ' not in line:
            continue
        title, *counts, detail = [item.strip() for item in line.strip('|').split('|')]
        key, _, title = plain(title).partition(' · ')
        if (key in result or len(counts) not in (1, 2) or not title or not detail
                or not all(n.isdecimal() for n in counts)):
            raise ValueError(f'Check the description and counts for {key} in results.md')
        result[key] = (paper, title, int(counts[0]), int(counts[-1]), plain(detail))
    if {paper for paper, *_ in result.values()} != {2, 3}:
        raise ValueError('Expected the result lists for both papers in results.md')
    return result


def read_tasks(path=TASKS):
    tasks = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for record in csv.DictReader(stream, delimiter='\t'):
            task = record.pop('task')
            if not task or task in tasks or None in record or not all(record.values()):
                raise ValueError(f'Check the task record for {task} in tasks.tsv')
            for name in ('models', 'donors', 'paper2', 'paper3', 'conditions', 'comparisons'):
                values = record[name]
                items = () if values == '-' else tuple(values.split(','))
                if len(set(items)) != len(items) or not all(items):
                    raise ValueError(f'Check {name} for {task} in tasks.tsv')
                record[name] = items
            if record['pretraining'] not in ('yes', 'no') or not record['models']:
                raise ValueError(f'Check pretraining and models for {task} in tasks.tsv')
            if record.get('c33_folds') not in ('3', '5') or 'c33' not in record['paper2']:
                raise ValueError(f'Check C33 folds for {task} in tasks.tsv')
            record['c33_folds'] = int(record['c33_folds'])
            tasks[task] = record
    return tasks


FOLD_LABELS = {'verified': 'Verified', 'recorded': 'Recorded complete, score check pending',
               'running': 'Running on ARC',
               'stopped': 'Interrupted worker on a running allocation',
               'first': 'Ready for a first attempt', 'retry': 'Ready after a time limit',
               'views': 'Waiting for FLAb views', 'failed': 'Failed with no automatic retry'}


def _fold_snapshot(tasks, summary, path, label):
    """Check task identities and the date before comparing a saved list with ARC totals."""
    from datetime import datetime

    header = ['task', 'as_of_utc', *(f'fold_{fold}' for fold in range(5))]
    snapshot = {}
    dates = set()
    with path.open(encoding='utf-8', newline='') as stream:
        data = csv.reader(stream, delimiter='\t')
        if next(data, None) != header:
            raise ValueError(f'Check the headings of the {label} folds')
        for record in data:
            if len(record) != len(header):
                raise ValueError(f'Expected five {label} folds for each task')
            name, when, *folds = record
            if name not in tasks or name in snapshot or set(folds) - FOLD_LABELS.keys():
                raise ValueError(f'Check the {label} folds for {name}')
            dates.add(when)
            snapshot[name] = tuple(folds)
    if snapshot.keys() != tasks.keys() or len(dates) != 1:
        raise ValueError(f'Check the tasks and date of the {label} folds')
    stamp = datetime.strptime(dates.pop(), '%Y-%m-%d %H:%M:%S')
    # The dated source uses English month names even on a Mac with a different locale.
    month = ('January February March April May June July August September October '
             'November December').split()[stamp.month - 1]
    date = f'{stamp.day} {month} at {stamp:%H:%M} UTC'
    if not summary.partition('\n\n')[2].startswith(f'ARC on {date}.'):
        raise ValueError(f'The {label} folds and ARC summary have different dates')
    return f'{stamp:%d} {month[:3]} {stamp:%Y, %H:%M UTC}', snapshot


def _counts(snapshot):
    from collections import Counter
    return Counter(status for folds in snapshot.values() for status in folds)


def read_folds(tasks, summary, path=FOLDS):
    when, snapshot = _fold_snapshot(tasks, summary, path, 'original Pruned')
    counts = _counts(snapshot)
    if '### Where are all 195 folds?\n' not in summary:
        raise ValueError('Check the summary of original Pruned folds')
    evidence = _section_text(summary, 'Where are all 195 folds?')
    header = summary.split('\n\n', 2)[1]
    totals = re.search(r'^Original Pruned searches +(\d+) of (\d+) folds recorded complete\. '
                       r'(\d+) verified, (\d+) awaiting score checks\.$', header, re.M)
    expected = (counts['verified'] + counts['recorded'], sum(counts.values()),
                counts['verified'], counts['recorded'])
    if totals is None or tuple(map(int, totals.groups())) != expected:
        raise ValueError('Check the recorded and verified original Pruned totals')
    for status, label in FOLD_LABELS.items():
        lines = [line for line in evidence.splitlines() if line.startswith(f'| {label} |')]
        if lines != [f'| {label} | {counts[status]} |']:
            raise ValueError(f'Check the original Pruned total for {label}')
    return when, snapshot


def read_outcomes(snapshot, path=OUTCOMES):
    """Preserve the fold totals when ARC reports them before the per-model detail."""
    expected = {(t, f) for t, states in snapshot[1].items()
                for f, state in enumerate(states) if state == 'verified'}
    result = {}
    with path.open(encoding='utf-8', newline='') as stream:
        data = csv.reader(stream, delimiter='\t')
        if next(data, None) != ['task', 'fold', 'at_2000', 'model_detail']:
            raise ValueError('Check the fold budget headings')
        for task, f, outcome, details in data:
            key = task, int(f)
            if (key not in expected or outcome not in ('win', 'tie', 'smaller')
                    or details not in ('yes', 'pending')):
                raise ValueError(f'Check the fold budget result for {key}')
            expected.remove(key)
            result[key] = outcome, details
    if expected:
        raise ValueError(f'Missing fold budget result for {min(expected)}')
    return result


def read_budgets(tasks, snapshot, path=BUDGETS, *, outcome_path=OUTCOMES):
    """Read one general search score per model on each verified original fold."""
    grid = (10, 25, 50, 100, 250, 500, 1000, 2000)
    outcomes = read_outcomes(snapshot, path=outcome_path)
    expected = {(task, fold, model) for (task, fold), (_, details) in outcomes.items()
                if details == 'yes' for model in tasks[task]['models']}
    scores, metrics = {}, {}
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream, delimiter='\t')
        if next(reader, None) != ['task', 'fold', 'model', 'metric', 'best_inner_score',
                                  'best_budgets', *map(str, grid)]:
            raise ValueError('Check the original Pruned budget headings')
        for task, f, model, metric, value, best, *points in reader:
            fold, score = int(f), float(value)
            key = task, fold, model
            if key not in expected or metric not in ('rmse', 'spearman', 'auc', 'mcc'):
                raise ValueError(f'Check the original Pruned result for {key}')
            expected.remove(key)
            if metrics.setdefault(task, metric) != metric or not math.isfinite(score):
                raise ValueError(f'Check the inner validation score for {key}')
            budgets = tuple(map(int, best.split(',')))
            if budgets != tuple(b for b in grid if b in budgets) or len(points) != len(grid):
                raise ValueError(f'Check the budgets for {key}')
            if any(point != '-' for point in points):
                values = list(map(float, points))
                choose = min if metric == 'rmse' else max
                if (not all(map(math.isfinite, values)) or score != choose(values)
                        or budgets != tuple(b for b, v in zip(grid, values) if v == score)):
                    raise ValueError(f'Check the best budget against all eight scores for {key}')
            scores.setdefault((task, fold), {})[model] = score, budgets
    if expected:
        raise ValueError(f'Missing original Pruned result for {min(expected)}')
    winners = {}
    for (task, fold), results in scores.items():
        choose = min if metrics[task] == 'rmse' else max
        best = choose(score for score, _ in results.values())
        winners[task, fold] = {model: budgets for model, (score, budgets) in results.items()
                               if score == best}
        selected = set().union(*winners[task, fold].values())
        result = 'win' if selected == {2000} else 'tie' if 2000 in selected else 'smaller'
        if outcomes[task, fold][0] != result:
            raise ValueError(f'Check the 2,000-feature result for {task} fold {fold}')
    return winners


def later_scores(tasks, summary, snapshot, *, details=None):
    """Reconcile later finishes without treating recorded attempts as verified scores."""
    from datetime import datetime

    section = _section_text(summary, 'Later Pruned scores')
    date, _, entries, _, other = section.split('\n\n')
    report_time = date.removeprefix('ARC · ').removesuffix(' UTC')
    received = report_time.startswith('report received ')
    end = datetime.fromisoformat(report_time.removeprefix('report received '))
    with FOLDS.open(encoding='utf-8') as source:
        start = datetime.fromisoformat(next(csv.DictReader(source, delimiter='\t'))['as_of_utc'])
    data = entries.splitlines()
    if data[0] != '| Task | Fold | Method | Finished UTC | Seconds | Metric | Score at requested features |':
        raise ValueError('Check the later Pruned score headings')
    methods = {'Original': {}, 'Capped': {}, 'Uncapped': {}}
    metrics = {}
    with BUDGETS.open(encoding='utf-8') as source:
        for item in csv.DictReader(source, delimiter='\t'):
            metrics[item['task']] = item['metric']
    grid = (10, 25, 50, 100, 250, 500, 1000, 2000)
    for line in data[2:]:
        task, f, method, finish, elapsed, metric, reported = (
            x.strip() for x in line.strip('|').split('|'))
        fold, seconds = int(f), float(elapsed)
        key = task, fold
        if (task not in tasks or fold not in range(5) or method not in methods
                or key in methods[method]
                or (finish == 'not reported' and not received)
                or (finish != 'not reported' and not start < datetime.fromisoformat(finish) <= end)
                or not math.isfinite(seconds) or seconds <= 0
                or method != 'Original' and not tasks[task]['donors']
                or method == 'Original' and snapshot[1][task][fold] == 'verified'
                or metric not in ('rmse', 'mcc', 'auc', 'spearman')
                or metrics.setdefault(task, metric) != metric):
            raise ValueError(f'Check the later Pruned search for {task} fold {fold} {method}')
        if reported == 'pending':
            methods[method][key] = None
            continue
        values = {}
        for entry in reported.split(', '):
            model, raw, at, requested = entry.split()
            budgets = tuple(map(int, requested.split('/')))
            score = float(raw)
            if (at != 'at' or model in values or not math.isfinite(score)
                    or budgets != tuple(b for b in grid if b in budgets)
                    or metric == 'rmse' and score < 0 or metric != 'rmse' and abs(score) > 1):
                raise ValueError(f'Check the later Pruned score for {key} {model}')
            values[model] = score, budgets
        if values.keys() != set(tasks[task]['models']):
            raise ValueError(f'Check the models on the later Pruned search for {key}')
        if details is not None:
            details[task, fold, method] = seconds, metric, reported
        choose = min if metric == 'rmse' else max
        best = choose(score for score, _ in values.values())
        methods[method][key] = {model: budgets for model, (score, budgets) in values.items()
                                if score == best}

    report = _section_text(summary, 'Where are all 195 folds?')
    total = verified = planned = 0
    for method, events in methods.items():
        count = 5 * sum(method == 'Original' or bool(task['donors']) for task in tasks.values())
        base = _counts(snapshot[1])['verified'] if method == 'Original' else 0
        pending = sum(winner is None for winner in events.values())
        lines = [s for s in report.splitlines() if s.startswith(f'| {method} | ')]
        if len(lines) != 1 or not re.fullmatch(rf'\| {method} (?:\| [0-9]+ ){{6}}\|', lines[0]):
            raise ValueError(f'Check the later Pruned totals for {method}')
        expected, complete, checked, awaiting, failed, unnamed = map(int, lines[0].split('|')[2:-1])
        # Count verified searches without individual reports only in the totals.
        if (expected != count or complete != base + len(events) + unnamed
                or checked != complete - pending or awaiting != pending or complete + failed > count
                or (unnamed and not received)):
            raise ValueError(f'Check the later Pruned totals for {method}')
        total += complete
        planned += count
        verified += complete - pending
    overview = summary.split('\n\n', 2)[1]
    if (f'{total} of {planned} Pruned searches recorded complete. '
            f'{verified} verified, {total - verified} awaiting score checks.') not in overview:
        raise ValueError('Check the later Pruned totals against the summary')
    # Never present a stale running claim, timeout or inferred first attempt as current work.
    states = {task: [s if s in ('failed', 'verified', 'views') else 'unknown' for s in folds]
              for task, folds in snapshot[1].items()}
    for (task, fold), score in methods['Original'].items():
        states[task][fold] = 'recorded' if score is None else 'verified'
    for line in other.splitlines()[2:]:
        task, number, status = (x.strip() for x in line.strip('|').split('|'))
        fold = int(number)
        if (task not in tasks or fold not in range(5) or status not in ('failed', 'running')
                or states[task][fold] != 'unknown'):
            raise ValueError(f'Check the later Pruned status of {task} fold {number}')
        states[task][fold] = status
    current = date.removeprefix('ARC · '), {task: tuple(values) for task, values in states.items()}
    return current, methods


def show_recent_scores(task, details):
    """Separate whole attempts from the timed comparisons at two budgets."""
    entries = sorted((fold, method, data) for (name, fold, method), data in details.items()
                     if name == task)
    if not entries:
        return
    print('Later ARC scores · inner validation · seconds for the last attempt across budgets')
    for fold, method, (seconds, metric, scores) in entries:
        print(f'  {method} fold {fold} · {seconds:,.1f} s · {_metric(metric)} · {scores}')


def read_times(tasks, path=TIMES):
    """Validate a saved comparison before showing it in the dated report."""
    fields = ('task model metric folds score_1000 score_2000 gain best_2000 tied_2000 '
              'features_min features_max settings_timed_at_both seconds_1000 seconds_2000 '
              'extra_seconds').split()
    integers = ('folds', 'best_2000', 'tied_2000', 'features_min', 'features_max',
                'settings_timed_at_both')
    result = {}
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if reader.fieldnames != fields:
            raise ValueError('Check the budget timing headings')
        for r in reader:
            task, model, metric = r['task'], r['model'], r['metric']
            issue = f'Check the budget times and scores for {task} {model}'
            if (task not in tasks or model not in tasks[task]['models']
                    or model in result.get(task, {}) or None in r or None in r.values()
                    or metric not in ('rmse', 'spearman', 'auc', 'mcc')):
                raise ValueError(issue)
            for name in fields[3:]:
                r[name] = int(r[name]) if name in integers else float(r[name])
                if not math.isfinite(r[name]):
                    raise ValueError(issue)
            gain = (r['score_2000'] - r['score_1000']) * (-1 if metric == 'rmse' else 1)
            if (not 1 <= r['folds'] <= 5 or min(r['best_2000'], r['tied_2000']) < 0
                    or r['best_2000'] + r['tied_2000'] > r['folds']
                    or not 1 <= r['features_min'] <= r['features_max'] <= 2000
                    or r['settings_timed_at_both'] < 1
                    or min(r['seconds_1000'], r['seconds_2000']) <= 0
                    or not math.isclose(gain, r['gain'], abs_tol=1e-12)
                    or not math.isclose(r['seconds_2000'] - r['seconds_1000'],
                                        r['extra_seconds'], abs_tol=1e-8)):
                raise ValueError(issue)
            result.setdefault(task, {})[model] = r
    for task, models in result.items():
        if (set(models) != set(tasks[task]['models']) or
                len({(r['metric'], r['folds']) for r in models.values()}) != 1):
            raise ValueError(f'Check all the models and folds for {task}')
    if not result:
        raise ValueError('Missing budget times')
    return result


def check_times(times, snapshot):
    # Fold counts come from the independently checked ARC records.
    expected = {task: states.count('verified') for task, states in snapshot[1].items()
                if 'verified' in states}
    actual = {task: next(iter(models.values()))['folds'] for task, models in times.items()}
    if actual != expected:
        raise ValueError('Check the timed tasks and folds against the dated ARC records')


def show_times(tasks, times, only, outcomes, earlier, gains_by_fold):
    """One line per task by default. A named task includes scores for each model."""
    if only != 'all' and only not in tasks:
        raise ValueError('Unknown task. See PAPERS_LEDGER_REVIEW/tasks.tsv')
    print('ARC · 29 Dec 2026, 15:55 UTC · original Pruned · inner validation')
    print('1,000 → 2,000 requested features. Positive gain means better. No 5,000 measurement.')
    print('Time covers matching settings across inner folds. Excludes pruning and shared work.')
    if only == 'all':
        print('Wins at 2,000 across all selected models. Times in seconds include those models together.')
        print('Task                     Wins   1,000 → 2,000 s    Gain by model')
        for task, models in sorted(times.items()):
            selected = [v for (name, _), (v, _) in outcomes.items() if name == task]
            best = f"{selected.count('win')}/{len(selected)}"
            if 'tie' in selected:
                best += '*'
            first, second = _seconds(models)
            gains = ', '.join(f"{m} {r['gain']:+.5f}" for m, r in models.items())
            metric = _metric(next(iter(models.values()))['metric'])
            print(f'{task:24} {best:<4} {first:7,.0f} → {second:6,.0f}    {metric} {gains}')
        print('* One further fold tied at 2,000. Add a task name for later scores and earlier C33 results.')
        missing = [task for task in tasks if task not in times]
        print(textwrap.fill(f'Awaiting comparable results on {len(missing)} tasks · ' +
                            ', '.join(missing), width=88))
        return

    if only in times:
        print('Wins count outright first places for this model across all eight budgets.')
        print(only)
        for model, r in times[only].items():
            tie = f" and {r['tied_2000']} tied" if r['tied_2000'] else ''
            print(f"  {model:<8} {_metric(r['metric'])} "
                  f"{r['score_1000']:.6f} → {r['score_2000']:.6f}  "
                  f"gain {r['gain']:+.6f}  wins {r['best_2000']}/{r['folds']}{tie}")
            print(f"           {r['settings_timed_at_both']:,} pairs  "
                  f"{r['seconds_1000']:,.2f} → {r['seconds_2000']:,.2f} s  "
                  f"used {r['features_min']:,}–{r['features_max']:,} at 2,000")
        first, second = _seconds(times[only])
        print(f'  All selected models  {first:,.2f} → {second:,.2f} s  ({second / first - 1:+.1%})')
    else:
        print(f'{only} · no verified comparison at this reading')
    show_earlier(earlier, only, gains_by_fold)


def _metric(name):
    return {'auc': 'AUROC', 'spearman': 'Spearman'}.get(name, name.upper())


def _seconds(models):
    return tuple(math.fsum(r[k] for r in models.values())
                 for k in ('seconds_1000', 'seconds_2000'))


def read_earlier(tasks, path=EARLIER):
    """October C33 tested different budgets. Keep its fold counts separate from Pruned."""
    result = {}
    sources = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for record in csv.DictReader(stream, delimiter='\t'):
            task, model = record['task'], record['model']
            message = f'Check the October C33 results for {task} {model}'
            if task not in tasks or model not in tasks[task]['models']:
                raise ValueError(message)
            budget, folds = int(record['budget']), int(record['folds'])
            used = tuple(map(int, record['features_by_fold'].split(',')))
            score = float(record['heldout_mean'])
            seconds = float(record['whole_task_attempt_seconds'])
            key = (record['source_sha256'], record['metric'], folds, seconds)
            entries = result.setdefault(task, {}).setdefault(model, {})
            if (sources.setdefault(task, key) != key or budget in entries or budget < 2000
                    or folds not in (3, 5) or len(used) != folds or not math.isfinite(score)
                    or not math.isfinite(seconds) or seconds <= 0
                    or not re.fullmatch('[a-f0-9]{64}', key[0])
                    or key[1] not in ('rmse', 'spearman', 'auc')
                    or min(used) < 1 or max(used) > min(budget, int(record['available']))
                    or int(record['features_min']) != min(used)
                    or int(record['features_max']) != max(used)
                    or float(record['features_mean']) != round(sum(used) / folds, 2)
                    or int(record['features_ge5000']) != sum(v >= 5000 for v in used)
                    or int(record['features_lt2000']) != sum(v < 2000 for v in used)):
                raise ValueError(message)
            entries[budget] = score, used
    for task, models in result.items():
        if (set(tasks[task]['models']) != set(models)
                or len({frozenset(b) for b in models.values()}) != 1
                or any(not {2000, 4000, 8000} <= b.keys() for b in models.values())):
            raise ValueError(f'Check the models and budgets for {task} in October')
    return result, sources


def _heldout_comparison(r, grid):
    """Use the budget chosen on training samples. Keep both October fits separate."""
    best = min if r['metric'] == 'rmse' else max
    small = best(v for b, v in grid.items() if b <= 2000)
    big = best(v for b, v in grid.items() if b > 2000)
    error = 'Check the October C33 held-out comparison'
    if small == best(small, big):
        if r['smaller_budget']:
            raise ValueError(error)
        return None
    # All the smaller winners in these comparisons are unique at four decimals.
    smaller = [b for b, v in grid.items() if b <= 2000 and v == small]
    larger = int(r['first_budget'])
    second = int(r['second_budget'])
    inner = float(r['second_inner'])
    if (smaller != [int(r['smaller_budget'])] or larger <= 2000
            or larger != int(r['selected_budget']) or grid[larger] != big
            or not 0 < int(r['smaller_width']) <= smaller[0]
            or not 0 < int(r['larger_width']) <= larger
            or not 0 < int(r['second_width']) <= second or second not in grid
            or not math.isfinite(inner) or best(grid[second], round(inner, 4)) != grid[second]):
        raise ValueError(error)
    scores = [float(r[name + '_heldout']) for name in ('smaller', 'larger', 'first', 'second')]
    if not all(math.isfinite(v) for v in scores):
        raise ValueError(error)
    low_score, high_score, first_score, second_score = scores
    sign = -1 if r['metric'] == 'rmse' else 1
    # The second hybrid often has a different budget from the best smaller request.
    other = (sign * (first_score - second_score)
             if second == smaller[0] and round(inner, 4) == small else None)
    return smaller[0], sign * (high_score - low_score), other


def read_budget_choices(earlier, path=EARLIER_CHOICES):
    """Compare both first hybrids on the same training fold. Never rank by held-out score."""
    results, sources = earlier
    expected = {(t, f, m) for t, models in results.items()
                for f in range(sources[t][2]) for m in models}
    grids = {}
    folds = {}
    error = 'Check the October C33 inner scores and first hybrids'
    with path.open(encoding='utf-8', newline='') as stream:
        for r in csv.DictReader(stream, delimiter='\t'):
            task, f, m = r['task'], int(r['fold']), r['model']
            if (task, f, m) not in expected:
                raise ValueError(error)
            expected.remove((task, f, m))
            digest, metric, _, _ = sources[task]
            best = min if metric == 'rmse' else max
            fields = r['inner_scores'].split(',')
            grid = {int(k): float(v) for k, v in (s.split(':') for s in fields)}
            requested, used = int(r['first_budget']), int(r['first_used'])
            score, picked = float(r['first_inner_score']), int(r['selected_budget'])
            if (r['source_sha256'] != digest or r['metric'] != metric
                    or len(grid) != len(fields) or min(grid) < 1
                    or not all(math.isfinite(x) for x in grid.values())
                    or {b for b in grid if b >= 2000} != set(results[task][m])
                    or set(grid) != grids.setdefault(task, set(grid))
                    or not 0 < used <= requested or r['augmentation'] != 'none'
                    or not all(r[key] for key in ('allocation', 'importance', 'evaluator'))
                    or (r['view_count'] != 'all' and int(r['view_count']) < 1)
                    or int(r['step_size']) < 1 or not math.isfinite(score)
                    or grid.get(requested) != round(score, 4)
                    or grid.get(picked) != best(grid.values())
                    or grid[requested] != grid[picked]):
                raise ValueError(error)
            folds.setdefault((task, f), []).append(dict(r, score=score, grid=grid,
                                                         requested=requested, used=used,
                                                         heldout_comparison=_heldout_comparison(r, grid)))
    if expected or not folds:
        raise ValueError(error)
    return folds


def budget_comparison(entries):
    """The logs show four decimals per budget. Exact scores identify the first hybrid."""
    best = min if entries[0]['metric'] == 'rmse' else max
    small = best(v for r in entries for b, v in r['grid'].items() if b <= 2000)
    large = best(v for r in entries for b, v in r['grid'].items() if b > 2000)
    first = best(r['score'] for r in entries)
    chosen = [r for r in entries if r['score'] == first]
    outcome = 'tie' if small == large else 'larger' if best(small, large) == large else 'smaller'
    return outcome, small, large, chosen


def _c33_plan(item):
    n = item['c33_folds']
    return 'Current C33 plan · ' + ('all five folds.' if n == 5 else
                                    'folds 0–2 only. No C33 result planned for folds 3 and 4.')


def show_c33(tasks, snapshot, earlier, requested, *, outcomes):
    """Count comparisons once per named task, with no change to the saved plan."""
    if isinstance(requested, str):
        requested = [requested]
    everything = not requested or requested == ['all']
    names = list(tasks) if everything else list(dict.fromkeys(requested))
    if any(name not in tasks for name in names):
        raise ValueError('Unknown task. See PAPERS_LEDGER_REVIEW/tasks.tsv')
    date, states = snapshot
    folds = read_budget_choices(earlier)
    print('C33 · proposed for selected datasets. No C33 search opened on ARC.')
    print('After all five Pruned folds on a task, C33 can run while other tasks continue.')
    print('Compare all eligible budgets by inner validation on the same training fold before prediction.')
    print(f'Original Pruned folds identified and verified on ARC · {date}. C33 folds are planned only.')
    print('October wins above 2,000 compare inner scores. Time covers the whole October attempt.')
    print(f"{'Task':24} {'Pruned':>7} {'C33 plan':>9} {'Oct wins':>9} {'Oct seconds':>12} {'Donors':>7}")
    missing, complete, both = 0, 0, 0
    gains, at_limit = [], []
    for name in names:
        planned = tasks[name]['c33_folds']
        verified = states[name].count('verified')
        missing += 5 - planned
        complete += int(verified == 5)
        both += int(verified == planned == 5)
        wins, seconds = '—', '—'
        if name in earlier[1]:
            _, _, n, elapsed = earlier[1][name]
            comparisons = [budget_comparison(folds[name, f]) for f in range(n)]
            results = [r[0] for r in comparisons]
            winners = [best for outcome, _, _, best in comparisons if outcome == 'larger']
            if winners:
                # Count the fold only once. A tie between models can leave the width unresolved.
                definitely = sum(all(r['used'] > 2000 for r in best) for best in winners)
                maybe = sum(any(r['used'] > 2000 for r in best) for best in winners)
                used = str(definitely) if definitely == maybe else f'{definitely}–{maybe}'
                gains.append((name, len(winners), n, used))
            wins = f"{results.count('larger')}/{n}" + ('*' if 'tie' in results else '')
            seconds = f'{elapsed:,.1f}'
        donors = 'yes' if tasks[name]['donors'] else 'no'
        print(f'{name:24} {verified:5}/5 {planned:7}/5 {wins:>9} {seconds:>12} {donors:>7}')
        if verified:
            n_wins = sum(k == name and result == 'win' for (k, _), (result, _) in outcomes.items())
            if n_wins or not everything:
                at_limit.append((name, n_wins, verified))
    print('October · * Tie excluded. — No October result.')
    if len(names) > 1:
        print(f'All five original Pruned folds verified for {complete} of {len(names)} tasks. '
              f'{both} of those also have all five C33 folds planned.')
        if gains:
            print('October · tasks where a larger request won. Check how many features the winning hybrid used.')
            for name, won, n, used in sorted(gains, key=lambda r: -r[1]):
                print(f'  • {name} | won on {won} of {n} folds | used over 2,000 on {used}')
        if at_limit:
            print('December Pruned · folds won at 2,000 / verified folds. Pruned ends at 2,000.')
            items = [f'{k} {w}/{n}' for k, w, n in sorted(at_limit, key=lambda r: -r[1])]
            for first in range(0, len(items), 3):
                print('  • ' + ', '.join(items[first:first + 3]))
    else:
        print(_c33_plan(tasks[names[0]]))
        show_budget_choices(tasks, folds, names[0], with_plan=False)
    planned_total = len(names) * 5 - missing
    print(f'C33 is planned on {planned_total} of {len(names) * 5} prediction folds.')
    if missing:
        print(f'Using C33 for prediction on every listed task would add {missing} folds '
              f'(folds 3 and 4 on {missing // 2} tasks). Pruned already includes all five.')
    else:
        print('No additional C33 folds needed for these tasks.')
    if any(tasks[n]['donors'] for n in names):
        print('C33 tests original views. Its results cannot identify larger capped or uncapped winners.')
    print('No dataset selected here. December C33 time and the cost of exactly 5,000 are unmeasured.')


def show_budget_choices(tasks, folds, only, *, with_plan=True):
    if only != 'all' and only not in tasks:
        raise ValueError('Unknown task. See PAPERS_LEDGER_REVIEW/tasks.tsv')
    if only == 'all':
        planned = sum(item['c33_folds'] for item in tasks.values())
        print(f'Current C33 plan · {planned} of {5 * len(tasks)} folds. '
              'A prediction can only use a winner from its own training fold.')
    elif with_plan:
        print(_c33_plan(tasks[only]))
    comparisons = {key: budget_comparison(entries) for key, entries in folds.items()
                   if only in ('all', key[0])}
    if not comparisons:
        print(f'{only} · no October C33 inner validation record.')
        return
    outcomes = [c[0] for c in comparisons.values()]
    large = [c for c in comparisons.values() if c[0] == 'larger']
    fixed = sum(all(r['requested'] in (4000, 8000) for r in c[3]) for c in large)
    print('October C33 · best inner validation score across models on each outer fold')
    print(f"Above 2,000 won on {len(large)} of {len(outcomes)} folds. "
          f"At most 2,000 won on {outcomes.count('smaller')}. Ties at four decimals · {outcomes.count('tie')}.")
    exact = any(5000 in entry['grid'] for key in comparisons for entry in folds[key])
    print(f'Of the larger wins, {fixed} selected 4,000 or 8,000.' +
          ('' if exact else ' No exact 5,000 request.'))
    paired = [r['heldout_comparison'] for _, small, _, chosen in large for r in chosen
              if r['grid'][r['heldout_comparison'][0]] == small]
    if paired:
        separate = [p[2] for p in paired if p[2] is not None]
        print(f'Held-out improvements on those folds · by budget {sum(p[1] > 0 for p in paired)}/{len(paired)}'
              + (f' · first and second hybrids with matching requests '
                 f'{sum(g > 0 for g in separate)}/{len(separate)}' if separate else
                 ' · no matching first and second hybrids'))
        print('The two fits can differ. Only inner validation chose the winners.')
    fixed_wins = {4000: set(), 8000: set()}
    for key, (_, small, _, _) in comparisons.items():
        better = min if folds[key][0]['metric'] == 'rmse' else max
        for b, wins in fixed_wins.items():
            score = better(r['grid'][b] for r in folds[key])
            if score != small and better(small, score) == score:
                wins.add(key)
    print(f'Folds beating the best at up to 2,000 · 4,000 on {len(fixed_wins[4000])} · '
          f'8,000 on {len(fixed_wins[8000])} · either on {len(set.union(*fixed_wins.values()))}.')
    planned = {key for key in comparisons if key[1] < tasks[key[0]]['c33_folds']}
    if len(planned) < len(comparisons):
        bigger = {key for key, values in comparisons.items() if values[0] == 'larger'}
        matched = set.union(*fixed_wins.values()) & planned
        print(f'October task and fold numbers in the current plan · {len(planned)} of {len(comparisons)}.')
        print('Folds improving on the best score at up to 2,000 within this plan · '
              f'4,000 or 8,000 on {len(matched)} · all larger requests on {len(planned & bigger)}.')
        print('Same fold numbers only. Training samples can change.')
    if only == 'all':
        print('Showing larger wins and ties. Add a task name for all folds and settings.')
    print('Task               Fold   Metric       ≤2,000   >2,000    Model       Requested    Used')
    for (task, fold), (outcome, small, large_score, chosen) in comparisons.items():
        if only == 'all' and outcome == 'smaller':
            continue
        for r in chosen:
            metric = _metric(r['metric'])
            print(f"{task:<19}{fold:>4}   {metric:<9} {small:8.4f} {large_score:8.4f}    "
                  f"{r['model']:<10} {r['requested']:>9,} {r['used']:>7,}")
            if only != 'all':
                print(f"    {r['allocation']} · {r['importance']} · internal evaluator {r['evaluator']} · "
                      f"{r['view_count']} views · step size {r['step_size']} · no augmentation")
                if outcome == 'larger':
                    smaller, gain, other = r['heldout_comparison']
                    if r['grid'][smaller] == small:
                        print(f'    Held-out gain against {smaller:,} · by budget {gain:+.6f} · ' +
                              ('second hybrid does not match' if other is None else
                               f'first against second hybrid {other:+.6f}'))
            if int(r['selected_budget']) != r['requested']:
                print(f"    First hybrid and summary differ. Summary requested {int(r['selected_budget']):,}.")
    print('Lower RMSE and higher Spearman or AUROC win. Feature counts refer to the first hybrid.')
    print('October settings require checks on the current training folds before use in predictions.')


def earlier_folds(earlier, path=EARLIER_FOLDS):
    """Count improvements only when the same held-out fold also reached the feature count."""
    results, sources = earlier
    scores = {(t, m, b): {} for t, models in results.items()
              for m in models for b in (2000, 4000, 8000)}
    gains = {}
    error = 'Check the October C33 fold scores and feature counts'
    with path.open(encoding='utf-8', newline='') as stream:
        for record in csv.DictReader(stream, delimiter='\t'):
            t, m = record['task'], record['model']
            b, f = int(record['requested']), int(record['fold'])
            if (b not in (4000, 8000) or (t, m, b) not in scores
                    or record['metric'] != sources[t][1] or not 0 <= f < sources[t][2]
                    or f in scores[t, m, b]):
                raise ValueError(error)
            base, candidate = float(record['heldout_at_2000']), float(record['heldout'])
            gain = base - candidate if record['metric'] == 'rmse' else candidate - base
            if (not math.isfinite(gain) or gain != float(record['gain'])
                    or int(record['used_at_2000']) != results[t][m][2000][1][f]
                    or int(record['used']) != results[t][m][b][1][f]
                    or scores[t, m, 2000].get(f, base) != base):
                raise ValueError(error)
            scores[t, m, 2000][f] = base
            scores[t, m, b][f] = candidate
            gains[t, m, b, f] = gain
    for (t, m, b), group in scores.items():
        # The table reports means to eight decimal places.
        if (len(group) != sources[t][2]
                or not math.isclose(math.fsum(group.values()) / len(group),
                                    results[t][m][b][0], rel_tol=0, abs_tol=5.1e-9)):
            raise ValueError(error)
    return gains


def show_earlier(earlier, task, gains):
    results, sources = earlier
    if task not in results:
        print('No comparable October C33 record for this task.')
        return
    _, metric, folds, seconds = sources[task]
    print(f'October C33 · separate held-out results · {folds} folds · '
          f'{seconds:,.1f} s for the entire successful attempt')
    print('Each result gives the mean score and the range of features used across folds.')
    models = results[task]
    print('Requested    ' + '    '.join(f'{m} {_metric(metric)}'.ljust(25) for m in models).rstrip())
    for budget in sorted(next(iter(models.values()))):
        observations = []
        for data in models.values():
            score, used = data[budget]
            observations.append(f'{score:.5f}  {min(used):,}–{max(used):,}'.ljust(25))
        print((f'{budget:>9,}    ' + '    '.join(observations)).rstrip())
    print('At 8,000 requested · folds using at least 5,000 and beating the 2,000 score')
    for name, data in models.items():
        reached = [f for f, count in enumerate(data[8000][1]) if count >= 5000]
        better = sum(gains[task, name, 8000, f] > 0 for f in reached)
        print(f'  {name:<8} reached 5,000 on {len(reached)}/{folds} · reached it and improved on {better}/{folds}')
    print('Use for discussion only. October’s separate rebuild sometimes gave different results.')


def budget_count(winners):
    choices = [set().union(*models.values()) for models in winners.values()]
    only = choices.count({2000})
    tied = sum(2000 in values for values in choices) - only
    return outcome_text(only, tied, len(choices))


def outcome_text(only, tied, total):
    ties = 'One more fold tied.' if tied == 1 else f'{tied} folds tied.'
    return (f'2,000 won outright on {only} of {total} verified folds. '
            f'{ties} Smaller budgets won on {total - only - tied}.')


def budget_line(winners, task):
    parts = []
    for (name, fold), models in sorted(winners.items()):
        if name == task:
            result = ' and '.join(model + ' ' + '/'.join(f'{b:,}' for b in budgets)
                                  for model, budgets in models.items())
            parts.append(f'fold {fold} {result}')
    if parts:
        return 'Winning model and requested features by fold · ' + ' | '.join(parts)


def read_pretraining(tasks, summary, path=PRETRAINING_FOLDS):
    selected = {name: record for name, record in tasks.items() if record['pretraining'] == 'yes'}
    when, snapshot = _fold_snapshot(selected, summary, path, 'pretraining')
    counts = _counts(snapshot)
    report = summary.split('\n\n', 2)[1]
    match = re.search(r'^Pretraining searches +(\d+) of (\d+) recorded complete\. '
                      r'All (\d+) remaining comparisons are eligible\.$', report, re.M)
    expected = (counts['verified'], sum(counts.values()), counts['retry'] + counts['first'])
    if (not match or tuple(map(int, match.groups())) != expected
            or counts.keys() - {'verified', 'retry', 'first'}):
        raise ValueError('Check the pretraining comparisons against the dated summary')
    return when, snapshot


def show_folds(snapshot, only=None, *, pretraining=False):
    when, records = snapshot
    label = 'Pretraining comparisons' if pretraining else 'Original Pruned'
    print(f'{label} · {when} · folds 0 to 4')
    if only:
        label = 'Failed original searches, check retry status on ARC' if only == 'failed' else FOLD_LABELS[only]
        print(label + (' (by exclusion)' if only == 'first' else ''))
        if not any(only in folds for folds in records.values()):
            print('No folds in this category.')
            return
        for task, folds in records.items():
            indices = [str(i) for i, flag in enumerate(folds) if flag == only]
            if indices:
                print(f"{task:27} {', '.join(indices)}")
        return
    if pretraining:
        counts = _counts(records)
        print(f"{counts['verified']} verified · {counts['first']} first attempts · "
              f"{counts['retry']} retries after a time limit")
        print('The four training objectives per fold are separate.')
    else:
        if _counts(records)['recorded']:
            print('recorded = finished on ARC, score check pending')
        if _counts(records)['stopped']:
            print('stopped = worker interrupted while its allocation was still running')
        if _counts(records)['unknown']:
            print('unknown = no fresh individual status. Earlier first attempts were inferred by exclusion.')
        else:
            print('first = ready for the first attempt (by exclusion) · retry = after a time limit')
        print('views = waiting for FLAb · failed = check retry status on ARC')
    print('Task'.ljust(27), ' '.join(f'{i:<8}' for i in range(5)).rstrip())
    for name, folds in records.items():
        print(name.ljust(27), ' '.join(f'{value:<8}' for value in folds).rstrip())


def fold_descriptions(folds, *, inferred=True):
    labels = dict(FOLD_LABELS, unknown='No fresh individual status')
    if 'unknown' in folds:
        labels['failed'] = 'Failed, check retry status on ARC'
    for flag, label in labels.items():
        indices = [str(i) for i, status in enumerate(folds) if status == flag]
        if indices:
            detail = 'fold ' if len(indices) == 1 else 'folds '
            group = 'all 5 folds' if len(indices) == 5 else detail + ', '.join(indices)
            yield f"{label} · {group}" + (' (by exclusion)' if inferred and flag == 'first' else '')


def task_folds(snapshot, name, *, pretraining=False):
    when, records = snapshot
    print(('Pretraining comparisons' if pretraining else 'Original Pruned') + ' · ' + when)
    for part in fold_descriptions(records[name], inferred=not pretraining):
        print('  ' + part)


def briefs(text):
    return re.findall(r'^\| \[(.*?)\]\(\.\./PAPER2_DATASETS/(\w+)\.md\) \| (.+) \|$', text, re.M)


def show_result(key, results):
    number, title, before, now, check = results[key]
    print(f'Paper {number} · {key} · {title}')
    if number == 3:
        print('Paper 3 is on hold for the Cliff settings review of similarity and distance coefficients.')
    print(f'Planned calculations at 1e8bd145 and on the Mac respectively  {before} and {now}')
    print(textwrap.fill(check, width=88))


def paper_summary(number, results):
    if number == 3:
        print('Paper 3 is on hold for the Cliff settings review of similarity and distance coefficients.')
    entries = {k: v for k, v in results.items() if v[0] == number}
    print(f'Paper {number} · Planned calculations per comparison')
    print('First count from 1e8bd145. Second count from the Mac. Both exclude later noise folds.')
    for key, (_, title, before, now, _) in entries.items():
        print(f'{before:3}  {now:3}  {key:<28}  {title}')
    print('Use --result followed by the name for what still needs checking.')


def task_summary(name, item, snapshot, pretraining, winners, *, earlier=None, methods=None):
    print(f"{item['name']} · {name}")
    task_folds(snapshot, name)
    if methods:
        for method in ('Capped', 'Uncapped'):
            for (task, fold), verified in methods[method].items():
                if task == name:
                    print(f'{method} fold {fold} · ' +
                          ('verified' if verified else 'recorded complete, score check pending'))
    line = budget_line(winners, name)
    if line:
        print(textwrap.fill(line, width=88))
    if earlier and 'unknown' in snapshot[1][name]:
        print(f'Earlier original searches · {earlier[0]} · historical only')
        for state in fold_descriptions(earlier[1][name]):
            print('  ' + state)
    if item['pretraining'] == 'yes':
        task_folds(pretraining, name, pretraining=True)
    print('Models for the Full and Reduced comparisons  ' + ', '.join(item['models']))
    print('Pruned plan  5 original folds' + (' and 5 each for capped and uncapped' if item['donors'] else ''))
    print(_c33_plan(item))
    print('Donors  ' + (', '.join(item['donors']) or 'none registered'))
    for key, title in [('paper2', 'Paper 2'), ('paper3', 'Paper 3'),
                       ('comparisons', 'Across tasks'), ('conditions', 'Noise conditions')]:
        if item[key]:
            print(textwrap.fill(title + '  ' + ', '.join(item[key]), width=88,
                                subsequent_indent='    '))
    if item['pretraining'] == 'yes':
        print('Pretraining plan  4 training objectives per fold after the comparisons')
    print('The plan includes conditional work. Use --result for the remaining checks.')


def choices(text):
    """The index and the individual explanations come from the same questions file."""
    start, end = '## What still needs a decision?', '## Earlier questions and answers'
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError('Check the decisions index in PAPERS_LEDGER_QUESTIONS.md')
    source = text.split(start)[1].split(end)[0]
    areas, items = {}, {}
    current = None
    for part in re.split(r'\n(?=###)', source)[1:]:
        title, _, body = part.partition('\n')
        level, _, name = title.partition(' ')
        key, _, heading = name.partition(' · ')
        if not re.fullmatch('[a-z0-9_]+', key) or key in areas or key in items or not heading:
            raise ValueError(f'Check decision heading {title}')
        if level == '###':
            current = key
            areas[current] = (heading, [])
        elif level == '####' and current and body.strip():
            areas[current][1].append(key)
            items[key] = (heading, body.strip())
        else:
            raise ValueError(f'Check decision text for {title}')
    if not areas or any(not members for _, members in areas.values()):
        raise ValueError('Empty section in the decisions index')
    return areas, items


def show_choices(topic):
    areas, items = choices(QUESTIONS.read_text(encoding='utf-8'))
    if not topic:
        print('The current searches can continue. Check Reduced before using it for prediction.')
        for key, (title, _) in areas.items():
            print(f'  --choices {key:<12}  {title}')
        print('For one question use --choices reduced, --choices stopping or --choices c21.')
        print('Training checks and paper results are separate. No settings change here.')
    elif topic in areas:
        title, names = areas[topic]
        print(title)
        for name in names:
            print(textwrap.fill(f'  --choices {name}  {items[name][0]}', width=88,
                                subsequent_indent='      '))
    elif topic in items:
        title, body = items[topic]
        print(title)
        print()
        show_text(body)
    else:
        raise ValueError('Unknown question. Use --choices for the index or --result for a comparison.')


def _section_text(text, title):
    lines = re.split(r'\n#{2,3} ' + re.escape(title) + r'\n', text, maxsplit=1)[1]
    lines = re.split(r'\n#{2,3} ', lines, maxsplit=1)[0]
    return lines.strip()


def section(text, title):
    show_text(_section_text(text, title))


def show_text(text):
    for paragraph in re.split(r'\n\n|\n(?=- |\d+\. )', text):
        if paragraph.startswith('|'):
            show_table(paragraph)
            print()
        else:
            print(textwrap.fill(plain(paragraph), width=88), end='\n\n')


def show_table(paragraph):
    """Keep the units and each option together when reading a comparison in Terminal."""
    headings, *entries = [[plain(p.strip()) for p in line.strip('|').split('|')]
                          for line in paragraph.splitlines()]
    if headings in (['Pruned method', 'Planned', 'Recorded complete', 'Verified', 'Awaiting checks', 'Failed', 'Unnamed'],
                    ['Representation', 'Manhattan', 'Cosine', 'Minkowski p = 0.5'],
                    ['Importance method', 'Weighted RMSE', 'Change in RMSE']):
        values = [headings] + [v for v in entries
                               if not all(re.fullmatch(r':?-+:?', item) for item in v)]
        if not entries or any(len(v) != len(headings) for v in values):
            label = 'Pruned' if headings[0] == 'Pruned method' else 'hERG Ki'
            raise ValueError(f'Check the {label} table for ' + headings[0])
        widths = [max(map(len, items)) for items in zip(*values)]
        for first, *scores in values:
            print('  '.join([first.ljust(widths[0]),
                             *(v.rjust(w) for v, w in zip(scores, widths[1:]))]))
        return
    for values in entries:
        if all(re.fullmatch(r':?-+:?', v) for v in values):
            continue
        if len(values) != len(headings):
            raise ValueError('Check the table for ' + headings[0])
        name, *numbers = values
        if headings == ['Status', 'Original folds']:
            print(f'{numbers[0]:>3}  {name}')
        elif headings[1:] == ['Calculations ready', 'Beyond waiting jobs']:
            print(f'{numbers[0]:>3} ready  {numbers[1]:>3} beyond waiting jobs  {name}')
        else:
            print(textwrap.fill(name, width=88))
            for label, value in zip(headings[1:], numbers):
                print(textwrap.fill(f'  {label}  {value}', width=88, subsequent_indent='    '))


TOPICS = {'queue': 'Are enough jobs waiting?', 'folds': 'Where are all 195 folds?', 'cliffs': 'Activity cliffs', 'pretraining': 'Pretraining', 'searches': 'Initial searches',
          'sequence': 'Sequence models and importance methods', 'noise': 'Paper 3 similarity and noise',
          'distances': 'hERG Ki distances on ARC',
          'budgets': 'Which searches went above 2,000 features?',
          'remaining': 'What has to be true before only monitoring remains'}


def _arc_command(action='all'):
    """Print a reviewed command only when the guide and the pinned version agree."""
    page = ARC.read_text(encoding='utf-8')
    prefix = 'cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && '
    reader = (prefix + 'L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && '
              'git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L"')
    heading, expected = {
        'all': ('Run without the chat', reader),
        'paper2-session': ('Open the checked Paper 2 experiments',
                           'srun --clusters=arc -p interactive --time=04:00:00 --cpus-per-task=4 --mem=16G --pty /bin/bash'),
        'open-paper2': ('Inside the ARC session for Paper 2',
                        prefix + 'L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && '
                        'git --no-pager show cc1e95d93254:tests/slurm_scripts/papers_december.py > "$L" && '
                        'python3 -Bu "$L" open-paper2 --wait'),
        'paper2-status': ('Check Paper 2 progress',
                          prefix + 'git --no-pager show f60bfb6d0722:PAPERS_LEDGER_REVIEW/paper2_arc.py'
                          ' | /data/stat-cadd/scat9264/py311-kirby/bin/python3 -B - --progress'),
        'queue': ('Check how many jobs are needed now', reader + ' queue'),
        'status': ('Check the queue after submission', reader + ' counts'),
        'paper2': ('Preview Paper 2 on ARC', prefix + 'git --no-pager show 0ee3470aaaa5:PAPERS_LEDGER_REVIEW/paper2_arc.py'
                   ' | /data/stat-cadd/scat9264/py311-kirby/bin/python3 -B -'),
        'checks': ('Check Crop, C01 and Pruned scores together', reader + ' checks'),
        'scores': ('Verify Pruned scores and times', reader + ' scores'),
        'groups': ('Check the augmentation split', reader + ' groups'),
        'c01-check': ('Check C01 on CDR L3', reader + ' c01-check'),
        'crop': ('First Crop check on ARC', reader + ' crop'),
        'crop-status': ('Crop counts and imports on ARC', reader + ' crop-status'),
    }[action]
    if page.count('\n## ' + heading + '\n') != 1:
        raise ValueError('Check the December ARC instructions')
    lines = _section_text(page, heading).split('```bash\n')
    if len(lines) != 2 or lines[1].split('\n```', 1)[0] != expected:
        raise ValueError('Check the December ARC reader command')
    return expected


def _queue_commands():
    """Check the two commands for a transfer and a preview only."""
    page = ARC.read_text(encoding='utf-8')
    if page.count('\n## Queue ahead on ARC\n') != 1:
        raise ValueError('Check the queue preview heading in PAPERS_ARC_NEXT.md')
    commands = _section_text(page, 'Queue ahead on ARC')
    scripts = re.findall(r'^```bash\n([^\n]+)\n```$', commands, re.M)
    digests = re.findall(r'^Queue preview SHA256 `([a-f0-9]{64})`$', commands, re.M)
    if len(digests) != 1 or len(scripts) != 2:
        raise ValueError('Check the queue preview in PAPERS_ARC_NEXT.md')
    transfer, preview = scripts
    copy = re.fullmatch(r'scp (/[\w./-]+) scat9264@arc-login\.arc\.ox\.ac\.uk:(/data/stat-ecr/scat9264/papers/)', transfer)
    if not copy:
        raise ValueError('Check the queue preview transfer')
    source = Path(copy[1])
    digest, = digests
    if (digest != '9438890b11b86ffb44b64ad3abb5edf2be59cb2ebd090bbc0146f6739c1c5f3d'
            or source.name != f'papers_queue_{digest[:12]}.pyz'
            or preview != _arc_command('queue') + ' --ahead 39'):
        raise ValueError('Check the file and arguments in the ARC queue preview')
    if COPY:
        _check_copy(source, digest)
    elif not source.parent.is_dir():
        print(f'Queue preview not checked. Connect the drive containing {source.parent} before copying.',
              file=sys.stderr)
    elif not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError('The queue preview is missing or has changed. Check the saved copy.')
    return transfer, preview


def next_queue():
    transfer, preview = _queue_commands()
    print('Instructions only. Nothing copied or submitted. Paste one command at a time.')
    print('\n1. Mac · copy only if missing on ARC. Wait for the transfer to finish.')
    print(transfer)
    _queue_instructions(preview)


def _queue_instructions(preview):
    print('\nThe 16 jobs requested on 28 December were accepted. Check current coverage before adding jobs.')
    print('2. ARC login · preview 16 retries and 23 C04 calculations. Paper 3 is on hold.')
    print('The preview subtracts spare jobs. Reduce --ahead as work opens. Use 0 for ready work alone.')
    print(preview)
    print('\n3. Still on ARC login, check the proposed jobs and times.')
    print('Only the command printed by the preview submits jobs. Job numbers stay in the saved report.')


def _private_commands(where):
    additions = where == 'additions'
    parallel = where in ('parallel', 'moleculeace')
    if parallel:
        marker, kind, prefix = '### Check distances in parallel on ARC', 'Interactive', 'check_parallel'
    elif additions:
        marker, kind, prefix = '### Check added features on hERG Ki', 'Added features', 'check_added_features'
    else:
        marker, kind, prefix = '### Check the worker without changing ARC', 'Worker', 'check_worker'
    page = ARC.read_text(encoding='utf-8')
    if page.count(marker) != 1:
        raise ValueError(f'Check the {kind} preview in PAPERS_ARC_NEXT.md')
    section = re.split(r'\n#{1,3} ', page.split(marker, 1)[1], maxsplit=1)[0]
    commands = re.findall(r'^```bash\n([^\n]+)\n```$', section, re.M)
    digests = re.findall('^' + kind + r' preview SHA256 `([a-f0-9]{64})`$', section, re.M)
    if len(commands) != 3 or len(digests) != 1:
        raise ValueError('Check the three ARC preview commands and the file digest')
    transfer, allocation, run = commands
    copy = re.fullmatch(r'scp (/[\w./-]+) [\w.-]+@[\w.-]+:(/[\w./-]+/)', transfer)
    if not copy or not re.fullmatch(
            r'srun --clusters=arc -p interactive --time=\d\d:\d\d:\d\d '
            r'--cpus-per-task=\d+ --mem=\d+G --pty /bin/bash', allocation):
        raise ValueError('Check the preview transfer and interactive allocation commands')
    source = Path(copy[1])
    digest, = digests
    if (source.name != f'{prefix}_{digest[:10]}.sh'
            or run != f'bash {copy[2]}{source.name}'):
        raise ValueError('The Mac and ARC preview destinations do not match')
    if parallel and digest != '559d7ded406ce1cc7f366b3e2931e4384fcb3f4c2659f7a96c4bba0a483fd4a8':
        raise ValueError('Check the distance file. The earlier copy omitted run_dataset.py.')
    if parallel and (allocation != 'srun --clusters=arc -p interactive --time=04:00:00 '
                                   '--cpus-per-task=8 --mem=64G --pty /bin/bash'
                     or transfer != f'scp /Volumes/seagate/papers_ledger_20261216/{source.name} '
                     'scat9264@arc-login.arc.ox.ac.uk:/data/stat-ecr/scat9264/papers/'):
        raise ValueError('Check the interactive preview resources and transfer paths')
    if not parallel and (
            allocation != 'srun --clusters=arc -p interactive --time=00:59:00 '
            '--cpus-per-task=8 --mem=64G --pty /bin/bash'
            or transfer != f'scp /Volumes/seagate/papers_ledger_20261216/{source.name} '
            'scat9264@arc-login.arc.ox.ac.uk:/data/stat-ecr/scat9264/papers/'
            or digest != ('40617c4774d7b24c4fda766a61e2202761b8959166b6cd23e65ec14078005196'
                          if additions else
                          'c4646d9dfc301e8fad3ee60f4c0cc40c8ef4252b83a4a880a62f4c6e961c55df')):
        raise ValueError(f'Check the separate {kind} preview, allocation and transfer')
    if COPY:
        _check_copy(source, digest)
    else:
        if not source.parent.is_dir():
            # Allow reading this guide on a machine without the external drive.
            print(f'Preview not checked. Connect the drive containing {source.parent} '
                  'and check again before copying.', file=sys.stderr)
        elif not source.is_file():
            raise ValueError(f'{kind} preview missing at {source}. Check the saved copy.')
        elif hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f'{kind} preview changed at {source}. Check the saved copy.')
    return commands


def _current_commands():
    return _private_commands('worker')


def _sessions():
    transfer, preview = _queue_commands()
    if COPY:
        print('ARC login · the queue command matches the Mac copy.')
    else:
        _, source, target = transfer.split()
        folder = Path(source).parent
        if sys.platform == 'darwin' and not folder.is_dir():
            raise ValueError(f'Connect Seagate to the Mac. The queue command belongs in {folder}.')
        guide = terminal_copy(folder) if folder.is_dir() else None
        print('Mac Terminal · copy once and wait for the transfer to finish.')
        if guide:
            print('scp', source, guide, target)
            print('\nARC login · check the copy and show the preview command.')
            print(f'python3 -B {target.split(":", 1)[1]}{guide.name} --next sessions')
            return
        print(transfer)
        print('\nARC login · preview only.')
    print(preview)


def live_session():
    """Only print the checked production command for one free allocation."""
    heading = 'Concurrent interactive work'
    page = ARC.read_text(encoding='utf-8')
    if page.count(f'\n## {heading}\n') != 1:
        raise ValueError('Check the instructions for concurrent interactive work')
    commands = re.findall(r'^```bash\n([^\n]+)\n```$', _section_text(page, heading), re.M)
    if commands != [
            'srun --clusters=arc -p interactive --time=04:00:00 --cpus-per-task=8 --mem=64G --pty /bin/bash',
            'cd /data/stat-ecr/scat9264/KIRBy && '
            '[[ ${SLURM_JOB_ID:?Use an ARC interactive session} =~ ^[1-9][0-9]*$ && '
            '${SLURM_CLUSTER_NAME:-} = arc && ${SLURM_JOB_PARTITION:-} = interactive && '
            '$(hostname -s) != *login* ]] && bash tests/slurm_scripts/papers_worker.sh '
            '--run /data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7']:
        raise ValueError('Check the ARC allocation and the general worker command for this run')
    print('ARC login · one tab per new allocation. Skip in a free 8 CPU, 64G session.')
    print(commands[0])
    print('\nInside each allocation · run once. The ledger assigns work. A time limit uses an attempt.')
    print(commands[1])


def c33_session(*, times=False):
    """Print the pinned preview from the guide after checking the run and revision."""
    heading = 'Preview C33 before prediction'
    page = ARC.read_text(encoding='utf-8')
    if page.count(f'\n## {heading}\n') != 1:
        raise ValueError('Check the C33 preview instructions')
    commands = re.findall(r'^```bash\n([^\n]+)\n```$', _section_text(page, heading), re.M)
    revision = '52c4258b3009'
    expected = ('cd /data/stat-ecr/scat9264/KIRBy && git fetch --no-tags origin similarity-metrics-study && '
                f'git --no-pager show {revision}:tests/slurm_scripts/papers_c33.sh | bash -s -- {revision} '
                '/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7')
    if commands != [expected]:
        raise ValueError('Check the C33 preview revision and run')
    if times:
        print('Inside a free ARC interactive session · check saved Pruned scores and times')
        print(expected + ' --budget-times')
    else:
        print('Inside a free ARC interactive session · preview all tasks')
        print(expected)


def next_check(where):
    """Print the instructions from the runbook. Never run a transfer or start a job."""
    if COPY and where in ('mac', 'both', 'ahead'):
        raise ValueError('Use Terminal on the Mac to check the transfer files.')
    if where in ('c33', 'times'):
        return c33_session(times=where == 'times')
    if where == 'live':
        return live_session()
    if where == 'ahead':
        return next_queue()
    if where == 'worker':
        where = 'all'
    if where == 'open-paper2':
        session = _arc_command('paper2-session')
        launch = _arc_command(where)
        print('ARC login · skip in a free interactive session with at least 4 CPUs and 16G.')
        print(session)
        print('Inside the allocation · run once and leave the terminal open.')
        print(launch)
        return
    if where in ('all', 'queue', 'status', 'paper2', 'paper2-status', 'checks', 'scores',
                 'groups', 'crop', 'crop-status', 'c01-check'):
        print(_arc_command(where))
        return
    if where == 'distances':
        where = 'parallel'
    if where == 'sessions':
        return _sessions()
    if where in ('mac', 'login', 'node'):
        transfer, allocation, review = _current_commands()
        print({'mac': transfer, 'login': allocation, 'node': review}[where])
        return
    commands = _private_commands(where)
    transfer, allocation, run = commands
    if where == 'examples':
        print('Inside a free ARC session after copying the worker check')
        print(run)
        print('The report checks all five hERG Ki folds. No fits or submissions.')
        return
    additions = where == 'additions'
    parallel = where in ('parallel', 'moleculeace')
    if parallel:
        print('Private ARC checks finished. Use --next live for open production work.')
        if not COPY:
            print('1. On the Mac, copy the file once for all sessions.')
            print(transfer)
        print('\n2. Reuse a free ARC interactive session with 8 CPUs and 64G.')
        print('If needed, request a session on ARC login and wait for a compute node.')
        print(allocation)
        if where == 'parallel':
            print('\n3. Inside each of two separate sessions, run the same command once.')
            print('One checks Paper 2 C04 and one checks Paper 3 S01 on hERG Ki.')
            print(run)
            print('Both saved results passed. No repeat fits needed.')
            print('Keep the final comparison of the five folds.')
        else:
            print('\n3. Inside a free session, recheck the 30 saved MoleculeACE targets only if needed.')
            print(run + ' moleculeace')
            print('The private check finished. This command reads the result without requesting a retry.')
        return
    if where == 'saved':
        print('Repeat the saved 29 December worker check. No new fits or submissions.')
        print('Compare inner scores, features used and scoring times at 1,000 and 2,000 for each model.')
        if not COPY:
            print('Mac · copy once')
            print(transfer)
        print('ARC login · skip if you have a free 8 CPU, 64G session')
        print(allocation)
        print('Inside the allocation')
        print(run)
        return
    if where == 'both':
        transfer, preview = _queue_commands()
        _, queue_path, target = transfer.split()
        _, worker_path, destination = commands[0].split()
        if target != destination:
            raise ValueError('The two previews must go to the same ARC directory')
        print('Instructions only. Nothing copied or submitted. Paste one command at a time.')
        print('\n1. On the Mac, copy both files and wait for the transfer to finish.')
        print(f'scp {queue_path} {worker_path} {target}')
        _queue_instructions(preview)
        print('\nSeparate worker check. The queue preview needs no interactive allocation.')
    else:
        print('Read the saved hERG Ki fits, C04, S01 and MoleculeACE. Check queue coverage without refitting.')
        if not COPY:
            print('1. In your Mac terminal, copy the preview to ARC.')
            print(commands[0])
    if additions:
        print('Both SVM fits matched the original fold. Repeat only if needed. No new fits.')
    else:
        print('The worker check reads saved results including Ang2. No fits or submissions.')
    print('The check leaves production code, settings, attempts and jobs alone.')
    step = 4 if where == 'both' else 2
    print(f'\n{step}. On ARC login, if you need an interactive allocation, run this and wait for a node.')
    print(commands[1])
    print(f'\n{step + 1}. Inside the allocation, run the check and keep the terminal summary.')
    print(commands[2])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--result', metavar='NAME', help='e.g. c21, s01, n43 or prediction_intervals')
    group.add_argument('--paper', type=int, choices=[2, 3])
    group.add_argument('--folds', nargs='?', const='all', choices=('all', 'pretraining', *FOLD_LABELS),
                       help='dated original Pruned folds, optionally by status, or pretraining comparisons')
    group.add_argument('--task', metavar='NAME', help='e.g. qm9, herg or ginkgo_acsins')
    group.add_argument('--intake', nargs='?', const='', metavar='DATASET')
    group.add_argument('--c33', nargs='*', metavar='TASK',
                       help='compare C33 and Pruned on all tasks or name one or more prediction tasks')
    group.add_argument('--budget-winners', nargs='?', const='all', metavar='TASK',
                       help='October C33 inner scores by fold and the settings used for prediction')
    group.add_argument('--budget-times', nargs='?', const='all', metavar='TASK',
                       help='saved scores, used features and times for all tasks or one task')
    group.add_argument('--topic', choices=TOPICS)
    group.add_argument('--choices', nargs='?', const='', type=str.lower, metavar='TOPIC',
                       help='list decisions or read one, e.g. paper2, cliffs, reduced or c21')
    group.add_argument('--next', nargs='?', const='all', choices=(
        'both', 'all', 'mac', 'login', 'node', 'queue', 'ahead', 'status', 'paper2', 'distances', 'additions',
        'open-paper2', 'paper2-status',
        'parallel', 'moleculeace', 'sessions', 'examples', 'worker', 'saved', 'live',
        'c33', 'times', 'crop', 'crop-status', 'groups', 'checks', 'scores', 'c01-check'),
                       help='ARC ledger (worker), combined private checks (checks), 29 December check (saved), Crop imports (crop-status), terminal copy (sessions), '
                            'live ledger sessions (live), private Crop check (crop), augmentation split (groups), C33 preview (c33), verified Pruned results (scores), current original timings (times), private checks (parallel), saved distances (examples), MoleculeACE review (moleculeace), live counts (status), '
                            'Paper 2 eligibility (paper2), open C01 and C04 (open-paper2), live counts (paper2-status), '
                            'demand (queue), advance jobs (ahead) or both previews (both)')
    group.add_argument('--run', type=Path, help='compare a saved Papers plan with this checklist')
    parser.add_argument('--details', action='store_true', help='list each difference with --run')
    group.add_argument('--check', action='store_true', help='compare both outlines and the Mac plan')
    args = parser.parse_args(argv)
    if args.details and not args.run:
        parser.error('--details requires --run')
    try:
        if COPY and (args.run or args.check):
            raise ValueError('This dated copy reads the list. Run plan checks in the repository on the Mac.')
        if args.run:
            sys.path.insert(0, str(ROOT / 'tests'))
            from experiments.papers import master_run
            master_run.report(args.run, read_tasks(), details=args.details)
            return 0
        if args.next:
            next_check(args.next)
            return 0
        summary = SUMMARY.read_text(encoding='utf-8')
        review = RESULTS.read_text(encoding='utf-8')
        results = table(review)
        tasks = read_tasks()
        if args.budget_winners:
            folds = read_budget_choices(read_earlier(tasks))
            show_budget_choices(tasks, folds, args.budget_winners)
            return 0
        budgets = args.budget_times or args.task or args.check or args.topic == 'budgets'
        if args.folds or budgets or args.c33 is not None or args.topic == 'folds':
            snapshot = read_folds(tasks, summary)
            details = {}
            latest, methods = later_scores(tasks, summary, snapshot, details=details)
            recent = {key: scores for key, scores in methods['Original'].items() if scores}
        if args.c33 is not None:
            outcomes = read_outcomes(snapshot)
            for key, models in recent.items():
                selected = set().union(*models.values())
                outcomes[key] = ('win' if selected == {2000} else 'tie' if 2000 in selected else 'smaller', 'yes')
            show_c33(tasks, latest, read_earlier(tasks), args.c33, outcomes=outcomes)
            return 0
        if budgets:
            times = read_times(tasks)
            check_times(times, snapshot)
            winners = read_budgets(tasks, snapshot)
            outcomes = read_outcomes(snapshot)
            if args.budget_times or args.check:
                earlier = read_earlier(tasks)
                gains_by_fold = earlier_folds(earlier)
                if args.check:
                    read_budget_choices(earlier)
            if args.budget_times:
                show_times(tasks, times, args.budget_times, outcomes, earlier, gains_by_fold)
                show_recent_scores(args.budget_times, details)
                if args.budget_times == 'all' or args.budget_times in earlier[0]:
                    task = '' if args.budget_times == 'all' else ' ' + args.budget_times
                    print(f'October inner validation winners · --budget-winners{task}')
                return 0
            values = [value for value, _ in outcomes.values()]
            counts = outcome_text(values.count('win'), values.count('tie'), len(values))
            winners.update(recent)
            for result in (counts, budget_count(winners)):
                if result not in _section_text(summary, TOPICS['budgets']):
                    raise ValueError('Check the budget totals against the verified original folds')
        if args.folds == 'pretraining' or args.task or args.check:
            pretraining = read_pretraining(tasks, summary)
        if args.folds:
            if args.folds == 'pretraining':
                show_folds(pretraining, pretraining=True)
            else:
                if args.folds in ('all', 'recorded'):
                    for line in summary.split('\n\n', 2)[1].splitlines():
                        if line.startswith(('Saved plan ', 'Score checks ')):
                            print(re.sub(r' {2,}', ' · ', line))
                if args.folds in ('first', 'retry', 'stopped', 'running'):
                    print('Historical list only. Use --next status for current ARC jobs.')
                    show_folds(snapshot, args.folds)
                else:
                    show_folds(latest, None if args.folds == 'all' else args.folds)
            return 0
        if args.check:
            sys.path.insert(0, str(ROOT / 'tests'))
            from experiments.papers.master_check import check, decision_index
            areas, items = choices(QUESTIONS.read_text(encoding='utf-8'))
            decision_index(areas, results)
            check(ROOT, results, tasks, briefs(review))
            print(f'{len(items)} discussion topics in the index. Some can wait for results.')
            return 0
        if not any((args.paper, args.task, args.result, args.topic, args.choices is not None, args.intake is not None)):
            report = summary.split('\n\n', 2)[1].splitlines()
            for line in report[1:]:
                if line.startswith('Saved plan '):
                    print('Dated ARC report · ' + line.removeprefix('Saved plan').strip())
                elif line.startswith(('Queue ', 'Ginkgo ', 'Initial sweeps ',
                                      'First paper experiments ', 'Paper 3 ')):
                    print(re.sub(r' {2,}', ' · ', line))
            action, = [line.removeprefix('Next on ARC').strip() for line in report
                       if line.startswith('Next on ARC')]
            print('Next · ' + action)
            print(f'python3 -B {COPY or Path(__file__).resolve()} --next')
            print('Options · --next live, --folds, --choices, --intake, --c33, --budget-times, '
                  '--budget-winners · ARC login command with --next')
            return 0
        print('From the master list. No live ARC status or result checks.')
        if args.result:
            key = args.result.lower()
            if key not in results:
                parser.error('Unknown comparison. See --paper 2 or --paper 3.')
            show_result(key, results)
            if key in ('c04', 's01'):
                print('Use --topic distances to read the private hERG Ki scores.')
        elif args.paper:
            paper_summary(args.paper, results)
        elif args.task:
            if args.task not in tasks:
                parser.error('Unknown task. See PAPERS_LEDGER_REVIEW/tasks.tsv or --intake.')
            task_summary(args.task, tasks[args.task], latest, pretraining, winners,
                         earlier=snapshot, methods=methods)
            show_recent_scores(args.task, details)
            for (task, fold), (result, detail) in outcomes.items():
                if task == args.task and detail == 'pending':
                    label = {'win': '2,000 won', 'tie': '2,000 tied', 'smaller': 'A smaller budget won'}
                    print(f'Fold {fold} · {label[result]}. Individual model report pending.')
            if args.task in times:
                print(f'Scores and times · {snapshot[0]} · --budget-times {args.task}')
        elif args.topic:
            print(TOPICS[args.topic])
            section(review if args.topic == 'distances' else summary, TOPICS[args.topic])
        elif args.choices is not None:
            show_choices(args.choices)
        else:
            intake = briefs(review)
            if not args.intake:
                section(review, 'Initial sweep status')
                print('Use --intake followed by a name for the outstanding checks.')
                print(textwrap.fill(', '.join(name for name, _, _ in intake), width=88))
            else:
                for name, path, detail in intake:
                    if args.intake.lower() in (name.lower(), path.lower()):
                        print(f'{name} · PAPER2_DATASETS/{path}.md · initial sweep held')
                        print(textwrap.fill(plain(detail), width=88))
                        break
                else:
                    parser.error('Unknown dataset. See --intake for the names.')
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, ImportError) as exc:
        print(f'Cannot confirm the master list. {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
