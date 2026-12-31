"""Read original Pruned budgets for both papers without starting or changing a fit."""
import csv
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from statistics import fmean, median

from experiments.papers import audit, main_augmentation, pruned_winners


# This is the list to check in the saved December results. It never sets a search budget.
BUDGETS = (10, 25, 50, 100, 250, 500, 1000, 2000)


def _seconds(value):
    """Some older results do not have a time. Never report an unmeasured fit as free."""
    if type(value) in (int, float) and math.isfinite(value) and value > 0:
        return value
    return None


def _costs(path, source, attempt_seconds, *, method='none'):
    """Read one verified method. Uncapped additions can exceed the requested budget."""
    from experiments.reduced_search import clean_tier

    if method not in ('none', *main_augmentation.METHODS):
        raise ValueError('Check the Pruned method before reading times')
    task, fold, models = source['task'], source['fold'], source['models']
    choose = min if source['lower_is_better'] else max
    records = defaultdict(dict)
    query = """SELECT model, budget, allocation_method, importance_method, internal_evaluator,
                      rep_count, score_mean, n_features, time_seconds
               FROM results WHERE tier=? AND objective='predictive' AND aug_strategy=?
                 AND rep_subset='all' AND tune=''"""
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        for name, budget, allocation, importance, evaluator, count, score, width, seconds in db.execute(
                query, (clean_tier(task), method)):
            budget = int(budget)
            key = allocation, importance, evaluator, count
            by_setting = records[name, budget]
            if (name not in models or budget not in BUDGETS or key in by_setting
                    or type(score) not in (float, int) or not math.isfinite(score)
                    or type(width) is not int or width < 1 or (method != 'uncapped' and width > budget)):
                raise ValueError(f'Check the saved {method if method != "none" else "original"} configuration in {path}')
            by_setting[key] = score, width, _seconds(seconds)

    for name, model in models.items():
        previous = None
        for budget in BUDGETS:
            fits = records[name, budget]
            best = model['budgets'][str(budget)]
            if not fits or choose(v[0] for v in fits.values()) != best['score']:
                raise ValueError(f'Check the saved score for {task} fold {fold} {name} at {budget}')
            widths = [w for s, w, _ in fits.values() if s == best['score']]
            if len(widths) != len(best['winners']):
                raise ValueError(f'Check the tied scores for {task} fold {fold} {name} at {budget}')
            timed = [s for _, _, s in fits.values() if s is not None]
            other = records[name, previous] if previous else {}
            # Pruning can leave different settings at two budgets. Compare time on common fits.
            shared = other.keys() & fits.keys()
            matched = [(other[k], fits[k]) for k in shared
                       if other[k][2] is not None and fits[k][2] is not None]
            yield dict(task=task, fold=fold, model=name, metric=source['metric'], budget=budget,
                       lower_is_better=source['lower_is_better'],
                       score=best['score'], tied_settings=len(widths), min_features=min(widths),
                       max_features=max(widths), available_features=sum(source['widths'].values()),
                       scored=len(fits), timed=len(timed),
                       measured_seconds=math.fsum(timed) if timed else None,
                       median_seconds=median(timed) if timed else None,
                       previous_budget=previous, common_settings=len(shared),
                       timed_pairs=len(matched),
                       previous_seconds=math.fsum(a[2] for a, b in matched) if matched else None,
                       current_seconds=math.fsum(b[2] for a, b in matched) if matched else None,
                       wider_pairs=sum(b[1] > a[1] for a, b in matched),
                       latest_attempt_seconds=_seconds(attempt_seconds))
            previous = budget


def _print_costs(costs, *, label='original'):
    print(f'Budget times | {label} Pruned | inner validation | 1,000 then 2,000 requested features | '
          'seconds for the same settings across all inner folds | excludes pruning and shared work')
    by_model = defaultdict(dict)
    for item in costs:
        by_model[item['task'], item['model']][item['fold'], item['budget']] = item
    for (task, name), scores in sorted(by_model.items()):
        folds = sorted({f for f, b in scores})
        one, two = [[scores[f, b] for f in folds] for b in BUDGETS[-2:]]
        metric = two[0]['metric']
        choose = min if two[0]['lower_is_better'] else max
        smaller = [choose(scores[f, b]['score'] for b in BUDGETS[:-1]) for f in folds]
        wins = sum(choose(s, x['score']) != s for s, x in zip(smaller, two))
        ties = sum(s == x['score'] for s, x in zip(smaller, two))
        scored = sum(x['scored'] for x in two)
        timed = sum(x['timed'] for x in two)
        total = math.fsum(x['measured_seconds'] for x in two if x['timed'])
        seconds = f'{total:.2f}' if timed else 'not measured'
        paired = sum(x['timed_pairs'] for x in two)
        common = sum(x['common_settings'] for x in two)
        times = 'not measured'
        if paired:
            times = ' to '.join(f'{math.fsum(x[key] for x in two if x[key] is not None):.2f}'
                                for key in ('previous_seconds', 'current_seconds'))
        used = min(x['min_features'] for x in two), max(x['max_features'] for x in two)
        print(f"Budget | {task} | {name} | mean inner {metric} {fmean(x['score'] for x in one):.7g} "
              f"to {fmean(x['score'] for x in two):.7g} | 2,000 best {wins}/{len(folds)}, tied {ties} "
              f"| used {used[0]} to {used[1]} | {paired}/{common} pairs timed | seconds {times} "
              f"| all timed at 2,000 {timed}/{scored} in seconds {seconds}")


def _read(current, costs=None, *, only_task=None):
    """Use the same three checks as search-report, independently of added features."""
    settings = current.settings(False)
    for task, entry in current.state['rows'].items():
        if entry['kind'] != 'dataset' or (only_task is not None and task != only_task):
            continue
        step = current.stage_of(entry, 'search_pruned') or {}
        for key, unit in step.get('units', {}).items():
            if unit['status'] != 'ok':
                continue
            fold, method = main_augmentation.parse(settings, task, 'search_pruned', key)
            if method != 'none':
                continue
            if costs is not None:
                path = pruned_winners._database(settings, task, fold, method)
                stamp = audit._search_stamp(path)
            audit.verify_search_scores(settings, task, 'search_pruned', key)
            pruned_winners.bound_inputs(current.root, settings, task, fold, method=method)
            source = pruned_winners.load(current.root, settings, task, fold, method=method, verify=True)
            if costs is not None:
                if (source['task'], source['fold']) != (task, fold):
                    raise ValueError(f'Check the original winners for {task} fold {fold}')
                costs.extend(_costs(path, source, unit.get('seconds')))
                if stamp != audit._search_stamp(path):
                    raise ValueError(f'Original Pruned scores changed while reading {path}')
            yield source


def _fold_scores(source):
    """At each budget, compare the best inner score across the selected models."""
    choose = min if source['lower_is_better'] else max
    models = source['models']
    if not models or any(set(m['budgets']) != set(map(str, BUDGETS)) for m in models.values()):
        raise ValueError(f"Check the eight requested budgets for {source['task']} fold {source['fold']}")
    best = {}
    for b in BUDGETS:
        values = [m['budgets'][str(b)]['score'] for m in models.values()]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            raise ValueError(f"Check the score at {b} for {source['task']} fold {source['fold']}")
        best[b] = choose(values)
    return best


def comparison(current, task):
    """Use partial progress too. Only completed original folds can supply a score."""
    costs, gains, winners, changes = [], {}, {}, {}
    metric = None
    for source in _read(current, costs, only_task=task):
        f = source['fold']
        if f in gains or (metric is not None and metric != source['metric']):
            raise ValueError(f'Check the metric and fold for {task} fold {f}')
        metric = source['metric']
        scores = _fold_scores(source)
        lower = source['lower_is_better']
        choose = min if lower else max
        smaller = choose(scores[b] for b in BUDGETS[:-1])
        winners[f] = scores[2000]
        gains[f] = smaller - winners[f] if lower else winners[f] - smaller
        changes[f] = scores[1000] - winners[f] if lower else winners[f] - scores[1000]
    if not gains:
        return None
    at_limit = [c for c in costs if c['budget'] == 2000]
    best = [c for c in at_limit if c['score'] == winners[c['fold']]]
    if {c['fold'] for c in best} != set(winners):
        raise ValueError(f'Check the actual feature counts at 2,000 on {task}')
    low, high = min(c['min_features'] for c in best), max(c['max_features'] for c in best)
    used = str(low) if low == high else f'{low}–{high}'
    pairs = sum(c['timed_pairs'] for c in at_limit)
    shared = sum(c['common_settings'] for c in at_limit)
    seconds = 'not measured'
    if pairs:
        seconds = ' to '.join(f"{math.fsum(c[k] for c in at_limit if c['timed_pairs']):,.2f}"
                              for k in ('previous_seconds', 'current_seconds'))
    wins = sum(g > 0 for g in gains.values())
    tied = sum(g == 0 for g in gains.values())
    folds = ','.join(map(str, sorted(gains)))
    return (f'{task} | folds {folds} | 2,000 won {wins}/{len(gains)}, tied {tied} | '
            f'mean {metric} gain vs smaller {fmean(gains.values()):+.6g} '
            f'vs 1,000 {fmean(changes.values()):+.6g} | used {used} | '
            f'{pairs}/{shared} pairs timed | seconds {seconds}')


def report(current, output, *, timings=None):
    """Count each verified fold once. Keep all model scores in the private report."""
    data, counts, rlm = [], Counter(), []
    costs = []
    seen = set()
    for source in (_read(current, costs) if timings is not None else _read(current)):
        task, fold, models = source['task'], source['fold'], source['models']
        if (task, fold) in seen:
            raise ValueError(f'Repeated original fold for {task} fold {fold}')
        seen.add((task, fold))
        choose = min if source['lower_is_better'] else max
        by_budget = _fold_scores(source)
        for name, model in models.items():
            scores = [model['budgets'][str(b)]['score'] for b in BUDGETS]
            best = ','.join(map(str, model['top_budgets']))
            data.append((task, fold, name, source['metric'], model['score'], best, *scores))
        # Different models can win at different budgets. Retain exact ties between models.
        winning = choose(by_budget.values())
        budgets = [b for b, value in by_budget.items() if value == winning]
        if BUDGETS[-1] not in budgets:
            counts['smaller'] += 1
        elif len(budgets) > 1:
            counts['tied'] += 1
        else:
            counts['outright'] += 1
        if task == 'adme_rlm':
            if source['metric'] != 'rmse' or not source['lower_is_better']:
                raise ValueError('Check the RLM inner RMSE')
            smaller = min(BUDGETS[:-1], key=by_budget.get)
            rlm.append((fold, by_budget[1000], by_budget[2000], smaller, by_budget[smaller]))

    # A verification error above must not leave a partial table or a misleading total.
    if timings is not None and costs:
        table = csv.DictWriter(timings, tuple(costs[0]), delimiter='\t', lineterminator='\n')
        table.writeheader()
        table.writerows(costs)
    writer = csv.writer(output, delimiter='\t', lineterminator='\n')
    writer.writerow(['task', 'fold', 'model', 'metric', 'best_inner_score', 'best_budgets',
                     *BUDGETS])
    writer.writerows(data)
    print(f"Original Pruned | best inner score across models | {sum(counts.values())} verified folds | "
          f"2,000 requested features won {counts['outright']} outright | "
          f"tied {counts['tied']} | smaller budget won {counts['smaller']}")
    for fold, one, two, smaller, value in sorted(rlm):
        print(f'RLM | fold {fold} | best inner RMSE | 1,000 {one:.8g} | 2,000 {two:.8g} | '
              f'best below 2,000 at {smaller:,} | RMSE {value:.8g} | '
              f'RMSE reduction at 2,000 {value - two:+.8g}')
    if costs:
        _print_costs(costs)
