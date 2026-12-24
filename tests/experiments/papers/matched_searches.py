"""Compare verified general searches on the same training fold and feature budget."""
from contextlib import closing
import math
from pathlib import Path
import sqlite3

from experiments.papers import audit, pruned_winners
from experiments.reduced_search import clean_tier


def _measurements(path, task, model, method, budget, best, lower):
    """Use only time spent scoring saved configurations. Setup and pruning are separate."""
    path = Path(path).absolute()
    stamp = audit._search_stamp(path)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f'Linked score database at {path}')
    query = """SELECT allocation_method, importance_method, internal_evaluator, rep_count,
                      score_mean, n_features, time_seconds
               FROM results WHERE tier=? AND objective='predictive' AND model=? AND aug_strategy=?
               AND budget=? AND rep_subset='all' AND tune=''"""
    scores, widths, times = {}, set(), []
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        for item in db.execute(query, (clean_tier(task), model, method, str(budget))):
            key = item[:4]
            score, features, seconds = item[4:]
            if key in scores or not isinstance(score, (float, int)) or not math.isfinite(score):
                raise ValueError(f'Unexpected configuration or score at {path}')
            scores[key] = score
            if score == best:
                widths.add(features if type(features) is int and features > 0 else None)
            if isinstance(seconds, (float, int)) and math.isfinite(seconds) and seconds >= 0:
                times.append(seconds)
    if (audit._search_stamp(path) != stamp or not scores
            or (min if lower else max)(scores.values()) != best):
        raise ValueError(f'Saved scores disagree with the verified comparison at {path}')
    return dict(scores=scores, widths=sorted(widths) if None not in widths else [],
                seconds=math.fsum(times) if len(times) == len(scores) else None)


def _line(mode, score, loss, data):
    timing = 'unavailable' if data['seconds'] is None else f"{data['seconds']:.2f}"
    widths = data['widths']
    width = ('unavailable' if not widths else str(widths[0]) if len(widths) == 1
             else f'{widths[0]} to {widths[-1]}')
    return f"{mode} | {score:.8g} | {loss:+.8g} | {width} | {len(data['scores'])} | {timing}"


def report(settings, full, fast, reduced, pairs):
    """Keep capped, uncapped and original comparisons distinct, including exact ties."""
    task, model, fold = full['prediction_task'], full['model'], full['fold']
    budget, lower = full['budget'], full['lower_is_better']
    outputs = []
    for method, best in full['by_condition'][str(budget)].items():
        label = 'original' if method == 'none' else method
        reference = _measurements(full['db'], task, model, method, budget, best, lower)
        outputs.append(f"{task} | fold {fold} | {model} | {label} | budget {budget} | inner {full['metric']}")
        outputs.append('Search | score | loss vs full | features | configurations | scoring seconds')
        outputs.append(_line('full', best, 0., reference))
        for pair in pairs:
            if pair['condition'] != method:
                continue
            mode = pair['mode']
            path = (pruned_winners._database(settings, task, fold, method) if mode == 'pruned'
                    else (fast if mode == 'fast' else reduced)['db'])
            data = _measurements(path, task, model, method, budget, pair['score'], lower)
            if not data['scores'].keys() <= reference['scores'].keys():
                raise ValueError(f'{mode} has settings absent from full at {path}')
            outputs.append(_line(mode, pair['score'], pair['loss'], data))
            changed = sum(score != reference['scores'][key] for key, score in data['scores'].items())
            if changed:
                outputs.append(f"Check | {mode} and full gave different scores for "
                               f"{changed} shared configurations. Check before attributing a difference "
                               f"to the shorter search.")
    return outputs
