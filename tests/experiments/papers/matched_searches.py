"""Compare verified general searches on the same training fold and feature budget."""
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from experiments.papers import audit, pruned_winners
from experiments.reduced_search import clean_tier
from kirby import result_cache, _undefined_spearman


def _measurements(path, task, model, method, budget, best, lower):
    """Use only time spent scoring saved configurations. Setup and pruning are separate."""
    path = Path(path).absolute()
    stamp = audit._search_stamp(path)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f'Linked score database at {path}')
    query = """SELECT allocation_method, importance_method, internal_evaluator, rep_count,
                      score_mean, n_features, time_seconds, budget, aug_strategy, metrics_json, fold_scores_json
               FROM results WHERE tier=? AND objective='predictive' AND model=? AND aug_strategy=?
               AND budget=? AND rep_subset='all' AND tune=''"""
    scores, widths, times = {}, set(), []
    per_fold, feature_counts = {}, {}
    inner_widths, complete = set(), True
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        for item in db.execute(query, (clean_tier(task), model, method, str(budget))):
            key = item[:4]
            score, features, seconds = item[4:7]
            if key in scores or not isinstance(score, (float, int)) or not math.isfinite(score):
                raise ValueError(f'Unexpected configuration or score at {path}')
            scores[key] = score
            per_fold[key] = json.loads(item['fold_scores_json'])
            counts = result_cache.feature_counts(item, len(per_fold[key]))
            if counts is not None:
                feature_counts[key] = counts
            if score == best:
                widths.add(features if type(features) is int and features > 0 else None)
                if counts is None:
                    complete = False
                    if method == 'capped' and type(features) is int and features > budget:
                        raise ValueError(f'Saved mean exceeds the cap at {path}')
                else:
                    inner_widths.update(counts)
            if isinstance(seconds, (float, int)) and math.isfinite(seconds) and seconds >= 0:
                times.append(seconds)
        unranked, early = {}, {}
        fields = ('allocation_method', 'importance_method', 'internal_evaluator', 'rep_count')
        filters = dict(tier=clean_tier(task), objective='predictive', model=model,
                       aug_strategy=method, budget=budget, rep_subset='all', tune='')
        for record, evidence in _undefined_spearman.read(db, filters):
            key = tuple(record[k] for k in fields)
            if key in scores or key in unranked or key in early:
                raise ValueError(f'Conflicting score with undefined Spearman at {path}')
            if evidence['phase'] == 'all':
                unranked[key] = evidence
                times.append(evidence['time_seconds'])
            else:
                early[key] = evidence
    if (audit._search_stamp(path) != stamp or not scores
            or (min if lower else max)(scores.values()) != best):
        raise ValueError(f'Saved scores disagree with the verified comparison at {path}')
    if complete:
        widths = inner_widths
    return dict(scores=scores, per_fold=per_fold, feature_counts=feature_counts,
                widths=sorted(widths) if None not in widths else [], by_fold=complete,
                unranked=unranked, early=early,
                seconds=math.fsum(times) if len(times) == len(scores) + len(unranked) else None)


def _count(data):
    return len(data['scores']) + len(data.get('unranked', {}))


def _check_undefined(data, reference):
    # The pruning fits must agree with the same inner folds in Full.
    if data['scores'].keys() & reference.get('unranked', {}).keys():
        return False
    for key, item in {**data.get('early', {}), **data.get('unranked', {})}.items():
        other = reference.get('unranked', {}).get(key)
        if other is None:
            return False
        n = len(item['fold_scores'])
        if (item['fold_scores'] != other['fold_scores'][:n]
                or item['features_by_fold'] != other['features_by_fold'][:n]
                or item['constant'] != {k: v for k, v in other['constant'].items() if int(k) < n}):
            return False
    return True


def _pruned_time(path, task, method, model, budget, data, full_count):
    """Include the early evaluations at this budget even for settings that were dropped."""
    tier = clean_tier(task)
    condition = tier.partition('__cond-')[2] or None
    report = audit._pruning_path(Path(path), tier, condition, method)
    final = data['seconds']
    data['seconds'] = None
    if not report.exists():
        return 'Early scoring unavailable | no pruning record'
    _, record = audit._checked_pruning_record(report, 'general')
    if 'early_scoring' not in record:
        return 'Early scoring unavailable | older pruning record'
    try:
        entry = record['early_scoring'][model][str(budget)]
        evaluated, timed, seconds = entry['evaluated'], entry['timed'], entry['seconds']
        if (type(evaluated) is not int or type(timed) is not int
                or not _count(data) <= evaluated <= full_count <= record['configs_before']
                or not 0 <= timed <= evaluated):
            raise ValueError
        if timed < evaluated:
            if seconds is not None:
                raise ValueError
            return f'Early scoring unavailable | times for {timed} of {evaluated} configurations'
        if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'Check early scoring time for {model} at {budget} features in {report}') from exc
    if final is None:
        return f'Early scoring {seconds:.2f} s | final scoring time unavailable'
    data['seconds'] = math.fsum([seconds, final])
    early = audit._count(evaluated, 'early evaluation')
    final_count = audit._count(_count(data), 'evaluation')
    return (f'Pruned scoring includes {seconds:.2f} s for {early} '
            f'and {final:.2f} s for {final_count} on all inner folds')


def _range(values):
    low, high = min(values), max(values)
    return str(low) if low == high else f'{low} to {high}'


def _line(mode, score, loss, data):
    timing = 'unavailable' if data['seconds'] is None else f"{data['seconds']:.2f}"
    widths = data['widths']
    width = _range(widths) if widths else 'unavailable'
    source = ('unavailable' if not widths else 'per inner fold' if data['by_fold']
              else 'saved mean rounded down')
    detail = ''
    if data.get('early') or data.get('unranked'):
        detail = (f" | undefined Spearman during pruning {len(data['early'])}, "
                  f"on the full set of inner folds {len(data['unranked'])}")
    return f"{mode} | {score:.8g} | {loss:+.8g} | {width} | {_count(data)} | {timing} | {source}{detail}"


def _largest_difference(data, reference, keys, field):
    """Largest absolute difference on a single shared inner fold."""
    largest = 0
    for key in keys:
        left, right = data[field][key], reference[field][key]
        if len(left) != len(right):
            raise ValueError('Different inner fold counts for the same configuration')
        for a, b in zip(left, right):
            if not (isinstance(a, (float, int)) and isinstance(b, (float, int))
                    and math.isfinite(a) and math.isfinite(b)):
                raise ValueError('Missing or invalid value on a shared inner fold')
            largest = max(largest, abs(a - b))
    return largest


def report(settings, full, fast, reduced, pairs, *, comparisons=None):
    """Keep capped, uncapped and original comparisons distinct, including exact ties."""
    task, model, fold = full['prediction_task'], full['model'], full['fold']
    budget, lower = full['budget'], full['lower_is_better']
    outputs, measured, by_method = [], [], {}
    for method, best in full['by_condition'][str(budget)].items():
        label = 'original' if method == 'none' else method
        reference = _measurements(full['db'], task, model, method, budget, best, lower)
        by_method[method] = (best, reference)
        outputs.append(f"{task} | fold {fold} | {model} | {label} | budget {budget} | inner {full['metric']}")
        outputs.append('Search | score | loss vs full | features | configurations | scoring seconds | feature count source')
        outputs.append(_line('full', best, 0., reference))
        for pair in pairs:
            if pair['condition'] != method:
                continue
            mode = pair['mode']
            path = (pruned_winners._database(settings, task, fold, method) if mode == 'pruned'
                    else (fast if mode == 'fast' else reduced)['db'])
            data = _measurements(path, task, model, method, budget, pair['score'], lower)
            if not _check_undefined(data, reference):
                outputs.append(f"Check | {task} fold {fold} {model} {label} | {mode} and full | "
                               "different evidence for undefined Spearman. This pair is excluded from the summary.")
                continue
            if not data['scores'].keys() <= reference['scores'].keys():
                raise ValueError(f'{mode} has settings absent from full at {path}')
            detail = None
            if mode == 'pruned':
                detail = _pruned_time(path, task, method, model, budget, data, _count(reference))
            outputs.append(_line(mode, pair['score'], pair['loss'], data))
            if detail:
                outputs.append(detail)
            changed = sum(score != reference['scores'][key]
                          or data['per_fold'][key] != reference['per_fold'][key]
                          for key, score in data['scores'].items())
            counts = data['feature_counts']
            other = reference['feature_counts']
            different = sum(counts[key] != other[key] for key in counts.keys() & other.keys())
            if changed or different:
                reasons = []
                if changed:
                    largest = _largest_difference(data, reference, data['scores'], 'per_fold')
                    means = max(abs(value - reference['scores'][key])
                                for key, value in data['scores'].items())
                    reasons.append(f"different scores for {audit._count(changed, 'shared configuration')} | "
                                   f"largest {full['metric']} difference {largest:.6g} on individual "
                                   f"inner folds and {means:.6g} in the means")
                if different:
                    count = _largest_difference(data, reference, counts.keys() & other.keys(),
                                                'feature_counts')
                    reasons.append(f"different feature counts for {audit._count(different, 'shared configuration')} | "
                                   f"largest difference {count} on an inner fold")
                scores = 'same best score' if pair['score'] == best else 'different best scores'
                outputs.append(f"Check | {task} fold {fold} {model} {label} | {mode} and full | "
                               f"{scores} | {' | '.join(reasons)} | This pair is excluded from the summary.")
                continue
            measured.append((label, mode, pair['score'], best, data, reference))
    if comparisons is not None:
        # Publish only after checking every condition for this model and fold.
        if 'uncapped' in by_method and 'capped' in by_method:
            capped, first = by_method['capped']
            uncapped, second = by_method['uncapped']
            measured.append(('full', 'cap', capped, uncapped, first, second))
        for label, mode, score, reference, first, second in measured:
            comparisons.append(dict(task=task, fold=fold, metric=full['metric'], model=model,
                                    condition=label, mode=mode, score=score, reference=reference,
                                    loss=(1 if lower else -1) * (score - reference),
                                    seconds=first['seconds'], reference_seconds=second['seconds'],
                                    widths=first['widths'] if first['by_fold'] else None,
                                    reference_widths=second['widths'] if second['by_fold'] else None))
    return outputs


def summary(measured, n_folds):
    """Describe each model separately. Every difference uses the same fold on both sides."""
    groups = defaultdict(dict)
    for item in measured:
        key = tuple(item[k] for k in ('task', 'model', 'metric', 'condition', 'mode'))
        fold = item['fold']
        if type(fold) is not int or not 0 <= fold < n_folds or fold in groups[key]:
            raise ValueError(f'Unexpected or repeated fold {fold} in the search comparison')
        groups[key][fold] = item
    if not groups:
        return ['No verified pairs available for a summary.']

    lines = []
    previous = None
    for key in sorted(groups, key=lambda k: (k[:3], k[4] == 'cap', k[3:])):
        task, model, metric, label, mode = key
        if previous != key[:3]:
            lines.append(f'{task} | {model} | inner {metric} | shorter searches compared with full at the same budget and augmentation')
            previous = key[:3]
        values = list(groups[key].values())
        count = len(values)
        losses = [entry['loss'] for entry in values]
        worse = sum(x > 0 for x in losses)
        mean = math.fsum(losses) / count
        if mode == 'cap':
            better = sum(x < 0 for x in losses)
            title = f'Full capped vs full uncapped | {count}/{n_folds} folds | better {better} | tied {count - better - worse}'
        else:
            title = f'{mode} {label} | {count}/{n_folds} folds'
        totals = 'scoring time unavailable'
        timed = [v for v in values if v['seconds'] is not None and v['reference_seconds'] is not None]
        if timed:
            used = math.fsum(v['seconds'] for v in timed)
            ref = math.fsum(v['reference_seconds'] for v in timed)
            change = f'{ref - used:.2f} s saved' if used <= ref else f'{used - ref:.2f} s more'
            totals = f'scoring {used:.2f} s vs {ref:.2f} s | {change}'
            if len(timed) < count:
                folds = ', '.join(map(str, sorted(v['fold'] for v in timed)))
                noun = 'fold' if len(timed) == 1 else 'folds'
                totals += f' | timed on {len(timed)}/{count} pairs ({noun} {folds})'
        scores = ''
        if all('score' in v and 'reference' in v for v in values):
            first = math.fsum(v['score'] for v in values) / count
            second = math.fsum(v['reference'] for v in values) / count
            scores = f' | mean {metric} {first:.6g} vs {second:.6g}'
        if mode == 'cap':
            if all(v.get('widths') and v.get('reference_widths') for v in values):
                first = _range([n for v in values for n in v['widths']])
                second = _range([n for v in values for n in v['reference_widths']])
                scores += f' | winning features {first} vs {second} across inner folds'
            else:
                scores += ' | exact feature counts unavailable'
        lines.append(f'{title} | worse {worse} | mean loss {mean:+.6g} {metric} '
                     f'| largest loss {max(0., max(losses)):.6g} {metric} | {totals}{scores}')
    return lines
