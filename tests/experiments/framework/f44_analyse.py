"""Report one f44 prediction task in the task's own metric.

Run f44_analyse.py --run FOLDER to print JSON. Positive paired differences
favour the hybrid. A null mean means no matching scores were available.
"""
import argparse
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import rankdata


TIMING = ('seconds', 'importance_seconds', 'network_seconds', 'shared_network_seconds')


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def digest(data):
    encoded = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def check_file(data, path):
    saved = data.pop('sha256', None)
    if not saved or digest(data) != saved:
        raise ValueError(f'Saved scores or timings changed in {path}')


def _load(path, run_id, fold, method, settings, *, checksums=False):
    """Keep failures visible without counting partial or stale results."""
    try:
        result = json.loads(path.read_text())
        if not isinstance(result, dict):
            raise ValueError('Expected one importance result')
        if checksums or 'sha256' in result:
            check_file(result, path)
        if (type(result['fold']) is not int or
                (result['run_id'], result['fold'], result['method']) != (run_id, fold, method)):
            raise ValueError('Wrong run, fold or method')
        status = result['status']
        if status in ('failed', 'timeout'):
            return dict(status=status, error=result['error'])
        if status != 'ok':
            raise ValueError('Unknown status')
        for key in TIMING:
            if not checksums and key in ('network_seconds', 'shared_network_seconds') and result.get(key) is None:
                continue
            if not _number(result[key]) or result[key] < 0:
                raise ValueError(f'Invalid {key}')
        scores = {}
        for score in result['scores']:
            key = score['model'], score['budget']
            if key in scores or type(score['budget']) is not int:
                raise ValueError(f'Duplicate or invalid model and budget {key}')
            if score['best_single_view'] not in settings['views']:
                raise ValueError('Unknown single view')
            if (type(score['features']) is not int or not 0 < score['features'] <= score['budget']
                    or score['allocation_method'] not in settings['allocation_methods']
                    or score['internal_evaluator'] not in settings['internal_evaluators']):
                raise ValueError('Invalid feature count, allocation method or internal evaluator')
            if not all(_number(score[k]) for k in ('hybrid', 'best_single_score')):
                raise ValueError('Invalid held-out score')
            scores[key] = score
        if set(scores) != set(product(settings['models'], settings['budgets'])):
            raise ValueError('Model and budget combinations differ from manifest')
        if set(result['importance']) != set(settings['views']):
            raise ValueError('Views differ from manifest')
        for view, values in result['importance'].items():
            if not isinstance(values, list) or not values or not all(map(_number, values)):
                raise ValueError(f'Invalid feature scores for {view}')
        result['scores'] = scores
        return result
    except FileNotFoundError:
        return dict(status='missing')
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        return dict(status='invalid', error=str(exc))


def _spearman(a, b):
    """Average ranks for ties. Use the same minimum feature count as f30."""
    if len(a) < 3:
        return dict(features=len(a), spearman=None, reason='Fewer than 3 features')
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return dict(features=len(a), spearman=None, reason='Constant feature scores')
    r = np.corrcoef(rankdata(a), rankdata(b))[0, 1]
    return dict(features=len(a), spearman=float(r))


def _agreement(first, second, view):
    a = np.asarray(first['importance'][view], dtype=float)
    b = np.asarray(second['importance'][view], dtype=float)
    if a.shape != b.shape:
        return dict(error='Feature counts differ', feature_counts=[len(a), len(b)])
    union = (a != 0) | (b != 0)
    return dict(all_features=_spearman(a, b), nonzero_union=_spearman(a[union], b[union]))


def _paired(results, model, budget, sign):
    scores = {method: r['scores'][model, budget] for method, r in results.items()}
    targets = {(s['best_single_view'], s['best_single_score']) for s in scores.values()}
    for method, score in scores.items():
        if len(targets) != 1:
            yield method, dict(**score, difference=None, error='Single views or scores differ')
        else:
            yield method, dict(**score, difference=sign * (score['hybrid'] - score['best_single_score']))


def report(run):
    run = Path(run)
    manifest = json.loads((run / 'manifest.json').read_text())
    settings = manifest['settings']
    run_id = manifest['run_id']
    checksums = manifest.get('checksums') == 'sha256'
    if checksums or 'inputs' in manifest:
        if not checksums or run_id != digest({k: v for k, v in manifest.items() if k != 'run_id'}):
            raise ValueError('The saved task, folds or settings changed in manifest.json')
    lower = manifest['lower_is_better']
    n = settings['n_outer_folds']
    if type(lower) is not bool or type(n) is not int or n <= 0:
        raise ValueError('Invalid metric direction or fold count')
    for key in ('models', 'budgets', 'methods', 'views'):
        values = settings[key]
        if not values or len(set(values)) != len(values):
            raise ValueError(f'Missing or duplicate {key}')
    methods = settings['methods']
    comparisons = list(product(settings['models'], settings['budgets']))
    paired = {(m, model, b): [] for m in methods for model, b in comparisons}
    agreement = {(a, b, v): [] for a, b in combinations(methods, 2) for v in settings['views']}
    timings = {m: [] for m in methods}
    issues = []
    for fold in range(n):
        results = {}
        for method in methods:
            path = run / f'fold_{fold}' / f'{method}.json'
            r = _load(path, run_id, fold, method, settings, checksums=checksums)
            if r['status'] != 'ok':
                issues.append(dict(fold=fold, method=method, **r))
                continue
            results[method] = r
            timings[method].append(dict(fold=fold, **{k: r.get(k) for k in TIMING}))
        for model, budget in comparisons:
            for method, score in _paired(results, model, budget, -1 if lower else 1):
                paired[method, model, budget].append(dict(score, fold=fold))
                if 'error' in score:
                    issues.append(dict(fold=fold, method=method, model=model, budget=budget,
                                       status='unpaired', error=score['error']))
        for (a, b, view), folds in agreement.items():
            if a in results and b in results:
                stats = _agreement(results[a], results[b], view)
                folds.append(dict(fold=fold, **stats))
                if 'error' in stats:
                    issues.append(dict(fold=fold, methods=[a, b], view=view,
                                       status='unmatched', error=stats['error']))

    performance = []
    for (method, model, budget), folds in paired.items():
        matched = [s for s in folds if s['difference'] is not None]
        performance.append(dict(method=method, model=model, budget=budget,
                                paired_folds=len(matched), per_fold=folds,
                                **{f'mean_{key}': mean(s[key] for s in matched) if matched else None
                                   for key in ('hybrid', 'best_single_score', 'difference')}))

    times = []
    for method, folds in timings.items():
        totals = {}
        for key in TIMING:
            totals[key] = (sum(s[key] for s in folds)
                           if folds and all(s[key] is not None for s in folds) else None)
        times.append(dict(method=method, completed_folds=len(folds), per_fold=folds, **totals))

    agreements = []
    for (a, b, view), folds in agreement.items():
        summary = {}
        for subset in ('all_features', 'nonzero_union'):
            values = [s[subset]['spearman'] for s in folds
                      if subset in s and s[subset]['spearman'] is not None]
            summary[subset] = dict(defined_folds=len(values),
                                   mean_spearman=mean(values) if values else None)
        agreements.append(dict(methods=[a, b], view=view, per_fold=folds, **summary))
    return dict(run_id=run_id, dataset=settings['dataset'], input_kind=settings['input_kind'],
                metric=manifest['metric'], lower_is_better=lower, n_outer_folds=n,
                complete=not issues, planned=manifest.get('planned'),
                positive_difference='hybrid better', issues=issues, performance=performance,
                timings=times, agreement=agreements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.run), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
