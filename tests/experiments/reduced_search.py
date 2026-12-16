"""Read completed general searches and retain settings within a score cutoff."""
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import fmean

FIELDS = ('importance_method', 'allocation_method', 'internal_evaluator', 'rep_count')


@dataclass(frozen=True)
class Score:
    model: str
    budget: int
    values: tuple
    mean: float
    folds: tuple
    seconds: float | None

    @property
    def group(self):
        return self.model, self.budget

    def inside(self, lists):
        return all(value in lists[key + 's'] or
                   (key == 'internal_evaluator' and value == self.model
                    and 'match' in lists[key + 's'])
                   for key, value in zip(FIELDS, self.values))


@dataclass
class Search:
    identity: dict
    scores: list
    incomplete: int

    @property
    def metric(self):
        return self.identity['metric']

    @property
    def direction(self):
        if self.metric in ('rmse', 'mae', 'mse'):
            return -1
        if self.metric in ('accuracy', 'auc', 'roc_auc', 'r2', 'pearson', 'spearman',
                           'ci', 'f1_weighted', 'f1_macro', 'daily_ic', 'mcc',
                           'weighted_pearson_clip2', 'r2_uncentred'):
            return 1
        raise ValueError(f'unknown metric direction for {self.metric}')

    def groups(self, models):
        grouped = defaultdict(list)
        for score in self.scores:
            if score.model in models:
                grouped[score.group].append(score)
        return grouped


def read_search(path, models, *, tier, filters=None):
    """Read only one untuned, unaugmented general search. Never open blueprints."""
    path = Path(path)
    if any(part.lower().startswith(('tcga', 'annitia', 'nhanes', 'connectome'))
           for part in path.resolve().parts):
        raise ValueError('excluded dataset')
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        names = {r[1] for r in db.execute('pragma table_info(results)')}
        identity = ['metric', 'labels_hash', 'groups_hash', 'seed', 'n_folds',
                    'rep_pool', 'task_type', 'cv_splitter_id', 'distance_metric']
        identity += [k for k in ('step_size', 'input_kind', 'rep_factories_id', 'candidate_ranking',
                                  'greedy_tolerance', 'aug_names', 'augmentation_margin',
                                  'augmentation_fraction') if k in names]
        where = dict(tier=tier, objective='predictive', aug_strategy='none', tune='',
                     rep_subset='all')
        if not set(filters or ()) <= set(identity):
            raise ValueError('selection must name search identity fields')
        where.update(filters or {})
        fields = identity + list(FIELDS) + ['model', 'budget', 'score_mean',
                                            'fold_scores_json', 'time_seconds']
        query = ('SELECT ' + ','.join(fields) + ' FROM results WHERE ' +
                 ' AND '.join(k + '=?' for k in where))
        selected = None
        scores = []
        incomplete = 0
        for r in db.execute(query, tuple(where.values())):
            if r['model'] not in models:
                continue
            current = {key: r[key] for key in identity}
            if selected is not None and selected != current:
                changed = [k for k in identity if selected[k] != current[k]]
                raise ValueError(f'{path}: mixed searches, specify {changed}')
            selected = current
            fs = json.loads(r['fold_scores_json'] or '[]') or []
            if (not fs or r['score_mean'] is None or not math.isfinite(r['score_mean'])
                    or any(v is None or not math.isfinite(v) for v in fs)):
                incomplete += 1
                continue
            values = (r['importance_method'], r['allocation_method'],
                      r['model'] if r['internal_evaluator'] == 'match' else r['internal_evaluator'],
                      int(r['rep_count']) if r['rep_count'] else None)
            scores.append(Score(r['model'], int(r['budget']), values, fmean(fs),
                                tuple(fs), r['time_seconds']))
    if not scores:
        raise ValueError(f'{path}: no completed general search for {models}')
    n = max(len(s.folds) for s in scores)
    complete = [s for s in scores if len(s.folds) == n]
    return Search(selected, complete, incomplete + len(scores) - len(complete))


def gaps(search, models, grid):
    """Smallest observed shortfall for each setting across models and budgets."""
    best = {key + 's': {} for key in FIELDS}
    direction = search.direction
    for group in search.groups(models).values():
        winner = max(direction * s.mean for s in group)
        for s in group:
            gap = winner - direction * s.mean
            for field, value in zip(FIELDS, s.values):
                key = field + 's'
                candidates = [value]
                if field == 'internal_evaluator' and value == s.model:
                    candidates.append('match')
                for v in candidates:
                    if v in grid[key]:
                        best[key][v] = min(best[key].get(v, math.inf), gap)
    return best


def validate_cutoff(value):
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or value < 0):
        raise ValueError('reduced_search_cutoff must be a finite nonnegative score gap')
    return value


def retained(grid, shortfalls, cutoff):
    validate_cutoff(cutoff)
    # No completed score for a value gives no evidence for deleting the value.
    return {key: [v for v in grid[key] if v not in observed or observed[v] <= cutoff]
            for key, observed in shortfalls.items()}


def clean_tier(dataset):
    if dataset == 'herg_ic50':
        return 'general__cond-one_row_per_molecule_mean_label'
    return 'general'


@lru_cache(maxsize=None)
def pruned_gaps(cache, dataset, n, fold):
    from experiments.decided_grid import decided_search
    from kirby.find_best_hybrid import nested_cv_cache_namespace
    from experiments._shared import FULL_BUDGETS
    grid = decided_search(dataset)
    grid['budgets'] = FULL_BUDGETS
    models = grid['models']
    ns = nested_cv_cache_namespace(fold, n, 42)
    path = Path(cache) / 'result_db' / f'{dataset}__{ns}.db'
    search = read_search(path, models, tier=clean_tier(dataset))
    expected = {(m, b) for m in models for b in grid['budgets']}
    missing = expected.difference(search.groups(models))
    if len(set(models)) != 2 or missing:
        raise ValueError(f'{path}: need both models at every budget, missing {sorted(missing)}')
    unexpected = set(search.groups(models)) - expected
    if unexpected or any(not s.inside(grid) for s in search.scores):
        raise ValueError(f'{path}: settings outside the standard general search')
    return grid, gaps(search, models, grid)


def dataset_gaps(evidence):
    """Keep the smallest shortfall for each value over all outer folds."""
    observed = {key + 's': {} for key in FIELDS}
    for fold in evidence:
        for key, scores in fold.items():
            for value, gap in scores.items():
                observed[key][value] = min(observed[key].get(value, math.inf), gap)
    return observed


def reduce_search(kwargs, dataset, request):
    """Use the same four lists on every outer fold, preserving explicit restrictions."""
    if dataset not in request['datasets']:
        raise ValueError(f'{dataset}: no standard pruned search requested')
    folds = request['folds']
    grids = [pruned_gaps(request['cache'], dataset, request['n'], i) for i in folds]
    grid = grids[0][0]
    observed = dataset_gaps(evidence for _, evidence in grids)
    lists = retained(grid, observed, request['cutoff'])
    _report(dataset, tuple(folds), request['cutoff'], json.dumps(lists))
    for key, values in lists.items():
        if key == 'internal_evaluators' and kwargs[key] == ['knn']:
            continue
        if key == 'rep_counts' and kwargs[key] == [None]:
            continue
        kept = [v for v in kwargs[key] if v in values]
        if not kept:
            raise ValueError(f'{dataset}: no retained {key} in {kwargs[key]}')
        kwargs[key] = kept


@lru_cache(maxsize=None)
def _report(dataset, folds, cutoff, lists):
    print(f'{dataset} reduced search from clean pruned outer folds {folds}, '
          f'cutoff {cutoff}, {lists}', flush=True)


def setting_evidence(searches, grid):
    """Per value, the closest score and highest place at each distinct budget.

    Each model competes separately. An outer fold can qualify a budget, but
    seeing the same budget on several folds cannot increase its count.
    """
    from bisect import bisect_left
    values = {(k, v): {} for k in FIELDS for v in grid[k + 's']}
    protected = set()
    for search in searches:
        direction = search.direction
        groups = search.groups(grid['models'])
        best = {m: max(direction*s.mean for (model, _), group in groups.items()
                       if model == m for s in group) for m in grid['models']}
        for (model, budget), group in groups.items():
            ordered = sorted(-direction*s.mean for s in group)
            for s in group:
                score = direction*s.mean
                gap = -ordered[0] - score
                relative = gap / abs(ordered[0]) if ordered[0] else (math.inf if gap else 0.)
                rank = bisect_left(ordered, -score) + 1
                members = list(zip(FIELDS, s.values))
                if s.values[2] == model:
                    members.append(('internal_evaluator', 'match'))
                for key in members:
                    if key not in values:
                        continue
                    if score == best[model]:
                        protected.add(key)
                    by_budget = values[key].setdefault(model, {})
                    prev = by_budget.get(budget)
                    if prev is None or gap < prev[0] or relative < prev[1] or rank < prev[2]:
                        by_budget[budget] = ((gap, relative, rank) if prev is None else
                                             (min(prev[0], gap), min(prev[1], relative),
                                              min(prev[2], rank)))
    return values, protected


def entry_cutoffs(evidence, criterion, budgets, protect):
    """First cutoff at which each value qualifies on enough budgets for either model."""
    position = ('absolute', 'relative', 'rank').index(criterion)
    values, protected = evidence
    entry = {}
    for key, models in values.items():
        if not models or (protect and key in protected):
            entry[key] = 0.
            continue
        entry[key] = min((sorted(x[position] for x in scores.values())[budgets - 1]
                          for scores in models.values() if len(scores) >= budgets),
                         default=math.inf)
    return entry


def lists_at(grid, entry, cutoff):
    return {k + 's': [v for v in grid[k + 's'] if entry[k, v] <= cutoff] for k in FIELDS}
