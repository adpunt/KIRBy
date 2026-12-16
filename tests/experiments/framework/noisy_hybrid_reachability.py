"""Check reachability of the two hybrids n15 selected under injected noise.

The base is the better held-out score of the two selected bases under the
same noise condition, level and repetition. The two hybrids were selected on
damaged training labels. Their held-out scores cannot tell us how a different
surviving configuration would have scored. The earlier searches of the whole
dataset and n15 used different splits, so this is a sensitivity check only.
"""
import json
import math
from pathlib import Path
import sys

from experiments.decided_grid import ROW_ALIASES, _table
from experiments.reduced_search import FIELDS, Score


def noisy_cases(dataset, directory):
    """Read complete n15 comparisons from directory/<dataset>.json."""
    if (Path(dataset).name != dataset or
            dataset.lower().startswith(('tcga', 'annitia', 'nhanes', 'connectome'))):
        raise ValueError('excluded dataset')
    grid = _table()[ROW_ALIASES.get(dataset, dataset)]['general']
    path = Path(directory) / (dataset + '.json')
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    models = set(grid['models'])
    if set(data['models']) != models:
        raise ValueError(f'{dataset}: n15 models differ from the general search')
    lower = data['lower_is_better']
    metric = data['metric']
    if not isinstance(lower, bool) or metric != data.get('metric_name', metric):
        raise ValueError(f'{dataset}: inconsistent metric')
    cases = []
    incomplete = 0
    slots = ('base_1', 'base_2', 'hybrid', 'hybrid__general2')
    for fold, record in data['per_fold'].items():
        for repetition in record['draws'].values():
            if not set(repetition['models']).issubset(models):
                raise ValueError(f'{dataset}: unexpected model on fold {fold}')
            for model in grid['models']:
                entry = repetition['models'].get(model) or {}
                selected = (entry.get('noisy_arm') or {}).get('hybrids') or []
                scores = [((entry.get('by_slot') or {}).get(slot) or {}).get('noisy_arm_score')
                          for slot in slots]
                if (len(selected) != 2 or entry.get('candidate_counts_match') is not True
                        or any(x is None or not math.isfinite(x) for x in scores)):
                    incomplete += 1
                    continue
                hybrids = []
                for h, slot, value in zip(selected, slots[2:], scores[2:]):
                    if not all(k in h for k in FIELDS):
                        raise ValueError(f'{dataset}: missing hybrid settings')
                    values = tuple(h[k] for k in FIELDS)
                    hybrid = Score(model, h['budget'], values, float(value), (float(value),), None)
                    if (h.get('aug_condition') != 'none' or h['budget'] not in grid['budgets']
                            or not hybrid.inside(grid)):
                        raise ValueError(f'{dataset}: unsupported n15 settings for {model} on fold {fold}')
                    hybrids.append((hybrid, slot))
                cases.append(dict(model=model, fold=int(fold), repetition=int(repetition['draw']),
                                  condition=repetition['condition'], level=float(repetition['level']),
                                  metric=metric, lower=lower, base=float((min if lower else max)(scores[:2])),
                                  hybrids=hybrids))
    if incomplete:
        print(f'{dataset}: {incomplete} incomplete n15 comparisons', file=sys.stderr)
    return cases
