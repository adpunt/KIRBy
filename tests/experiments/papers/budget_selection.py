"""Validate larger choices against the named fold, also during checkpoint reuse."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path

from experiments.papers import budget_prediction as prediction

_ACTIVE = ContextVar('c33_for_prediction', default=None)
METHODS = ('allocation_method', 'importance_method', 'budget', 'internal_evaluator', 'rep_count',
           'aug_condition')


def _load(task, path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'{task}: C33 changed after the training scores were checked')
    data = json.loads(raw)
    if data['dataset'] != task:
        raise ValueError(f'Different task for the C33 result on {task}')
    return data


@contextmanager
def checking(settings, task, fields):
    """Only the verified source from this run can supply additional choices."""
    digest = fields.get(prediction.FIELD)
    data = None
    if digest:
        data = _load(task, _path(settings, task), digest)
    token = _ACTIVE.set((task, data))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _path(settings, task):
    if 'cache_dir' in settings:
        return prediction._file(settings, task)
    from experiments.papers import plan
    return plan.result_file(Path(os.environ['KIRBY_PAPERS_RUN']), 'paper2', task, 'c33')


def _source():
    active = _ACTIVE.get()
    if active is not None:
        return active
    digest = prediction.worker(None).get(prediction.FIELD)
    if not digest:
        return None, None
    task, _ = json.loads(os.environ[prediction.VARIABLE])
    return task, _load(task, _path({}, task), digest)


def matches(fold, model, entry, score=None, *, step=True):
    """A fixed budget, another fold or a different method cannot claim this result."""
    if type(fold) is not int:
        return False
    _, data = _source()
    if data is None or not 0 <= fold < len(data['per_fold']):
        return False
    selected = data['per_fold'][fold]['models'].get(model, {})
    fields = (*METHODS, 'step_size') if step else METHODS
    for candidate in selected.get('hybrids', ()):
        if (all(entry[k] == candidate[k] for k in fields)
                and (score is None or score == candidate['training_rows_score'])):
            return True
    return False


def c02(task, fold):
    """Keep the fixed Pruned comparison separate from C33 candidates and budget ties."""
    current, data = _source()
    if data is None:
        return [], None
    if current != task or data['per_fold'][fold]['fold'] != fold:
        raise ValueError(f'Different C33 training fold for {task}')
    candidates = []
    for model, selected in data['per_fold'][fold]['models'].items():
        for entry in selected['hybrids']:
            candidates.append(dict(
                model=model, allocation=entry['allocation_method'], importance=entry['importance_method'],
                budget=entry['budget'], internal_evaluator=entry['internal_evaluator'],
                rep_count=entry['rep_count'], rep_subset='all', step_size=entry['step_size'],
                score_mean=entry['training_rows_score'], n_features=entry['n_features_built']))
    scores = {name: {b: comparison['search_scores'][fold] for b, comparison in by_budget.items()}
              for name, by_budget in data['by_model_budget'].items()}
    return candidates, scores


def winning_budgets(table, model, record, best):
    """Retain all C02 and C33 ties on the same outer fold for C03."""
    extra = record.get('c33_training_scores', {}).get(model, {})
    score = best([entry['score'] for entry in table.values()] + list(extra.values()))
    winners = {int(b): entry.get('tied_conditions', ['none'])
               for b, entry in table.items() if entry['score'] == score}
    for b, other in extra.items():
        if other == score:
            winners[int(b)] = sorted(set(winners.get(int(b), ())) | {'none'})
    return score, winners
