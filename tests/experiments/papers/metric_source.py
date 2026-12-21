"""Join cleanup recovery to the exact hybrid, fold and injection scored earlier."""
import hashlib
import json
from pathlib import Path
import re

from experiments.cliffs import search_identity


def budgets(distance=False):
    """Only this comparison excludes 2,000 features. Keep the distance list separate."""
    from experiments._shared import FULL_BUDGETS, DISTANCE_BUDGETS
    return [b for b in (DISTANCE_BUDGETS if distance else FULL_BUDGETS) if b != 2000]


def hybrid_names(models):
    """Paper 3 names five hybrids. The model order comes from the decision record."""
    if len(models) != 2 or len(set(models)) != 2 or 'knn' in models:
        raise ValueError(f'Expected two different downstream models for this comparison, got {models}')
    return ('hybrid_bits', *('hybrid_counts__' + m for m in models),
            'hybrid__distance1', 'hybrid__' + models[0])


def check_definition(row, path):
    from experiments.noise.cliff_rules import GAP_COMPARISON

    if row.get('gap_comparison') != GAP_COMPARISON:
        raise ValueError(f'Expected the inclusive activity gap in {path}')
    distance = row.get('hybrid') == 'hybrid__distance1'
    if distance and row.get('provenance_downstream_model') != 'knn':
        raise ValueError(f'Expected the kNN distance hybrid in {path}')
    if not row.get('provenance_single', False):
        budget = row.get('provenance_budget_features')
        if type(budget) is not int or budget not in budgets(distance):
            raise ValueError(f'Unexpected comparison budget {budget} for {row.get("hybrid")} in {path}')


def key(row):
    return (row['dataset'], int(row['fold']), row['hybrid'], row['coefficient'],
            row.get('noise_condition'), row.get('noise_level'), row.get('repetition'))


def inputs(*arrays):
    """Bound memory even for the training reference matrix."""
    from experiments.papers.search_inputs import digest
    return hashlib.sha256(''.join(digest(a) for a in arrays).encode()).hexdigest()


def measurement(fold, features, noisy):
    return hashlib.sha256((fold + features + noisy).encode()).hexdigest()


def checked_inputs(row, path):
    token = row.get('comparison_inputs')
    if not isinstance(token, str) or not re.fullmatch('[0-9a-f]{64}', token):
        raise ValueError(f'Unverified comparison inputs for {key(row)} in {path}')
    return token


def revision(path, settings, ids):
    """Remember the verified files and choices without loading the scores at every claim."""
    from experiments.cliffs.required import coefficient_choices
    from experiments.papers import check_noise, cliff_settings, plan

    if path.parent.is_symlink():
        raise ValueError(f'Linked comparison folder at {path.parent}')
    files = {path.name: check_noise._revision(path)}
    for task in plan.CHECKPOINT:
        for suffix in ('counts', 'refused'):
            part = path.with_name(f'{task}__{suffix}.json')
            if suffix != 'refused' or part.is_symlink() or part.exists():
                files[part.name] = check_noise._revision(part)
    options = settings['paper3']
    stored = cliff_settings.read(options, plan.METRICS)
    return dict(files=files, reduced_search_ids=dict(ids), **coefficient_choices(stored),
                metric_folds=options['metric_folds'], metric_repetitions=options['metric_repetitions'],
                smoke=bool(settings.get('paper3_smoke')))


def check_choices(options):
    from experiments.cliffs.required import settings_mismatch
    from experiments.papers import cliff_settings, plan

    original = cliff_settings.read(options, plan.METRICS)
    recovery = cliff_settings.read(options, plan.RECOVERY)
    why = settings_mismatch(plan.METRICS, original, recovery)
    if why:
        raise ValueError(f'Different comparison and recovery settings. {why}')


def records(filename, ids):
    """Keep only two digests for each injection. Never modify the original scores."""
    from experiments.papers.paper3_results import _records

    path = Path(filename)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f'Linked comparison scores at {path}')
    original = path.stat()
    index = {}
    for row in _records(path, complete=True):
        search_identity.check(row, ids, path)
        check_definition(row, path)
        token = checked_inputs(row, path)
        if row.get('noise_condition') is None:
            continue
        k = key(row)
        if k in index or row.get('metrics_that_raised'):
            raise ValueError(f'Unverified comparison inputs for {k} in {path}')
        encoded = json.dumps(row, sort_keys=True, separators=(',', ':')).encode()
        index[k] = token, hashlib.sha256(encoded).hexdigest()
    now = path.stat()
    if not index or any(getattr(original, k) != getattr(now, k) for k in (
            'st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')):
        raise ValueError(f'Empty or changed comparison at {path}')
    return index


def original_score(index, k, token):
    if k not in index or index[k][0] != token:
        raise ValueError(f'Changed hybrid, fold or injected labels for {k}')
    return index[k][1]


def check(row, index, stored):
    from experiments.decided_grid import decided_models
    from experiments.papers.metric_recovery import check_scores

    k = key(row)
    check_definition(row, k)
    if (type(row.get('fold')) is not int or type(row.get('repetition')) is not int
            or type(row.get('noise_level')) not in (int, float)
            or row.get('metrics_that_raised') or k not in index
            or (row.get('comparison_inputs'), row.get('original_score')) != index[k]):
        raise ValueError(f'Unverified source score for recovery on {k}')
    models = [m for m in decided_models(row['dataset'], 'general') if m != 'knn']
    check_scores(row, stored, models)


def verify(path, settings, ids):
    """Require exactly one complete recovery per original injected measurement."""
    from experiments.papers import cliff_settings, paper3_results, plan

    source = path.parent.parent / plan.METRICS / 'scores.jsonl'
    check_choices(settings['paper3'])
    paper3_results._metrics(source, settings, ids)
    stored = cliff_settings.read(settings['paper3'], plan.RECOVERY)
    from experiments.papers.metric_recovery import validate_settings
    validate_settings(stored)
    index = records(source, ids)
    for row in paper3_results._records(path, complete=True):
        search_identity.check(row, ids, path)
        check(row, index, stored)
        del index[key(row)]
    if index:
        raise ValueError(f'Missing recovery for {len(index)} measurements including {next(iter(index))}')
    for task in plan.CHECKPOINT:
        refused = path.with_name(f'{task}__refused.json')
        if refused.exists() and json.loads(refused.read_text()):
            raise ValueError(f'Refusals in {refused}')
        counts = f'{task}__counts.json'
        if json.loads(path.with_name(counts).read_text()) != json.loads(source.with_name(counts).read_text()):
            raise ValueError(f'Different recovery candidates for {task}')
