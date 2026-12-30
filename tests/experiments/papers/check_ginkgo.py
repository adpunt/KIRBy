"""Check failed antibody fits against saved training data without retrying ledger calculations."""
import argparse
import io
import json
import os
from pathlib import Path
import pickle
import pickletools
import re
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import antibody_diagnostic
from experiments.papers import (audit, full_check, ledger, representation_cache,
                                saved_search, search_inputs, training_views)

TASK = 'ginkgo_acsins'
TASKS = antibody_diagnostic.CHECKS
_CONFIG = r'([\w.-]+)/([\w.-]+)/([\w.-]+)/b=(\d+)/ev=([\w.-]+)'
FAILED = re.compile(r'fold-0 eval FAILED \[' + _CONFIG + r'\]')
INCOMPLETE = re.compile(r'Incomplete search at ' + _CONFIG + r':')
UNDEFINED = re.compile(r'No finite score for ' + _CONFIG)


def _failure(log, saved=None):
    """Read the last failure and its cause from the same attempt."""
    latest = re.split(r'=== \d{4}-\d\d-\d\d ', log)[-1]
    events = [(m.start(), m, early) for pattern, early in
              ((FAILED, True), (INCOMPLETE, False)) for m in pattern.finditer(latest)]
    if events:
        _, match, pruning = max(events, key=lambda x: x[0])
        message = latest[match.end():].partition('\n')[0]
        score = UNDEFINED.search(message)
        reason = 'score' if score and score.groups() == match.groups() else None
        if 'All folds failed' in message and saved:
            # Earlier workers printed a traceback for each failed hybrid.
            # All folds failed also covered unrelated exceptions.
            n = inner_count(saved, pruning)
            previous = max((pos for pos, _, _ in events if pos < match.start()), default=0)
            traces = latest[previous:match.start()].split('Traceback (most recent call last):')[1:]
            errors = [re.search(r'(?m)^ValueError: .*not one of the (\d+) representations '
                                r'could be scored', text) for text in traces]
            if (len(errors) == n and all(errors)
                    and len({e[1] for e in errors}) == 1):
                reason = 'allocation:' + errors[0][1]
        return match.groups(), pruning, reason
    errors = UNDEFINED.findall(latest)
    if errors:
        return errors[-1], False, 'score'
    raise ValueError('No recorded configuration for the latest failed search')


def failure(log):
    """Only a recorded pruning error restricts the check to the folds used for pruning."""
    return _failure(log)[:2]


def recorded_failure(root, task, fold, saved):
    log = root / 'logs' / f'{task}__search_pruned__search_f{fold}.log'
    full_check._plain(root, log)
    # Warnings flushed after a failure can be longer than the old 64 KiB limit.
    # Keep only the evidence used by _failure, including unrelated tracebacks
    # that would rule out an allocation error on every inner fold.
    before = audit._stamp(log)
    header = re.compile(rb'=== \d{4}-\d\d-\d\d ')
    markers = (b'fold-0 eval FAILED [', b'Incomplete search at ', b'No finite score for ',
               b'Traceback (most recent call last):', b'ValueError:')
    evidence = bytearray()
    with log.open('rb') as stream:
        for line in stream:
            if b'=== ' in line and header.search(line):
                evidence.clear()
                evidence.extend(line)
            elif any(token in line for token in markers):
                evidence.extend(line)
    if before != audit._stamp(log):
        raise ValueError(f'Changed search log during the check. Check {log}')
    return _failure(evidence.decode(errors='replace'), saved)


def _reason(message, settings):
    missing = UNDEFINED.search(message)
    if missing and missing.groups() == settings:
        return 'score'
    if re.search(r'not one of the \d+ representations could be scored', message):
        return 'allocation'
    return None


def failed_settings(log, grid, names):
    """The older log omits representation count. Check every matching count in order."""
    return _configuration(failure(log)[0], grid, names)


def _configuration(details, grid, names):
    model, allocation, importance, budget, evaluator = details
    choice = (allocation, int(budget), importance, evaluator)
    if model not in grid['models']:
        raise ValueError(f'Unexpected model {model}')
    counts = [cfg[-1] for cfg in saved_search._order(grid, names, model) if cfg[:-1] == choice]
    if not counts:
        raise ValueError('The logged configuration differs from the saved search')
    return model, choice, counts


def _check_gp_allocation(train, labels, it, iv, inner):
    """Repeat only the internal GP fits, using the vector search's own preprocessing."""
    from sklearn import gaussian_process
    from kirby import _undefined_spearman
    from kirby.find_best_hybrid import (_prediction_failure, _scale_and_fill_fold,
                                        BUILTIN_METRICS)
    from kirby.hybrid import _evaluate_allocation

    # The evaluator returns None for several different exceptions. Observe the
    # original calls in this isolated diagnostic, leaving the fit unchanged.
    class ObservedGP(gaussian_process.GaussianProcessRegressor):
        def fit(self, *args, **kwargs):
            try:
                return super().fit(*args, **kwargs)
            except Exception as exc:
                observed['error'] = f'fit failed with {type(exc).__name__}'
                raise

        def predict(self, x, *args, **kwargs):
            try:
                result = super().predict(x, *args, **kwargs)
            except Exception as exc:
                observed['error'] = f'prediction failed with {type(exc).__name__}'
                raise
            observed['inputs'] = self, x
            return result

    validation = labels[iv]
    counts = {'constant': 0, 'finite': 0, 'other': 0}
    for name, x in train.items():
        observed = {}
        x_train, x_val, _ = _scale_and_fill_fold(x[it].copy(), x[iv].copy())
        with patch.object(gaussian_process, 'GaussianProcessRegressor', ObservedGP):
            score, predictions = _evaluate_allocation(
                x_train, x_val, labels[it], validation, internal_evaluator='gp',
                return_predictions=True, is_clf=False, graded_out={}, groups_train=None)
        reason = observed.get('error', 'no predictions returned')
        kind = 'other'
        if predictions is not None and np.isfinite(score) and 'error' not in observed:
            if 'inputs' not in observed:
                raise ValueError('Could not check internal GP predictions')
            model, scaled_val = observed['inputs']
            if _undefined_spearman.constant(validation, predictions):
                kind = 'constant'
                reason = 'constant predictions'
            elif (np.shape(predictions) == validation.shape and np.isfinite(predictions).all()
                  and np.isfinite(validation).all() and len(np.unique(validation)) > 1):
                score = BUILTIN_METRICS['spearman'][0](validation, predictions)
                if np.isfinite(score):
                    kind = 'finite'
                reason = f'Spearman {score:.8g}'
            else:
                reason = 'check validation labels and predictions'
            reason += ' | ' + _prediction_failure(model, scaled_val, validation, predictions)
        counts[kind] += 1
        print(f'  Internal GP | {name} | {reason}', flush=True)
    print(f'  Allocation check | Inner fold {inner} | {len(train)} views | '
          f'{len(it)} training samples | '
          f'{len(iv)} validation samples | {counts["constant"]} constant predictions | '
          f'{counts["finite"]} finite Spearman | {counts["other"]} other failures', flush=True)
    return counts


def _scores(cache, namespace, reps, y, groups, tr, i, evaluator, importance):
    """Use the same saved importance and allocation scores, including undefined values."""
    from kirby.find_best_hybrid import (_cache_root_override, _fold_input_hash,
                                        _fold_score_cache_path, _load_cache_with_meta,
                                        _training_split)
    from kirby.hybrid import internal_holdout_split
    from experiments.papers import clean_read

    train = {key: _training_split(x, tr)[0] for key, x in reps.items()}
    it, iv = internal_holdout_split(len(tr), y[tr], groups[tr], dataset_name=namespace)

    def load(kind, name, digest):
        with _cache_root_override(cache):
            path = _fold_score_cache_path(namespace, kind, i, name, digest)
        full_check._plain(cache, path)
        meta = (clean_read.allocation_meta('spearman', name, i, digest) if kind == 'alloc' else
                dict(kind='fold_importance', method=name, fold_idx=i, input_hash=digest))
        if not path.is_file():
            raise ValueError(f'Check missing {kind} scores for the same training samples at {path}')
        if path.stat().st_nlink != 1:
            raise ValueError(f'Check links to the saved {kind} scores at {path}')
        before = audit._stamp(path)
        values = _load_cache_with_meta(path, meta)
        if not isinstance(values, dict) or before != audit._stamp(path):
            raise ValueError(f'Missing, changed or mismatched scores at {path}')
        if kind == 'alloc':
            clean_read.check_allocation(values, meta, reps, 'spearman', path)
        return values

    # The internal evaluator uses both parts of the split. Feature importance
    # uses only the samples kept for training, in the order used by _run_search.
    allocation = load('alloc', evaluator, _fold_input_hash(train, y[tr], it, iv))
    scores = allocation['metric_scores']['spearman']
    if (evaluator == 'gp' and all(np.isnan(v) for v in scores.values())
            and not all(np.isfinite(x) for x in allocation['default_scores'].values())):
        raise ValueError('A missing internal GP fit cannot confirm constant predictions')
    if importance is None:
        return None, scores
    inputs = {name: x[it] for name, x in train.items()}
    imp = load('importance', importance, _fold_input_hash(inputs, y[tr][it]))
    if (set(scores) != set(reps) or set(imp) != set(reps)
            or any(np.shape(imp[k]) != (x.shape[-1],) or not np.isfinite(imp[k]).all()
                   for k, x in train.items())):
        raise ValueError('Check saved view names and importance scores')
    missing = [k for k, v in scores.items() if not np.isfinite(v)]
    print(f'  {evaluator} | {len(np.unique(y[tr[iv]]))} distinct validation labels | '
          f'{len(missing)} of {len(scores)} views without Spearman'
          + (f' | {", ".join(missing)}' if missing else ''), flush=True)
    return imp, scores


def inner_count(saved, pruning):
    """Number of inner folds evaluated at the point of the saved failure."""
    n = saved['inner_folds']
    if not pruning:
        return n
    from experiments._shared import resolve_pruning_mode
    from kirby.find_best_hybrid import _normalize_pruning_schedule
    schedule, _, _ = resolve_pruning_mode(saved['pruning'])
    schedule = _normalize_pruning_schedule(None, schedule)
    return min(n, int(schedule.get('vote_folds', 1)))


def _inner_splits(labels, groups, saved):
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS, _make_cv_splitter

    splitter, grouped = _make_cv_splitter(groups, DEFAULT_N_FOLDS, saved['seed'],
                                         task_type='regression', shrink_to_fit=True)
    splits = list(splitter.split(np.empty((len(groups), 0)), labels, groups))
    if not grouped or len(splits) != saved['inner_folds'] or saved['metric'] != 'spearman':
        raise ValueError('Check inner folds and metric')
    return splits


class _BlueprintReader(pickle.Unpickler):
    """Read the saved fields without importing classes named in the database."""
    def find_class(self, module, name):
        if (module, name) == ('kirby.find_best_hybrid', 'Blueprint'):
            return SimpleNamespace
        raise ValueError(f'Unexpected saved object {module}.{name}')


def _blueprint(raw):
    # Apply the restrictions used by pruning_progress for saved votes.
    try:
        for code, _, position in pickletools.genops(raw):
            if code.name in {'EXT1', 'EXT2', 'EXT4', 'REDUCE', 'INST', 'OBJ', 'PERSID', 'BINPERSID'}:
                raise ValueError(f'Unexpected instruction {code.name}')
        if position + 1 != len(raw):
            raise ValueError('Trailing data')
        return _BlueprintReader(io.BytesIO(raw)).load()
    except (pickle.UnpicklingError, ValueError, TypeError, EOFError, IndexError, OverflowError,
            AttributeError) as exc:
        raise ValueError(f'Cannot read saved blueprint. {exc}') from exc


def _completed_views(path, reps, saved):
    """Read only requested general search fits. A pruning vote has no blueprint."""
    from experiments.papers import clean_read, full_search_audit as full
    from experiments.reduced_search import clean_tier
    from kirby.find_best_hybrid import _rep_pool_key
    from kirby.result_cache import canon

    task, grid, metric = saved['task'], saved['general'], saved['metric']
    fixed = dict(full._constants(task), tier=clean_tier(task), objective='predictive',
                 metric=metric, labels_hash=saved['labels_hash'], groups_hash=saved['groups_hash'],
                 rep_pool=_rep_pool_key([(k, x.shape) for k, x in reps.items()]))
    # Match the search's text keys, including rep_subset='all', step size
    # and augmentation. Convert the representation count back for changes().
    requested = {(m, a, canon(b), imp, ev, canon(n)): n for m in grid['models']
                 for a, b, imp, ev, n in saved_search._order(grid, reps, m)}
    where = ' AND '.join(f'{k}=?' for k in fixed)
    query = f'SELECT *, length(blueprint)>0 AS has_blueprint FROM results WHERE {where}'
    with clean_read._ReadOnly(path) as db:
        for r in db.conn.execute(query, tuple(fixed.values())):
            key = (r['model'], r['allocation_method'], r['budget'], r['importance_method'],
                   r['internal_evaluator'], r['rep_count'])
            if key not in requested:
                continue
            if full._scores(r, metric) != saved['inner_folds']:
                raise ValueError(f'Incomplete inner scores for {key} at {path}')
            bp = _blueprint(r['blueprint'])
            if (getattr(bp, 'reps', None) != list(reps)
                    or getattr(bp, 'internal_evaluator', None) != r['internal_evaluator']
                    or getattr(bp, 'rep_count', ...) != requested[key]):
                raise ValueError(f'Inconsistent saved views for {key} at {path}')
            model, allocation, budget, importance, ev, count = key
            yield (f'{path.name} {model}/{allocation}/{importance}/b={budget}/ev={ev} '
                   f'with {count or "all"} views'), bp


def _check_saved_views(path, reps, labels, groups, saved, *, check_allocation=False, gp_checks=None):
    """Check completed fits that can supply votes before pruning chooses the remaining fits."""
    from kirby import _view_order
    from kirby.hybrid import NAMED_ALLOCATIONS

    cache = path.parent.parent
    full_check._plain(cache, path)
    completed = []
    if path.exists():
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f'Check the original search database at {path}')
        before = audit._search_stamp(path)
        completed = list(_completed_views(path, reps, saved))
    if not completed and not check_allocation:
        return
    grid, metric = saved['general'], saved['metric']
    # An evaluator with no completed fits can still determine whether
    # another evaluator's completed fit survives pruning.
    fitted = {bp.internal_evaluator for _, bp in completed if bp.rep_count}
    methods = {(method, ev, count) for model in grid['models']
               for method, _, _, ev, count in saved_search._order(grid, reps, model)}
    voters = {ev for _, ev, count in methods if count}
    # A constant final prediction can be recorded. Missing scores for every
    # view prevent construction of a performance-weighted hybrid in the first place.
    weighted = {ev for method, ev, _ in methods
                if NAMED_ALLOCATIONS.get(method, (method,))[0] in
                ('performance_weighted', 'weighted_global')}
    n_votes = inner_count(saved, True)
    alloc = {}
    missing = []
    for i, (tr, _) in enumerate(_inner_splits(labels, groups, saved)):
        for ev in sorted((voters | weighted if check_allocation else voters) if i < n_votes else fitted):
            _, scores = _scores(cache, path.stem, reps, labels, groups, tr, i, ev, None)
            if (check_allocation and i < n_votes and ev in weighted
                    and not any(np.isfinite(value) for value in scores.values())):
                if ev == 'gp':
                    from kirby.find_best_hybrid import _training_split
                    from kirby.hybrid import internal_holdout_split
                    indices = internal_holdout_split(len(tr), labels[tr], groups[tr], dataset_name=path.stem)
                    observed = _check_gp_allocation(
                        {k: _training_split(x, tr)[0] for k, x in reps.items()}, labels[tr], *indices, i)
                    if (gp_checks is not None and set(scores) == set(reps)
                            and all(np.isnan(v) for v in scores.values())
                            and observed == dict(constant=len(reps), finite=0, other=0)):
                        it, iv = indices
                        gp_checks[i] = dict(training=len(it), samples=len(iv), views=sorted(reps),
                                            distinct_labels=int(np.unique(labels[tr][iv]).size),
                                            distinct_predictions=1)
                        alloc[i, ev, metric] = scores
                        continue
                missing.append(f'No usable {ev} allocation scores on pruning fold {i}')
            alloc[i, ev, metric] = scores
        if missing and i + 1 == n_votes:
            raise ValueError(' | '.join(missing))
    if not completed:
        return
    changed = _view_order.changes({'all': reps}, voters, grid['rep_counts'],
                                  saved['inner_folds'], alloc, metric)
    for description, bp in completed:
        expected = changed.get(('all', bp.internal_evaluator, bp.rep_count))
        try:
            _view_order.check(bp, expected, description)
        except ValueError as exc:
            recorded = getattr(bp, '_corrected_view_sets', None)
            raise ValueError(f'{exc} Corrected views by inner fold | expected {expected} | '
                             f'recorded {recorded}') from exc
    # A change after pruning cannot affect the votes. Changes on voting
    # folds can move previously completed fits outside the selected grid.
    # Leave both the database and the checkpoint intact for separate replay.
    from experiments.papers import pruning_progress
    from experiments.reduced_search import clean_tier

    report = audit._pruning_path(path, clean_tier(saved['task']), saved['condition'])
    ckpt = report.with_name(report.name.removesuffix('.pruning.json') + '.ckpt.pkl')
    full_check._plain(cache, ckpt)
    previous = {}
    if ckpt.exists():
        previous = pruning_progress._read(ckpt)['payload'].get('corrected_view_sets', {})

    def voting_views(by_count):
        return {(key, i): names for key, folds in by_count.items()
                for i, names in folds.items() if i < n_votes}

    if voting_views(previous) != voting_views(changed):
        raise ValueError(f'View selection changed on the pruning folds. Check which of the '
                         f'{len(completed)} completed fits still qualify in a separate replay '
                         f'before retrying {path.name}.')
    if before != audit._search_stamp(path):
        raise ValueError(f'Saved search changed during the check at {path}')


def replay(cache, namespace, reps, labels, groups, saved, logged, pruning=True, *,
           expected=None, constants=None, gp_checks=None, alternative=False):
    """Only the outer training samples reach the original fit function."""
    from kirby import _undefined_spearman, _view_order
    from kirby.find_best_hybrid import (BUILTIN_METRICS, DEFAULT_N_FOLDS,
                                        _evaluate_hybrid_config, get_model)
    model, (alloc, budget, imp, ev), counts = logged
    splits = _inner_splits(labels, groups, saved)
    metric, lower = BUILTIN_METRICS['spearman']
    previous, current_failures, compared = {}, 0, 0
    changed = False
    selected = splits[:inner_count(saved, pruning)]
    blocked = set()
    if gp_checks is not None and (ev != 'gp' or not pruning or not expected
                                  or not expected.startswith('allocation:')
                                  or set(gp_checks) != set(range(len(selected)))):
        raise ValueError('Cannot confirm the internal GP on every pruning fold')
    for i, (tr, va) in enumerate(selected):
        print(f'  Inner fold {i} | {len(tr)} training samples | {len(va)} validation samples | '
              f'{np.unique(labels[va]).size} distinct validation labels', flush=True)
        ranks, scores = _scores(cache, namespace, reps, labels, groups, tr, i, ev, imp)
        changes = _view_order.changed_selections(reps, scores, counts)
        changed |= bool(changes)
        evidence = None
        if gp_checks is not None:
            stats = {k: gp_checks[i][k] for k in ('samples', 'distinct_labels', 'distinct_predictions')}
            evidence = {(i, ev, name): stats for name in gp_checks[i]['views']}

        def fit(count, selection):
            try:
                result = _evaluate_hybrid_config(
                    reps, labels, alloc, budget, imp, get_model(model, 'regression'), model,
                    internal_evaluator=ev, groups=groups, n_folds=DEFAULT_N_FOLDS,
                    metric_fn=metric, metric_name='spearman', lower_is_better=lower,
                    seed=saved['seed'], augmentation_strategy='none', precomputed_folds=splits,
                    importance_cache={(i, imp): ranks}, alloc_cache={(i, ev, 'spearman'): scores},
                    fold_indices=[i], rep_count=count, task_type='regression', dataset_name=namespace,
                    require_complete_search=True, use_hybrid_eval_cache=False,
                    allocation_constants=evidence)
                if not np.isfinite(result['score_mean']):
                    raise ValueError('Undefined Spearman correlation')
                print(f'  Representation count {count or "all"} | {selection} | '
                      f'Spearman {result["score_mean"]:.8g}', flush=True)
                return True
            except ValueError as exc:
                if (gp_checks is not None and selection == 'same views'
                        and isinstance(exc, _undefined_spearman.ConstantPredictions)):
                    names = sorted(_view_order.ranked(reps, scores)[:count])
                    if (exc.evidence['fold_scores'] == [None] and exc.evidence['features_by_fold'] == [None]
                            and exc.evidence['constant'] == {str(i): dict(stats, allocation_views=names)}):
                        blocked.add((count, i))
                        print(f'{antibody_diagnostic.REFUSED}{count or "all"} | {json.dumps(names)}', flush=True)
                        return True
                if (isinstance(exc, _undefined_spearman.ConstantPredictions)
                        and constants is not None and expected == 'score' and selection == 'same views'
                        and exc.evidence.get('fold_scores') == [None]
                        and exc.evidence.get('constant') == {str(i): {
                            'samples': len(va), 'distinct_labels': np.unique(labels[va]).size,
                            'distinct_predictions': 1}}):
                    constants.add((count, i))
                    print(f'{antibody_diagnostic.UNDEFINED}{count or "all"} | {exc}', flush=True)
                    return True
                print(f'  Check | {selection} | representation count {count or "all"} | {exc}', flush=True)
                if selection == 'previous selection':
                    reason = _reason(str(exc), (model, alloc, imp, str(budget), ev))
                    if reason is None:
                        raise
                    previous.setdefault(count, {})[i] = reason
                return False

        for count in counts:
            compared += 1
            if count not in changes:
                current_failures += not fit(count, 'same views')
                continue
            before, after = changes[count]
            print(f'  {count} views | previous selection {", ".join(before)} | '
                  f'highest scoring views {", ".join(after)}', flush=True)
            # Only the selection changes. The diagnostic runs in its own process
            # and uses the same saved importance, scores and training split twice.
            with patch.object(_view_order, 'ranked', return_value=before) as choose:
                previous_ok = fit(count, 'previous selection')
            if choose.call_count != 1:
                raise ValueError('Could not reproduce the previous selection of views')
            current_ok = fit(count, 'highest scoring views')
            current_failures += not current_ok
            if not previous_ok and current_ok:
                print(f'  Representation count {count} | only the earlier selection failed '
                      f'on inner fold {i}. Check the other folds before retrying.', flush=True)
    if not compared:
        raise ValueError('No matching antibody fits checked')
    if gp_checks is not None:
        if (changed or len(blocked) != compared or current_failures or
                expected not in {f'allocation:{count or len(reps)}' for count in counts}):
            raise ValueError('Could not reproduce the recorded allocation failure')
        print(f'  Current selection | {compared}/{compared} allocations undefined', flush=True)
        return 0, 0
    undefined = len(constants or ())
    finite = compared - current_failures - undefined
    extra = f' | {undefined} with constant predictions' if undefined else ''
    print(f'  Current selection | {finite}/{compared} fits with finite Spearman{extra}', flush=True)
    if alternative and current_failures:
        raise ValueError('A fit failed while checking an alternative internal evaluator')
    if alternative and changed:
        raise ValueError('The alternative selected different views from the saved scores')
    if constants and (changed or not set(counts).difference(c for c, _ in constants)):
        print('  Check the view selection and require a finite alternative on every checked fold.')
        current_failures += undefined
    previous_failures = sum(len(reasons) for count, reasons in previous.items()
                            if matches(reasons, expected, len(selected), str(count or 'all')))
    if not alternative and not current_failures and not previous_failures and not constants:
        print('  The error did not recur on these saved inputs. Keep the failed record for review.')
    return current_failures, previous_failures


def matches(reasons, expected, n_folds, count=None):
    """A missing allocation on a single fold cannot reproduce an undefined mean score."""
    if expected == 'allocation' or count and expected == f'allocation:{count}':
        return set(reasons) == set(range(n_folds)) and set(reasons.values()) == {'allocation'}
    if expected == 'score':
        return set(reasons.values()) == {'score'}
    return expected is None and bool(reasons)


def _alternative_choices(saved, logged):
    """Only vary the internal evaluator within this model's original configurations."""
    model, (method, budget, importance, _), counts = logged
    choices = {}
    for a, b, imp, ev, count in saved_search._order(saved['general'], saved['view_order'], model):
        if (a, b, imp) == (method, budget, importance) and ev != 'gp':
            choices.setdefault(ev, []).append(count)
    return [ev for ev in choices if choices[ev] == counts]


def _allocation_replay(db, reps, labels, groups, saved, logged, expected, gp_checks):
    """Reproduce the refusal, then look for a complete comparison at the same budget."""
    args = db.parent.parent, db.stem, reps, labels, groups, saved
    _check_saved_views(db, reps, labels, groups, saved, check_allocation=True, gp_checks=gp_checks)
    replay(*args, logged, expected=expected, gp_checks=gp_checks)
    model, (method, budget, imp, _), counts = logged
    for ev in _alternative_choices(saved, logged):
        print(f'{antibody_diagnostic.ALTERNATIVE}{ev}', flush=True)
        other = model, (method, budget, imp, ev), counts
        failed, _ = replay(*args, other, expected='score', constants=set(), alternative=True)
        if not failed:
            return
    raise ValueError('No alternative internal evaluator gave a complete score at the same budget')


def check(root, task=TASK):
    import requests
    from experiments import _shared
    from experiments.noise.noise_helpers import load_noise_data
    from kirby.find_best_hybrid import nested_cv_outer_folds

    title = TASKS[task]
    current = audit.Snapshot(root)
    current.load()
    settings = current.settings()
    views = root / 'cache'
    if (current.state.get('kind') != 'papers' or current.state['root'] != str(root)
            or Path(settings['cache_dir']) != views or views.is_symlink()
            or settings.get('n_outer_folds') != 5 or settings.get('worker_smoke')):
        raise ValueError('Use the Papers production run with its private cache')
    units = current.stage_of(current.row(task), 'search_pruned')['units']
    print(f'{antibody_diagnostic.IDENTITY}{task} | {antibody_diagnostic.attempts(units)}', flush=True)
    failed = [f for f in range(5) if units[f'search_f{f}']['status'] == 'failed']
    if not failed:
        print(f'No failed original {title} folds to inspect.')
        return 0
    env = ledger.settings_env(settings, 'pruned')
    env.update(KIRBY_PAPERS_RUN=str(root), KIRBY_STANDARD_PRUNED='1',
               KIRBY_TUNE='0', KIRBY_PAPERS_BUILD_ENTROPY='0')
    cache = Path(env['KIRBY_CACHE_DIR'])
    if cache != root / 'cache_pruned' or cache.is_symlink():
        raise ValueError('Check the original search directory')
    for key in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_REPS_EXCLUDE', 'KIRBY_REDUCED_SEARCH'):
        os.environ.pop(key, None)
    os.environ.update(env)
    representation_cache.check_complete(views, task, cache)
    with patch.object(requests.Session, 'request', side_effect=ValueError('No downloads')), \
            patch.object(_shared, '_publish_papers_view', side_effect=ValueError('No builds')):
        data, _ = load_noise_data(task)
    y, groups = np.asarray(data['labels']), np.asarray(data['groups'])
    splits = nested_cv_outer_folds(data['reps'], y, groups, 5, 42, 'regression')
    unresolved, unreadable, reproduced = [], [], []
    for fold in failed:
        try:
            db, _ = search_inputs._paths(settings, task, 'pruned', fold)
            saved, _ = search_inputs._saved(settings, task, 'pruned', fold)
            tr, held = splits[fold]
            sample = dict(data, reps=dict(data['reps']))
            actual = search_inputs.record(task, sample, tr, held, fold=fold, n=5, seed=42, suffix=None)
            if saved != actual or set(groups[tr]) & set(groups[held]):
                raise ValueError('Check the training samples, groups, labels, views and settings')
            work = units[f'search_f{fold}']
            ang2 = task == antibody_diagnostic.ANG2
            proof = None
            if (task in antibody_diagnostic.TASKS
                    or (ang2 and type(work.get('attempts')) is int
                        and work['attempts'] == ledger.L_mod.MAX_ATTEMPTS_FAILED)):
                proof = antibody_diagnostic.evidence(root, task, fold, work, saved)
            details, pruning, expected = recorded_failure(root, task, fold, saved)
            if not expected:
                print(f'{title} | outer fold {fold} | original cause unconfirmed. No retry offered.')
            logged = _configuration(details, saved['general'], saved['view_order'])
            which = 'pruning folds' if pruning else 'all inner folds'
            print(f'Outer fold {fold} | checked {len(tr)} training samples | '
                  f'{which} | {logged[0]} {logged[1]}', flush=True)
            training = training_views.training_subset(sample['reps'], tr)
            constants, gp_checks = set(), {}
            if task == TASK and pruning and expected and expected.startswith('allocation:'):
                _allocation_replay(db, training, y[tr], groups[tr], saved, logged, expected, gp_checks)
            else:
                current_errors, earlier_errors = replay(
                    cache, db.stem, training, y[tr], groups[tr], saved, logged, pruning,
                    expected=expected, constants=constants)
                if current_errors:
                    unresolved.append(fold)
                    continue
                if (proof is None or not expected or not (earlier_errors or constants)
                        or (ang2 and (expected != 'score' or not constants))):
                    if constants:
                        reproduced.append(fold)
                    continue
                _check_saved_views(db, training, y[tr], groups[tr], saved, check_allocation=bool(constants),
                                   gp_checks=gp_checks if task == TASK and pruning else None)
            if proof != antibody_diagnostic.evidence(root, task, fold, work, saved):
                raise ValueError('Search files changed during the diagnostic')
            if gp_checks:
                print(antibody_diagnostic.GP_CHECKS + json.dumps(gp_checks, sort_keys=True), flush=True)
                proof = antibody_diagnostic.ALLOCATION_VERSION + proof
                marker = antibody_diagnostic.ALLOCATIONS
            elif constants:
                proof = antibody_diagnostic.CONSTANT_VERSION + proof
                marker = antibody_diagnostic.CONSTANTS
            else:
                marker = antibody_diagnostic.RECOVERED
            print(f'{marker}{task} | {fold} | {proof}', flush=True)
            if constants or gp_checks:
                reproduced.append(fold)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            print(f'Cannot check outer fold {fold} | {exc}', flush=True)
            unreadable.append(fold)
    print(f'{title} | checked {len(failed) - len(unreadable)} of {len(failed)} failed outer folds')
    if unresolved:
        print(f'{title} | current fit still fails on outer folds ' + ', '.join(map(str, unresolved)))
    if unreadable:
        print(f'{title} | incomplete check on outer folds ' + ', '.join(map(str, unreadable)))
    if reproduced:
        print(f'{title} | constant predictions and finite alternatives on outer folds '
              + ', '.join(map(str, reproduced)) + '. Full searches still unverified.')
    elif not unresolved and not unreadable:
        print(f'{title} | finite Spearman for all checked fits with the current views. '
              'The full search is still unverified.')
    return int(bool(unresolved or unreadable))


def check_tasks(root, tasks):
    """Keep one unreadable task from hiding the others in the same allocation."""
    failed = False
    for task in dict.fromkeys(tasks):
        title = TASKS[task]
        print(antibody_diagnostic.BEGIN + title, flush=True)
        try:
            with patch.dict(os.environ):
                failed |= bool(check(root, task))
        except Exception as error:
            print(f'{title} | incomplete check | {type(error).__name__} | {error}', flush=True)
            failed = True
    print(antibody_diagnostic.FINISH, flush=True)
    return int(failed)


if __name__ == '__main__':
    from slurm_scripts.papers_early_checks import session
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=tuple(TASKS), default=[TASK])
    args = parser.parse_args()
    try:
        session(args.run)
        raise SystemExit(check_tasks(args.run.resolve(), args.datasets))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
