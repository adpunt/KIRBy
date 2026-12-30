"""Read historical Papers search_full scores and logs without approving reuse.

The November format lacks input_kind. Its scores can describe coverage, but
the stored widths and names cannot establish unchanged feature values.
"""
import ast
from contextlib import closing
from datetime import datetime
import inspect
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np

from experiments.papers import audit, ledger, plan as P, saved_search, search_inputs
from experiments.orchestrate.runner import log_path
from experiments.reduced_search import clean_tier
from experiments.reduction_record import standard_grid
from kirby import result_cache
from kirby.find_best_hybrid import (
    DEFAULT_N_FOLDS, _DEFAULT_STEP_SIZE, _distance_identity_token,
    _objective_metric_name, _find_best_hybrid_inner,
)
from kirby.registry import require


STEP = 'search_full'
OUTER = 5


def source_path(cache, dataset, n, fold):
    """The retired full search used the original fold names, even on AUROC tasks."""
    from kirby.find_best_hybrid import nested_cv_cache_namespace
    namespace = nested_cv_cache_namespace(fold, n, 42)
    return Path(cache) / 'result_db' / f'{dataset}__{namespace}.db'


def _searches(name, *, grids=None):
    from experiments.dataset_policy import similarity_objective_undefined
    from experiments.decided_grid import _knn_only_distance, full_space_lists

    if grids is None:
        general = standard_grid(name)
        distance = _knn_only_distance(full_space_lists('general_distance'), 'general_distance')
    else:
        general, distance = grids
    tier = clean_tier(name)
    metric = require(name).metric
    searches = {
        (tier, 'predictive'): ('general', metric, general),
        (tier.replace('general', 'general_distance', 1), 'predictive'): ('distance', metric, distance),
    }
    if similarity_objective_undefined(name) is None:
        searches[audit.similarity_tier(name), 'similarity'] = (
            'similarity', _objective_metric_name('similarity'), general)
    return searches


def _constants(name):
    # These describe what the current search writes. No model is constructed.
    params = inspect.signature(_find_best_hybrid_inner).parameters
    values = {k: params[k].default for k in (
        'candidate_ranking', 'greedy_tolerance', 'augmentation_margin',
        'augmentation_fraction', 'cv_splitter_id', 'rep_factories_id', 'seed')}
    values.update(aug_threshold=params['augmentation_threshold'].default,
                  aug_budget=params['augmentation_budget'].default,
                  n_folds=DEFAULT_N_FOLDS, step_size=_DEFAULT_STEP_SIZE,
                  distance_metric=_distance_identity_token(), task_type=require(name).task_type,
                  input_kind='V', rep_subset='all', tune='', aug_strategy='none', aug_names='()')
    return {k: result_cache.canon(v) for k, v in values.items()}


def _representations(name):
    from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM

    return DATASET_REPS[REP_LIST_FROM.get(name, name)]['general']


def _scores(row, metric):
    return _checked_scores(row, metric, json.loads(row['fold_scores_json'] or '[]'), row['has_blueprint'])


def _checked_scores(row, metric, values, has_blueprint):
    """Apply the same checks before claiming a unit and before fitting from its blueprint."""
    if (not isinstance(values, list) or not 2 <= len(values) <= DEFAULT_N_FOLDS
            or not all(type(x) in (int, float) and math.isfinite(x) for x in values)
            or (metric == 'auc' and any(not 0 <= x <= 1 for x in values))
            or row['ranking_metric'] != metric or row['metric'] != metric
            or not has_blueprint
            or not all(isinstance(row[k], (float, int)) and math.isfinite(row[k])
                       for k in ('score_mean', 'score_std'))
            or row['score_mean'] != float(np.mean(values))
            or row['score_std'] != float(np.std(values))):
        raise ValueError('inconsistent metric, inner scores, mean, spread or missing blueprint')
    result_cache.feature_counts(row, len(values))
    return len(values)


def _read(db, name, searches, issues, *, method='none'):
    from experiments.papers import main_augmentation as aug

    fields = {r[1] for r in db.execute('PRAGMA table_info(results)')}
    constants = aug.constants(name, method)
    if 'input_kind' not in fields:
        issues.add('older format missing input_kind')
        del constants['input_kind']
    keys = [k for k in result_cache.KEY_COLS if k in fields]
    if set(result_cache.ALL_COLS) - fields - {'input_kind'}:
        raise ValueError('missing saved search fields')
    query = ('SELECT ' + ','.join(keys) + ',score_mean,score_std,ranking_metric,'
             'fold_scores_json,n_features,metrics_json,length(blueprint)>0 AS has_blueprint FROM results')
    identity = None
    expected, seen, best, inner = {}, {}, {}, set()
    observed = {key: set() for key in searches}
    finite_budgets = {key: set() for key in searches}
    choose = min if require(name).lower_is_better else max
    for row in db.execute(query):
        key = row['tier'], row['objective']
        if key not in searches:
            issues.add('unexpected search or objective')
            continue
        title, metric, grid = searches[key]
        signature = row['labels_hash'], row['groups_hash'], row['rep_pool']
        if identity is None:
            identity = signature
            reps = ast.literal_eval(signature[2])
            if (not signature[0].isdigit() or (signature[1] and not signature[1].isdigit())
                    or not reps or len(dict(reps)) != len(reps)
                    or any(not isinstance(k, str) or not k or type(w) is not int or w < 1
                           for k, w in reps)):
                raise ValueError('invalid label hash or representation names and widths')
            if set(dict(reps)) != set(_representations(name)):
                issues.add('different representation names from the current full plan')
            for k, (_, _, plan) in searches.items():
                expected[k] = {(m, *cfg) for m in plan['models']
                               for cfg in saved_search._order(plan, reps, m)}
                seen[k] = set()
        if identity != signature:
            issues.add('different labels, groups or representations within one fold')
        for field, value in constants.items():
            if row[field] != value:
                issues.add(f'different {field}')
        model = row['model']
        observed[key].add(model)
        cfg = (model, row['allocation_method'], int(row['budget']), row['importance_method'],
               row['internal_evaluator'], int(row['rep_count']) if row['rep_count'] else None)
        if cfg in seen[key]:
            issues.add(f'{title} duplicate configurations')
        seen[key].add(cfg)
        try:
            inner.add(_scores(row, metric))
        except (ValueError, TypeError, OverflowError):
            issues.add(f'{title} inconsistent metric, inner scores, mean, spread or missing blueprint')
            continue
        finite_budgets[key].add((model, cfg[2]))
        if title == 'general':
            score = row['score_mean']
            best[model] = choose(best.get(model, score), score)
    if not identity:
        raise ValueError('no matching configurations')
    if len(inner) != 1:
        issues.add(f'check inner fold counts {sorted(inner)}')
    saved = dict(labels_hash=identity[0], groups_hash=identity[1], widths=dict(reps),
                 inner_folds=next(iter(inner)) if len(inner) == 1 else None)
    from kirby import _undefined_spearman
    for record, evidence in _undefined_spearman.read(db, inner_folds=saved['inner_folds']):
        key = record['tier'], record['objective']
        if (key not in searches or searches[key][1] != record['metric']
                or any(record[k] != v for k, v in constants.items())
                or (record['labels_hash'], record['groups_hash'], record['rep_pool']) != identity
                or evidence['phase'] != 'all'):
            issues.add('unexpected search settings for undefined Spearman')
            continue
        cfg = (record['model'], record['allocation_method'], int(record['budget']),
               record['importance_method'], record['internal_evaluator'],
               int(record['rep_count']) if record['rep_count'] else None)
        if cfg in seen[key]:
            issues.add('duplicate configuration with undefined Spearman')
        if (cfg[0], cfg[2]) not in finite_budgets[key]:
            issues.add('missing required score alongside undefined Spearman')
        seen[key].add(cfg)
    counts = []
    for key, (title, _, plan) in searches.items():
        if observed[key] != set(plan['models']):
            issues.add(f"{title} models {sorted(observed[key])} expected {plan['models']}")
        matches = len(seen[key] & expected[key])
        counts.append(f'{title} {matches}/{len(expected[key])}')
        if seen[key] != expected[key]:
            missing = audit._count(len(expected[key] - seen[key]), 'configuration')
            unexpected = audit._count(len(seen[key] - expected[key]), 'configuration')
            issues.add(f'{title} missing {missing}, unexpected {unexpected}')
    return ', '.join(counts), best, [len(expected[k]) for k in searches], saved


def _log(path, name, fold, searches, counts, issues, saved):
    before = audit._stamp(path)
    attempted = 0
    totals, evaluated, models = [], [], []
    header = summary = False
    log_start = None
    inputs = []
    expected_models = [sorted(grid['models']) for _, _, grid in searches.values()]
    with path.open(errors='replace') as stream:
        for line in stream:
            line = line.strip()
            if re.match(r'^=== \d{4}-\d\d-\d\d ', line):
                attempted += 1
                totals, evaluated, models = [], [], []
                inputs = []
                summary = False
                header = line.endswith(f'/orchestrate/search_unit.py {name} --fold {fold} --n-folds {OUTER}')
                log_start = datetime.fromisoformat(line[4:23]) if header else None
            elif line.startswith(search_inputs.PREFIX):
                inputs.append(json.loads(line[len(search_inputs.PREFIX):]))
            elif line.startswith('Representations: ') and '(dims: ' in line:
                names, _, dims = line[len('Representations: '):].partition(' (dims: ')
                keys, widths = ast.literal_eval(names), ast.literal_eval(dims.removesuffix(')'))
                if (len(keys) != len(widths) or len(keys) != len(saved['widths'])
                        or dict(zip(keys, widths)) != saved['widths']):
                    issues.add('logged representation names or widths differ from the database')
            elif line.startswith('Models: '):
                models.append(sorted(ast.literal_eval(line[len('Models: '):])))
            elif match := re.match(r'Searching (\d+) unique configurations', line):
                totals.append(int(match[1]))
            elif match := re.match(r'Evaluating (\d+) configs \(all (\d+) folds\)', line):
                evaluated.append(tuple(map(int, match.groups())))
            elif line.startswith(f'{name} fold {fold}: searches stored in '):
                summary = line.endswith(f'; models {expected_models[0]}; failed []')
            elif 'Results still RECORD' in line or 'Papers refused to replace internal_evaluator=' in line:
                issues.add('log records a failed internal evaluator')
            elif ('WARNING: ESM3' in line or 'WARNING: SaProt' in line
                  or 'WARNING: ProstT5' in line) and 'failed' in line:
                issues.add('log records a failed neural view')
            elif ('Adaptive pruning:' in line or 'pruning mode ' in line or 'Pruned ' in line
                  or 'configurations produced no result' in line or '[SMOKE]' in line):
                issues.add('log records pruning, smoke settings or failed configurations')
            elif ('stored configs reused' in line or 'Resuming full eval:' in line
                  or 'recipes stored by ' in line):
                issues.add('log records previously stored trials')
            elif 'Traceback (most recent call last)' in line:
                issues.add('log contains an exception')
    if attempted != 1:
        issues.add(f'check {attempted} log attempts')
    if len(inputs) == 1:
        search_inputs.check_full(inputs[0], name, fold, searches, saved)
    elif inputs:
        issues.add('multiple input records in one attempt')
    elif saved['inner_folds'] != DEFAULT_N_FOLDS:
        issues.add(f"check inner fold counts {[saved['inner_folds']]}")
    if not header or not summary:
        issues.add('missing Papers command or successful final summary')
    if models != expected_models:
        issues.add(f'logged models {models} differ from {expected_models}')
    if totals != counts or evaluated != [(n, DEFAULT_N_FOLDS) for n in counts]:
        issues.add(f'logged search counts {totals} and evaluations {evaluated} need checking')
    if before != audit._stamp(path):
        issues.add('log changed during check')
    return log_start


def _plain(path, *, directory=False):
    if any(p.is_symlink() for p in (*reversed(path.absolute().parents), path)):
        raise ValueError(f'linked path {path}')
    if directory:
        if not path.is_dir():
            raise ValueError(f'expected a directory at {path}')
    elif not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f'missing, shared or irregular file {path}')


def _stamp(path):
    _plain(path)
    for suffix in ('-wal', '-shm', '-journal'):
        side = Path(str(path) + suffix)
        if side.is_symlink() or side.exists():
            raise ValueError(f'SQLite side file present at {side}')
    return audit._search_stamp(path)


def _times(db):
    if 'created_at' not in {r[1] for r in db.execute('PRAGMA table_info(results)')}:
        return None
    n, valid, first, last = db.execute(
        "SELECT count(*),sum(typeof(created_at) IN ('real','integer')),min(created_at),"
        "max(created_at) FROM results").fetchone()
    if not n or valid != n or not all(math.isfinite(t) for t in (first, last)):
        return None
    return first, last


def _timing(times, unit, log_start, issues):
    # created_at is Unix time. Ledger and runner times have second precision
    # and no UTC offset. Compare on the reader's local clock and say so.
    started, ended = unit.get('started'), unit.get('ended')
    evidence = f'ledger {started} to {ended}, log {log_start}'
    if not times:
        issues.add('missing or invalid database times')
    else:
        first, last = (datetime.fromtimestamp(t) for t in times)
        evidence += f', database {first} to {last} (reader local time)'
    if not started or not ended or log_start is None:
        issues.add('incomplete attempt times')
        return evidence
    start, end = datetime.fromisoformat(started), datetime.fromisoformat(ended)
    if not start <= log_start <= end:
        issues.add('log time outside the ledger attempt')
    if times:
        if first < max(start, log_start):
            issues.add('database times before attempt')
        if last.replace(microsecond=0) > end:
            issues.add('database times after attempt')
    return evidence


def _fold(root, cache, name, key, unit, searches, files, *, archive=None):
    fold = int(P.SEARCH_UNIT_RE.fullmatch(key)[1])
    path = source_path(cache, name, OUTER, fold)
    if archive is not None:
        path = archive / path.name
    log = log_path(root, name, STEP, key)
    before = _stamp(path)
    if before[:2] in files:
        raise ValueError('shared search database')
    files.add(before[:2])
    issues = set()
    if require(name).metric == 'auc':
        issues.add('unverified AUROC predictions in the earlier full search')
    from experiments.dataset_policy import resolve_model_skips
    conflict = set(resolve_model_skips(name, 'none')) & set(next(iter(searches.values()))[2]['models'])
    if conflict:
        issues.add(f'model exclusions disagree with the full grid for {sorted(conflict)}')
    if archive is None:
        directory = Path(cache) / 'searches'
        if directory.is_symlink():
            raise ValueError('linked search directory')
        if next(directory.glob(path.stem + '__*.pruning.json'), None):
            issues.add('pruning record found')
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        times = _times(db)
        counts, best, totals, saved = _read(db, name, searches, issues)
    log_start = None
    try:
        if unit.get('rc') != 0 or unit.get('log') != str(log):
            issues.add('check ledger exit status or log path')
        else:
            _plain(log)
            log_start = _log(log, name, fold, searches, totals, issues, saved)
        if unit.get('attempts') != 1:
            issues.add('multiple or unrecorded attempts')
    except (OSError, SyntaxError, TypeError, ValueError) as exc:
        issues.add(f'cannot check log {exc}')
    evidence = _timing(times, unit, log_start, issues)
    if _stamp(path) != before:
        issues.add('database changed during check')
    source = 'archive' if archive is not None else 'live'
    print(f"{source} | {name} fold {fold} | matching configurations {counts} | "
          + (', '.join(sorted(issues)) if issues else 'scores and log agree with the grid')
          + (f' | {evidence}' if issues or archive is not None else ''))
    return {} if issues or archive is not None else best


def run(root, *, archive=None):
    """Only inspect completed full units. Even a clean report cannot prove unchanged inputs."""
    if not root:
        print('Specify a Papers run with --run.', file=sys.stderr)
        return 2
    current = audit.Snapshot(root)
    settings_path = current.root / ledger.SETTINGS_NAME
    checked = passed = archived = 0
    files = set()
    try:
        before = audit._stamp(settings_path)
        state = current.load()
        settings = current.settings()
        if (state['kind'] != 'papers' or settings.get('paper3_smoke') or settings.get('worker_smoke')
                or settings['n_outer_folds'] != OUTER or settings['aug_conditions'] != ['none']
                or settings['searches']['full'] != dict(space='full', pruning=None)):
            raise ValueError('Expected the production full search without pruning or augmentation')
        if (any(v and k.startswith(('KIRBY_SMOKE_', 'KIRBY_LOCAL_', 'KIRBY_SEARCH_BUDGETS'))
                for k, v in os.environ.items()) or os.environ.get('KIRBY_SEARCH_AUG', 'none') != 'none'):
            raise ValueError('Check local search overrides before comparing the full grid')
        cache = ledger.search_cache(settings, 'full')
        if archive is not None:
            if not archive:
                raise ValueError('Specify the archive directory')
            archive = Path(archive).absolute()
            _plain(archive, directory=True)
            if any(archive.resolve() == (Path(ledger.search_cache(settings, search)) / 'result_db').resolve()
                   for search in P.SEARCHES):
                raise ValueError('Archive is a live search directory')
            print(f'Archive evidence only at {archive}. No archive file replaces a live search.')
        missing = sorted(set(P.PAPER2_DATASETS) - state['rows'].keys())
        complete_plan = not missing
        if missing:
            print('Missing prediction tasks | ' + ', '.join(missing))
        expected = {P.SEARCH_UNIT.format(fold=i) for i in range(OUTER)}
        for name, row in state['rows'].items():
            step = current.stage_of(row, STEP)
            if name in P.PAPER2_DATASETS and (not step or step['units'].keys() != expected):
                complete_plan = False
                print(f'{name} | expected 5 full search folds')
            if not step:
                continue
            if name not in P.PAPER2_DATASETS or name != row['dataset']:
                raise ValueError('Unexpected task in the full search')
            scores = []
            searches = None
            for key, unit in step['units'].items():
                if unit['status'] != 'ok':
                    continue
                checked += 1
                try:
                    if key not in {P.SEARCH_UNIT.format(fold=i) for i in range(OUTER)}:
                        raise ValueError('unexpected fold')
                    if searches is None:
                        searches = _searches(name)
                        print(f"{name} | general models {next(iter(searches.values()))[2]['models']} "
                              f"| distance model knn | metric {require(name).metric}")
                except (OSError, ValueError, TypeError, SyntaxError, KeyError, OverflowError,
                        AttributeError, sqlite3.Error) as exc:
                    print(f'{name} {key} | cannot verify | {exc}')
                    continue
                for directory in ([None, archive] if archive is not None else [None]):
                    try:
                        best = _fold(current.root, cache, name, key, unit, searches, files,
                                     archive=directory)
                        if directory is not None:
                            archived += 1
                        elif best:
                            passed += 1
                            scores.extend(best.values())
                    except (OSError, ValueError, TypeError, SyntaxError, KeyError, OverflowError,
                            AttributeError, sqlite3.Error) as exc:
                        label = 'archive' if directory is not None else 'live'
                        print(f'{label} | {name} {key} | cannot verify | {exc}')
            if scores:
                print(f'{name} best general search scores per model and fold | '
                      f'{min(scores):.6g} to {max(scores):.6g} {require(name).metric}')
        if audit._stamp(settings_path) != before:
            raise ValueError('Run settings changed during the report')
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        print(f'Cannot read the full search. {exc}', file=sys.stderr)
        return 2
    print(f'Live searches | {passed} of {checked} completed search_full folds matched the grid and logs.')
    if archive is not None:
        print(f'Archive | inspected {archived} of {checked} named folds. Origin unverified.')
    print('Search scores only. Unchanged inputs and historical settings remain unverified. '
          'No reuse approved.')
    return int(not complete_plan or not checked or passed != checked)
