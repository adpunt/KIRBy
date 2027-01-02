"""Check two-group augmentation failures against the actual training samples."""
import argparse
from collections import Counter
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == '__main__':
    # Limit the private replay before importing NumPy and joblib. Importing
    # the retry checks from a regular worker must leave its limits alone.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS',
                 'LOKY_MAX_CPU_COUNT', 'KIRBY_LGBM_THREADS'):
        os.environ[name] = '1'

from experiments.orchestrate import runner
from experiments.papers import (antibody_diagnostic as diag, audit, full_check, ledger,
                                main_augmentation as aug, representation_cache,
                                retry_failed_searches as retry, search_inputs)

GINKGO = ('ginkgo_hic', 'ginkgo_acsins', 'ginkgo_colloidal', 'ginkgo_titer')
TASKS = (*GINKGO, 'flab_binding_adams', 'flab_expression_adams')
STEP = retry.STEP
ERROR = re.compile(
    r'ValueError: (?P<search>\w+) inner fold (?P<inner>[0-3]) failed to build a hybrid '
    r'with representation count (?:[1-9]\d*|all), internal evaluator [\w.-]+\. '
    r'Cannot rank augmentation features\. Out-of-fold predictions failed\. '
    r'ValueError: Cannot keep groups together in 3 folds for (?P<count>\d+) training samples')


def _failure(root, task, key, work, fold):
    """An earlier traceback in an appended log cannot explain a later failure."""
    from experiments.reduction_record import source_path

    path = runner.log_path(root, task, STEP, key)
    if (work.get('log') != str(path) or work.get('rc') != 1 or not work.get('job')
            or work.get('fit_limit_reached')):
        return None
    full_check._plain(root, path)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f'Check the failed search log at {path}')
    before = audit._stamp(path)
    header = error = ''
    with path.open(errors='replace') as stream:
        for line in stream:
            if re.match(r'^=== \d{4}-\d\d-\d\d ', line):
                header, error = line.rstrip(), ''
            elif re.match(r'^(?:[\w.]*(?:Error|Exception)|KeyboardInterrupt|SystemExit):', line):
                error = line.rstrip()
    if audit._stamp(path) != before:
        raise ValueError(f'The attempt changed during the check at {path}')
    if not header.endswith(f'/search_unit.py {task} --fold {fold} --n-folds 5'):
        return None
    match = ERROR.fullmatch(error)
    # Compare the full name used for this task's saved scores. AUROC adds
    # __auc1 to Adams binding. Adams expression and Ginkgo use no suffix.
    if match and match['search'] == source_path(root, task, 5, fold).stem:
        return int(match['inner']), int(match['count'])


def _proof(root, cfg, task, key, work):
    if (task not in TASKS or cfg.get('worker_smoke') or cfg.get('paper3_smoke')
            or Path(cfg['cache_dir']) != root / 'cache'):
        raise ValueError('Use the original Papers run for the failed augmentation search')
    fold, method = aug.parse(cfg, task, STEP, key)
    if method not in aug.METHODS:
        raise ValueError('Only capped and uncapped searches use this check')
    saved, _ = search_inputs._saved(cfg, task, 'pruned', fold, method)
    if not saved or saved['inner_folds'] != 4:
        raise ValueError(f'Check the four inner folds for {task} {key}')
    return diag.GROUP_VERSION + diag.evidence(root, task, fold, work, saved, method=method)


def hold(root, settings, task, step, key, work):
    """At dispatch recheck the exact failed attempt, inputs, log and previous scores."""
    try:
        if step == STEP and work[diag.REVIEW] == _proof(root, settings, task, key, work):
            return None
    except (OSError, TypeError, ValueError, KeyError, RecursionError) as exc:
        return f'Check {task} {key} before retrying. {exc}'
    return f'Changed augmentation failure or search inputs for {task} {key}'


def _replay(root, cfg, task, key, inner, count):
    """Run the ranking step on a saved view. No search, downloads or new views."""
    import numpy as np
    import requests
    from experiments import _shared
    from experiments.noise.noise_helpers import load_noise_data
    from kirby import hybrid
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS, _make_cv_splitter, nested_cv_outer_folds
    from kirby.registry import require

    fold, method = aug.parse(cfg, task, STEP, key)
    saved, _ = search_inputs._saved(cfg, task, 'pruned', fold, method)
    cache = aug.cache(cfg, 'pruned', method)
    representation_cache.check_complete(root / 'cache', task, cache)
    env = ledger.settings_env(cfg, 'pruned')
    env.update(KIRBY_CACHE_DIR=str(cache), KIRBY_DATA_DIR=str(cache), KIRBY_PAPERS_RUN=str(root),
               KIRBY_STANDARD_PRUNED='1', KIRBY_TUNE='0', KIRBY_PAPERS_BUILD_ENTROPY='0')
    env[aug.VARIABLE] = method
    with patch.dict(os.environ, env), \
            patch.object(requests.Session, 'request', side_effect=ValueError('No downloads')), \
            patch.object(_shared, '_publish_papers_view', side_effect=ValueError('No builds')):
        for var in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_REPS_EXCLUDE', 'KIRBY_REDUCED_SEARCH'):
            os.environ.pop(var, None)
        data, _ = load_noise_data(task)
        y, g = np.asarray(data['labels']), np.asarray(data['groups'])
        kind = require(task).task_type
        train, held = nested_cv_outer_folds(data['reps'], y, g, 5, 42, kind)[fold]
        actual = search_inputs.record(task, data, train, held, fold=fold, n=5, seed=42,
                                      suffix=None, method=method)
        if saved != actual or set(g[train]) & set(g[held]):
            raise ValueError(f'Changed samples, folds, views or settings for {task} {key}')
        cv, grouped = _make_cv_splitter(g[train], DEFAULT_N_FOLDS, 42, task_type=kind,
                                        shrink_to_fit=True)
        fit, valid = list(cv.split(train, y[train], g[train]))[inner]
        it = train[fit]
        sub, val = hybrid.internal_holdout_split(len(it), y[it], g[it], dataset_name=task)
        index, other = it[sub], it[val]
        groups, sizes = np.unique(g[index], return_counts=True)
        if (not grouped or set(g[it]) & set(g[train[valid]]) or len(index) != count
                or len(groups) != 2 or set(groups) & set(g[other])):
            raise ValueError(f'Different training groups for {task} {key} inner fold {inner}')
        # This is the residual calculation shared by both methods. Use an
        # actual fixed view, with no access to labels outside the failed fit.
        fixed = set(saved['widths']).difference(saved.get('training_views', {}))
        name = min(fixed, key=lambda v: (saved['widths'][v], v))
        residuals = hybrid._oof_base_residuals(
            data['reps'][name][index], y[index], kind == 'classification', g[index])
        if (hybrid._last_residual_state[-1] != 'out_of_fold' or residuals.shape != (count,)
                or not np.isfinite(residuals).all()):
            raise ValueError(f'Incomplete group predictions for {task} {key}')
        print(f'{task} | {key} | inner fold {inner} | {name} | groups {sizes[0]} and {sizes[1]} | '
              f'{count} out-of-fold predictions verified')


def _snapshot(current):
    retry._validate_run(current)
    root, cfg = current.root, current.settings()
    if current.state.get('kind') != 'papers' or current.state.get('root') != str(root):
        raise ValueError('Use the original Papers run')
    found = []
    for task in TASKS:
        row = current.state['rows'].get(task)
        if not row or row.get('cut'):
            continue
        step = current.stage_of(row, STEP)
        for key, work in sorted(step['units'].items()):
            m = aug.UNIT_RE.fullmatch(key)
            if (not m or not m[2] or work.get('status') != 'failed' or diag.REVIEW in work
                    or type(work.get('attempts')) is not int
                    or not 1 <= work['attempts'] <= ledger.L_mod.MAX_ATTEMPTS_FAILED):
                continue
            failure = _failure(root, task, key, work, int(m[1]))
            if failure:
                proof = _proof(root, cfg, task, key, work)
                found.append((task, key, work['attempts'], *failure, proof))
    return found, diag.fingerprint([str(root), current.state['created'], found])[:20]


def _summary(current, found):
    """Distinguish the original failures and any other augmentation errors."""
    matched = Counter(item[0] for item in found)
    for task in TASKS:
        row = current.state['rows'].get(task)
        if not row or row.get('cut'):
            continue
        counts = Counter()
        for key, work in current.stage_of(row, STEP)['units'].items():
            match = aug.UNIT_RE.fullmatch(key)
            if match and work.get('status') == 'failed':
                counts[match[2] or 'original'] += 1
                if match[2] and diag.REVIEW in work:
                    counts['reviewed'] += 1
        if counts:
            other = sum(counts[m] for m in aug.METHODS) - matched[task] - counts['reviewed']
            print(f'Failed | {task} | original {counts["original"]} | capped {counts["capped"]} | '
                  f'uncapped {counts["uncapped"]} | split verified {matched[task]} | '
                  f'already reviewed {counts["reviewed"]} | other augmentation failures {other}')


def review(root, apply=None):
    current = ledger.PapersLedger(root)
    retry._validate_run(current)
    current.load()
    found, token = _snapshot(current)
    if apply is not None and token != apply:
        raise ValueError('The failed searches changed. Repeat the check.')
    selected = []
    for task, key, attempts, inner, count, proof in found:
        _replay(current.root, current.settings(False), task, key, inner, count)
        if attempts == ledger.L_mod.MAX_ATTEMPTS_FAILED:
            selected.append((task, key, proof))
    current.load()
    if _snapshot(current) != (found, token):
        raise ValueError('The failed searches changed during verification. Repeat the check.')
    _summary(current, found)
    print(f'Group split failures matched | {len(found)} | automatic retries {len(found)-len(selected)} | '
          f'need a reviewed retry {len(selected)}')
    if not selected:
        print('No extra attempts needed for the matched failures. No changes.')
        return
    if apply is None:
        print(f'Preview only | {len(selected)} group retries | --apply {token}')
        return token
    with retry._checked_workers(current), current.locked():
        retry._validate_run(current)
        for task, key, proof in selected:
            row = current.row(task)
            step = current.stage_of(row, STEP)
            unit = step['units'][key]
            if (row.get('claim') or row.get('cut') or diag.REVIEW in unit
                    or retry.hold(current.root, current.settings(), task, STEP, key,
                                  dict(unit, **{diag.REVIEW: proof}))):
                raise ValueError(f'Check the current attempt for {task} {key}')
        for task, key, proof in selected:
            step = current.stage_of(current.row(task), STEP)
            step['units'][key][diag.REVIEW] = proof
            if step['status'] == 'done_with_failures':
                step.update(status='running', ended=None)
        current.event(what='review_augmentation_groups', folds=selected, preview=token)
    print(f'Approved one retry for each of {len(selected)} failed augmentation searches. '
          'Previous attempts, scores and pauses retained. No jobs submitted.')
    return token


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--apply')
    args = p.parse_args()
    try:
        from slurm_scripts.papers_interactive import allocation
        allocation(args.run, group_check=True)
        review(args.run, args.apply)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        p.error(str(exc))
