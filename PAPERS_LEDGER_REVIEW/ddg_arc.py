"""Repeat only failed DDG feature comparisons on the December worker. Read-only."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tarfile
import tempfile
import traceback
from unittest.mock import patch

REPO = Path('/data/stat-ecr/scat9264/KIRBy')
RUN = REPO.parent / 'papers/run_2026_12_18_72fe9ec7'
REVISION = '1e8bd14559717c4e88b7d63679e9d6ff23ed1131'
TASK = 'ddg_combined'
STEP = 'search_pruned'
ERROR = re.compile(
    r'RuntimeError: Incomplete search at (?P<model>dnn|svm|knn)/(?P<allocation>[\w.-]+)/'
    r'(?P<importance>[\w.-]+)/b=(?P<budget>\d+)/ev=(?P<evaluator>[\w.-]+): '
    r'(?P<message>ddg_combined__ocv5f(?P<fold>[0-4])s42 inner fold (?P<inner>[0-4]) '
    r'failed to build a hybrid with representation count (?P<count>[1-9]\d*|all), '
    r'internal evaluator (?P=evaluator)\. Invalid (?P<method>capped|uncapped) prediction '
    r'score with (?P<added>\d+) augmentation features)')


def allocation():
    """Only ask Slurm about this interactive shell, after checking its ID."""
    job = os.environ.get('SLURM_JOB_ID', '')
    if (not re.fullmatch('[1-9][0-9]*', job) or os.getenv('SLURM_CLUSTER_NAME') != 'arc'
            or os.getenv('SLURM_JOB_PARTITION') != 'interactive'):
        raise ValueError('Run inside an ARC interactive CPU session.')
    line = subprocess.check_output(
        ['squeue', '-h', '-j', job, '-o', '%i|%P|%T|%L|%C|%m|%N'],
        text=True, stderr=subprocess.PIPE, timeout=30).strip()
    fields = line.split('|')
    if (len(fields) != 7 or fields[:3] != [job, 'interactive', 'RUNNING']
            or not re.fullmatch(r'arc-c[0-9]+', fields[6])
            or fields[6] != socket.gethostname().split('.')[0]
            or not re.fullmatch(r'\d+', fields[4]) or int(fields[4]) < 4):
        raise ValueError('Cannot verify one interactive allocation here with at least four CPUs.')
    memory = re.fullmatch(r'(\d+)([MG]?)', fields[5])
    if not memory or int(memory[1]) * (1024 if memory[2] == 'G' else 1) < 16384:
        raise ValueError('Use an interactive allocation with at least 16 GiB.')
    left = re.fullmatch(r'(?:(\d+):)?(\d+):(\d\d)', fields[3])
    if not left or int(left[1] or 0) * 3600 + int(left[2]) * 60 + int(left[3]) < 300:
        raise ValueError('Less than five minutes available, or time remaining unknown.')
    return line


def failure(root, work, fold, method):
    """An earlier attempt cannot explain the latest failure in an appended log."""
    from experiments.orchestrate import runner
    from experiments.papers import audit, full_check, main_augmentation as aug

    path = runner.log_path(root, TASK, STEP, aug.key(fold, method))
    if (work.get('status') != 'failed' or work.get('rc') != 1 or work.get('log') != str(path)
            or not work.get('job') or work.get('fit_limit_reached')):
        return None
    full_check._plain(root, path)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError('Check the failed attempt log.')
    before = audit._stamp(path)
    header = last = ''
    with path.open(errors='replace') as stream:
        for line in stream:
            if re.match(r'^=== \d{4}-\d\d-\d\d ', line):
                header, last = line.rstrip(), ''
            elif re.match(r'^(?:[\w.]*(?:Error|Exception)|KeyboardInterrupt|SystemExit):', line):
                last = line.rstrip()
    if before != audit._stamp(path):
        raise ValueError('The failed attempt changed during the check.')
    found = ERROR.fullmatch(last)
    if (not header.endswith(f'/search_unit.py {TASK} --fold {fold} --n-folds 5')
            or not found or int(found['fold']) != fold or found['method'] != method):
        return None
    return found.groupdict()


def describe(labels, predictions, error):
    import numpy as np

    if error:
        return 'error in model or score | ' + ' '.join(error.split())[:92]
    y, p = np.asarray(labels), np.asarray(predictions)
    if p.shape != y.shape or y.ndim != 1 or len(y) < 2:
        return f'check shapes | labels {y.shape} | predictions {p.shape}'
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        return f'non-finite values | {np.isfinite(p).sum()} finite predictions of {len(y)}'
    distinct, values = np.unique(y).size, np.unique(p).size
    prefix = ('constant predictions' if values == 1 and distinct > 1 else
              'constant labels' if distinct == 1 else 'varying predictions')
    return f'{prefix} | {len(y)} samples | {distinct} distinct labels | {values} distinct predictions'


@contextmanager
def observe(hybrid):
    """Inspect the old worker's own calls. Leave their arguments and return values intact."""
    import numpy as np

    events = []
    latest = {}
    evaluate = hybrid._evaluate_allocation.__code__
    compare = hybrid._augmentation_score.__code__

    def result(frame, event, arg):
        if event == 'exception':
            latest['error'] = f'{arg[0].__name__} | {str(arg[1])[:180]}'
        elif event == 'return':
            local = frame.f_locals
            latest.update(value=arg, labels=local['y_val'], predictions=local.get('y_pred'))
        return result

    def trace(frame, event, arg):
        if event != 'call':
            return None
        if frame.f_code is evaluate:
            latest.clear()
            frame.f_trace_lines = False
            return result
        if frame.f_code is compare:
            local = frame.f_locals
            if latest.get('value') is local['value'] and 'labels' in latest:
                value = float(local['value'])
                events.append((local['method'], int(local['count']),
                               value if np.isfinite(value) else None,
                               describe(latest['labels'], latest['predictions'], latest.get('error'))))
            latest.clear()
        return None

    previous = sys.gettrace()
    if previous is not None:
        raise ValueError('Run this check in a fresh Python process.')
    try:
        sys.settrace(trace)
        yield events
    finally:
        sys.settrace(previous)


def replay(cache, namespace, data, train, saved, case):
    import numpy as np
    from experiments.papers import check_ginkgo as checker, training_views
    from kirby import hybrid
    from kirby.find_best_hybrid import (BUILTIN_METRICS, DEFAULT_N_FOLDS,
                                        _evaluate_hybrid_config, get_model)

    model = case['model']
    grid = saved['distance' if model == 'knn' else 'general']
    detail = tuple(case[name] for name in ('model', 'allocation', 'importance', 'budget', 'evaluator'))
    _, (alloc, budget, imp, ev), counts = checker._configuration(detail, grid, saved['view_order'])
    count = None if case['count'] == 'all' else int(case['count'])
    i = int(case['inner'])
    if count not in counts or i >= saved['inner_folds']:
        raise ValueError('View count or inner fold outside the saved search.')
    y = np.asarray(data['labels'])[train]
    g = np.asarray(data['groups'])[train]
    reps = training_views.training_subset(data['reps'], train)
    donors = {key: values[train] for key, values in data['augmentations'].items()}
    splits = checker._inner_splits(y, g, saved)
    fit, valid = splits[i]
    if set(g[fit]) & set(g[valid]):
        raise ValueError('Shared groups in the inner split.')
    ranks, scores = checker._scores(cache, namespace, reps, y, g, fit, i, ev, imp)
    metric, lower = BUILTIN_METRICS['spearman']
    method = case['method']
    estimator = get_model(model, 'regression')
    if estimator is None:
        raise ValueError('No matching model.')
    with observe(hybrid) as events:
        try:
            _evaluate_hybrid_config(
                reps, y, alloc, budget, imp, estimator, model,
                internal_evaluator=ev, groups=g, n_folds=DEFAULT_N_FOLDS,
                metric_fn=metric, metric_name='spearman', lower_is_better=lower,
                seed=saved['seed'], precomputed_folds=splits, fold_indices=[i],
                augmentations=donors, augmentation_strategy=method,
                importance_cache={(i, imp): ranks}, alloc_cache={(i, ev, 'spearman'): scores},
                rep_count=count, task_type='regression', dataset_name=namespace,
                require_complete_search=True, use_hybrid_eval_cache=False)
        except ValueError as exc:
            if str(exc) != case['message']:
                raise
            repeated = True
        else:
            repeated = False
    print('Comparisons', json.dumps(events))
    if not repeated:
        return 'original failure did not repeat'
    if (not events or events[-1][:3] != (method, int(case['added']), None)
            or events[0][:2] != (method, 0)
            or any(item[0] != method or item[2] is None for item in events[:-1])):
        raise ValueError('The failed comparison could not be matched to its predictions.')
    return events[-1][3]


def snapshot(root):
    from experiments.papers import audit

    current = audit.Snapshot(root)
    state = current.load()
    settings = current.settings()
    if (state['kind'] != 'papers' or state['root'] != str(root)
            or settings['cache_dir'] != str(root / 'cache') or settings.get('worker_smoke')
            or settings.get('paper3_smoke') or settings.get('n_outer_folds') != 5):
        raise ValueError('Check the five-fold Papers run.')
    return settings, current.stage_of(current.row(TASK), STEP)['units']


def stamp(root, cfg, work, fold, method):
    from experiments.papers import audit, full_check, search_inputs

    db, inputs = search_inputs._paths(cfg, TASK, 'pruned', fold, method)
    folder = db.parents[1] / 'fold_scores' / db.stem
    sources = [inputs, Path(work['log']), *sorted(folder.glob('*.pkl'))]
    if db.exists():
        sources.append(db)
    result = {}
    for path in sources:
        full_check._plain(root, path)
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError('Check the attempt files.')
        result[path] = audit._search_stamp(path) if path == db else audit._stamp(path)
    return result


def one(root, cfg, key, work, fold, method, case):
    import numpy as np
    import requests
    from experiments import _shared
    from experiments.noise.noise_helpers import load_noise_data
    from experiments.papers import ledger, main_augmentation as aug, representation_cache, search_inputs
    from kirby.find_best_hybrid import nested_cv_outer_folds

    before = stamp(root, cfg, work, fold, method)
    saved, _ = search_inputs._saved(cfg, TASK, 'pruned', fold, method)
    db, _ = search_inputs._paths(cfg, TASK, 'pruned', fold, method)
    cache = aug.cache(cfg, 'pruned', method)
    if not saved or cache != root / ('cache_pruned_' + method) or cache.is_symlink():
        raise ValueError('Check the original inputs and method.')
    print(key, work['attempts'], case, db)
    representation_cache.check_complete(root / 'cache', TASK, cache)
    env = ledger.settings_env(cfg, 'pruned')
    env.update(KIRBY_CACHE_DIR=str(cache), KIRBY_DATA_DIR=str(cache), KIRBY_PAPERS_RUN=str(root),
               KIRBY_TUNE='0', KIRBY_STANDARD_PRUNED='1', KIRBY_PAPERS_BUILD_ENTROPY='0')
    env[aug.VARIABLE] = method
    with patch.dict(os.environ, env), \
            patch.object(requests.Session, 'request', side_effect=ValueError('No downloads')), \
            patch.object(_shared, '_publish_papers_view', side_effect=ValueError('No new views')):
        data, _ = load_noise_data(TASK)
        labels, groups = np.asarray(data['labels']), np.asarray(data['groups'])
        train, held = nested_cv_outer_folds(data['reps'], labels, groups, 5, 42, 'regression')[fold]
        actual = search_inputs.record(TASK, data, train, held, fold=fold, n=5, seed=42,
                                      suffix=None, method=method)
        if actual != saved or set(groups[train]) & set(groups[held]):
            raise ValueError('Changed samples, folds, labels, views or settings.')
        print('Matched inputs', hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest())
        result = replay(cache, db.stem, data, train, saved, case)
    cfg_after, units = snapshot(root)
    if (cfg_after != cfg or units[key] != work or stamp(root, cfg, work, fold, method) != before
            or failure(root, work, fold, method) != case):
        raise ValueError('The saved attempt or inputs changed. Discard this check.')
    return result


def short(exc):
    return type(exc).__name__ + ' | ' + ' '.join(str(exc).split())[:110]


def check(root):
    from experiments.papers import main_augmentation as aug

    _, units = snapshot(root)
    results = []
    other = 0
    # The newly repeated failure comes first. Check only matching failures.
    for key in sorted(units, key=lambda k: (k != 'search_f2__uncapped', k)):
        match = aug.UNIT_RE.fullmatch(key)
        if not match or match[2] is None or units[key]['status'] != 'failed':
            continue
        fold, method = int(match[1]), match[2]
        try:
            cfg, current = snapshot(root)
            work = current[key]
            if work != units[key]:
                raise ValueError('Attempt changed before the check.')
            case = failure(root, work, fold, method)
            if case is None:
                print('Different failure or log to check', key)
                other += 1
                continue
            outcome = one(root, cfg, key, work, fold, method, case)
            summary = f"inner {case['inner']} | {case['model']} | {case['added']} added | {outcome}"
        except Exception as exc:
            traceback.print_exc()
            summary = 'unverified | ' + short(exc)
        results.append(f'Fold {fold} {method} | {summary}')
        print(results[-1], flush=True)
    results.append(f'DDG | comparisons reported {len(results)} | other failures left alone {other}')
    return results


def protect(event, args):
    """Block writes to the December run and active checkout in this process."""
    if event == 'open':
        name, _, flags = args
        if not flags & (os.O_CREAT | os.O_APPEND | os.O_TRUNC | os.O_WRONLY | os.O_RDWR):
            return
        paths = [name]
    elif event in ('os.rename', 'os.link', 'os.symlink'):
        paths = args[:2]
    elif event in ('os.remove', 'os.rmdir', 'os.chmod', 'os.truncate', 'sqlite3.connect'):
        paths = args[:1]
    elif event == 'os.mkdir' and not Path(os.fsdecode(args[0])).is_dir():
        paths = args[:1]
    else:
        return
    for path in paths:
        if isinstance(path, int):
            continue
        target = Path(os.fsdecode(path))
        if any(p.is_relative_to(r) for r in (RUN, REPO) for p in (target.absolute(), target.resolve())):
            raise PermissionError('Read-only check refused a write or database connection.')


def private_code(directory):
    """Use the December code even if the general worker changes during the check."""
    raw = subprocess.check_output(
        ['git', '--no-pager', 'archive', '--format=tar', REVISION, '--',
         ':(glob)src/kirby/**/*.py', ':(glob)tests/experiments/**/*.py',
         ':(glob)tests/slurm_scripts/**/*.py', 'tests/antibody_baseline_survey.py'],
        cwd=REPO)
    root = directory / 'worker'
    root.mkdir()
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        for item in archive:
            if item.isdir():
                continue
            name = Path(item.name)
            if (not item.isfile() or name.is_absolute() or '..' in name.parts
                    or name.suffix != '.py' or name.parts[0] not in {'src', 'tests'}):
                raise ValueError('Expected only Python files from the December worker.')
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as source, target.open('xb') as output:
                output.write(source.read())
    for name in ('src/kirby/hybrid.py', 'tests/experiments/papers/check_ginkgo.py',
                 'tests/antibody_baseline_survey.py'):
        if not (root / name).is_file():
            raise ValueError('Incomplete December worker.')
    return root


def main():
    if len(sys.argv) != 1 or Path.cwd() != REPO or RUN.resolve() != RUN:
        raise ValueError('Use the December ARC checkout with no options.')
    resources = allocation()
    report = Path(tempfile.mkdtemp(prefix='ddg_check.', dir=RUN.parent)) / 'report.log'
    print('Private DDG check | worker', REVISION[:8], '|', report, flush=True)
    for name in list(os.environ):
        if name.startswith('KIRBY_'):
            os.environ.pop(name)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'LOKY_MAX_CPU_COUNT', 'KIRBY_LGBM_THREADS'):
        os.environ[name] = '1'
    os.environ.update(TMPDIR=str(report.parent), CUDA_VISIBLE_DEVICES='', KIRBY_NO_REDIRECT='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    tempfile.tempdir = str(report.parent)
    sys.addaudithook(protect)
    code = private_code(report.parent)
    sys.path[:0] = [str(code / 'src'), str(code / 'tests'), str(code / 'tests/experiments')]
    with report.open('x', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        print(datetime.now(timezone.utc), resources, REVISION, RUN, sys.executable, sys.version)
        try:
            import numpy, scipy, sklearn, torch
            from kirby import hybrid
            from experiments.papers import check_ginkgo
            print('Imports', hybrid.__file__, check_ginkgo.__file__)
            print('Versions', numpy.__version__, scipy.__version__, sklearn.__version__, torch.__version__)
            if (Path(hybrid.__file__).resolve() != code / 'src/kirby/hybrid.py'
                    or Path(check_ginkgo.__file__).resolve() != code / 'tests/experiments/papers/check_ginkgo.py'):
                raise ValueError('Imports outside the private December copy.')
            print('Threads', torch.get_num_threads())
            lines = check(RUN)
        except Exception:
            traceback.print_exc()
            raise
    print(*lines, sep='\n')
    print('Private replay with the December worker. No retries released, jobs changed or scores written.')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        sys.exit('DDG check stopped | ' + short(exc))
