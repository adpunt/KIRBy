#!/usr/bin/env python3
"""What every Papers 2 and 3 job runs, queued or by hand in an srun: take the
next dataset with work that is not held, run its units one at a time, record
each one, go on until nothing is left for this job or the job ends.

    python tests/experiments/papers/worker.py                     next dataset with work
    python tests/experiments/papers/worker.py --dataset herg_ki   eligible work on this prediction task
    python tests/experiments/papers/worker.py --dataset herg_ki --stage search_pruned
    python tests/experiments/papers/worker.py --dataset herg_ki --stage search_pruned --unit search_f2
    python tests/experiments/papers/worker.py --dry-run

The steps are plan.py's: reps, search_pruned, search_fast, full_check, reduced_check,
pretraining_searches, search_reps_excluded (the search with three representations left out of the
candidate list), paper2, pretraining (one unit per objective per outer fold),
paper3 and paper3_noise_rest.

The run is tests/results/CURRENT_PAPERS (written by ledger.py init), --run,
or KIRBY_PAPERS_RUN. The unit loop is the experiments' worker's own
(tests/experiments/worker.py work_row). Every unit runs with the environment
the run's RUN_SETTINGS.json gives (its own cache, the search space, the
pruning mode, the representations left out), read when the unit starts.
"""
import argparse
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if __name__ == '__main__' and '--help' not in sys.argv and '-h' not in sys.argv:
    from slurm_scripts.papers_install import protect_worker
    _checkout_lock = protect_worker(REPO)

from experiments import worker as exp_worker                  # noqa: E402
from experiments.orchestrate import ledger as L_mod, runner   # noqa: E402
from experiments.papers import plan as P                      # noqa: E402
from experiments.papers import additional_search, main_augmentation, paper2, pretraining_inputs  # noqa: E402
from experiments.papers.ledger import (PapersLedger, resolve_run,   # noqa: E402
                                       read_settings, settings_env, reduction_request,
                                       experiment_search_hold, independent_of_search, search_cache)


def _array_launch(root, job):
    """Record the version after the original study gives this allocation to Papers."""
    import subprocess
    from experiments.papers import cache_history
    from slurm_scripts import papers_install

    parent = os.environ.get('SLURM_ARRAY_JOB_ID')
    if parent is None and 'SLURM_ARRAY_TASK_ID' not in os.environ:
        return True
    index = os.environ.get('SLURM_ARRAY_TASK_ID', '')
    match = cache_history._JOB.fullmatch(job)
    if not (match and match[3] and parent and parent.isdigit() and index.isdigit()):
        print('Check the array job identity. No launch recorded.', flush=True)
        return False
    cluster, number, node = match.groups()
    try:
        path = cache_history.array_log(root, cluster, number)
        if path.parent.resolve() != path.parent:
            raise ValueError(f'Check the path to {path}')
        revision = papers_install.head(REPO)
        if not re.fullmatch('[0-9a-f]{40}', revision):
            raise ValueError('Unknown worker revision')
        header = (f'papers job {number} cluster {cluster} node {node} array {parent}_{index}\n'
                  f'commit {revision}  run {root}\n')
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open('x') as stream:
                stream.write(header)
        except FileExistsError:
            if not path.is_symlink() and path.is_file() and path.stat().st_size == len(header.encode()):
                if path.read_text() == header:
                    return True
            raise ValueError(f'Keep the existing launch log and check {path}')
        print(f'Array {parent}_{index} started Papers in {cluster} job {number}. Log {path}', flush=True)
        return True
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f'Check the array worker launch. {exc}', flush=True)
        return False


def _latest_summary(log, marker, *, limit=4096):
    """Look back to the latest attempt, even if a library flushed a large log at exit."""
    token = marker.encode()
    # A killed process can leave a partial line immediately before the next
    # timestamp. The other separator also covers old logs with a plain heading.
    boundary = re.compile(rb'[\r\n](' + re.escape(token) + rb')|[\r\n]=== |=== \d{4}-\d\d-\d\d ')
    with Path(log).open('rb') as stream:
        end = stream.seek(0, 2)
        overlap = b''
        while end:
            start = max(0, end - 65536)
            stream.seek(start)
            data = stream.read(end - start) + overlap
            if not start:
                data = b'\n' + data
            last = None
            for match in boundary.finditer(data):
                last = match
            if last is not None:
                if not last[1]:
                    return None
                stream.seek(start + last.start(1) - int(not start))
                return stream.readline(limit).decode(errors='replace').splitlines()[0]
            # A marker or attempt header may span two reads.
            overlap = data[:max(len(token), 16)]
            end = start
    return None


def verify_search(run_root, name, step, unit, log):
    """Check large outputs before the worker takes the shared ledger lock."""
    if PapersLedger.first_noise(step, unit) or step == P.NOISE_REST_STEP:
        current = PapersLedger(run_root)
        current.load()
        current.read_result(P.result_file(current.root, step, name, unit), name, step, unit)
        return
    if step not in P.SEARCH_STEPS:
        return
    from experiments.decided_grid import decided_models
    from experiments.papers import audit

    match = (main_augmentation.UNIT_RE if step == 'search_pruned' else P.SEARCH_UNIT_RE).fullmatch(unit)
    if not match or not log:
        raise ValueError(f'Missing search fold or log for {name} {step} {unit}')
    # search_unit.py prints the sorted model names followed by any failures.
    marker = f'{name} fold {int(match[1])}: searches stored in '
    expected = sorted(decided_models(name))
    line = _latest_summary(log, marker)
    if line is None:
        raise ValueError(f'Missing search summary for {name} {step} {unit} in the latest attempt')
    if not expected or not line.endswith(f'; models {expected}; failed []'):
        raise ValueError(f'Incomplete search for {expected}. {line}')
    if step == f'search_{P.REPS_EXCLUDED_SEARCH}':
        from experiments.papers.pretraining_ready import inspect_fold
        inspect_fold(read_settings(run_root), name, int(match[1]))
    elif step == 'search_full':
        audit.complete_general(read_settings(run_root), name, step, unit)
    else:
        audit.verify_search_scores(read_settings(run_root), name, step, unit)
        if step == 'search_pruned':
            from experiments.papers import pruned_winners
            pruned_winners.bound_inputs(run_root, read_settings(run_root), name, int(match[1]),
                                        method=match[2] or 'none')


def command_for(row_name, row, stage_name, unit_key, run_root, *, verify_only=False):
    """(argv, env, result_dir) for one unit."""
    run_root = Path(run_root)
    env = runner.common_env(run_root)
    env.pop('KIRBY_PRETRAINING_SOURCE', None)
    env.pop(main_augmentation.VARIABLE, None)
    env.pop('KIRBY_RUN', None)          # never the old experiments' ledger
    env['KIRBY_PAPERS_RUN'] = str(run_root)
    st = read_settings(run_root)
    if stage_name in ('paper3', P.NOISE_REST_STEP) and not verify_only:
        reason = P.noise_condition_hold(row['dataset'], unit_key)
        if reason:
            raise ValueError(reason)
    if stage_name in ('paper2', 'paper3') and not verify_only:
        from experiments.papers import budget_schedule
        allowed = budget_schedule.allowed(st, stage_name, row['dataset'])
        limited = budget_schedule.restricted(st, stage_name)
        if (limited or allowed) and unit_key not in allowed:
            raise ValueError(f'{unit_key} is outside the experiments open in {stage_name}')
    if P.model_sweep.SMOKE in st:
        current = PapersLedger(run_root)
        current.load()
        if (stage_name != P.model_sweep.STEP
                or P.model_sweep.check_smoke(current, st) != (row_name, unit_key)):
            raise ValueError('Worker request differs from the isolated sweep fit')
    if row['kind'] == 'dataset' and (row['dataset'] != row_name or row_name not in P.PAPER2_DATASETS):
        raise ValueError(f'Unexpected prediction task {row_name}')
    P.model_sweep.check_dispatch(run_root, row, stage_name, st)
    if row['kind'] == 'dataset' and not verify_only:
        from experiments.papers import search_start
        why = search_start.hold(st, row_name, stage_name)
        if why:
            raise ValueError(why)
    if stage_name in (P.PRETRAINING_STEP, f'search_{P.REPS_EXCLUDED_SEARCH}') and (
            row_name not in P.PRETRAINING_DATASETS):
        raise ValueError(f'{row_name} is outside the pretraining prediction tasks')
    search = None
    if stage_name == P.LEGACY_FULL_STEP:
        raise ValueError('The November full searches are for inspection only. Use full_check.')
    if stage_name in P.SEARCH_STEPS:
        search = stage_name[len('search_'):]
    elif stage_name == P.PRETRAINING_STEP:
        # All pretraining searches share the exclusions. Select the fold's
        # directory after checking the requested objective and fold.
        search = P.STEP_SEARCH[P.PRETRAINING_STEP]
    elif stage_name in P.EXPERIMENT_STEPS:
        why = experiment_search_hold(st)
        if why:
            raise ValueError(why)
        search = st['experiments_search']
    # Interactive sessions can still have settings from a different search.
    for key in list(env):
        if key.startswith(('KIRBY_LOCAL_', 'KIRBY_SMOKE_', 'KIRBY_C21_')):
            del env[key]
    for variable in (additional_search.REDUCED, additional_search.EXTRA, 'KIRBY_STANDARD_PRUNED', 'KIRBY_TUNE',
                     'KIRBY_PAPERS_CLEAN_READ',
                     'KIRBY_FULL_CHECK_CACHE', 'KIRBY_C06_FAMILIES', 'KIRBY_C06_VARIANTS_PER_FAMILY',
                     'KIRBY_C23_CONDITIONS', 'KIRBY_C23_BUDGETS', 'KIRBY_PAPER2_META_LEARNERS',
                     'KIRBY_C33_INTERPOLATION_RATIOS', 'KIRBY_C33_EXTRA_BUDGETS',
                     'KIRBY_NOISE_CONTROLS', 'KIRBY_NOISE_N_FOLDS', 'KIRBY_NOISE_LIGHT_ESTIMATORS',
                     'KIRBY_SIMILARITY_SETTINGS', 'KIRBY_NOISE_ONLY_FOLDS', 'KIRBY_NOISE_PROMOTE',
                     'KIRBY_NOISE_CACHE', 'KIRBY_NOISE_CHECKPOINT', 'KIRBY_NOISE_SCREEN_TOP',
                     'KIRBY_COLD_SEARCH_MAX_CONFIGS', 'KIRBY_N45_SMOKE_DETECTORS', 'KIRBY_FIRST_FOLDS',
                     'KIRBY_POOL_SUBSET', 'KIRBY_MAX_CLEANUP_FEATURES',
                     'KIRBY_SEARCH_REPS_EXCLUDE', 'KIRBY_SEARCH_BUDGETS',
                     'KIRBY_PAPER2_TASK', 'KIRBY_C16_SWEEPS', 'KIRBY_C21_STRATEGIES',
                     'KIRBY_PAPER3', 'KIRBY_PAPER3_SMOKE', 'KIRBY_CLIFF_SETTINGS',
                     'KIRBY_S05_SELECTION', 'KIRBY_S05_OPTIONS', 'KIRBY_IMPORTANCE_EXPONENT',
                     'KIRBY_S10_WEIGHT_CONVENTION', 'KIRBY_N44_SECOND_RUN',
                     'KIRBY_N44_CUTOFF_SWEEP', 'KIRBY_N44_REQUEST_ID', 'KIRBY_NOISE_HYBRID_ROLES'):
        env.pop(variable, None)
    env.update(settings_env(st, search))
    # The checkpoint environment and completed outputs must agree on the
    # task used for feature importance. Never inherit a previous unit's task.
    additional_search.configure_identity(env, row['dataset'], stage_name, unit_key)
    from experiments.papers import selected_features
    selected_features.configure(env, st, row['dataset'], stage_name, unit_key)
    if stage_name in P.ACTIVE_SEARCH_STEPS:
        env.update(KIRBY_TUNE='0', KIRBY_RESULT_DB='1')
        env.pop('KIRBY_SEARCH_REVERSE', None)
    if stage_name == 'search_pruned':
        env.update(KIRBY_STANDARD_PRUNED='1', KIRBY_TUNE='0')
    if stage_name in P.EXPERIMENT_STEPS and search == 'pruned':
        env.update(KIRBY_PAPERS_CLEAN_READ='1', KIRBY_TUNE='0')
    mode = additional_search.mode(stage_name, unit_key, row['dataset'])
    if mode:
        from experiments.papers import budget_schedule
        request = reduction_request(st, row, paper3=stage_name in ('paper3', P.NOISE_REST_STEP))
        env[mode] = json.dumps(budget_schedule.configure(
            request, st, row['dataset'], stage_name, unit_key))
        env.update(KIRBY_TUNE='0', KIRBY_RESULT_DB='1')
        if mode == additional_search.REDUCED:
            env['KIRBY_SEARCH_PRUNING'] = 'none'
    py = sys.executable
    ds = row['dataset']
    if stage_name == P.PRETRAINING_COMPARISON:
        from experiments.papers import pretraining_searches
        output = P.result_file(run_root, stage_name, ds, unit_key)
        env.update(pretraining_searches.environment(run_root, st, ds, unit_key))
        return ([py, '-u', str(HERE / 'pretraining_searches.py'), '--run', str(run_root),
                 '--dataset', ds, '--unit', unit_key], env, output.parent)
    if stage_name == P.REDUCED_STEP:
        from experiments.papers import reduced_check
        current = PapersLedger(run_root)
        current.load()
        env.update(reduced_check.environment(current, ds, unit_key, verify_only=verify_only))
        output = P.result_file(run_root, stage_name, ds, unit_key).parent
        return ([py, '-u', str(HERE / 'reduced_check.py'), '--run', str(run_root),
                 '--dataset', ds, '--unit', unit_key], env, output)
    if stage_name == P.FULL_CHECK_STEP:
        from experiments.papers import full_check
        if (row['kind'] != 'dataset' or st.get('paper3_smoke')
                or st.get('open', {}).get(stage_name) is not True
                or unit_key not in P.full_check_units(ds, 5)):
            raise ValueError('Comparison closed or outside the registered task, model and fold')
        why = PapersLedger(run_root).comparison_wait(row, unit_key)
        if why:
            raise ValueError(why)
        env.update(full_check.environment(run_root, st, ds, unit_key))
        output = P.result_file(run_root, stage_name, ds, unit_key).parent
        return ([py, '-u', str(HERE / 'full_check.py'), '--run', str(run_root),
                 '--dataset', ds, '--unit', unit_key], env, output)
    if stage_name == P.model_sweep.STEP:
        sweep = P.model_sweep
        if (row['kind'] != sweep.STEP or row_name != sweep.PREFIX + ds
                or st.get('open', {}).get(sweep.STEP) is not True
                or st.get('paper3_smoke') or (st.get('worker_smoke') and sweep.SMOKE not in st)):
            raise ValueError('Initial model sweep is closed or belongs to another task')
        for key in ('KIRBY_SEARCH_SPACE', 'KIRBY_SEARCH_PRUNING', 'KIRBY_SEARCH_AUG'):
            env.pop(key, None)
        if not verify_only:
            from experiments.papers import resources, sweep_inventory, sweep_resources
            sweep_resources.check(st, ds, unit_key, resources.allocation(os.environ))
            sweep_inventory.dispatch(run_root, st, ds, unit_key)
            if sweep.SMOKE not in st:
                env.update(sweep_resources.crop_environment(ds, env))
        argv, env, folder = sweep.command(py, run_root, ds, unit_key, st, env)
        if not verify_only:
            folder.mkdir(parents=True, exist_ok=True)
        return argv, env, folder
    if stage_name == 'reps':
        from experiments.papers.representation_cache import required_views
        argv = [py, '-u', str(TESTS / 'precompute_reps.py'), ds, '--reps', ','.join(required_views(ds))]
        return argv, env, None
    if stage_name in P.SEARCH_STEPS:
        fold, method = main_augmentation.parse(st, ds, stage_name, unit_key)
        n = st.get('n_outer_folds') or 5
        if method != 'none':
            cache = main_augmentation.cache(st, stage_name[len('search_'):], method)
            env.update(KIRBY_CACHE_DIR=str(cache), KIRBY_DATA_DIR=str(cache))
            env[main_augmentation.VARIABLE] = method
        return ([py, '-u', str(TESTS / 'experiments' / 'orchestrate' / 'search_unit.py'),
                 ds, '--fold', str(fold), '--n-folds', str(n)], env, None)
    if stage_name == 'paper2':
        if row['kind'] != 'dataset':
            from experiments.papers import paper2_comparisons
            return paper2_comparisons.command(py, run_root, row_name, row, unit_key, st, env, verify_only)
        cmd = paper2.command(py, run_root, ds, unit_key, st, env, verify_only=verify_only)
        if cmd is not None:
            return cmd
    if stage_name == 'paper2' and P.META_UNIT_RE.match(unit_key):
        from experiments.papers.ledger import meta_learner_hold
        # The read-only reduced search check inspects every command before
        # c02 has supplied the evidence for choosing prediction tasks.
        why = paper2.meta_settings_hold(st) if verify_only else meta_learner_hold(st, ds)
        if why:
            raise ValueError(why)
        m = st.get('meta_learner') or {}
        fold = P.META_UNIT_RE.match(unit_key).group(1)
        candidates = list(m['candidate_models']) + list(m['net_sizes'])
        out = run_root / P.META_DIR
        return ([py, '-u', str(HERE / 'meta_learner_own_hybrids.py'), ds, '--fold', fold,
                 '--n-folds', str(st.get('n_outer_folds') or 5),
                 '--candidates', ','.join(candidates),
                 '--inner-folds', str(m['inner_folds']),
                 '--min-rows', str(m['min_rows']),
                 '--output', str(out)], env, out)
    if stage_name == P.PRETRAINING_STEP:
        m = P.PRETRAINING_UNIT_RE.match(unit_key)
        if m is None:
            raise ValueError(f'{unit_key!r} is not a unit of the '
                             f'{P.PRETRAINING_STEP} step')
        from experiments.papers.pretraining_files import ledger_settings
        # The objective comes from the unit's own name, not from the settings
        # file: there is one unit per outer fold per objective, so all four run.
        objective, fold = m.group(1), m.group(2)
        if objective not in P.PRETRAINING_OBJECTIVES:
            raise ValueError(f'{unit_key!r} names the objective {objective!r}, '
                             f'which is not one of {P.PRETRAINING_OBJECTIVES}')
        pt = ledger_settings(st.get('pretraining') or {}, objective)
        source = P.blueprint_search(st)
        if source in P.BLUEPRINT_SEARCHES:
            from experiments.papers.pretraining_searches import selected
            cache, _, inputs, _, _ = selected(run_root, st, ds, int(fold))
            data_dir = st['cache_dir']
            if st.get('worker_smoke'):
                data_dir = env['KIRBY_CACHE_DIR']
            env.update(KIRBY_CACHE_DIR=str(cache), KIRBY_DATA_DIR=data_dir,
                       KIRBY_PRETRAINING_SOURCE=source,
                       KIRBY_SEARCH_PRUNING=inputs['pruning'] or 'none')
        out = run_root / P.PRETRAINING_DIR
        return ([py, '-u', str(HERE / 'pretraining.py'), ds,
                 '--fold', fold,
                 '--n-folds', str(st.get('n_outer_folds') or 5),
                 '--objective', objective,
                 *pretraining_inputs.arguments(pt, objective),
                 '--fractions-hidden',
                 ','.join(str(f) for f in pt['fractions_hidden']),
                 '--hidden-sizes',
                 ','.join(str(h) for h in pt['hidden_sizes']),
                 '--output', str(out)], env, out)
    if stage_name in ('paper3', P.NOISE_REST_STEP):
        from experiments.papers import cliff_settings, similarity_settings
        options = st.get('paper3') or {}
        env['KIRBY_PAPER3'] = '1'
        env['PYTHONPATH'] = os.pathsep.join(filter(None, (
            str(REPO / 'src/noise_inject'), env.get('PYTHONPATH'))))
        if unit_key == 'cliff_aware_cleanup':
            env['KIRBY_NOISE_PROMOTE'] = unit_key
        if st.get('paper3_smoke'):
            env.update(KIRBY_PAPER3_SMOKE='1', KIRBY_NOISE_ONLY_FOLDS='0')
        if (unit_key.split('__', 1)[0] in cliff_settings.REQUIRED_SETTINGS
                and not unit_key.startswith('n44_variant_cleanups__')):
            env['KIRBY_CLIFF_SETTINGS'] = str(cliff_settings.path(options, ds))
        env.update(similarity_settings.environment(options, ds, unit_key))
        if unit_key.startswith(('n44_cutoff_sweep__', 'n44_variant_cleanups__')):
            from experiments.cliffs.required import n44_needs_definitions
            selected = P.cleanup_selections(ds, st).get(unit_key)
            if selected is None:
                raise ValueError('The requested cleanup settings changed. Use extend --all.')
            label, condition, digest, cut, spec = selected
            if label == 'cutoff_sweep':
                env['KIRBY_N44_CUTOFF_SWEEP'] = json.dumps(cut)
            else:
                env['KIRBY_N44_SECOND_RUN'] = str(options[label])
                if n44_needs_definitions(spec):
                    env['KIRBY_CLIFF_SETTINGS'] = str(cliff_settings.path(options, ds))
                    env['KIRBY_N44_REQUEST_ID'] = digest
            unit_key = 'n44__' + condition
        if unit_key.split('__', 1)[0] in P.PAPER3_FULL_GRID_NOISE:
            from experiments.noise.noise_identity import hybrid_roles
            env['KIRBY_NOISE_HYBRID_ROLES'] = json.dumps(hybrid_roles(ds, options))
        if unit_key in P.MOLECULEACE_CHECKS and st.get('paper3_smoke'):
            out = run_root / 'comparisons'
            env['MOLECULEACE_DATA'] = str(out / 'moleculeace_benchmark')
            env['KIRBY_MOLECULEACE_REPS'] = str(out / 'moleculeace_reps')
            if unit_key == 'build_moleculeace':
                # The builder also creates its default output directory on import.
                env['KIRBY_CACHE_DIR'] = str(out)
                return [py, '-u', str(HERE / 'check_moleculeace_files.py')], env, out
            return ([py, '-u', str(HERE.parent / 'cliffs' / (unit_key + '.py')),
                     '--output', str(out)], env, out)
        if unit_key in P.COMPARISONS:
            out = run_root / 'comparisons'
            if not verify_only:
                out.mkdir(exist_ok=True, parents=True)
            if unit_key in P.METRIC_UNITS:
                argv = [py, '-u', str(HERE.parent / 'cliffs/hybrid_metric_scores.py'),
                        '--datasets', ','.join(row['datasets']),
                        '--n-folds', str(options['metric_folds']),
                        '--repetitions', str(options['metric_repetitions']),
                        '--output-dir', str(out / unit_key)]
                if unit_key == P.METRICS:
                    argv.append('--scores-only')
                else:
                    argv += ['--recovery-from', str(out / P.METRICS / 'scores.jsonl')]
                if st.get('paper3_smoke'):
                    argv += ['--only-folds', '0']
            else:
                argv = [py, '-u', str(HERE.parent / (unit_key + '.py')),
                        '--output', str(out / (unit_key + '.json'))]
                if unit_key == 'opig_moleculeace_cliff_check':
                    env['KIRBY_CACHE_DIR'] = str(out)
                    directory = out / 'moleculeace_benchmark'
                    if not st.get('paper3_smoke'):
                        from experiments.papers.moleculeace_check import verify_private
                        if not verify_only:
                            verify_private(directory, st.get('moleculeace_check'))
                        argv.append('--no-fetch')
                    argv += ['--data-dir', str(directory)]
            return argv, env, out
        if unit_key == 's09':
            out = run_root / 'similarity'
            return ([py, '-u', str(HERE.parent / 'similarity/s09_cross_dataset_summary.py'),
                     '--datasets', ds, '--results-dir', str(out), '--output', str(out)], env, out)
    if stage_name in P.EXPERIMENT_STEPS:
        exp = unit_key.split('__', 1)[0]
        cond = unit_key.split('__', 1)[1] if '__' in unit_key else None
        category = P.unit_category(unit_key)
        out = run_root / (P.CATEGORY_DIR['noise_rest'] if stage_name == P.NOISE_REST_STEP
                          else P.CATEGORY_DIR[category])
        argv = [py, '-u', str(TESTS / 'experiments' / 'run_dataset.py'),
                category, ds, '--experiments', exp, '--output', str(out)]
        if cond:
            argv += ['--noise-condition', cond]
        if stage_name == 'paper3' and exp in P.PAPER3_FULL_GRID_NOISE:
            # Her decided grid, not the one-fold screen: every fold and the
            # decided levels (plan.PAPER3_FULL_GRID_NOISE). Promoted by its own
            # name only, so nothing else this unit starts is promoted.
            env['KIRBY_NOISE_PROMOTE'] = exp
            # The noise-grid pause: fold 0 here, the other folds in
            # paper3_noise_rest once she opens it (plan.NOISE_REST_STEP).
            env['KIRBY_NOISE_ONLY_FOLDS'] = ','.join(str(f) for f in P.NOISE_FIRST_FOLDS)
            if 'KIRBY_N44_CUTOFF_SWEEP' in env:
                env['KIRBY_NOISE_ONLY_FOLDS'] = str(options['cutoff_sweep']['fold'])
        if stage_name == P.NOISE_REST_STEP:
            env['KIRBY_NOISE_PROMOTE'] = exp
            env['KIRBY_NOISE_ONLY_FOLDS'] = ','.join(
                str(f) for f in P.noise_rest_folds(st.get('n_outer_folds') or 5))
        return argv, env, out
    raise ValueError(f'no command for step {stage_name!r} yet')


def prepared_command(row_name, row, stage_name, unit_key, run_root, *, verify_only=False,
                     n43_checks=None, job_end=None):
    """Validate the actual clean scores outside the claim lock, before launch."""
    argv, env, directory = command_for(row_name, row, stage_name, unit_key, run_root,
                                       verify_only=verify_only)
    if (stage_name == 'paper3' and unit_key in P.MOLECULEACE_CHECKS
            and unit_key != 'build_moleculeace' and env.get('KIRBY_PAPER3_SMOKE') == '1'):
        from experiments.papers.check_moleculeace_files import verify_build
        verify_build(directory)
    if stage_name == P.PRETRAINING_STEP:
        from experiments.papers.pretraining_ready import inspect_fold
        fold = int(P.PRETRAINING_UNIT_RE.fullmatch(unit_key)[2])
        settings = read_settings(run_root)
        from experiments.papers.pretraining_smoke import verify_inputs
        verify_inputs(settings, run_root, row_name)
        if P.blueprint_search(settings) == P.REPS_EXCLUDED_SEARCH:
            inspect_fold(settings, row_name, fold)
    if (env.get('KIRBY_PAPERS_CLEAN_READ') and not env.get(additional_search.REDUCED)
            and not env.get(additional_search.EXTRA) and (row['kind'] == 'dataset' or row.get('datasets'))):
        current = PapersLedger(run_root)
        current.load()
        settings = current.settings()
        from experiments.papers import paper2_inputs
        if stage_name == 'paper2' and paper2_inputs.original_only(settings, row['dataset'], unit_key):
            why = current.original_search_hold(settings, row)
            if why:
                raise ValueError(why)
        elif independent_of_search(settings, row, stage_name, unit_key):
            from experiments.papers.representation_cache import check_complete
            check_complete(settings['cache_dir'], row['dataset'], search_cache(settings, 'pruned'))
        else:
            why = current.reduction_hold(reduction_request(settings, row))
            if why:
                raise ValueError(why)
    if unit_key == P.RECOVERY and not env.get(additional_search.REDUCED):
        raise ValueError('Cleanup recovery needs the reduced searches for the comparison')
    for mode in (additional_search.REDUCED, additional_search.EXTRA):
        if not env.get(mode):
            continue
        from experiments.reduction_record import reduced_record
        request = json.loads(env[mode])
        ledger = PapersLedger(run_root)
        ledger.load()
        why = ledger.reduction_hold(request)
        if why:
            raise ValueError(why)
        from experiments.papers import n43_search
        if n43_search.required(row_name, stage_name, unit_key):
            record = reduced_record(row_name, request, verify_only=True)
            n43_search.check(row_name, record)
            if n43_checks is not None and n43_checks.get(row_name) != (record['id'], None):
                raise ValueError(f'Changed Reduced lists for the N43 DNN search on {row_name}')
            # Bind the second read (which can publish the lists) to this exact check.
            request['records'] = {row_name: record['id']}
        request['records'] = {ds: reduced_record(ds, request, verify_only=verify_only)['id']
                              for ds in request['datasets']}
        env[mode] = json.dumps(request)
        if unit_key == P.RECOVERY and mode == additional_search.REDUCED and not verify_only:
            why = ledger.recovery_wait()
            if why:
                raise ValueError(why)
            path = P.result_file(run_root, 'paper3', f'cross:{P.METRICS}', P.METRICS)
            ledger.read_result(path, f'cross:{P.METRICS}', 'paper3', P.METRICS)
    if job_end is not None and not verify_only:
        env = runner.papers_save_deadline(env, job_end())
    return argv, env, directory


def ready_for_worker(current, name, requested):
    """Check the chosen task outside the lock before starting the first attempt."""
    if requested in (None, 'paper3', P.NOISE_REST_STEP):
        from experiments.papers import n43_search
        reason = n43_search.prepare(current, current.row(name))
        if reason:
            print(f'Waiting | {reason}', flush=True)
    if (not current.worker_device or os.environ.get('KIRBY_VIEW_REQUEST')
            or requested not in (None, 'reps')):
        return True
    row = current.row(name)
    build = current.stage_of(row, 'reps')
    if row['kind'] != 'dataset' or not build or build['status'] not in ('pending', 'running'):
        return True
    from experiments.papers.resources import check_view_dependencies
    try:
        check_view_dependencies(current.root, current.settings(), name)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        current.worker_failures.add((name, 'reps', 'reps'))
        print(f'{name} | view check failed before starting an attempt | {exc}', flush=True)
        return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default=None)
    ap.add_argument('--dataset', default=None)
    ap.add_argument('--stage', default=None, choices=P.STEPS + (P.model_sweep.STEP, P.LEGACY_FULL_STEP),
                    help='reps, search_pruned, search_fast, full_check, reduced_check, '
                         'pretraining_searches, search_reps_excluded, paper2, pretraining, '
                         'paper3 or paper3_noise_rest')
    ap.add_argument('--unit', default=None, help='only this unit, preserving earlier attempts')
    ap.add_argument('--interactive-distances', choices=('preview', 'start'),
                    help='Only a fresh, open C04 or S01 calculation on ARC. Start at most one.')
    ap.add_argument('--max-units', type=int, default=None)
    ap.add_argument('--sleep', type=float, default=0)
    ap.add_argument('--mem-gb', type=float, default=None)
    ap.add_argument('--no-sync', action='store_true')
    ap.add_argument('--require-paper3-smoke', action='store_true',
                    help='verify the isolated Paper 3 fold 0 plan again on allocation')
    ap.add_argument('--expected-smoke-retry', help=argparse.SUPPRESS)
    ap.add_argument('--unit-timeout', type=float, default=None)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if a.max_units is not None and a.max_units <= 0:
        ap.error('--max-units must be positive')
    if a.unit_timeout is not None and a.unit_timeout <= 0:
        ap.error('--unit-timeout must be positive')
    exp_worker._DONE[0] = 0

    root = resolve_run(a.run)
    if root is None:
        sys.exit('no papers run: pass --run, set KIRBY_PAPERS_RUN, or run ledger.py init')
    if a.interactive_distances:
        from functools import partial
        import subprocess
        from experiments.papers import session_distances
        try:
            return session_distances.run(a, root, partial(_work, ap=ap))
        except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            ap.error(f'Check the interactive distance calculation. {exc}')
    L = PapersLedger(root)
    L.unit_timeout = a.unit_timeout
    if a.expected_smoke_retry is not None:
        import math
        import re
        from experiments.papers import smoke_retry
        search = (a.stage in P.ACTIVE_SEARCH_STEPS
                  and (main_augmentation.UNIT_RE if a.stage == 'search_pruned' else
                       P.SEARCH_UNIT_RE).fullmatch(a.unit or ''))
        early = (os.environ.get('SLURM_CLUSTER_NAME') == 'arc'
                 and os.environ.get('SLURM_JOB_PARTITION') == 'interactive'
                 and smoke_retry.early_check(a.dataset, a.stage, a.unit))
        if (not os.environ.get('SLURM_JOB_ID') or not a.run or not a.dataset
                or not (search or early)
                or a.max_units != 1 or not a.no_sync or a.dry_run or a.require_paper3_smoke
                or not a.unit_timeout or not math.isfinite(a.unit_timeout)
                or not re.fullmatch('[0-9a-f]{64}', a.expected_smoke_retry)):
            ap.error('Expected one timed calculation in an isolated Slurm worker check')
        L.smoke_retry_id = a.expected_smoke_retry
    return _work(a, root, L, ap)


def _memory_gb(args):
    if args.mem_gb is not None:
        return args.mem_gb
    memory = L_mod.this_mem_gb()
    if (memory is None and not args.dry_run and os.environ.get('SLURM_JOB_ID')
            and os.environ.get('SLURM_CLUSTER_NAME') == 'arc'
            and os.environ.get('SLURM_JOB_PARTITION') == 'interactive'):
        from experiments.papers.arc_allocation import interactive_memory_mb
        try:
            memory = interactive_memory_mb(os.environ['SLURM_JOB_ID']) / 1024
        except ValueError as exc:
            sys.exit(f'{exc}. No work claimed.')
        # A fit reads the same limit as the worker, even if the shell supplied an old one.
        os.environ['KIRBY_JOB_MEMORY_GB'] = str(memory)
    return memory


def _work(a, root, L, ap):
    if not a.dry_run:
        from experiments.papers.resources import start_worker, view_claim_window
        try:
            start_worker(L, os.environ)
        except (ValueError, ImportError, RuntimeError) as exc:
            sys.exit(f'Cannot use this allocation. {exc}. No work claimed.')
        if L.worker_device == 'gpu':
            if a.stage == P.model_sweep.STEP:
                from experiments.papers import sweep_resources
                try:
                    sweep_resources.allow_worker(L.settings(), a.dataset, a.unit, a.max_units)
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    sys.exit(f'Cannot check this initial fit. {exc}. No work claimed.')
            elif a.stage and a.stage != 'reps':
                sys.exit('A Papers GPU worker can only build missing neural views or check one CUDA fit.')
            else:
                a.stage = 'reps'
            a.no_sync = True
    if a.dataset or a.unit:
        L.load()
        rows = [L.row(a.dataset)] if a.dataset else L.state['rows'].values()
        matches = {s['name'] for row in rows for s in row['stages']
                   if (not a.stage or s['name'] == a.stage)
                   and (not a.unit or a.unit in s['units'])}
        if a.unit and not matches:
            ap.error(f'no planned unit {a.unit} for the requested prediction task and step')
        if a.unit and len(matches) > 1:
            ap.error(f'{a.unit} occurs in several steps. Supply --stage from {sorted(matches)}')
        if a.unit:
            a.stage = next(iter(matches))
    job = L_mod.this_job()
    host = socket.gethostname()
    mem_gb = _memory_gb(a)
    print(f"papers worker {job} on {host}  run {root}  mem {mem_gb or 'unknown'} GB  "
          f"{'dataset ' + a.dataset if a.dataset else 'next dataset with work'}", flush=True)

    if a.dry_run:
        L.load()
        rows = L.state['rows']
        names = [a.dataset] if a.dataset else sorted(rows, key=lambda k: (rows[k]['priority'], k))
        for name in names:
            r = L.row(name)
            if a.stage in (None, 'paper3', P.NOISE_REST_STEP):
                from experiments.papers import n43_search
                why = n43_search.prepare(L, r)
                if why:
                    print(f'Waiting | {why}')
            s, units = L.work_stage(r, mem_gb, a.stage, a.unit)
            if s is None:
                print(f'{name:28s} complete')
                continue
            why = L.hold_reason(r, s)
            if not why and not units:
                # The step itself is not held, but every unit of it is: the
                # pretraining units while the molecule list has no value, the
                # meta-learner units while the dataset list is empty, the
                # activity-cliff units while their own settings file is unset.
                # Without this the line reads '0 runnable' and says nothing.
                held = {L.unit_hold_reason(r, s, k) for k, u in s['units'].items()
                        if u['status'] not in ('ok', 'skipped')}
                held.discard(None)
                why = '; '.join(sorted(held)) or None
            print(f"{name:28s} step {s['name']:7s} {len(units):3d} runnable"
                  f"{': ' + ', '.join(units[:4]) if units else ''}"
                  f"{'  (held: ' + why + ')' if why and not units else ''}")
            for k in units[:2]:
                argv_, _, _ = prepared_command(name, r, s['name'], k, root, verify_only=True)
                print(f"    {k}: {' '.join(argv_)}")
        return

    if not _array_launch(root, job):
        return 1
    if a.sleep:
        print(f'sleeping {a.sleep:.0f}s before the first claim', flush=True)
        time.sleep(a.sleep)

    if a.require_paper3_smoke:
        from experiments.papers.ledger import check_paper3_smoke
        check_paper3_smoke(root)
        a.no_sync = True

    from functools import partial
    wa = argparse.Namespace(dataset=a.dataset, stage=a.stage, experiment=a.unit,
                            command_builder=partial(prepared_command, n43_checks=L.n43_checks,
                                                    job_end=L.job_end_time),
                            result_verifier=verify_search,
                            failed_units=L.worker_failures,
                            max_units=a.max_units, one_stage=False, unit_timeout=a.unit_timeout)
    n_rows = 0
    retry_views = False
    while True:
        found = {}
        L.load()
        if not a.no_sync:
            found = L.scan_disk()
        with view_claim_window(L, a.stage, retry=retry_views) as views_busy:
            listed = L_mod.refresh_live_jobs(force=True)
            L.check_ended_workers(listed)
            if not a.stage or a.stage == P.PRETRAINING_STEP:
                from experiments.papers.pretraining_ready import prepare
                prepare(L, dataset=a.dataset)
            known_wall = L.set_remaining_wall(exp_worker.remaining_wall_s())
            if not known_wall and ('SLURM_ARRAY_JOB_ID' in os.environ or 'SLURM_ARRAY_TASK_ID' in os.environ):
                print('Cannot verify remaining time for this array job. No new claim.', flush=True)
                break
            with exp_worker.locked_patiently(L):
                if found:
                    L.apply_scan(found)
                paper3_open = L.settings()['open'].get('paper3')
                row_name = L.claim(job, host, a.dataset, mem_gb, a.stage, a.unit)
        if row_name is None:
            if views_busy and not retry_views:
                # No claim or ledger lock while waiting. Refresh Slurm and
                # the remaining allocation before checking work again.
                retry_views = True
                print('Waiting for the named view submission before checking again.', flush=True)
                continue
            print('no dataset with runnable work for this job (the rest is held or done); done', flush=True)
            break
        retry_views = False
        n_rows += 1
        print(f'=== took {row_name}', flush=True)
        # A generic worker may hold this task for hours. If Paper 3 opens
        # during the unit, give the representative tasks the very next
        # claim. work_stage has refreshed the settings under the ledger lock.
        wa.return_to_queue = None
        wa.max_units = a.max_units
        if not a.dataset:
            if paper3_open:
                wa.max_units = exp_worker._DONE[0] + 1
            else:
                wa.return_to_queue = lambda: L.settings(reload=False)['open'].get('paper3')
        try:
            if ready_for_worker(L, row_name, a.stage):
                exp_worker.work_row(L, row_name, job, host, mem_gb, wa)
        finally:
            with exp_worker.locked_patiently(L):
                L.release(row_name, job)
        if a.dataset or (a.max_units and exp_worker._DONE[0] >= a.max_units):
            break
    print(f'papers worker {job} finished: {n_rows} dataset(s), {exp_worker._DONE[0]} unit(s)', flush=True)
    return int(bool(wa.failed_units))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        os._exit(0)
