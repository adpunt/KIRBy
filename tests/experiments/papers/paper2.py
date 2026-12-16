"""Paper 2 comparisons with one result per prediction task."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCAFFOLD = 'opig_scaffold_hybrid'
CENSUS = 'opig_shared_vectors_census'
REMEDY = 'opig_shared_vectors_remedy'
SCRIPTS = (SCAFFOLD, CENSUS, REMEDY)
CHEMBL = ('chembl_qsar_d2', 'chembl_qsar_fxa', 'chembl_qsar_mpro')
TZ = ('tz_her2_binary', 'tz_her2_multiclass')


def task_metrics(dataset, labels, predictions, metric_fn, mutations):
    import numpy as np
    if dataset in CHEMBL:
        return {'mae': float(np.mean(np.abs(np.asarray(labels) - predictions)))}
    if dataset not in TZ:
        return {}
    scores = {}
    for count in np.unique(mutations):
        mask = mutations == count
        y, pred = labels[mask], np.asarray(predictions)[mask]
        item = {'n_samples': int(mask.sum()), 'heldout_score': None}
        try:
            score = float(metric_fn(y, pred))
            if np.isfinite(score):
                item['heldout_score'] = score
            else:
                item['reason'] = 'metric undefined'
        except ValueError as exc:
            item['reason'] = str(exc)
        scores[str(int(count))] = item
    return {'by_mutation_count': scores}


def defaults():
    return {'c16_sweeps': {}, 'c21_admission': {}, 'census_tasks': None, 'meta_learners': None}


def scripts_for(ds, domain):
    if ds in ('flab_expression_koenig', 'flab_binding_koenig',
              'flab_expression_adams', 'flab_binding_adams'):
        yield SCAFFOLD
    if domain in ('molecular', 'antibody'):
        yield CENSUS
    if ds in ('herg_ki', 'caco2', 'logd'):
        yield REMEDY


def result_file(root, ds, key):
    name = f'{key}_{ds}' if key == SCAFFOLD else key
    return Path(root) / 'comparisons' / key / ds / (name + '.json')


def hold(settings, row, stage, key):
    ds = row['dataset']
    options = settings.get('paper2') or {}
    if key == CENSUS and ds not in (options.get('census_tasks') or []):
        return 'waiting for the list of unfinished census prediction tasks'
    if key == SCAFFOLD and ds == 'flab_binding_koenig':
        if stage['units'].get('c02', {}).get('status') != 'ok':
            return 'waiting for Koenig binding c02'
    if key == 'c04' and row.get('task_type') == 'classification':
        return 'Paper 2 lists c04 for regression only'
    if key == 'c16':
        from experiments.decided_grid import decided_models
        sweeps = options.get('c16_sweeps') or {}
        for model in decided_models(ds):
            if model in ('lightgbm', 'xgboost', 'gp', 'dnn') and not sweeps.get(model):
                return f'waiting for paper2.c16_sweeps.{model}'
    if key == 'c21':
        methods = (options.get('c21_admission') or {}).get(ds)
        if not methods or set(methods).difference({'capped', 'uncapped', 'all'}):
            return f'waiting for paper2.c21_admission.{ds}'
    if key.startswith('meta_f') and ds in ((settings.get('meta_learner') or {}).get('datasets') or []):
        if ds in ('flab_binding_adams', 'flab_expression_adams'):
            return 'Adams has 4 training groups for 5 inner folds'
        if not options.get('meta_learners'):
            return 'waiting for paper2.meta_learners'
        if row.get('n_samples') is not None and int(row['n_samples']) < 500:
            return 'fewer than 500 samples'
    return None


def command(py, root, ds, key, settings, env):
    """Set the experiment options in the worker environment before dispatch."""
    options = settings.get('paper2') or {}
    env['KIRBY_PAPER2_TASK'] = ds
    if key.startswith('meta_f'):
        env['KIRBY_PAPER2_META_LEARNERS'] = json.dumps(options.get('meta_learners'))
    if key == 'c16':
        env['KIRBY_C16_SWEEPS'] = json.dumps(options.get('c16_sweeps') or {})
    if key == 'c21':
        methods = (options.get('c21_admission') or {}).get(ds)
        if not methods:
            raise ValueError(f'No c21 admission methods for {ds}')
        env['KIRBY_C21_STRATEGIES'] = ','.join(methods)
    if key == 's03':
        folder = Path(root) / 'similarity'
        return ([py, '-u', str(HERE.parent / 'run_dataset.py'), 'similarity', ds,
                 '--experiments', key, '--output', str(folder), '--force-rerun'], env, folder)
    if key not in SCRIPTS:
        return None
    folder = result_file(root, ds, key).parent
    cmd = [py, '-u', str(HERE.parent / (key + '.py')), '--datasets', ds,
           '--output-dir', str(folder)]
    if key == REMEDY:
        cmd.extend(['--compare', 'A', 'C'])
    return cmd, env, folder


def check_folds(records, count):
    if [r.get('fold') for r in records] != list(range(count)):
        raise ValueError(f'Expected {count} distinct outer folds in order')


def validate(data, ds, key, settings):
    count = settings.get('n_outer_folds') or 5
    if data.get('result_status') not in (None, 'skipped', 'ok'):
        raise ValueError(f'Incomplete {key} result for {ds}')
    if key in SCRIPTS and (data.get('prediction_task') != ds or data.get('result_status') != 'ok'):
        raise ValueError(f'Expected a complete {key} comparison for {ds}')
    if key in (CENSUS, REMEDY):
        tasks = data.get('per_dataset') or []
        if len(tasks) != 1 or tasks[0].get('dataset') != ds or tasks[0].get('error'):
            raise ValueError(f'Missing {ds} comparison')
        if key == CENSUS:
            if not data.get('per_representation') or data.get('hybrid_search_failures'):
                raise ValueError('Incomplete shared vector census')
        else:
            records = data.get('per_fold') or []
            groups = {r['arm'] for r in records}
            if groups != {'C1', 'C2'} or any(r.get('dataset') != ds or r.get('search_failures') for r in records):
                raise ValueError(f'Incomplete partner comparisons for {ds}')
            for group in groups:
                check_folds([r for r in records if r['arm'] == group], count)
        return
    task = data.get('dataset') or (data.get('input_fingerprint') or {}).get('dataset')
    if (task or data.get('prediction_task')) != ds or data.get('prediction_task', ds) != ds:
        raise ValueError(f'Expected prediction task {ds}')
    if key.startswith('meta_f'):
        if key != f"meta_f{data.get('fold')}":
            raise ValueError(f'Expected {key}')
        if data.get('result_status') == 'skipped':
            return
        chosen = data.get('top_models') or []
        cfg = settings['meta_learner']
        expected = cfg['candidate_models'] + cfg['net_sizes']
        learners = (settings.get('paper2') or {}).get('meta_learners')
        if not learners or data.get('learners_requested') != learners:
            raise ValueError('Missing or different meta-learner settings')
        if (len(set(chosen)) != 5 or len(chosen) != 5 or data.get('candidates') != expected
                or set(data.get('candidate_searches', {})) != set(expected)
                or data.get('n_outer_folds') != count or data.get('inner_folds') != 5
                or not data.get('comparison', {}).get('meta_learner_that_counts')):
            raise ValueError('Incomplete meta-learner comparison')
    if data.get('skipped') or data.get('result_status') == 'skipped':
        return
    if key == 'c01':
        info = data['_meta']
        if not info['models_fitted'] or not info['representations']:
            raise ValueError('Missing c01 models or views')
        for view in info['representations']:
            for model in info['models_fitted']:
                check_folds(data[view]['baselines'][model]['per_fold'], count)
    if key == 'c23':
        if not data.get('per_fold') or data.get('arms_failed'):
            raise ValueError('Missing internal evaluator scores')
        groups = {}
        for item in data['per_fold']:
            groups.setdefault((item['model'], item['condition']), []).append(item)
        for group in groups.values():
            check_folds(group, count)
    if key == 'c21':
        if (not data.get('admission_methods_run') or data.get('augmentation_skipped_reason')
                or not data.get('summary', {}).get('n_tests') or data.get('n_folds') != count):
            raise ValueError(f'No c21 augmentation for {ds}')
        if 'paper2' in settings and data['admission_methods_run'] != settings['paper2']['c21_admission'][ds]:
            raise ValueError(f'Wrong c21 admission methods for {ds}')
        for item in data.get('rep_results', []) + data.get('hybrid_results', []):
            check_folds(item['per_fold'], count)
    if key in (SCAFFOLD, 'c02', 'c04', 'c06', 'c08', 'c09', 'c11', 'c16', 'c17',
               'c18', 'c19', 'c22', 'c24', 'c33', 's03'):
        records = data.get('folds' if key == 's03' else 'per_fold') or []
        check_folds(records, count)
        if key == 's03' and data.get('format') != 's03_held_out_2026_12_16':
            raise ValueError('Expected held-out s03')
        if key == 'c04':
            if not data.get('paper2_joined_views') or not data.get('methods'):
                raise ValueError('Expected c04 on joined views')
            for method in data['importance_methods']:
                sim = data['methods'][method]['similarity']
                shuffled = sim['shuffled_dataset_metric_per_shuffle_per_fold']
                if len(shuffled) != 3 or any(len(scores) != count for scores in shuffled):
                    raise ValueError('Expected 3 weight permutations per fold')
        if key == 'c16' and 'paper2' in settings:
            for model in data['decided_models']:
                if model in ('lightgbm', 'gp', 'dnn', 'xgboost'):
                    if data['paper2_sweeps'][model] != settings['paper2']['c16_sweeps'][model]:
                        raise ValueError(f'Wrong c16 sweep for {model}')
        if key == 'c16' and ('paper2_sweeps' not in data or data['budgets'] != sorted(set(data['searched_budgets']))):
            raise ValueError('Expected the searched budgets for c16')
        if key == SCAFFOLD and any(r.get('dataset') != ds or r.get('search_failures')
                                   or not r.get('models') for r in records):
            raise ValueError('Incomplete scaffold comparison')
        if key == 'c02':
            if not data.get('models') or data.get('models_dropped'):
                raise ValueError('Missing c02 models')
            for fold in records:
                for model in data['models']:
                    scores = fold['standard_selection'][model]
                    for group in ('base', 'hybrids'):
                        item = scores[group][0]
                        if not math.isfinite(item['heldout_score']):
                            raise ValueError(f'Missing held-out score for {model}')
                        if ds in CHEMBL and not math.isfinite(item['mae']):
                            raise ValueError('Missing ChEMBL MAE')
                        if ds in TZ and not item.get('by_mutation_count'):
                            raise ValueError('Missing trastuzumab mutation counts')
