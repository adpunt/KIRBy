#!/usr/bin/env python3
"""One table for the meta-learner over models with their own hybrids.

    python tests/experiments/papers/meta_learner_summary.py [--run RUN]

One line per dataset and outer fold, test score in the dataset's own metric. c11
uses the same outer folds and seed. Its columns are ensemble_s1_auto per recorded
model and ensemble_s2_auto. The c11_status column identifies pending comparisons.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


DNN_MODELS = frozenset(('dnn', 'dnn_small', 'dnn_wide'))
DNN_META_LEARNERS = frozenset(('net_8', 'net_16_8'))
GROUPED_EARLY_STOPPING = 'dnn_training_groups_v1'


def early_stopping_identity(data):
    """Only fitted DNNs need new predictions. A candidate search alone is unchanged."""
    comparison = data.get('comparison') or {}
    models = set(data.get('top_models') or data.get('models') or ())
    learners = set(data.get('meta_learners') or data.get('learners_requested') or ())
    # Earlier summaries can name a winner without listing every fit.
    models.add((comparison.get('best_model_hybrid') or {}).get('model'))
    learners.add((comparison.get('meta_learner_that_counts') or {}).get('name'))
    models = sorted(DNN_MODELS.intersection(models))
    learners = sorted(DNN_META_LEARNERS.intersection(learners))
    pair = (comparison.get('best_model_base_pair') or {}).get('model')
    if pair not in DNN_MODELS:
        pair = None
    if not (models or learners or pair):
        return None
    groups_hash = (data.get('input_fingerprint') or {}).get('groups_hash')
    if type(groups_hash) is not int:
        raise ValueError('Missing sample groups for DNN early stopping')
    return dict(method=GROUPED_EARLY_STOPPING, fold=data['fold'], groups_hash=groups_hash,
                models=models, meta_learners=learners, best_model_base_pair=pair)


def verify_early_stopping(data):
    if data.get('early_stopping') != early_stopping_identity(data):
        raise ValueError('Missing or different training groups for DNN early stopping')


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def best_condition(scores, methods, lower):
    """Use the same training score and label tie break as fold_standard_selection."""
    if not isinstance(scores, dict) or set(scores) != set(methods):
        raise ValueError('Incomplete candidate augmentation comparisons')
    for method, item in scores.items():
        if (not isinstance(item, dict) or not _finite(item.get('score'))
                or type(item.get('budget')) is not int or item['budget'] <= 0
                or not isinstance(item.get('label'), str) or not item['label']
                or (method != 'none' and not item['label'].endswith('/' + method))
                or (method == 'none' and item['label'].endswith(('/capped', '/uncapped')))):
            raise ValueError(f'Invalid {method} candidate training result')
    from experiments.papers.selected_features import hybrid_order
    return min(methods, key=lambda m: hybrid_order(scores[m]['score'], lower, scores[m]))


def verify_augmentation(data, lower):
    """Check all candidate searches and the features used by the five fitted models."""
    from experiments.papers import main_augmentation, selected_features, training_views

    task = data['dataset']
    methods = selected_features.conditions(task)
    fp = data.get('input_fingerprint') or {}
    searches = data['candidate_searches']
    # A saved fold identifies its inputs even before augmentation was introduced.
    if any(k in data for k in ('input_fingerprint', 'result_schema', 'cache_namespace',
                               'n_train', 'early_stopping')):
        verify_early_stopping(data)
    if fp.get(selected_features.FIELD, []) != list(methods[1:]):
        raise ValueError('Different meta-learner augmentation conditions')
    try:
        widths = dict(fp.get('reps', []))
    except (ValueError, TypeError) as exc:
        raise ValueError('Invalid meta-learner view widths') from exc
    training_views.check(data, widths, f'{task} meta-learner')
    if (data.get('training_view_widths', {}) !=
            {k: widths[k] for k in widths.keys() & training_views.RULES.keys()}):
        raise ValueError('Different meta-learner training view widths')
    donors = data.get('augmentation_inputs')
    if len(methods) == 1:
        if 'augmentation_inputs' in data:
            raise ValueError('Unexpected meta-learner augmentation features')
        if all('conditions' not in s and s.get('aug_condition', 'none') == 'none'
               for s in searches.values()):
            return  # Original comparisons saved before augmentation was added.
    else:
        if not isinstance(donors, dict) or 'method' in donors:
            raise ValueError('Missing meta-learner augmentation inputs')
        main_augmentation.check_inputs({'augmentation': dict(donors, method=methods[1])},
                                       task, methods[1])
    if not widths or any(type(v) is not int or v <= 0 for v in widths.values()):
        raise ValueError('Missing meta-learner view widths')
    for model, item in searches.items():
        scores = item.get('conditions')
        winner = best_condition(scores, methods, lower)
        best = scores[winner]
        if (item.get('aug_condition') != winner or item.get('recipe') != best['label']
                or item.get('score') != best['score']):
            raise ValueError(f'{model} differs from the best training hybrid')
        if model not in data['models']:
            continue
        fitted = data['models'][model]
        if (fitted.get('aug_condition') != winner or fitted.get('label') != best['label']
                or fitted.get('train_rows_score_from_search') != best['score']
                or not isinstance(fitted.get('features_by_rep'), dict)
                or (winner != 'none' and fitted.get('augmentation_widths') != donors['widths'])):
            raise ValueError(f'{model} fitted features differ from the selected hybrid')
        selected_features.check_counts(fitted, widths, winner, best['budget'],
                                       fitted.get('n_features'), where=f'{task} {model}')


def verify_base_pair(searches, pair, lower):
    """Check the best base view over every model, including models outside the five."""
    if not searches or type(lower) is not bool:
        raise ValueError('Missing base view searches or metric direction')
    ranked = []
    for model, entry in searches.items():
        rep, score = entry.get('base_rep'), entry.get('base_score')
        if not isinstance(rep, str) or not rep.strip() or not _finite(score):
            raise ValueError(f'Missing base view or training score for {model}')
        ranked.append((score if lower else -score, model, rep))
    _, model, rep = min(ranked)
    if (pair.get('model') != model or pair.get('representation') != rep
            or not _finite(pair.get('train_folds_score'))
            or pair['train_folds_score'] != searches[model]['base_score']):
        raise ValueError('Best model and base view disagree with the training scores')


def _same_fold(meta, data, fold):
    """Both writers use the same grouped splitter, sample order and seed."""
    row = data['per_fold'][fold]
    namespace = f"ocv{meta.get('n_outer_folds')}f{fold}s{meta.get('seed')}"
    if (meta.get('fold') != fold or meta.get('dataset') != data.get('dataset')
            or meta.get('cache_namespace') != namespace):
        raise ValueError(f'Inconsistent c11 task, fold or seed on fold {fold}')
    for source, keys in (
            (data, {'metric_name': 'metric', 'lower_is_better': 'lower_is_better',
                    'n_outer_folds': 'n_outer_folds'}),
            (row, {'n_train': 'n_train', 'n_val': 'n_heldout', 'metric': 'metric',
                   'lower_is_better': 'lower_is_better', 'cache_namespace': 'cache_namespace'})):
        for key, expected in keys.items():
            if meta.get(expected) is None or source.get(key) != meta[expected]:
                raise ValueError(f'Inconsistent c11 {key} on fold {fold}')
    left, right = meta.get('input_fingerprint') or {}, data.get('input_fingerprint') or {}
    from experiments.papers.selected_features import FIELD
    if left.get(FIELD) != right.get(FIELD):
        raise ValueError(f'Different augmentation conditions for c11 on fold {fold}')
    for key in ('labels_hash', 'groups_hash', 'n_samples', 'n_splits'):
        if left.get(key) is None or left[key] != right.get(key):
            raise ValueError(f'Inconsistent c11 {key} on fold {fold}')
    if (left['n_samples'] != meta['n_train'] + meta['n_heldout']
            or left['n_splits'] != meta['n_outer_folds']):
        raise ValueError(f'Inconsistent sample or fold counts for c11 on fold {fold}')
    if 'reduced_search_id' in data and data['reduced_search_id'] != meta.get('reduced_search_id'):
        raise ValueError(f'Different reduced searches for c11 on fold {fold}')


def c11_fold_scores(run_root, dataset, fold, *, meta=None, settings=None):
    """{column name: score on this fold} from c11's result file."""
    files = sorted((Path(run_root) / 'complexity').glob(f'c11_*/{dataset}.json'))
    if not files:
        if settings is not None:
            raise ValueError(f'Missing c11 result for {dataset}')
        return {}
    out = {}
    if len(files) != 1:
        raise ValueError(f'Ambiguous c11 files for {dataset}')
    data = json.loads(files[0].read_text())
    if (data.get('dataset', dataset) != dataset or data.get('prediction_task', dataset) != dataset
            or data.get('result_status', 'ok') != 'ok' or data.get('skipped')):
        raise ValueError(f'Expected c11 results for {dataset}')
    if settings is not None:
        from experiments.papers import paper2
        paper2.validate(data, dataset, 'c11', settings)
    records = data.get('per_fold') or []
    if (type(fold) is not int or fold < 0
            or records and (fold >= len(records) or records[fold].get('fold') != fold)):
        raise ValueError(f'Expected fold {fold} for {dataset}')
    if meta is not None and (settings is not None or 'candidate_searches' in meta):
        if not records or data.get('dataset') != dataset:
            raise ValueError(f'Missing c11 task or fold for {dataset}')
        _same_fold(meta, data, fold)
    for r in data.get('results') or []:
        if r.get('method') == 'ensemble_s1_auto':
            name = f"ensemble_{r.get('model')}"
        elif r.get('method') == 'ensemble_s2_auto':
            name = 'ensemble_best_model_per_representation'
        else:
            continue
        scores = r.get('fold_scores') or []
        if name in out or fold >= len(scores) or not _finite(scores[fold]):
            raise ValueError(f'Expected one c11 score for {name} on {dataset} fold {fold}')
        out[name] = scores[fold]
    if not out:
        raise ValueError(f'Missing c11 scores for {dataset} fold {fold}')
    return out


def table(run_root):
    """[row dict] for every finished unit, one per dataset and outer fold."""
    root = Path(run_root)
    settings = None
    if (root / 'ledger.json').exists() or (root / 'RUN_SETTINGS.json').exists():
        from experiments.papers import paper2, plan
        settings = json.loads((root / 'RUN_SETTINGS.json').read_text())
        state = json.loads((root / 'ledger.json').read_text())
        units = {ds: stage['units'] for ds in plan.PAPER2_DATASETS
                 for stage in state['rows'].get(ds, {}).get('stages', [])
                 if stage['name'] == 'paper2'}
        paths = {plan.result_file(root, 'paper2', ds, key): (ds, key)
                 for ds, tasks in units.items() for key, unit in tasks.items()
                 if plan.META_UNIT_RE.fullmatch(key) and unit['status'] == 'ok'}
    else:
        # Earlier standalone comparisons have no ledger status.
        paths = dict.fromkeys(p for p in (root / 'meta_learner').glob('*__meta_f*.json')
                              if not p.name.startswith('._'))
    rows = []
    for f in sorted(paths):
        d = json.loads(f.read_text())
        c11_status = None
        if settings is not None:
            ds, key = paths[f]
            if d.get('result_status') != 'ok':
                raise ValueError(f'Expected a completed result in {f}')
            paper2.validate(d, ds, key, settings)
            c11_status = units[ds].get('c11', {}).get('status', 'absent')
        if d.get('result_status') != 'ok':
            continue
        verify_early_stopping(d)
        if f.name != f"{d['dataset']}__meta_f{d['fold']}.json":
            raise ValueError(f'Wrong prediction task or fold in {f}')
        if 'top_models' in d and len(set(d['top_models'])) != 5:
            raise ValueError(f'Expected five models in {f}')
        c = d['comparison']
        counts = c['meta_learner_that_counts'] or {}
        pair = c['best_model_base_pair'] or {}
        if 'candidate_searches' in d:
            verify_base_pair(d['candidate_searches'], pair, d.get('lower_is_better'))
        ensemble = {}
        if c11_status in (None, 'ok'):
            ensemble = c11_fold_scores(root, d['dataset'], d['fold'], meta=d, settings=settings)
        rows.append({
            'dataset': d['dataset'], 'fold': d['fold'], 'metric': d['metric'],
            'meta_learner': counts.get('name'),
            'meta_learner_score': counts.get('heldout_score'),
            'best_model_hybrid': c['best_model_hybrid']['heldout_score'],
            **{f'augmentation_{m}': v['aug_condition'] for m, v in d.get('models', {}).items()
               if 'aug_condition' in v},
            'plain_average_of_5': (c['plain_average_of_5'] or {}).get('heldout_score'),
            'best_model_base_pair': pair.get('heldout_score'),
            'base_model': pair.get('model'), 'base_view': pair.get('representation'),
            'base_training_score': pair.get('train_folds_score'),
            **{f"score_{name}": scores.get('heldout_score')
               for name, scores in d.get('meta_learners', {}).items()},
            'c11_status': c11_status or ('saved' if ensemble else 'absent'),
            **ensemble,
        })
    return rows


def _search_hours(settings, task, units):
    """Sum recorded job hours for each condition across the required folds."""
    from experiments.papers import main_augmentation as aug
    methods = ('none',)
    if settings.get('experiments_search') == 'pruned' and 'searches' in settings:
        methods = aug.methods(settings, task)
    times = {}
    for method in methods:
        keys = [aug.key(i, method) for i in range(settings['n_outer_folds'])]
        if 'searches' not in settings:  # Earlier summaries used f0, f1, ...
            keys = [k.removeprefix('search_') if k not in units else k for k in keys]
        done = [units[k].get('seconds') for k in keys if units.get(k, {}).get('status') == 'ok']
        times['search_hours_' + method] = (sum(done) / 3600 if len(done) == len(keys)
                                           and all(_finite(v) and v >= 0 for v in done)
                                           else 'not measured')
    return dict(search_hours=sum(times.values()) if all(map(_finite, times.values())) else 'not measured',
                **times)


def c02_table(root):
    """Held-out scores by prediction task and model, alongside ledger hours."""
    from experiments.papers import plan, paper2
    state = json.loads((root / 'ledger.json').read_text())
    settings = json.loads((root / 'RUN_SETTINGS.json').read_text())
    out = []
    for ds in plan.PAPER2_DATASETS:
        if ds not in state['rows']:
            continue
        steps = {s['name']: s['units'] for s in state['rows'][ds]['stages']}
        unit = steps['paper2']['c02']
        if unit['status'] != 'ok':
            out.append(dict(dataset=ds, status=unit['status']))
            continue
        files = list((root / 'complexity').glob(f'c02_*/{ds}.json'))
        if len(files) != 1:
            raise ValueError(f'Expected one c02 result per task for {ds}')
        path = files[0]
        data = json.loads(path.read_text())
        paper2.validate(data, ds, 'c02', settings)
        chosen = settings.get('experiments_search')
        searches = steps.get(f'search_{chosen}', {})
        times = _search_hours(settings, ds, searches)
        for model in data['models']:
            per_fold = [r['standard_selection'][model] for r in data['per_fold']]
            out.append(dict(dataset=ds, model=model, metric=data['metric_name'],
                            single_view=[r['base'][0]['heldout_score'] for r in per_fold],
                            hybrid=[r['hybrids'][0]['heldout_score'] for r in per_fold],
                            augmentation=[r['hybrids'][0].get('aug_condition', 'none') for r in per_fold],
                            search=chosen,
                            **times,
                            c02_hours=unit['seconds'] / 3600 if unit.get('seconds') is not None
                            else 'not measured', status='ok'))
    return out


def main(argv=None):
    from experiments.papers.ledger import resolve_run
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default=None)
    ap.add_argument('--c02', action='store_true', help='Show c02 scores and hours before selecting tasks')
    a = ap.parse_args(argv)
    root = resolve_run(a.run)
    if root is None:
        sys.exit('no papers run: pass --run or set KIRBY_PAPERS_RUN')
    rows = c02_table(root) if a.c02 else table(root)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    print('\t'.join(cols))
    for r in rows:
        print('\t'.join('' if r.get(k) is None else
                        (f'{r[k]:.4f}' if isinstance(r[k], float) else str(r[k])) for k in cols))


if __name__ == '__main__':
    main()
