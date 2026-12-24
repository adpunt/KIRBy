"""Paper 2 transfer of two blueprints between explicitly named prediction tasks.

The pair list limits the choices. Only paper2.transfer_pairs selects work.
The experiment searches the shared general views inside its own process.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


NAME = 'opig_blueprint_transfer'
PREFIX = NAME + '__'
FIELD = 'transfer_pairs'


def is_transfer(unit):
    return isinstance(unit, str) and unit.startswith(PREFIX)


def _listed():
    from experiments.papers import blueprint_pairs

    pairs = blueprint_pairs.read_pairs(blueprint_pairs.PAIR_FILE)
    return set(pairs) | {(b, a) for a, b in pairs}


def units(settings):
    chosen = settings.get('paper2', {}).get(FIELD)
    if chosen is None:
        return []
    if not isinstance(chosen, list):
        raise ValueError('paper2.transfer_pairs needs a list of [source, target] pairs')
    allowed = _listed() if chosen else set()
    names = []
    for pair in chosen:
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(d, str) for d in pair) or tuple(pair) not in allowed):
            raise ValueError(f'Unknown Paper 2 transfer pair {pair!r}')
        name = PREFIX + '__'.join(pair)
        if name in names:
            raise ValueError(f'Duplicate Paper 2 transfer pair {pair!r}')
        names.append(name)
    return names


def dependencies(unit):
    pair = tuple(unit[len(PREFIX):].split('__')) if is_transfer(unit) else ()
    if len(pair) != 2 or pair not in _listed():
        raise ValueError(f'Unknown Paper 2 transfer unit {unit!r}')
    return pair


def result_file(root, unit):
    source, target = dependencies(unit)
    return Path(root) / 'comparisons' / NAME / f'{source}__{target}.json'


def command(python, root, unit):
    dependencies(unit)
    return [python, '-u', str(Path(__file__).resolve()), '--run', str(root), '--unit', unit]


def _digest(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def _pair(root, settings, unit):
    from experiments.papers import blueprint_pairs as pairs, representation_cache as views

    if unit not in units(settings):
        raise ValueError('Select the direction in paper2.transfer_pairs')
    source, target = dependencies(unit)
    for task in (source, target):
        if task in pairs.TRANSFER_ONLY:
            raise ValueError(f'{task} needs its own search settings for transfer. '
                             'The main QM9 search uses different labels.')
    if settings.get('n_outer_folds') != 5 or settings.get('paper3_smoke'):
        raise ValueError('Transfer needs the five target folds')
    if Path(settings['cache_dir']).resolve() != Path(root).resolve() / 'cache':
        raise ValueError('Transfer needs the current Papers cache')
    a, src, sm = pairs._task(source)
    b, tgt, tm = pairs._task(target)
    shared = sorted(src & tgt)
    models = [m for m in tm if m in sm]
    if a != b or len(shared) < 2 or not models:
        raise ValueError('Transfer needs the same domain, prediction type and metric, '
                         'at least two shared views and a shared model')
    orders = {t: list(views._requested_order(Path(settings['cache_dir']) / 'rep_cache'
                                            / views.folder_name(t))) for t in (source, target)}
    if orders[source] == orders[target]:
        raise ValueError(f'{source} and {target} share the same samples')
    if orders[source][0] <= orders[target][0]:
        raise ValueError(f'{source} has {orders[source][0]} samples and {target} has '
                         f'{orders[target][0]}. Transfer needs a larger source.')
    return dict(unit=unit, source=source, target=target, domain=a[0], task_type=a[1],
                metric=a[2], models=models, views=shared, order=orders)


def hold(root, settings, unit):
    """Use the saved sample order under the claim lock. Compare samples before fitting."""
    from experiments.papers import full_check

    try:
        pair = _pair(root, settings, unit)
        path = result_file(root, unit).with_suffix('.overlap.json')
        full_check._plain(Path(root), path)
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['order'] == pair['order']:
                return f"{saved['count']} distinct target samples also occur in {pair['source']}"
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        return f'Cannot transfer blueprints. {exc}'
    return None


def _inputs(root, settings, unit):
    """Bind partial and complete scores to both tasks and both reduced searches."""
    from experiments.papers import ledger, pruned_winners, representation_cache as views
    from experiments.papers import search_inputs
    from experiments.reduction_record import reduced_record

    pair = _pair(root, settings, unit)
    request = ledger.reduction_request(settings, {'datasets': list(dependencies(unit))})
    records, inputs = {}, {}
    for task in request['datasets']:
        views.check_complete(settings['cache_dir'], task, request['cache'])
        records[task] = reduced_record(task, request, verify_only=True)['id']
        folds, previous = [], None
        for fold in request['folds']:
            identity = pruned_winners.bound_inputs(root, settings, task, fold)
            if folds and identity != previous:
                raise ValueError(f'Different inputs across the main searches on {task}')
            previous = identity
            details, _ = search_inputs._saved(settings, task, 'pruned', fold)
            fitted = details.get('training_views', {})
            folds.append(dict(train_sha256=details['train_sha256'],
                              heldout_sha256=details['heldout_sha256'],
                              training_views={v: fitted[v] for v in pair['views'] if v in fitted}))
        inputs[task] = dict(labels_sha256=details['labels_sha256'],
                            groups_sha256=details['groups_sha256'],
                            views={v: details['views_sha256'][v] for v in pair['views']},
                            folds=folds)
    request['records'] = records
    return dict(**pair, version=1, augmentation='none', pruning='none',
                reduced_search_ids=records, inputs=inputs), request


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _features(features, widths):
    """Keep the feature order for replay. Compare the sets when checking distinctness."""
    seen = {}
    for name, indices in features:
        if (name not in widths or name in seen or not isinstance(indices, list)
                or not indices or any(type(i) is not int or not 0 <= i < widths[name] for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError(f'Invalid selected features for {name}')
        seen[name] = sorted(indices)
    if not seen:
        raise ValueError('Missing selected features')
    return seen


def _hybrids(hybrids, widths, contract):
    if not isinstance(hybrids, list) or len(hybrids) != 2:
        raise ValueError('Expected two selected hybrids')
    previous = None
    for hybrid in hybrids:
        bp = hybrid['blueprint']
        if (bp['metric'] != contract['metric'] or bp['task_type'] != contract['task_type']
                or bp['augmentation_strategy'] != 'none' or not _number(hybrid['inner_score'])
                or set(bp['reps']) != set(widths) or type(bp['budget']) is not int
                or not all(bp[k] for k in ('importance_method', 'allocation_method', 'internal_evaluator'))):
            raise ValueError('Incomplete transfer blueprint')
        selected = _features(hybrid['features'], widths)
        if selected == previous or sum(map(len, selected.values())) > bp['budget']:
            raise ValueError('Repeated or over-budget hybrid features')
        previous = selected


def _scores(record, widths, contract, y, source):
    import numpy as np
    from kirby.find_best_hybrid import BUILTIN_METRICS

    metric, _ = BUILTIN_METRICS[contract['metric']]
    _hybrids(record['native'], widths, contract)
    single = record['single']
    if (len(single) != 2 or len({item['view'] for item in single}) != 2
            or any(s['view'] not in widths or not _number(s['inner_score']) for s in single)):
        raise ValueError('Expected two distinct single views')
    if len(record['repicked']) != 2:
        raise ValueError('Missing features selected again on target training samples')
    for features, selected in zip(record['repicked'], source):
        counts = _features(features, widths)
        if sum(map(len, counts.values())) > selected['blueprint']['budget']:
            raise ValueError('Target features exceed the source budget')
    names = {f'{what}_{rank}' for what in ('single', 'native', 'repicked', 'exact')
             for rank in (1, 2)}
    if set(record['held_out']) != names:
        raise ValueError('Missing transfer comparison scores')
    for name, scored in record['held_out'].items():
        pred = np.asarray(scored['predictions'])
        value = scored['score']
        if (pred.shape != y.shape or pred.dtype.kind not in 'fiu' or not np.isfinite(pred).all()
                or not _number(value)
                or not math.isclose(value, float(metric(y, pred)), rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError(f'Invalid held-out score for {name}')


def _means(data):
    """Report each rank separately so test scores never decide between the two."""
    return {model: {key: fmean(f['models'][model]['held_out'][key]['score']
                               for f in data['folds'])
                    for key in data['folds'][0]['models'][model]['held_out']}
            for model in data['contract']['models']}


def _check(data, contract, *, partial=False):
    import numpy as np
    from experiments.papers import training_views
    from experiments.papers.search_inputs import digest

    expected = 'partial' if partial else 'ok'
    if (not isinstance(data, dict) or data.get('result_status') != expected
            or data.get('contract') != contract or data.get('error')
            or data.get('sha256') != _digest({k: v for k, v in data.items() if k != 'sha256'})):
        raise ValueError('Changed or incomplete transfer result')
    source, target = contract['source'], contract['target']
    samples = data['samples']
    for task in (source, target):
        if len(samples[task]) != contract['order'][task][0] or not all(samples[task]):
            raise ValueError(f'Missing transfer sample identities for {task}')
    if set(samples[source]).intersection(samples[target]):
        raise ValueError('Source and target have shared samples')
    target_inputs = contract['inputs'][target]
    labels = np.asarray(data['labels'], dtype=data['dtype'])
    if (labels.shape != (len(samples[target]),) or labels.dtype.kind not in 'fiu'
            or not np.isfinite(labels).all() or digest(labels) != target_inputs['labels_sha256']):
        raise ValueError('Changed target labels')
    models = set(contract['models'])
    widths = data['source_widths']
    training_views.check(data['source_training_views'], widths, source)
    if (set(widths) != set(contract['views']) or set(data['source_hybrids']) != models
            or any(type(w) is not int or w <= 0 for w in widths.values())):
        raise ValueError('Missing shared views or source models')
    for selected in data['source_hybrids'].values():
        _hybrids(selected, widths, contract)
    folds = data['folds']
    if (not isinstance(folds, list) or len(folds) > len(target_inputs['folds'])
            or not partial and len(folds) != len(target_inputs['folds'])):
        raise ValueError('Missing or extra target folds')
    for i, fold in enumerate(folds):
        test = np.asarray(fold['test'])
        if (fold['fold'] != i or set(fold['models']) != models or test.dtype.kind not in 'iu'
                or test.ndim != 1 or not len(test) or test.min() < 0 or test.max() >= len(labels)
                or digest(test) != target_inputs['folds'][i]['heldout_sha256']):
            raise ValueError(f'Different target test samples or models in fold {i}')
        target_widths = fold['widths']
        if (set(target_widths) != set(widths)
                or any(type(w) is not int or w <= 0 or (k != 'graph_kernel' and w != widths[k])
                       for k, w in target_widths.items())):
            raise ValueError('Different shared features')
        for model, record in fold['models'].items():
            _scores(record, target_widths, contract, labels[test], data['source_hybrids'][model])
    if not partial:
        if sorted(i for f in folds for i in f['test']) != list(range(len(labels))):
            raise ValueError('Target test folds must cover each sample exactly once')
        if data.get('mean_scores') != _means(data):
            raise ValueError('Transfer means disagree with held-out scores')


def validate(data, root, settings, unit):
    """Check every held-out score against the predictions in target fold order."""
    contract, _ = _inputs(root, settings, unit)
    try:
        _check(data, contract)
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f'Incomplete transfer result for {unit}. {exc}') from exc


def _publish(root, path, data, *, partial):
    from experiments.papers import full_check

    data.pop('sha256', None)
    data['result_status'] = 'partial' if partial else 'ok'
    if not partial:
        data['mean_scores'] = _means(data)
    data['sha256'] = _digest(data)
    _check(data, data['contract'], partial=partial)
    full_check._save(root, path, data)


def main(argv=None):
    from experiments.papers import additional_search, full_check, ledger
    from experiments import opig_blueprint_transfer as experiment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--unit', required=True)
    args = parser.parse_args(argv)
    root, unit = args.run.resolve(), args.unit
    settings = ledger.read_settings(root)
    if settings['open'].get('paper2') is not True:
        raise ValueError('Paper 2 is closed')
    reason = hold(root, settings, unit)
    if reason:
        raise ValueError(reason)
    contract, request = _inputs(root, settings, unit)
    expected = dict(KIRBY_PAPERS_RUN=str(root), KIRBY_SEARCH_SPACE='full',
                    KIRBY_CACHE_DIR=request['cache'], KIRBY_DATA_DIR=request['cache'],
                    KIRBY_SEARCH_AUG='none', KIRBY_SEARCH_PRUNING='none',
                    KIRBY_TUNE='0', KIRBY_RESULT_DB='1')
    if (any(os.getenv(k) != v for k, v in expected.items())
            or any(os.getenv(k) for k in ('KIRBY_PAPERS_CLEAN_READ', 'KIRBY_SEARCH_REPS_EXCLUDE',
                                           'KIRBY_SEARCH_BUDGETS', additional_search.EXTRA))
            or json.loads(os.getenv(additional_search.REDUCED, '{}')) != request):
        raise ValueError('Transfer search settings changed after dispatch')
    path = result_file(root, unit)
    partial = path.with_suffix('.partial.json')
    full_check._plain(root, path)
    full_check._plain(root, partial)
    if path.exists():
        _check(json.loads(path.read_text()), contract)
        return 0
    source, target = contract['source'], contract['target']
    inputs = {task: experiment.papers_inputs(root, contract, task) for task in (source, target)}
    samples = {task: data['samples'] for task, data in inputs.items()}
    overlap = len(set(samples[source]).intersection(samples[target]))
    if overlap:
        full_check._save(root, path.with_suffix('.overlap.json'),
                         dict(count=overlap, order=contract['order']))
        raise ValueError(f'{overlap} distinct target samples also occur in {source}')
    src, tgt = inputs[source], inputs[target]
    from experiments.papers import training_views
    import numpy as np
    for name in contract['views']:
        if name != 'graph_kernel' and src['reps'][name].shape[1] != tgt['reps'][name].shape[1]:
            raise ValueError(f'The feature widths differ for {name}')
    src['reps'] = training_views.for_fold(src['reps'], np.arange(len(src['labels'])))
    source_features = training_views.fold_details(src['reps'])
    if partial.exists():
        data = json.loads(partial.read_text())
        _check(data, contract, partial=True)
        if data['samples'] != samples or data['source_training_views'] != source_features:
            raise ValueError('Transfer samples or source features changed after the last attempt')
    else:
        widths, selected = experiment.papers_source(src, contract, _digest(contract))
        data = dict(contract=contract, samples=samples, source_widths=widths,
                    source_training_views=source_features,
                    source_hybrids=selected, labels=tgt['labels'].tolist(),
                    dtype=tgt['labels'].dtype.str, folds=[])
        _publish(root, partial, data, partial=True)
    for i in range(len(data['folds']), len(request['folds'])):
        fold = experiment.papers_fold(src, tgt, data, i, _digest(contract))
        data['folds'].append(fold)
        _publish(root, partial, data, partial=True)
        print(f"{source} to {target} | saved fold {i} | {contract['metric']}", flush=True)
    if _inputs(root, ledger.read_settings(root), unit)[0] != contract:
        raise ValueError('Transfer inputs changed while fitting')
    _publish(root, path, data, partial=False)
    return 0


if __name__ == '__main__':
    sys.exit(main())
