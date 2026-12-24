"""Paper 2 reaction comparison after the B10 screen and Adelaide's choice of views."""
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics


KEY = 'opig_cgr_comparison'
TASKS = ('buchwald_hartwig', 'bh_doyle_plates')
VARIABLE = 'KIRBY_PAPER2_CGR'
MORGAN = 'cgr_morgan'
COUNTS = 'cgr_bond_changes'
EXTRA = ('cgr_smiles_lm', 'chytorch_graphormer', 'cgr_atompair', 'cgr_torsion', COUNTS, 'chemprop_cgr')
GROUPS = ('without_cgr', 'with_cgr')


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _score(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _file(directory, task, name, model, plus):
    suffix = '__plus_bond_changes' if plus else ''
    return directory / task / f'{name}__{model}{suffix}.json'


def _screen_cka(text, task, views):
    """B10 reports the mean over held-out folds, rounded to two decimal places."""
    heading = f'### {task}: linear CKA'
    why = f'Waiting for the B10 linear CKA comparison with {MORGAN} on {task}'
    _require(heading in text.splitlines(), why)
    lines = text.split(heading, 1)[1].split('\n##', 1)[0].splitlines()
    table = [[v.strip() for v in line.strip('|').split('|')] for line in lines
             if line.startswith('|')]
    _require(len(table) == len(views) + 2 and table[0][1:] == views, why)
    values = next((r[1:] for r in table[2:] if r[0] == MORGAN), [])
    _require(len(values) == len(views), why)
    result = {v: float(x) for v, x in zip(views, values)}
    _require(all(0 <= x <= 1 for x in result.values()), why)
    return result


def _screen(directory, task, views, models, *, labels=None, splits=None):
    """B10 can write a summary even when only one view has finished."""
    summary = directory / 'summary.md'
    text = summary.read_text() if summary.is_file() else ''
    _require(f'## {task}' in text.splitlines(),
             f'Waiting for {task} in the reaction screen at {summary}')
    scores, sizes, predictions = {}, None, {}
    for model in models:
        scores[model] = {}
        for name in views:
            scores[model][name] = {}
            for plus in ((False,) if name == COUNTS else (False, True)):
                path = _file(directory, task, name, model, plus)
                _require(path.is_file(), f'Waiting for the reaction screen result {path}')
                result = json.loads(path.read_text())
                why = f'Incomplete or mismatched reaction screen result at {path}'
                _require(result['dataset'] == task and result['view'] == name
                         and result['model'] == model and result['plus_bond_changes'] is plus
                         and result['metric'] == 'rmse' and result['lower_is_better'] is True
                         and result['result_status'] == 'ok', why)
                records = result['folds']
                values = [r['rmse'] for r in records]
                counts = [r['n_test'] for r in records]
                widths = [r['n_features'] for r in records]
                n = result['n_reactions']
                _require([r['fold'] for r in records] == list(range(5))
                         and all(type(c) is int and 0 < c < n for c in counts)
                         and sum(counts) == n and all(r['n_train'] + r['n_test'] == n for r in records)
                         and (sizes is None or sizes == counts)
                         and result['n_features_per_fold'] == widths
                         and all(type(w) is int and w > 0 for w in widths)
                         and all(_score(x) for x in values)
                         and _score(result['mean']) and _score(result['sd_over_folds'])
                         and math.isclose(result['mean'], statistics.fmean(values))
                         and math.isclose(result['sd_over_folds'], statistics.stdev(values), abs_tol=1e-12),
                         why)
                if plus:
                    _require(widths == [w + 30 for w in alone], why)
                else:
                    alone = widths
                    if name == COUNTS:
                        _require(widths == [30] * 5, why)
                sizes = counts
                prediction = path.with_suffix('.oof.npy')
                _require(prediction.is_file(), f'Missing B10 held-out predictions at {prediction}')
                contents = prediction.read_bytes()
                _require(contents.startswith(b'\x93NUMPY'), f'Invalid B10 predictions at {prediction}')
                predictions[prediction.name] = hashlib.sha256(contents).hexdigest()
                if labels is not None:
                    import numpy as np
                    y = np.asarray(labels)
                    pred = np.load(io.BytesIO(contents), allow_pickle=False)
                    _require(pred.shape == y.shape == (n,) and np.isfinite(pred).all(), why)
                    # B10 loads yields as float64. The Papers loader stores float32.
                    tolerance = float(np.max(np.abs(np.spacing(y))))
                    for k, (_, held) in enumerate(splits):
                        rmse = float(np.mean(np.square(pred[held] - y[held])) ** .5)
                        _require(len(held) == sizes[k] and math.isclose(rmse, values[k], abs_tol=tolerance),
                                 f'B10 predictions differ on {task} fold {k} at {prediction}')
                scores[model][name]['plus_bond_changes' if plus else 'alone'] = values
    return dict(held_out_counts=sizes, rmse=scores, prediction_sha256=predictions,
                cgr_morgan_mean_cka=_screen_cka(text, task, views))


def fingerprint(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def request(settings, task):
    _require(task in TASKS and settings.get('n_outer_folds') == 5,
             'The reaction comparison needs five folds on Buchwald–Hartwig or the Doyle plates')
    options = settings.get('paper2') or {}
    screen = options.get('cgr_screen')
    _require(isinstance(screen, str) and Path(screen).is_absolute(),
             'Waiting for paper2.cgr_screen, the directory containing the B10 reaction results')
    selected = (options.get('cgr_representations') or {}).get(task)
    _require(isinstance(selected, list) and MORGAN in selected
             and all(v in (MORGAN, *EXTRA) for v in selected) and len(set(selected)) == len(selected),
             f'Waiting for paper2.cgr_representations.{task} including {MORGAN} for the case study')
    _require('chemprop_cgr' not in selected,
             'B10 trained Chemprop on the outer training labels. Train it again inside each inner split.')
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.decided_grid import decided_models
    original = list(DATASET_REPS[task]['general'])
    _require(MORGAN in original and not set(original).intersection(EXTRA),
             f'Check the original reaction views for {task}')
    models = list(decided_models(task, 'general'))
    _require(len(set(models)) == len(models) == 2, f'Check the two B10 models for {task}')
    without = [v for v in original if v != MORGAN]
    with_cgr = original + [v for v in selected if v != MORGAN]
    results = _screen(Path(screen), task, original + list(EXTRA), models)
    return dict(task=task, models=models, cgr=selected, screen=screen,
                groups=dict(without_cgr=without, with_cgr=with_cgr),
                held_out_counts=results['held_out_counts'],
                screen_sha256=fingerprint(results))


def hold(settings, task):
    try:
        request(settings, task)
    except (ValueError, OSError, AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        return f'Check the B10 reaction comparison for {task}. {exc}'
    return None


def command(py, root, task, settings, env, output, *, verify_only=False):
    env.pop(VARIABLE, None)
    if not verify_only or not hold(settings, task):
        env[VARIABLE] = json.dumps(request(settings, task), sort_keys=True)
    return [py, '-u', str(Path(__file__).parents[1] / f'{KEY}.py'), '--datasets', task,
            '--n-folds', '5', '--output', str(output)]


def verified_screen(spec, labels, splits):
    """Before either search, compare held-out predictions to the current labels and folds."""
    views = [v for v in spec['groups']['with_cgr'] if v not in EXTRA] + list(EXTRA)
    results = _screen(Path(spec['screen']), spec['task'], views, spec['models'],
                      labels=labels, splits=splits)
    _require(fingerprint(results) == spec['screen_sha256'], 'B10 changed during the comparison')
    return results


def _result(value):
    return isinstance(value, dict) and not value.get('error') and _score(value.get('rmse'))


def validate_fold(record, spec, group, k, *, details=None):
    from experiments.papers import training_views

    why = f'Incomplete {spec["task"]} {group} comparison on fold {k}'
    names = spec['groups'][group]
    held = spec['held_out_counts']
    widths = record['widths']
    _require(record['fold'] == k and record['group'] == group
             and record['n_val'] == held[k] and record['n_train'] == sum(held) - held[k]
             and record['representations'] == sorted(names) and set(widths) == set(names)
             and all(type(v) is int and v > 0 for v in widths.values())
             and record['selection_scope'] == 'fold_train_rows'
             and record['metric'] == 'rmse' and record['lower_is_better'] is True
             and record['search_failures'] == [] and record['shortfall'] == []
             and set(record['models']) == set(spec['models']), why)
    training_views.check(record, names, why)
    _require(all(record.get(key) == value for key, value in (details or {}).items())
             and record.get('training_view_widths', {}) == {
                 name: widths[name] for name in record.get('training_views', {})}, why)
    cgr = set(spec['cgr']).intersection(names)
    for model, fits in record['models'].items():
        trouble = f'{why} for {model}'
        bases, hybrids = fits['base'], fits['hybrids']
        _require([r['slot'] for r in bases] == ['base1', 'base2']
                 and [r['slot'] for r in hybrids] == ['hybrid1', 'hybrid2']
                 and len({r['rep'] for r in bases if r['rep'] in names}) == 2
                 and all(not r.get('error') and _score(r['training_rows_score'])
                         and _result(r['heldout']) for r in bases + hybrids)
                 and set(fits['cgr_full_width']) == cgr
                 and all(_result(v) for v in fits['cgr_full_width'].values()), trouble)
        for hybrid in hybrids:
            counts = hybrid['features_by_rep']
            features = hybrid['features']
            selected = hybrid['cgr_selected_alone']
            _require(hybrid['aug_condition'] == 'none' and type(hybrid['budget']) is int
                     and [r for r, _ in features] == sorted(counts)
                     and all(r in widths and len(idx) == counts[r] and idx == sorted(set(idx))
                             and all(type(i) is int and 0 <= i < widths[r] for i in idx)
                             for r, idx in features)
                     and 0 < hybrid['n_features'] == sum(counts.values()) <= hybrid['budget']
                     and set(selected) == {r for r in cgr if counts.get(r)}
                     and all(_result(v) for v in selected.values()), trouble)
        _require(hybrids[0]['features'] != hybrids[1]['features'], trouble)


def paired_rmse(groups, models):
    """Positive differences mean higher prediction error with the condensed graphs."""
    pairs = zip(*(groups[name]['per_fold'] for name in GROUPS))
    result = {model: {} for model in models}
    for before, after in pairs:
        for model in models:
            for kind in ('base', 'hybrids'):
                for left, right in zip(before['models'][model][kind], after['models'][model][kind]):
                    delta = right['heldout']['rmse'] - left['heldout']['rmse']
                    result[model].setdefault(left['slot'], []).append(delta)
    return result


def validate(data, task, settings):
    spec = request(settings, task)
    why = f'Incomplete or different reaction comparison for {task}'
    try:
        identity = data['inputs']
        hashes = [identity['labels'], identity['groups'], identity['reactions'],
                  *identity['views'].values(), *(d for split in identity['folds'] for d in split)]
        _require(data['result_status'] == 'ok' and data['prediction_task'] == task
                 and data['request'] == spec and data.get('reduced_search_id')
                 and set(identity['views']) == set(spec['groups']['with_cgr'])
                 and len(identity['folds']) == 5 and all(len(s) == 2 for s in identity['folds'])
                 and all(re.fullmatch('[0-9a-f]{64}', d) for d in hashes)
                 and fingerprint(identity) == data['inputs_sha256']
                 and fingerprint(data['screen']) == spec['screen_sha256']
                 and set(data['groups']) == set(GROUPS), why)
        for name, group in data['groups'].items():
            names = spec['groups'][name]
            _require(group['group'] == name and group['rep_names'] == sorted(names)
                     and group['n_reps'] == len(names) and group['search_failures'] == []
                     and group['metric'] == 'rmse' and group['lower_is_better'] is True
                     and group['selection_scope'] == 'fold_train_rows'
                     and len(group['per_fold']) == 5, why)
            for k, record in enumerate(group['per_fold']):
                validate_fold(record, spec, name, k)
                _require(record['cache_namespace'].endswith(
                    f'__cgr_{name}__{data["inputs_sha256"][:20]}'), why)
        _require(data['rmse_with_minus_without'] == paired_rmse(data['groups'], spec['models']), why)
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(why) from exc
