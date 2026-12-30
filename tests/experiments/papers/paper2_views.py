"""Use the same training features in each search, prediction and saved Paper 2 result."""
import os
from pathlib import Path
import re

from experiments.papers import training_views


EXPERIMENTS = frozenset(('c06', 'c08', 'c09', 'c11', 'c16', 'c17', 'c18',
                         'c19', 'c22', 'c23', 'c24', 'c33', 's03'))


def prepare(data):
    views = data['reps']
    if os.environ.get('KIRBY_PAPERS_RUN') and training_views.RULES.keys() & views.keys():
        return training_views.prepare(data, views)
    return views


def fit(inputs, train):
    if os.environ.get('KIRBY_PAPERS_RUN') and training_views.RULES.keys() & inputs.keys():
        return training_views.for_fold(inputs, train)
    return inputs


def details(views):
    record = training_views.fold_details(views) if os.environ.get('KIRBY_PAPERS_RUN') else {}
    if record:
        # Two inputs can give the same outer features but different inner folds.
        record['training_view_sources'] = {
            name: views[name].inputs.source for name in record['training_views']}
    return record


def check_saved(record, views):
    if any(record.get(k) != v for k, v in details(views).items()):
        raise ValueError('Different features on the training samples')


def widths(record, original):
    """The full view dimensions describe the inputs. The fitted widths govern each score."""
    from experiments.papers.view_results import _fold_widths

    if 'training_views' in record or 'training_view_widths' in record:
        return _fold_widths(record, original, f"fold {record.get('fold')}")
    return original


def c16_exclusions(budgets, available):
    return {str(b): f'The budget reaches all {available} training features. '
                    'C16 excludes the all-features comparison.'
            for b in budgets if b >= available}


def _check_direct(result, key, data, n, seed):
    from kirby.find_best_hybrid import nested_cv_outer_folds

    if key == 'c01':
        from experiments.complexity.c01_rep_characterization import OUTER_SEED
        seed = OUTER_SEED
    summary = result['_meta'] if key == 'c01' else result
    names = summary['representations']
    inputs = training_views.prepare(data, {name: data['reps'][name] for name in names})
    folds = nested_cv_outer_folds(inputs, data['labels'], data['groups'], n, int(seed), data['task_type'])
    training_views.check_direct_inputs(summary.get('direct_inputs'), inputs, folds, data, key)
    fitted = training_views.RULES.keys() & inputs.keys()
    if not fitted:
        return
    for i, (train, _) in enumerate(folds):
        current = training_views.for_fold(inputs, train)
        if key == 'c01':
            for name in fitted:
                record = result[name]['profiles_by_fold'][i]
                evidence = training_views.fold_details({name: current[name]})
                if any(record.get(k) != v for k, v in evidence.items()):
                    raise ValueError(f'Different training features for {key} {name} fold {i}')
        else:
            record = result['per_fold'][i]
            if any(record.get(k) != v for k, v in training_views.fold_details(current).items()):
                raise ValueError(f'Different training features for {key} fold {i}')


def check_loaded(result, key, data, n, *, seed=42):
    """On resume compare with the current inputs even for measurement-level searches."""
    if key in ('c01', 'c04'):
        return _check_direct(result, key, data, n, seed)
    if key not in EXPERIMENTS or not training_views.RULES.keys() & data['reps'].keys():
        return
    from kirby.find_best_hybrid import nested_cv_outer_folds

    inputs = prepare(data)
    folds = nested_cv_outer_folds(inputs, data['labels'], data['groups'], n, 42, data['task_type'])
    expected = {}
    for record in result['folds' if key == 's03' else 'per_fold']:
        k = record['fold']
        if k not in expected:
            expected[k] = details(fit(inputs, folds[k][0]))
        if any(record.get(name) != v for name, v in expected[k].items()):
            raise ValueError(f'Different {key} training features on fold {k}')
    if key == 'c24':
        import numpy as np
        from itertools import combinations

        for a, b in combinations(range(n), 2):
            # Both directions share one search that excluded both test folds.
            train = np.intersect1d(folds[a][0], folds[b][0])
            pair = fit(inputs, train)
            for model in result['by_model'].values():
                records = model['cell_recipe_provenance']
                check_saved(records[f'{a}->{b}'], pair)
                check_saved(records[f'{b}->{a}'], pair)


def validate(data, task, key, count, directory):
    """Compare the saved identities with the matching task and training rows."""
    from experiments.papers import paper2

    if directory is None or key not in EXPERIMENTS and key not in (paper2.CENSUS, paper2.SCAFFOLD):
        return
    try:
        if key == paper2.CENSUS:
            meta, = data['per_dataset']
            data = dict(meta, per_fold=[dict(r, n_val=r['n_held_out']) for r in meta['hybrid_folds']])
        _validate(data, task, key, count, directory)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f'Incomplete {key} training features for {task}') from exc


def _validate(data, task, key, count, directory):
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers import ledger, pruned_winners, view_results

    names = training_views.RULES.keys() & set(view_results._views(task))
    if not names:
        return
    expected = {}
    sources = None
    root = Path(directory).parent
    measurements = task in MOLECULE_MEAN_SEARCH_DATASETS
    if not measurements:
        settings = ledger.read_settings(root)
    if key == 's03':
        data = dict(data, per_fold=[dict(f, n_val=f['n_held_out_rows']) for f in data['folds']])
    for row in data['per_fold']:
        k = row['fold']
        view_results._fold_widths(row, dict.fromkeys(names), f'{task} {key} fold {k}')
        if sources is None:
            sources = row['training_view_sources']
            if (set(sources) != names
                    or any(not re.fullmatch('[a-f0-9]{64}', v) for v in sources.values())):
                raise ValueError(f'Invalid {key} training inputs for {task}')
        if row['training_view_sources'] != sources:
            raise ValueError(f'Different {key} training inputs for {task} fold {k}')
        current = row['training_views'], row['training_view_widths']
        if k not in expected:
            if measurements:
                # The pruned search used molecule means and has different training rows.
                expected[k] = current
            else:
                source = pruned_winners.load(root, settings, task, k, method='none')['input_record']
                if any(source['views_sha256'][name] != sources[name] for name in names):
                    raise ValueError(f'Different {key} training inputs for {task} fold {k}')
                expected[k] = source['training_views'], {m: source['widths'][m] for m in names}
        if expected[k] != current:
            raise ValueError(f'Different {key} training features for {task} fold {k}')
    if measurements:
        current_ledger = ledger.PapersLedger(root)
        current_ledger.load()
        view_results._check_measurements(current_ledger, data, task, key, count, names)
