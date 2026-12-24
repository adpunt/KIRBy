"""Check mutation-difference views, selected features and held-out scores."""
import math
import os


CONSTANT_RANKS = 'constant ranks'
ONE_CLASS = 'only one held-out class'
_UNDEFINED = {'spearman': CONSTANT_RANKS, 'auc': ONE_CLASS}
_MUTATION_VIEWS = ['dphyschem', 'dphyschem_pos']


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent scaffold comparison for {where}')


def _positive(n):
    return type(n) is int and n > 0


def _digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(ch in '0123456789abcdef' for ch in value))


ADAMS = frozenset(('flab_binding_adams', 'flab_expression_adams'))
VARIABLE = 'KIRBY_PAPER2_ADAMS_POSITIONS'


def positions(ds, settings):
    """No position is removed to reconcile the outline and the sequence files."""
    if ds not in ADAMS:
        return 228
    requested = (settings.get('paper2') or {}).get('adams_positions')
    if requested is None:
        raise ValueError(f'Waiting for the Adams positional view on {ds}. '
                         'The data have 229 positions and the outline specifies 228.')
    if type(requested) is not int or requested != 229:
        raise ValueError(f'{ds} has 229 positions. Check paper2.adams_positions '
                         'and the reference sequences before fitting.')
    return requested


def job_settings(ds):
    if ds not in ADAMS:
        return {}
    raw = os.environ.get(VARIABLE)
    if raw is None or not raw.isdecimal():
        raise ValueError(f'{ds} requires the Adams position count')
    return {'paper2': {'adams_positions': int(raw)}}


def validate_reference(reference, ds, samples, *, settings=None):
    """Check the agreed positions without choosing between disagreeing references."""
    expected = positions(ds, settings or {})
    where = f'{ds} scaffold reference'
    try:
        _require(reference['samples'] == samples and _positive(samples)
                 and reference['aligned'] is True and _digest(reference['ordered_input_id']), where)
        length = 0
        for part in ('heavy', 'light'):
            info = reference[part]
            _require(len(info['lengths']) == 1 and _positive(info['lengths'][0])
                     and info['modes'] == 1 and _positive(info['mode_count'])
                     and info['mode_count'] <= samples
                     and info['missing'] == info['nonstandard_residues'] == 0
                     and info['nonstandard_positions'] == []
                     and info['matches_loader_reference'] in (None, True), where)
            length += info['lengths'][0]
        joined = reference['consensus']
        whole = reference['whole_chain']
        _require(length == expected and joined['uses_light'] is True and joined['tied_positions'] == []
                 and joined['retained_positions'] == list(range(length)) and joined['dropped_positions'] == []
                 and joined['widths'] == {'dphyschem': 5, 'dphyschem_pos': 5 * expected}
                 and joined['mode_difference_positions'] == {'heavy': [], 'light': []}
                 and _digest(joined['reference_id']) and joined['reference_id'] == whole['reference_id'],
                 where)
        _require(all(whole[key] == joined[key] and type(whole[key]) is int and whole[key] >= 0
                     for key in ('unchanged', 'single', 'multiple'))
                 and sum(whole[key] for key in ('unchanged', 'single', 'multiple')) == samples
                 and all(info['distance_mismatches'] in (None, 0)
                         and info['annotation_mismatches'] in (None, 0) for info in (whole, joined)), where)
        return joined['widths']
    except (KeyError, AttributeError, TypeError, IndexError) as exc:
        raise ValueError(f'Invalid {where}. {exc}') from exc


def _score(value, metric):
    return (type(value) in (float, int) and math.isfinite(value)
            and (0 if metric == 'auc' else -1) <= value <= 1)


def _fit(item, metric, where):
    held = item['held_out_score']
    _require(not item.get('error') and not item.get('fit_error')
             and _score(item['train_rows_score'], metric)
             and ((_score(held, metric) and 'held_out_undefined' not in item)
                  or (held is None and item.get('held_out_undefined') == _UNDEFINED[metric])),
             where)


def _model(row, views, metric, where):
    bases, hybrids, standalone = row['base'], row['hybrids'], row['scaffold_alone']
    _require(row['not_scored'] == [], f"{where} failed fits {row['not_scored']}")
    _require(not row.get('error')
             and [b['slot'] for b in bases] == ['base1', 'base2']
             and len({b['rep'] for b in bases}) == 2 and all(b['rep'] in views for b in bases)
             and [item['rep'] for item in standalone] == _MUTATION_VIEWS
             and [h['slot'] for h in hybrids] in (['hybrid1'], ['hybrid1', 'hybrid2']),
             f'{where} selected views and hybrids')
    for entry in bases + hybrids + standalone:
        _fit(entry, metric, f"{where} {entry.get('slot') or entry.get('rep')}")

    ranked = row['n_reps_ranked']
    _require(_positive(ranked) and 2 <= ranked <= len(views), f'{where} ranked views')
    for item in standalone:
        rep, rank = item['rep'], item['rank_on_train_rows']
        _require(_positive(rank) and rank <= ranked == item['n_reps_ranked']
                 and row['scaffold_rank'][rep] == rank
                 and row['scaffold_train_rows_score'][rep] == item['train_rows_score'],
                 f'{where} {rep} rank')

    labels = [h['label'] for h in hybrids]
    _require(all(isinstance(label, str) and label for label in labels)
             and len(set(labels)) == len(labels), f'{where} hybrid labels')
    for h in hybrids:
        counts = h['features_by_rep']
        # A view can supply fewer than requested, including no mutation features.
        _require(_positive(h['budget']) and _positive(h['n_features'])
                 and h['aug_condition'] == 'none' and set(counts) <= set(views)
                 and all(type(n) is int and n >= 0 for n in counts.values())
                 and sum(counts.values()) == h['n_features'] <= h['budget']
                 and type(h['scaffold_features']) is int
                 and h['scaffold_features'] == sum(counts.get(v, 0) for v in _MUTATION_VIEWS),
                 f"{where} {h['slot']} features")
    base, hybrid = bases[0]['held_out_score'], hybrids[0]['held_out_score']
    delta = None if base is None or hybrid is None else hybrid - base
    _require(row['top_base_rep'] == bases[0]['rep'] and row['top_hybrid_label'] == labels[0]
             and row['top_base_held_out'] == base and row['top_hybrid_held_out'] == hybrid
             and row['delta_held_out'] == delta, f'{where} paired scores')


def validate_fold(record, block, index, n_train, n_held_out):
    """Validate one fold against the current writer's requested task and selection."""
    from experiments.papers.comparison_inputs import check_fitted, fitted_id

    ds = block['dataset']
    where = f'{ds} fold {index}'
    try:
        details = check_fitted(record, block['representations'], where)
        if details:
            splits = block['split_ids']
            _require(len(splits) == block['n_outer_folds'] and _digest(splits[index])
                     and record['input_id'] == fitted_id(splits[index], details),
                     f'{where} training features')
        _require(record['dataset'] == ds and type(record['fold']) is int and record['fold'] == index
                 and _positive(record['n_train']) and record['n_train'] == n_train
                 and _positive(record['n_held_out']) and record['n_held_out'] == n_held_out
                 and n_train + n_held_out == block['n_rows']
                 and record['tier'] == 'general' and record['selection_scope'] == 'fold_train_rows'
                 and record['representations'] == block['representations']
                 and record['metric'] == block['metric_name']
                 and record['lower_is_better'] is block['lower_is_better']
                 and not record.get('error') and record['search_failures'] == []
                 and set(record['models']) == set(block['models']), where)
        short = []
        for model in block['models']:
            row = record['models'][model]
            _model(row, block['representations'], block['metric_name'], f'{where} {model}')
            # The search can return only one distinct hybrid. A missing second
            # fit is valid only when the selection itself recorded the shortfall.
            if len(row['hybrids']) == 1:
                short.append(dict(dataset=ds, fold=index, model=model, n_base=2, n_hybrids=1, reason=None))
        _require(record['shortfall'] == short, f'{where} selection shortfall')
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError(f'Invalid scaffold comparison for {where}. {exc}') from exc


def validate(data, ds, count, *, settings=None):
    """Verify a complete Paper 2 comparison before publishing or accepting the file."""
    from experiments import dataset_policy
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.papers.plan import _registered_models

    try:
        info = dataset_policy.DATASET_REGISTRY_DATA[ds]
        models = [m for m in _registered_models(ds) if m != 'knn']
        views = sorted(list(DATASET_REPS[ds]['general']) + _MUTATION_VIEWS)
        folds = data['per_fold']
        validate_reference(data['reference'], ds, data['n_rows'], settings=settings)
        _require(isinstance(data.get('reduced_search_id'), str) and data['reduced_search_id'].strip(),
                 f'{ds} reduced search')
        _require(data['dataset'] == data['prediction_task'] == ds
                 and data['result_status'] == 'ok' and not data.get('error') and not data.get('skipped')
                 and data['tier'] == 'general' and data['selection_scope'] == 'fold_train_rows'
                 and data['metric_name'] == info.metric and data['lower_is_better'] is info.lower_is_better
                 and data['task_type'] == info.task_type and models and data['models'] == models
                 and data['representations'] == views and data['scaffold_reps'] == _MUTATION_VIEWS
                 and _positive(data['n_rows']) and _positive(count)
                 and data['n_outer_folds_requested'] == data['n_outer_folds'] == len(folds) == count, ds)
        for index, fold in enumerate(folds):
            validate_fold(fold, data, index, fold['n_train'], fold['n_held_out'])
            _require(fold.get('training_view_sources') == folds[0].get('training_view_sources'),
                     f'{ds} training inputs')
        _require(sum(f['n_held_out'] for f in folds) == data['n_rows'], f'{ds} held-out rows')
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError(f'Invalid scaffold comparison for {ds}. {exc}') from exc
