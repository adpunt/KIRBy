"""Check the shared-vector census against the requested views and folds."""
from hashlib import sha256
from itertools import combinations
import json
import math


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent shared vector census for {where}')


def _count(value, maximum, minimum=0):
    return type(value) is int and minimum <= value <= maximum


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _row(row, ds):
    return row['dataset'] == ds and 'error' not in row and not row.get('skipped')


def _sharing(row, n, places):
    tied = row['n_molecules_sharing']
    return (row['n_molecules'] == n and type(row['n_features']) is int and row['n_features'] > 0
            and _count(tied, n) and tied != 1
            and row['percent_molecules_sharing'] == round(100.0 * tied / n, places))


def _causes(row, domain, tied, where, *, single_view=False):
    """Every tied row is assigned once or belongs to an explicitly mixed group."""
    from experiments.opig_shared_vectors_census import ANTIBODY_KEYS_METHOD, MOLECULAR_KEYS_METHOD

    counts = row['cause_counts']
    molecular = domain == 'molecular'
    axes = {'same_first_block', 'different_first_block'} if molecular else {'different_sequence'}
    assigned, evidence = counts['assigned'], counts['unassigned_evidence']
    mixed, groups = counts['unassigned_rows'], counts['unassigned_groups']
    total_groups = counts['n_groups']
    _require(domain in ('molecular', 'antibody') and tied != 1
             and counts['key_method'] == (MOLECULAR_KEYS_METHOD if molecular else ANTIBODY_KEYS_METHOD)
             and set(assigned) == axes | {'zero_rows', 'repeated_input'}
             and set(evidence) == axes | {'repeated_input'}
             and _count(total_groups, tied // 2) and _count(groups, total_groups)
             and _count(mixed, tied, 3 * groups) and (mixed == 0) == (groups == 0)
             and all(_count(v, tied) and v != 1 for v in assigned.values())
             and sum(assigned.values()) + mixed == tied
             and all(_count(v, mixed) and v != 1 for v in evidence.values())
             and counts['evidence_overlaps'] is bool(mixed)
             and (sum(evidence.values()) > mixed if mixed else not any(evidence.values()))
             and sum(evidence[a] for a in axes) >= mixed, f'{where} cause counts')
    # All-zero rows can form only one group. The remaining assigned
    # categories each need a group of at least two rows when present.
    assigned_groups = total_groups - groups - int(bool(assigned['zero_rows']))
    other = tied - mixed - assigned['zero_rows']
    _require(sum(bool(assigned[k]) for k in evidence) <= assigned_groups <= other // 2
             and (assigned_groups == 0) == (other == 0), f'{where} tied groups')
    if single_view:
        # The original table counted a mixed group in full as a merge.
        # Its stereo subtotal included a mixed group only if every input
        # shared the same first block.
        stereo = (assigned['same_first_block'] + mixed - evidence['different_first_block']
                  if molecular else 0)
        zeros = row['n_all_zero_rows']
        _require(_count(zeros, row['n_molecules'])
                 and assigned['zero_rows'] == (0 if zeros == 1 else zeros)
                 and row['n_groups'] == total_groups
                 and row['n_from_zero_rows'] == assigned['zero_rows']
                 and row['n_from_repeated_input'] == assigned['repeated_input']
                 and row['n_stereo_only'] == stereo, f'{where} original group counts')


def selection_digest(rows):
    """Keep each fold's training choices together even when two hybrids have equal widths."""
    fields = ('dataset', 'fold', 'search', 'objective', 'downstream_model', 'slot',
              'budget', 'allocation_method', 'importance_method', 'internal_evaluator',
              'rep_count', 'training_row_score', 'allocation_scores', 'aug_condition',
              'feature_signature')
    choices = [[r[k] for k in fields] for r in rows if 'missing_reason' not in r]
    return sha256(json.dumps(choices, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _features(row, widths, donors, where):
    from experiments.papers import selected_features

    scores, method = row['allocation_scores'], row['aug_condition']
    _require(scores is None or isinstance(scores, dict) and set(scores) <= set(widths)
             and all(_finite(v) for v in scores.values()), f'{where} training allocation scores')
    _require(type(row['budget']) is int and row['budget'] > 0
             and (method == 'none' or donors and row['augmentation_widths'] == donors),
             f'{where} budget or donor features')
    available = selected_features.check_counts(
        row, widths, method, row['budget'], row['n_features'], where=f'census {where}')
    signature, counts = row['feature_signature'], row['features_by_rep']
    _require([name for name, _ in signature] == sorted(counts), f'{where} selected views')
    for name, indices in signature:
        _require(len(indices) == counts[name] > 0 and list(indices) == sorted(set(indices))
                 and all(_count(i, available[name] - 1) for i in indices),
                 f'{where} selected features of {name}')
    return selected_features.contributing(signature)


def validate_fold(rows, record, ds, index, count, n_train, n_held_out, general, donors):
    """Only a declared exclusion or a recorded duplicate can explain a missing slot."""
    from experiments.dataset_policy import DATASET_REGISTRY_DATA, similarity_objective_undefined
    from experiments.opig_shared_vectors_census import HYBRID_METHOD
    from experiments.papers.plan import _registered_models
    from experiments.papers import comparison_inputs, selected_features

    where = f'{ds} fold {index}'
    try:
        info = DATASET_REGISTRY_DATA[ds]
        models = [m for m in _registered_models(ds) if m != 'knn']
        n = n_train + n_held_out
        comparison_inputs.check_fitted(record, general, where)

        def same_fold(row):
            return (_row(row, ds) and type(row['fold']) is int and row['fold'] == index
                    and row['n_outer_folds'] == count and row['selection_scope'] == 'fold_train_rows')

        sim = similarity_objective_undefined(ds)
        _require(same_fold(record) and record['hybrid_method'] == HYBRID_METHOD
                 and record['metric'] == info.metric
                 and record['lower_is_better'] is info.lower_is_better
                 and _count(record['n_train'], n, 1) and record['n_train'] == n_train
                 and _count(record['n_held_out'], n, 1) and record['n_held_out'] == n_held_out
                 and record['unavailable'] == ({} if sim is None else {'similarity': sim})
                 and models and set(record['models']) == set(models), where)
        expected = {('similarity', None, 'similarity1'): sim}
        for model in models:
            item = record['models'][model]
            base, scores = item['base_representations'], item['base_training_row_scores']
            _require('error' not in item and len(base) == len(set(base)) == 2
                     and set(base) <= set(general) and [s['rep'] for s in scores] == base
                     and all('error' not in s and _finite(s['score']) for s in scores),
                     f'{where} {model} base views')
            expected['general', model, 'general1'] = None
            expected['general', model, 'general2'] = None
            # The distance search scores kNN alone. The census records the
            # reason each predictive model lacks its own distance hybrid.
            expected['general_distance', model, 'distance1'] = (
                f"{model} is not one of the distance search's decided models ['knn']")
            if any(r.get('search') == 'general' and r.get('downstream_model') == model
                   and 'slot' not in r for r in rows):
                duplicates = item['general_hybrids_skipped_identical_features']
                _require(isinstance(duplicates, list) and duplicates and all(duplicates),
                         f'{where} {model} second hybrid')
                del expected['general', model, 'general2']
                expected['general', model, None] = (
                    'asked for 2 hybrids with distinct selected features, '
                    'the fold search gives 1 for this model')
        seen = set()
        for row in rows:
            key = row['search'], row['downstream_model'], row.get('slot')
            _require(same_fold(row) and row['is_hybrid'] is True and key in expected,
                     f'{where} unexpected or repeated hybrid {key}')
            reason = expected.pop(key)
            if reason is not None:
                _require(row['missing_reason'] == reason and 'n_molecules_sharing' not in row
                         and 'cause_counts' not in row,
                         f'{where} {key} exclusion')
                continue
            search, model, slot = key
            held = row['n_held_out_merged']
            _require('missing_reason' not in row and row['metric'] == info.metric
                     and row['objective'] == ('similarity' if search == 'similarity' else 'predictive')
                     and row['lower_is_better'] is (False if search == 'similarity' else info.lower_is_better)
                     and row['representation'] == f'hybrid[{model or "similarity"}#{slot}#fold{index}]'
                     and row['training_row_metric'] == (
                         'similarity_objective' if search == 'similarity' else info.metric)
                     and _finite(row['training_row_score']) and row['aug_condition'] in selected_features.conditions(ds)
                     and _sharing(row, n, 4) and row['n_held_out'] == n_held_out
                     and _count(held, n_held_out) and held <= row['n_molecules_sharing'] <= held + n_train,
                     f'{where} {key} hybrid counts')
            signature = _features(row, general, donors, f'{where} {key}')
            _require((search, model, signature) not in seen, f'{where} {key} repeated features')
            seen.add((search, model, signature))
            _causes(row, info.domain, row['n_molecules_sharing'], f'{where} {key}')
        _require(not expected, f'{where} missing hybrids {list(expected)}')
        _require(record['training_selection_sha256'] == selection_digest(rows),
                 f'{where} changed training selection')
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Invalid shared vector census for {where}. {exc}') from exc


def _views(data, meta, ds, names, n):
    from experiments.opig_shared_vectors_census import MOLECULAR_KEYS_METHOD, _current_ceilings

    rows = [r for r in data['per_representation'] if not r.get('is_hybrid')]
    _require(names and meta['representations_counted'] == names
             and sorted(r['representation'] for r in rows) == names, f'{ds} views')
    if meta['domain'] == 'molecular':
        # Neither a renamed task nor a new file header can make an old
        # non-isomeric SMILES count a first-block InChIKey count.
        _require(all(item.get('molecular_keys_method') == MOLECULAR_KEYS_METHOD
                     for item in [data, meta, *rows])
                 and _count(meta['n_rows_repeating_an_input_already_present'], n - 1),
                 f'{ds} full InChIKey and first block')
    ties, zeros = {}, {}
    for row in rows:
        name = row['representation']
        tied = row['n_molecules_sharing']
        causes = [row[k] for k in ('n_from_repeated_input', 'n_from_zero_rows',
                                   'n_representation_merged')]
        _require(_row(row, ds) and row['domain'] == meta['domain'] and row['metric'] == meta['metric']
                 and row['task_type'] == meta['task_type'] and _sharing(row, n, 3)
                 and all(_count(c, tied) for c in causes) and sum(causes) == tied
                 and _count(row['n_stereo_only'], row['n_representation_merged'])
                 and _count(row['n_groups'], tied // 2)
                 and row['n_distinct_vectors'] == n - tied + row['n_groups'], f'{ds} {name}')
        _causes(row, meta['domain'], tied, f'{ds} {name}', single_view=True)
        ties[name] = tied
        zeros[name] = row['n_from_zero_rows']
    pairs = data['pairwise']
    _require(sorted((r['rep_a'], r['rep_b']) for r in pairs) == list(combinations(names, 2)),
             f'{ds} pairs of views')
    for row in pairs:
        a, b = row['rep_a'], row['rep_b']
        _require(_row(row, ds) and row['n_tied_a'] == ties[a] and row['n_tied_b'] == ties[b]
                 and _count(row['n_tied_in_both'], min(ties[a], ties[b]))
                 and _count(row['n_still_tied_if_concatenated'], row['n_tied_in_both']),
                 f'{ds} {a} and {b}')
        _causes(row, meta['domain'], row['n_still_tied_if_concatenated'], f'{ds} {a} and {b}')
        _require(row['cause_counts']['assigned']['zero_rows'] <= min(zeros[a], zeros[b]),
                 f'{ds} {a} and {b} zero rows')
    pooled = data['whole_pool_concatenated']
    _require(len(pooled) == int(len(names) >= 2), f'{ds} concatenated views')
    if pooled:
        row = pooled[0]
        _require(_row(row, ds) and row['representations'] == names and row['n_molecules'] == n
                 and row['n_representations_concatenated'] == len(names)
                 and _count(row['n_still_tied_if_concatenated'],
                            min(p['n_still_tied_if_concatenated'] for p in pairs)),
                 f'{ds} concatenated counts')
        _causes(row, meta['domain'], row['n_still_tied_if_concatenated'], f'{ds} all views')
        _require(row['cause_counts']['assigned']['zero_rows']
                 <= min(p['cause_counts']['assigned']['zero_rows'] for p in pairs),
                 f'{ds} concatenated zero rows')
    _require(_current_ceilings(rows, pooled[0] if pooled else None, meta), f'{ds} attainable AUROC')
    for row in rows + pooled:
        value = row['ceiling_' + row['ceiling_ceiling_metric']]
        _require(_finite(value) and value >= 0, f'{ds} attainable score')


def _matching_views(data, meta, ds, names, n):
    """Compare a hybrid with single views built from the same training samples."""
    from experiments.papers import comparison_inputs, training_views

    if not training_views.RULES.keys() & set(names):
        return
    descriptive = comparison_inputs.check_fitted(meta['descriptive_features'], names, ds)
    _require(meta['single_view_scope'] == 'all_samples_descriptive', f'{ds} descriptive counts')
    for row in data['per_representation']:
        if row.get('is_hybrid'):
            continue
        name = row['representation']
        if name in descriptive['training_views']:
            _require(row['n_features'] == descriptive['training_view_widths'][name],
                     f'{ds} descriptive width of {name}')
    for fold in meta['hybrid_folds']:
        where = f"{ds} fold {fold['fold']}"
        counts = fold['matched_views']
        _require(counts['selection_scope'] == 'fold_train_rows'
                 and fold['training_view_sources'] == descriptive['training_view_sources'],
                 f'{where} training inputs')
        _views(dict(counts, molecular_keys_method=meta.get('molecular_keys_method')), meta, ds, names, n)
        for row in counts['per_representation']:
            name = row['representation']
            if name in fold['training_views']:
                _require(row['n_features'] == fold['training_view_widths'][name], f'{where} {name} width')
        for row in counts['per_representation'] + counts['pairwise'] + counts['whole_pool_concatenated']:
            tied = (row['n_molecules_sharing'] if 'representation' in row
                    else row['n_still_tied_if_concatenated'])
            held = row['n_held_out_merged']
            _require(_count(held, fold['n_held_out']) and held <= tied <= held + fold['n_train'],
                     f'{where} held-out counts')


def validate(data, ds, count):
    """Check the final JSON without loading matrices, rebuilding hybrids or fitting models."""
    from experiments.dataset_policy import DATASET_REGISTRY_DATA
    from experiments.opig_shared_vectors_census import HYBRID_METHOD
    from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM
    from experiments.papers import main_augmentation, selected_features
    from experiments.papers.representation_cache import required_views

    try:
        info = DATASET_REGISTRY_DATA[ds]
        general = DATASET_REPS[REP_LIST_FROM.get(ds, ds)]['general']
        donors = list(main_augmentation.donors(ds)) if len(selected_features.conditions(ds)) > 1 else []
        names = sorted(required_views(ds))
        meta, = data['per_dataset']
        n = meta['n_molecules']
        folds = meta['hybrid_folds']
        _require(data['prediction_task'] == ds and data['result_status'] == 'ok'
                 and data['hybrid_method'] == HYBRID_METHOD
                 and 'error' not in data and not data.get('skipped') and _row(meta, ds)
                 and data['hybrid_search_failures'] == meta['hybrid_failures'] == []
                 and type(n) is int and n > 0 and meta['metric'] == info.metric and meta['domain'] == info.domain
                 and meta['task_type'] == info.task_type and meta['hybrid_count_knn_distance'] is False
                 and meta['hybrid_selection_scope'] == 'fold_train_rows'
                 and meta['hybrid_pool'] == {'general': general, 'augmentation': donors}
                 and meta['hybrid_n_outer_folds_asked'] == data['hybrid_n_outer_folds'] == len(folds) == count,
                 ds)
        _views(data, meta, ds, names, n)
        widths = {r['representation']: r['n_features'] for r in data['per_representation']
                  if not r.get('is_hybrid')}
        hybrids = [[] for _ in range(count)]
        for row in data['per_representation']:
            if row.get('is_hybrid'):
                _require(_count(row['fold'], count - 1), f'{ds} hybrid fold')
                hybrids[row['fold']].append(row)
        for index, record in enumerate(folds):
            _require(record['n_train'] + record['n_held_out'] == n, f'{ds} fold {index} size')
            current = {**widths, **record.get('training_view_widths', {})}
            validate_fold(hybrids[index], record, ds, index, count, record['n_train'],
                          record['n_held_out'], {k: current[k] for k in general},
                          {k: current[k] for k in donors})
        _matching_views(data, meta, ds, names, n)
        if count > 1:
            _require(sum(f['n_held_out'] for f in folds) == n, f'{ds} held-out samples')
        for name, check in meta.get('cache_matches_the_code', {}).items():
            if name != 'note':
                _require(name in names and 'error' not in check and check['matches'] is True
                         and _finite(check['largest_difference']), f'{ds} {name} cache comparison')
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Invalid shared vector census for {ds}. {exc}') from exc
