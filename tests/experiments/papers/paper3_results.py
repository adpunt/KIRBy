"""Read-only completion checks for Paper 3 outside the noise grid."""
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
import re

from experiments.cliffs import search_identity


# Benchmark names in thesis_provenance/LITERATURE_SEARCH_TBD7_2026-11-28.md,
# lines 262–291. A target with both Ki and EC50 contributes two datasets.
MOLECULEACE_TARGETS = frozenset("""
CHEMBL4203_Ki CHEMBL262_Ki CHEMBL1871_Ki CHEMBL238_Ki CHEMBL2034_Ki
CHEMBL218_EC50 CHEMBL2047_EC50 CHEMBL231_Ki CHEMBL237_EC50 CHEMBL3979_EC50
CHEMBL228_Ki CHEMBL4005_Ki CHEMBL287_Ki CHEMBL4616_EC50 CHEMBL239_EC50
CHEMBL236_Ki CHEMBL204_Ki CHEMBL235_EC50 CHEMBL2147_Ki CHEMBL1862_Ki
CHEMBL237_Ki CHEMBL4792_Ki CHEMBL233_Ki CHEMBL219_Ki CHEMBL244_Ki
CHEMBL214_Ki CHEMBL264_Ki CHEMBL2835_Ki CHEMBL2971_Ki CHEMBL234_Ki
""".split())

# Matched pairs and cliff pairs verified with equality included in
# PAPER3_IMPLEMENTATION/07_progress.md, checklist 10.
CHEMBL_PAIRS = {'d2': (35484, 460), 'fxa': (21292, 1896), 'mpro': (12594, 521)}
CHEMBL_SEARCH_VERSION = 'registered_scaffold_folds_v1'


def chembl_spec(target):
    """Each task has its own representation list and downstream models."""
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.decided_grid import decided_models

    if target not in CHEMBL_PAIRS:
        raise ValueError(f'Unknown ChEMBL target {target}')
    ds = f'chembl_qsar_{target}'
    return ds, list(DATASET_REPS[ds]['general']), list(decided_models(ds, 'general'))


def _chembl(target, result, folds, settings):
    from experiments.papers import main_augmentation, pruned_winners, training_views

    _require((result['n_mmps'], result['n_acs']) == CHEMBL_PAIRS[target],
             f'{target} counts differ from the inclusive cliff counts')
    ds, reps, models = chembl_spec(target)
    n = settings['n_outer_folds']
    _require(result.get('dataset_name') == ds and result.get('search_version') == CHEMBL_SEARCH_VERSION
             and result.get('condition_suffix') is None and result.get('n_outer_folds') == n
             and result.get('search') == settings.get('experiments_search')
             and result.get('metric') == 'rmse' and result.get('lower_is_better') is True
             and result.get('seed') == 42 and result.get('gap_comparison') == '>=',
             f'Expected registered task {ds} and its clean search')
    from experiments.complexity.complexity_helpers import DATASET_REPS
    _require(result['models'] == models and result['reps_requested'] == reps
             and result['augmentation_reps'] == sorted(DATASET_REPS[ds].get('augmentation', []))
             and result['reps_built'] == sorted(reps) and not result['reps_missing']
             and not result['rule_missing'] and result['n_folds_with_failed_search'] == 0,
             f'Missing representations, models or rules for {ds}')
    selections = result['per_fold_selection']
    _require([v['fold'] for v in selections] == folds, f'Incomplete folds for {ds}')
    pruned = settings.get('experiments_search') == 'pruned' and 'searches' in settings
    methods = main_augmentation.methods(settings, ds) if pruned else ('none',)
    recorded = result.get('main_search_augmentation')
    _require(recorded == list(methods[1:]) or recorded is None and len(methods) == 1,
             f'Different main search conditions for {ds}')
    for v in selections:
        _require(v['selection_scope'] == 'fold_train_rows' and set(v['models']) == set(models)
                 and v['n_train'] + v['n_held_out'] == result['n_compounds']
                 and v['n_held_out'] > 0 and v['n_train'] > 0 and v['search_id'],
                 f'Wrong search for {ds} fold {v["fold"]}')
        source = None
        if recorded is not None:
            _require(pruned, f'Expected a pruned search for {ds}')
            source = pruned_winners.load(Path(settings['cache_dir']).parent, settings, ds, v['fold'])
            inputs = source['input_record']
            training_views.check(v, reps, ds)
            widths = {k: inputs['widths'][k] for k in inputs.get('training_views', {})}
            _require(v.get('pruned_source') == source['source_sha256']
                     and v.get('training_views', {}) == inputs.get('training_views', {})
                     and v.get('training_view_widths', {}) == widths,
                     f'Different pruned scores or training features for {ds} fold {v["fold"]}')
        for model, m in v['models'].items():
            bases = m['top2_base_reps']
            _require(len(bases) == len(set(bases)) == 2 and set(bases) <= set(reps)
                     and set(m['hybrids']) == {'general1', 'general2'}
                     and m['hybrids']['general1']['features'] != m['hybrids']['general2']['features']
                     and all(h['features'] and _finite(h['inner_score_mean'])
                             and h['aug_condition'] in methods and h['inner_fold_scores']
                             and all(_finite(score) for score in h['inner_fold_scores'])
                             for h in m['hybrids'].values()),
                     f'Missing selections for {ds}')
            if source is not None:
                first, second = (m['hybrids'][k] for k in ('general1', 'general2'))
                scores = source['models'][model]
                winners = scores['budgets'][str(first['budget'])]['winners']
                _require(first['inner_score_mean'] == scores['score'] <= second['inner_score_mean']
                         and first['budget'] in scores['top_budgets']
                         and any(w.get('aug_condition', 'none') == first['aug_condition']
                                 and w['allocation_method'] == first['allocation']
                                 and w['importance_method'] == first['importance']
                                 and w['internal_evaluator'] == first['evaluator']
                                 and w['rep_count'] == first['rep_count'] for w in winners),
                         f'Wrong pruned winner for {ds} {model} fold {v["fold"]}')
    if len(folds) == n:
        _require(sum(v['n_held_out'] for v in selections) == result['n_compounds'],
                 f'Incomplete held-out predictions for {ds}')
    hybrids = {'kirby_hybrid': 'general1', 'kirby_hybrid__general2': 'general2'}
    _require(set(result['results']) == set(reps).union(hybrids), f'Missing model inputs for {ds}')
    for rep, fits in result['results'].items():
        _require(set(fits['models']) == set(models), f'Missing models for {ds} {rep}')
        for name, scores in fits['models'].items():
            _require([r['fold'] for r in scores['per_fold']] == folds
                     and all(_finite(r[side]['rmse']) for r in scores['per_fold']
                             for side in ('held_out', 'train'))
                     and scores['qsar']['rmse']['n_folds'] == len(folds)
                     and _finite(scores['qsar']['rmse']['mean'])
                     and scores['ac']['ac_threshold'] == 2.0 and _finite(scores['ac']['ac_mcc']),
                     f'Missing fold scores for {ds} {rep} {name}')
            if rep in hybrids:
                bps = scores['per_fold_blueprint']
                _require(not scores['folds_without_a_recipe'] and [b['fold'] for b in bps] == folds
                         and all(b == dict(v['models'][name]['hybrids'][hybrids[rep]],
                                           fold=v['fold'], slot=hybrids[rep],
                                           top2_base_reps=v['models'][name]['top2_base_reps'])
                                 for b, v in zip(bps, selections)),
                         f'Wrong hybrid for {ds} {rep} {name}')


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _records(path, *, complete=False):
    with path.open() as stream:
        for line in stream:
            if complete and not line.endswith('\n'):
                raise ValueError(f'Incomplete line in {path}')
            if line.strip():
                yield json.loads(line)


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _recovery(score, expected, models):
    _require(score.get('recovery_settings') == expected, 'Wrong recovery settings')
    seen = set()
    measurements = set()
    for entry in score['recovery_percent']:
        _require(not entry.get('refused') and _finite(entry.get('clean')),
                 'Missing cleanup recovery score')
        key = tuple(entry[k] for k in ('model', 'inner_fold', 'outlier_detection_method',
                                       'label_handling_method', 'label_handling_setting',
                                       'neighbour_setting'))
        _require(key not in measurements, f'Duplicate recovery measurement for {key}')
        measurements.add(key)
        for k in ('damaged', 'cleaned', 'cliff_put_back'):
            # The percentage is undefined near the clean score.
            percent = entry['recovery_percent'][k]
            _require(_finite(entry['scores'][k]) and (percent is None or _finite(percent)),
                     f'Invalid {k} recovery score')
        seen.add((entry['model'], entry['inner_fold']))
    _require(seen == set(product(models, range(expected['recovery_inner_folds']))),
             'Incomplete recovery models or inner folds')


def check_metric_score(s):
    """Apply the same checks before append, on restart and during the ledger audit."""
    key = s['dataset'], s['fold'], s['hybrid'], s['coefficient']
    measurement = s['noise_condition'], s['noise_level'], s['repetition']
    n = s['n_training_molecules']
    _require(not s['metrics_that_raised'], f'Metric failed for {key}')
    if measurement[0] is None:
        # Correlations and AUROC can be undefined. Require each metric
        # and an actual error measurement for every hybrid and coefficient.
        for metric in ('knn_rho', 'knn_neg_rmse', 'modi', 'patterson', 'cliff_auroc',
                       'violation_neg', 'bedroc', 'diag_ecfp_agreement'):
            _require(type(s[metric]) in (int, float) and not math.isinf(s[metric]),
                     f'Invalid {metric} for {key}')
        _require(_finite(s['knn_neg_rmse']) and 0 <= s['n_cliffs'] <= n, f'Invalid scores for {key}')
    else:
        _require(type(measurement[2]) is int and type(measurement[1]) in (int, float),
                 f'Invalid repetition or noise level for {key}')
        for prefix, metric in [('noise_detect', 'noise_detect_auroc'), ('noise_recovery', 'noise_recovery')]:
            _require(type(s[metric]) in (float, int) and not math.isinf(s[metric])
                     and s[prefix + '_defined'] is _finite(s[metric]), f'Invalid {metric} for {key}')
        _require(0 <= s['corrupted_molecules'] <= n
                 and s['noise_detect_defined'] is (3 <= s['corrupted_molecules'] < n),
                 f'Inconsistent corruption count for {key}')


def _metrics(path, settings, reduced_search_ids=None):
    from experiments.cliffs import settings as cliff
    from experiments.decided_grid import decided_models
    from experiments.papers import cliff_settings, metric_source
    from experiments.papers.plan import COMPARISONS, METRICS

    options = settings['paper3']
    folds = range(1 if settings.get('paper3_smoke') else options['metric_folds'])
    datasets = COMPARISONS[METRICS]
    if reduced_search_ids is not None:
        _require(set(reduced_search_ids) == set(datasets), 'Missing reduced search IDs for the comparison')
    expected = set(product(datasets, folds))
    repetitions = options.get('metric_repetitions')
    _require(type(repetitions) is int and repetitions > 0, 'missing scores or metric_repetitions')
    stored = cliff_settings.read(options, METRICS)
    models = {ds: [m for m in decided_models(ds, 'general') if m != 'knn'] for ds in datasets}
    # hybrid_metric_scores.main uses these two conditions at level 1 for the worker.
    required = {(None, None, None)} | set(product(('gaussian', 'outliers'), (1.,), range(repetitions)))
    seen = defaultdict(set)
    coefficients = defaultdict(set)
    candidates = defaultdict(dict)
    sizes = {}
    totals = {}
    for s in _records(path, complete=reduced_search_ids is not None):
        search_identity.check(s, reduced_search_ids, path)
        if reduced_search_ids is not None:
            metric_source.check_definition(s, path)
        ds, fold = s['dataset'], s['fold']
        _require(type(fold) is int and (ds, fold) in expected, 'Unexpected task or fold')
        name = s['hybrid']
        key = (ds, fold, name, s['coefficient'])
        measurement = s['noise_condition'], s['noise_level'], s['repetition']
        _require(measurement in required and measurement not in seen[key], f'Unexpected or duplicate {key}')
        coefficients[ds, fold, name].add(s['coefficient'])
        n = s['n_training_molecules']
        _require(type(n) is int and n > 0 and sizes.setdefault((ds, fold), n) == n,
                 f'Inconsistent molecule count for {key}')
        if reduced_search_ids is not None:
            total = s.get('n_molecules')
            _require(type(total) is int and total > n and totals.setdefault(ds, total) == total,
                     f'Inconsistent number of molecules for {key}')
        single = s.get('provenance_single', False)
        _require(type(single) is bool, f'Invalid single representation for {key}')
        rep = s['provenance_space'] if single else name
        desc = (single, rep, s['feature_kind'], s['n_features'])
        _require(desc[-1] > 0 and candidates[ds, fold].setdefault(name, desc) == desc,
                 f'Inconsistent features for {key}')
        if reduced_search_ids is not None:
            metric_source.checked_inputs(s, path)
        check_metric_score(s)
        seen[key].add(measurement)

    _require(set(candidates) == expected, f'missing scores for {sorted(expected - set(candidates))}')
    for ds in datasets:
        _require(len(set(models[ds])) >= 2, f'Missing downstream models for {ds}')
        # Paper 3 requires each of the five hybrids, even if the recorded
        # count agrees with an incomplete set of scores.
        required_hybrids = set(metric_source.hybrid_names(models[ds]))
        refused = path.with_name(f'{ds}__refused.json')
        _require(not refused.exists() or not json.loads(refused.read_text()), f'Refusals in {refused}')
        counts_path = path.with_name(f'{ds}__counts.json')
        counts = json.loads(counts_path.read_text())
        search_identity.check(counts, reduced_search_ids, counts_path)
        counts.pop('reduced_search_ids', None)
        _require(set(counts) == set(map(str, folds)), f'Wrong fold counts for {ds}')
        # The coefficient limits apply to the full dataset even in a smoke run.
        total = (sum(sizes[ds, f] for f in folds) // (len(folds) - 1) if len(folds) > 1 else None)
        if ds in totals:
            total = totals[ds]
            if len(folds) > 1:
                _require(sum(sizes[ds, f] for f in folds) == total * (len(folds) - 1),
                         f'Wrong training counts across folds for {ds}')
        for f in folds:
            descs = candidates[ds, f]
            present = {name for name, desc in descs.items() if not desc[0]}
            missing = required_hybrids - present
            _require(not missing, f'missing scores for {ds} fold {f} {sorted(missing)}')
            if reduced_search_ids is not None:
                _require(present == required_hybrids,
                         f'Unexpected hybrids for {ds} fold {f} {sorted(present - required_hybrids)}')
                # The base comparison needs ECFP4 and the best other base per model.
                single = {name: desc[1] for name, desc in descs.items() if desc[0]}
                _require(single.get('ecfp4') == 'ecfp4', f'missing scores for {ds} fold {f} ecfp4')
                for model in models[ds]:
                    other = single.get(f'base__{model}')
                    _require(isinstance(other, str) and other.strip() and other != 'ecfp4',
                             f'missing scores for {ds} fold {f} base__{model}')
                _require(len(single) == 1 + len(models[ds]), f'Unexpected base comparison for {ds} fold {f}')
            n_single = sum(d[0] for d in descs.values())
            _require(n_single < len(descs) and counts[str(f)] == {
                'hybrids': len(descs) - n_single, 'single': n_single}, f'Candidate count mismatch for {ds} fold {f}')
            for name, (_, rep, kind, _) in descs.items():
                allowed = set(cliff.coefficients_for(stored, total or sizes[ds, f], rep, kind))
                mandatory = allowed if total else set(cliff.coefficients_for(stored, math.inf, rep, kind))
                actual = coefficients[ds, f, name]
                _require(mandatory <= actual <= allowed, f'Wrong coefficients for {ds} fold {f} {name}')
                for c in actual:
                    _require(seen[ds, f, name, c] == required, f'missing scores for {ds} fold {f} {name} {c}')


def _targets(names):
    _require(Counter(names) == Counter(MOLECULEACE_TARGETS), 'Expected all 30 distinct MoleculeACE targets')


def check_benchmark_target(target, folds):
    """Validate the counts and agreement scores before reusing any MoleculeACE target."""
    try:
        _opig(target, folds)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f'Incomplete MoleculeACE target. {exc}') from exc


def _opig_cutoffs(mad):
    """Cutoffs determined by the rule or the training fold's label deviation."""
    from experiments.noise import cliff_rules as cr

    return {
        'absolute_1': cr.MOLECULEACE_GAP_LOG_UNITS,
        'absolute_2': cr.ABSOLUTE_LOG_UNITS,
        'absolute_2_half_cliffs_dropped': cr.HALF_CLIFF_BAND[1],
        'kramer_noise_floor': cr.KRAMER_NOISE_FLOOR_PKI,
        'mad_1x': mad, 'mad_2x': cr.MAD_MULTIPLE * mad, 'mad_3x': 3 * mad,
    }


def _opig_details(fold):
    """Check the reported cutoffs and any copies of the scores in the summary."""
    from experiments.noise import cliff_rules as cr

    where = f"{fold['target']} fold {fold['fold']}"
    n = fold['n_molecules']

    def percentage(record, field, count):
        if field in record:
            _require(_finite(record[field]) and math.isclose(record[field], 100. * count / n),
                     f'Inconsistent {field} for {where}')

    percentage(fold, 'pct_cliff_molecules_moleculeace', fold['n_cliff_molecules_moleculeace'])
    cutoffs = _opig_cutoffs(fold['label_median_absolute_deviation'])
    scores = {}
    for r in fold['rows']:
        gap, cutoff = r['gap'], r['gap_cutoff_label_units']
        # Only the solved cutoff depends on which pairs are similar. The
        # percentile and mean use all label differences in this training fold.
        if gap != 'solved_target_15pct':
            _require(cutoff == cutoffs.setdefault(gap, cutoff),
                     f'Inconsistent {gap} cutoff for {where}')
        percentage(r, 'pct_cliff_molecules_ours', r['n_ours'])
        scores[r['similarity'], gap] = r
    if 'named_rules' in fold:
        named = fold['named_rules']
        _require(isinstance(named, dict) and named.keys() == cr.RULES.keys(),
                 f'Incomplete named rules for {where}')
        for name, key in cr.RULES.items():
            reported = named[name]
            if key in scores:
                _require(reported == scores[key], f'Inconsistent {name} result for {where}')
            else:
                _require(isinstance(reported, dict) and set(reported) == {'unavailable'}
                         and reported['unavailable'], f'Unexpected {name} result for {where}')


def _opig(target, folds):
    from experiments.noise import cliff_rules as cr

    expected = set(product((s for s, need in cr.SIMILARITY_NEEDS.items() if need == 'smiles'),
                           cr.GAP_CRITERIA))
    _require(not target.get('refused') and not target.get('errors') and not target.get('error')
             and type(target['n_molecules']) is int and target['scope'] == 'per_fold'
             and [v['fold'] for v in target['per_fold']] == folds,
             f"Wrong folds for {target['target']}")
    if len(folds) > 1:
        _require(sum(v['n_molecules'] for v in target['per_fold']) ==
                 (len(folds) - 1) * target['n_molecules'], 'Incomplete MoleculeACE training folds')
    for v in target['per_fold']:
        n, positives = v['n_molecules'], v['n_cliff_molecules_moleculeace']
        _require(v['target'] == target['target'] and v['scope'] == 'per_fold' and not v['errors']
                 and type(v['fold']) is int and type(positives) is int and type(n) is int
                 and type(v.get('n_rows_dropped_unparseable_label', 0)) is int
                 and v.get('n_rows_dropped_unparseable_label', 0) == 0
                 and type(v['n_unique_smiles']) is int and 0 < v['n_unique_smiles'] <= n
                 and _finite(v['label_median_absolute_deviation']) and v['label_median_absolute_deviation'] >= 0
                 and 0 <= positives <= n and 0 < n < target['n_molecules'], 'Invalid MoleculeACE fold')
        _require(Counter((r['similarity'], r['gap']) for r in v['rows']) == Counter(expected),
                 f"Missing or duplicate cliff definitions for {target['target']}")
        similar_by_rule = {}
        for r in v['rows']:
            tp, fp, fn, tn = (r[k] for k in ('both', 'ours_only', 'theirs_only', 'neither'))
            _require(type(r['fold']) is int and r['fold'] == v['fold'] and r['scope'] == 'per_fold'
                     and all(type(r[k]) is int for k in
                             ('n_ours', 'n_theirs', 'n_cliff_molecules_ours', 'n_molecules'))
                     and r['similarity_used_labels'] is False and not r.get('error')
                     and all(type(k) is int and k >= 0 for k in (tp, fp, fn, tn))
                     and tp + fp + fn + tn == r['n_molecules'] == n
                     and tp + fn == positives == r['n_theirs']
                     and tp + fp == r['n_cliff_molecules_ours'] == r['n_ours'],
                     f"Inconsistent cliff classes for {target['target']}")
            # The same similarity rule supplies pairs to every gap criterion.
            # Each cliff pair flags both its molecules, with no self pairs.
            pairs, similar, flagged = r['n_cliff_pairs_ours'], r['n_similar_pairs'], r['n_ours']
            _require(type(pairs) is int and type(similar) is int
                     and 0 <= pairs <= similar <= n * (n - 1) // 2
                     and flagged <= 2 * pairs <= flagged * (flagged - 1)
                     and similar_by_rule.setdefault(r['similarity'], similar) == similar,
                     f"Inconsistent molecule or pair counts for {target['target']} fold {v['fold']}")
            _require(_finite(r['gap_cutoff_label_units']) and r['gap_cutoff_label_units'] >= 0,
                     f"Invalid gap cutoff for {target['target']} fold {v['fold']}")
            denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            expected_scores = {
                'matthews_correlation': (tp * tn - fp * fn) / denominator if denominator else None,
                'recall_of_their_cliffs': tp / (tp + fn) if tp + fn else None,
                'share_of_ours_in_theirs': tp / (tp + fp) if tp + fp else None,
            }
            for key, expected_score in expected_scores.items():
                _require(key in r and (r[key] is None if expected_score is None else
                         type(r[key]) in (float, int) and math.isclose(r[key], expected_score)),
                         f"Missing or inconsistent {key} for {target['target']} fold {v['fold']}")
        _opig_details(v)
    _require(target['rows'] == [r for f in target['per_fold'] for r in f['rows']],
             'Incomplete MoleculeACE summary')
    check_benchmark_indices(target)


def check_benchmark_indices(target):
    """Keep old results readable. New comparisons bind the ordered samples to their scores."""
    from experiments.cliffs import pair_checkpoints

    if 'fold_indices' not in target and '_sha256' not in target:
        return
    indices = target.get('fold_indices')
    _require(isinstance(indices, list) and indices and isinstance(target.get('per_fold'), list)
             and len(indices) == len(target['per_fold'])
             and target.get('_moleculeace_input') and pair_checkpoints.intact(target),
             'Missing or changed MoleculeACE fold indices or scores')
    n = target['n_molecules']
    held_out = set()
    for split, result in zip(indices, target['per_fold']):
        _require(isinstance(split, dict) and type(split.get('fold')) is int
                 and split['fold'] == result['fold'], 'Wrong MoleculeACE fold index')
        train, held = split.get('training_indices'), split.get('held_out_indices')
        _require(isinstance(train, list) and isinstance(held, list)
                 and len(train) == result['n_molecules'] and len(train) + len(held) == n
                 and all(type(i) is int and 0 <= i < n for part in (train, held) for i in part)
                 and len(set(train).union(held)) == n and held_out.isdisjoint(held),
                 f"Invalid MoleculeACE indices for {target['target']} fold {split['fold']}")
        held_out.update(held)
    if len(indices) > 1:
        _require(len(held_out) == n, 'Incomplete MoleculeACE held-out indices')


def moleculeace_views(stored):
    """All saved features plus the requested hybrids, excluding duplicated base names."""
    from experiments.cliffs import settings as cliff
    from experiments.cliffs.binary_hybrid import HYBRID_REP_NAME
    from experiments.papers.check_moleculeace_files import FINGERPRINTS

    views = {*FINGERPRINTS, 'desc'}
    models = stored.get('moleculeace_models')
    _require(models, 'Expected the MoleculeACE hybrid models')
    for kind in cliff.values('hybrid_feature_kinds', stored):
        prefix = HYBRID_REP_NAME[kind]
        views.update(f'{prefix}__{model}' for model in models)
        views.add(prefix if kind == 'bits' else f'{prefix}__similarity')
    requested = cliff.values('representations', stored)
    if requested != 'all' and 'base_1' in requested:
        views.update(('hybrid', 'hybrid__distance1'))
    return views


def check_agreement_target(target, folds, views):
    name = target['target']
    _require([v['fold'] for v in target['per_fold']] == folds, f'Wrong folds for {name}')
    _require(not target.get('refused') and not target.get('errors') and target['rows']
             and {r['fold'] for r in target['rows']} == set(folds)
             and all(r['definition_scope'] == 'per_fold' for r in target['rows']),
             f'Unfinished agreement for {name}')
    for v in target['per_fold']:
        _require(v['definition_scope'] == 'per_fold' and not v.get('hybrids_refused')
                 and views <= set(v['representations']) and v['n_definitions'] > 0
                 and v['n_definitions'] == sum(r['fold'] == v['fold'] for r in target['rows']),
                 f'Incomplete MoleculeACE agreement for {name}')


def _cliff_model_scores(target, folds, views, held):
    from experiments.cliffs.moleculeace_cliff_model import BASELINE_RULES, MODELS

    name = target['target']
    for fold in folds:
        scores = [r for r in target['rows'] if r['fold'] == fold]
        trained = [(r['model'], r['representation']) for r in scores if r['arm'] == 'trained_model']
        rules = [(r['arm'], r.get('held_out_cliff_rule')) for r in scores if r.get('scope') == 'per_fold']
        _require(Counter(trained) == Counter(product(MODELS, views))
                 and Counter(rules) == Counter(product((f'rule:{k}' for k in BASELINE_RULES), held))
                 and sum(r['arm'] == 'majority_class' for r in scores) == 1
                 and len(scores) == len(trained) + len(rules) + 1,
                 f'Incomplete classifiers or held-out rules for {name} fold {fold}')
        for r in scores:
            n, positive = r['n_molecules'], r['n_cliff_molecules']
            _require(r['target'] == name and n > 0 and 0 <= positive <= n
                     and _finite(r['matthews_correlation']) and -1 <= r['matthews_correlation'] <= 1
                     and _finite(r['accuracy']) and 0 <= r['accuracy'] <= 1
                     and (positive in (0, n) or (_finite(r['auroc']) and 0 <= r['auroc'] <= 1)),
                     f'Invalid cliff classifier score for {name} fold {fold}')


def _moleculeace(key, data, folds, *, directory=None, settings=None):
    from experiments.papers import cliff_settings
    _require(data['n_targets'] == 30 and not data.get('targets_failed')
             and not data.get('targets_that_failed'), 'Expected 30 completed MoleculeACE datasets')
    if key == 'build_moleculeace':
        from experiments.papers.check_moleculeace_files import verify_build
        _targets(data['targets'])
        return verify_build(directory, data)
    targets = data['per_target']
    if key == 'cliff_classifier_sweep':
        from experiments.cliffs import cliff_classifier_sweep as sweep, pair_checkpoints
        from experiments.papers.check_moleculeace_files import verify_build

        _require(data.get('complete') is True, 'Incomplete classifier sweep')
        axes = sweep._settings(cliff_settings.read(settings['paper3'], key))
        _require(data['axes'] == axes, 'Different pair classifier settings')
        request = pair_checkpoints.identity(
            sorted(MOLECULEACE_TARGETS), directory / 'moleculeace_benchmark',
            directory / 'moleculeace_reps', axes, None, folds == [0],
            verified_inputs=verify_build(directory))
        _require(all(request['inputs'].values()), 'Missing classifier inputs')
        scopes = data['axes']['pair_training_scope']
        wanted = set(MOLECULEACE_TARGETS) if 'per_target' in scopes else set()
        if 'pooled' in scopes:
            wanted.add('pooled')
        _require(wanted and Counter(t['target'] for t in targets) == Counter(wanted),
                 'Incomplete classifier sweep')
    else:
        _targets(t['target'] for t in targets)
    if key in ('moleculeace_agreement', 'moleculeace_cliff_model', 'opig_moleculeace_cliff_check'):
        _require(data.get('gap_comparison') == '>=', 'Expected inclusive cliff cutoff')
    if key == 'opig_moleculeace_cliff_check':
        _require(data['scope'] == 'per_fold' and data['named_only'] is False, 'Wrong MoleculeACE scope')
    if key == 'moleculeace_agreement':
        _require(data['definition_scopes_run'] == ['per_fold'], 'Wrong agreement scope')
    if key in ('moleculeace_agreement', 'moleculeace_cliff_model'):
        from experiments.cliffs import settings as cliff
        stored = cliff_settings.read(settings['paper3'], key)
        views = moleculeace_views(stored)
        if key == 'moleculeace_cliff_model':
            from experiments.cliffs.moleculeace_cliff_model import BASELINE_RULES, MODELS
            _require(Counter(data['models']) == Counter(MODELS)
                     and Counter(data['baseline_rules']) == Counter(BASELINE_RULES),
                     'Unexpected MoleculeACE models or rules')
            held = cliff.values('held_out_cliff_rule', stored)
    for t in targets:
        name = t['target']
        _require(not t.get('refused') and not t.get('errors'), f'Unfinished target {name}')
        _require({r['fold'] for r in t['rows']} == set(folds), f'Missing scores for {name}')
        if key == 'opig_moleculeace_cliff_check':
            check_benchmark_target(t, folds)
        elif key == 'moleculeace_agreement':
            check_agreement_target(t, folds, views)
        elif key == 'moleculeace_cliff_model':
            _cliff_model_scores(t, folds, views, held)
        elif key == 'cliff_classifier_sweep':
            _require(pair_checkpoints.complete(t, pair_checkpoints.for_target(request, name), name, folds),
                     f'Unverified classifier fits for {name}')
            _targets(t['_identity']['targets'])
            _require(t['_identity'].get('smoke', False) == (folds == [0]), 'Wrong classifier run')
            _require({r['target'] for r in t['rows']} == (
                MOLECULEACE_TARGETS if name == 'pooled' else {name}), 'Missing classifier target names')
    if key == 'opig_moleculeace_cliff_check':
        from experiments.opig_moleculeace_cliff_check import pool

        def summary(records):
            return {(r['fold'], r['similarity'], r['gap']): r for r in records}

        measured = summary(data['pooled'])
        _require(len(measured) == len(data['pooled']) and measured == summary(pool(targets)),
                 'Missing, duplicate or inconsistent MoleculeACE summary')
        from experiments.cliffs import pair_checkpoints
        folder = directory / 'moleculeace_benchmark'
        if settings and 'open' in settings and not settings.get('paper3_smoke'):
            from experiments.papers.moleculeace_check import checked_sources
            _, checked = checked_sources(folder, settings.get('moleculeace_check'))
        else:
            checked = None
        for t in targets:
            path = folder / (t['target'] + '.csv')
            digest = pair_checkpoints._file(path)
            _require(t.get('_moleculeace_input') == digest
                     and (checked is None or checked[path.name] == digest),
                     f'Missing or changed MoleculeACE CSV for {t["target"]}')
    if key in ('moleculeace_agreement', 'moleculeace_cliff_model'):
        from experiments.papers.check_moleculeace_files import verify_build
        current = verify_build(directory)
        for t in targets:
            _require(t.get('_moleculeace_input') == current[t['target']],
                     f'Missing or changed MoleculeACE inputs for {t["target"]}')


def _cliffs(path, name, key, data, folds, settings, reduced_search_ids=None):
    meta = data['meta']
    _require(meta['dataset'] == name and meta.get('gap_comparison') == '>='
             and meta.get('definition_scopes_run') == ['per_fold'], 'Expected inclusive per-fold cliff definitions')
    if reduced_search_ids is not None or 'open' in settings:
        from experiments.cliffs.required import result_settings_mismatch
        from experiments.papers import cliff_settings
        current = cliff_settings.read(settings['paper3'], name)
        why = result_settings_mismatch(key, current, meta)
        if why:
            raise ValueError(f'{name} {key} settings changed. {why}')
    if key == 'cliff_sets':
        import numpy as np

        _require(meta['folds_run'] == folds and not data.get('errors'), 'Incomplete cliff definitions')
        if meta.get('matched_pair_file'):
            _require(path.with_name(f'{name}__matched_pairs.npz').is_file(), 'Missing matched pairs')
        keys = defaultdict(set)
        for r in data['rows']:
            _require(r['definition_scope'] == 'per_fold' and r['key'] not in keys[r['fold']],
                     'Invalid cliff definition')
            keys[r['fold']].add(r['key'])
        _require(set(keys) == set(folds), 'Missing cliff definitions')
        for suffix, field in [('molecule_flags', 'flags'), ('cliff_pairs', 'pairs')]:
            # Check the small key arrays without loading the large pair lists.
            saved = path.with_name(f'{name}__{suffix}.npz')
            with np.load(saved, allow_pickle=False) as z:
                search_identity.check_arrays(z, reduced_search_ids, saved)
                _require(z.get('gap_comparison') == '>=', f'Expected inclusive cutoff in {suffix}')
                for fold in folds:
                    prefix = f'{fold}|per_fold|'
                    _require(prefix + field in z.files and list(z[prefix + 'keys']) == sorted(keys[fold]),
                             f'Incomplete {suffix} for fold {fold}')
        return
    if key == 'definition_agreement':
        pair_count = 0
        pairs = path.with_name(f'{name}__pair_agreement.jsonl')
        for r in _records(pairs):
            search_identity.check(r, reduced_search_ids, pairs)
            _require(r['dataset'] == name and r['fold'] in folds and r['scope'] == 'per_fold',
                     'Invalid pair comparison')
            pair_count += 1
        _require(pair_count == meta['n_pair_comparisons'], 'Missing pair comparisons')
    counts = Counter()
    rows_file = path.with_name(f'{name}__rows.jsonl')
    for r in _records(rows_file):
        search_identity.check(r, reduced_search_ids, rows_file)
        _require(r['dataset'] == name and r['definition_scope'] == 'per_fold',
                 'Wrong dataset or cliff definition scope')
        counts[r['fold']] += 1
    _require(set(counts) == set(folds) and sum(counts.values()) == meta['n_rows'],
             f'Incomplete measurements for {key}')


_SUMMARY_INPUTS = ('s02_hybrid_similarity', 's05_knn_prediction', 's08_optimal_dimension')


def _similarity_files(directory, task):
    """The recorded files must also agree across ARC and HTC mounts."""
    import stat

    saved = {}
    for experiment in _SUMMARY_INPUTS:
        path = Path(directory) / experiment / f'{task}.json'
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f'Expected a regular similarity result at {path}')
        saved[experiment] = [info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    return saved


def similarity_inputs(directory, task, settings, reduced_id):
    """Load the exact three comparisons read by the Papers s09 summary."""
    from experiments.papers import additional_search, s05_distances

    if not reduced_id:
        raise ValueError(f'{task} s09 needs the search ID used by s08')
    files = _similarity_files(directory, task)
    inputs = {}
    original = None
    for experiment in _SUMMARY_INPUTS:
        key = experiment.split('_', 1)[0]
        path = Path(directory) / experiment / f'{task}.json'
        data = json.loads(path.read_text())
        expected = reduced_id if additional_search.mode('paper3', key, task) else None
        if (data.get('reduced_search_id') != expected or data.get('result_status') != 'ok'
                or data.get('skipped')):
            raise ValueError(f'{path} is incomplete or used a different search')
        validate_result(path, task, key, data, settings)
        fp = data.get('input_fingerprint') or {}
        details = _similarity_details(key, data)
        training = (fp.get('labels_hash'), fp.get('groups_hash'), fp.get('n_splits'), details)
        if (training[0] is None or training[2] != settings['n_outer_folds']
                or original is not None and original != training):
            raise ValueError(f'{path} has missing or inconsistent training data')
        original = training
        inputs[experiment] = data
    if files != _similarity_files(directory, task):
        raise ValueError(f'{task} similarity scores changed during the summary')
    from experiments.papers import selected_features
    extra = selected_features.expected(settings, task, 'paper3', 's09')
    if any(details):
        extra['similarity_training_views'] = details
    return inputs, dict(reduced_search_id=reduced_id, similarity_files=files, **extra,
                        s05_settings=inputs['s05_knn_prediction']['paper3_settings'],
                        s05_distances=dict(s05_distances.FORMULAS),
                        **additional_search.importance_identity(task))


def check_s01(task, result, *, data=None, splits=None):
    """Check the training features, held-out correlations and spread across folds."""
    from experiments.papers import augmentation, plan, similarity_scores, training_views

    if task not in plan.PAPER3_DATASETS:
        return
    names = set(augmentation.views_for(task)['general'])
    fitted = names & training_views.RULES.keys()
    records = result.get('folds')
    _require(isinstance(records, list) and records, f'Missing S01 folds for {task}')
    if data is not None:
        _require(len(records) == len(splits), f'Incomplete S01 folds for {task}')
        _require(names <= data['reps'].keys(), f'Incomplete S01 representations for {task}')
        prepared = training_views.prepare(data, {k: data['reps'][k] for k in names})
        training_views.check_direct_inputs(result.get('direct_inputs'), prepared, splits, data, f'{task} S01')
    for i, record in enumerate(records):
        why = f'{task} S01 fold {i}'
        _require(isinstance(record, dict) and record.get('fold') == i
                 and isinstance(record.get('reps'), dict) and set(record['reps']) == names
                 and all(isinstance(rep, dict) for rep in record['reps'].values()),
                 f'Missing representations for {why}')
        training_views.check(record, names, why)
        widths = record.get('training_view_widths', {})
        _require(isinstance(widths, dict) and set(widths) == fitted
                 and all(type(w) is int and w > 0 and record['reps'][k].get('dim') == w
                         for k, w in widths.items()), f'Different feature counts for {why}')
        if data is not None and fitted:
            current = training_views.for_fold(prepared, splits[i][0])
            _require(all(record.get(k) == v for k, v in training_views.fold_details(current).items()),
                     f'Different training features for {why}')
    similarity_scores.s01_result(task, result, names, splits)


def _similarity_records(key, data):
    scores = data['results'] if key == 's10' else data
    if key in ('s05', 's10'):
        return sorted(scores['per_fold'].values(), key=lambda record: record['fold'])
    return scores['folds']


def _similarity_details(key, data):
    return [{field: record[field] for field in
             ('training_views', 'training_view_widths', 'training_inputs') if field in record}
            for record in _similarity_records(key, data)]


def check_similarity_training(task, key, result, *, settings=None, data=None, splits=None):
    """Match each fold to its training features on resume, during audit and before S09."""
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers import augmentation, main_augmentation, plan, selected_features, training_views

    if task not in plan.PAPER3_DATASETS:
        return
    names = set(augmentation.views_for(task)['general'])
    fitted = names & training_views.RULES.keys()
    methods = selected_features.expected(settings or {}, task, 'paper3', key).get(selected_features.FIELD, ())
    if not fitted and not methods:
        return
    try:
        records = _similarity_records(key, result)
        if key == 's08' and methods:
            from experiments.similarity.s08_optimal_dimension import check_summary
            check_summary(result)
        if data is not None:
            from experiments.similarity.similarity_helpers import augmented_training_inputs, fold_training_inputs
            prepared = dict(data, reps=training_views.prepare(data, data['reps']))
            prepared = augmented_training_inputs(prepared, task)
            _require(len(records) == len(splits), f'Incomplete {key} folds for {task}')
        for k, record in enumerate(records):
            why = f'{task} {key} fold {k}'
            _require(record['fold'] == k, f'Different fold for {why}')
            training_views.check(record, names, why)
            widths = record.get('training_view_widths', {})
            inputs = record['training_inputs']
            sources = inputs['sources']
            hashes = [inputs['train_sha256'], inputs['heldout_sha256'], *sources.values()]
            if methods:
                order = inputs['view_order']
                views = inputs['views_sha256']
                _require(isinstance(order, list) and len(order) == len(names)
                         and set(order) == set(views) == names
                         and all(views[v] == sources[v] for v in fitted),
                         f'Different representations for {why}')
                hashes.extend([inputs['labels_sha256'], inputs['groups_sha256'], *views.values()])
                for method in methods:
                    main_augmentation.check_inputs(
                        dict(augmentation=dict(inputs['augmentation'], method=method)), task, method)
            _require(set(widths) == set(sources) == fitted
                     and all(type(w) is int and w > 0 for w in widths.values())
                     and all(re.fullmatch('[a-f0-9]{64}', value) for value in hashes),
                     f'Invalid training inputs for {why}')
            if data is not None:
                _, expected = fold_training_inputs(prepared, *splits[k])
                _require(expected and all(record.get(field) == value for field, value in expected.items()),
                         f'Different training features for {why}')
            # hERG IC50 has a separate search over individual measurements.
            # Its main search uses one mean label per molecule.
            if (settings and 'searches' in settings and settings.get('experiments_search') == 'pruned'
                    and task not in MOLECULE_MEAN_SEARCH_DATASETS):
                from experiments.papers import search_inputs
                saved, _ = search_inputs._saved(settings, task, 'pruned', k)
                _require(saved and saved.get('training_views') == record.get('training_views')
                         and all(saved['widths'][v] == widths[v] and saved['views_sha256'][v] == sources[v]
                                 for v in fitted)
                         and all(saved[field] == inputs[field] for field in ('train_sha256', 'heldout_sha256')),
                         f'Different training inputs from the pruned search for {why}')
                fields = ('labels_sha256', 'groups_sha256', 'view_order', 'views_sha256',
                          'train_sha256', 'heldout_sha256')
                for method in methods:
                    other, _ = search_inputs._saved(settings, task, 'pruned', k, method)
                    _require(other and all(saved[f] == other[f] == inputs[f] for f in fields)
                             and other['augmentation'] == dict(inputs['augmentation'], method=method),
                             f'Different inputs from the {method} search for {why}')
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f'Incomplete training inputs for {task} {key}') from exc


def _similarity(name, key, data, folds, settings):
    if key == 's09':
        # s09 also reports held-out scores that have no entry in the table.
        _require(data['per_dataset'].get(name) and not data.get('error')
                 and all(r['dataset'] == name for r in data['table']),
                 f'Missing similarity summary for {name}')
        from experiments.papers import selected_features
        if data.get(selected_features.FIELD):
            agreement = data['input_agreement'][name]
            _require(agreement['status'] == 'agree' and not agreement['folds_not_compared']
                     and not agreement['disagreements'] and not data['inputs_not_read'][name]
                     and set(_SUMMARY_INPUTS) <= set(data['per_dataset'][name]['rows_by_input']),
                     f'Different similarity inputs for {name}')
        return
    scores = data['results'] if key == 's10' else data
    records = _similarity_records(key, data)
    _require(sorted(r['fold'] for r in records) == folds, f'Incomplete folds for {key}')
    _require(not scores.get('fold_errors') and not any(
        r.get('error') or r.get('failed') or r.get('selection_error') for r in records),
        f'Failed fold for {key}')
    measurements = {'s01': 'reps', 's02': 'comparisons', 's05': 'arms',
                    's08': 'prediction', 's10': 'arms'}
    _require(all(r.get(measurements[key]) for r in records), f'No measurements for {key}')
    if key == 's01':
        check_s01(name, scores)
    else:
        check_similarity_training(name, key, data, settings=settings)
    if key in ('s02', 's05', 's08', 's10'):
        from experiments.papers import similarity_scores
        similarity_scores.check_result(name, key, data, folds)


def validate_result(path, name, key, data, settings, *, reduced_search_ids=None):
    """Raise ValueError for incomplete output. Pass None for the streaming scores file."""
    from experiments.papers import plan
    from experiments.papers.model_limits import validate_model_sizes

    path = Path(path)
    try:
        if key == plan.METRICS:
            return _metrics(path, settings, reduced_search_ids)
        if key == plan.RECOVERY:
            from experiments.papers import metric_source
            return metric_source.verify(path, settings, reduced_search_ids)
        _require(isinstance(data, dict), 'Expected a result object')
        smoke = settings.get('paper3_smoke')
        if name == 'herg_ic50':
            validate_model_sizes(data, name, key, [0] if smoke else range(settings['n_outer_folds']))
        if key in plan.CLIFF_EXPERIMENTS:
            search_identity.check(data.get('input_fingerprint') or {}, reduced_search_ids, path)
        meta = data.get('meta') or {}
        _require(not (meta.get('refused') or data.get('refused')), 'Experiment refused the prediction task')
        if key in plan.CLIFF_EXPERIMENTS or key in plan.PAPER3_EXPERIMENTS['similarity']:
            identity = data.get('prediction_task') or data.get('dataset') or meta.get('dataset')
            if key == 's09' and name in (data.get('per_dataset') or {}):
                identity = identity or name
            _require(identity == name, f'Expected prediction task {name}')
            if data.get('skipped') or data.get('result_status') == 'skipped':
                return
        if key in plan.MOLECULEACE_CHECKS or key == 'opig_moleculeace_cliff_check':
            # moleculeace_agreement.scaffold_folds uses 5 folds independently of the ledger.
            return _moleculeace(key, data, [0] if smoke else list(range(5)),
                                directory=path.parent, settings=settings)
        folds = [0] if smoke else list(range(settings['n_outer_folds']))
        if key == 'opig_activity_cliff_qsar':
            _require(set(data) == set(CHEMBL_PAIRS), 'Expected the three ChEMBL targets')
            for target in CHEMBL_PAIRS:
                _chembl(target, data[target], folds, settings)
        elif key in plan.CLIFF_EXPERIMENTS:
            _cliffs(path, name, key, data, folds, settings, reduced_search_ids)
        elif key in plan.PAPER3_EXPERIMENTS['similarity']:
            from experiments.papers import additional_search, similarity_settings
            if additional_search.uses_importance('paper3', key):
                evidence = data if key == 's09' else data.get('input_fingerprint')
                from experiments.papers import selected_features
                with selected_features.checking(settings, name, 'paper3', key, evidence):
                    additional_search.require_importance(evidence, name)
            if key == 's09' and reduced_search_ids is not None:
                _require(data.get('reduced_search_id') == reduced_search_ids[name]
                         and data.get('similarity_files') == _similarity_files(path.parent.parent, name),
                         f'{name} s09 no longer matches its saved scores')
                similarity_settings.verify(settings, name, 's05', data.get('s05_settings'))
                from experiments.papers import augmentation, s05_distances, training_views
                _require(data.get('s05_distances') == s05_distances.FORMULAS,
                         f'{name} s09 needs the S05 binary and count distance checks')
                if (name in plan.PAPER3_DATASETS and (data.get(selected_features.FIELD) or
                        training_views.RULES.keys() & set(augmentation.views_for(name)['general']))):
                    _, evidence = similarity_inputs(path.parent.parent, name, settings,
                                                    reduced_search_ids[name])
                    _require(data.get('similarity_training_views') == evidence['similarity_training_views'],
                             f'{name} s09 used different training features')
            if key in ('s05', 's10'):
                similarity_settings.verify(settings, name, key, data.get('paper3_settings'))
            _similarity(name, key, data, folds, settings)
        else:
            raise ValueError(f'Unknown Paper 3 experiment {key}')
    except (KeyError, TypeError, AttributeError, OSError) as exc:
        raise ValueError(f'Incomplete {key} result in {path}: {exc}') from exc
