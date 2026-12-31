"""Read the Papers ledger without taking a queue claim or writing files.

    python tests/experiments/papers/audit.py [--run PATH] [--verify]

Status is a snapshot. Verification checks completed view files, saved results
and the search scores for completed folds.
"""
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import json
import math
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import ledger, plan as P
from experiments.papers.paper3_results import MOLECULEACE_TARGETS


# Outline names identify sources. A source can supply several datasets, and a
# dataset can have several prediction tasks. Never count sources as datasets.
SOURCES = {
    'QM9': ('qm9', 'qm9_mu', 'qm9_alpha'),
    'hERG Ki': ('herg_ki',),
    'hERG IC50': ('herg_ic50',),
    'Caco-2': ('caco2',),
    'LogD': ('logd',),
    'Polaris ADME-Fang': ('adme_rlm', 'adme_hlm', 'adme_mdr1'),
    'hERG blocking': ('herg',),
    'ChEMBL': ('chembl_qsar_d2', 'chembl_qsar_fxa', 'chembl_qsar_mpro'),
    'Koenig': ('flab_expression_koenig', 'flab_binding_koenig'),
    'Adams': ('flab_expression_adams', 'flab_binding_adams'),
    'Binding free energy': ('ddg_combined',),
    'AbAgym': ('abagym_EGFR', 'abagym_Ang2'),
    'Ginkgo': ('ginkgo_titer', 'ginkgo_acsins', 'ginkgo_colloidal', 'ginkgo_hic'),
    'CDR3 flexibility': ('cdr_flexibility_h3', 'cdr_flexibility_l3'),
    'Anti-coronavirus binding': ('abcov_kd',),
    'Trastuzumab–HER2': ('tz_her2_binary', 'tz_her2_multiclass'),
    'Antibody humanness': ('humanness_therapeutic',),
    'Nucleotide Transformer Revised': ('nt_H3K27me3', 'nt_H3K4me3', 'nt_H3K9ac',
                                       'nt_H3K9me3', 'nt_promoter_tata'),
    'Genomic Benchmarks': ('gb_human_enhancers_cohn',),
    'Buchwald–Hartwig yield': ('buchwald_hartwig',),
    'Doyle plate run': ('bh_doyle_plates',),
}
STATUSES = ('ok', 'running', 'failed', 'skipped', 'pending')


def _count(n, noun):
    return f"{n} {noun}{'' if n == 1 else 's'}"


class Snapshot(ledger.PapersLedger):
    """Evaluate holds against one saved state. Running units never trigger a Slurm lookup."""

    def unit_runnable(self, unit):
        return unit['status'] != 'running' and super().unit_runnable(unit)

    def front_of_queue_left(self):
        if not hasattr(self, '_front'):
            self._front = super().front_of_queue_left()
        return self._front

    def checkpoint_ready(self):
        if not hasattr(self, '_ready'):
            self._ready = super().checkpoint_ready()
        return self._ready

    def reduced_search_ids(self, name, *, paper3=True):
        if not hasattr(self, '_ids'):
            self._ids = {}
        key = (name, paper3)
        if key not in self._ids:
            self._ids[key] = super().reduced_search_ids(name, paper3=paper3)
        return self._ids[key]

    def reduction_hold(self, request):
        # All units for these prediction tasks use the same settings and folds
        # in this snapshot. Check each shared set of files once.
        if not hasattr(self, '_search_holds'):
            self._search_holds = {}
        key = (tuple(request['datasets']), request.get('use_full_winners', False))
        if key not in self._search_holds:
            self._search_holds[key] = super().reduction_hold(request)
        return self._search_holds[key]

    def step_hold(self, row, step):
        reason = self.hold_reason(row, step)
        if reason:
            return reason
        if step['status'] in ledger.CLOSED:
            return 'step closed with pending units'
        reps = self.stage_of(row, 'reps')
        if (row['kind'] == 'dataset' and step['name'] != 'reps'
                and (not reps or reps['status'] != 'done')):
            return 'waiting for representations'
        if any(not self.stage_of(self.state['rows'].get(ds, {'stages': []}), dep)
               for ds, dep in step.get('after', ())) or not self.after_satisfied(step):
            return 'waiting for required steps'
        if self.waiting_on_search(row, step):
            return 'waiting for required search folds'

    def unit_hold(self, row, step, key):
        reason = self.unit_hold_reason(row, step, key)
        if reason:
            return reason
        deps = self.deps_state(row, step, key)
        if deps != 'ok':
            return f'{deps} on required units'


def _stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _search_stamp(path):
    for suffix in ('-wal', '-journal'):
        side = Path(str(path) + suffix)
        if side.exists() and side.stat().st_size:
            raise ValueError(f'Cannot verify a search with an outstanding SQLite journal at {side}')
    return _stamp(path)


def similarity_tier(name):
    """The writer adds the objective before the optional condition suffix."""
    from experiments.reduced_search import clean_tier
    from kirby.find_best_hybrid import _objective_cache_token
    return clean_tier(name).replace('general', 'general__obj-' + _objective_cache_token('similarity'), 1)


def _pruning_path(path, tier, condition, method='none'):
    from kirby.find_best_hybrid import _search_cache_path

    stem = _search_cache_path(path.stem, tier, method, condition).stem
    return path.parent.parent / 'searches' / (stem + '.pruning.json')


@lru_cache(maxsize=1024)
def _read_pruning_record(report, revision):
    """Cache only the saved values for this file revision."""
    return json.loads(report.read_text())


def _checked_pruning_record(report, title, *, cached=False):
    from kirby.find_best_hybrid import DEFAULT_PRUNING_SCHEDULE

    if (report.parent.is_symlink() or report.is_symlink() or not report.is_file()
            or report.stat().st_nlink != 1):
        raise ValueError(f'Missing or linked {title} pruning record at {report}')
    before = _stamp(report)
    # Files of the same size can change within one filesystem clock tick.
    # Final verification and cost comparisons need the current contents.
    info = _read_pruning_record(report, before) if cached else json.loads(report.read_text())
    # The saved mode stays "calibrated" even when a nested vote rule changes.
    # Compare the current schedule on every lookup, including cached winners.
    if (not isinstance(info, dict)
            or info.get('search') != report.name.removesuffix('.pruning.json')
            or info.get('schedule') != DEFAULT_PRUNING_SCHEDULE
            or info.get('vote_folds') != list(range(DEFAULT_PRUNING_SCHEDULE['vote_folds']))
            or before != _stamp(report)):
        raise ValueError(f'{title} search configurations disagree with the pruning record at {report}')
    return before, info


def pruning_revisions(path, name, method='none'):
    """Keep a cheap record of each verified search when reading the winning budgets."""
    from experiments.papers import full_search_audit
    from experiments.reduced_search import clean_tier

    revisions = []
    condition = clean_tier(name).partition('__cond-')[2] or None
    searches = full_search_audit._searches(name, grids=(None, None))
    for (tier, _), (title, _, _) in searches.items():
        report = _pruning_path(path, tier, condition, method)
        revision, _ = _checked_pruning_record(report, title, cached=True)
        revisions.append((report.name, *revision[1:]))
    return tuple(revisions)


def _pruned_undefined(db, tier, objective, metric, constants, grid, widths, seen, inner_folds):
    """Account for unrankable fits without satisfying any required score."""
    from experiments.papers import saved_search
    from kirby import _undefined_spearman
    from kirby.find_best_hybrid import DEFAULT_PRUNING_SCHEDULE
    from kirby.result_cache import canon

    criteria = dict(tier=tier, objective=objective, aug_strategy=constants['aug_strategy'],
                    rep_subset='all', tune='')
    early, late = set(), set()
    records = {}
    allowed = None
    for record, evidence in _undefined_spearman.read(
            db, criteria, inner_folds=inner_folds,
            vote_folds=min(inner_folds, DEFAULT_PRUNING_SCHEDULE['vote_folds'])):
        if allowed is None:
            allowed = {('all', a, canon(b), i, model, ev, canon(n))
                       for model in grid['models']
                       for a, b, i, ev, n in saved_search._order(grid, widths, model)}
        key = tuple(record[k] for k in ('rep_subset', 'allocation_method', 'budget',
                                        'importance_method', 'model', 'internal_evaluator', 'rep_count'))
        if (record['metric'] != metric or key not in allowed or key in seen or key in records
                or any(record[k] != v for k, v in constants.items())):
            raise ValueError(f'Unexpected or conflicting undefined Spearman for {key}')
        (early if evidence['phase'] == 'pruning' else late).add(key)
        records[key] = {k: val for k, val in evidence.items() if k != 'time_seconds'}
    return early, late, records


def _check_pruned_search(db, path, name, saved, title, tier, objective, metric):
    """Check every surviving configuration without opening any saved models."""
    from experiments.papers import full_search_audit as full, saved_search
    from kirby.find_best_hybrid import _pruned_keys_sha256, _rep_pool_key
    from kirby.result_cache import KEY_COLS, canon

    from experiments.papers import main_augmentation as aug
    grid = saved['distance' if title == 'kNN' else 'general']
    widths = saved['widths']
    method = saved.get('augmentation', {}).get('method', 'none')
    constants = aug.constants(name, method)
    constants.update(labels_hash=saved['labels_hash'], groups_hash=saved['groups_hash'],
                     rep_pool=_rep_pool_key([(k, (w,)) for k, w in widths.items()]))
    # Use _run_search's key order. A matched evaluator may already be
    # explicit. Any count above the number of available views means all views.
    allowed = {('all', a, canon(b), i, model, ev, canon(n))
               for model in grid['models']
               for a, b, i, ev, n in saved_search._order(grid, widths, model)}
    required = {(model, int(b)) for model in grid['models'] for b in grid['budgets']}
    seen = set()
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    # A pruning vote has its own rep_subset, early scores and no blueprint.
    # Neither require a completed fit for a vote nor let one replace a fit.
    query = f"""SELECT {','.join(KEY_COLS)}, score_mean, score_std, ranking_metric,
                       fold_scores_json, n_features, metrics_json, length(blueprint)>0 AS has_blueprint
                FROM results WHERE tier=? AND objective=? AND rep_subset='all'
                AND aug_strategy=? AND tune=''"""
    for row in cursor.execute(query, (tier, objective, method)):
        key = tuple(row[k] for k in ('rep_subset', 'allocation_method', 'budget',
                                     'importance_method', 'model', 'internal_evaluator', 'rep_count'))
        if key not in allowed or key in seen:
            raise ValueError(f'{title} search has an unexpected or duplicate configuration {key}')
        if any(row[k] != v for k, v in constants.items()):
            raise ValueError(f'{title} scores disagree with the saved search inputs or settings in {path}')
        try:
            count = full._scores(row, metric)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f'{title} search {key} has invalid scores or blueprint. {exc}') from exc
        if count != saved['inner_folds']:
            raise ValueError(f"{title} search {key} covers {count} inner folds. "
                             f"Expected {saved['inner_folds']} inner folds")
        required.discard((row['model'], int(row['budget'])))
        seen.add(key)
    if required:
        raise ValueError(f'Missing {title} search scores at budgets in features '
                         f'{sorted(required)} with {metric} in {path}')

    # The writer records the requested set before consuming any cached
    # scores, including on resume and when no settings were dropped.
    report = _pruning_path(path, tier, saved['condition'], method)
    before, info = _checked_pruning_record(report, title)
    early, late, _ = _pruned_undefined(
        db, tier, objective, metric, constants, grid, widths, seen, saved['inner_folds'])
    seen.update(late)
    if (info.get('undefined_spearman', 0) != len(early)
            or info.get('undefined_sha256') != (_pruned_keys_sha256(early) if early else None)
            or info.get('configs_before') != len(allowed)
            or info.get('configs_after') != len(seen)
            or info.get('survivors_sha256') != _pruned_keys_sha256(seen)
            or before != _stamp(report)):
        raise ValueError(f'{title} search configurations disagree with the pruning record at {report}')


def verify_search_scores(settings, name, step, key):
    """Check the scores in place and return any required restriction on views."""
    from experiments._shared import DISTANCE_BUDGETS, FULL_BUDGETS
    from experiments.dataset_policy import similarity_objective_undefined
    from kirby.find_best_hybrid import _objective_metric_name, _rep_pool_key
    from experiments.decided_grid import decided_models
    from experiments.reduced_search import clean_tier
    from experiments.reduction_record import source_path
    from kirby.result_cache import ALL_COLS
    from kirby.registry import require

    if step not in P.SEARCH_STEPS or name not in P.PAPER2_DATASETS:
        raise ValueError('Expected a Papers vector search')
    from experiments.papers import main_augmentation as aug
    fold, method = aug.parse(settings, name, step, key)
    n = settings['n_outer_folds']
    cache = aug.cache(settings, step[len('search_'):], method)
    if step == 'search_full' and require(name).metric == 'auc':
        raise ValueError('Unverified historical AUROC predictions. Inspect with audit --full-searches.')
    path = source_path(cache, name, n, fold)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f'Cannot verify a linked result database at {path}')
    before = _search_stamp(path)
    saved, filters = None, {}
    if step in P.ACTIVE_SEARCH_STEPS:
        from experiments.papers import search_inputs
        if step in ('search_fast', 'search_pruned'):
            reason = ledger.search_settings_hold(settings, step[len('search_'):])
            if reason:
                raise ValueError(reason)
        saved, marker = search_inputs._saved(settings, name, step[len('search_'):], fold, method)
        if not saved:
            raise ValueError(f'Missing search inputs at {marker}')
        if step == f'search_{P.REPS_EXCLUDED_SEARCH}':
            # The standalone and pretraining searches can share a namespace.
            # Use the same identity as saved_search.read_search in all three checks.
            filters['rep_pool'] = _rep_pool_key([(k, (w,)) for k, w in saved['widths'].items()])
    task = P.dataset_info(name)[1]
    metric = require(name).metric
    general = clean_tier(name)
    distance = general.replace('general', 'general_distance', 1)
    models = decided_models(name)
    # The pruned check uses the saved model list and the configurations
    # selected for all folds. Other searches check similarity by budget
    # here, with separate full coverage checks for fast and pretraining.
    searches = [
        ('general', general, 'predictive', metric, models, FULL_BUDGETS),
        ('kNN', distance, 'predictive', metric, ['knn'], DISTANCE_BUDGETS),
    ]
    if similarity_objective_undefined(name) is None:
        searches.append(('similarity', similarity_tier(name), 'similarity',
                         _objective_metric_name('similarity'), [None], FULL_BUDGETS))
    # mode=ro alone can create SQLite shared memory files beside a WAL database.
    uri = path.resolve().as_uri() + '?mode=ro&immutable=1'
    recorded = []
    with closing(sqlite3.connect(uri, uri=True)) as db:
        actual = {r[1] for r in db.execute('PRAGMA table_info(results)')}
        missing = sorted(set(ALL_COLS).difference(actual))
        if missing:
            raise ValueError(f'Missing search fields {missing} in {path}. Preserve this database.')
        source = None
        for title, tier, objective, metric_name, names, budgets in searches:
            if step == 'search_pruned':
                _check_pruned_search(db, path, name, saved, title, tier, objective, metric_name)
                continue
            expected = {(model, int(b)) for model in names for b in budgets}
            seen = set()
            inner_counts = set()
            identity = None
            other_views = None
            records = db.execute(
                "SELECT model, budget, score_mean, fold_scores_json, n_folds, rep_pool, "
                "labels_hash, groups_hash, cv_splitter_id, rep_factories_id FROM results "
                "WHERE tier=? AND objective=? AND aug_strategy=? "
                "AND rep_subset='all' AND seed='42' AND task_type=? AND metric=? "
                "AND input_kind='V' AND tune=''",
                (tier, objective, method, task, metric_name))
            for model, budget, score, scores, *signature in records:
                if filters and signature[1] != filters['rep_pool']:
                    other_views = signature[1]
                    continue
                pair = (None if objective == 'similarity' else model), int(budget)
                if pair not in expected or score is None or not math.isfinite(score):
                    continue
                if identity is None:
                    identity = signature
                    if source is None:
                        source = identity[2:4]
                    if source != identity[2:4]:
                        raise ValueError(f'{title} search uses different labels or groups in {path}')
                    representations = dict(ast.literal_eval(identity[1]))
                    if not representations:
                        raise ValueError(f'Missing representation names in {path}')
                    recorded.append((title, representations, tuple(map(str, identity[2:4])),
                                     inner_counts))
                elif identity != signature:
                    raise ValueError(f'Mixed labels, groups, folds or representations in {path}')
                if pair in seen and step != f'search_{P.REPS_EXCLUDED_SEARCH}':
                    continue
                values = json.loads(scores or '[]')
                if (isinstance(values, list) and 2 <= len(values) <= int(identity[0]) and
                        all(type(v) in (float, int) and math.isfinite(v) for v in values)):
                    seen.add(pair)
                    inner_counts.add(len(values))
            if not seen or expected - seen:
                missing = (sorted(b for _, b in expected - seen) if objective == 'similarity'
                           else sorted(expected - seen))
                detail = ''
                if not seen and other_views:
                    other = dict(ast.literal_eval(other_views))
                    excluded = sorted(set(P.REPS_EXCLUDED_REPS).intersection(other))
                    if excluded:
                        detail = f'. Excluded representations {excluded} belong to another search'
                raise ValueError(f'Missing {title} search scores at budgets in features '
                                 f'{missing} with {metric_name} in {path}{detail}')
        if step == 'search_fast':
            from experiments.papers import full_search_audit
            # _saved validated the general and distance lists against the
            # current fast settings. Apply the unpruned checks to both and
            # to similarity where defined, without reading pickled objects.
            grids = full_search_audit._searches(name, grids=(saved['general'], saved['distance']))
            db.row_factory = sqlite3.Row
            issues = set()
            _, _, _, observed = full_search_audit._read(db, name, grids, issues, method=method)
            if any(observed[k] != saved[k] for k in observed):
                issues.add('scores disagree with the saved search inputs')
            if issues:
                raise ValueError(f'Invalid fast search at {path}. ' + '. '.join(sorted(issues)))
    if saved is not None:
        for title, widths, hashes, inner_counts in recorded:
            if widths != saved['widths'] or hashes != (saved['labels_hash'], saved['groups_hash']):
                raise ValueError(f'{title} scores disagree with the saved search inputs at {marker}')
            if inner_counts != {saved['inner_folds']}:
                raise ValueError(f"{title} scores cover {sorted(inner_counts)} inner folds. "
                                 f"Expected {saved['inner_folds']} inner folds from {marker}")
    if _search_stamp(path) != before:
        raise ValueError('Search changed during verification')
    return filters


def _check_excluded_searches(db, task, source, reps):
    """Require the same settings and complete inner scores in all three searches."""
    from experiments.dataset_policy import similarity_objective_undefined
    from experiments.papers import full_search_audit, saved_search, search_inputs
    from experiments.reduced_search import clean_tier
    from kirby.find_best_hybrid import _objective_metric_name
    from kirby.result_cache import canon

    general, distance = search_inputs.expected_grid(task, 'full')
    searches = [('general', clean_tier(task), 'predictive', source.metric, general),
                ('kNN', clean_tier(task).replace('general', 'general_distance', 1),
                 'predictive', source.metric, distance)]
    if similarity_objective_undefined(task) is None:
        # _run_search keeps the model and evaluator in each key even though
        # the similarity objective skips the final model fit.
        searches.append(('similarity', similarity_tier(task), 'similarity',
                         _objective_metric_name('similarity'), general))
    constants = full_search_audit._constants(task)
    for field in ('labels_hash', 'groups_hash', 'rep_pool'):
        constants[field] = source.identity[field]
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    for title, tier, objective, metric, grid in searches:
        missing = {(model, a, canon(b), i, ev, canon(n))
                   for model in grid['models']
                   for a, b, i, ev, n in saved_search._order(grid, reps, model)}
        where = dict(constants, tier=tier, objective=objective, metric=metric)
        query = ('SELECT model, allocation_method, budget, importance_method, '
                 'internal_evaluator, rep_count, metric, ranking_metric, score_mean, score_std, '
                 'fold_scores_json, length(blueprint)>0 AS has_blueprint FROM results WHERE '
                 + ' AND '.join(k + '=?' for k in where))
        for record in cursor.execute(query, tuple(where.values())):
            key = record[:6]
            if key not in missing:
                raise ValueError(f'{title} search has an unexpected or duplicate configuration {key}')
            missing.remove(key)
            try:
                count = full_search_audit._scores(record, metric)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f'{title} search {key} has invalid scores or blueprint. {exc}') from exc
            if count != len(source.scores[0].folds):
                raise ValueError(f'{title} search {key} covers {count} inner folds')
        from kirby import _undefined_spearman
        for record, evidence in _undefined_spearman.read(
                db, where, inner_folds=len(source.scores[0].folds)):
            key = tuple(record[field] for field in (
                'model', 'allocation_method', 'budget', 'importance_method', 'internal_evaluator', 'rep_count'))
            if key not in missing or evidence['phase'] != 'all':
                raise ValueError(f'{title} search has a conflicting undefined configuration {key}')
            missing.remove(key)
        if missing:
            raise ValueError(f'{title} search has {len(missing)} missing configurations')


def complete_general(settings, task, step, key):
    """Require the entire unpruned general grid before accepting a completed fold."""
    from experiments.papers import saved_search
    from experiments.reduction_record import source_path, standard_grid, standard_search
    from experiments.reduced_search import clean_tier
    from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM
    from kirby.registry import require
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS, _distance_identity_token

    if step not in ('search_full', 'search_' + P.REPS_EXCLUDED_SEARCH):
        raise ValueError('Expected an unpruned full search')
    search = step[len('search_'):]
    why = ledger.search_settings_hold(settings, search)
    if why:
        raise ValueError(why)
    fold = P.SEARCH_UNIT_RE.fullmatch(key)
    if task not in P.PAPER2_DATASETS or not fold or not 0 <= int(fold[1]) < settings['n_outer_folds']:
        raise ValueError('Invalid prediction task or fold')
    cache = ledger.search_cache(settings, search)
    if step == 'search_full' and require(task).metric == 'auc':
        raise ValueError('Unverified historical AUROC predictions. Inspect with audit --full-searches.')
    path = source_path(cache, task, settings['n_outer_folds'], int(fold[1]))
    if any(p.is_symlink() for p in (path, path.parent, path.parent.parent)):
        raise ValueError(f'Linked search database at {path}')
    revision = _search_stamp(path)
    filters = verify_search_scores(settings, task, step, key)
    grid = standard_grid(task)
    source = standard_search(path, task, grid, verify_only=True, filters=filters)
    task_spec = require(task)
    expected = dict(task_type=task_spec.task_type, metric=task_spec.metric, seed='42',
                    n_folds=str(DEFAULT_N_FOLDS), input_kind='V', cv_splitter_id='',
                    rep_factories_id='', aug_names='()', distance_metric=_distance_identity_token())
    wrong = [k for k, v in expected.items() if source.identity.get(k) != v]
    if wrong:
        raise ValueError(f'Unexpected search settings {wrong}')
    reps = ast.literal_eval(source.identity['rep_pool'])
    names = set(DATASET_REPS[REP_LIST_FROM.get(task, task)]['general'])
    if search == P.REPS_EXCLUDED_SEARCH:
        names.difference_update(P.REPS_EXCLUDED_REPS)
    if (not names or set(dict(reps)) != names or len(reps) != len(names)
            or any(type(width) is not int or width <= 0 for _, width in reps)):
        raise ValueError('Search views differ from the plan')
    saved_search._check_grid(source, grid, reps, path, task=task)
    # Read the scores and lengths without unpickling stored networks.
    records = defaultdict(list)
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        if search == P.REPS_EXCLUDED_SEARCH:
            _check_excluded_searches(db, task, source, reps)
        query = ("SELECT model, score_mean, budget, allocation_method, importance_method, "
                 "internal_evaluator, rep_count, length(blueprint), fold_scores_json FROM results WHERE tier=? "
                 "AND objective='predictive' AND rep_subset='all' AND aug_strategy='none' AND tune=''")
        params = [clean_tier(task)]
        if filters:
            query += " AND rep_pool=?"
            params.append(filters['rep_pool'])
        for model, value, budget, allocation, importance, evaluator, count, size, scores in db.execute(query, params):
            if not size:
                raise ValueError(f'Missing {model} blueprint')
            values = json.loads(scores)
            if not math.isclose(value, math.fsum(values) / len(values), abs_tol=1e-14):
                raise ValueError(f'Inconsistent {model} mean and inner scores')
            choice = (value, int(budget), allocation, importance)
            if search == P.REPS_EXCLUDED_SEARCH:
                # Pretraining must match the whole winning configuration, including
                # the evaluator and the number of views requested before selection.
                choice += (evaluator, int(count) if count else None)
            records[model].append(choice)
    if set(records) != set(grid['models']) or _search_stamp(path) != revision:
        raise ValueError(f'Unexpected models or changed search in {path}')
    choose = min if task_spec.lower_is_better else max
    best = {model: choose(r[0] for r in scores) for model, scores in records.items()}
    return {m: frozenset(r for r in scores if r[0] == best[m])
            for m, scores in records.items()}, frozenset(names)


def _expected(row, settings):
    """Mirror the step subset in make_smoke. A worker smoke keeps all folds."""
    chosen = 'search_' + str(settings.get('experiments_search'))
    for step in row['stages']:
        name = step['name']
        if settings.get('paper3_smoke'):
            if name == chosen:
                yield name, {k for k in step['units'] if k.split('__')[0] == P.SEARCH_UNIT.format(fold=0)}
                continue
            if name not in ('reps', 'paper3'):
                continue
        yield name, set(step['units'])


def _coverage(tasks, settings, errors):
    smoke = settings.get('worker_smoke') or settings.get('paper3_smoke')
    if not tasks:
        errors.append('No prediction tasks in the ledger')
    for number, names in ((2, P.PAPER2_DATASETS), (3, P.PAPER3_DATASETS)):
        present = tasks.intersection(names)
        print(f'Paper {number} has {len(present)} of {len(names)} vector prediction tasks in this run.')
        if not smoke and set(names) - tasks:
            errors.append(f"Paper {number} missing prediction tasks {', '.join(sorted(set(names) - tasks))}")
    shared = tasks.intersection(P.PAPER3_DATASETS)
    print(f"{_count(len(shared), 'prediction task')} shared by both papers. "
          f"{_count(len(tasks), 'distinct prediction task')} in this run.")
    identifiers = {target.rsplit('_', 1)[0] for target in MOLECULEACE_TARGETS}
    print(f'MoleculeACE has {len(MOLECULEACE_TARGETS)} prediction tasks for {len(identifiers)} '
          'distinct ChEMBL identifiers outside the main counts.')
    print('Source name | Prediction tasks present')
    for label, names in SOURCES.items():
        present = [name for name in names if name in tasks]
        if present:
            print(f"{label} | {', '.join(present)}")
    if tasks.difference(*SOURCES.values()):
        errors.append('Missing source names for prediction tasks in this run')


def _verify_plan(current, tasks, settings, errors, *, allow_earlier_cliffs=False):
    from experiments.papers.search_start import predates_reduced_comparisons
    earlier = predates_reduced_comparisons(current, settings)
    if earlier and tasks and not settings.get('paper3_smoke'):
        print('Reduced comparisons are absent from this earlier plan. Preview with extend --all --dry-run.')
    elif (not settings.get('paper3_smoke') and tasks and not earlier
          and type(settings.get('open', {}).get(P.REDUCED_STEP)) is not bool):
        errors.append('Expected open.reduced_check to be true or false for the planned comparisons')
    from experiments.papers import paper2_comparisons
    expected = dict(P.comparison_rows(tasks))
    expected.update(paper2_comparisons.rows(tasks, settings))
    expected.update(P.sweep_rows(settings))
    if settings.get('paper3_smoke') and 'opig:opig_moleculeace_cliff_check' in expected:
        for key in P.MOLECULEACE_CHECKS:
            expected['cross:' + key] = {'stages': [{'name': 'paper3', 'units': {key: {}}}]}
    for name in sorted(tasks):
        try:
            expected[name] = P.build_row(name, settings=settings)
        except Exception as exc:
            errors.append(f'{name} plan unavailable. {exc}')
    absent = {}
    if allow_earlier_cliffs:
        from experiments.papers import early_experiments
        absent = early_experiments.unplanned_cliffs(current, settings, expected)
        if absent:
            print(f'Earlier Paper 3 plan | {sum(map(len, absent.values()))} later cliff calculations '
                  'absent. Preview extend --all --dry-run before opening Paper 3 in full.')
    for name, plan in expected.items():
        row = current.state['rows'].get(name)
        if not row:
            errors.append(f'Missing comparison {name}')
            continue
        for step, keys in _expected(plan, settings):
            if earlier and step == P.REDUCED_STEP:
                continue
            if step == 'paper3' and name in absent:
                keys = keys - absent[name]
            actual = current.stage_of(row, step)
            if not actual and keys:
                errors.append(f'{name} missing step {step}')
            elif actual and keys - actual['units'].keys():
                missing = sorted(keys - actual['units'].keys())
                errors.append(f"{name} {step} missing {_count(len(missing), 'unit')} including {', '.join(missing[:5])}")
            if actual and actual['units'].keys() - keys:
                extra = sorted(actual['units'].keys() - keys)
                errors.append(f"{name} {step} unexpected {_count(len(extra), 'unit')} including {', '.join(extra[:5])}")


def _early_inputs(result, key, names, folds):
    """Keep repeated measurements for C01, C04 and S01, including hERG IC50."""
    info = result['_meta'] if key == 'c01' else result
    saved = info['direct_inputs']
    source = result['input_fingerprint']
    if (any(saved[field] != source[field] for field in ('labels_hash', 'groups_hash'))
            or type(source['n_samples']) is not int or source['n_samples'] <= 0
            or len(saved['splits']) != folds):
        raise ValueError('Missing or conflicting input records')
    fixed = {k: saved[k] for k in ('labels_sha256', 'groups_sha256', 'views_sha256',
                                   'labels_hash', 'groups_hash')}
    fixed['n_samples'] = source['n_samples']
    learned = {}
    for name in names:
        if key == 'c01':
            entries = result[name]['profiles_by_fold']
        elif key == 'c04':
            entries = result['per_fold']
        else:
            entries = result['folds']
        if len(entries) != folds:
            raise ValueError('Incomplete training features')
        for i, entry in enumerate(entries):
            size = entry['reps'][name]['dim'] if key == 's01' else entry['training_view_widths'][name]
            learned[i, name] = entry['training_views'][name], size
    return fixed, saved['splits'], learned


def _compare_early(current, name, key, result):
    """Compare completed experiments during reporting without delaying their workers."""
    from experiments.papers import augmentation, full_check, training_views

    if current.state is None:
        current.load()
    row = current.row(name)
    settings = current.settings(False)
    names = training_views.RULES.keys() & set(augmentation.views_for(name)['general'])

    def count(exp):
        return 1 if exp == 's01' and settings.get('paper3_smoke') else settings['n_outer_folds']

    for other, step in (('c01', 'paper2'), ('c04', 'paper2'), ('s01', 'paper3')):
        stage = current.stage_of(row, step)
        if key == other or not stage or stage['units'].get(other, {}).get('status') != 'ok':
            continue
        error = f'Check {name} inputs for {key} and {other}'
        path = P.result_file(current.root, step, name, other)
        full_check._plain(current.root, path)
        before = _stamp(path)
        saved = json.loads(path.read_text())
        if (not isinstance(saved, dict) or before != _stamp(path)
                or saved.get('result_status') not in (None, 'ok') or saved.get('skipped')):
            raise ValueError(f'{error}. Invalid or changed result in {path}')
        try:
            task = saved.get('prediction_task') or saved.get('dataset') or (saved.get('meta') or {}).get('dataset')
            if task != name:
                raise ValueError(f'Expected {name} in {path}')
            left, first, learned = _early_inputs(result, key, names, count(key))
            right, second, other_learned = _early_inputs(saved, other, names, count(other))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{error}. {exc}') from exc
        mismatch = [field for field in left if left[field] != right[field]]
        if mismatch:
            raise ValueError(f'{error}. Different {", ".join(mismatch)}')
        # A Paper 3 smoke check covers only the first fold.
        for i, (one, two) in enumerate(zip(first, second)):
            if one != two:
                raise ValueError(f'{error}. Different training or held-out samples on fold {i}')
            for view in names:
                if learned[i, view] != other_learned[i, view]:
                    raise ValueError(f'{error}. Different training features for {view} on fold {i}')


def checked_result(current, name, step, key, *, sweep_fits=None, measurements=None, report_skipped=False):
    """Read the exact result accepted by the audit before reporting scores."""
    path = P.result_file(current.root, step, name, key)
    before = _stamp(path)
    if step == P.model_sweep.STEP and sweep_fits is not None:
        task = name.removeprefix(P.model_sweep.PREFIX)
        if task == name or key not in sweep_fits:
            raise ValueError(f'No matching initial model sweep settings for {task} {key}')
        result = json.loads(path.read_text())
        P.model_sweep._check(result, task, key, sweep_fits[key])
        if measurements is None:
            from experiments.papers.sweep_measurements import Measurements
            one = Measurements(current.root, task, current.settings(False), sweep_fits)
            one.check(result)
            one.finish()
        else:
            measurements.check(result)
    else:
        result = current.read_result(path, name, step, key)
    skipped = result.get('skipped') or result.get('result_status') == 'skipped'
    if skipped:
        if not report_skipped:
            raise ValueError('Saved result disagrees with ledger status ok')
    elif result.get('result_status') not in (None, 'ok'):
        raise ValueError('Saved result disagrees with ledger status ok')
    elif (step, key) in (('paper2', 'c01'), ('paper2', 'c04'), ('paper3', 's01')):
        _compare_early(current, name, key, result)
    if before != _stamp(path):
        raise ValueError('Result changed during verification')
    return result


def _verify_views(current, task):
    """Check completed builds without loading samples or repairing missing files."""
    from experiments.papers import representation_cache as views, resources

    row = current.row(task)
    stage = current.stage_of(row, 'reps')
    if stage['status'] != 'done':
        raise ValueError(f"Representation build is {stage['status']}")
    settings = current.settings(False)
    reps = Path(settings['cache_dir']) / 'rep_cache'
    if reps.is_symlink():
        raise ValueError(f'Unverified views in the shared directory at {reps}. '
                         'Use audit --representations to check the original build records.')
    missing, linked = resources.check_view_files(settings, task)
    if missing:
        folder = reps / views.folder_name(task)
        paths = [views.ENTROPY_INPUTS if name == views.ENTROPY_VIEW else name + '.npy'
                 for name in missing]
        raise ValueError(f'Missing views in {folder} | {", ".join(paths)}')
    for search in row['stages']:
        name = search['name']
        if name in P.ACTIVE_SEARCH_STEPS and search['units']:
            views._check_link(reps, ledger.search_cache(settings, name[len('search_'):]))
    print(f"{task} | {_count(len(views.required_views(task)), 'view')} | {_count(len(linked), 'linked view')}")


def _verify_unit(current, name, step, key):
    if step == 'reps':
        _verify_views(current, name)
    elif step == f'search_{P.REPS_EXCLUDED_SEARCH}':
        from experiments.papers.pretraining_ready import inspect_fold
        match = P.SEARCH_UNIT_RE.fullmatch(key)
        if not match:
            raise ValueError(f'Unexpected search key {key}')
        inspect_fold(current.settings(False), name, int(match[1]))
    elif step == 'search_full':
        complete_general(current.settings(False), name, step, key)
    elif step in P.SEARCH_STEPS:
        verify_search_scores(current.settings(False), name, step, key)
        if step == 'search_pruned':
            from experiments.papers import pruned_winners
            from experiments.papers import main_augmentation as aug
            fold, method = aug.parse(current.settings(False), name, step, key)
            pruned_winners.bound_inputs(current.root, current.settings(False), name, fold, method=method)
            pruned_winners.load(current.root, current.settings(False), name, fold, method=method, verify=True)
    elif step in P.RESULT_STEPS:
        checked_result(current, name, step, key)
    else:
        return False
    return True


def _report(current, verify, errors):
    settings = current.settings(False)
    rows = current.state['rows']
    tasks = {name for name, row in rows.items() if row['kind'] == 'dataset'}
    if P.model_sweep.SMOKE in settings:
        name, key = P.model_sweep.check_smoke(current, settings)
        print(f'Isolated model check | {name} | {key} | debug output only')
    elif 'moleculeace_check' in settings:
        from experiments.papers import moleculeace_check
        moleculeace_check.check_plan(current, settings)
        print(f'Isolated MoleculeACE check | {len(MOLECULEACE_TARGETS)} targets | debug output only')
    else:
        _coverage(tasks, settings, errors)
    if verify:
        _verify_plan(current, tasks, settings, errors)
    totals, holds = defaultdict(Counter), defaultdict(Counter)
    failed, invalid = [], set()
    verified = set()
    for name, row in rows.items():
        first_data = None
        for step in row['stages']:
            title = step['name']
            counts = totals[title]
            reason = None
            review = None
            sweep_fits = measurements = None
            for key, unit in step['units'].items():
                status = unit['status']
                counts[status] += 1
                if status == 'pending':
                    try:
                        if reason is None:
                            reason = current.step_hold(row, step) or ''
                        why = reason or current.unit_hold(row, step, key)
                        if why:
                            holds[title][why] += 1
                    except Exception as exc:
                        why = f'Cannot check hold. {exc}'
                        holds[title][why] += 1
                        errors.append(f'{name} {title} {key} {why}')
                elif status == 'failed':
                    failed.append(f"{name} {title} {key} | job {unit.get('job') or 'unknown'} | "
                                  f"{unit.get('error') or 'no saved reason'} | log {unit.get('log') or 'unknown'}")
                elif status == 'ok':
                    label = f'{name} {title} {key}'
                    if current.first_noise(title, key):
                        training = unit.get('noise_training')
                        if (not unit.get('verified_fold0') or not training or not current.first_files_current(name, key, unit)):
                            path = P.result_file(current.root, title, name, key)
                            errors.append(f'{label} unverified fold 0 or changed files for {path}')
                            invalid.add((name, title, key))
                        elif current.unit_exp(key) in P.PAPER3_FULL_GRID_NOISE:
                            if first_data is None:
                                first_data = (key, training)
                            elif first_data[1] != training:
                                errors.append(f'{label} labels, groups or split count disagree with {first_data[0]}')
                                invalid.update(((name, title, first_data[0]), (name, title, key)))
                    if verify and (name, title, key) not in invalid:
                        try:
                            if review is None:
                                review = P.model_sweep.decision_hold(current, row, title, settings) or ''
                            if review:
                                raise ValueError(review)
                            if title == P.model_sweep.STEP:
                                # Rebuild from settings once per task and report. Still read
                                # and verify every file, including changes during this check.
                                if sweep_fits is None:
                                    task = name.removeprefix(P.model_sweep.PREFIX)
                                    from experiments.papers.sweep_measurements import Measurements
                                    sweep_fits = P.model_sweep.units(task, settings)
                                    measurements = Measurements(current.root, task, settings, sweep_fits)
                                checked_result(current, name, title, key, sweep_fits=sweep_fits,
                                               measurements=measurements)
                            elif not _verify_unit(current, name, title, key):
                                raise ValueError('No verification available for this step')
                            verified.add((name, title, key))
                        except Exception as exc:
                            errors.append(f'{label} {exc}')
                            invalid.add((name, title, key))
                elif status not in STATUSES:
                    errors.append(f'{name} {title} {key} unknown unit status')
            if measurements is not None:
                for key, why in measurements.report_conflicts().items():
                    record = (name, title, key)
                    if record in verified:
                        verified.remove(record)
                        invalid.add(record)
                        errors.append(f'{name} {title} {key} {why}')
    print('Step | ok | running | failed | skipped | pending | held among pending')
    for name, counts in totals.items():
        numbers = ' | '.join(str(counts[s]) for s in STATUSES)
        print(f'{name} | {numbers} | {sum(holds[name].values())}')
        for why, count in holds[name].most_common():
            print(f"  {_count(count, 'unit')} held. {why}")
    for failure in failed:
        print('Failed', failure)
    checkpoint = tasks.intersection(P.CHECKPOINT)
    if settings.get('worker_smoke'):
        print('Smoke run. All worker results are for debugging only.')
    elif settings.get('paper3_smoke'):
        print('Smoke run. Fold 0 results are for debugging only.')
    else:
        complete = current.checkpoint_ready() and not any(
            name in checkpoint and step == 'paper3' and current.unit_exp(key) in P.PAPER3_FULL_GRID_NOISE
            for name, step, key in invalid)
        print('Representative fold 0 results ' + ('complete in the ledger.' if complete else 'incomplete.'))
    for name in P.CHECKPOINT:
        if name in checkpoint:
            keys = P._paper3_noise_units(name, P.PAPER3_FULL_GRID_NOISE)
            saved = (current.stage_of(rows[name], 'paper3') or {}).get('units', {})
            done = sum(saved.get(k, {}).get('status') == 'ok' and bool(saved[k].get('verified_fold0'))
                       and bool(saved[k].get('reduced_search_id'))
                       and (name, 'paper3', k) not in invalid for k in keys)
            print(f'  {name} fold 0 has {done} of {len(keys)} verified units.')
    if verify:
        # A later fold can reveal inconsistent inputs in a previously read file.
        passed = Counter(title for _, title, _ in verified - invalid)
        checked_builds = passed['reps']
        checked = sum(passed.values()) - checked_builds
        for title, tally in totals.items():
            if title != 'reps' and tally['ok']:
                print(f"Verified | {title} | {passed[title]} of {tally['ok']} recorded complete")
        print(f"{_count(checked, 'completed result or search file')} passed validation.")
        builds = totals['reps']['ok']
        if builds:
            print(f"{checked_builds} of {_count(builds, 'completed representation build')} "
                  "passed the file and header checks.")
            print('The loader checks the sample order and view values before fitting.')


def run(root, *, verify=False):
    """Return 0 for a readable report, 1 for discrepancies, 2 for an unreadable run."""
    if not root:
        print('Specify a Papers run with --run.', file=sys.stderr)
        return 2
    current = Snapshot(root)
    errors = []
    try:
        # Ledger.save publishes a complete state with os.replace. Do not use
        # locked(write=False), which creates a lock file even for readers.
        before = _stamp(current.path)
        settings = _stamp(current.root / ledger.SETTINGS_NAME)
        state = current.load()
        current.settings()
        if state.get('kind') != 'papers':
            raise ValueError('Expected a Papers ledger')
        from experiments.papers import paper2_comparisons
        valid = set(P.PAPER2_DATASETS) | dict(P.comparison_rows(P.PAPER2_DATASETS)).keys()
        allowed = dict(paper2_comparisons.rows(state['rows'], current.settings(False)))
        valid.update(allowed)
        for label, wanted in allowed.items():
            if label in state['rows'] and any(state['rows'][label].get(field) != wanted[field]
                                              for field in ('kind', 'datasets', 'papers')):
                errors.append(f'Different Paper 2 comparison inputs for {label}')
        valid.update('cross:' + name for name in P.MOLECULEACE_CHECKS)
        valid.update(P.model_sweep.PREFIX + task for task in P.model_sweep.ADAPTERS)
        for name, row in state['rows'].items():
            if name not in valid or row['dataset'] != name.split(':')[-1]:
                raise ValueError('Prediction task or comparison outside the Papers plan')
            if name.startswith(P.model_sweep.PREFIX):
                if row['kind'] != P.model_sweep.STEP or row['dataset'] not in P.model_sweep.tasks(current.settings(False)):
                    errors.append(f'{name} has no current model sweep settings')
        _report(current, verify, errors)
        if _stamp(current.root / ledger.SETTINGS_NAME) != settings:
            errors.append('Run settings changed during the report.')
        if _stamp(current.path) != before:
            print('The ledger changed during the report. Counts reflect the original snapshot.')
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        print(f'Cannot read the Papers run. {exc}', file=sys.stderr)
        return 2
    for message in errors:
        print('Check', message)
    return int(bool(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args(argv)
    return run(ledger.resolve_run(args.run), verify=args.verify)


if __name__ == '__main__':
    sys.exit(main())
