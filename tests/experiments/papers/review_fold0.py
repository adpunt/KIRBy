"""Compare held-out scores from fold 0 of the current Paper 3 run."""
import argparse
from collections import defaultdict
from contextlib import closing
from itertools import groupby
import sqlite3
import tempfile
import shutil
import json
import math
from pathlib import Path
from statistics import mean
import sys


TWINS = ('__shuffled_scores_twin', '__shuffled_twin', '__random_twin')
MEASUREMENTS = ('c10_score_drop', 'n37_model_error', 'n37_simex')


def _role(method):
    if method == 'n40/seed_one':
        return 'seed comparison'
    if (method.startswith('n44/random/') or method == 'n27_removal_cost'
            or method.endswith(('/not_at_floor_control', '/per_molecule_lift_shuffled'))):
        return 'control'
    if method.startswith(('n44/oracle@', 'oracle@')):
        return 'flags of known content'
    return 'treatment'


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _gain(untreated, treated, lower):
    return untreated - treated if lower else treated - untreated


def _support(records, expected, lower, method, spreads, ds, metric):
    """Keep every measured score pair, including the models below the best."""
    best = min if lower else max
    support = []
    for (model, config), by_rep in sorted(records.items()):
        missing = sorted(expected - {k for k, pair in by_rep.items() if pair['treated'] is not None
                                     and pair['untreated'] is not None})
        spread = spreads.get(ds, {}).get(model, {}).get(metric)
        if spread is not None and (not _finite(spread) or spread < 0):
            raise ValueError(f'Invalid refit spread for {ds} {model} {metric}')
        item = dict(model=model, model_input=config, refit_spread=spread, missing_repetitions=missing,
                    scores=[by_rep[k] for k in sorted(by_rep)])
        if method == 'n27_removal_cost' and not missing and expected == set(range(20)):
            item['best_of_20'] = best(pair['treated'] for pair in by_rep.values())
        support.append(item)
    return support


def scores(records, spreads, database=':memory:'):
    """Compare all models on matching labels. Keep large reviews on the run drive."""
    with closing(sqlite3.connect(database)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("CREATE TABLE fits (labels TEXT, method TEXT, repetition INTEGER,"
                   " model TEXT, config TEXT, untreated REAL, treated REAL, expected INTEGER,"
                   " unavailable TEXT, control TEXT)")
        db.execute("CREATE INDEX by_method ON fits(labels, method, repetition)")
        db.execute("CREATE TABLE identical (profile TEXT PRIMARY KEY, method TEXT)")
        baseline = {}
        for r in records:
            if r['fold'] != 0:
                continue
            method = r['method']
            setting = r['method_setting']
            twin = next((suffix for suffix in TWINS if method.endswith(suffix)), '')
            if twin:
                method = method[:-len(twin)]
            rep = r['draw']
            if method == 'n27_removal_cost':
                # n47 includes the same random seed in the setting and repetition.
                setting = setting.removesuffix(f'|draw=r{rep}')
            labels = json.dumps([r['dataset'], r['noise_condition'], r['level'],
                                 r['metric'], r['lower_is_better'], r.get('_training')])
            top = baseline.get((labels, rep))
            if (not twin and _finite(r.get('score_D')) and
                    (top is None or (r['score_D'] < top['score_D'] if r['lower_is_better']
                                     else r['score_D'] > top['score_D']))):
                baseline[labels, rep] = r
            if method in MEASUREMENTS:
                continue
            # A reference-only score can raise the untreated top. A refused
            # treatment is written in d_vs_dprime with NaN or a reason.
            if r.get('score_Dprime') is None and not r.get('dprime_not_run') and '_batch' not in r:
                continue
            key = json.dumps([r['experiment'], method, setting, r['similarity_setting']], sort_keys=True)
            db.execute("INSERT INTO fits VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (labels, key, rep, r['model'], r['model_input'],
                        r['score_D'] if _finite(r.get('score_D')) else None,
                        r['score_Dprime'] if _finite(r.get('score_Dprime')) else None,
                        r.get('_repetitions'), r.get('dprime_not_run'), twin))

        fits = db.execute("SELECT * FROM fits ORDER BY labels, method, repetition")
        for (labels, method_key), group in groupby(fits, key=lambda fit: fit[:2]):
            ds, condition, level, metric, lower, _training = json.loads(labels)
            exp, method, setting, space = json.loads(method_key)
            best = min if lower else max
            role = _role(method)
            reps, pairs, controls = defaultdict(list), defaultdict(dict), defaultdict(dict)
            expected, profile = set(), []
            for _, _, rep, model, config, untreated, treated, total, why, twin in group:
                if twin:
                    controls[rep, model, config][twin[2:]] = treated
                    continue
                expected.update(range(total) if total is not None else [rep])
                if rep in pairs[model, config]:
                    raise ValueError(f'Duplicate score for {ds} {method_key} {model} {config} repetition {rep}')
                pair = dict(repetition=rep, untreated=untreated, treated=treated)
                pairs[model, config][rep] = pair
                if treated is None or untreated is None:
                    pair['unavailable'] = why or 'missing finite score pair'
                    continue
                pair['gain_over_same_model'] = _gain(untreated, treated, lower)
                if role == 'seed comparison' and model == 'dnn':
                    # n40.seeded_model also changes subsampling for the two tree models.
                    pair['absolute_refit_difference'] = abs(untreated - treated)
                reps[rep].append((treated, model, config))
                profile.append((rep, model, config, untreated, treated))
            if not pairs:
                continue
            for (rep, model, config), twins in controls.items():
                if rep in pairs.get((model, config), {}):
                    pairs[model, config][rep]['controls'] = twins
            support = _support(pairs, expected, lower, method, spreads, ds, metric)
            missing = sorted(expected - reps.keys())
            complete = not missing and not any(s['missing_repetitions'] for s in support)
            details = []
            for rep, candidates in reps.items():
                top = baseline[labels, rep]
                reference = top['score_D']
                score, model, config = best(candidates, key=lambda t: t[0])
                spread = spreads.get(ds, {}).get(model, {}).get(metric)
                gain = _gain(reference, score, lower)
                details.append(dict(repetition=rep, model=model, model_input=config,
                                    untreated=reference, untreated_model=top['model'],
                                    untreated_experiment=top['experiment'],
                                    untreated_model_input=top['model_input'], gain=gain,
                                    treated=score, refit_spread=spread, raised_top=gain > 0,
                                    smaller_than_refit=None if spread is None else 0 < gain < spread))
            ever = any(d['raised_top'] for d in details) if details else None
            same = reason = recommendation = None
            if not complete:
                reason = 'incomplete score pairs'
            elif role == 'treatment':
                identity = json.dumps([labels, sorted(profile)])
                match = db.execute("SELECT method FROM identical WHERE profile=?", (identity,)).fetchone()
                if match:
                    same = json.loads(match[0])
                    reason = 'identical scores on every matching model, representation and repetition'
                else:
                    entry = dict(experiment=exp, method=method, method_setting=setting,
                                 similarity_setting=space)
                    db.execute("INSERT INTO identical VALUES (?,?)", (identity, json.dumps(entry)))
                    if not ever:
                        reason = 'never raised the top score in these repetitions'
                # A single setting at one level cannot establish consistently
                # poor performance across every setting or prediction task.
                recommendation = 'review for removal' if same else 'review gains'
            yield dict(dataset=ds, experiment=exp, condition=condition, level=level,
                       metric=metric, lower_is_better=lower, method=method, method_setting=setting,
                       similarity_setting=space, role=role, support=support,
                       expected_repetitions=len(expected), measured_repetitions=len(details),
                       missing_repetitions=missing, complete=complete,
                       untreated=mean(d["untreated"] for d in details) if details else None,
                       treated=mean(d["treated"] for d in details) if details else None,
                       gain=mean(d['gain'] for d in details) if details else None,
                       ever_raised_top=ever, repetitions=details,
                       identical_scores=same, reason=reason, recommendation=recommendation)


def _records(path, ds, exp, condition, summary, keep_metrics=False, folds=(0,)):
    """Check the identity and coverage of scores in a completed result."""
    from experiments.noise.d_vs_dprime import decode_record
    from experiments.papers.check_noise import STRUCTURE, expected_passes, score_count, score_file
    if not score_count(summary):
        return
    from experiments.papers.her2_results import check_noise_record, noise_groups
    groups = noise_groups(ds, exp, summary, folds)
    source = score_file(path, summary)
    fp = summary['input_fingerprint']
    # All five experiments use inject_condition with the same base seed.
    # n46 sometimes first replaces repeat measurements by their mean.
    training = (fp['labels_hash'], fp.get('groups_hash'), fp['n_splits'],
                summary.get('noise_seed', 42), summary.get('search_condition_suffix') or '')
    expected = None if condition in (*STRUCTURE, 'labels_as_delivered') else expected_passes(summary)
    if condition == 'sources':
        from experiments.noise.structure_scores import NOISE_DRAWS
    seen = set()
    count = 0
    offset = 0
    with source.open('rb') as stream:
        for count, line in enumerate(stream, 1):
            r = decode_record(source, offset, line)
            offset += len(line)
            if (r.get('dataset') != ds or type(r.get('fold')) is not int or r['fold'] not in folds
                    or r.get('experiment') not in (exp, summary['experiment'])
                    or r.get('metric') != summary['metric'] or r.get('lower_is_better') is not summary['lower_is_better']):
                raise ValueError(f'{source} line {count}: wrong dataset, fold, experiment or metric')
            if (type(r.get('draw')) is not int or 'level' not in r
                    or (r['level'] is not None and not _finite(r['level']))
                    or not all(isinstance(r.get(k), str) for k in ('method', 'method_setting', 'similarity_setting',
                                                                  'model_input', 'model', 'noise_condition'))
                    or any(k not in r or (r[k] is not None and (type(r[k]) not in (int, float) or math.isinf(r[k])))
                           for k in ('score_D', 'score_Dprime'))):
                raise ValueError(f'{source} line {count}: invalid or missing setting or score')
            if groups is not None:
                check_noise_record(r, groups)
            if exp == 'n43' and str(r.get('dprime_not_run')).startswith('raised '):
                raise ValueError(f'{source} line {count}: failed n43 fit')
            name = r['noise_condition']
            if condition == 'sources':
                matches = name.startswith('sources|')
            elif condition == 'labels_as_delivered':
                matches = name in ('none', 'simex_gaussian')
            else:
                matches = name == summary.get('row_noise_condition', condition)
            if not matches:
                raise ValueError(f'{source} line {count}: wrong noise condition')
            pair = (r['level'], r['draw'])
            if expected is not None and pair not in expected:
                raise ValueError(f'{source} line {count}: unexpected noise level or repetition')
            if _finite(r['score_D']):
                seen.add((r['fold'], *pair))
            r['_training'] = training
            # A single file can interleave simulated source conditions and
            # several models. Preserve all repetitions in the same batch.
            r['_batch'] = condition
            if expected is not None:
                r['_repetitions'] = summary['draws_per_nonzero_level'] if r['level'] else 1
            elif condition == 'repeat_measurements':
                family = r['method'].split('/')[0]
                if family == 'repeats_n19':
                    # The two ways of building training labels share a
                    # condition name. n29 also grades a different held-out set.
                    build = r['method_setting'].split('|')[0]
                    if build not in {f'label_build={v}' for v in summary['label_builds']}:
                        raise ValueError(f'{source} line {count}: unknown training labels')
                    r['_training'] = (*training, family, build)
                    r['_repetitions'] = summary['n19_draws']
                elif family == 'repeats_n29':
                    r['_training'] = (*training, family)
                    r['_repetitions'] = 1
                else:
                    raise ValueError(f'{source} line {count}: unknown repeat measurement method')
            elif condition == 'sources':
                r['_repetitions'] = len(NOISE_DRAWS)
            elif r['method'] == 'n27_removal_cost':
                r['_repetitions'] = summary['n27']['repeats']
            elif condition == 'real_censoring' or r['method'].startswith('n27_move_toward_oof'):
                r['_repetitions'] = 1
            if '_repetitions' in r and r['draw'] not in range(r['_repetitions']):
                raise ValueError(f'{source} line {count}: unexpected repetition')
            # The additional metrics never enter a comparison.
            if not keep_metrics:
                for field in ('all_D', 'all_Dprime', 'all_clean'):
                    r.pop(field, None)
            yield r
    if count != score_count(summary) or not seen:
        raise ValueError(f'{source}: missing scores or inconsistent score count')
    if exp == 'n45' and expected is not None:
        expected.discard((0, 0))
    if expected is not None:
        missing = {(f, *pair) for f in folds for pair in expected} - seen
        if missing:
            raise ValueError(f'{source}: missing noise levels or repetitions {sorted(missing)}')


def _complete_results(root, state, *, representative_only=False):
    """Check every checkpoint dataset before reporting any recommendation."""
    from experiments.papers import plan
    from experiments.papers.check_noise import STRUCTURE, training_identity, validate_result
    from experiments.papers.ledger import PapersLedger
    from experiments.dataset_policy import DATASET_REGISTRY_DATA

    settings = json.loads((root / 'RUN_SETTINGS.json').read_text())
    if settings.get('paper3_smoke') or settings.get('worker_smoke'):
        raise ValueError('A crash check cannot supply results for the fold 0 review')
    current_run = PapersLedger(root)
    current_run.state = state
    current_run._settings = settings
    results = []
    tasks = plan.CHECKPOINT if representative_only else dict.fromkeys((*plan.CHECKPOINT, *plan.PAPER3_DATASETS))
    for ds in tasks:
        entry = state['rows'].get(ds, {})
        units = next((s['units'] for s in entry.get('stages', []) if s['name'] == 'paper3'), {})
        info = DATASET_REGISTRY_DATA[ds]
        expected = plan._paper3_noise_units(ds, plan.PAPER3_FULL_GRID_NOISE)
        missing = [key for key in expected if units.get(key, {}).get('status') != 'ok'
                   or not units[key].get('verified_fold0')]
        if missing:
            if ds in plan.CHECKPOINT:
                raise ValueError(f'{ds}: fold 0 incomplete for {missing}')
            if units:
                print(f'{ds}: omitted pending complete fold 0 results for {missing}', file=sys.stderr)
            continue
        reduced_ids = current_run.reduced_search_ids(ds)
        identity = None
        for key in expected:
            if (not units[key].get('reduced_search_id')
                    or units[key]['reduced_search_id'] != reduced_ids[ds]):
                raise ValueError(f'{ds} {key}: missing or changed reduced search settings in the ledger')
            exp, _, condition = key.partition('__')
            path = plan.result_file(root, 'paper3', ds, key)
            summary = json.loads(path.read_text())
            validate_result(path, ds, key, [0], summary, options=settings.get('paper3'),
                            reduced_search_ids=reduced_ids)
            if summary.get('skipped'):
                raise ValueError(f'{path}: ledger and result disagree about a skipped unit')
            if not current_run.first_files_current(ds, key, units[key]):
                raise ValueError(f'{path}: missing or changed fold 0 files since verification')
            current = training_identity(summary)
            if current != units[key].get('noise_training') or (identity is not None and current != identity):
                raise ValueError(f'{path}: inconsistent labels, groups or split count')
            identity = current
            parts = [condition] if condition else list(STRUCTURE)
            if exp == 'n47' and condition == 'gaussian':
                parts.append('labels_as_delivered')
            for name in parts:
                part = path.with_name(f'{ds}__{name}.json')
                detail = summary if part == path else json.loads(part.read_text())
                if detail.get('not_applicable') and 'noise_condition' not in detail:
                    continue
                if (detail['metric'], detail['lower_is_better']) != (info.metric, info.lower_is_better):
                    raise ValueError(f'{part}: expected {info.metric} for {ds}')
                results.append((ds, name, exp, part, key, units[key]))
    for ds, name, exp, part, key, unit in sorted(results, key=lambda item: item[:4]):
        yield from _records(part, ds, exp, name, json.loads(part.read_text()))
        if not current_run.first_files_current(ds, key, unit):
            raise ValueError(f'{part}: fold 0 files changed during review')


def current_scores(root, *, strict=True, representative_only=False):
    """Read individual scores for inspection. The review requires complete results."""
    from experiments.papers import plan
    state = json.loads((root / 'ledger.json').read_text())
    if not state.get('checkpoint'):
        raise ValueError('Fold 0 is incomplete')
    if strict:
        yield from _complete_results(root, state, representative_only=representative_only)
        return
    if representative_only:
        raise ValueError('The representative review requires verified fold 0 results')
    for ds in plan.PAPER3_DATASETS:
        row = state['rows'].get(ds)
        if not row:
            continue
        stage = next(s for s in row['stages'] if s['name'] == 'paper3')
        for key, work in stage['units'].items():
            exp, _, condition = key.partition('__')
            if exp not in plan.PAPER3_FULL_GRID_NOISE or work['status'] != 'ok':
                continue
            directory = plan.result_file(root, 'paper3', ds, key).parent
            summary = json.loads(plan.result_file(root, 'paper3', ds, key).read_text())
            if not str(summary.get('result_layout')).endswith('__paper3_20261216_v2'):
                continue
            conditions = [condition] if condition else list(summary.get('conditions_written') or {})
            if exp == 'n47' and condition in ('gaussian', 'uniform'):
                conditions.append('labels_as_delivered')
            for name in conditions:
                layout = summary['result_layout']
                if not condition:
                    detail = directory / f'{ds}__{name}.json'
                    layout = json.loads(detail.read_text()).get('result_layout', '')
                    if not layout.endswith('__paper3_20261216_v2'):
                        continue
                path = directory / f'{ds}__{name}__{layout}.rows.jsonl'
                if not path.is_file():
                    continue
                with path.open() as stream:
                    for line in stream:
                        r = json.loads(line)
                        if r['dataset'] != ds or r['fold'] != 0:
                            continue
                        yield r


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.papers.ledger import resolve_run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run')
    parser.add_argument('--representative-only', action='store_true',
                        help='Include only the four tasks named for the first review')
    parser.add_argument('--refit-spread', type=Path,
                        help='JSON by dataset, model and metric in the original metric')
    args = parser.parse_args()
    spread = json.loads(args.refit_spread.read_text()) if args.refit_spread else {}
    count = 0
    root = resolve_run(args.run)
    scratch = Path('/Volumes/seagate') if sys.platform == 'darwin' else root
    # Keep the temporary database for one condition only. A later validation
    # failure must never leave a partial set of recommendations on stdout.
    with tempfile.TemporaryFile(mode='w+', dir=scratch) as report:
        records = current_scores(root, representative_only=args.representative_only)
        for _, batch in groupby(records, key=lambda r: (r['dataset'], r['_batch'])):
            with tempfile.TemporaryDirectory(dir=scratch) as folder:
                for item in scores(batch, spread, Path(folder) / 'scores.db'):
                    print(json.dumps(item, allow_nan=False), file=report)
                    count += 1
        if args.representative_only:
            from experiments.papers import plan
            print('Representative fold 0 review | ' + ', '.join(plan.CHECKPOINT), file=sys.stderr)
        report.seek(0)
        shutil.copyfileobj(report, sys.stdout)
    if not count:
        sys.exit('No current fold 0 score pairs')


if __name__ == '__main__':
    main()
