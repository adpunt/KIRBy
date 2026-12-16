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


def scores(records, spreads, database=':memory:'):
    """Compare all models on matching labels. Keep large reviews on the run drive."""
    with closing(sqlite3.connect(database)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("CREATE TABLE fits (labels TEXT, method TEXT, repetition INTEGER,"
                   " model TEXT, config TEXT, untreated REAL, treated REAL)")
        db.execute("CREATE INDEX by_method ON fits(labels, method, repetition)")
        db.execute("CREATE TABLE identical (profile TEXT PRIMARY KEY, method TEXT)")
        baseline = {}
        for r in records:
            if (r['fold'] != 0 or r.get('score_D') is None or not math.isfinite(r['score_D'])
                    or r['method'].endswith(('__shuffled_scores_twin', '__shuffled_twin'))):
                continue
            labels = json.dumps([r['dataset'], r['noise_condition'], r['level'],
                                 r['metric'], r['lower_is_better'], r.get('_training')])
            rep = r['draw']
            top = baseline.get((labels, rep))
            if top is None or (r['score_D'] < top['score_D'] if r['lower_is_better']
                               else r['score_D'] > top['score_D']):
                baseline[labels, rep] = r
            if r['score_Dprime'] is None or not math.isfinite(r['score_Dprime']):
                continue
            method = json.dumps([r['experiment'], r['method'], r['method_setting'],
                                 r['similarity_setting']], sort_keys=True)
            db.execute("INSERT INTO fits VALUES (?,?,?,?,?,?,?)",
                       (labels, method, rep, r['model'], r['model_input'], r['score_D'], r['score_Dprime']))

        fits = db.execute("SELECT * FROM fits ORDER BY labels, method, repetition")
        for (labels, method_key), group in groupby(fits, key=lambda fit: fit[:2]):
            ds, condition, level, metric, lower, _training = json.loads(labels)
            exp, method, setting, space = json.loads(method_key)
            best = min if lower else max
            reps = defaultdict(list)
            profile = []
            for _, _, rep, model, config, untreated, treated in group:
                reps[rep].append((treated, model, config))
                profile.append((rep, model, config, untreated, treated))
            details = []
            for rep, candidates in reps.items():
                top = baseline[labels, rep]
                reference = top['score_D']
                score, model, config = best(candidates, key=lambda t: t[0])
                spread = spreads.get(ds, {}).get(model, {}).get(metric)
                gain = (reference - score) if lower else (score - reference)
                details.append(dict(repetition=rep, model=model, model_input=config,
                                    untreated=reference, untreated_model=top['model'],
                                    untreated_experiment=top['experiment'],
                                    untreated_model_input=top['model_input'], gain=gain,
                                    treated=score, refit_spread=spread, raised_top=gain > 0,
                                    smaller_than_refit=None if spread is None else 0 < gain < spread))
            ever = any(d['raised_top'] for d in details)
            identity = json.dumps([labels, sorted(profile)])
            same = db.execute("SELECT method FROM identical WHERE profile=?", (identity,)).fetchone()
            if same:
                same = json.loads(same[0])
                reason = 'identical scores on every matching model, representation and repetition'
            else:
                match = dict(experiment=exp, method=method, method_setting=setting,
                             similarity_setting=space)
                db.execute("INSERT INTO identical VALUES (?,?)", (identity, json.dumps(match)))
                reason = None
            if not same and not ever:
                reason = 'never raised the top score in these repetitions'
            yield dict(dataset=ds, experiment=exp, condition=condition, level=level,
                       metric=metric, method=method, method_setting=setting,
                       similarity_setting=space, untreated=mean(d["untreated"] for d in details),
                       treated=mean(d["treated"] for d in details), gain=mean(d['gain'] for d in details),
                       ever_raised_top=ever, repetitions=details,
                       identical_scores=same, reason=reason,
                       recommendation='review for removal' if reason else 'review gains')


def _records(path, ds, exp, condition, summary):
    """Check the identity and coverage of scores in a completed result."""
    from experiments.papers.check_noise import STRUCTURE, expected_passes, score_count, score_file
    if not score_count(summary):
        return
    source = score_file(path, summary)
    fp = summary['input_fingerprint']
    # All five experiments use inject_condition with the same base seed.
    # n46 sometimes first replaces repeat measurements by their mean.
    training = (fp['labels_hash'], fp.get('groups_hash'), fp['n_splits'],
                summary.get('noise_seed', 42), summary.get('search_condition_suffix') or '')
    expected = None if condition in (*STRUCTURE, 'labels_as_delivered') else expected_passes(summary)
    seen = set()
    count = 0
    with source.open() as stream:
        for count, line in enumerate(stream, 1):
            r = json.loads(line)
            if (r['dataset'] != ds or r['fold'] != 0 or r['experiment'] not in (exp, summary['experiment'])
                    or r['metric'] != summary['metric'] or r['lower_is_better'] != summary['lower_is_better']):
                raise ValueError(f'{source} line {count}: wrong dataset, fold, experiment or metric')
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
            if r.get('score_D') is not None and math.isfinite(r['score_D']):
                seen.add(pair)
            r['_training'] = training
            # The additional metrics never enter a comparison.
            for field in ('all_D', 'all_Dprime', 'all_clean'):
                r.pop(field, None)
            yield r
    if count != score_count(summary) or not seen:
        raise ValueError(f'{source}: missing scores or inconsistent score count')
    if exp == 'n45' and expected is not None:
        expected.discard((0, 0))
    if expected is not None and expected - seen:
        raise ValueError(f'{source}: missing noise levels or repetitions {sorted(expected - seen)}')


def _complete_results(root, state):
    """Check every checkpoint dataset before reporting any recommendation."""
    from experiments.papers import plan
    from experiments.papers.check_noise import STRUCTURE, validate_result
    from experiments.dataset_policy import DATASET_REGISTRY_DATA

    settings = json.loads((root / 'RUN_SETTINGS.json').read_text())
    if settings.get('paper3_smoke'):
        raise ValueError('Use the current experiment results, not a crash check')
    results = []
    for ds in dict.fromkeys((*plan.CHECKPOINT, *plan.PAPER3_DATASETS)):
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
        identity = None
        for key in expected:
            exp, _, condition = key.partition('__')
            path = plan.result_file(root, 'paper3', ds, key)
            summary = json.loads(path.read_text())
            validate_result(path, ds, key, [0], summary)
            if summary.get('skipped'):
                raise ValueError(f'{path}: ledger and result disagree about a skipped unit')
            fp = summary['input_fingerprint']
            current = (fp['labels_hash'], fp.get('groups_hash'), fp['n_splits'])
            if identity is not None and current != identity:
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
                results.append((ds, name, exp, part))
    for ds, name, exp, part in sorted(results):
        yield from _records(part, ds, exp, name, json.loads(part.read_text()))


def current_scores(root, *, strict=True):
    """Read individual scores for inspection. The review requires complete results."""
    from experiments.papers import plan
    state = json.loads((root / 'ledger.json').read_text())
    if not state.get('checkpoint'):
        raise ValueError('Fold 0 is incomplete')
    if strict:
        yield from _complete_results(root, state)
        return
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
        records = current_scores(root)
        for _, batch in groupby(records, key=lambda r: (r['dataset'], r['noise_condition'])):
            with tempfile.TemporaryDirectory(dir=scratch) as folder:
                for item in scores(batch, spread, Path(folder) / 'scores.db'):
                    print(json.dumps(item, allow_nan=False), file=report)
                    count += 1
        report.seek(0)
        shutil.copyfileobj(report, sys.stdout)
    if not count:
        sys.exit('No current fold 0 score pairs')


if __name__ == '__main__':
    main()
