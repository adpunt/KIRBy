"""Compare held-out scores from fold 0 of the current Paper 3 run."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean


def scores(records, spreads):
    """Keep the best untreated score on the same damaged labels for each repetition."""
    groups = defaultdict(list)
    for r in records:
        if (r['fold'] != 0 or r.get('score_D') is None or not math.isfinite(r['score_D'])
                or r['method'].endswith(('__shuffled_scores_twin', '__shuffled_twin'))):
            continue
        key = tuple(r[k] for k in ('dataset', 'experiment', 'noise_condition', 'level',
                                   'metric', 'lower_is_better'))
        groups[key].append(r)
    for (ds, exp, condition, level, metric, lower), group in groups.items():
        best = min if lower else max
        baseline = defaultdict(list)
        methods = defaultdict(lambda: defaultdict(list))
        for r in group:
            repetition = r['draw']
            baseline[repetition].append(r['score_D'])
            if r['score_Dprime'] is None or not math.isfinite(r['score_Dprime']):
                continue
            key = (r['method'], json.dumps(r['method_setting'], sort_keys=True),
                   json.dumps(r['similarity_setting'], sort_keys=True))
            methods[key][repetition].append(r)
        equivalent = {}
        for (method, setting, space), reps in methods.items():
            untreated, treated, details = [], [], []
            for rep, candidates in reps.items():
                reference = best(baseline[rep])
                winner = best(candidates, key=lambda r: r['score_Dprime'])
                score = winner['score_Dprime']
                untreated.append(reference)
                treated.append(score)
                spread = spreads.get(ds, {}).get(winner['model'], {}).get(metric)
                gain = (reference - score) if lower else (score - reference)
                details.append(dict(repetition=rep, model=winner['model'],
                                    model_input=winner['model_input'], untreated=reference,
                                    treated=score, refit_spread=spread, raised_top=gain > 0,
                                    smaller_than_refit=None if spread is None else 0 < gain < spread))
            ever = any(d['raised_top'] for d in details)
            profile = frozenset((rep, r['model'], r['model_input'], r['score_D'], r['score_Dprime'])
                                for rep, candidates in reps.items() for r in candidates)
            same = equivalent.get(profile)
            equivalent.setdefault(profile, dict(method=method, method_setting=json.loads(setting),
                                                similarity_setting=json.loads(space)))
            if same:
                reason = 'identical scores on every matching model, representation and repetition'
            elif not ever:
                reason = 'never raised the top score in these repetitions'
            else:
                reason = None
            yield dict(dataset=ds, experiment=exp, condition=condition, level=level,
                       metric=metric, method=method, method_setting=json.loads(setting),
                       similarity_setting=json.loads(space), untreated=mean(untreated),
                       treated=mean(treated), ever_raised_top=ever, repetitions=details,
                       identical_scores=same, reason=reason,
                       recommendation='review for removal' if reason else 'review gains')


def current_scores(root):
    from experiments.papers import plan
    state = json.loads((root / 'ledger.json').read_text())
    if not state.get('checkpoint'):
        raise ValueError('Fold 0 is incomplete')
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
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.papers.ledger import resolve_run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run')
    parser.add_argument('--refit-spread', type=Path,
                        help='JSON by dataset, model and metric in the original metric')
    args = parser.parse_args()
    spread = json.loads(args.refit_spread.read_text()) if args.refit_spread else {}
    count = 0
    for item in scores(current_scores(resolve_run(args.run)), spread):
        print(json.dumps(item, allow_nan=False))
        count += 1
    if not count:
        sys.exit('No current fold 0 score pairs')


if __name__ == '__main__':
    main()
