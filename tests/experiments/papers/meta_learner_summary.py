#!/usr/bin/env python3
"""One table for the meta-learner over models with their own hybrids.

    python tests/experiments/papers/meta_learner_summary.py [--run RUN]

One line per dataset and outer fold, test score in the dataset's own metric. c11
uses the same outer folds and seed. Its columns are ensemble_s1_auto per recorded
model and ensemble_s2_auto; blank means c11 has not run on that dataset.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def c11_fold_scores(run_root, dataset, fold):
    """{column name: score on this fold} from c11's result file."""
    files = sorted((Path(run_root) / 'complexity').glob(f'c11_*/{dataset}.json'))
    if not files:
        return {}
    out = {}
    if len(files) != 1:
        raise ValueError(f'Ambiguous c11 files for {dataset}')
    data = json.loads(files[0].read_text())
    if data.get('dataset', dataset) != dataset or data.get('result_status', 'ok') != 'ok':
        raise ValueError(f'Expected c11 results for {dataset}')
    if data.get('per_fold') and data['per_fold'][fold]['fold'] != fold:
        raise ValueError(f'Expected fold {fold} for {dataset}')
    for r in data.get('results') or []:
        if r.get('method') == 'ensemble_s1_auto':
            name = f"ensemble_{r.get('model')}"
        elif r.get('method') == 'ensemble_s2_auto':
            name = 'ensemble_best_model_per_representation'
        else:
            continue
        scores = r.get('fold_scores') or []
        if fold < len(scores):
            out[name] = scores[fold]
    return out


def table(run_root):
    """[row dict] for every finished unit, one per dataset and outer fold."""
    rows = []
    for f in sorted((Path(run_root) / 'meta_learner').glob('*__meta_f*.json')):
        d = json.loads(f.read_text())
        if d.get('result_status') != 'ok':
            continue
        if f.name != f"{d['dataset']}__meta_f{d['fold']}.json":
            raise ValueError(f'Wrong prediction task or fold in {f}')
        if 'top_models' in d and len(set(d['top_models'])) != 5:
            raise ValueError(f'Expected five models in {f}')
        c = d['comparison']
        counts = c['meta_learner_that_counts'] or {}
        pair = c['best_model_base_pair'] or {}
        rows.append({
            'dataset': d['dataset'], 'fold': d['fold'], 'metric': d['metric'],
            'meta_learner': counts.get('name'),
            'meta_learner_score': counts.get('heldout_score'),
            'best_model_hybrid': c['best_model_hybrid']['heldout_score'],
            'plain_average_of_5': (c['plain_average_of_5'] or {}).get('heldout_score'),
            'best_model_base_pair': pair.get('heldout_score'),
            **{f"score_{name}": scores.get('heldout_score')
               for name, scores in d.get('meta_learners', {}).items()},
            **c11_fold_scores(run_root, d['dataset'], d['fold']),
        })
    return rows


def c02_table(root):
    """Held-out scores by prediction task and model, alongside ledger hours."""
    from experiments.papers import plan, paper2
    state = json.loads((root / 'ledger.json').read_text())
    settings = json.loads((root / 'RUN_SETTINGS.json').read_text())
    out = []
    for ds in plan.PAPER2_DATASETS:
        if ds not in state['rows']:
            continue
        steps = {s['name']: s['units'] for s in state['rows'][ds]['stages']}
        unit = steps['paper2']['c02']
        if unit['status'] != 'ok':
            out.append(dict(dataset=ds, status=unit['status']))
            continue
        files = list((root / 'complexity').glob(f'c02_*/{ds}.json'))
        if len(files) != 1:
            raise ValueError(f'Expected one c02 result per task for {ds}')
        path = files[0]
        data = json.loads(path.read_text())
        paper2.validate(data, ds, 'c02', settings)
        chosen = settings.get('experiments_search')
        searches = steps.get(f'search_{chosen}', {})
        seconds = [u.get('seconds') for u in searches.values() if u['status'] == 'ok']
        complete = (len(seconds) == settings['n_outer_folds']
                    and all(v is not None for v in seconds))
        for model in data['models']:
            per_fold = [r['standard_selection'][model] for r in data['per_fold']]
            out.append(dict(dataset=ds, model=model, metric=data['metric_name'],
                            single_view=[r['base'][0]['heldout_score'] for r in per_fold],
                            hybrid=[r['hybrids'][0]['heldout_score'] for r in per_fold],
                            search=chosen,
                            search_hours=sum(seconds) / 3600 if complete else 'not measured',
                            c02_hours=unit['seconds'] / 3600 if unit.get('seconds') is not None
                            else 'not measured', status='ok'))
    return out


def main(argv=None):
    from experiments.papers.ledger import resolve_run
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default=None)
    ap.add_argument('--c02', action='store_true', help='Show c02 scores and hours before selecting tasks')
    a = ap.parse_args(argv)
    root = resolve_run(a.run)
    if root is None:
        sys.exit('no papers run: pass --run or set KIRBY_PAPERS_RUN')
    rows = c02_table(root) if a.c02 else table(root)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    print('\t'.join(cols))
    for r in rows:
        print('\t'.join('' if r.get(k) is None else
                        (f'{r[k]:.4f}' if isinstance(r[k], float) else str(r[k])) for k in cols))


if __name__ == '__main__':
    main()
