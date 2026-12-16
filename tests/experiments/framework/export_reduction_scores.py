"""Export paired general searches from a trusted Papers run as gzip JSON Lines.

Each line holds one outer fold. Only scores and search settings leave the run.
Reading matched single view scores requires the run's trusted baseline pickles.
"""
import argparse
import errno
import gzip
import json
import os
import shutil
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'tests/experiments'), str(ROOT / 'src')]
from experiments.framework.matched_single_scores import singles
from experiments.reduced_search import clean_tier, read_search


def validate_pair(name, source, full, models, grid):
    """Apply the same model, budget and fold checks before and after export."""
    if len(models) != 2 or len(set(models)) != 2:
        raise ValueError(f'{name} needs two distinct models')
    expected = {(m, b) for m in models for b in grid['budgets']}
    if not source.scores or not full.scores or source.identity != full.identity:
        raise ValueError(f'{name} has unmatched pruned and full searches')
    realized = len(full.scores[0].folds)
    requested = int(full.identity['n_folds'])
    if not 2 <= realized <= requested:
        raise ValueError(f'{name} has invalid inner fold count')
    if realized < requested:
        print(name, realized, 'inner folds scored out of', requested, file=sys.stderr)
    for search in (source, full):
        if {s.group for s in search.scores} != expected:
            raise ValueError(f'{name} has unexpected or missing models or budgets')
        if any(len(s.folds) != realized for s in search.scores):
            raise ValueError(f'{name} has unmatched inner folds')
        if any(len(s.values) != 4 or not s.inside(grid) for s in search.scores):
            raise ValueError(f'{name} has settings outside the standard general search')


def paired_searches(root):
    """Yield each dataset only after matching every outer fold in both searches."""
    from experiments._shared import FULL_BUDGETS
    from experiments.decided_grid import _table, ROW_ALIASES, full_space_lists
    from experiments.papers.ledger import read_settings, search_cache
    from experiments.papers.plan import PAPER2_DATASETS, SEARCH_UNIT, REPS_EXCLUDED_KEY
    from kirby.find_best_hybrid import nested_cv_cache_namespace

    settings = read_settings(root)
    if settings.get('paper3_smoke'):
        raise ValueError('a smoke run cannot calibrate the reduced search')
    caches = {}
    for kind, pruning in [('pruned', 'calibrated'), ('full', None)]:
        cfg = settings['searches'][kind]
        if cfg['space'] != 'full' or cfg.get('pruning') != pruning or cfg.get(REPS_EXCLUDED_KEY):
            raise ValueError(f'nonstandard {kind} search')
        caches[kind] = Path(search_cache(settings, kind))
    baselines = [path / 'baselines' for path in caches.values()]
    n = settings['n_outer_folds']
    if not isinstance(n, int) or n < 2:
        raise ValueError('expected at least two outer folds')
    rows = json.loads((root / 'ledger.json').read_text())['rows']
    grid = dict(full_space_lists(), budgets=FULL_BUDGETS)
    for dataset in PAPER2_DATASETS:
        if dataset not in rows:
            continue
        stages = {s['name']: s['units'] for s in rows[dataset]['stages']}
        pending = [(kind, i) for kind in caches for i in range(n)
                   if stages.get('search_' + kind, {}).get(
                       SEARCH_UNIT.format(fold=i), {}).get('status') != 'ok']
        if pending:
            print(dataset, 'incomplete', pending, file=sys.stderr)
            continue
        models = _table()[ROW_ALIASES.get(dataset, dataset)]['general']['models']
        data = []
        for i in range(n):
            name = dataset + '__' + nested_cv_cache_namespace(i, n, 42)
            source, full = (read_search(path / 'result_db' / (name + '.db'), models,
                                        tier=clean_tier(dataset)) for path in caches.values())
            validate_pair(name, source, full, models, grid)
            base = singles(baselines, name, full, models)
            if set(base) != set(models):
                print(name, 'unknown single view score for', sorted(set(models) - set(base)),
                      file=sys.stderr)
            data.append((i, source, full, base))
        yield dataset, models, data


def _scores(search):
    keys = ('metric', 'n_folds', 'seed', 'rep_pool', 'task_type', 'distance_metric',
            'step_size', 'input_kind', 'candidate_ranking', 'greedy_tolerance')
    return dict(identity={k: search.identity[k] for k in keys if k in search.identity},
                scores=[vars(s) for s in search.scores], incomplete=search.incomplete)


def export(root, output):
    """Finish compression before publication and never replace a previous export."""
    if output.exists():
        raise FileExistsError(output)
    total = 0
    with NamedTemporaryFile(dir=output.parent) as tmp:
        with gzip.GzipFile(filename='', fileobj=tmp, mode='wb', mtime=0) as stream:
            for dataset, models, data in paired_searches(root):
                for i, source, full, single in data:
                    row = dict(dataset=dataset, fold=i, n_outer_folds=len(data), models=models,
                               source=_scores(source), full=_scores(full), single=single)
                    line = json.dumps(row, allow_nan=False, separators=(',', ':'))
                    stream.write((line + '\n').encode('utf-8'))
                total += 1
                print(dataset, len(data), 'matched outer folds', file=sys.stderr)
        if not total:
            raise ValueError('no completed pairs of pruned and full searches')
        tmp.flush()
        try:
            os.link(tmp.name, output)
        except OSError as exc:
            if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            # Removable drives may lack hard links. Exclusive creation still
            # prevents overwriting another export racing with this one.
            tmp.seek(0)
            with output.open('xb') as target:
                try:
                    shutil.copyfileobj(tmp, target)
                    target.flush()
                except BaseException:
                    output.unlink()
                    raise
    print(total, 'datasets written to', output, file=sys.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='trusted Papers run directory')
    parser.add_argument('--output', type=Path, required=True, help='new .jsonl.gz file')
    args = parser.parse_args()
    export(args.run, args.output)
