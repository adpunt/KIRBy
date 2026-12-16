"""Compare the replay with the engine's actual pruning decisions without fitting."""
import importlib
import gzip
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'experiments'), str(HERE.parent / 'src')]
from experiments.framework.compare_reduction_rules import assess, calibrated, comparisons
from experiments.reduced_search import Score, Search
from experiments.decided_grid import full_space_lists


@pytest.mark.parametrize('metric', ['rmse', 'spearman'])
@pytest.mark.parametrize('tied', [False, True])
def test_fresh_search_replay(monkeypatch, metric, tied):
    """Exercise both voting folds, all budgets, ties, and the checkpoint at 100."""
    engine = importlib.import_module('kirby.find_best_hybrid')
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    grid = full_space_lists()
    models = ('dnn', 'svm')
    rng = np.random.default_rng(42)
    scores = {}
    for model in models:
        evaluators = [v for v in grid['internal_evaluators'] if v != 'match']
        if model not in evaluators:
            evaluators.append(model)
        for budget, imp, alloc, ev, count in product(
                grid['budgets'], grid['importance_methods'], grid['allocation_methods'],
                evaluators, grid['rep_counts']):
            values = imp, alloc, ev, count
            fs = tuple(rng.integers(0, 4, 5).astype(float))
            if tied:
                fs = (1., 1., *fs[2:])
            scores[model, budget, values] = Score(
                model, budget, values, float(np.mean(fs)), fs, 5.)
    reference = Search({'metric': metric}, list(reversed(list(scores.values()))), 0)
    replay = calibrated(reference, grid)
    votes = set()

    def stored_score(**kw):
        key = (kw['model_name'], kw['budget'],
               (kw['importance_method'], kw['allocation_method'],
                kw['internal_evaluator'], kw['rep_count']))
        fs = scores[key].folds
        if kw['fold_indices'] is not None:
            votes.add(tuple(kw['fold_indices']))
            fs = tuple(fs[i] for i in kw['fold_indices'])
        return {'key': key, 'score_mean': float(np.mean(fs))}

    monkeypatch.setattr(engine, '_evaluate_hybrid_config', stored_score)
    # All scores are supplied above. No splitting, allocation fits or importance fits.
    results, _, _, pruned = engine._run_search(
        base_reps={str(i): np.ones((10, 2)) for i in range(6)},
        labels=np.arange(10.), groups=None, models={m: object() for m in models},
        metric_fn=None, n_folds=5, precomputed_folds=[],
        importance_cache_override={'supplied': True}, verbose=False,
        lower_is_better=(metric == 'rmse'),
        adaptive_pruning_schedule=engine.DEFAULT_PRUNING_SCHEDULE,
        **{k: grid[k] for k in ('budgets', 'importance_methods', 'allocation_methods',
                                'internal_evaluators', 'rep_counts')})
    assert pruned and votes == {(0, 1)}
    assert 0 < len(results) < len(scores)
    assert {(s.model, s.budget, s.values) for s in replay.scores} == {
        r['key'] for r in results}


def test_export_requires_all_folds_and_matches_before_redacting(tmp_path, monkeypatch):
    from experiments import _shared, decided_grid
    from experiments.framework import export_reduction_scores as exporter
    from experiments.papers import ledger, plan

    monkeypatch.setattr(plan, 'PAPER2_DATASETS', ('complete', 'partial'))
    monkeypatch.setattr(_shared, 'FULL_BUDGETS', [10])
    models = ['svm', 'dnn']
    monkeypatch.setattr(decided_grid, '_table', lambda: {'complete': {'general': {'models': models}}})
    settings = dict(ledger.default_settings(tmp_path / 'cache', None), n_outer_folds=2)
    monkeypatch.setattr(ledger, 'read_settings', lambda _: settings)

    def stage(kind, n):
        return dict(name='search_' + kind,
                    units={plan.SEARCH_UNIT.format(fold=i): dict(status='ok') for i in range(n)})

    rows = dict(complete=dict(stages=[stage('full', 2), stage('pruned', 2)]),
                partial=dict(stages=[stage('full', 1), stage('pruned', 2)]))
    (tmp_path / 'ledger.json').write_text(json.dumps(dict(rows=rows)))
    grid = full_space_lists()
    scores = [Score(model, 10, (grid['importance_methods'][0], grid['allocation_methods'][0],
                                model, grid['rep_counts'][0]), 0.5, (0.4, 0.6), 5.)
              for model in models]
    identity = dict(metric='rmse', n_folds='2', labels_hash='private', groups_hash='private',
                    cv_splitter_id='private', rep_pool="(('a', 2),)")

    def read(path, models, *, tier):
        assert path.name.startswith('complete__') and tier == 'general'
        return Search(identity.copy(), scores, 0)

    def singles(paths, name, search, models):
        assert search.identity == identity
        return {models[0]: 0.55}

    monkeypatch.setattr(exporter, 'read_search', read)
    monkeypatch.setattr(exporter, 'singles', singles)
    output = tmp_path / 'scores.jsonl.gz'
    exporter.export(tmp_path, output)
    with gzip.open(output, 'rt') as stream:
        payload = stream.read()
    assert 'private' not in payload
    records = [json.loads(line) for line in payload.splitlines()]
    assert [(r['dataset'], r['fold'], r['n_outer_folds']) for r in records] == [
        ('complete', 0, 2), ('complete', 1, 2)]
    for r in records:
        assert r['single'] == {'svm': 0.55}
        assert r['source'] == r['full']
        assert r['source']['scores'][0]['folds'] == [0.4, 0.6]
    with pytest.raises(FileExistsError):
        exporter.export(tmp_path, output)

    direct = list(comparisons(tmp_path, ledger=True))
    assert direct and {r['fold'] for r in direct} == {0, 1}
    assert all(r['origin'] == 'ledger' and r['coverage'] == 'partial' for r in direct)
    assert list(comparisons(output, export=True)) == direct
    bad_export = tmp_path / 'incomplete.jsonl.gz'
    for invalid_rows, message in [
            (records[:1], 'expected 2 outer folds'),
            ([records[0], records[0]], 'inconsistent outer folds'),
            ([dict(records[0], models=['other'])], 'different models')]:
        with gzip.open(bad_export, 'wt') as stream:
            for row in invalid_rows:
                print(json.dumps(row), file=stream)
        with pytest.raises(ValueError, match=message):
            list(comparisons(bad_export, export=True))

    def mismatch(path, models, *, tier):
        result = read(path, models, tier=tier)
        if path.parent.parent.name.endswith('_full') and 'f1s' in path.name:
            result.identity['labels_hash'] = 'different'
        return result

    monkeypatch.setattr(exporter, 'read_search', mismatch)
    invalid = tmp_path / 'unmatched.gz'
    with pytest.raises(ValueError, match='unmatched'):
        exporter.export(tmp_path, invalid)
    assert not invalid.exists()


@pytest.mark.parametrize('metric,expected', [('rmse', 0.25), ('spearman', 0.75)])
def test_paired_scores_keep_pruned_measurement_and_full_rescoring(metric, expected):
    grid = dict(models=['svm'], budgets=[10], importance_methods=['a', 'b'],
                allocation_methods=['c'], internal_evaluators=['match'], rep_counts=[None])
    lists = {k: v for k, v in grid.items() if k not in ('models', 'budgets')}

    def scores(a, b):
        return Search({'metric': metric}, [
            Score('svm', 10, (key, 'c', 'svm', None), value, (value, value), 1.)
            for key, value in [('a', a), ('b', b)]], 0)

    full = scores(0.4, 0.5)
    source = scores(0.75, 0.25)
    result = assess(full, source, grid, {}, paired=True)(lists)['svm']
    assert result['source_best'] == expected
    assert result['source_best_on_full'] == result['best'] == (0.4 if metric == 'rmse' else 0.5)
    held = assess(full, source, grid, {})(lists)['svm']
    assert held['source_best'] == result['source_best_on_full']
    assert 'source_best_on_full' not in held
