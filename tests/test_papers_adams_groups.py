"""Adams uses random folds as groups. All inputs and stored scores here are synthetic."""
from contextlib import closing
from importlib import import_module
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared, dataset_policy
from experiments.papers import audit, full_search_audit, plan, search_inputs
from kirby.registry import require
from test_papers_pruned_coverage import _fold


engine = import_module('kirby.find_best_hybrid')
TASKS = {
    'flab_binding_adams': ('classification', 'auc'),
    'flab_expression_adams': ('regression', 'spearman'),
}


@pytest.fixture(params=tuple(TASKS))
def adams(request, monkeypatch):
    # The survey script sets warning, import and tokenizer defaults at import.
    with warnings.catch_warnings(), monkeypatch.context() as patch:
        patch.setattr(sys, 'path', sys.path.copy())
        patch.setenv('TOKENIZERS_PARALLELISM', 'false')
        survey = import_module('antibody_baseline_survey')
    task = request.param
    spec = require(task)
    assert (spec.task_type, spec.metric) == TASKS[task]
    source, strategy = survey.DATASET_REGISTRY[task]
    assert (source, strategy) == ('flab', 'random_folds')
    rows = np.arange(100)
    labels = (rows % 5 < 2).astype(int) if spec.task_type == 'classification' else rows.astype(float)
    groups, count = survey._assign_groups(
        ['H'] * len(rows), ['L'] * len(rows), strategy, {},
        labels=labels, task_type=spec.task_type)
    assert count == 5
    np.testing.assert_array_equal(np.bincount(groups), [20] * 5)
    # Binding shuffles inside each class. Expression shuffles the full set.
    blocks = [rows[labels == c] for c in (0, 1)] if spec.task_type == 'classification' else [rows]
    rng = np.random.RandomState(42)
    for block in blocks:
        shuffled = rng.permutation(block)
        for fold in range(5):
            assert np.all(groups[shuffled[fold::5]] == fold)
    reps = {'a': rows[:, None], 'b': (rows ** 2)[:, None]}
    folds = engine.nested_cv_outer_folds(reps, labels, groups, 5, 42, spec.task_type)
    return task, spec, reps, labels, groups, folds


def test_each_inner_holdout_has_one_group_and_no_similarity_score(adams):
    _, spec, reps, labels, groups, folds = adams
    assert len(folds) == 5
    np.testing.assert_array_equal(np.sort(np.concatenate([va for _, va in folds])), np.arange(100))
    for train, held in folds:
        assert len(set(groups[held])) == 1
        assert set(groups[train]).isdisjoint(groups[held])
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Only 4 unique groups for 5-fold CV')
            inner, grouped = engine._make_cv_splitter(
                groups[train], engine.DEFAULT_N_FOLDS, 42, task_type=spec.task_type,
                input_kind='vector', label_horizon=0, shrink_to_fit=True)
        assert grouped
        scores = []
        held_groups = set()
        for fit, val in inner.split(reps['a'][train], labels[train], groups[train]):
            rows = train[val]
            # Neither too few samples nor constant labels can explain the missing score.
            assert len(rows) == 20 and len(set(labels[rows])) > 1
            assert len(set(groups[rows])) == 1
            assert set(groups[train[fit]]).isdisjoint(groups[rows])
            held_groups.update(groups[rows])
            scores.append(engine._readacross_objective_score(
                reps['a'][rows], labels[rows], groups[rows], is_clf=spec.task_type == 'classification'))
        assert held_groups == set(groups[train])
        assert np.isnan(scores).all()
        mean, defined, total = engine._geometry_fold_mean(scores)
        assert (defined, total) == (0, 4) and np.isnan(mean)


def test_only_similarity_is_undefined_for_the_two_adams_tasks(adams):
    task, spec, _, labels, _, _ = adams
    undefined = dataset_policy.similarity_objective_undefined
    reason = undefined(task)
    assert reason and 'group' in reason.lower()
    assert undefined(task, labels, spec.task_type) == reason
    assert undefined('ginkgo_hic')
    assert undefined(task.replace('_adams', '_koenig')) is None
    row = plan.build_row(task, n_folds=5)
    units = {stage['name']: set(stage['units']) for stage in row['stages']}
    assert row['dataset'] == task and row['papers'] == [2, 3]
    assert units['paper2'] and units['paper3']
    assert units['search_pruned'] == units['search_fast'] == {f'search_f{i}' for i in range(5)}
    models = plan._registered_models(task)
    assert models and units['full_check'] == {
        f'full__{model}__f{i}' for model in models for i in range(5)}
    for space in ('full', 'fast'):
        searches = full_search_audit._searches(task, grids=search_inputs.expected_grid(task, space))
        assert set(searches) == {('general', 'predictive'), ('general_distance', 'predictive')}
        _, metric, general = searches['general', 'predictive']
        _, distance_metric, distance = searches['general_distance', 'predictive']
        assert metric == distance_metric == spec.metric
        assert tuple(general['models']) == tuple(models)
        assert distance['models'] == distance['internal_evaluators'] == ['knn']


def test_worker_keeps_both_predictive_searches_and_reports_unavailable_similarity(adams, monkeypatch):
    task, spec, reps, labels, groups, folds = adams
    train, _ = folds[0]
    calls = []

    def searches(*args, **options):
        assert options['dataset_name'] == task and options['require_complete_search']
        np.testing.assert_array_equal(options['train_idx'], train)
        assert options.get('objective') in (None, 'predictive')
        calls.append(options['tier'])
        return {'none': SimpleNamespace(tier=options['tier'], lower_is_better=spec.lower_is_better)}

    def ranked(search, model, **kwargs):
        if search.tier == 'general_distance':
            assert model == 'knn'
            names = ['distance']
        else:
            names = ['general1', 'general2']
        return {'selected': [dict(label=name, blueprint=name, score_mean=0.5) for name in names]}

    monkeypatch.setattr(_shared, 'fold_searches', searches)
    monkeypatch.setattr(_shared, 'top_base_reps',
                        lambda *a, **kw: {'selected': [{'rep': name} for name in reps]})
    monkeypatch.setattr(_shared, 'top_hybrids', ranked)
    monkeypatch.setattr(_shared, '_distinct_feature_hybrids', lambda entries, n, **kw: (entries[:n], []))
    result = _shared.fold_neighbour_space_recipes(
        reps, labels, groups, train_idx=train, fold_i=0, n_outer_folds=5,
        dataset_name=task, task_type=spec.task_type, metric=spec.metric, require_complete_search=True)
    assert calls == ['general', 'general_distance']
    assert set(result) == set(plan._registered_models(task))
    for selection in result.values():
        assert selection['recipes'] == {
            'hybrid': ('general1', 'none'), 'hybrid__general2': ('general2', 'none'),
            'hybrid__distance1': ('distance', 'none')}
        assert set(selection['unavailable']) == {'hybrid_similarity'}
        assert dataset_policy.similarity_objective_undefined(task) in selection['unavailable']['hybrid_similarity']


@pytest.mark.parametrize('tier,title', [('general', 'general'), ('general_distance', 'kNN')])
def test_saved_pruned_fold_still_requires_both_predictive_searches(tmp_path, adams, tier, title):
    task = adams[0]
    path, args = _fold(tmp_path, task, similarity=False)
    _, marker = search_inputs._paths(args[0], task, 'pruned', 0)
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), inner_folds=4)))
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE results SET fold_scores_json='[0.2,0.2,0.2,0.2]'")
        db.commit()
        audit.verify_search_scores(*args)
        db.execute('DELETE FROM results WHERE tier=?', (tier,))
        db.commit()
    with pytest.raises(ValueError, match=f'Missing {title} search scores'):
        audit.verify_search_scores(*args)
