"""A constant internal prediction must never invent a feature budget split or a score."""
from contextlib import closing
from importlib import import_module
import sqlite3

import numpy as np
import pytest

from kirby import _undefined_spearman as undefined, hybrid, result_cache

engine = import_module('kirby.find_best_hybrid')
_real_evaluator = hybrid._evaluate_allocation


def _search(root, monkeypatch, calls, *, problem='constant', pruning=True, methods=('gp', 'rf'),
            augmentation='none', allocation='performance_weighted', order='abc'):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    monkeypatch.setenv('KIRBY_STANDARD_PRUNED', '1' if pruning else '')
    monkeypatch.setenv('KIRBY_TUNE', '0')
    rng = np.random.default_rng(72523)
    labels = rng.normal(size=120)
    groups = np.repeat(np.arange(30), 4)
    x = {k: labels[:, None] + rng.normal(size=(120, 12)) * .7 for k in 'abc'}
    reps = {k: x[k] for k in order}

    def importance(train, y, **kwargs):
        return {k: np.arange(12., 0., -1.) for k in train}

    def allocation_fit(train, valid, y, observed, *, internal_evaluator=None, **kwargs):
        if internal_evaluator is None:
            return _real_evaluator(train, valid, y, observed, **kwargs)
        calls.append(internal_evaluator)
        if internal_evaluator != 'gp':
            return .5, observed
        if problem == 'exception':
            raise RuntimeError('broken fit')
        if problem == 'missing':
            return -np.inf, None
        if problem == 'invalid' and calls.count('gp') == 1:
            return 0., np.full(observed.shape, np.nan)
        if problem == 'early' and calls.count('gp') > 3:
            return .5, observed
        if problem == 'late' and calls.count('gp') <= 12:
            return .5, observed
        if problem == 'changed':
            return .5, observed
        return 0., np.full(observed.shape, np.mean(y))

    monkeypatch.setattr(hybrid, 'compute_feature_importance', importance)
    monkeypatch.setattr(hybrid, '_evaluate_allocation', allocation_fit)
    extras = None if augmentation == 'none' else {'extra': np.eye(120, 3)}
    return engine.find_best_hybrid(
        base_reps=reps, labels=labels, groups=groups, models=['svm'], budgets=[10],
        allocation_methods=[allocation], importance_methods=['deeplift'],
        rep_counts=[2, None], metric='spearman', task_type='regression', tier='general',
        n_folds=5, seed=42, augmentation_strategy=augmentation, augmentations=extras,
        cache=True, cache_dir=str(root), dataset_name='example', cache_namespace='ocv5f0s42',
        internal_evaluators=list(methods), require_complete_search=True,
        match_unaugmented_models=True, verbose=False,
        adaptive_pruning_schedule=(dict(vote_folds=2, axis_vote_rules={
            'rep_count': dict(top_n=1, threshold=.1)}) if pruning else None))


def _records(root):
    with closing(sqlite3.connect(result_cache.db_path_for('example__ocv5f0s42', root))) as db:
        scores = db.execute('SELECT internal_evaluator,rep_count,score_mean FROM results WHERE rep_subset=\'all\' '
                            'ORDER BY rep_count').fetchall()
        return scores, list(undefined.read(db, inner_folds=5, vote_folds=2))


@pytest.mark.parametrize('pruning,method,allocation', [
    (True, 'none', 'performance_weighted'), (True, 'uncapped', 'softmax_T1'),
    (True, 'capped', 'wglobal_power2'), (False, 'none', 'performance_weighted'),
])
def test_only_complete_alternatives_can_win(tmp_path, monkeypatch, pruning, method, allocation):
    calls = []
    args = dict(pruning=pruning, augmentation=method, allocation=allocation)
    result = _search(tmp_path, monkeypatch, calls, **args)
    best = result.best_by_model['svm']
    assert best['internal_evaluator'] == 'rf' and np.isfinite(best['fold_scores']).all()
    scores, exclusions = _records(tmp_path)
    assert scores and {s[0] for s in scores} == {'rf'}
    assert len(exclusions) == 2
    n = 2 if pruning else 5
    for key, proof in exclusions:
        assert key['internal_evaluator'] == 'gp' and key['aug_strategy'] == method
        assert proof['fold_scores'] == proof['features_by_fold'] == [None] * n
        assert len(proof['constant']) == n
        for stats in proof['constant'].values():
            assert stats['allocation_views'] == (['a', 'b'] if key['rep_count'] == '2' else list('abc'))
            assert 2 <= stats['distinct_labels'] <= stats['samples'] < 24
            assert stats['distinct_predictions'] == 1
    assert calls.count('gp') == 15
    calls.clear()
    repeat = _search(tmp_path, monkeypatch, calls, **args)
    assert repeat.best_by_model['svm']['score_mean'] == best['score_mean']
    assert not calls and _records(tmp_path) == (scores, exclusions)


@pytest.mark.parametrize('problem', ['exception', 'invalid', 'missing'])
def test_one_unproven_view_still_stops_the_search(tmp_path, monkeypatch, problem):
    with pytest.raises(ValueError, match='representations could be scored'):
        _search(tmp_path, monkeypatch, [], problem=problem)
    assert _records(tmp_path) == ([], [])


@pytest.mark.parametrize('pruning', [True, False])
def test_a_whole_missing_model_and_budget_still_blocks_the_result(tmp_path, monkeypatch, pruning):
    with pytest.raises(ValueError, match='No complete score for required model and budget') as exc:
        _search(tmp_path, monkeypatch, [], methods=['gp'], pruning=pruning)
    assert isinstance(exc.value, undefined.NoCompleteScore) is (not pruning)
    scores, excluded = _records(tmp_path)
    assert not scores and len(excluded) == 2


def test_only_failed_views_from_old_scores_get_checked_once(tmp_path, monkeypatch):
    # Stop before the first refusal is recorded, leaving only the old allocation files.
    calls = []
    with monkeypatch.context() as patch:
        def interrupt(*a, **kwargs):
            raise InterruptedError('before recording')
        patch.setattr(undefined, 'save', interrupt)
        with pytest.raises(InterruptedError):
            _search(tmp_path, patch, calls)
    assert calls.count('gp') == 15
    calls.clear()
    _search(tmp_path, monkeypatch, calls)
    assert calls == ['gp'] * 6  # three views on each of the two pruning folds
    scores, excluded = _records(tmp_path)
    assert scores and len(excluded) == 2


def test_failure_replay_needs_the_same_prediction_and_selected_views(tmp_path, monkeypatch):
    calls = []
    _search(tmp_path, monkeypatch, calls)
    with pytest.raises(ValueError, match='Changed allocation'):
        _search(tmp_path, monkeypatch, [], order='cba')


def test_no_hybrid_has_no_width_and_needs_exact_view_evidence(tmp_path, monkeypatch):
    _search(tmp_path, monkeypatch, [])
    _, excluded = _records(tmp_path)
    key, proof = next((k, p) for k, p in excluded if k['rep_count'] == '2')
    for names in ([], ['a'], ['a', 'a'], ['a', 'b', 'c'], ['b', 'a'], ['a', 'unregistered']):
        altered = dict(proof['constant']['0'], allocation_views=names)
        with pytest.raises(ValueError, match='Invalid evidence'):
            undefined.validate(key, dict(proof, constant={**proof['constant'], '0': altered}))
    with pytest.raises(ValueError, match='Invalid evidence'):
        undefined.validate(key, dict(proof, features_by_fold=[10, None]))
    with pytest.raises(ValueError, match='Invalid evidence'):
        undefined.validate(dict(key, allocation_method='equal'), proof)
    with pytest.raises(ValueError, match='Invalid evidence'):
        undefined.validate(dict(key, rep_subset='no_a'), proof)


@pytest.mark.parametrize('problem,folds,missing', [('early', 2, '0'), ('late', 5, '4')])
def test_never_rank_a_mean_over_just_the_successful_folds(tmp_path, monkeypatch, problem, folds, missing):
    _search(tmp_path, monkeypatch, [], problem=problem)
    scores, exclusions = _records(tmp_path)
    assert {s[0] for s in scores} == {'rf'} and exclusions
    if problem == 'late':
        with closing(sqlite3.connect(result_cache.db_path_for('example__ocv5f0s42', tmp_path))) as db:
            assert db.execute('SELECT rep_subset FROM results WHERE internal_evaluator=?',
                              ('gp',)).fetchall() == [(engine.PRUNED_FOLD0_SUBSET + 'all',)]
    for key, evidence in exclusions:
        assert key['internal_evaluator'] == 'gp'
        assert set(evidence['constant']) == {missing}
        assert len(evidence['fold_scores']) == folds
        for i, (score, width) in enumerate(zip(evidence['fold_scores'], evidence['features_by_fold'])):
            if i == int(missing):
                assert score is width is None
            else:
                assert np.isfinite(score) and width > 0


def test_an_undefined_old_score_does_not_prove_constant_predictions(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        def interrupt(*a, **kwargs):
            raise InterruptedError
        patch.setattr(undefined, 'save', interrupt)
        with pytest.raises(InterruptedError):
            _search(tmp_path, patch, [])
    with pytest.raises(ValueError, match='representations could be scored'):
        _search(tmp_path, monkeypatch, [], problem='changed')
    assert _records(tmp_path) == ([], [])


def test_repeat_real_gp_on_exact_training_split_for_saved_undefined_scores(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'example')
    y = np.arange(120.)
    groups = np.repeat(np.arange(30), 4)
    it, iv = hybrid.internal_holdout_split(len(y), y, groups, dataset_name='example')
    x = y[:, None].copy()
    x[iv] = 0.
    views = {'a': x, 'b': x ** 2}
    scores = dict.fromkeys(views, np.nan)
    cache = {(0, 'gp', 'spearman'): scores, (0, 'gp'): dict.fromkeys(views, 0.)}
    with pytest.raises(hybrid.NoAllocationScores) as error:
        hybrid._require_scored_reps(scores, 'predictive', 'test', val_labels=y[iv])
    memo = {}
    evidence = engine._constant_allocation(error.value, views, y, groups, 'example', 0, 'gp',
                                           cache, memo)
    assert evidence == dict(samples=len(iv), distinct_labels=len(iv), distinct_predictions=1,
                            allocation_views=['a', 'b'])
    assert set(memo) == {(0, 'gp', name) for name in views}
    assert len(it) + len(iv) == len(y)
    assert not set(groups[it]).intersection(groups[iv])


@pytest.mark.parametrize('unscored', [('none',), ('capped',), ('none', 'capped', 'uncapped'), ()])
def test_reduced_completes_the_other_choices_without_releasing_a_partial_result(
        tmp_path, monkeypatch, unscored):
    from experiments import _shared, reduced_search
    from experiments.papers import additional_search

    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', '{}')
    monkeypatch.setattr(reduced_search, 'reduce_search', lambda *a: 'verified')
    choices = ('none', 'capped', 'uncapped')
    monkeypatch.setattr(additional_search, 'selected_conditions', lambda *a: choices)
    called = []
    labels = np.arange(40.)[::-1]

    def run(**kw):
        method = kw['augmentation_strategy']
        called.append(method)
        assert kw['require_complete_search']
        assert np.array_equal(kw['labels'], labels[:32])
        if not unscored:
            raise ValueError('No complete score for required model and budget')
        if method in unscored:
            raise undefined.NoCompleteScore("No complete score for required model and budget [('gp', 10)]")
        return object()

    monkeypatch.setattr(engine, 'find_best_hybrid', run)
    with pytest.raises(ValueError) as error:
        _shared.search_on_fold(
            {'first': labels[:, None]}, labels, None, train_idx=np.arange(32),
            fold_i=0, n_outer_folds=5, dataset_name='ginkgo_acsins',
            augmentations={'extra': labels[:, None]}, task_type='regression',
            metric='spearman', input_kind='vector', fixed_grid={'budgets': [10]})
    if unscored:
        assert tuple(called) == choices
        assert 'Incomplete Reduced search' in str(error.value)
        for method in choices:
            label = 'original' if method == 'none' else method
            assert (f' | {label} | ' in str(error.value)) == (method in unscored)
    else:
        # Identical text without the checked evidence must stop immediately.
        assert called == ['none']
        assert 'Incomplete Reduced search' not in str(error.value)
