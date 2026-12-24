"""Undefined allocation scores must not outrank valid scores."""
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from kirby import _view_order as order


def test_negative_scores_and_ties():
    scores = dict(z=-0.1, a=-0.1, x=np.nan, y=np.inf, b=-2.0)
    assert order.ranked(scores, scores) == ['z', 'a', 'b', 'x', 'y']
    assert order.ranked(scores, scores, by_name=True) == ['a', 'z', 'b', 'x', 'y']
    assert order.ranked(['x', 'f', 'z'], scores) == ['z', 'x', 'f']
    assert order.changed_selections('za', scores, (2, None)) == {}


def test_only_affected_selections_require_new_scores():
    scores = dict(a=np.nan, b=np.nan, c=0.5, d=0.8, e=0.2)
    assert order.changed_selections(scores, scores, (2, 5, None)) == {
        2: (('a', 'b'), ('d', 'c'))}
    cache = {(0, 'dnn'): dict(zip(scores, range(5))),
             (1, 'dnn', 'spearman'): scores}
    affected = order.changes({'all': scores}, ['dnn', 'svm'], [2, None],
                             2, cache, 'spearman')
    assert affected == {('all', 'dnn', 2): {1: ('c', 'd')}}
    good = ('all', 'performance_weighted', 10, 'deeplift', 'gp', 'svm', 2)
    bad = (*good[:5], 'dnn', 2)
    old = dict(fold0_done=True, fold0_results=[(bad, 1), (good, 2)],
               dropped_pairs={'dnn': [1]})
    assert order.resume(old, affected) == dict(fold0_done=False, fold0_results=[(good, 2)])
    recent = dict(old, corrected_view_sets=affected)
    assert order.resume(recent, affected) is recent
    selected = affected['all', 'dnn', 2]
    with pytest.raises(ValueError, match='different selection'):
        order.check(SimpleNamespace(), selected, 'test')
    order.check(SimpleNamespace(_corrected_view_sets=selected), selected, 'test')


@pytest.mark.parametrize('signal', [True, False])
def test_actual_search_and_rebuild_agree_on_views(tmp_path, monkeypatch, signal):
    engine = import_module('kirby.find_best_hybrid')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    scores = dict(a=np.nan, b=np.nan, c=0.5, d=0.8, e=0.2)
    rng = np.random.default_rng(42)
    labels = rng.normal(size=36)
    views = {name: rng.normal(size=(36, 8)) for name in scores}
    importance = {name: np.arange(8.) for name in scores}
    if signal:
        labels = views['d'][:, -1] + views['c'][:, -1]
    model = engine.get_model('gp', 'regression')
    if not signal:
        from sklearn.gaussian_process import GaussianProcessRegressor
        model = GaussianProcessRegressor(kernel=engine._gp_rbf_white(length_scale=0.0177),
                                         optimizer=None, normalize_y=True)

    def score():
        return engine._evaluate_hybrid_config(
            views, labels, 'performance_weighted', 10, 'deeplift', model, 'gp',
            internal_evaluator='dnn', groups=np.repeat(np.arange(6), 6),
            n_folds=5, metric_fn=engine.BUILTIN_METRICS['spearman'][0],
            metric_name='spearman', lower_is_better=False,
            seed=42, augmentation_strategy='none',
            precomputed_folds=[(np.arange(24), np.arange(24, 36))],
            importance_cache={(0, 'deeplift'): importance},
            alloc_cache={(0, 'dnn', 'spearman'): scores},
            fold_indices=[0], rep_count=2, task_type='regression',
            dataset_name='example', require_complete_search=True,
            use_hybrid_eval_cache=False)

    if not signal:
        with pytest.raises(ValueError, match='1 distinct finite predictions.*0 of 288'):
            score()
        return
    result = score()
    # Ensure the same reader used for timeout reports accepts an actual fit.
    import pickle
    from experiments.papers import pruning_progress
    path = tmp_path / 'fit.ckpt.pkl'
    path.write_bytes(pickle.dumps(dict(payload=dict(fold0_results=[((), result)]))))
    recovered = pruning_progress._read(path)['payload']['fold0_results'][0][1]
    assert engine._valid_pruning_score(recovered, 1)
    assert result['features_by_fold'] == [result['n_features']]
    assert set(result['blueprint'].allocation_per_fold[0]) == {'c', 'd'}
    chosen, _ = engine.restrict_to_rep_count(views, result['blueprint'], scores)
    assert set(chosen) == {'c', 'd'}
    assert np.isfinite(result['score_mean'])


def test_reuse_requires_matching_view_selection_and_augmentation_fraction(tmp_path, monkeypatch):
    engine = import_module('kirby.find_best_hybrid')
    from kirby.result_cache import ResultCache
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    calls = []
    affected = {}
    monkeypatch.setattr(engine._view_order, 'changes', lambda *a, **kw: affected)
    monkeypatch.setattr(engine, '_model_cache_name', lambda *a: 'gp#settings')

    def evaluate(**kw):
        calls.append(kw['augmentation_fraction'])
        return dict(score_mean=1., score_std=0., fold_scores=[1., 1.],
                    model='gp', internal_evaluator='dnn', budget=10, step_size=5,
                    allocation_method='performance_weighted', importance_method='deeplift',
                    blueprint=SimpleNamespace())

    monkeypatch.setattr(engine, '_evaluate_hybrid_config', evaluate)

    def search(fraction):
        results, *_ = engine._run_search(
            base_reps={k: np.ones((6, 2)) for k in 'abc'}, labels=np.arange(6.),
            groups=None, models={'gp': object()}, metric_fn=None, n_folds=2,
            precomputed_folds=[], importance_cache_override={'supplied': True},
            budgets=[10], internal_evaluators=['dnn'], importance_methods=['deeplift'],
            allocation_methods=['performance_weighted'], rep_counts=[2], verbose=False,
            result_db_dataset='example', result_db_cache_dir=tmp_path,
            result_db_identity={'tier': 'general'}, require_complete_search=True,
            augmentation_strategy='capped', augmentation_fraction=fraction,
            result_db_config_const={'aug_strategy': 'capped', 'augmentation_fraction': fraction})
        assert len(results) == 1

    search(.05)
    affected['all', 'dnn', 2] = {0: ('b', 'c')}
    search(.1)
    search(.1)
    with pytest.raises(ValueError, match='different selection of views'):
        search(.05)
    assert calls == [.05, .1]
    with ResultCache('example', cache_dir=tmp_path) as db:
        records = db.fetch_rows({'tier': 'general'})
        assert sorted(r['augmentation_fraction'] for r in records) == ['0.05', '0.1']
        saved = next(r for r in records if r['augmentation_fraction'] == '0.1')
        db.upsert_rows([dict(saved, step_size=10, score_mean=2.)])
    search(.1)
    assert calls == [.05, .1]
