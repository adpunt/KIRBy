"""A failed fit in a Papers search must never take part in a pruning vote."""
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import _shared, decided_grid

engine = import_module('kirby.find_best_hybrid')


@pytest.mark.parametrize('lower', [True, False])
@pytest.mark.parametrize('another', ['seventh', 'only_duplicates', 'second_condition'])
def test_papers_continue_until_distinct_or_exhausted(monkeypatch, lower, another):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')

    def search(indices):
        rows = [dict(model='svm', allocation_method=f'method_{i}', budget=10,
                     score_mean=(1 if lower else -1) * min(i, 7), blueprint=i)
                for i in indices]
        return SimpleNamespace(lower_is_better=lower, all_results=rows, metric_name='rmse')

    first = search(range(1, 9))
    first.all_results.extend([dict(first.all_results[0]),
                              dict(first.all_results[0], budget=25, blueprint=50)])
    conditions = {'none': first}
    if another == 'second_condition':
        conditions['second'] = search([9])
    monkeypatch.setattr(_shared, 'fold_searches', lambda *a, **kw: conditions)
    monkeypatch.setattr(_shared, 'top_base_reps', lambda *a, **kw: {'selected': [{'rep': 'view'}]})
    monkeypatch.setattr(_shared, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    checked = []

    def build(train, test, y, bp, **kw):
        checked.append(bp)
        different = ((another == 'seventh' and bp >= 7)
                     or (another == 'second_condition' and bp == 9))
        return None, None, {'view': {'selected_indices': [int(different)]}}

    monkeypatch.setattr(_shared, 'build_fold_hybrid', build)
    r = _shared.fold_standard_selection(
        {'view': np.arange(60).reshape(20, 3)}, np.arange(20), None, train_idx=np.arange(15),
        fold_i=0, n_outer_folds=5, dataset_name='herg_ki', models=['svm'],
        task_type='regression', metric='rmse', domain='molecular', budget=10)['svm']
    expected = {'seventh': 7, 'only_duplicates': 8, 'second_condition': 9}[another]
    assert checked == list(range(1, expected + 1))
    assert all('rank' not in row and 'aug_condition' not in row for row in first.all_results)
    assert r['hybrids'][0]['rank'] == 1
    if another == 'seventh':
        assert r['hybrids'][1]['rank'] == 7
        assert len(r['hybrids'][1]['tied_with']) == 1
        assert r['hybrids'][1]['tied_with'][0].startswith('method_8/')
    elif another == 'second_condition':
        assert r['hybrids'][1]['aug_condition'] == 'second'
    else:
        assert len(r['hybrids']) == 1 and len(r['hybrids_skipped_identical_features']) == 7


@pytest.mark.parametrize('voting', [True, False])
@pytest.mark.parametrize('failure', ['exception', 'undefined'])
def test_first_failed_configuration_stops_before_pruning_or_publication(
        tmp_path, monkeypatch, voting, failure):
    grid = decided_grid.full_space_lists()
    calls = []
    saved = []

    class Store:
        def __init__(self, *args, **kwargs):
            pass

        def fetch_rows(self, *args, **kwargs):
            return []

        def upsert_rows(self, results):
            saved.extend(results)

        def close(self):
            saved.append('closed')

    def evaluate(**kw):
        calls.append(kw['fold_indices'])
        if len(calls) == 1:
            return dict(score_mean=1.)
        if failure == 'undefined':
            return dict(score_mean=np.nan)
        raise ValueError('failed fit')

    monkeypatch.setattr(import_module('kirby.result_cache'), 'ResultCache', Store)
    monkeypatch.setattr(engine, '_result_to_db_row', lambda identity, r, *a: r['score_mean'])
    monkeypatch.setattr(engine, '_evaluate_hybrid_config', evaluate)
    with pytest.raises((RuntimeError, ValueError), match='failed fit|No finite score'):
        engine._run_search(
            base_reps={str(i): np.ones((10, 2)) for i in range(6)},
            labels=np.arange(10.), groups=None, models={'dnn': object(), 'svm': object()},
            metric_fn=None, n_folds=5, precomputed_folds=[], require_complete_search=True,
            importance_cache_override={'supplied': True}, verbose=False,
            adaptive_pruning_schedule=engine.DEFAULT_PRUNING_SCHEDULE if voting else None,
            checkpoint_path=tmp_path / 'checkpoint.pkl',
            result_db_dataset='synthetic', result_db_cache_dir=tmp_path, result_db_identity={},
            **{k: grid[k] for k in ('budgets', 'importance_methods', 'allocation_methods',
                                    'internal_evaluators', 'rep_counts')})
    assert len(calls) == 2
    assert all((folds is not None) == voting for folds in calls)
    assert saved == (['closed'] if voting else [1., 'closed'])
    assert not (tmp_path / 'checkpoint.pkl').exists()


@pytest.mark.parametrize('target', ['general', 'general_distance', 'similarity'])
@pytest.mark.parametrize('failure', ['returned', 'raised'])
@pytest.mark.parametrize('explicit', [True, False])
def test_papers_fold_cannot_skip_incomplete_search(monkeypatch, target, failure, explicit):
    if not explicit:
        monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    for name in ('KIRBY_PAPERS_CLEAN_READ', 'KIRBY_REDUCED_SEARCH', 'KIRBY_SEARCH_BUDGETS'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setattr(_shared, '_FOLD_SEARCH_MEMO', {})
    monkeypatch.setattr(_shared, 'top_hybrids', lambda *a, **k: {'selected': []})
    monkeypatch.setattr(_shared, 'top_base_reps', lambda *a, **k: {'selected': []})
    kinds = []

    def fit(**kw):
        assert kw['require_complete_search']
        kinds.append(kw.get('objective') or kw['tier'])
        failed = kinds[-1] == target
        if failed and failure == 'raised':
            raise RuntimeError('incomplete search')
        return SimpleNamespace(lower_is_better=True,
                               config_failures=[('model', 'incomplete search')] if failed else [])

    monkeypatch.setattr(engine, 'find_best_hybrid', fit)
    with pytest.raises((RuntimeError, ValueError), match='incomplete search'):
        _shared.fold_neighbour_space_recipes(
            {'x': np.ones((15, 20))}, np.arange(15.), np.arange(15), train_idx=np.arange(12),
            fold_i=0, n_outer_folds=5, dataset_name='caco2', task_type='regression',
            metric='rmse', require_complete_search=explicit)
    assert kinds[-1] == target


@pytest.mark.parametrize('problem', ['error', 'empty'])
def test_failed_comparison_is_not_evidence_of_distinct_features(monkeypatch, problem):
    candidates = [dict(label='a', blueprint='a'), dict(label='b', blueprint='b')]

    def build(*args, **kwargs):
        if problem == 'error':
            raise ValueError('comparison interrupted')
        return None, None, {'x': {'selected_indices': []}}

    monkeypatch.setattr(_shared, 'build_fold_hybrid', build)
    monkeypatch.setattr(_shared, 'get_model_factories', lambda *args, **kwargs: {})
    monkeypatch.setattr(_shared, 'fold_hybrid_scoring_kwargs', lambda *args, **kwargs: {})
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    with pytest.raises(ValueError, match='feature comparison failed'):
        _shared._distinct_feature_hybrids(
            candidates, 2, reps={'x': np.ones((15, 20))}, labels=np.arange(15.),
            groups=None, train_idx=np.arange(12), augmentations=None, model='svm',
            dataset_name='caco2', task_type='regression', metric='rmse',
            domain='molecular', lower_is_better=True)


def test_papers_does_not_reuse_a_partial_result_from_memory(monkeypatch):
    for name in ('KIRBY_PAPERS_RUN', 'KIRBY_PAPERS_CLEAN_READ', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_shared, '_FOLD_SEARCH_MEMO', {})
    calls = []

    def run(*args, **kwargs):
        if kwargs['require_complete_search']:
            calls.append('complete')
            raise ValueError('failed configuration')
        calls.append('partial')
        return {'none': None}

    monkeypatch.setattr(_shared, 'search_on_fold', run)
    args = (dict(x=np.ones((15, 20))), np.arange(15.), np.arange(15))
    kw = dict(train_idx=np.arange(12), fold_i=0, n_outer_folds=5, dataset_name='caco2',
              task_type='regression', metric='rmse')
    assert _shared.fold_searches(*args, **kw) == {'none': None}
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    with pytest.raises(ValueError, match='failed configuration'):
        _shared.fold_searches(*args, **kw)
    assert calls == ['partial', 'complete']


def test_capped_replacing_the_last_feature_does_not_make_another_hybrid(monkeypatch):
    """A donor can displace every selected feature of a particular view."""
    from kirby import hybrid
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    # Keep a fixed ranking and let the five added features displace the
    # five from view b. The other candidate already used just view a.
    class Importance:
        def __init__(self, **kwargs):
            self.feature_importances_ = np.arange(10, 0, -1)

        def fit(self, x, y):
            return self

    monkeypatch.setattr(hybrid, 'RandomForestRegressor', Importance)
    monkeypatch.setattr(hybrid, '_evaluate_allocation', lambda x, *a, **kw: float(x[0, -1]))
    x = np.zeros((10, 10))
    y = np.arange(10.)
    donor = np.ones((10, 5))
    base = {name: dict(selected_indices=np.arange(5), n_features=5) for name in ('a', 'b')}
    result = hybrid.augment_capped(
        x[:8], x[8:], base, {'d': donor[:8]}, {'d': donor[8:]}, y[:8], y[8:],
        None, None, False, 10, precomputed_ranking=(donor[:8], donor[8:], [('d', i) for i in range(5)]))
    assert result['n_base_dropped'] == 5 and base['b']['n_features'] == 0
    base['augmentation_info'] = result['augmentation_info']
    same = dict(a=base['a'], augmentation_info=base['augmentation_info'])
    different = dict(same, a=dict(selected_indices=[1, 2, 3, 4, 5]))
    assert _shared.hybrid_feature_signature(base) == _shared.hybrid_feature_signature(same)
    assert _shared.hybrid_feature_signature(base) != _shared.hybrid_feature_signature(different)
    assert _shared.hybrid_feature_signature(base) != _shared.hybrid_feature_signature({'a': base['a']})
