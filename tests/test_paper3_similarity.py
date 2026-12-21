"""Paper 3 checks on artificial features and labels."""
import numpy as np
import pytest
from experiments import decided_grid as grid
from experiments.similarity import (
    s01_similarity_baseline as s01, s02_hybrid_similarity as s02,
    s05_knn_prediction as s05, s08_optimal_dimension as s08,
    s09_cross_dataset_summary as s09, s10_importance_downstream as s10,
    similarity_helpers as helpers,
)


def test_only_correlation(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '1')
    assert helpers.experiment_folds(list(range(5))) == [0]
    x = np.arange(20.).reshape(-1, 1)
    y = x.ravel()
    assert s01._pair_feature_distance(x, [0], [1], 'manhattan') == [1.]
    x[[13, 19]] = x[[19, 13]]
    pairs = helpers.sac_pair_sample(6, 5000)
    axes = helpers.knn_axes('herg_ki', 20)
    rec = s01._score_rep_fold(
        'a', x, np.arange(14), np.arange(14, 20), y[:14], y[14:], axes,
        pairs=pairs, perm_ranks=helpers.permuted_delta_ranks(y[14:], *pairs),
        viol_ref=None, is_classification=False)
    summary = s01._summarise([{'reps': {'a': rec}}], ['a'], axes)
    assert len(summary['a']) == len(axes['metrics'])
    for score in summary['a'].values():
        assert 'sali_mean_mean' not in score and 'violation_rate_mean' not in score
    assert summary['a']['manhattan']['sac_rho_mean'] is not None


def test_paper3_spearman_and_shuffled_spreads_only(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setattr(helpers, 'spearmanr', lambda *a: pytest.fail('unexpected hypothesis test'))
    x = np.array([0., 2., 2., 8., 5.])
    y = np.array([2., 1., 4., 4., 9.])
    expected = np.corrcoef([1, 2.5, 2.5, 5, 4], [2, 1, 3.5, 3.5, 5])[0, 1]
    assert helpers.rank_correlation(x, y) == expected
    assert np.isnan(helpers.rank_correlation(x, np.ones_like(x)))
    assert np.isnan(helpers.rank_correlation(x, np.array([0., 1., 2., np.nan, 4.])))
    pairs = helpers.sac_pair_sample(len(y), 5000)
    distance = np.abs(x[:, None] - x)
    observed, unused = helpers.similarity_activity_correlation(distance, y)
    assert observed == s08._sac_on_pairs(distance, y, *pairs, False)
    assert unused is None
    shuffled = helpers.permuted_delta_ranks(y, *pairs)
    assert len(shuffled) == 200
    actual = helpers.shuffled_correlations(distance[pairs], shuffled)
    rng = np.random.RandomState(42)
    expected = []
    for _ in range(200):
        sample = rng.permutation(y)
        delta = np.abs(sample[pairs[0]] - sample[pairs[1]])
        expected.append(helpers.rank_correlation(distance[pairs], delta))
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
    assert not len(helpers.shuffled_correlations(np.ones_like(distance[pairs]), shuffled))


def test_training_choice_reaches_summary():
    def scores(a, b):
        return [dict(distance='manhattan', weighting=w, sac_rho=v)
                for w, v in [('unweighted', a), ('lightgbm_gain', b)]]
    singles = {'A': dict(training_scores=scores(.9, .2), scores=scores(.1, .7)),
               'B': dict(training_scores=scores(.1, .7), scores=scores(.9, .2))}
    comparisons = s02._comparisons(
        singles, {'h': dict(scores=scores(.8, .8))}, [('h - old', 'h', 'B')],
        axes={'metrics': ['manhattan']}, weight_methods=['lightgbm_gain'])
    table, _, _ = s09._read_s02(dict(lower_is_better=False, metric_name='spearman',
                                    folds=[dict(comparisons=comparisons)]))
    assert {r['weighting']: r['single_per_fold_name'] for r in table} == {
        'unweighted': ['A'], 'lightgbm_gain': ['B']}
    assert {r[2] for r in s09.METRIC_FIELDS} == {s09._S02, s09._S05, s09._S08}


def test_s05_choices():
    rec = dict(arms={})
    results = dict(per_fold={0: rec}, cells={}, options=['h1', 'h2'])
    for name in ['h1', 'h2', 's1', 's2']:
        kind = 'hybrid' if name.startswith('h') else 'single'
        score = int(name[1])
        row = dict(distance='manhattan', k=5, scheme='rank', score=score)
        rec['arms'][name] = dict(kind=kind, conditions={
            'unweighted': dict(training=[row], rows=[row])})
        key = s05._cell_name(name, 'unweighted', row)
        results['cells'][key] = dict(fold_scores=[score, -score])
    for choice, expected in [('training', 'h1'), ('equal', 'h2')]:
        result = s05._selected_comparison(dict(results, selection=choice), True)[0]
        assert result['hybrid'].startswith(expected)
        assert result['option_counts'] == {'single': 2, 'hybrid': 2}


def test_budgets_and_model_scope(monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    budgets = grid.decided_search('herg_ki')['budgets']
    with grid.s08_budgets(budgets):
        actual = grid.apply_decided_grid(dict(tier='general_distance'), 'herg_ki')
        assert actual['budgets'] == budgets
        assert actual['models'] == ['knn']
    with grid.moleculeace_models(['svm', 'dnn']):
        assert grid.decided_models('moleculeace_test') == ['svm', 'dnn']
    with pytest.raises(grid.UndecidedSearch):
        grid.decided_models('moleculeace_test')
    assert s08._best_budget({'10': {'mean': 1}, '20': {'mean': 1}}, True)[0] == [10, 20]


def test_gp_diagnostic():
    gp = {'fixed': dict(importance_weighted_fit=dict(at_bound=True)),
          'median': dict(importance_weighted_fit=dict(at_bound=False))}
    space = dict(widths={'10': dict(tasks=dict(weighted_gp=gp))}, recipe_width_key='10')
    diag = s10._gp_diagnostic({0: dict(arms={'a': space})}, 'test')
    assert diag['weighted_fits'] == 2
    assert diag['weighted_at_length_scale_bound'] == 1
    assert diag['reported'] is False


def test_fold_zero_and_budget_search(monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace
    from experiments import _shared, _checkpoint
    from sklearn.linear_model import LinearRegression

    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '1')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    monkeypatch.setattr(_shared, '_FOLD_SEARCH_MEMO', {})
    calls = []

    def search(**kw):
        calls.append(kw)
        results = [dict(model=model, budget=b, score_mean=1 / b,
                        blueprint=SimpleNamespace(budget=b))
                   for b in kw['budgets'] for model in kw['models']]
        return SimpleNamespace(all_results=results, lower_is_better=True,
                               metric_name='rmse', baselines={
                                   rep: {m: i for m in kw['models']}
                                   for i, rep in enumerate(['a', 'b'])})

    def build(data, entry, train_idx, val_idx, **kw):
        x = data['reps']['a']
        return x[train_idx], x[val_idx], {}

    def factories(models, **kw):
        return {m: LinearRegression for m in models}

    def importance(reps, *args, **kwargs):
        return {r: np.ones(v.shape[1]) for r, v in reps.items()}

    def rmse(actual, predicted):
        return np.mean((actual - predicted) ** 2) ** .5

    monkeypatch.setattr(import_module('kirby.find_best_hybrid'), 'find_best_hybrid', search)
    monkeypatch.setattr(import_module('kirby.hybrid'), 'compute_feature_importance', importance)
    monkeypatch.setattr(_shared, '_distinct_feature_hybrids', lambda x, n, **k: (x[:n], []))
    monkeypatch.setattr(_checkpoint, 'Checkpoint', lambda *a: SimpleNamespace(
        done=lambda **k: False, put=lambda *a, **k: None))
    monkeypatch.setattr(_checkpoint, 'experiment_sidecar', lambda *a: None)
    monkeypatch.setattr(_checkpoint, 'run_identity', lambda *a, **k: None)
    monkeypatch.setattr(s02, '_importance_weights', lambda x, *a, is_clf: np.ones(x.shape[1]))
    monkeypatch.setattr(s05, 'compute_feature_importance', importance)
    monkeypatch.setattr(s05, 'flatten_fold_weights', lambda fi: np.ones(3))
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 3))
    data = dict(reps={'a': x, 'b': rng.normal(size=x.shape)}, labels=x[:, 0],
                task_type='regression', groups=np.arange(40))
    folds = [(np.arange(32), np.arange(32, 40))] * 5
    monkeypatch.setenv('KIRBY_IMPORTANCE_EXPONENT', '0.5')
    monkeypatch.setenv('KIRBY_S10_WEIGHT_CONVENTION', 'raw')
    monkeypatch.setattr(s10, '_qrasar_screen_top', lambda: 3)
    monkeypatch.setattr(s10, '_gp_kernel_equivalence', lambda: 0.)
    monkeypatch.setattr(s10, 'make_structured_output', lambda *a, **kw: a[4])
    monkeypatch.setattr(s10, '_run_fold', lambda *a, **kw: {'arms': {}})
    monkeypatch.setitem(helpers.DATASET_REPS, 'herg_ki', dict(general=['a', 'b']))
    outputs = {}
    for mod, key in [(s01, 's01'), (s10, 's10'), (s08, s09._S08), (s02, s09._S02), (s05, s09._S05)]:
        monkeypatch.setattr(mod, 'get_model_factories', factories, raising=False)
        monkeypatch.setattr(mod, 'build_fold_entry', build, raising=False)
        monkeypatch.setattr(mod, 'get_domain_metric', lambda data: ('rmse', rmse, True), raising=False)
        monkeypatch.setattr(mod, 'sim_outer_folds', lambda *a: folds)
        outputs[key] = mod.run(data, dict(n_splits=5), None, 'herg_ki', selection='training')
    assert len(outputs.pop('s01')['folds']) == 1
    weighted = outputs.pop('s10')
    assert len(weighted['per_fold']) == 1
    assert weighted['weighting_settings']['weight_convention'] == 'raw'
    assert 'weighted_gp' not in weighted['tasks']
    budgets = grid.decided_search('herg_ki')['budgets']
    assert any(c['tier'] == 'general_distance' and c['budgets'] == budgets
               and c['models'] == ['knn'] for c in calls)
    assert all(len(c['labels']) == 32 for c in calls)
    assert len(outputs[s09._S08]['folds']) == len(outputs[s09._S02]['folds']) == 1
    fold = outputs[s09._S08]['folds'][0]
    assert fold['selection']['similarity_hybrid']
    for b in budgets:
        assert 'neighbour' in fold['distance_family'][str(b)]
        assert all(m[str(b)]['hybrids'] for m in fold['prediction'].values())
    assert 'delta' in outputs[s09._S05]['selected_comparison'][0]
    summary = s09.run({'herg_ki': outputs})
    assert summary['input_agreement']['herg_ki']['status'] == 'agree'
    pairs = [entry for entry in summary['table'] if entry['input'] == s09._S02]
    assert pairs and all(entry['single_per_fold_name'][0] for entry in pairs)

    monkeypatch.setattr(helpers, 'load_data', lambda *a, **k: data)
    monkeypatch.setattr(helpers, 'should_skip_experiment', lambda *a: None)
    monkeypatch.setattr(helpers, 'save_experiment_results', lambda *a, **kw: None)
    monkeypatch.setattr(_shared, 'no_startup_searches', lambda *a: {})
    result = helpers.run_all('herg_ki', 'unused', experiments=['s01'], force_rerun=True)
    assert result['s01']['paper3_settings']['KIRBY_PAPER3_SMOKE'] == '1'
    assert set(result['s01']['by_rep']) == {'a', 'b'}


def test_weighted_regression_fits():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(32, 4))
    y = x[:, 0] + x[:, 2] ** 2
    weights = s10._importance_weights([1, 2, 3, 4], exponent=.5, convention='raw')
    assert np.allclose(weights, np.sqrt(np.arange(1, 5)))

    def rmse(a, b):
        return np.mean((a - b) ** 2) ** .5

    args = (x[:24], x[24:], weights, y[:24], y[24:])
    gp = s10._task_gp(*args, metric_fn=rmse)
    svr = s10._task_svr(*args, metric_fn=rmse)
    for result in [svr, *gp.values()]:
        assert all(np.isfinite(result[k]) for k in s10.CONDITIONS)
    assert all('at_bound' in fit['importance_weighted_fit'] for fit in gp.values())


def test_herg_ic50_keeps_dataset_and_loads_donors(monkeypatch):
    from types import SimpleNamespace
    from experiments import _shared
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    requests = []

    def load(ds, *, rep_names, **kwargs):
        requests.append((ds, rep_names))
        return dict(labels=np.arange(30), task_type='regression',
                    reps={name: np.ones((30, 1)) for name in rep_names})

    def run(data, config, output, ds, **kwargs):
        assert ds == 'herg_ic50'
        assert set(data['augmentations']) == {'donor'}
        return {'measured': 1}

    assert helpers.REP_LIST_FROM['herg_ic50'] == 'herg_ki'
    monkeypatch.setitem(helpers.DATASET_REPS, 'herg_ki',
                        dict(general=['a', 'b'], augmentation=['donor']))
    monkeypatch.setattr(helpers, 'load_data', load)
    monkeypatch.setattr(helpers, 'should_skip_experiment', lambda *a: None)
    monkeypatch.setattr(helpers, 'save_experiment_results', lambda *a, **kw: None)
    monkeypatch.setattr(helpers, '_import_experiment', lambda exp: SimpleNamespace(run=run))
    monkeypatch.setattr(_shared, 'no_startup_searches', lambda *a: {})
    result = helpers.run_all('herg_ic50', 'unused', experiments=['s01'], force_rerun=True)
    assert result['s01']['measured'] == 1
    assert requests == [('herg_ic50', ['a', 'b']), ('herg_ic50', ['donor'])]
