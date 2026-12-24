"""Paper 3 candidate selection, budget isolation and distance checks on synthetic inputs."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as Record

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared as shared, decided_grid
from experiments.cliffs import definitions, hybrid_metric_scores as metrics
from experiments.papers import metric_source


@pytest.mark.parametrize('task,models', [
    ('herg_ki', ['svm', 'dnn']), ('caco2', ['dnn', 'svm']),
    ('qm9', ['dnn', 'lightgbm']), ('logd', ['dnn', 'svm'])])
def test_five_hybrids_and_three_single_views(monkeypatch, task, models):
    assert [m for m in decided_grid.decided_models(task, 'general') if m != 'knn'] == models
    x = np.arange(12.).reshape(6, 2)
    train = np.array([5, 3, 1, 2])
    data = dict(reps=dict(ecfp4=x, other=x+10, second=x+20),
                labels=x[:, 0], groups=np.arange(6), task_type='regression')
    calls, built_by = [], {}

    def searches(*args, **kwargs):
        assert kwargs['include_similarity'] is False
        return {model: dict(
            base=['ecfp4', 'other'] if model == models[0] else ['second', 'ecfp4'],
            recipes={space: (Record(name=space, budget=500), 'none')
                     for space in ('hybrid', 'hybrid__distance1', 'hybrid_similarity')},
            unavailable=dict(hybrid__general2='unused')) for model in models}

    def build(reps, val, y, blueprint, *, model, groups, **kwargs):
        np.testing.assert_array_equal(y, data['labels'][train])
        np.testing.assert_array_equal(groups, train)
        assert blueprint.name not in built_by
        built_by[blueprint.name] = model
        return reps['ecfp4'], None, None

    def restricted(*args, kinds_wanted, objectives, **kwargs):
        calls.append((kinds_wanted, objectives))
        names = ['hybrid_bits'] if kinds_wanted == ('bits',) else [
            'hybrid_counts__' + model for model in models]
        return {name: (x, dict(budget_features=1000)) for name in names}, {}

    monkeypatch.setattr(shared, 'get_domain_metric', lambda _: ('rmse', abs, True))
    monkeypatch.setattr(shared, 'fold_neighbour_space_recipes', searches)
    monkeypatch.setattr(shared, 'get_model_factories', lambda names, *a: {names[0]: lambda: names[0]})
    monkeypatch.setattr(shared, 'build_fold_hybrid', build)
    monkeypatch.setattr(definitions, 'restricted_hybrids', restricted)
    built, refused = metrics.candidate_hybrids(
        data, task, train_idx=train, fold_i=0, n_folds=5, papers=True)
    assert not refused
    assert calls == [(('bits',), ('similarity',)), (('bits+counts',), ('predictive',))]
    assert built_by == {'hybrid': models[0], 'hybrid__distance1': 'knn'}
    assert set(built) == {*metric_source.hybrid_names(models), 'ecfp4', *('base__' + m for m in models)}
    for name, (values, meta) in built.items():
        if name.startswith('base__'):
            expected = data['reps']['other' if name.endswith(models[0]) else 'second']
        else:
            expected = x
        np.testing.assert_array_equal(values, expected[train])
        metric_source.check_definition(dict(hybrid=name, gap_comparison='>=',
                                            **{'provenance_' + k: v for k, v in meta.items()}), task)


@pytest.mark.parametrize('with_similarity', [True, False])
def test_optional_general_similarity_keeps_knn(monkeypatch, with_similarity):
    calls = []
    winner = dict(blueprint=object(), score_mean=.5, label='first')

    def search(*args, tier, objective=None, **kw):
        calls.append((tier, objective))
        return {'none': Record(lower_is_better=True)}

    def pick(*a, **kw):
        return {'selected': [winner]}

    monkeypatch.setattr(shared, 'fold_searches', search)
    monkeypatch.setattr(shared, 'fold_standard_selection', lambda *a, **kw: {
        'svm': dict(base=['a', 'b'], hybrids=[winner])})
    monkeypatch.setattr(shared, 'top_hybrids', pick)
    monkeypatch.setattr(shared, 'top_hybrids_across_models', pick)
    options = {} if with_similarity else dict(include_similarity=False)
    entry = shared.fold_neighbour_space_recipes(
        {}, np.arange(10.), None, train_idx=np.arange(8), fold_i=0, n_outer_folds=5,
        dataset_name='logd', task_type='regression', **options)['svm']
    assert calls == [('general_distance', None)] + ([('general', 'similarity')] if with_similarity else [])
    assert 'hybrid__distance1' in entry['recipes']
    assert ('hybrid_similarity' in entry['recipes']) == with_similarity
    assert 'hybrid_similarity' not in entry['unavailable']


def test_fold_memo_respects_settings_and_group_identity(monkeypatch):
    monkeypatch.setattr(shared, '_FOLD_SEARCH_MEMO', {})
    monkeypatch.setattr(shared, 'search_on_fold', lambda *a, **kw: {'none': None})
    monkeypatch.delenv('KIRBY_PAPERS_CLEAN_READ', raising=False)
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')

    def search(groups):
        return shared.fold_searches(
            {'a': np.arange(20.).reshape(10, 2)}, np.arange(10.), groups,
            train_idx=np.arange(8), fold_i=0, n_outer_folds=5, dataset_name='logd')

    groups = np.array(['01', '1', '2', '1', '2'] * 2)
    original = search(groups)
    assert search(groups.copy()) is original
    assert search(groups.astype(int)) is not original
    monkeypatch.setenv('KIRBY_SEARCH_BUDGETS', '10,25,50,100,250,500,1000')
    limited = search(groups)
    assert limited is not original
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'fast')
    assert search(groups) is not limited


def test_cosine_is_finite_and_distance_coefficients_keep_raw_units():
    x = np.array([[0., 0.], [0., 0.], [3., 4.], [-3., -4.]])
    _, functions = metrics.coefficients_for(
        x, 'logd', 'view', stored=dict(coefficients=['cosine', 'euclidean', 'correlation']))
    cosine = functions['cosine'](x)
    np.testing.assert_allclose(cosine[0], [0, 1, 1, 1])
    assert cosine[2, 3] == pytest.approx(2.)
    assert functions['euclidean'](x)[2, 3] == pytest.approx(10.)
    with pytest.raises(ValueError, match='Undefined correlation distance for logd view'):
        functions['correlation'](x)


def test_import_check_needs_no_experiment_settings(monkeypatch):
    called = []
    monkeypatch.setattr(metrics, 'check_environment', called.append)
    monkeypatch.setattr(metrics.S, 'values', lambda *a: pytest.fail('Requested experiment settings'))
    assert metrics.main(['--check-environment-only']) == 0
    assert called == [True]
    with pytest.raises(SystemExit):
        metrics.main(['--scores-only'])


@pytest.mark.parametrize('mode', ['--scores-only', '--recovery-from'])
def test_cli_scopes_budgets_and_reports_refusals(tmp_path, monkeypatch, mode):
    monkeypatch.setenv('KIRBY_SEARCH_BUDGETS', '2000')
    monkeypatch.setattr(metrics.S, 'values', lambda *a: ['cosine'])
    monkeypatch.setattr(metrics, 'check_environment', lambda *a: ())
    calls = []

    def run(name, **kwargs):
        calls.append(name)
        assert kwargs['scores_only'] is (mode == '--scores-only')
        assert kwargs['recovery_from'] == (None if kwargs['scores_only'] else tmp_path / 'source')
        assert os.environ['KIRBY_SEARCH_BUDGETS'] == '10,25,50,100,250,500,1000'
        assert metric_source.budgets(distance=True) == [10, 25, 50, 100, 250, 500]
        return 0, {'failed': 'missing view'} if name == 'caco2' else {}

    monkeypatch.setattr(metrics, 'run_dataset', run)
    args = ['--datasets', 'caco2,logd', '--n-folds', '5', '--repetitions', '3',
            '--output-dir', str(tmp_path), mode]
    if mode == '--recovery-from':
        args.append(str(tmp_path / 'source'))
    assert metrics.main(args) == 1
    assert calls == ['caco2', 'logd']
    assert os.environ['KIRBY_SEARCH_BUDGETS'] == '2000'


def test_similarity_winner_carries_features_across_budgets_and_neighbours(monkeypatch):
    from experiments.similarity import similarity_helpers as sim, s02_hybrid_similarity as s02

    data = dict(reps={'a': np.eye(10)}, labels=np.arange(10.), task_type='regression',
                augmentations={'b': np.arange(10.)[:, None]})
    options = dict(train_idx=np.arange(8), fold_i=0)
    searches = {method: Record(lower_is_better=False, values=values)
                for method, values in {'none': (.2, .3), 'capped': (.4, .25),
                                       'uncapped': (.3, .5)}.items()}

    def pick(search, n, budget=None, **kw):
        assert n == 1
        score = max(search.values) if budget is None else search.values[{10: 0, 25: 1}[budget]]
        return {'selected': [dict(blueprint=search, score_mean=score)]}

    monkeypatch.setattr(shared, 'fold_searches', lambda *a, **k: searches)
    monkeypatch.setattr(shared, 'top_hybrids_across_models', pick)
    monkeypatch.setattr(shared, 'top_hybrids', lambda *a, **kw: {'selected': []})
    monkeypatch.setattr(shared, 'fold_standard_selection', lambda *a, **kw: {
        'svm': dict(base=['a'], hybrids=[])})
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    assert shared.best_similarity_hybrid(searches)['aug_condition'] == 'none'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'example')
    chosen = sim.fold_similarity_selection(
        data, 'logd', n_outer_folds=5, neighbour_spaces=True, **options)
    assert chosen['similarity_hybrid']['aug_condition'] == 'uncapped'
    for budget, expected in [(10, 'capped'), (25, 'uncapped')]:
        selected = s02._budget_selection(data, 'logd', n_folds=5, budget=budget,
                                         in_general=True, in_distance=False, **options)
        assert selected['similarity_hybrid']['aug_condition'] == expected
    neighbours = shared.fold_neighbour_space_recipes(
        data['reps'], data['labels'], None, dataset_name='logd', n_outer_folds=5,
        task_type='regression', augmentations=data['augmentations'], **options)
    assert neighbours['svm']['recipes']['hybrid_similarity'] == (searches['uncapped'], 'uncapped')
    searches['capped'].lower_is_better = True
    with pytest.raises(ValueError, match='incompatible'):
        shared.best_similarity_hybrid(searches)
