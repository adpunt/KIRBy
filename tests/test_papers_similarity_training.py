"""Exercise training-only views and saved fold checks without fitting models."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import paper3_results as checks
import _papers_similarity_fixture as example


@pytest.mark.parametrize('key', ['s02', 's05'])
def test_incomplete_comparisons_never_finish_or_resume(key, tmp_path, monkeypatch):
    from experiments import _checkpoint, _shared
    from experiments.dataset_policy import similarity_objective_undefined
    from experiments.papers import plan, similarity_scores
    from experiments.similarity import (s02_hybrid_similarity as s02, s05_knn_prediction as s05,
                                        similarity_helpers as helpers)

    task = 'ginkgo_acsins'
    module = s02 if key == 's02' else s05
    for var, value in dict(KIRBY_PAPERS_RUN=str(tmp_path), KIRBY_PAPER3='1', KIRBY_PAPER3_SMOKE='1',
                           KIRBY_SEARCH_SPACE='full', KIRBY_S05_SELECTION='training').items():
        monkeypatch.setenv(var, value)
    for var in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_FORCE_RERUN', 'KIRBY_S05_OPTIONS'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(_shared, 'FULL_BUDGETS', [10])
    monkeypatch.setattr(_shared, 'DISTANCE_BUDGETS', [10])
    models, names = plan._registered_models(task), ['first', 'second']
    monkeypatch.setitem(helpers.DATASET_REPS, task, {'general': names})
    labels = np.arange(40.)
    X = np.column_stack([labels, labels[::-1]])
    data = dict(dataset_name=task, labels=labels, task_type='regression', groups=labels,
                reps={name: X for name in names})
    args = data, dict(n_splits=5), tmp_path, task
    why = similarity_objective_undefined(task)
    selection = dict(example.selection(models, names), similarity_hybrid=None,
                     unavailable={'similarity_hybrid': why})
    calls = []

    def build(*args, train_idx, **kwargs):
        calls.append(1)
        held = kwargs.get('test_idx', kwargs.get('val_idx'))
        return X[train_idx], X[held], {}

    monkeypatch.setattr(module, 'get_model_factories', lambda names, **kw: {m: object for m in names})
    monkeypatch.setattr(module, 'fold_similarity_selection', lambda *a, **kw: selection)
    monkeypatch.setattr(module, 'build_fold_entry', build)
    monkeypatch.setattr(s02, '_budget_selection', lambda *a, **kw: selection)
    monkeypatch.setattr(s02, '_importance_weights', lambda *a, **kw: np.ones(2))
    monkeypatch.setattr(s05, 'compute_feature_importance', lambda reps, *a, **kw: {k: np.ones(2) for k in reps})
    monkeypatch.setattr(s05, 'flatten_fold_weights', lambda *a: np.ones(2))
    monkeypatch.setattr(s05, 'knn_sweep', lambda *a, **kw: example.rows(kw['axes']))
    with monkeypatch.context() as broken:
        def fail(*args, **kwargs):
            raise RuntimeError('failed synthetic fit')

        broken.setattr(module, 'build_fold_entry', fail)
        with pytest.raises(ValueError, match='failed synthetic fit'):
            module.run(*args)
    path = Path(_checkpoint.experiment_sidecar(tmp_path, helpers._experiment_full_name(key), task))
    identity = json.loads(path.read_text().splitlines()[0])['identity']
    assert not _checkpoint.Checkpoint(path, identity).done(fold=0)
    complete = module.run(*args)
    complete['paper3_settings'] = {'KIRBY_S05_SELECTION': 'training'}
    similarity_scores.check_result(task, key, complete, [0])
    calls.clear()
    module.run(*args)
    assert not calls
    checkpoint = _checkpoint.Checkpoint(path, identity)
    saved = checkpoint.get(fold=0)
    if key == 's02':
        saved['by_budget']['10']['hybrids'].pop('knn/distance_hybrid')
    else:
        saved['arms']['single_knn2']['conditions']['importance_weighted']['training'].pop()
    checkpoint.put(saved, fold=0)
    module.run(*args)
    assert calls


def test_undefined_comparisons_remain_distinct_from_failed_fits(monkeypatch):
    from experiments.dataset_policy import similarity_objective_undefined
    from experiments.papers import similarity_scores as scores
    from experiments.similarity import s08_optimal_dimension as s08, s10_importance_downstream as s10
    from kirby.find_best_hybrid import BUILTIN_METRICS

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    task, models = 'ginkgo_acsins', ['dnn']
    axes = dict(metrics=['manhattan'], ks=[5], schemes=['rank'])
    fold = example.dimensions(fold_i=0, train_idx=range(32), val_idx=range(8),
                              models=models, gen_budgets=[10], axes=axes)
    why = similarity_objective_undefined(task)
    fold.update(metric='spearman', unavailable={'similarity_hybrid': why}, similarity_family={'unavailable': why})
    fold['selection']['similarity_hybrid'] = None
    block = fold['neighbour_base'][0]['neighbour']
    block['weighted_unavailable'] = 'every importance value is 0'
    block['by_distance']['manhattan'] = dict(sac_unweighted=float('nan'),
                                             dist_corr_with_full=.25, violation_rate={'5': .1})

    class Constant:
        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.zeros(len(x))

    y = np.arange(8.)
    x = y[:, None]
    fn = BUILTIN_METRICS['spearman'][0]
    row = fold['prediction_base']['dnn'][0]
    row['held_out_score'] = s08._fit_score(Constant, x, x, y, y, fn, 'spearman', row)
    assert np.isnan(row['held_out_score']) and row['undefined_scores']['held_out_score'] == 'constant predictions'
    scores.s08_fold(task, fold, 0, models, [10], axes)
    row.pop('undefined_scores')
    with pytest.raises(ValueError, match='held_out_score'):
        scores.s08_fold(task, fold, 0, models, [10], axes)
    monkeypatch.setattr(s10, '_make_svr', Constant)
    svr = s10._task_svr(x, x, np.ones(1), y, y, metric_fn=fn, metric_name='spearman')
    for cond in s10.CONDITIONS:
        assert np.isnan(svr[cond]) and svr['undefined_scores'][cond] == 'constant predictions'
    tasks = dict(weighted_knn=example.knn(axes=axes), qrasar=example.qrasar(axes=axes, factories=models),
                 weighted_svr=svr, weighted_gp=example.gp())
    scores._s10_tasks(tasks, models, axes, 32, 40, False, 'spearman')
    skipped = dict(skipped=True, reason='classification (regressor)')
    tasks.update(weighted_svr=skipped, weighted_gp=skipped)
    scores._s10_tasks(tasks, models, axes, 32, 40, True, 'f1_weighted')
    with pytest.raises(ValueError):
        scores._s10_tasks(tasks, models, axes, 32, 40, False, 'spearman')


def test_training_views_follow_each_fold_and_the_summary(tmp_path, monkeypatch):
    from experiments import _shared
    from experiments.papers import additional_search, search_inputs, training_views
    from experiments.similarity import (s02_hybrid_similarity as s02, s05_knn_prediction as s05,
                                        s08_optimal_dimension as s08, s10_importance_downstream as s10,
                                        similarity_helpers as helpers)
    from kirby.representations import molecular

    task, entropy = 'herg_ki', 'esm2_entropy_top20'
    settings = dict(n_outer_folds=5, paper3=dict(s05_selection='training',
                                                 importance_exponent=.5, weight_convention='mean1'))
    for key in ('KIRBY_PAPER3_SMOKE', 'KIRBY_FORCE_RERUN', additional_search.REDUCED):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPERS_CLEAN_READ', '1')
    monkeypatch.setenv('KIRBY_IMPORTANCE_EXPONENT', '0.5')
    monkeypatch.setenv('KIRBY_S10_WEIGHT_CONVENTION', 'mean1')
    monkeypatch.setenv('KIRBY_S05_SELECTION', 'training')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.setattr(_shared, 'FULL_BUDGETS', [10, 25])
    monkeypatch.setattr(_shared, 'DISTANCE_BUDGETS', [10])
    ids = np.arange(40)
    values = np.random.default_rng(42).normal(size=(len(ids), 3))
    splits = [(ids[ids % 5 != k], ids[ids % 5 == k]) for k in range(5)]
    modules = dict(s02=s02, s05=s05, s08=s08, s10=s10)
    monkeypatch.setattr(helpers, '_import_experiment', modules.get)
    monkeypatch.setattr(helpers, 'sim_outer_folds', lambda *a: splits)
    for mod in modules.values():
        monkeypatch.setattr(mod, 'sim_outer_folds', lambda *a: splits)
        monkeypatch.setattr(mod, 'get_model_factories', lambda names, *a, **kw: {m: object for m in names})
        if mod is not s05:
            monkeypatch.setattr(mod, '_summarise', lambda *a, **kw: {})

    class Table:
        adjustment = 0

        def view(self, train):
            assert any(np.array_equal(train, tr) for tr, _ in splits)
            return values[:, :1 + train[0]] + self.adjustment * train[0]

        def vocabulary(self, train):
            return train.tolist()

    graph = Table()
    monkeypatch.setattr(molecular, 'graph_kernel_table', lambda _: graph)
    reps = {'a': values, 'graph_kernel': np.zeros_like(values),
            entropy: training_views.TrainingView(entropy, Table(), ['synthetic'], values.shape)}
    data = dict(reps=reps, smiles=ids.tolist(), labels=values[:, 0], groups=ids,
                task_type='regression', dataset_name=task)
    monkeypatch.setitem(helpers.DATASET_REPS, task, {'general': list(reps)})
    monkeypatch.setattr(_shared, 'load_experiment_views', lambda *a, **kw: (data, {}))
    calls = []

    def inspect(current, fold):
        for v in ('graph_kernel', entropy):
            assert np.array_equal(current['reps'][v].train, splits[fold][0])
            assert current['reps'][v].shape[1] == (2 if fold == 0 else 1)
        return dict(fold=fold)

    def geometry(current, ds, *, fold_i, **kwargs):
        calls.append(('s02', fold_i))
        inspect(current, fold_i)
        return example.geometry(kwargs['models'], kwargs['axes'], kwargs['budgets_general'],
                                kwargs['budgets_distance'], list(reps), fold_i)

    def knn(current, ds, fold, *a, **kw):
        calls.append(('s05', fold))
        inspect(current, fold)
        return example.neighbours(kw['models'], kw['axes'], list(reps), fold), False

    def dimensions(current, ds, *, fold_i, **kw):
        calls.append(('s08', fold_i))
        inspect(current, fold_i)
        return example.dimensions(fold_i=fold_i, **kw)

    def optimal(result, folds, *, models, **kw):
        result['optimal'] = dict(prediction={m: {'budget': None} for m in models}, distance_family_sac={})

    def select(current, ds, *, fold_i, **kw):
        inspect(current, fold_i)
        return example.selection(('svm', 'dnn'), ('graph_kernel', 'a'))

    def importance(reps, *args, **kwargs):
        if 'graph_kernel' in reps:
            calls.append(('s10', reps['graph_kernel'].shape[1]))
        return {k: np.ones(x.shape[1]) for k, x in reps.items()}

    monkeypatch.setattr(s02, '_fold_unit', geometry)
    monkeypatch.setattr(s05, '_run_fold', knn)
    monkeypatch.setattr(s08, '_run_fold', dimensions)
    monkeypatch.setattr(s08, '_summarise', optimal)
    monkeypatch.setattr(s10, 'fold_similarity_selection', select)
    monkeypatch.setattr(s10, 'compute_feature_importance', importance)
    monkeypatch.setattr(s10, 'build_fold_entry', lambda *a, train_idx, val_idx, **kw:
                        (values[train_idx], values[val_idx], {}))
    monkeypatch.setattr(s10, 'flatten_fold_weights', lambda *a: np.ones(3))
    monkeypatch.setattr(s10, '_task_knn', example.knn)
    monkeypatch.setattr(s10, '_task_qrasar', example.qrasar)
    monkeypatch.setattr(s10, '_task_gp', example.gp)
    monkeypatch.setattr(s10, '_task_svr', lambda *a, **kw: dict(unweighted=.5, importance_weighted=.2))
    monkeypatch.setattr(s10, '_print_arm', lambda *a: None)
    monkeypatch.setattr(s10, '_print_summary', lambda *a: None)
    monkeypatch.setattr(s10, '_gp_kernel_equivalence', lambda *a: 0.)
    reduced = 'a' * 64

    def run(key):
        monkeypatch.delenv(additional_search.EXTRA, raising=False)
        if key == 's08':
            monkeypatch.setenv(additional_search.EXTRA, json.dumps(dict(datasets=[task], records={task: reduced})))
        value = helpers.run_all(task, str(tmp_path), experiments=[key])[key]
        assert 'error' not in value, value.get('traceback')
        return value

    for key in modules:
        run(key)
        path = tmp_path / helpers._experiment_full_name(key) / f'{task}.json'
        result = json.loads(path.read_text())
        checks.validate_result(path, task, key, result, settings)
        assert run(key) == {'resumed': True}
    assert len(calls) == 20
    _, summary = checks.similarity_inputs(tmp_path, task, settings, reduced)
    assert len(summary['similarity_training_views']) == 5
    graph.adjustment = 2
    calls.clear()
    run('s02')
    with pytest.raises(ValueError, match='inconsistent training data'):
        checks.similarity_inputs(tmp_path, task, settings, reduced)
    for key in ('s05', 's08', 's10'):
        run(key)
    assert calls == [('s02', 0), ('s05', 0), ('s08', 0), ('s10', 2)]
    _, changed = checks.similarity_inputs(tmp_path, task, settings, reduced)
    assert summary['similarity_training_views'][0] != changed['similarity_training_views'][0]
    summary_path = tmp_path / 's09_cross_dataset_summary' / f'{task}.json'
    saved = dict(prediction_task=task, per_dataset={task: {'example': 1}}, table=[], **changed)
    checks.validate_result(summary_path, task, 's09', saved, settings, reduced_search_ids={task: reduced})
    saved['similarity_training_views'] = summary['similarity_training_views']
    with pytest.raises(ValueError, match='different training features'):
        checks.validate_result(summary_path, task, 's09', saved, settings, reduced_search_ids={task: reduced})
    monkeypatch.setattr(search_inputs, '_saved', lambda *a: ({'training_views': {}}, None))
    with pytest.raises(ValueError, match='pruned search'):
        checks.validate_result(path, task, 's10', result,
                               dict(settings, searches={'pruned': {}}, experiments_search='pruned'))
