"""Synthetic hERG IC50 measurements through the similarity model and resume checks."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _checkpoint, _shared
from experiments.papers import additional_search, model_limits
from experiments.similarity import s03_feature_concentration as s03
from experiments.similarity import s05_knn_prediction as s05
from experiments.similarity import s08_optimal_dimension as s08
from experiments.similarity import s10_importance_downstream as s10


TASK = 'herg_ic50'
N = 12_008
MODELS = {'svm', 'dnn'}
UNITS = (s03, s05, s08, s10)


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    for key in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_PAPER3_SMOKE', 'KIRBY_FORCE_RERUN',
                'KIRBY_S05_SELECTION', 'KIRBY_S05_OPTIONS', additional_search.EXTRA):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_IMPORTANCE_EXPONENT', '0.5')
    monkeypatch.setenv('KIRBY_S10_WEIGHT_CONVENTION', 'mean1')
    monkeypatch.setenv(additional_search.REDUCED, json.dumps(
        dict(datasets=[TASK], records={TASK: 'a' * 64})))
    labels = np.linspace(-3., 3., N)
    data = dict(labels=labels, groups=np.arange(N), reps={'view': labels[:, None]},
                dataset_name=TASK, task_type='regression')
    state = SimpleNamespace(args=(data, dict(n_splits=5), tmp_path, TASK),
                            sizes=[], builds=[], svr=[], qrasar=[], missing=None)

    def factories(names, **kw):
        state.sizes.append(kw['n_samples'])
        available = _shared.get_model_factories(names, **kw)
        available.pop(state.missing, None)
        return available

    def selection(*args, **kw):
        return {'models': {m: {'base': ['view'], 'hybrids': [{'label': m}]} for m in MODELS}}

    def build(data, entry, *, train_idx, val_idx, model_factory, **kw):
        state.builds.append((entry['label'], len(train_idx), callable(model_factory)))
        return labels[train_idx, None], labels[val_idx, None], {}

    for module in UNITS:
        monkeypatch.setattr(module, 'get_model_factories', factories)
        monkeypatch.setattr(module, 'fold_similarity_selection', selection)
        monkeypatch.setattr(module, 'build_fold_entry', build)
    monkeypatch.setattr(s03, 'PAPER2', True)
    monkeypatch.setattr(s03, '_general_rep_names', lambda *a: (['view'], None))
    monkeypatch.setattr(s03, '_rep_full_stats', lambda *a, **kw: {})
    monkeypatch.setattr(s03, '_analyse_hybrid', lambda *a, **kw: {'view': {}})
    monkeypatch.setattr(s03, '_summarise', lambda *a: {})
    monkeypatch.setattr(s05, 'knn_sweep', lambda *a, **kw: [])
    monkeypatch.setattr(s05, '_summarise', lambda *a: None)
    for module in (s05, s10):
        monkeypatch.setattr(module, 'flatten_fold_weights', lambda *a: np.ones(1))

    def dimensions(data, dataset, **kw):
        predictions = {}
        for m in kw['models']:
            state.builds.append((m, len(kw['train_idx']), callable(kw['factories'][m])))
            predictions[m] = {str(b): {'hybrids': [dict(rank=1, held_out_score=.5)]}
                              for b in kw['gen_budgets']}
        distance = {str(b): {'neighbour': {'synthetic': True}} for b in kw['dist_budgets']}
        return dict(fold=kw['fold_i'], n_train=len(kw['train_idx']),
                    prediction=predictions, distance_family=distance)

    def optima(result, folds, **kw):
        result['optimal'] = dict(prediction={m: {'budget': None} for m in kw['models']},
                                 distance_family_sac={})

    monkeypatch.setattr(s08, '_run_fold', dimensions)
    monkeypatch.setattr(s08, '_summarise', optima)

    def svr(A, B, w, y_tr, y_va, **kw):
        state.svr.append(len(y_tr))
        return dict(unweighted=.5, importance_weighted=.4)

    def qrasar(*a, factories, **kw):
        state.qrasar.append(set(factories))
        return {}

    monkeypatch.setattr(s10, '_task_knn', lambda *a, **kw: {})
    monkeypatch.setattr(s10, '_task_gp', lambda *a, **kw: pytest.fail('GP exceeds 5,000 training rows'))
    monkeypatch.setattr(s10, '_task_svr', svr)
    monkeypatch.setattr(s10, '_task_qrasar', qrasar)
    monkeypatch.setattr(s10, '_gp_kernel_equivalence', lambda: 0.)
    monkeypatch.setattr(s10, '_print_arm', lambda *a: None)
    monkeypatch.setattr(s10, '_summarise', lambda *a, **kw: {})
    return state


@pytest.mark.parametrize('module', UNITS)
def test_size_and_resume_cover_both_decided_models(module, synthetic, tmp_path):
    result = module.run(*synthetic.args)
    assert result['model_training_size'] == 9607
    key = module.__name__.split('.')[-1].split('_')[0]
    model_limits.validate_model_sizes(result, TASK, key, range(5))
    for value in (None, 9606, 12008):
        with pytest.raises(ValueError, match='training sample counts'):
            model_limits.validate_model_sizes(dict(result, model_training_size=value), TASK, key, range(5))
    assert set(synthetic.sizes) == {9607}
    assert set(synthetic.builds) == {(m, size, True) for m in MODELS for size in (9606, 9607)}
    if module is s10:
        assert result['results']['qrasar_models_missing'] == {}
        assert set(synthetic.svr) == {9606, 9607}
        assert synthetic.qrasar and all(models == MODELS for models in synthetic.qrasar)

    synthetic.builds.clear()
    module.run(*synthetic.args)
    assert not synthetic.builds
    path = Path(_checkpoint.experiment_sidecar(tmp_path, module.__name__.split('.')[-1], TASK))
    records = path.read_text().splitlines()
    header = json.loads(records[0])
    assert header['identity'].pop('model_training_size') == 9607
    records[0] = json.dumps(header)
    path.write_text('\n'.join(records) + '\n')
    module.run(*synthetic.args)
    assert {m for m, _, _ in synthetic.builds} == MODELS


@pytest.mark.parametrize('module', UNITS)
def test_missing_svm_blocks_use_of_saved_results(module, synthetic):
    module.run(*synthetic.args)
    synthetic.missing = 'svm'
    with pytest.raises(ValueError, match='requires svm'):
        module.run(*synthetic.args)


@pytest.mark.parametrize('module', [s05, s08, s10])
def test_smoke_uses_only_training_count_of_first_unchanged_fold(module, synthetic, monkeypatch):
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '1')
    result = module.run(*synthetic.args)
    assert result['model_training_size'] == 9606
    key = module.__name__.split('.')[-1].split('_')[0]
    model_limits.validate_model_sizes(result, TASK, key, [0])
    assert set(synthetic.sizes) == {9606}
    assert set(synthetic.builds) == {(m, 9606, True) for m in MODELS}


def test_s08_retries_fold_with_missing_prediction(synthetic, tmp_path):
    s08.run(*synthetic.args)
    path = Path(_checkpoint.experiment_sidecar(tmp_path, 's08_optimal_dimension', TASK))
    identity = json.loads(path.read_text().splitlines()[0])['identity']
    checkpoint = _checkpoint.Checkpoint(path, identity)
    record = checkpoint.get(fold=0)
    record['prediction'].pop('svm')
    checkpoint.put(record, fold=0)
    synthetic.builds.clear()
    s08.run(*synthetic.args)
    assert len(synthetic.builds) == 2
    assert set(synthetic.builds) == {(m, 9606, True) for m in MODELS}


@pytest.mark.parametrize('module', UNITS)
def test_independent_runs_keep_the_whole_dataset_limit(module, synthetic, monkeypatch):
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    result = module.run(*synthetic.args)
    assert 'model_training_size' not in result
    assert set(synthetic.sizes) == {N}
    if module is s10:
        assert not synthetic.svr
        assert result['results']['qrasar_models'] == ['dnn']
