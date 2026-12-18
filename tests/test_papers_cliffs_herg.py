"""Synthetic IC50 rows for the cliff model checks. No searches or fits."""
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import _shared, decided_grid
from experiments.cliffs import cliff_aware_cleanup as cleanup
from experiments.cliffs import cliff_sets, definitions, error_by_cliff_status as errors
from experiments.cliffs import search_identity, settings
from experiments.noise import noise_helpers
from experiments.papers.model_limits import validate_model_sizes


TASK = 'herg_ic50'


@pytest.fixture
def problem(monkeypatch, tmp_path):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setattr(decided_grid, 'decided_models', lambda *_: ['svm', 'dnn'])
    monkeypatch.setattr(settings, 'values', lambda key, stored: stored[key])
    rows = np.arange(12008)
    held = np.array_split(rows, 5)
    folds = [(i, np.setdiff1d(rows, held[i]), held[i]) for i in (1, 4)]
    data = dict(reps={'view': (rows % 2)[:, None]}, labels=rows.astype(float),
                task_type='regression', groups=rows, dataset_name=TASK)
    return data, folds


@pytest.mark.parametrize('missing', [False, True])
def test_restricted_hybrid_fits_svm_only_for_predictive_recipe(problem, monkeypatch, missing):
    data, folds = problem
    fold, train, _ = folds[0]
    seen = []

    def rebuild(tr, full, y, bp, **kwargs):
        seen.append((bp.objective, len(y), kwargs.get('model') is not None))
        return tr['view'], full['view'], {}

    monkeypatch.setattr(_shared, 'fold_searches', lambda *a, **kw: {'none': object()})
    monkeypatch.setattr(_shared, 'get_best_for_downstream',
                        lambda *_: dict(blueprint=SimpleNamespace(objective='predictive')))
    monkeypatch.setattr(_shared, 'top_hybrids_across_models', lambda *a, **kw: {
        'selected': [dict(blueprint=SimpleNamespace(objective='similarity'))]})
    monkeypatch.setattr(_shared, 'build_fold_hybrid', rebuild)
    options = dict(train_idx=train, fold_i=fold, n_folds=5, kinds_wanted=('bits',),
                   models=['svm'], fixed_grid={'models': ['svm']}, verbose=False)
    if missing:
        monkeypatch.setattr(_shared, 'get_model_factories', lambda *a: {})
        with pytest.raises(definitions.MissingModelFactory, match='svm'):
            definitions.restricted_hybrids(data, TASK, **options)
        assert seen == []
        definitions.restricted_hybrids(data, TASK, objectives=('similarity',), **options)
        assert seen == [('similarity', 9606, False)]
        return
    built, refused = definitions.restricted_hybrids(data, TASK, **options)
    assert not refused
    assert built['hybrid_bits__svm'][0].shape == (12008, 1)
    assert seen == [('predictive', 9606, True), ('similarity', 9606, False)]


@pytest.mark.parametrize('missing', [False, True])
def test_base_and_hybrid_use_the_first_decided_model(problem, monkeypatch, missing):
    data, folds = problem
    fold, train, _ = folds[1]
    stored = {'representations': ['base_1'], 'hybrid_feature_kinds': ['bits']}
    calls = []
    recipes = dict(hybrid=(SimpleNamespace(objective='predictive'), 'none'))
    entry = dict(base=['view'], recipes=recipes, unavailable={'hybrid__distance1': 'unused'})

    def rebuild(tr, full, y, bp, **kwargs):
        calls.append((len(y), kwargs['model'] is not None))
        return tr['view'], full['view'], {}

    monkeypatch.setattr(definitions, 'restricted_hybrids', lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(_shared, 'fold_neighbour_space_recipes',
                        lambda *a, **kw: {'svm': entry, 'dnn': entry})
    monkeypatch.setattr(_shared, 'build_fold_hybrid', rebuild)
    if missing:
        monkeypatch.setattr(_shared, 'get_model_factories', lambda *a: {'svm': None})
        with pytest.raises(definitions.MissingModelFactory, match='svm'):
            definitions.fold_representations(data, TASK, train, fold, 5, stored, False)
        assert calls == []
        return
    built, _ = definitions.fold_representations(data, TASK, train, fold, 5, stored, False)
    assert built['base_1__svm'][1]['representation'] == 'view'
    assert built['hybrid'][1]['downstream_model'] == 'svm'
    assert calls == [(9607, True)]


@pytest.mark.parametrize('runner', [cleanup, errors])
@pytest.mark.parametrize('papers,missing', [(True, False), (False, False), (True, True)])
def test_cliff_factories_and_saved_maximum(problem, runner, papers, missing, monkeypatch, tmp_path):
    data, folds = problem
    if not papers:
        monkeypatch.delenv('KIRBY_PAPERS_RUN')
    stored = dict(cliff_aware_cleanup_model_inputs=['base_1', 'hybrid', 'hybrid__general2'],
                  error_by_cliff_status_model_inputs=['base_1', 'hybrid', 'hybrid__general2'],
                  definition_scope=['per_fold'], held_out_cliff_rule=[], outlier_shares=[])
    monkeypatch.setattr(settings, 'read', lambda: stored)
    monkeypatch.setattr(settings, 'record', lambda s: s)
    monkeypatch.setattr(settings, 'methods_for', lambda *_: [])
    monkeypatch.setattr(runner.P, 'folds_of', lambda *_: (folds, 5))
    monkeypatch.setattr(search_identity, 'stamp', lambda: {})
    monkeypatch.setattr(noise_helpers, 'promoted_run', lambda: False)
    monkeypatch.setattr(noise_helpers, 'fold_configurations', lambda *a, **kw: {})
    def inputs(*args, train_idx, val_idx, **kwargs):
        view = data['reps']['view']
        values = view[train_idx], view[val_idx]
        reason = 'the per-fold general search gave this model fewer than 2 hybrids with distinct features'
        return {'base_1': values, 'hybrid': values}, {'hybrid__general2': reason}, {}

    monkeypatch.setattr(noise_helpers, 'fold_model_inputs', inputs)
    monkeypatch.setattr(cleanup.n44.n23, 'correction_targets_cached', lambda *a: None)
    monkeypatch.setattr(cleanup, '_arm', lambda *a: (0.0, None))
    monkeypatch.setattr(cleanup, 'cleaned_sets', lambda *a: [])
    monkeypatch.setattr(errors, '_predict_for_metric', lambda m, x, metric: x[:, 0])
    whole = SimpleNamespace(forget_similarities=lambda: None)
    monkeypatch.setattr(definitions, 'context_for_fold',
                        lambda *a, **kw: (None, whole, {'hybrids_refused': {}}))
    monkeypatch.setattr(definitions, 'expand', lambda *a, **kw: [])
    monkeypatch.setattr(definitions, 'masks', lambda *a, **kw: ({}, {}, {}))
    monkeypatch.setattr(cleanup, 'cleaned_set_count', lambda *a, **kw: (0, ''))
    monkeypatch.setattr(runner, 'input_fingerprint', lambda *_: {})
    saved, sizes = [], []
    monkeypatch.setattr(runner, 'save_experiment_results', lambda result, *a, **kw: saved.append(result))

    def factories(names, task, n_samples):
        if 'svm' in names:
            sizes.append(n_samples)
        available = _shared.get_model_factories(names, task, n_samples)
        if missing:
            available.pop('svm', None)
        return {key: lambda: SimpleNamespace(fit=lambda x, y: None) for key in available}

    monkeypatch.setattr(runner, 'get_model_factories', factories)
    if missing:
        with pytest.raises(definitions.MissingModelFactory, match='svm'):
            runner.run.__wrapped__(data, {}, tmp_path, TASK)
        assert saved == []
        return
    runner.run.__wrapped__(data, {}, tmp_path, TASK)
    result, = saved
    records = result['meta']['per_fold']
    if papers:
        assert sizes == ([9607] if runner is cleanup else [9606, 9607])
        assert result['model_training_size'] == 9607
        assert result['meta']['models'] == ['svm', 'dnn']
        assert [(r['fold'], r['model_training_size']) for r in records] == [(1, 9606), (4, 9607)]
        validate_model_sizes(result, TASK, runner.EXP_ID, [1, 4])
        records[0]['fits_that_failed']['svm|hybrid__general2'] = 'failed to fit'
        with pytest.raises(ValueError, match='lacks svm'):
            validate_model_sizes(result, TASK, runner.EXP_ID, [1, 4])
        records[0]['fits_that_failed']['svm|base_1'] = 'failed to fit'
        with pytest.raises(ValueError, match='failed to fit svm'):
            validate_model_sizes(result, TASK, runner.EXP_ID, [1, 4])
    else:
        assert sizes == ([12008] if runner is cleanup else [12008, 12008])
        assert 'model_training_size' not in result
        assert all('model_training_size' not in r for r in records)


@pytest.mark.parametrize('task,papers,scopes,largest,refused', [
    (TASK, True, ['per_fold'], 9607, None),
    (TASK, True, ['per_fold'], 12000, None),
    (TASK, True, ['per_fold'], 12001, 12001),
    (TASK, True, ['whole_dataset'], 9607, 12008),
    (TASK, True, ['per_fold', 'whole_dataset'], 9607, 12008),
    (TASK, False, ['per_fold'], 9607, 12008),
    ('herg_ki', True, ['per_fold'], 9607, 12008),
])
def test_pair_limit_uses_the_largest_requested_context(
        problem, monkeypatch, task, papers, scopes, largest, refused):
    data, folds = problem
    data['dataset_name'] = task
    if not papers:
        monkeypatch.delenv('KIRBY_PAPERS_RUN')
    folds[1] = (4, np.arange(largest), np.arange(largest, len(data['labels'])))
    monkeypatch.setattr(settings, 'read', lambda: dict(definition_scope=scopes))
    monkeypatch.setattr(settings, 'record', lambda s: s)
    monkeypatch.setattr(cliff_sets, 'folds_of', lambda *_: (folds, 5))
    monkeypatch.setattr(cliff_sets, 'input_fingerprint', lambda *_: {})
    monkeypatch.setattr(cliff_sets, 'save_experiment_results', lambda *a, **kw: None)
    monkeypatch.setattr(cliff_sets, 'own_repeat_spread', lambda *a, **kw: (None, {}))
    monkeypatch.setattr(definitions, 'fold_representations', lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(definitions, 'expand', lambda *a, **kw: [])
    contexts = []

    def masks(ctx, *args, **kwargs):
        contexts.append(ctx.n)
        return {}, {}, dict(n_similarity_criteria=0, megabytes_freed=0)

    monkeypatch.setattr(definitions, 'masks', masks)
    result = cliff_sets.run.__wrapped__(data, {}, None, task)
    assert result['meta']['n_molecules'] == 12008
    if refused:
        assert str(refused) in result['meta']['refused']
        assert '12000' in result['meta']['refused']
        assert contexts == []
    else:
        assert contexts == [9606, largest]
        assert result['meta']['folds_run'] == [1, 4]
