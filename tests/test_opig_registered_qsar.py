"""Synthetic registered searches and fake evaluations. Never load molecules or fit models."""
import copy
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE), str(HERE / 'experiments')]
import find_best_hybrid_molecular as molecular
import kirby.find_best_hybrid as fbh
from kirby.datasets import chembl_qsar
from kirby.hybrid import internal_holdout_split
from kirby.result_cache import ResultCache
from experiments import _shared, decided_grid, opig_activity_cliff_qsar as opig
from experiments._checkpoint import Checkpoint
from experiments.complexity.complexity_helpers import DATASET_REPS
from experiments.noise import noise_helpers
from experiments.papers import paper3_results as checks


MODELS = dict(d2=['dnn', 'svm'], fxa=['svm', 'lightgbm', 'dnn'], mpro=['lightgbm', 'rf', 'dnn'])


def save_search(ds, models, data, fold, tr):
    namespace = f'{ds}__{fbh.nested_cv_cache_namespace(fold, 5, 42)}'
    y, groups = data['labels'][tr], data['groups'][tr]
    reps = {r: x[tr] for r, x in data['reps'].items()}
    identity = dict(metric='rmse', task_type='regression', seed=42, n_folds=5,
                    labels_hash=fbh._hash_bytes(fbh._canonical_bytes(y)),
                    groups_hash=fbh._hash_bytes(fbh._canonical_bytes(groups)),
                    rep_pool=fbh._rep_pool_key([(r, v.shape) for r, v in reps.items()]),
                    distance_metric=fbh._distance_identity_token(), input_kind='V',
                    tier='general', objective='predictive')
    grid = decided_grid.decided_search(ds)
    rows = []
    for model in models:
        for i, budget in enumerate(grid['budgets']):
            bp = fbh.Blueprint(list(reps), grid['allocation_methods'][0],
                               grid['importance_methods'][0], budget, internal_evaluator='rf',
                               augmentation_strategy='none', metric='rmse', n_folds=5,
                               lower_is_better=True)
            score = 1 + i * 0.1
            record = dict(blueprint=bp, model=model, score_mean=score, fold_scores=[score]*5,
                          allocation_method=bp.allocation_method, importance_method=bp.importance_method,
                          budget=budget, internal_evaluator='rf', step_size=5, n_features=budget)
            rows.append(fbh._result_to_db_row(identity, record, 'rmse',
                                               dict(aug_strategy='none', aug_names='()')))
        for j, (rep, x) in enumerate(reps.items()):
            path = fbh._baseline_cache_path(namespace, rep, model, 'rmse', 5, 42)
            meta = fbh._make_baseline_meta(namespace, rep, x.shape, model, 'rmse', 5, 42, y, groups)
            meta['rep_hash'] = fbh._hash_array(x)
            assert fbh._save_cache_with_meta(path, meta, dict(score=j+1., fold_scores=[j+1.]*5))
    splitter, _ = fbh._make_cv_splitter(groups, 5, 42, task_type='regression', shrink_to_fit=True)
    for i, (idx, _) in enumerate(splitter.split(next(iter(reps.values())), y, groups)):
        carve = internal_holdout_split(len(idx), y[idx], groups[idx], 0.2,
                                       input_kind='vector', label_horizon=0, dataset_name=namespace)
        key = fbh._fold_input_hash({k: x[idx] for k, x in reps.items()}, y[idx], *carve)
        path = fbh._fold_score_cache_path(namespace, 'alloc', i, 'rf', key)
        meta = dict(kind='fold_alloc', evaluator='rf', fold_idx=i, input_hash=key)
        assert fbh._save_cache_with_meta(path, meta, dict(metric_scores={'rmse': dict.fromkeys(reps, -1.)}))
    with ResultCache(namespace) as store:
        store.upsert_rows(rows)
        return store.path


@pytest.fixture
def tasks(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path))
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '1')
    monkeypatch.setattr('kirby.paths.data_dir', lambda *parts, **kw: tmp_path.joinpath(*parts))
    monkeypatch.setattr(_shared, 'fold_searches', lambda *a, **kw: pytest.fail('unexpected search'))
    monkeypatch.setattr(fbh, 'find_best_hybrid', lambda *a, **kw: pytest.fail('unexpected search'))
    monkeypatch.setattr(opig, '_fit_scaled', lambda m, x, y, test: (x[:, 0], test[:, 0]))
    factories = lambda models, *args, **kw: dict.fromkeys(models, object)
    monkeypatch.setattr(opig, 'get_model_factories', factories)
    monkeypatch.setattr(_shared, 'get_model_factories', factories)
    monkeypatch.setattr(_shared, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    def fake_build(train, test, y, bp, **kw):
        # The first two candidates select the same feature.
        assert set(bp.rep_scores) == set(train)
        key = next(iter(train))
        return train[key], test[key], {key: dict(selected_indices=[int(bp.budget > 25)])}
    monkeypatch.setattr(_shared, 'build_fold_hybrid', fake_build)
    n = 30
    labels = np.arange(n, dtype=float) % 4
    groups = np.arange(n)
    pairs = [(i, j, abs(labels[i]-labels[j])) for i, j in combinations(range(n), 2)]
    smiles = [f'input{i}' for i in range(n)]
    ac = sum(d >= 2.0 for _, _, d in pairs)
    raw, loaded = {}, {}
    for target in MODELS:
        info = chembl_qsar.TARGETS[target]
        inputs = tmp_path / 'chembl_qsar' / info['dir']
        inputs.mkdir(parents=True)
        for field in ('mmp_csv', 'compound_csv'):
            (inputs / info[field]).touch()
        ds, names, models = checks.chembl_spec(target)
        assert models == MODELS[target]
        monkeypatch.setitem(checks.CHEMBL_PAIRS, target, (len(pairs), ac))
        raw[target] = dict(target_id=target, target_name=target, smiles=smiles, labels=labels,
                           ac_threshold=2.0, n_activity_cliffs=ac, mmp_pairs=pairs)
        loaded[ds] = dict(dataset_name=ds, task_type='regression', domain='molecular',
                          smiles=smiles.copy(), labels=labels.copy(), groups=groups.copy(),
                          reps={r: np.column_stack([labels, groups]) for r in names},
                          augmentations={r: labels[:, None] for r in DATASET_REPS[ds]['augmentation']},
                          mmp_pairs=pairs.copy())
        directory = tmp_path / 'rep_cache' / ds
        directory.mkdir(parents=True)
        (directory / '_identity.json').write_text(json.dumps(_shared._rep_identity(smiles)))
        for rep in [*names, *loaded[ds]['augmentations']]:
            (directory / f'{rep}.npy').write_bytes(b'synthetic')
    monkeypatch.setattr(chembl_qsar, 'load_chembl_qsar', raw.__getitem__)
    monkeypatch.setattr(molecular, 'assign_scaffold_groups', lambda s: (groups, n))
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda ds: (loaded[ds], list(loaded[ds]['reps'])))
    return loaded


def outer(data):
    return fbh.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'], 5, 42, 'regression')


@pytest.mark.parametrize('smoke', [True, False])
def test_saved_search_matches_worker_and_restart(tmp_path, monkeypatch, tasks, smoke):
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', str(int(smoke)))
    results = {}
    ck = Checkpoint(tmp_path / 'check.jsonl', {'version': checks.CHEMBL_SEARCH_VERSION})
    for target, models in MODELS.items():
        ds, names, _ = checks.chembl_spec(target)
        data = tasks[ds]
        paths = {}
        for i, (tr, _) in enumerate(outer(data)):
            path = save_search(ds, models, data, i, tr)
            paths[path] = path.read_bytes()
            if smoke:
                break
        result = results[target] = opig.evaluate_target(target, 5, ck, 'pruned')
        assert result['dataset_name'] == ds and result['models'] == models
        assert result['n_outer_folds'] == 5
        assert len(result['per_fold_selection']) == (1 if smoke else 5)
        assert result['per_fold_selection'][0]['models'][models[0]]['hybrids']['general2']['budget'] == 50
        assert all(p.read_bytes() == before for p, before in paths.items())
    settings = dict(n_outer_folds=5, paper3_smoke=smoke, experiments_search='pruned')
    def validate():
        checks.validate_result('.', 'comparison', 'opig_activity_cliff_qsar', results, settings)
    validate()
    monkeypatch.setattr(opig, 'evaluate_fold', lambda *a, **kw: pytest.fail('unexpected refit'))
    opig.evaluate_target('d2', 5, Checkpoint(ck.path, ck.identity), 'pruned')
    for key, value in [('dataset_name', 'chembl_qsar'), ('metric', 'mae'), ('gap_comparison', '>'),
                       ('reps_missing', ['missing']), ('rule_missing', ['missing']), ('search', 'fast')]:
        original = results['fxa'][key]
        results['fxa'][key] = value
        with pytest.raises(ValueError):
            validate()
        results['fxa'][key] = original
    original = copy.deepcopy(results['mpro'])
    del results['mpro']['results']['kirby_hybrid']['models']['dnn']
    with pytest.raises(ValueError):
        validate()
    results['mpro'] = original
    results['d2']['n_acs'] -= 1
    with pytest.raises(ValueError, match='inclusive'):
        validate()


@pytest.mark.parametrize('field', ['smiles', 'labels', 'groups', 'mmp_pairs', 'reps', 'augmentations'])
def test_changed_inputs_refused(tasks, field):
    task = tasks['chembl_qsar_d2']
    if field in ('reps', 'augmentations'):
        task[field].pop(next(iter(task[field])))
    else:
        task[field] = task[field][::-1]
    with pytest.raises(ValueError):
        opig._registered_data('d2')


@pytest.mark.parametrize('field', ['labels', 'groups', 'matrix', 'width', 'other_target'])
def test_mismatched_cache_never_reused(tasks, field):
    ds = 'chembl_qsar_d2'
    task = tasks[ds]
    tr = outer(task)[0][0]
    path = save_search(ds, MODELS['d2'], task, 0, tr)
    before = path.read_bytes()
    reps = {r: x[tr] for r, x in task['reps'].items()}
    labels, groups = task['labels'][tr], task['groups'][tr]
    if field == 'labels':
        labels[0] += 1
    elif field == 'groups':
        groups[0] += 1
    elif field == 'matrix':
        reps['ecfp4'][0, 0] += 1
    elif field == 'width':
        reps['ecfp4'] = reps['ecfp4'][:, :1]
    else:
        ds = 'chembl_qsar_fxa'
    with pytest.raises(ValueError):
        opig._read_search(ds, 0, 5, reps, labels, groups, MODELS['d2'])
    assert path.read_bytes() == before


def test_inclusive_labels():
    values = np.array([0., 2., 0.])
    scores = opig.evaluate_ac_performance(values, values, [(0, 1, 2.), (0, 2, 0.)])
    assert scores['tp'] == scores['tn'] == 1


def test_worker_arguments_and_json(tmp_path, monkeypatch, tasks):
    from experiments.papers import ledger
    settings = dict(n_outer_folds=5, paper3_smoke=True, experiments_search='pruned',
                    cache_dir=str(tmp_path / 'cache'),
                    searches={'pruned': dict(space='full', pruning='calibrated')})
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    target = tmp_path / 'comparisons' / 'opig_activity_cliff_qsar.json'
    monkeypatch.setattr(sys, 'argv', ['opig_activity_cliff_qsar.py', '--output', str(target)])
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    for k, v in ledger.settings_env(settings, 'pruned').items():
        monkeypatch.setenv(k, v)
    cache = Path(ledger.search_cache(settings, 'pruned'))
    cache.mkdir()
    (cache / 'rep_cache').symlink_to(tmp_path / 'rep_cache', target_is_directory=True)
    for name, models in MODELS.items():
        ds, _, _ = checks.chembl_spec(name)
        data = tasks[ds]
        save_search(ds, models, data, 0, outer(data)[0][0])
    opig.main()
    results = json.loads(target.read_text())
    checks.validate_result(target, 'comparison', target.stem, results, settings)
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path))
    with pytest.raises(SystemExit):
        opig.main()
    assert json.loads(target.read_text()) == results


def test_pruned_augmentation_and_training_graphs(tmp_path, monkeypatch, tasks):
    from experiments.papers import clean_read, ledger, pruned_winners, training_views
    from kirby.representations import molecular as representations

    ds, models = 'chembl_qsar_d2', MODELS['d2']
    data = tasks[ds]
    train, held = outer(data)[0]
    save_search(ds, models, data, 0, train)
    original = opig._read_search(ds, 0, 5, {k: v[train] for k, v in data['reps'].items()},
                                 data['labels'][train], data['groups'][train], models)
    conditions = {'none': original}
    for method, score in [('capped', .4), ('uncapped', .3)]:
        conditions[method] = copy.deepcopy(original)
        for r in conditions[method].all_results:
            r['blueprint'].augmentation_strategy = method
            if r['budget'] == 10:
                r.update(score_mean=score, fold_scores=[score]*5)
    settings = dict(n_outer_folds=5, experiments_search='pruned', cache_dir=str(tmp_path / 'cache'),
                    searches={'pruned': {'augmentation': ['capped', 'uncapped']}})
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPERS_CLEAN_READ', '1')
    monkeypatch.setattr(opig, '_read_search', lambda *a: pytest.fail('used only the original scores'))

    class Table:
        def view(self, indices):
            np.testing.assert_array_equal(indices, train)
            return data['labels'][:, None]

        def vocabulary(self, indices):
            return indices.tolist()

    monkeypatch.setattr(representations, 'graph_kernel_table', lambda smiles: Table())
    folded = training_views.for_fold(training_views.prepare(data, data['reps']), train)
    winner = conditions['uncapped'].all_results[0]
    config = {k: winner[k] for k in ('allocation_method', 'importance_method', 'internal_evaluator')}
    config.update(aug_condition='uncapped', rep_count=winner['blueprint'].rep_count)
    source = dict(source_sha256='a'*64,
                  input_record=dict(widths={'graph_kernel': 1},
                                    training_views=training_views.fold_details(folded)['training_views']),
                  models=dict.fromkeys(models, dict(score=.3, top_budgets=[10],
                                                     budgets={'10': {'winners': [config]}})))
    monkeypatch.setattr(pruned_winners, 'load', lambda *args: source)

    def read(task, reps, labels, groups, tr, fold, *args, augmentations):
        assert task == ds and fold == 0 and augmentations is data['augmentations']
        np.testing.assert_array_equal(tr, train)
        assert reps['graph_kernel'].shape[1] == 1
        return conditions

    monkeypatch.setattr(clean_read, 'read', read)
    used = []
    donors = dict(zip(('capped', 'uncapped'), data['augmentations']))

    def build(tr, va, labels, bp, **kw):
        method = bp.augmentation_strategy
        name = donors[method]
        x = data['augmentations'][name]
        np.testing.assert_array_equal(kw['augmentations_train'][name], x[train])
        if len(next(iter(va.values()))) == len(held):
            np.testing.assert_array_equal(kw['augmentations_val'][name], x[held])
            used.append(method)
        return tr['graph_kernel'], va['graph_kernel'], {'augmentation_info': {name: {'selected_indices': [0]}}}

    monkeypatch.setattr(_shared, 'build_fold_hybrid', build)
    ck = Checkpoint(tmp_path / 'saved.jsonl', {'version': checks.CHEMBL_SEARCH_VERSION})
    result = opig.evaluate_target('d2', 5, ck, 'pruned')
    assert used == ['uncapped', 'capped'] * len(models)
    assert result['results']['graph_kernel']['dim'] == 1
    checks._chembl('d2', result, [0], settings)
    used.clear()
    opig.evaluate_target('d2', 5, ck, 'pruned')
    assert not used
    prior = copy.deepcopy(result)
    del prior['main_search_augmentation']
    with pytest.raises(ValueError, match='conditions'):
        checks._chembl('d2', prior, [0], settings)
    source['source_sha256'] = 'b'*64
    with pytest.raises(ValueError, match='Different pruned'):
        checks._chembl('d2', result, [0], settings)
    opig.evaluate_target('d2', 5, ck, 'pruned')
    assert used == ['uncapped', 'capped'] * len(models)
    del conditions['capped']
    with pytest.raises(ValueError, match='missing or changed'):
        opig.evaluate_target('d2', 5, ck, 'pruned')


def test_changed_blueprint_refused(tasks, monkeypatch):
    ds = 'chembl_qsar_d2'
    data = tasks[ds]
    tr = outer(data)[0][0]
    save_search(ds, MODELS['d2'], data, 0, tr)
    original = ResultCache.fetch_rows
    def wrong_metric(store, identity):
        rows = original(store, identity)
        rows[0]['blueprint'].metric = 'mae'
        return rows
    monkeypatch.setattr(ResultCache, 'fetch_rows', wrong_metric)
    with pytest.raises(ValueError, match='blueprint'):
        opig._read_search(ds, 0, 5, {r: x[tr] for r, x in data['reps'].items()},
                          data['labels'][tr], data['groups'][tr], MODELS['d2'])
