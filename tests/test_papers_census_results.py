"""Synthetic shared-vector counts, fold recovery and worker failures."""
from copy import deepcopy
import csv
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint, _shared, dataset_policy, decided_grid
from experiments import opig_shared_vectors_census as census
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search, census_results, paper2, plan


def test_census_view_lists_match_the_worker_for_every_planned_task(monkeypatch, tmp_path):
    from experiments.papers import ledger, representation_cache
    from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM
    settings = ledger.default_settings(tmp_path / 'cache', None)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    for key, value in ledger.settings_env(settings, 'pruned').items():
        monkeypatch.setenv(key, value)
    checked = []
    for name in plan.PAPER2_DATASETS:
        domain = dataset_policy.DATASET_REGISTRY_DATA[name].domain
        if paper2.CENSUS not in paper2.scripts_for(name, domain):
            continue
        checked.append(name)
        assert sorted(census.pool_for(name)) == sorted(representation_cache.required_views(name))
        general, additions = census.hybrid_pool(name)
        assert general == DATASET_REPS[REP_LIST_FROM.get(name, name)]['general']
        assert additions == []
    assert {'herg_ic50', 'herg_ki', 'ginkgo_hic', 'ginkgo_colloidal'} <= set(checked)
    assert _shared._rep_cache_name('herg_ic50') != _shared._rep_cache_name('herg_ki')


@pytest.mark.parametrize('tasks', [
    'herg_ki', 'qm9_alpha', {'herg_ki': False}, True, [None], [['herg_ki']],
    ['herg_ki', 'herg_ki'], ['herg_ki', 'herg_k'], ['nt_promoter_tata'], ['buchwald_hartwig'],
])
def test_invalid_census_selection_cannot_open_a_task_or_dispatch_it(tmp_path, tasks):
    settings = dict(paper2=dict(census_tasks=tasks))
    for task in ('herg', 'herg_ki', 'qm9', 'qm9_alpha'):
        row = dict(dataset=task)
        assert 'paper2.census_tasks' in paper2.hold(settings, row, {}, paper2.CENSUS)
        with pytest.raises(ValueError, match='paper2.census_tasks'):
            paper2.command('python', tmp_path, task, paper2.CENSUS, settings, {})
        assert paper2.hold(settings, row, {}, 'c01') is None


def test_exact_census_selection_controls_eligibility_and_dispatch(tmp_path):
    available = [d for d in plan.PAPER2_DATASETS
                 if paper2.CENSUS in paper2.scripts_for(d, plan.dataset_info(d)[0])]
    for tasks in (None, [], ['herg_ki', 'qm9_alpha'], available):
        settings = dict(paper2=dict(census_tasks=tasks))
        ready = [d for d in available
                 if not paper2.hold(settings, dict(dataset=d), {}, paper2.CENSUS)]
        assert set(ready) == set(tasks or [])
        for name in ready:
            command, _, _ = paper2.command('python', tmp_path, name, paper2.CENSUS, settings, {})
            assert command[command.index('--datasets') + 1] == name
    with pytest.raises(ValueError, match='not selected'):
        paper2.command('python', tmp_path, 'herg', paper2.CENSUS,
                       dict(paper2=dict(census_tasks=['herg_ki'])), {})
    # Availability checks can inspect a command before any task is selected.
    command, _, _ = paper2.command('python', tmp_path, 'herg', paper2.CENSUS, {}, {}, verify_only=True)
    assert '--datasets' in command


TASK = 'flab_expression_koenig'
BINARY = 'tz_her2_binary'


def _writer(monkeypatch, tmp_path, ds=TASK, *, single=False, entropy=False):
    """Exercise the script and real checkpoint reader without model or data access."""
    engine = import_module('kirby.find_best_hybrid')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', ds)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.setattr(additional_search, 'metadata', additional_search.importance_identity)
    monkeypatch.setattr(census, 'apply_distance_metric_arg', lambda args: None)
    models = ['rf', 'dnn']
    monkeypatch.setattr(decided_grid, 'decided_models',
                        lambda task, tier: ['knn'] if tier == 'general_distance' else models)
    monkeypatch.setattr(plan, '_registered_models', lambda task: tuple(models))
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, ds,
                        dict(general=['left', 'right'], augmentation=['donor']))
    monkeypatch.setattr(_shared, '_rep_cache_dir', lambda: tmp_path)
    folder = tmp_path / ds
    folder.mkdir()
    index = np.arange(20)
    views = dict(left=index[:, None].copy(), right=(index // 2)[:, None], donor=(index + 1)[:, None])
    second = 'right'
    if entropy:
        from _papers_training_fixture import defer
        from experiments.papers import representation_cache
        second = representation_cache.ENTROPY_VIEW
        complexity_helpers.DATASET_REPS[ds]['general'][1] = second
        views[second] = np.column_stack((views.pop('right'), index))
        defer(views)
        monkeypatch.setattr(representation_cache, 'entropy_cache_info', lambda p: {'n_samples': 20})
    for name in views:
        if name != 'esm2_entropy_top20':
            (folder / (name + '.npy')).touch()
    info = dataset_policy.DATASET_REGISTRY_DATA[ds]
    data = dict(reps=views, domain=info.domain, heavy_seqs=['A'] * len(index), groups=index.copy(),
                task_type=info.task_type, labels=index % 2 if ds == BINARY else index.copy())
    monkeypatch.setattr(_shared, 'load_data', lambda *a, **kw: data)
    monkeypatch.setattr(_shared, '_resolve_dataset_metric',
                        lambda **kw: (info.metric, info.task_type, info.lower_is_better))
    folds = [(index[index % 5 != k], index[index % 5 == k]) for k in range(5)]
    monkeypatch.setattr(engine, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(engine, 'get_model', lambda *a, **kw: object())
    monkeypatch.setattr(_shared, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    called = []

    def hybrid(name):
        bp = SimpleNamespace(view=name, budget=10, allocation_method='allocation',
                             importance_method='importance', internal_evaluator='evaluator')
        return dict(blueprint=bp, aug_condition='none', score_mean=.7)

    def select(base, *a, **kw):
        called.append(kw['fold_i'])
        if entropy:
            np.testing.assert_array_equal(base[second].train, kw['train_idx'])
        detail = dict(selected=[dict(rep=name, score=.5) for name in base])
        return {m: dict(base=list(base), base_detail=detail,
                        hybrids=[hybrid('left')] if single else [hybrid(k) for k in base],
                        hybrids_skipped_identical_features=[dict(label='same')] if single else [])
                for m in models}

    monkeypatch.setattr(_shared, 'fold_standard_selection', select)
    monkeypatch.setattr(_shared, 'fold_searches', lambda *a, **kw: {'none': SimpleNamespace()})
    monkeypatch.setattr(_shared, 'top_hybrids_across_models',
                        lambda *a, **kw: dict(selected=[hybrid(second)]))
    monkeypatch.setattr(_shared, 'build_fold_hybrid',
                        lambda train, test, y, bp, **kw: (train[bp.view], test[bp.view], {}))

    def checkpoint(*args, **kwargs):
        return _checkpoint.Checkpoint(tmp_path / 'counts.partial.jsonl', {'ds': ds}, force_rerun=False)

    monkeypatch.setattr(_checkpoint, 'script_checkpoint', checkpoint)
    monkeypatch.setattr(sys, 'argv', ['census', '--datasets', ds, '--output-dir', str(tmp_path),
                                     '--n-outer-folds', '5'])
    path = tmp_path / 'opig_shared_vectors_census.json'

    def run():
        census.main()
        result = json.loads(path.read_text())
        paper2.validate(result, ds, paper2.CENSUS, {'n_outer_folds': 5})
        return result

    return SimpleNamespace(run=run, path=path, checkpoint=checkpoint, called=called,
                           data=data, folder=folder, folds=folds)


def test_training_positions_match_the_hybrid_but_do_not_change_descriptive_counts(monkeypatch, tmp_path):
    from experiments.papers import ledger, pruned_winners

    w = _writer(monkeypatch, tmp_path, entropy=True)
    name = 'esm2_entropy_top20'
    data = w.run()
    meta = data['per_dataset'][0]
    assert meta['single_view_scope'] == 'all_samples_descriptive'
    descriptive = next(r for r in data['per_representation'] if r.get('representation') == name)
    assert descriptive['n_molecules_sharing'] == 0
    matched = [f['matched_views'] for f in meta['hybrid_folds']]
    rows = [next(r for r in counts['per_representation'] if r['representation'] == name)
            for counts in matched]
    assert [r['n_molecules_sharing'] for r in rows] == [20, 0, 0, 0, 0]
    assert rows[0]['n_held_out_merged'] == 4
    assert matched[0]['whole_pool_concatenated'][0]['n_held_out_merged'] == 0
    assert w.run()['per_dataset'] == data['per_dataset'] and w.called == list(range(5))

    def original(root, settings, task, k, method):
        assert task == TASK and method == 'none'
        row = meta['hybrid_folds'][k]
        return dict(input_record=dict(views_sha256=row['training_view_sources'],
                                      widths=row['training_view_widths'],
                                      training_views=row['training_views']))

    monkeypatch.setattr(ledger, 'read_settings', lambda root: {})
    monkeypatch.setattr(pruned_winners, 'load', original)
    paper2.validate(data, TASK, paper2.CENSUS, {'n_outer_folds': 5}, complexity_dir=tmp_path / 'complexity')
    monkeypatch.setattr(pruned_winners, 'load', lambda *args, **kwargs: original(
        tmp_path, {}, TASK, 1, 'none'))
    with pytest.raises(ValueError, match='Different .* training features'):
        paper2.validate(data, TASK, paper2.CENSUS, {'n_outer_folds': 5}, complexity_dir=tmp_path / 'complexity')
    rows[0]['n_features'] = 2
    with pytest.raises(ValueError, match='width'):
        paper2.validate(data, TASK, paper2.CENSUS, {'n_outer_folds': 5})


def test_census_checks_donors_against_the_main_search(monkeypatch, tmp_path):
    from experiments.papers import selected_features

    w = _writer(monkeypatch, tmp_path)
    monkeypatch.setenv(selected_features.VARIABLE, json.dumps([TASK, ['capped', 'uncapped']]))
    monkeypatch.setattr(additional_search, 'metadata', lambda task: selected_features.identity())
    data = w.run()
    views = data['per_dataset'][0]['hybrid_pool']
    assert views['augmentation'] == ['donor']
    views['augmentation'] = []
    with pytest.raises(ValueError, match='shared vector census'):
        paper2.validate(data, TASK, paper2.CENSUS, {'n_outer_folds': 5})


def test_cached_qm9_tasks_use_shared_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(_shared, '_rep_cache_dir', lambda: tmp_path)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    folder = tmp_path / 'qm9'
    folder.mkdir()
    for name in ('left.npy', '._right.npy', 'right.tmp.npy'):
        (folder / name).touch()
    (folder / 'broken.npy').symlink_to(folder / 'absent')
    for task in ('qm9', 'qm9_mu', 'qm9_alpha'):
        assert census.cached_reps(task) == {'left'}


@pytest.mark.parametrize('ds', [TASK, BINARY])
@pytest.mark.parametrize('single', [False, True])
def test_saved_fold_requires_complete_counts(monkeypatch, tmp_path, ds, single):
    w = _writer(monkeypatch, tmp_path, ds, single=single)
    first = w.run()
    ck = w.checkpoint()
    assert len(ck.keys()) == 5
    key, = [k for k in ck.keys() if k['fold'] == 2]
    rows, record = ck.get(**key)
    rows.pop(0)
    assert ck.put((rows, record), **key)
    assert w.run()['per_representation'] == first['per_representation']
    assert w.run()['per_dataset'] == first['per_dataset']
    assert w.called == [0, 1, 2, 3, 4, 2]
    if ds == BINARY:
        assert all('similarity' in r['unavailable'] for r in first['per_dataset'][0]['hybrid_folds'])


def test_legacy_partial_cannot_hide_missing_donor(monkeypatch, tmp_path):
    w = _writer(monkeypatch, tmp_path)
    first = w.run()
    ck = w.checkpoint()
    old = {key: value for key, value in ck.keys()[0].items()
           if key in ('dataset', 'names', 'hybrid_set', 'count_knn_distance', 'n_outer_folds')}
    assert ck.put((first['per_representation'][:-1], [], None, first['per_dataset'][0]), **old)
    (w.folder / 'donor.npy').unlink()
    with pytest.raises(SystemExit, match='1'):
        w.run()
    failed = json.loads(w.path.read_text())
    assert failed.get('result_status') != 'ok'
    assert 'donor' in failed['per_dataset'][0]['error']
    (w.folder / 'donor.npy').touch()
    donor = w.data['reps'].pop('donor')
    with pytest.raises(SystemExit, match='1'):
        w.run()
    w.data['reps']['donor'] = donor
    assert w.run()['per_representation'] == first['per_representation']
    assert w.called == list(range(5))


def test_fold_recovery_checks_actual_inputs_and_indices(monkeypatch, tmp_path):
    w = _writer(monkeypatch, tmp_path)
    w.run()
    tr, va = w.folds[1]
    w.folds[1] = tr[::-1], va
    w.run()
    assert w.called == [0, 1, 2, 3, 4, 1]
    for values in (w.data['reps']['left'], w.data['groups'], w.data['labels']):
        w.called.clear()
        values[0] += 2
        w.run()
        assert w.called == list(range(5))


def test_failed_build_is_retried_without_repeating_successful_folds(monkeypatch, tmp_path):
    w = _writer(monkeypatch, tmp_path)
    original = _shared.build_fold_hybrid

    def build(train, test, *a, **kw):
        if test['left'][0, 0] == 2:
            raise RuntimeError('synthetic build error')
        return original(train, test, *a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(_shared, 'build_fold_hybrid', build)
        with pytest.raises(SystemExit, match='1'):
            w.run()
    assert json.loads(w.path.read_text())['hybrid_search_failures']
    assert {k['fold'] for k in w.checkpoint().keys()} == {0, 1, 3, 4}
    w.run()
    assert w.called == [0, 1, 2, 3, 4, 2]


def test_final_result_needs_complete_counts_and_matching_views(monkeypatch, tmp_path):
    result = _writer(monkeypatch, tmp_path).run()
    for change in (
        lambda d: d['per_representation'][0].update(error='stale'),
        lambda d: d['per_representation'].pop(0),
        lambda d: d['per_representation'].pop(-1),
        lambda d: d['per_representation'][-1].update(n_held_out_merged=-1),
        lambda d: d['per_representation'][-1].update(missing_reason='failed'),
        lambda d: d['per_dataset'][0]['hybrid_folds'].pop(),
        lambda d: d['per_dataset'][0]['hybrid_failures'].append({'error': 'stale'}),
        lambda d: d['whole_pool_concatenated'][0]['representations'].pop(),
        lambda d: d['pairwise'].pop(),
    ):
        bad = deepcopy(result)
        change(bad)
        with pytest.raises(ValueError, match='census'):
            census_results.validate(bad, TASK, 5)


@pytest.mark.parametrize('cached,fresh', [(np.nan, 1.), (1., np.nan), (np.inf, np.inf)])
def test_freshness_never_accepts_nonfinite_features(monkeypatch, cached, fresh):
    molecular = import_module('kirby.representations.molecular')
    monkeypatch.setattr(molecular, 'create_ecfp4', lambda samples: [[fresh]])
    data = dict(smiles=['synthetic'], reps={'ecfp4': np.array([[cached]])})
    result = census.freshness_check(data, ['ecfp4'])['ecfp4']
    assert result['matches'] is False
    assert result['rows_that_differ'] == 1
    assert result['largest_difference'] is None


def test_papers_molecular_census_uses_full_key_then_first_block(monkeypatch, tmp_path):
    pytest.importorskip('rdkit.Chem')
    w = _writer(monkeypatch, tmp_path, 'logd')
    # A protonation change preserves the first InChIKey block but gives
    # different non-isomeric SMILES. A different spelling of the acid gives
    # the same full key. Consecutive pairs share a row of the right view.
    acid, anion = 'CC(=O)O', 'CC(=O)[O-]'
    w.data['smiles'] = [acid, acid, acid, anion, acid, 'OC(=O)C', acid, 'CCO'] + [acid] * 12
    full = census.input_keys(w.data, 'molecular')
    assert full[2] != full[3] and full[4] == full[5]
    keys = census.stereo_stripped_keys(w.data, 'molecular', full_keys=full)
    assert keys[2] == keys[3] == full[2].split('-')[0]
    result = w.run()
    row = next(r for r in result['per_representation'] if r.get('representation') == 'right')
    assert row['n_from_zero_rows'] == 2
    assert row['n_from_repeated_input'] == 14
    assert row['n_representation_merged'] == 4
    assert row['n_stereo_only'] == 2
    assert result['molecular_keys_method'] == census.MOLECULAR_KEYS_METHOD
    for change in (
        lambda d: d.pop('molecular_keys_method'),
        lambda d: d['per_dataset'][0].pop('molecular_keys_method'),
        lambda d: d['per_representation'][0].pop('molecular_keys_method'),
        lambda d: d['per_representation'][0].update(molecular_keys_method='smiles'),
        lambda d: d['per_dataset'][0].update(domain='antibody'),
    ):
        bad = deepcopy(result)
        change(bad)
        with pytest.raises(ValueError, match='census'):
            paper2.validate(bad, 'logd', paper2.CENSUS, {'n_outer_folds': 5})

    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    monkeypatch.delenv('KIRBY_PAPER2_TASK')
    old = census.stereo_stripped_keys(w.data, 'molecular')
    assert old[2] != old[3]
    assert census.input_keys({'smiles': ['']}, 'molecular').tolist() == ['UNPARSED:']


def test_papers_molecular_keys_cannot_be_missing_or_unparseable(monkeypatch, tmp_path):
    chem = pytest.importorskip('rdkit.Chem')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    for data in ({}, {'smiles': []}, {'smiles': ['']}, {'smiles': ['invalid']},
                 {'smiles': ['C'], 'labels': [1, 2]}):
        with pytest.raises(ValueError, match='InChIKey'):
            census.input_keys(data, 'molecular')
    monkeypatch.setattr(chem, 'MolToInchiKey', lambda molecule: 'WRONG')
    with pytest.raises(ValueError, match='InChIKey'):
        census.stereo_stripped_keys({'smiles': ['C']}, 'molecular')
    with pytest.raises(ValueError, match='InChIKey'):
        census.stereo_stripped_keys({'smiles': ['C']}, 'molecular', full_keys=['WRONG'])


def test_antibody_census_keeps_sequence_keys(monkeypatch, tmp_path):
    w = _writer(monkeypatch, tmp_path)
    result = w.run()
    assert 'molecular_keys_method' not in result
    assert 'molecular_keys_method' not in result['per_dataset'][0]
    assert all('molecular_keys_method' not in row for row in result['per_representation'])
    assert census.stereo_stripped_keys(w.data, 'antibody') is None
    assert set(census.input_keys(w.data, 'antibody')) == {'A|'}


def test_papers_census_search_keeps_loader_order(monkeypatch, tmp_path):
    w = _writer(monkeypatch, tmp_path)
    views = w.data['reps']
    # As with a mutation view, the first registered view was loaded last.
    w.data['reps'] = {k: views[k] for k in ('right', 'donor', 'left')}
    result = w.run()
    meta = result['per_dataset'][0]
    assert meta['hybrid_pool']['general'] == ['left', 'right']
    for fold in meta['hybrid_folds']:
        assert all(m['base_representations'] == ['right', 'left'] for m in fold['models'].values())
    assert all([name for name, _ in k['views']] == ['right', 'left'] for k in w.checkpoint().keys())


def test_papers_census_mixed_groups_on_every_matrix(monkeypatch, tmp_path):
    w = _writer(monkeypatch, tmp_path, 'logd')
    # Two distinct full keys share a first block. The third has another block.
    a, b, c = [first * 14 + '-' + second * 10 + '-N' for first, second in ('AA', 'AB', 'CA')]
    keys = [a, a, a, a, a, b, a, c, a, a, b, a, a, c, a, a, b, c, a, b]
    w.data['smiles'] = ['synthetic'] * len(keys)
    monkeypatch.setattr(census, 'input_keys', lambda data, domain: np.array(keys, dtype=object))
    for x in w.data['reps'].values():
        x[:, 0] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 6, 7, 8]
    result = w.run()
    expected = dict(key_method=census.MOLECULAR_KEYS_METHOD, n_groups=7,
                    assigned=dict(zero_rows=2, repeated_input=2, same_first_block=2,
                                  different_first_block=2),
                    unassigned_rows=10, unassigned_groups=3, evidence_overlaps=True,
                    unassigned_evidence=dict(repeated_input=6, same_first_block=6,
                                             different_first_block=7))
    for row in result['per_representation'] + result['pairwise'] + result['whole_pool_concatenated']:
        if 'missing_reason' in row:
            assert 'cause_counts' not in row
        else:
            assert row['cause_counts'] == expected
    base = result['per_representation'][0]
    assert base['n_representation_merged'] == 14 and base['n_stereo_only'] == 5
    with w.path.with_suffix('.csv').open(newline='') as stream:
        assert json.loads(next(csv.DictReader(stream))['cause_counts']) == expected
    for change in (
        lambda d: d['per_representation'][0]['cause_counts']['assigned'].update(zero_rows=3),
        lambda d: d['per_representation'][-1].pop('cause_counts'),
        lambda d: d['pairwise'][0]['cause_counts'].update(evidence_overlaps=False),
        lambda d: d['pairwise'][0]['cause_counts']['unassigned_evidence'].pop('same_first_block'),
        lambda d: d['whole_pool_concatenated'][0]['cause_counts'].update(unassigned_groups=4),
        lambda d: d['whole_pool_concatenated'][0]['cause_counts']['assigned'].update(different_sequence=0),
    ):
        bad = deepcopy(result)
        change(bad)
        with pytest.raises(ValueError, match='census'):
            census_results.validate(bad, 'logd', 5)


def test_concatenated_zero_rows_need_zero_in_every_view(monkeypatch, tmp_path):
    w = _writer(monkeypatch, tmp_path)
    data = w.data
    for x in data['reps'].values():
        x[:, 0] = np.arange(1, 21)
    data['reps']['left'][:4] = 0
    data['reps']['right'][2:6] = 0
    data['reps']['donor'][2:4] = 1
    data['heavy_seqs'][3] = 'B'
    result = w.run()
    pair = next(r for r in result['pairwise'] if (r['rep_a'], r['rep_b']) == ('left', 'right'))
    assert pair['cause_counts']['assigned']['zero_rows'] == 2
    whole, = result['whole_pool_concatenated']
    assert whole['cause_counts']['assigned'] == dict(zero_rows=0, repeated_input=0,
                                                    different_sequence=2)


def test_hybrid_recovery_requires_current_causes_and_input_keys(monkeypatch, tmp_path):
    w = _writer(monkeypatch, tmp_path)
    w.data['reps']['right'][:, 0] = np.arange(20)
    w.data['reps']['right'][:3] = 1
    w.data['heavy_seqs'][2] = 'B'
    first = w.run()
    row = next(r for r in first['per_representation'] if r.get('slot') == 'general2')
    counts = row['cause_counts']
    assert counts['unassigned_rows'] == 3
    assert counts['unassigned_evidence'] == dict(repeated_input=2, different_sequence=3)
    ck = w.checkpoint()
    key, = [k for k in ck.keys() if k['fold'] == 2]
    rows, record = ck.get(**key)
    next(r for r in rows if r.get('slot') == 'general2').pop('cause_counts')
    assert ck.put((rows, record), **key)
    assert w.run()['per_representation'] == first['per_representation']
    assert w.called == [0, 1, 2, 3, 4, 2]
    w.called.clear()
    w.data['heavy_seqs'][2] = 'A'
    current = w.run()
    assert w.called == list(range(5))
    row = next(r for r in current['per_representation'] if r.get('slot') == 'general2')
    assert row['cause_counts']['assigned']['repeated_input'] == 3
    assert row['cause_counts']['unassigned_rows'] == 0
