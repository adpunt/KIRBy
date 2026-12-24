"""Tiny synthetic checks. No MODNet, antibody or generator runs."""
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import outline_comparisons as comparisons


TASK = 'matbench_jdft2d'
HYBRID = 'dnn_hybrid1'


def test_only_requested_matbench_comparisons_can_be_planned(tmp_path, monkeypatch):
    from experiments.papers import plan

    monkeypatch.setattr(plan, 'PAPER2_DATASETS', ())
    assert comparisons.units({}) == []
    assert comparisons.units({'paper2': {'generator_manifest': 'check.json'}}) == []
    settings = {'paper2': {'modnet_feature_scores': {TASK: {}}}}
    key, = comparisons.units(settings)
    assert comparisons.dependencies(key) == (TASK,)
    assert 'registration' in comparisons.hold(tmp_path, settings, key, {})
    assert not comparisons.named(comparisons.GENERATOR)
    with pytest.raises(ValueError):
        comparisons.units({'paper2': {'modnet_feature_scores': {'../bad': {}}}})
    with pytest.raises(ValueError):
        comparisons.command('python', tmp_path, {}, key)
    monkeypatch.setattr(plan, 'PAPER2_DATASETS', (TASK,))
    settings.update(n_outer_folds=5, experiments_search='pruned')
    assert 'fit_preset' in comparisons.hold(tmp_path, settings, key, {})
    settings['paper2']['modnet_feature_scores'][TASK] = dict(
        protocol='fit_preset', hybrids=[HYBRID], root=str(tmp_path), seed=1, python=sys.executable)
    assert 'reps' in comparisons.hold(tmp_path, settings, key, {})


def test_modnet_schedule_keeps_unregistered_tasks_visible_but_closed(tmp_path, monkeypatch):
    from experiments.papers import plan, paper2_comparisons as schedule

    settings = {'paper2': {'modnet_feature_scores': {TASK: {}}}}
    key, = comparisons.units(settings)
    label = 'opig:' + key
    monkeypatch.setattr(plan, 'PAPER2_DATASETS', ('logd', 'herg'))
    assert not dict(schedule.rows(['logd'], settings))
    missing = dict(schedule.rows(plan.PAPER2_DATASETS, settings))[label]
    assert not missing['datasets']
    assert 'registration' in schedule.hold(tmp_path, settings, {}, missing, key)
    assert plan.result_file(tmp_path, 'paper2', label, key) == comparisons.result_file(tmp_path, key)
    assert not schedule.named(comparisons.GENERATOR)
    assert not schedule.named(comparisons.BINDING)

    monkeypatch.setattr(plan, 'PAPER2_DATASETS', ('logd', 'herg', TASK))
    entry = dict(schedule.rows([TASK], settings))[label]
    assert entry['datasets'] == [TASK]
    assert 'C02' in schedule.hold(tmp_path, settings, {}, entry, key)
    cmd, _, out = schedule.command('python', tmp_path, label, entry, key, settings, {}, True)
    assert cmd[-2:] == ['--unit', key] and out == tmp_path / 'comparisons' / comparisons.MODNET
    with pytest.raises(ValueError, match='Incomplete comparison'):
        schedule.validate({}, tmp_path, key, settings)


def test_generator_requires_four_distinct_inputs_per_budget():
    same = 'arms_this_one_is_feature_identical_to'
    data = dict(experiment=comparisons.GENERATOR, steering_model='lightgbm',
                steering_dataset='herg_ki', oracle_dataset='herg', arms={},
                molecule_overlap=dict(molecules_in_steering_set=4, molecules_in_oracle_set=7,
                                      molecules_in_both_sets=2, oracle_molecules_rdkit_could_not_parse=0,
                                      molecules_left_to_fit_the_oracle_on=5))
    for key, view, width in [('B', 'ecfp4', 2048), ('E', 'other', 64),
                             ('C_b25', 'other', 23), ('D_b25', 'other', 23)]:
        data['arms'][key] = dict(features_the_predictor_sees=width, representations_used=[view],
                                 **{same: []})
    assert comparisons.generator_readiness(data) == [25]
    with pytest.raises(ValueError, match='removed'):
        comparisons.generator_readiness(dict(data, molecule_overlap=dict(
            data['molecule_overlap'], molecules_in_both_sets=3)))
    data['arms']['D_b25'][same] = ['C_b25']
    with pytest.raises(ValueError, match='identical'):
        comparisons.generator_readiness(data)
    data['arms']['E']['representations_used'] = ['ecfp4']
    with pytest.raises(ValueError, match='already'):
        comparisons.generator_readiness(data)


def test_export_must_match_compounds_indices_and_c02_selection(tmp_path):
    path = tmp_path / 'test.npz'
    selected = dict(label='x', allocation_method='equal', importance_method='test', budget=2,
                    internal_evaluator='dnn', rep_count=1, step_size=None, n_features=2,
                    aug_condition='capped')
    np.savez(path, X_train=np.ones((2, 2)), X_test=np.ones((1, 2)), ids=['a', 'b', 'c'],
             train_index=[0, 2], test_index=[1], feature_names=['h0', 'h1'],
             recipe=json.dumps(dict(selected, score_mean=.7)))
    selected.update(train_score=.7, n_features_built=2)
    assert comparisons._check_export(path, list('abc'), [0, 2], [1], selected) == 2
    with pytest.raises(ValueError, match='compounds'):
        comparisons._check_export(path, list('acb'), [0, 2], [1], selected)
    with pytest.raises(ValueError, match='fold'):
        comparisons._check_export(path, list('abc'), [0, 1], [2], selected)
    with pytest.raises(ValueError, match='C02'):
        comparisons._check_export(path, list('abc'), [0, 2], [1], dict(selected, aug_condition='none'))


def test_every_fold_and_both_feature_rules_are_required():
    folds = [dict(n_train=4, n_test=1, widths={f'hybrid:{HYBRID}': 2}) for _ in range(5)]
    scores = [dict(task=TASK, fold=k, inputs=inp, measure=m, low_information=rule,
                   fast=False, mae=k, seconds_scoring=0., seconds_training=.1, n_features=2,
                   n_ranked=2, n_train=4, n_test=1, top_features=['h0', 'h1'])
              for inp, m, rule in comparisons._grid([HYBRID]) for k in range(5)]
    assert len(scores) == 85
    results = comparisons.modnet_results(scores, TASK, [HYBRID], folds)
    assert len(results) == 17 and all(r['mean_mae'] == 2 for r in results)
    for change in [dict(fast=True), dict(mae=float('nan')), dict(top_features=['h0', 'h0']),
                   dict(fold=0), dict(n_test=2), dict(n_features=3), dict(low_information='drop')]:
        with pytest.raises(ValueError):
            comparisons.modnet_results(scores[:-1] + [dict(scores[-1], **change)], TASK, [HYBRID], folds)


def test_partial_is_bound_to_its_source_and_predictions(tmp_path):
    spec = dict(task=TASK, fold=0, inputs='modnet', measure='pearson', low_information='keep')
    assert comparisons._checkpoint(tmp_path, 'source1', spec, [1]) is None
    comparisons._checkpoint(tmp_path, 'source1', dict(spec, predictions=[3]), [1])
    assert comparisons._checkpoint(tmp_path, 'source1', spec, [1])['mae'] == 2
    with pytest.raises(ValueError, match='Changed'):
        comparisons._checkpoint(tmp_path, 'source2', spec, [1])
    path, = tmp_path.glob('*.json')
    saved = json.loads(path.read_text())
    saved['score']['predictions'] = [7]
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='Changed'):
        comparisons._checkpoint(tmp_path, 'source1', spec, [1])


def test_published_scores_use_official_compound_ids_and_targets(tmp_path, monkeypatch):
    from kirby.datasets import matbench
    from experiments.papers.search_inputs import digest

    ids = list('abcde')
    groups = np.arange(5)
    labels = groups.astype(float)
    monkeypatch.setattr(matbench, 'load_matbench',
                        lambda task: dict(ids=ids, labels=labels, matbench_fold=groups, groups=groups))
    current = SimpleNamespace(validate_result=lambda *args: None)
    ref, searches, folds = {}, [], []
    for k in range(5):
        ref[f'fold_{k}'] = dict(data={ids[k]: k + 1}, scores={'mae': 1})
        searches.append(dict(labels_sha256=digest(labels), groups_sha256=digest(groups),
                             train_sha256=digest(groups[groups != k]), heldout_sha256=digest([k])))
        folds.append(dict(fold=k, n_train=4, n_val=1))
    files = dict(c02=tmp_path / 'c02.json', published=tmp_path / 'benchmark.json.gz',
                 data=tmp_path / 'task.json.gz')
    files['c02'].write_text(json.dumps(dict(per_fold=folds)))
    identity = dict(task=TASK, searches=searches, request=dict(hybrids=[]))
    with gzip.open(files['published'], 'wt') as f:
        json.dump({'tasks': {TASK: dict(results=ref)}}, f)
    checked = comparisons._prepare(current, files, identity)
    assert checked['ids'] == ids and len(checked['folds']) == 5
    ref['fold_3']['scores']['mae'] = 2
    with gzip.open(files['published'], 'wt') as f:
        json.dump({'tasks': {TASK: dict(results=ref)}}, f)
    with pytest.raises(ValueError, match='published MAE'):
        comparisons._prepare(current, files, identity)
    ids[0], ids[1] = ids[1], ids[0]
    with pytest.raises(ValueError, match='split'):
        comparisons._prepare(current, files, identity)


def test_ranking_needs_its_two_private_views_and_c02(tmp_path):
    message = comparisons._ranking_inputs(tmp_path, {comparisons.BINDING: {}})
    assert message == 'waiting for C02, esmc_llr, antiberty_llr'
    assert not list(tmp_path.iterdir())
