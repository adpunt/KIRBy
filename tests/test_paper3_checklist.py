"""Paper 3 fold scope, noise draws and hybrid neighbours."""
from unittest.mock import patch
import numpy as np
import pytest

from experiments.cliffs import settings, definitions
from experiments.noise import noise_helpers as nh, similarity_space as ss
from experiments.noise import n07_remediation as n07
from experiments.noise import n32_iterative_and_dual_selection as n32
from experiments import _shared
from kirby import noise_spec


def test_scope(monkeypatch):
    stored = settings.read()
    assert stored['definition_scope'] == ['per_fold']
    assert stored['moleculeace_models'] == ['svm', 'rf']
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    assert settings.values('definition_scope', stored) == ['per_fold']
    for option in ('all', ['whole_dataset'], ['per_fold', 'whole_dataset']):
        with pytest.raises(ValueError, match='per_fold'):
            settings.values('definition_scope', dict(stored, definition_scope=option))
    monkeypatch.delenv('KIRBY_PAPER3')
    assert 'whole_dataset' in settings.values('definition_scope', {'definition_scope': 'all'})


def test_flip_draw(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    data = dict(labels=np.tile([0, 1], 200), task_type='classification')
    groups = np.repeat(np.arange(40), 10)
    nh._classification_draw.cache_clear()
    with patch.object(noise_spec, 'calibrate', wraps=noise_spec.calibrate) as calibration:
        for condition in noise_spec.ALL_CLASSIFICATION_STRATEGIES:
            spec = nh.noise_spec_for('bace', condition, .05, is_clf=True)
            if condition == 'grouped_flip':
                assert spec.param_dict == {'group_fraction': .5}
            seen = {}
            for fold in range(5):
                tr = np.flatnonzero(groups % 5 != fold)
                y, moved, _ = nh.inject_condition(data, 'bace', condition, .05, 0,
                                                  train_idx=tr, groups=groups)
                assert np.array_equal(moved, y != data['labels'][tr])
                for i, val in zip(tr, y):
                    assert seen.setdefault(i, val) == val
            assert len(seen) == 400
        assert calibration.call_count == 7
    assert np.array_equal(data['labels'], np.tile([0, 1], 200))


def test_restricted_similarity_name():
    bits = np.eye(20)
    data = dict(reps={'a': bits, 'b': 1 - bits}, labels=np.arange(20.),
                domain='molecular', task_type='regression')
    with patch.object(_shared, 'fold_searches', return_value={'none': object()}), \
            patch.object(_shared, 'top_hybrids_across_models',
                         return_value={'selected': [{'blueprint': object()}]}), \
            patch.object(_shared, 'fold_hybrid_scoring_kwargs', return_value={}), \
            patch.object(_shared, 'build_fold_hybrid', return_value=(None, bits, {})):
        built, refused = definitions.restricted_hybrids(
            data, 'example', train_idx=np.arange(16), fold_i=0, n_folds=5,
            models=['rf'], objectives=['similarity'], fixed_grid={'example': True})
    assert not refused
    assert built['hybrid_bits'][0] is built['hybrid_counts__similarity'][0]


def test_raw_neighbours(monkeypatch):
    name = 'hybrid_bits'
    monkeypatch.setattr(ss, 'RESTRICTED_ROLES', {name: 'neighbors'})
    monkeypatch.setattr(ss, 'HYBRID_SPACES', ss.HYBRID_SPACES + (name,))
    monkeypatch.setattr(ss, 'FEATURE_SPACES', ss.FEATURE_SPACES + (name,))
    monkeypatch.setattr(ss, 'ALL_SPACES', ss.ALL_SPACES + (name,))
    monkeypatch.setattr(ss, 'GROUP_SPACES', {k: v + (name,) for k, v in ss.GROUP_SPACES.items()})
    for group in ss.GROUP_SPACES:
        sweep = ss.enumerate_settings([name], k_max=2, group=group)
        explicit = {'KIRBY_SIMILARITY_SETTINGS': ','.join(s.name for s in sweep)}
        assert ss.settings_from_env([name], k_max=2, group=group, env=explicit) == sweep
        assert [s.metric for s in sweep] == ['tanimoto', 'dice']
    bits = np.array([[1., 1., 0.], [1., 0., 1.], [0., 0., 0.], [1., 0., 0.]])
    args = dict(reps={name: bits}, train_idx=np.arange(3), val_idx=np.array([3]),
                y_train=np.arange(3))
    with patch.object(n07, '_scale_pair', side_effect=AssertionError):
        tr, va, missing = n07.fold_similarity_spaces(
            'example', sweep, model_input_tr=None, model_input_va=None, **args)
    assert not missing and np.array_equal(tr[name], bits[:3])
    fsim = n32.FoldSimilarity('example', {}, **args, groups_train=None, base_by_model={},
                             recipe_for_space_by_model={}, model_factories={}, metric=None,
                             task_type='regression')
    with patch.object(ss, 'feature_distance', side_effect=AssertionError):
        for st, expected, held in zip(sweep, [2/3, .5], [.5, 1/3]):
            lists = ss.neighbour_lists(st, spaces_train=tr, spaces_val=va, y_train=args['y_train'])
            np.testing.assert_allclose(lists['dist_train'][0], [expected, 1])
            np.testing.assert_allclose(lists['dist_val'][0], [held, held])
            full, why = fsim.full_distance(st, 'svm', None)
            assert why is None
            np.testing.assert_allclose(full[0], [0, expected, 1])
            assert full[2, 2] == 0
    for invalid in (-1., .5, 2., np.nan, np.inf):
        bits[3, 1] = invalid
        with pytest.raises(ValueError, match='0/1'):
            n07.fold_similarity_spaces('example', sweep, model_input_tr=None,
                                       model_input_va=None, **args)

def test_roles_cover_each_recorded_model():
    import json
    from experiments.decided_grid import decided_models
    from experiments.papers.plan import PAPER3_DATASETS

    for dataset in PAPER3_DATASETS:
        names = ['hybrid_bits', *['hybrid_counts__' + m for m in decided_models(dataset)]]
        roles = dict.fromkeys(names, 'neighbors')
        assert ss.hybrid_roles(json.dumps(roles)) == roles


def test_duplicate_recommendation_preserves_gain():
    from experiments.papers.review_fold0 import scores
    data = [dict(dataset='logd', experiment='n44', level=1., noise_condition='gaussian',
                 metric='rmse', lower_is_better=True, model='svm', fold=0, draw=0,
                 method=method, method_setting='x', similarity_setting='plain',
                 model_input='hybrid', score_D=2., score_Dprime=1.5)
            for method in ('a', 'b')]
    first, second = scores(data, {})
    assert second['recommendation'] == 'review for removal'
    assert second['ever_raised_top'] and first['ever_raised_top']
    assert second['identical_scores']['method'] == 'a'


def test_benchmark_training_fold_only(tmp_path, monkeypatch):
    from experiments import opig_moleculeace_cliff_check as benchmark
    from experiments.cliffs import moleculeace_agreement as ma
    from experiments.cliffs import moleculeace_cliff_model as model
    from experiments.noise import cliff_rules as cr

    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path))
    smiles = ['C', 'CC', 'CCC', 'CCCC', 'CCCCC']
    labels = np.array([0., 1., 4., 5., 100.])
    theirs = np.array([1, 0, 1, 0, 1], dtype=bool)
    monkeypatch.setattr(benchmark, 'read_target', lambda p: (smiles, labels, theirs, 0))
    folds = [(i, np.delete(np.arange(5), i), np.array([i])) for i in range(5)]
    monkeypatch.setattr(ma, 'scaffold_folds', lambda *args: folds)
    result = benchmark.score_target('example.csv', named_only=True, verbose=False)
    assert len(result['per_fold']) == 5
    assert all(row['n_molecules'] == 4 for row in result['rows'])
    assert all(row['n_targets'] == 1 for row in benchmark.pool([result]))
    rows = [dict(row, definition=row['similarity'], definition_scope='per_fold',
                 coefficient=None, representation=None, similarity_setting=None,
                 gap_form=row['gap'], gap_setting=None, is_reference=True)
            for row in result['rows'] if row['similarity'] == 'ecfp4_tanimoto_055'
            and row['gap'] == 'mad_2x']
    assert len(rows) == 5
    summary = ma.pool([{'rows': rows}])
    assert len(summary) == 5 and all(r['n_targets'] == 1 for r in summary)
    ctx = cr.CliffContext(labels, smiles=smiles)
    for i, train, val in folds:
        fields, mask = next(model.baseline_flags(ctx, 'n01', train, val))
        expected = 2 * np.median(np.abs(labels[train] - np.median(labels[train])))
        assert fields['gap_cutoff_label_units'] == expected
        assert len(mask) == 1
