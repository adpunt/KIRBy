"""Exercise Paper 2 dispatch, training splits and saved comparisons without a model search."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _shared
from experiments.complexity import c21_single_rep_augmentation as c21
from experiments.papers import augmentation, paper2


def test_c21_replacements_require_the_cap_and_each_donor_is_counted():
    record = dict(base_heldout_score=.8, aug_heldout_score=.7, base_dim=4,
                  n_base_kept=3, n_base_removed=1, n_base_displaced=1, n_added=1,
                  final_dim=4, kept=['donor'], kept_detail={'donor': 1},
                  decoys=dict(noise=0, echo=0))
    paper2._check_c21_view(record, 'capped')
    for method in ('uncapped', 'all'):
        with pytest.raises(ValueError, match='starting view'):
            paper2._check_c21_view(record, method)
        added = dict(record, n_base_kept=4, n_base_removed=0, n_base_displaced=0, final_dim=5)
        paper2._check_c21_view(added, method)
        with pytest.raises(ValueError, match='starting view'):
            paper2._check_c21_view(added, 'capped')
        with pytest.raises(ValueError, match='donor'):
            paper2._check_c21_view(dict(added, kept_detail={'wrong': 1}), method)


def settings(hybrid):
    spec = dict(view='view', hybrid=hybrid, top_n=2, n_seeds=1,
                candidate_ranking='residual_correlation', max_candidates=4)
    if hybrid == 'fixed':
        spec['hybrid_budgets'] = [2, 3]
    return dict(n_outer_folds=2, paper2=dict(c21_admission={'example': ['capped', 'uncapped']},
                                           c21_comparison={'example': spec}))


@pytest.fixture
def task(monkeypatch):
    monkeypatch.setitem(c21.DATASET_REPS, 'example', dict(general=['view', 'another'],
                                                        augmentation=['donor']))
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'example')
    monkeypatch.setenv('KIRBY_PAPERS_CLEAN_READ', '1')
    monkeypatch.delenv('KIRBY_LOCAL_REPS', raising=False)
    return 'example'


def test_explicit_request(task):
    row = dict(dataset=task)
    options = settings('pruned_winner')
    for field in ('c21_admission', 'c21_comparison'):
        missing = copy.deepcopy(options)
        del missing['paper2'][field]
        assert field in paper2.hold(missing, row, {}, 'c21')
        with pytest.raises(ValueError, match=field):
            paper2.command('python', '.', task, 'c21', missing, {})
    options['paper2']['c21_admission'][task] = ['all', 'all']
    assert 'c21_admission' in paper2.hold(options, row, {}, 'c21')
    with pytest.raises(ValueError, match='Missing c21'):
        paper2.validate(dict(dataset=task, result_status='skipped'), task, 'c21', options)


@pytest.mark.parametrize('hybrid', ['fixed', 'pruned_winner'])
def test_ic50_cannot_use_a_winner_from_different_rows(hybrid):
    name = 'herg_ic50'
    options = settings(hybrid)
    for field in ('c21_admission', 'c21_comparison'):
        values = options['paper2'][field]
        values[name] = values.pop('example')
    options['paper2']['c21_comparison'][name]['view'] = augmentation.views_for(name)['general'][0]
    reason = paper2.hold(options, dict(dataset=name), {}, 'c21')
    if hybrid == 'fixed':
        assert reason is None
    else:
        assert 'individual measurements' in reason and 'one mean per molecule' in reason


def test_echo_uses_training_values_only():
    values = np.arange(24, dtype=float).reshape(8, 3)
    train = np.arange(6)
    values[train, 2] = 0.

    def echo():
        return _shared.make_echo_donor(values, 3, .5, np.random.RandomState(3), train_idx=train)

    first = echo()
    values[6:] *= 1000
    assert first.shape == (8, 2)
    np.testing.assert_array_equal(first[train], echo()[train])


@pytest.mark.parametrize('hybrid', ['fixed', 'pruned_winner'])
@pytest.mark.parametrize('engineered', [True, False])
def test_independent_augmentation(monkeypatch, task, hybrid, engineered):
    options = settings(hybrid)
    if not engineered:
        monkeypatch.setitem(c21.DATASET_REPS[task], 'augmentation', [])
        with pytest.raises(ValueError, match='Choose the other views'):
            augmentation.request(options, task)
        options['paper2']['c21_comparison'][task]['sources'] = 'other_views'
    else:
        forbidden = copy.deepcopy(options)
        forbidden['paper2']['c21_comparison'][task]['sources'] = 'other_views'
        with pytest.raises(ValueError, match='sources'):
            augmentation.request(forbidden, task)
    assert paper2.hold(options, dict(dataset=task), {}, 'c21') is None
    env = {'KIRBY_SEARCH_AUG': 'none'}
    paper2.command('python', '.', task, 'c21', options, env)
    assert env['KIRBY_SEARCH_AUG'] == 'none'
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert augmentation.from_environment(task) == options['paper2']

    x = np.arange(60, dtype=float).reshape(12, 5)
    data = dict(labels=x[:, 0], groups=np.arange(12), task_type='regression',
                reps={'view': x, 'another': x + 1}, augmentations={'donor': x[:, :1]} if engineered else {})
    folds = [(np.arange(6), np.arange(6, 12)), (np.arange(6, 12), np.arange(6))]
    spec = dict(allocation_methods='weighted_global', importance_methods='lightgbm_gain',
                internal_evaluators='match', budgets=[2, 3], rep_count=None,
                replaced_from_file={}, grid={})
    monkeypatch.setattr(c21, 'decided_models', lambda *a: ['model'])
    monkeypatch.setattr(c21, 'decided_aug_conditions', lambda *a: ['none'])
    monkeypatch.setattr(c21, 'get_domain_metric', lambda *a: ('rmse', lambda *a: .1, True))
    monkeypatch.setattr(c21, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(c21, '_hybrid_ref_recipe', lambda *a: spec)
    monkeypatch.setattr(c21, '_single_rep_recipe', lambda *a: spec)
    monkeypatch.setattr(c21, 'get_model_factories', lambda *a, **k: {'model': object})
    monkeypatch.setattr(c21, '_fit_score_seeds', lambda *a, **k: (.125, [.125]))
    originals = []

    def source(root, ds, fold):
        winner = dict(allocation_method='weighted_global', importance_method='lightgbm_gain',
                      internal_evaluator='match', rep_count=None)
        model = dict(top_budgets=[fold + 2], score=.2,
                     budgets={str(fold + 2): dict(winners=[winner])})
        return dict(models={'model': model}, source_sha256=f'fold{fold}')

    monkeypatch.setattr(augmentation, '_source', source)

    def select(*args, fold_i, train_idx, **kw):
        assert kw['original_only'] is True
        np.testing.assert_array_equal(train_idx, folds[fold_i][0])
        bp = c21.Blueprint(reps=['view', 'another'], allocation_method='weighted_global',
                           importance_method='lightgbm_gain', budget=2 + fold_i,
                           metric='rmse', lower_is_better=True, augmentation_strategy='none',
                           rep_scores={'view': .2, 'another': .3})
        originals.append(bp)
        return {'model': {'hybrids': [dict(blueprint=bp, aug_condition='none',
                                           score_mean=.2, label=f'winner{fold_i}')]}}

    def build(tr, va, y, bp, **kw):
        if len(tr) > 1 and hybrid == 'pruned_winner':
            assert kw['precomputed_alloc_scores'] == originals[0].rep_scores
        if bp.augmentation_strategy != 'none':
            assert {c21.NOISE_DONOR, c21.ECHO_DONOR}.issubset(kw['augmentations_train'])
        return tr['view'], va['view'], {'view': {'n_features': 5}}

    monkeypatch.setattr(_shared, 'fold_standard_selection', select)
    monkeypatch.setattr(c21, 'build_fold_hybrid', build)
    result = c21.run(data, {'n_splits': 2}, None, task, **augmentation.arguments(task))
    assert len(originals) == (2 if hybrid == 'pruned_winner' else 0)
    assert all(bp.augmentation_strategy == 'none' for bp in originals)
    assert len(result['rep_results']) == (11 if engineered else 5)
    assert len(result['hybrid_results']) == (3 if engineered else 1) * (1 if hybrid == 'pruned_winner' else 2)
    if not engineered:
        assert {r['condition'] for r in result['rep_results']} == {
            'A_baseline', 'C_topreps_n2', 'R_rand_n2'}
        assert result['h1_skipped_reason'] == augmentation.NO_ENGINEERED

    def check(value):
        paper2._check_c21(value, task, options, 2, ['model'])
        augmentation.check_sources(value, task, 'example/complexity')

    check(result)
    for change in (dict(aug_heldout_score=.124),
                   dict(n_base_kept=3, n_base_removed=2, final_dim=3),
                   dict(n_added=1), dict(n_added=False), dict(n_base_displaced=1)):
        broken = copy.deepcopy(result)
        broken['rep_results'][-1]['per_fold'][0].update(change)
        with pytest.raises(ValueError, match='c21'):
            check(broken)
    altered = copy.deepcopy(result)
    altered['aug_reps'] = [] if engineered else ['phantom']
    with pytest.raises(ValueError, match='Incomplete c21'):
        check(altered)
    for group in ('rep_results', 'hybrid_results'):
        shortened = copy.deepcopy(result)
        shortened[group].pop()
        with pytest.raises(ValueError, match='Missing c21'):
            check(shortened)
        duplicate = copy.deepcopy(result)
        duplicate[group].append(duplicate[group][-1])
        with pytest.raises(ValueError, match='repeated'):
            check(duplicate)
    if hybrid == 'pruned_winner':
        changed = copy.deepcopy(result)
        changed['hybrid_results'][0]['per_fold'][0]['source_sha256'] = 'old'
        with pytest.raises(ValueError, match='Changed C21 search'):
            check(changed)
        if not engineered:
            return
        result['hybrid_results'][-1]['per_fold'][1]['winner'] = 'different'
        with pytest.raises(ValueError, match='Different original'):
            check(result)
