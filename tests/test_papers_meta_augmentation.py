"""Synthetic training scores and predictions. No model fitting."""
from copy import deepcopy
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import _shared
from experiments.noise import noise_helpers
from experiments.papers import additional_search, main_augmentation, paper2, selected_features
from experiments.papers import meta_learner_own_hybrids as meta
from experiments.papers import meta_learner_summary as summary
from experiments.papers.training_views import TrainingView


def test_candidates_compare_original_capped_and_uncapped_on_training_samples(tmp_path, monkeypatch):
    settings = dict(experiments_search='pruned', n_outer_folds=5,
                    searches={'pruned': {'augmentation': ['capped', 'uncapped']}},
                    paper2={'meta_learners': ['ridge_a1']},
                    meta_learner=dict(paper2.meta_decisions(), datasets=['logd']))
    monkeypatch.setattr(main_augmentation, 'donors', lambda task: ('extra',))
    env = {}
    selected_features.configure(env, settings, 'logd', 'paper2', 'meta_f0')
    assert selected_features.VARIABLE in env
    monkeypatch.setenv(selected_features.VARIABLE, env[selected_features.VARIABLE])
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_META_LEARNERS', '["ridge_a1"]')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    monkeypatch.setenv(additional_search.EXTRA, json.dumps(dict(datasets=['logd'], records={'logd': 'id'})))
    monkeypatch.delenv(additional_search.REDUCED, raising=False)
    candidates = settings['meta_learner']['candidate_models'] + settings['meta_learner']['net_sizes']
    methods = selected_features.conditions('logd')
    assert methods == ('none', 'capped', 'uncapped')
    y = np.arange(500.)
    x = y.reshape(-1, 1)
    table = SimpleNamespace(view=lambda tr: x, vocabulary=lambda tr: tr.tolist())
    view = TrainingView('graph_kernel', table, 'synthetic', x.shape)
    data = dict(dataset_name='logd', labels=y, groups=y.astype(int), task_type='regression',
                reps={'a': x, 'graph_kernel': view}, augmentations={'extra': x + 1})
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda ds: (data, list(data['reps'])))
    monkeypatch.setattr(_shared, 'get_model_factories',
                        lambda models, **kw: {m: object for m in models})
    calls, rebuilt = [], []

    def search(reps, labels, groups, **kwargs):
        tr = kwargs['train_idx']
        assert len(tr) == 400 and np.array_equal(reps['graph_kernel'].train, tr)
        assert kwargs['require_complete_search']
        if 'fixed_grid' in kwargs:
            assert os.environ[additional_search.REDUCED] == os.environ[additional_search.EXTRA]
            assert os.environ['KIRBY_SEARCH_PRUNING'] == 'none'
            which = [kwargs['only_augmentation']]
            calls.append(kwargs['cache_namespace'])
        else:
            assert additional_search.REDUCED not in os.environ
            assert 'cache_namespace' not in kwargs
            calls.append('main')
            which = methods
        return {m: SimpleNamespace(method=m, lower_is_better=True) for m in which}

    def select(search, model, **kwargs):
        i = candidates.index(model)
        method = search.method
        score = i + (0 if method == methods[i % 3] else 100)
        bp = SimpleNamespace(augmentation_strategy=method, budget=1)
        choice = dict(score_mean=score, label=model, budget=1, blueprint=bp)
        if model == 'dnn':
            choice['full_search'] = method == methods[i % 3]
            if not choice['full_search']:
                # Non-winning tied configurations precede the full one alphabetically.
                bp.budget = 10
                choice.update(score_mean=i, label='a', budget=10)
        return dict(selected=[choice])

    def build(train, test, labels, bp, **kwargs):
        assert np.array_equal(train['a'].ravel(), labels)
        method = bp.augmentation_strategy
        rebuilt.append(method)
        if method == 'none':
            assert 'augmentations_train' not in kwargs
            return train['a'], test['a'], {'a': {'selected_indices': [0]}}
        a, b = kwargs['augmentations_train']['extra'], kwargs['augmentations_val']['extra']
        assert np.array_equal(a, train['a'] + 1) and np.array_equal(b, test['a'] + 1)
        info = dict(augmentation_info=dict(extra=dict(selected_indices=[0])))
        if method == 'capped':
            return a, b, info
        return np.hstack([train['a'], a]), np.hstack([test['a'], b]), dict(info, a=dict(selected_indices=[0]))

    monkeypatch.setattr(_shared, 'search_on_fold', search)
    monkeypatch.setattr(_shared, 'top_hybrids', select)
    monkeypatch.setattr(_shared, 'top_base_reps',
                        lambda s, *a, **k: dict(selected=[dict(rep='a', score=1.)]) if s.method == 'none' else {})
    monkeypatch.setattr(_shared, 'build_fold_hybrid', build)
    monkeypatch.setattr(meta, 'fit_predict_fixed', lambda a, b, test, *args, **kw: test[:, 0])
    monkeypatch.setattr(meta, 'score_meta_learners', lambda *a, **k: {
        m: dict(train_rows_cv_score=.5, heldout_score=.4) for m in ('equal_weights', 'ridge_a1')})
    meta.run(SimpleNamespace(dataset='logd', fold=0, n_folds=5, min_rows=500, inner_folds=5,
                             candidates=candidates, output=tmp_path))
    assert calls[0] == 'main' and len(calls) == len(set(calls)) == 1 + 7 * 3
    assert rebuilt == ['none', 'capped', 'uncapped', 'none', 'capped']
    result = json.loads((tmp_path / 'logd__meta_f0.json').read_text())
    paper2.validate(result, 'logd', 'meta_f0', settings)
    assert result['models']['lightgbm']['n_features'] == 2
    dnn = result['candidate_searches']['dnn']
    assert dnn['conditions'][dnn['aug_condition']]['full_search'] is True
    for path in [('input_fingerprint', selected_features.FIELD), ('training_views', 'graph_kernel'),
                 ('candidate_searches', 'dnn_wide', 'conditions', 'uncapped'),
                 ('models', 'lightgbm', 'augmentation_widths'), ('models', 'dnn', 'aug_condition')]:
        bad = deepcopy(result)
        item = bad
        for key in path[:-1]:
            item = item[key]
        del item[path[-1]]
        with pytest.raises(ValueError):
            paper2.validate(bad, 'logd', 'meta_f0', settings)
    result['candidate_searches']['rf']['conditions']['uncapped']['score'] = -10
    with pytest.raises(ValueError, match='best training hybrid'):
        paper2.validate(result, 'logd', 'meta_f0', settings)


def test_condition_selection_higher_is_better_and_ties():
    scores = dict(none=dict(label='a', score=.4, budget=1),
                  uncapped=dict(label='b/uncapped', score=.9, budget=1),
                  capped=dict(label='b/capped', score=.9, budget=1))
    assert summary.best_condition(scores, list(scores), False) == 'capped'
    scores['uncapped']['score'] = float('nan')
    with pytest.raises(ValueError):
        summary.best_condition(scores, list(scores), False)


def test_reject_invalid_saved_predictions(tmp_path):
    path = tmp_path / 'prediction.npz'
    for pred in [np.zeros(1), np.array([1., np.nan])]:
        np.savez(path, pred=pred, seconds=1.)
        with pytest.raises(ValueError, match='invalid predictions'):
            meta.cached_predict(path, lambda: np.ones(2), expected_shape=(2,))


def test_hours_include_all_required_conditions(monkeypatch):
    monkeypatch.setattr(main_augmentation, 'donors', lambda task: ('extra',))
    settings = dict(experiments_search='pruned', n_outer_folds=5,
                    searches={'pruned': {'augmentation': ['capped', 'uncapped']}})
    units = {main_augmentation.key(f, m): dict(status='ok', seconds=720 * i)
             for f in range(5) for i, m in enumerate(('none', 'capped', 'uncapped'), start=1)}
    assert summary._search_hours(settings, 'logd', units) == dict(
        search_hours=6., search_hours_none=1., search_hours_capped=2., search_hours_uncapped=3.)
    units['search_f1__uncapped']['status'] = 'running'
    hours = summary._search_hours(settings, 'logd', units)
    assert hours['search_hours'] == hours['search_hours_uncapped'] == 'not measured'
    assert hours['search_hours_capped'] == 2.


@pytest.mark.parametrize('lower', [True, False])
def test_meta_uses_full_when_another_budget_ties_the_full_score(lower):
    scores = dict(none=dict(label='a', score=.4, budget=25, full_search=False),
                  capped=dict(label='b/capped', score=.4, budget=100, full_search=True))
    assert summary.best_condition(scores, list(scores), lower) == 'capped'
    scores['none']['score'] = .39 if lower else .41
    assert summary.best_condition(scores, list(scores), lower) == 'none'
    scores['none']['full_search'] = 'False'
    with pytest.raises(ValueError):
        summary.best_condition(scores, list(scores), lower)
