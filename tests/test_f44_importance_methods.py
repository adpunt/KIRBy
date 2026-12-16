"""f44 framework checks. All samples, feature scores and predictions are synthetic."""
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.base import BaseEstimator

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests'), str(ROOT / 'tests/experiments')]
from experiments.framework import f44_importance_methods as exp
from kirby import hybrid
from kirby.models import ts_defaults

fbh = import_module('kirby.find_best_hybrid')


def synthetic_settings(series=True):
    dataset = 'lsst' if series else 'corporate_bonds'
    model = 'fcn' if series else 'lstm'
    template = exp.template(dataset)
    return dict(template, views=['toy'], models=[model], internal_evaluators=[model],
                importance_epochs=dict.fromkeys(template['importance_epochs'], 11),
                network_timeout_seconds=2700,
                budgets=[2, 3], allocation_methods=['power_2'], rep_counts=[None],
                n_folds=5, epochs=17, tune=False, adaptive_pruning=False, seed=7, loader_kwargs={})


def test_settings_have_no_model_choices():
    settings = synthetic_settings()
    assert exp.template(settings['dataset'])['models'] is None
    assert exp.template(settings['dataset'])['internal_evaluators'] is None
    assert exp.check(settings)['methods'] == exp.f44_feature_scores.candidates('per_series')
    for key in settings:
        incomplete = settings.copy()
        del incomplete[key]
        with pytest.raises(ValueError):
            exp.check(incomplete)
    for change in (dict(methods=['one']), dict(input_kind='per_time_step'), dict(epochs=None),
                   dict(importance_epochs={}), dict(network_timeout_seconds=False),
                   dict(tune=True), dict(models=['lstm']), dict(allocation_methods=['wglobal_power2']),
                   dict(views=['toy', 'toy']), dict(n_outer_folds=1), dict(budgets=[0]), dict(seed=True)):
        with pytest.raises(ValueError):
            exp.check(dict(settings, **change))


def test_every_registered_task_has_matching_metric_direction():
    from experiments.dataset_policy import ST_DATASET_NAMES
    from kirby.registry import require
    for dataset in ST_DATASET_NAMES:
        template = exp.template(dataset)
        info = require(dataset)
        assert exp._metric_direction(info) == info.lower_is_better
        assert template['input_kind'] == info.input_kind
        assert template['importance_epochs'] and not any(template['importance_epochs'].values())
        assert template['models'] is None


def test_one_view_budget_warning_counts_every_budget():
    settings = exp.check(synthetic_settings())
    plan = exp._coverage(settings, {'toy': np.empty((5, 6, 2))}, [5] * 5)
    assert plan['budgets_covering_every_input_feature'] == [2, 3]
    assert plan['hybrid_scores'] == 51 * 5 * 2
    assert plan['importance_calls'] == 51 * 5 * 6
    assert plan['per_fold_searches'] == 51 * 5


def test_budget_check_uses_training_features_after_missing_features_are_removed(fake):
    views, labels, groups, info = _synthetic()
    views['toy'][:, :, -1] = np.nan
    settings = exp.check(synthetic_settings())
    folds = fbh.nested_cv_outer_folds(views, labels, groups, 5, 7, 'classification',
                                      input_kind='per_series')
    checks = []
    assert exp._check_training_splits(folds, labels, groups, settings, info,
                                      views=views, checks=checks) == [5] * 5
    assert not fake
    assert len(checks) == 30
    assert all(c['features_kept'] == {'toy': 3} for c in checks)
    assert all(c['budgets_covering_every_retained_feature'] == [3] for c in checks)


def test_short_inner_training_period_stops_before_fitting():
    settings = exp.check(dict(synthetic_settings(False), dataset='lobench'))
    periods = np.repeat(np.arange(10), 10)
    labels = np.tile(np.arange(10) % 2, 10)
    info = dict(task_type='classification', label_horizon=0)
    folds = fbh.nested_cv_outer_folds({}, labels, periods, 5, 7, 'classification',
                                      input_kind='per_time_step', label_horizon=0)
    with pytest.raises(ValueError, match='outer fold 0.*period'):
        exp._check_training_splits(folds, labels, periods, settings, info)


def test_manifest_rejects_another_task_settings_and_inputs(tmp_path):
    a = dict(settings=exp.check(synthetic_settings()), inputs='fake')
    first = exp._start(tmp_path, a)
    assert exp._start(tmp_path, a) == first
    for other in (dict(a, inputs='other'), dict(a, settings=dict(a['settings'], epochs=25)),
                  dict(a, settings=dict(a['settings'], dataset='robo6'))):
        with pytest.raises(ValueError, match='new folder'):
            exp._start(tmp_path, other)
    with exp._lock(tmp_path):
        with pytest.raises(RuntimeError, match='Another process'):
            with exp._lock(tmp_path):
                pytest.fail('Two writers')


class NoFit(BaseEstimator):
    """A stand-in for every downstream model and internal evaluator."""
    def fit(self, x, y, **kwargs):
        self.classes_ = np.unique(y)
        return self

    def predict(self, x):
        return (np.asarray(x)[:, -1, 0] > 0).astype(int)


@pytest.fixture
def fake(monkeypatch):
    calls = []
    class FeatureScores:
        network_seconds = 0.
        def network_seconds_for(self, method):
            return 0.
        def __init__(self, views, labels, groups, **kw):
            assert set(kw['importance_epochs'].values()) == {11}
            assert kw['network_timeout_seconds'] == 2700
            self.views = views
            self.kw = kw
            self.groups = groups
        def score(self, method):
            calls.append((method, self.groups, self.kw))
            if 'timeout' in method:
                raise TimeoutError('test timeout')
            return {k: np.arange(1., v.shape[-1] + 1) for k, v in self.views.items()}
    monkeypatch.setattr(exp.f44_feature_scores, 'FeatureScores', FeatureScores)
    monkeypatch.setattr(ts_defaults, 'build_model', lambda *a, **kw: NoFit())
    monkeypatch.setattr(fbh, '_build_named_model', lambda *a, **kw: NoFit())
    monkeypatch.setattr(fbh, 'get_model', lambda *a, **kw: NoFit())
    monkeypatch.setattr(hybrid, 'compute_feature_importance',
                        lambda *a, **kw: pytest.fail('Unexpected importance fit'))
    monkeypatch.setenv('KIRBY_NO_COLD_SEARCH', '1')
    return calls


def _synthetic(series=True):
    n = 1200
    x = np.random.default_rng(21).normal(size=(n, 3, 4))
    groups = np.arange(n) if series else np.repeat(np.arange(n // 2), 2)
    return dict(toy=x), np.arange(n) % 2, groups, dict(
        metric='accuracy', task_type='classification', lower_is_better=False,
        label_horizon=None if series else 1)


@pytest.mark.parametrize('series', [True, False])
def test_search_and_report_share_outer_scores_and_resume(tmp_path, fake, series, monkeypatch):
    settings = synthetic_settings(series)
    if not series:
        settings['dataset'] = 'fi2010_k10'
    candidates = exp.check(settings)['methods']
    methods = [candidates[0], 'timeout', candidates[-1]]
    monkeypatch.setattr(exp.f44_feature_scores, 'candidates', lambda kind: methods)
    settings['importance_epochs'] = dict.fromkeys(exp.f44_feature_scores.networks(settings['input_kind']), 11)
    settings_file = tmp_path / 'settings.json'
    settings_file.write_text(json.dumps(settings))
    run = tmp_path / 'run'
    views, labels, groups, info = _synthetic(series)
    monkeypatch.setattr(exp, '_data', lambda _: (views, labels, groups, info))
    assert exp.main(['--settings', str(settings_file), '--check']) == 0
    assert fake == []
    command = ['--settings', str(settings_file), '--run', str(run), '--fold', '0']
    assert exp.main(command) == 1
    target = run / 'fold_0'
    outcomes = [json.loads((target / f'{name}.json').read_text()) for name in methods]
    assert [r['status'] for r in outcomes] == ['ok', 'timeout', 'ok'], [
        r.get('error') for r in outcomes]
    assert len(fake) == 13
    assert sum(m == 'timeout' for m, _, _ in fake) == 1
    assert 'importance' not in outcomes[1] and 'scores' not in outcomes[1]
    fold = fbh.nested_cv_outer_folds(views, labels, groups, 5, 7, 'classification',
                                    input_kind=settings['input_kind'],
                                    label_horizon=info['label_horizon'])[0]
    assert all(not set(g).intersection(groups[fold[1]]) for _, g, _ in fake)
    assert all(kw['label_horizon'] == info['label_horizon'] for _, _, kw in fake)
    assert exp.main(command) == 1
    assert len(fake) == 13
    summary = exp.f44_analyse.report(run)
    assert all(m['paired_folds'] == int(m['method'] != 'timeout') for m in summary['performance'])
    assert any(item['status'] == 'missing' for item in summary['issues'])
    assert any(item['status'] == 'timeout' for item in summary['issues'])
    assert not (run / 'fold_1').exists()


def test_changed_feature_order_rejected_before_scoring(fake, monkeypatch):
    views, labels, groups, info = _synthetic()
    count = iter(([0, 1], [1, 0]))
    from types import SimpleNamespace
    monkeypatch.setattr(fbh, 'fit_fold_preprocessing', lambda *a, **kw:
                        ({'toy': SimpleNamespace(kept_features_=next(count))}, 'prep'))
    with pytest.raises(ValueError, match='different features'):
        exp._importance_split(views, labels, groups, np.arange(100), synthetic_settings(), info)
    assert fake == []


def test_interruption_resumes_at_first_unfinished_split(tmp_path, fake, monkeypatch):
    settings = exp.check(synthetic_settings())
    settings['methods'] = settings['methods'][:2]
    method, other = settings['methods']
    views, labels, groups, info = _synthetic()
    manifest = dict(settings=settings, run_id='original', **info)
    parts = [np.arange(n) for n in (900, 930, 960)]
    execute = exp.f44_feature_scores.FeatureScores.score

    def interrupt(self, name):
        if len(fake) == 3:
            raise KeyboardInterrupt
        return execute(self, name)

    def measure(options):
        pending, _ = exp._resume(tmp_path, options, 0)
        return exp._measure(tmp_path, pending, views, labels, groups, parts, settings, info)

    monkeypatch.setattr(exp.f44_feature_scores.FeatureScores, 'score', interrupt)
    with pytest.raises(KeyboardInterrupt):
        measure(manifest)
    assert len(fake) == 3
    assert not list(tmp_path.glob('*.json'))
    assert len(list((tmp_path / 'feature_scores').glob('*.json'))) == 3
    with pytest.raises(ValueError, match='different training split'):
        measure(dict(manifest, run_id='unrelated'))
    assert len(fake) == 3
    part = exp._part_path(tmp_path, method, 0)
    original = part.read_bytes()
    shortened = json.loads(original)
    shortened['values']['toy'].pop()
    part.write_text(json.dumps(shortened))
    with pytest.raises(ValueError, match='changed'):
        measure(manifest)
    part.write_bytes(original)
    assert len(fake) == 3

    def timeout(self, name):
        if name == other:
            raise TimeoutError('test on second split')
        return execute(self, name)

    monkeypatch.setattr(exp.f44_feature_scores.FeatureScores, 'score', timeout)
    result = measure(manifest)
    assert list(result) == [method] and len(result[method]) == 3
    assert len(fake) == 4
    assert not any(exp._part_path(tmp_path, other, i).exists() for i in range(3))
    assert json.loads((tmp_path / f'{other}.json').read_text())['status'] == 'timeout'
    assert list(measure(manifest)) == [method] and len(fake) == 4


@pytest.mark.parametrize('series, metric', [(True, 'accuracy'), (False, 'r2_uncentred')])
def test_single_raw_view_with_both_placeholder_models(tmp_path, fake, series, metric, monkeypatch):
    """Use both model names in the search with stand-ins and synthetic sequences only."""
    from experiments import _shared
    views, labels, groups, info = _synthetic(series)
    settings = synthetic_settings(series)
    kind = settings['input_kind']
    dataset = settings['dataset']
    models = list(ts_defaults.default_models_for(kind, 'fast'))
    evaluators = list(ts_defaults.default_internal_evaluators_for(kind, 'fast'))
    assert len(models) == len(evaluators) == 2
    settings.update(views=['raw'], models=models, internal_evaluators=evaluators)
    if not series:
        from kirby.timeseries import WindowedView
        panel = np.random.default_rng(621).normal(size=(5, 218, 4)).astype(np.float32)
        groups = np.repeat(np.arange(11, 218), len(panel))
        entities = np.tile(np.arange(len(panel)), 218 - 11)
        views['toy'] = WindowedView(panel, entities, groups, 12, 'calendar_ffill_bfill',
                                    panel_id='synthetic')
        labels = panel[entities, groups, 0] * .01
    data = dict(dataset_name=dataset, input_kind=kind, labels=labels, groups=groups,
                task_type='classification' if series else 'regression', reps={'raw': views['toy']},
                label_horizon=info['label_horizon'])
    monkeypatch.setattr(_shared, 'load_data', lambda *a, **kw: data)
    names = exp.f44_feature_scores.candidates(kind)
    monkeypatch.setattr(exp.f44_feature_scores, 'candidates', lambda _: [names[0], names[-1]])
    settings['importance_epochs'] = dict.fromkeys(exp.f44_feature_scores.networks(kind), 11)
    file = tmp_path / 'settings.json'
    file.write_text(json.dumps(settings))
    root = tmp_path / 'run'
    assert exp.main(['--settings', str(file), '--check']) == 0 and fake == []
    status = exp.main(['--settings', str(file), '--run', str(root), '--fold', '0'])
    report = exp.f44_analyse.report(root)
    assert status == 0, [x for x in report['issues'] if x['fold'] == 0]
    assert report['metric'] == metric and not report['lower_is_better']
    assert {x['model'] for x in report['performance']} == set(models)
    assert all(x['paired_folds'] == 1 for x in report['performance'])
    assert len(report['agreement']) == 1
    saved = root / 'fold_0' / f'{names[0]}.json'
    result = json.loads(saved.read_text())
    result['scores'][0]['hybrid'] += .1
    saved.write_text(json.dumps(result))
    report = exp.f44_analyse.report(root)
    assert [x['status'] for x in report['issues'] if x['fold'] == 0] == ['invalid']
    with pytest.raises(ValueError, match='changed'):
        exp.main(['--settings', str(file), '--run', str(root), '--fold', '0'])
    manifest = root / 'manifest.json'
    changed = json.loads(manifest.read_text())
    changed['lower_is_better'] = True
    manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='manifest.json'):
        exp.f44_analyse.report(root)


@pytest.mark.parametrize('series, count', [(True, 51), (False, 45)])
def test_every_candidate_reaches_the_search_and_the_report(tmp_path, fake, series, count,
                                                           monkeypatch):
    """Exercise every registered name with synthetic features and stand-in models."""
    settings = synthetic_settings(series)
    views, labels, groups, info = _synthetic(series)
    if not series:
        settings['dataset'] = 'fi2010_k10'
    settings['views'].append('another')
    views['another'] = views['toy'][:, :, ::-1].copy()
    monkeypatch.setattr(exp, '_data', lambda _: (views, labels, groups, info))
    file = tmp_path / 'settings.json'
    file.write_text(json.dumps(settings))
    root = tmp_path / 'check'
    command = ['--settings', str(file), '--run', str(root), '--fold', '0']
    status = exp.main(command)
    report = exp.f44_analyse.report(root)
    assert status == 0, [item for item in report['issues'] if item['fold'] == 0][:2]
    assert len(report['timings']) == count
    assert len(fake) == count * (settings['n_folds'] + 1)
    assert len(report['performance']) == count * len(settings['budgets'])
    assert all(item['paired_folds'] == 1 for item in report['performance'])
    assert len(report['agreement']) == count * (count - 1)
    assert all(len(item['per_fold']) == 1 for item in report['agreement'])
    assert len(report['issues']) == count * 4
    assert {item['status'] for item in report['issues']} == {'missing'}
    assert exp.main(command) == 0
    assert len(fake) == count * (settings['n_folds'] + 1)
