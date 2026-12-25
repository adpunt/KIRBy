"""Synthetic C17 rankings and predictions. No estimators are trained."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _shared
from experiments.complexity import c17_information_theoretic_decomposition as c17, complexity_helpers
from experiments.papers import feature_selection_results as coverage
from kirby.find_best_hybrid import _DEFAULT_STEP_SIZE, nested_cv_cache_namespace


TASK = 'herg_ic50'
MODELS = ['svm', 'dnn']
LIMITS = (200, 2000, 2000)
VARIABLES = ('KIRBY_C17_MRMR_MAX_BUDGET', 'KIRBY_C17_MRMR_PREFILTER',
             'KIRBY_C17_MRMR_MAX_SAMPLES')


def _inputs(data):
    data['reduced_search_id'] = 'verified'
    data['input_fingerprint'] = dict(
        reps=sorted([name, width] for name, width in data['_rep_dims']['per_rep'].items()),
        n_samples=data['n_samples'], n_splits=5, reduced_search_ids={TASK: 'verified'})
    return data


def _measurement(width, score):
    return dict(mi=0.25, mi_density=0.25 / width, n_features=width,
                effective_rank=1.5, heldout_score=score)


def _hybrid(index, budget, score):
    evaluator, view = [('rf', 'left'), ('dnn', 'right')][index]
    step = _DEFAULT_STEP_SIZE
    label = f'power_2/lightgbm_gain/{budget}/{evaluator}/{step}/None/all/False'
    return dict(arm=c17._C17_HYBRID_ARMS[index], allocation_method='power_2',
                importance_method='lightgbm_gain', budget=budget, internal_evaluator=evaluator,
                step_size=step, rep_count=None, tune=False, label=label, aug_condition='none',
                training_rows_score=0.55 + index / 10,
                features_by_rep={view: 2}, feature_signature=[[view, [0, 1]]],
                **_measurement(2, score))


def feature_selection_summary(*, shortfall=False):
    """Five IC50 folds for the shared model coverage tests, with synthetic views."""
    cap, prefilter, samples = LIMITS
    widths = {'left': 1000, 'right': 1000}
    total_dim = sum(widths.values())
    budgets = [b for b in _shared.FULL_BUDGETS if b < total_dim]
    served = [b for b in budgets if b <= cap]
    strategies = [*c17._C17_HYBRID_ARMS, *c17._C17_METHODS]
    cells = {b: {m: {s: [] for s in strategies} for m in MODELS} for b in budgets}
    folds = []
    for i, train in enumerate([9606, 9606, 9606, 9607, 9607]):
        record = dict(fold=i, n_train=train, n_val=12008 - train,
                      cache_namespace=nested_cv_cache_namespace(i, 5, c17.SEED),
                      selection_scope='fold_train_rows', metric='rmse', lower_is_better=True,
                      mrmr_n_samples=samples, mrmr_ranking=list(range(max(served))),
                      models={}, methods_unavailable={}, search_failures=[])
        for model in MODELS:
            base = [dict(rep=r, training_rows_score=0.67) for r in widths]
            group = record['models'][model] = dict(base=base, budgets={})
            for b in budgets:
                pair = [_hybrid(0, b, 0.63), _hybrid(1, b, 0.72)]
                skipped = []
                if shortfall and (i, model, b) == (4, 'svm', 250):
                    skipped.append(pair[1]['label'])
                    pair[1] = dict(arm='hybrid__general2', error=(
                        'the per-fold search gave svm 1 hybrid(s) with distinct features at budget 250'))
                methods = {s: _measurement(b, 0.74) for s in c17._C17_METHODS}
                if b > cap:
                    methods.pop('mrmr')
                    reason = 'RuntimeError: ' + c17._mrmr_shortfall(max(served), b, cap)
                    record['methods_unavailable'][str(b)] = {'mrmr': reason}
                group['budgets'][str(b)] = dict(hybrids=pair, methods=methods,
                                                hybrids_skipped_identical_features=skipped)
        folds.append(record)
        rows = coverage.validate_fold(record, i, MODELS, budgets, widths, 'rmse', True, cap, samples)
        for b in budgets:
            for model in MODELS:
                for name, row in rows[b][model].items():
                    cells[b][model][name].append(row)
    per_budget, summary = c17._summarise(cells, budgets, MODELS, strategies, 'rmse', 5)
    skipped = [dict(budget=2000, reason=(
        'at or above the total width of 2000 features: every method would keep every feature'))]
    data = dict(dataset=TASK, prediction_task=TASK, task_type='regression', metric='rmse',
                metric_name='rmse', lower_is_better=True, result_status='ok', has_computed_results=True,
                result_identity=c17.RESULT_IDENTITY, n_samples=12008, n_folds=5, n_folds_requested=5,
                outer_split=dict(splitter='nested_cv_outer_folds', seed=c17.SEED),
                selection_scope='fold_train_rows', measured_on='held-out rows',
                models=MODELS, models_decided=MODELS, models_skipped_size_guard=[],
                total_dim=total_dim, representations=list(widths), representations_outside_general=[],
                _rep_dims=dict(per_rep=widths, total_dim=total_dim, n_reps=2),
                budgets_decided=_shared.FULL_BUDGETS, budgets=budgets, budgets_not_run=skipped,
                budget_unit='features', strategies=strategies, hybrid_arms=list(c17._C17_HYBRID_ARMS),
                mrmr_max_budget=cap, mrmr_prefilter=prefilter, mrmr_max_rows=samples,
                mrmr_budgets_served=served, per_fold=folds, per_budget=per_budget, summary=summary)
    return json.loads(json.dumps(_inputs(data)))


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, 'herg_ki', {'general': ['left', 'right']})
    monkeypatch.delitem(complexity_helpers.DATASET_REPS, TASK, raising=False)
    return feature_selection_summary(shortfall=True)


def test_only_the_unavailable_second_hybrid_and_above_cap_mrmr_are_absent(report):
    coverage.validate(report, TASK, 5, *LIMITS)
    scores = report['per_budget']['250']['svm']
    assert scores['hybrid__general2']['folds'] == [0, 1, 2, 3]
    assert scores['mrmr']['folds'] == []
    assert all(scores[key]['n_folds_used'] == 5 for key in ('hybrid', 'random', 'rfe', 'pca'))
    for limits in [(199, 2000, 2000), (200, 500, 2000), (200, 2000, 1999), (None, 2000, 2000)]:
        with pytest.raises(ValueError, match='mRMR limits'):
            coverage.validate(report, TASK, 5, *limits)


@pytest.mark.parametrize('problem', [
    'prefilter', 'ranking', 'duplicate', 'index', 'samples', 'cap', 'method', 'failed_fit',
    'score', 'width', 'mi', 'rank', 'failed_search', 'signature', 'duplicate_hybrid', 'zero_view_duplicate', 'hybrid',
    'wrong_budget', 'false_skip', 'shortfall', 'bad_omission', 'model', 'fold', 'budget', 'view',
    'summary', 'reported_score', 'reported_folds', 'undefined', 'missing_method',
])
def test_stale_or_partial_results_rejected(report, problem):
    fold = report['per_fold'][-1]
    records = fold['models']['svm']['budgets']
    pair = records['100']['hybrids']
    methods = records['100']['methods']
    if problem == 'prefilter':
        del report['mrmr_prefilter']
    elif problem == 'ranking':
        fold['mrmr_ranking'].pop()
    elif problem == 'duplicate':
        fold['mrmr_ranking'][1] = 0
    elif problem == 'index':
        fold['mrmr_ranking'][0] = 2000
    elif problem == 'samples':
        fold['mrmr_n_samples'] = 2001
    elif problem == 'cap':
        report['mrmr_budgets_served'].pop()
    elif problem == 'method':
        del methods['mrmr']
    elif problem == 'failed_fit':
        methods['pca']['error'] = 'fit failed'
    elif problem == 'score':
        methods['random']['heldout_score'] = float('inf')
    elif problem == 'width':
        methods['mrmr'].update(_measurement(99, 0.74))
    elif problem == 'mi':
        methods['rfe']['mi'] = float('nan')
    elif problem == 'rank':
        methods['rfe']['effective_rank'] = None
    elif problem == 'failed_search':
        fold['search_failures'].append({'error': 'configuration failed'})
    elif problem == 'signature':
        pair[1]['signature_error'] = 'comparison failed'
    elif problem in ('duplicate_hybrid', 'zero_view_duplicate'):
        pair[1].update(feature_signature=pair[0]['feature_signature'],
                       features_by_rep=pair[0]['features_by_rep'])
        if problem == 'zero_view_duplicate':
            pair[1].update(feature_signature=[*pair[0]['feature_signature'], ['right', []]],
                           features_by_rep=dict(pair[0]['features_by_rep'], right=0))
    elif problem == 'hybrid':
        del pair[0]['heldout_score']
    elif problem == 'wrong_budget':
        pair[0]['budget'] = 250
    elif problem == 'false_skip':
        report.update(skipped=True, result_status='skipped')
    elif problem == 'shortfall':
        records['250']['hybrids'][1]['error'] = 'fit failed'
    elif problem == 'bad_omission':
        fold['methods_unavailable']['100'] = dict(mrmr='ranking failed')
    elif problem == 'model':
        del fold['models']['svm']
    elif problem == 'fold':
        fold['fold'] = 3
    elif problem == 'budget':
        for block in fold['models'].values():
            block['budgets'].pop('100')
    elif problem == 'view':
        report['representations'].pop()
    elif problem == 'summary':
        report['summary']['heldout_score_per_budget']['100']['svm']['random'] = 0.0
    elif problem == 'reported_score':
        report['per_budget']['100']['svm']['rfe']['fold_scores'][3] = 0.5
    elif problem == 'reported_folds':
        report['per_budget']['100']['dnn']['pca']['folds'].pop()
    elif problem == 'undefined':
        report['per_budget']['250']['dnn']['mrmr']['downstream_score'] = 0.0
    elif problem == 'missing_method':
        del report['per_budget']['100']['dnn']['mrmr']
    with pytest.raises(ValueError, match='c17'):
        coverage.validate(report, TASK, 5, *LIMITS)


@pytest.mark.parametrize('stage,fail_at,prefilter', [
    ('prefilter', 1, 3), ('relevance', 1, None), ('initial redundancy', 5, 3),
    ('next redundancy', 7, 3),
])
def test_failed_information_estimates_are_not_zeros(monkeypatch, stage, fail_at, prefilter):
    calls = []

    def fail(*a, **kw):
        calls.append(1)
        if len(calls) == fail_at:
            raise ArithmeticError(stage)
        return 0.0

    monkeypatch.setattr(c17, 'estimate_mutual_information_knn', fail)
    x = np.ones((20, 4))
    y = np.arange(len(x))
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    with pytest.raises(ArithmeticError, match=stage):
        c17._greedy_mrmr(x, y, 2, max_features=prefilter)
    # Preserve the original standalone fallback for the same failure.
    calls.clear()
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert len(c17._greedy_mrmr(x, y, 2, max_features=prefilter)) == 2


def test_explicit_ranking_sample_limit_can_exceed_the_standalone_default(monkeypatch):
    seen = set()
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')

    def estimate(x, y, **kw):
        seen.add((len(x), len(y)))
        return 0.0

    monkeypatch.setattr(c17, 'estimate_mutual_information_knn', estimate)
    c17._greedy_mrmr(np.ones((2010, 2)), np.arange(2010), 1, max_rows=2001)
    assert seen == {(2001, 2001)}
    monkeypatch.setattr(c17, 'estimate_mutual_information_knn', lambda *a, **kw: float('nan'))
    with pytest.raises(ValueError, match='non-finite'):
        c17._greedy_mrmr(np.ones((2010, 2)), np.arange(2010), 1, max_rows=2001)


def _writer(monkeypatch, tmp_path, issue=None):
    """Mock search scores and estimators, retaining real selection and output layout."""
    for name in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_AUG', 'KIRBY_FORCE_RERUN',
                 'KIRBY_PAPERS_EXTRA_SEARCH', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', TASK)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    for name, limit in zip(VARIABLES, LIMITS):
        monkeypatch.setenv(name, str(limit))
    views = ['left', 'right']
    for name in ('herg_ki', TASK):
        monkeypatch.setitem(complexity_helpers.DATASET_REPS, name, dict(general=views, augmentation=[]))
    ids = np.arange(30)
    folds = [(np.setdiff1d(ids, val), val) for val in np.array_split(ids, 5)]
    reps = {name: np.tile(ids[:, None], (1, 65)) for name in views}
    data = dict(dataset_name=TASK, task_type='regression', reps=reps, labels=ids, groups=ids)
    monkeypatch.setattr(c17, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(c17, 'get_domain_metric', lambda data: ('rmse', None, True))

    def searches(*a, **kw):
        assert kw['require_complete_search'] is True
        if issue == 'search':
            raise ValueError('synthetic failed search')
        results = []
        for model in MODELS:
            for b in _shared.FULL_BUDGETS:
                for i in range(2):
                    row = _hybrid(i, b, 0.0)
                    bp = SimpleNamespace(budget=b, rep_count=None, view=views[i])
                    results.append(dict(model=model, score_mean=row['training_rows_score'],
                                        budget=b, blueprint=bp, step_size=row['step_size'],
                                        internal_evaluator=row['internal_evaluator'],
                                        importance_method=row['importance_method'],
                                        allocation_method=row['allocation_method'], tune=False))
        return {'none': SimpleNamespace(dataset_name=TASK, metric_name='rmse',
                                        lower_is_better=True, all_results=results,
                                        baselines={r: dict.fromkeys(MODELS, 0.6) for r in views})}

    def build(train, val, y, bp, **kw):
        probe = len(val[bp.view]) == 1
        if issue == 'signature' and probe:
            raise ValueError('synthetic failed signature')
        name = 'left' if issue == 'identical' else bp.view
        if issue == 'changed' and not probe:
            name = 'right'
        info = {name: {'selected_indices': np.arange(2)}}
        return train[name][:, :2], val[name][:, :2], info

    def ranking(x, y, budget, **kw):
        assert kw['max_rows'] == LIMITS[2] and len(x) == len(y) == 24
        if issue == 'ranking':
            return list(range(budget - 1))
        return list(range(budget))

    def score(x, *a, **kw):
        if issue == 'hybrid' and x.shape[1] == 2:
            raise ValueError('synthetic failed hybrid')
        if issue == 'method' and x.shape[1] != 2:
            raise ValueError('synthetic failed method')
        return float('nan') if issue == 'nonfinite' else 0.6

    monkeypatch.setattr(_shared, 'fold_searches', searches)
    for module in (c17, _shared):
        monkeypatch.setattr(module, 'get_model_factories',
                            lambda models, *a, **kw: dict.fromkeys(models, SimpleNamespace))
        monkeypatch.setattr(module, 'build_fold_hybrid', build)
        monkeypatch.setattr(module, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    monkeypatch.setattr(c17, '_hybrid_fold_importance', lambda *a, **kw: None)
    monkeypatch.setattr(c17, '_greedy_mrmr', ranking)
    monkeypatch.setattr(c17, '_rfe_select', lambda x, y, b, task: list(range(b)))
    monkeypatch.setattr(c17, 'PCA', lambda n_components, **kw: SimpleNamespace(
        fit=lambda x: SimpleNamespace(transform=lambda a: a[:, :n_components])))
    monkeypatch.setattr(c17, '_model_score', score)
    monkeypatch.setattr(c17, 'estimate_mutual_information_knn', lambda *a, **kw: 0.0)
    monkeypatch.setattr(c17, 'compute_effective_rank', lambda *a: 1.5)

    def write():
        result = c17.run(data, dict(n_splits=5), str(tmp_path), TASK)
        result.update(dataset=TASK, prediction_task=TASK, result_status='ok', metric_name='rmse',
                      _rep_dims=complexity_helpers.rep_dim_summary(reps))
        return json.loads(json.dumps(_shared.convert_numpy(_inputs(result))))

    return write


@pytest.mark.parametrize('issue', [None, 'identical'])
def test_writer_and_reader_agree_on_pca_width_and_distinct_hybrids(monkeypatch, tmp_path, issue):
    data = _writer(monkeypatch, tmp_path, issue)()
    coverage.validate(data, TASK, 5, *LIMITS)
    cell = data['per_budget']['100']['svm']
    assert cell['pca']['width_built_per_fold'] == [23] * 5
    assert cell['mrmr']['width_built_per_fold'] == [100] * 5
    assert cell['hybrid__general2']['n_folds_used'] == (0 if issue else 5)


@pytest.mark.parametrize('issue', [
    'ranking', 'search', 'signature', 'changed', 'hybrid', 'method', 'nonfinite',
])
def test_papers_writer_stops_before_reporting_failed_comparisons(monkeypatch, tmp_path, issue):
    write = _writer(monkeypatch, tmp_path, issue)
    with pytest.raises(ValueError, match='c17|synthetic failed'):
        write()


@pytest.mark.parametrize('name', VARIABLES)
def test_worker_cannot_inherit_a_standalone_default(monkeypatch, tmp_path, name):
    write = _writer(monkeypatch, tmp_path)
    monkeypatch.delenv(name)
    with pytest.raises(ValueError, match=name):
        write()


def test_no_eligible_mrmr_budget_preserves_every_other_method(monkeypatch, tmp_path):
    write = _writer(monkeypatch, tmp_path)
    monkeypatch.setenv(VARIABLES[0], '1')
    monkeypatch.setattr(c17, '_greedy_mrmr', lambda *a, **kw: pytest.fail('unexpected ranking'))
    data = write()
    coverage.validate(data, TASK, 5, 1, *LIMITS[1:])
    assert all(fold['mrmr_n_samples'] == 0 for fold in data['per_fold'])
    for budget in data['per_budget'].values():
        for scores in budget.values():
            assert scores['mrmr']['n_folds_used'] == 0
            assert all(row['n_folds_used'] == 5 for name, row in scores.items() if name != 'mrmr')
