"""Checks for separate prediction tasks in the Papers ledger. No fits."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'src'))
from experiments.papers import paper2 as P2, plan, meta_learner_summary


def training_details(widths, fold):
    from experiments.papers.training_views import RULES
    names = RULES.keys() & widths.keys()
    if not names:
        return {}
    return dict(training_views={v: dict(rule=RULES[v], features_sha256=f'{fold:064x}',
                                        values_sha256=f'{fold + 1:064x}') for v in names},
                training_view_widths={v: widths[v] for v in names})


def c02(ds, sizes=None, widths=None):
    from experiments import dataset_policy  # noqa: F401
    from experiments._shared import FULL_BUDGETS
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.complexity.c02_complexity_grid import RESULT_FORMAT, _configuration_means
    from experiments.decided_grid import decided_models
    from kirby.find_best_hybrid import nested_cv_cache_namespace
    from kirby.registry import require
    models, info = decided_models(ds), require(ds)
    views = sorted(DATASET_REPS['herg_ki' if ds == 'herg_ic50' else ds]['general'])
    sizes = sizes or [10] * 5
    widths = widths or {view: 1024 for view in views}
    budgets = list(FULL_BUDGETS)

    def item(score):
        extra = {}
        if ds in P2.TZ:
            extra['by_mutation_count'] = {
                '1': dict(n_samples=8, heldout_score=score),
                '2': dict(n_samples=2, heldout_score=None, reason='metric undefined')}
        if ds in P2.CHEMBL:
            extra['mae'] = score / 2
        return dict(heldout_score=score, train_score=score, **extra)

    extra = (dict(fitted_models=models, model_training_size=sum(sizes) - min(sizes))
             if ds == 'herg_ic50' else {})
    if info.task_type == 'classification':
        extra['input_fingerprint'] = {'feature_importance_task': 'classification'}
        if info.metric == 'auc':
            extra['input_fingerprint']['auroc_predictions'] = 'binary_probabilities_v1'
    folds = []
    for k, size in enumerate(sizes):
        n = sum(sizes) - size
        folds.append(dict(
            **training_details(widths, k),
            fold=k, n_val=size, n_train=n, selection_scope='fold_train_rows',
            cache_namespace=nested_cv_cache_namespace(k, 5, 42), search_failed_models=[],
            configs=[dict(model=m, budget=b, score_mean=.8, n_features=min(b, sum(widths.values())),
                          allocation='performance_weighted', importance='lightgbm_gain',
                          internal_evaluator='match', rep_count=None, rep_subset='all', step_size=None)
                     for m in models for b in budgets],
            standard_selection={
                m: dict(base=[dict(item(1.0), slot=f'base{i}', rep=v, n_features=widths[v])
                              for i, v in enumerate(views[:2], 1)],
                        hybrids=[dict(item(.8), slot='hybrid1', budget=25, aug_condition='none',
                                      allocation_method='performance_weighted', importance_method='lightgbm_gain',
                                      internal_evaluator='match', rep_count=None, step_size=None,
                                      n_features_built=25)],
                        hybrids_skipped_identical_features=['same selected features'])
                for m in models},
            best_by_model={m: dict(model=m, budget=25, score_mean=.8, n_features=min(25, sum(widths.values())),
                                   allocation='performance_weighted', importance='lightgbm_gain',
                                   internal_evaluator='match', rep_count=None, rep_subset='all', step_size=None)
                           for m in models},
            heatmap={m: {str(b): dict(score=.8, n_features=min(b, sum(widths.values()))) for b in budgets}
                     for m in models},
            pca={str(b): {m: dict(heldout_score=.9, n_components=min(n - 1, b, sum(widths.values())))
                          for m in models} for b in budgets}))
    return dict(dataset=ds, models=models, models_dropped=[], metric_name=info.metric, **extra,
                result_format=RESULT_FORMAT, selection_scope='fold_train_rows',
                n_outer_folds=5, n_outer_folds_asked=5, n_outer_folds_scored=5,
                lower_is_better=info.lower_is_better, budgets=budgets, result_status='ok',
                rep_dims=widths, pca_representations=views, configs=_configuration_means(folds),
                pca_baseline_fold_scores={str(b): {m: [.9] * 5 for m in models} for b in budgets},
                pca_baseline_widths={
                    str(b): {m: [f['pca'][str(b)][m]['n_components'] for f in folds] for m in models}
                    for b in budgets},
                pca_baselines={str(b): {m: .9 for m in models} for b in budgets}, per_fold=folds)


def meta_result(ds, candidates):
    chosen = candidates[:5]
    models = {m: dict(heldout_score=1.0 + i) for i, m in enumerate(chosen)}
    ridge = dict(train_rows_cv_score=.5, heldout_score=.8)
    mean = dict(train_rows_cv_score=.6, heldout_score=.7)
    return dict(dataset=ds, fold=0, result_status='ok', n_outer_folds=5, n_rows=800,
                metric='rmse', lower_is_better=True, inner_folds=5, min_rows=500,
                top_n_models=5, candidates=candidates,
                top_models=chosen, models=models, learners_requested=['ridge_a1'],
                candidate_searches={m: dict(score=.5 + i, recipe=m, base_rep='view',
                                            base_score=len(candidates) - i)
                                    for i, m in enumerate(candidates)},
                meta_learners=dict(ridge_a1=ridge, equal_weights=mean),
                comparison=dict(meta_learner_that_counts=dict(name='ridge_a1', **ridge),
                                best_model_hybrid=dict(model=chosen[0], **models[chosen[0]]),
                                plain_average_of_5=mean,
                                best_model_base_pair=dict(model=candidates[-1],
                                                          representation='view', train_folds_score=1,
                                                          heldout_score=1.1)))


def test_c02_metrics():
    labels, predictions = np.array([0, 0, 1, 0]), np.array([0, 1, 1, 1])
    metric = lambda y, pred: np.mean(y == pred)
    for name in P2.CHEMBL:
        assert P2.task_metrics(name, labels, predictions, metric, None)['mae'] == .5
    for name in P2.TZ:
        numbers = P2.task_metrics(name, labels, predictions, metric, np.array([1, 2, 1, 2]))
        assert numbers['by_mutation_count']['1']['heldout_score'] == 1
        assert numbers['by_mutation_count']['2']['heldout_score'] == 0
    assert P2.task_metrics('logd', labels, predictions, metric, None) == {}


def test_mismatched_task_and_fold():
    data = c02('qm9_mu')
    P2.validate(data, 'qm9_mu', 'c02', {})
    with pytest.raises(ValueError):
        P2.validate(data, 'qm9_alpha', 'c02', {})
    data['per_fold'][4]['fold'] = 2
    with pytest.raises(ValueError):
        P2.validate(data, 'qm9_mu', 'c02', {})


def test_meta_needs_all_candidates_and_five_models():
    from experiments.papers.ledger import default_settings
    cfg = default_settings('unused', None)
    cfg['paper2']['meta_learners'] = ['ridge_a1']
    models = cfg['meta_learner']['candidate_models'] + cfg['meta_learner']['net_sizes']
    data = meta_result('logd', models)
    P2.validate(data, 'logd', 'meta_f0', cfg)
    with pytest.raises(ValueError):
        P2.validate(data, 'logd', 'meta_f1', cfg)
    with pytest.raises(ValueError):
        P2.validate(dict(data, top_models=models[:4]), 'logd', 'meta_f0', cfg)
    with pytest.raises(ValueError):
        P2.validate(dict(data, candidate_searches={}), 'logd', 'meta_f0', cfg)


def test_held_comparisons():
    row = {'dataset': 'flab_binding_koenig'}
    stage = {'units': {'c02': {'status': 'failed'}}}
    for key in (P2.SCAFFOLD, P2.CENSUS, 'c21'):
        assert P2.hold({}, row, stage, key)
    stage['units']['c02']['status'] = 'ok'
    assert P2.hold({}, row, stage, P2.SCAFFOLD) is None
    ds = 'flab_binding_adams'
    assert P2.hold({'meta_learner': {'datasets': [ds]}}, {'dataset': ds}, stage, 'meta_f1')


def test_per_task_scripts():
    remedy = {'herg_ki', 'caco2', 'logd'}
    names = [ds for ds in plan.PAPER2_DATASETS if P2.REMEDY in P2.scripts_for(ds, 'molecular')]
    assert set(names) == remedy
    for ds in names:
        assert 'partner features' in P2.hold({}, {'dataset': ds}, {}, P2.REMEDY)
        with pytest.raises(ValueError, match='partner features'):
            P2.command('python', Path('comparison'), ds, P2.REMEDY, {}, {})
        with pytest.raises(ValueError, match='partner features'):
            P2.validate({}, ds, P2.REMEDY, {})
    folders = set()
    for ds in names:
        cmd, env, folder = P2.command('python', Path('comparison'), ds, P2.REMEDY, {}, {}, verify_only=True)
        assert cmd[cmd.index('--datasets') + 1] == env['KIRBY_PAPER2_TASK'] == ds
        assert plan.result_file('comparison', 'paper2', ds, P2.REMEDY).parent == folder
        folders.add(folder)
    assert len(folders) == 3


def test_c02_hours(tmp_path):
    (tmp_path / 'RUN_SETTINGS.json').write_text(json.dumps(
        dict(n_outer_folds=5, experiments_search='pruned')))
    steps = [dict(name='paper2', units={'c02': dict(status='ok', seconds=1800)}),
             dict(name='search_pruned', units={f'f{k}': dict(status='ok', seconds=720)
                                              for k in range(5)})]
    (tmp_path / 'ledger.json').write_text(json.dumps(dict(rows={'logd': dict(stages=steps)})))
    path = tmp_path / 'complexity' / 'c02_complexity_matching_grid'
    path.mkdir(parents=True)
    (path / 'logd.json').write_text(json.dumps(c02('logd')))
    items = meta_learner_summary.c02_table(tmp_path)
    assert {r['model'] for r in items} == {'dnn', 'svm'}
    item = items[0]
    assert item['c02_hours'] == 0.5 and item['search_hours'] == 1
    assert item['hybrid'] == [.8] * 5


def test_comparison_restart_rejects_empty_folds_even_with_completion_marker():
    settings = {'paper2': {'partner_features': {'logd': 'selected'}}}
    rows = [dict(dataset='logd', arm=name, fold=k)
            for name in ('C1', 'C2') for k in range(5)]
    doc = dict(prediction_task='logd', per_dataset=[dict(dataset='logd')], per_fold=rows)
    with pytest.raises(ValueError):
        P2.validate(doc, 'logd', P2.REMEDY, settings)
    doc['result_status'] = 'ok'
    with pytest.raises(ValueError):
        P2.validate(doc, 'logd', P2.REMEDY, settings)
    rows[-1]['fold'] = 1
    with pytest.raises(ValueError):
        P2.validate(doc, 'logd', P2.REMEDY, settings)


def test_classification_excluded_from_c04(monkeypatch):
    monkeypatch.setattr(plan, 'dataset_info', lambda ds: ('molecular', 'classification', None))
    monkeypatch.setattr(plan, '_suite_filter', lambda category, ds, exps: list(exps))
    planned = dict(plan.paper_units(2, 'herg', n_folds=5))
    assert 'c04' not in planned and 'c02' in planned
    assert P2.hold({}, dict(dataset='herg', task_type='classification'), {}, 'c04')


def test_explicit_method_settings():
    ds = 'logd'
    settings = dict(meta_learner=dict(datasets=[ds]), paper2=P2.defaults())
    assert P2.hold(settings, dict(dataset=ds), {}, 'meta_f0')
    settings['paper2']['meta_learners'] = ['ridge_a1']
    assert P2.hold(settings, dict(dataset=ds), {}, 'meta_f0') is None
    env = {}
    P2.command('python', Path('results'), ds, 'meta_f0', settings, env)
    assert json.loads(env['KIRBY_PAPER2_META_LEARNERS']) == ['ridge_a1']
