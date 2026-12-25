"""Synthetic c09 training and held-out scores. No model fitting or search."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint, _shared, dataset_policy  # noqa: F401
from experiments.complexity import c09_formal_analysis as c09
from experiments.complexity.complexity_helpers import DATASET_REPS
from experiments.decided_grid import decided_models
from experiments.papers import formal_results
from kirby.registry import require


VIEWS = ('left', 'right')
TASK = 'herg_ic50'


@pytest.fixture(autouse=True)
def _views(monkeypatch):
    for ds in ('herg_ki', 'tz_her2_binary', 'logd'):
        monkeypatch.setitem(DATASET_REPS, ds, dict(general=list(VIEWS), augmentation=[]))


def formal_record(n_train=9606, budget=250, *, ds=TASK, index=0, n_samples=12008):
    """One c09 budget for the shared fit-coverage and recovery tests."""
    info = require(ds)
    models = decided_models(ds)
    lower = info.lower_is_better
    train, held = (0.25, 0.5) if lower else (0.75, 0.5)
    scores = dict(train_score=train, val_score=held, gap=0.25, bias_proxy=0.25,
                  training_rows_score=0.375, mi_xy=0.0, mi_xx_full=0.25,
                  effective_rank=1.0, n_features=1)
    base, fits = {}, {}
    for model in models:
        base[model] = [dict(scores, slot=f'base{i}', rep=name)
                       for i, name in enumerate(VIEWS, 1)]
        hybrids = [dict(scores, budget=budget, slot=f'hybrid{i}', label=f'{budget}/{i}',
                        allocation_method='fixed', importance_method='lightgbm_gain',
                        internal_evaluator='rf', aug_condition='none', rep_count=2,
                        features_by_rep={name: 1}) for i, name in enumerate(VIEWS, 1)]
        fits[model] = dict(hybrids=hybrids, hybrids_skipped_identical_features=[])
    block = dict(budget=budget, models=fits, pca_rank_centred=1.5,
                 random_rank=1.0, pca_random_width=2, random_error=None, pca_error=None)
    return dict(fold=index, n_train=n_train, n_val=n_samples - n_train, base=base,
                selection_scope='fold_train_rows', search_failures=[], shortfall=[],
                by_budget=[block], metric=info.metric, lower_is_better=lower)


def _fold(ds, k, n_train, total):
    records = [formal_record(n_train, b, ds=ds, index=k, n_samples=total)
               for b in _shared.FULL_BUDGETS]
    return dict(records[0], by_budget=[r['by_budget'][0] for r in records])


def _c02(ds):
    return dict(configs=[dict(model=m, budget=b, fold_scores=[0.25], score_mean=0.25)
                         for m in decided_models(ds) for b in _shared.FULL_BUDGETS])


def formal_summary(ds=TASK, *, one_hybrid=False):
    info = require(ds)
    models = decided_models(ds)
    budgets = list(_shared.FULL_BUDGETS)
    records = [_fold(ds, k, n, 12008) for k, n in enumerate([9606, 9606, 9606, 9607, 9607])]
    if one_hybrid:
        last = records[-1]
        group = last['by_budget'][-1]['models'][models[0]]
        group['hybrids_skipped_identical_features'].append(group['hybrids'].pop()['label'])
        last['shortfall'].append(dict(dataset=ds, model=models[0], fold=4,
                                      budget=budgets[-1], n_hybrids=1))
    _, reason = c09._bias_variance_from_c06(dict(families={}), info.lower_is_better)
    result = dict(
        dataset=ds, prediction_task=ds, result_status='ok', result_format=c09.RESULT_FORMAT,
        n_outer_folds=5, n_outer_folds_asked=5, n_outer_folds_scored=5, per_fold=records,
        metric_name=info.metric, lower_is_better=info.lower_is_better,
        selection_scope='fold_train_rows', models=models, models_dropped=[], budgets=budgets,
        fitted_models=models, model_training_size=9607, search_failures=[],
        full_concatenation=list(VIEWS), _rep_dims=dict(per_rep=dict(left=1, right=1),
                                                       total_dim=2, n_reps=2),
        shortfall=[s for f in records for s in f['shortfall']],
        upstream=dict(c02=dict(found=True), c06=dict(found=True)),
        anova=c09._run_anova_decomposition(_c02(ds)),
        bias_variance_c06_unusable_reason=reason,
        information=c09._summarise_information(records, budgets, 5, models),
        effective_rank=c09._summarise_effective_rank(records, budgets, 5, models),
        bias_variance=c09._summarise_bias_variance(records, budgets, 5, info.metric, info.lower_is_better))
    return json.loads(json.dumps(_shared.convert_numpy(result)))


@pytest.mark.parametrize('ds', [TASK, 'tz_her2_binary'])
def test_actual_widths_distinct_hybrids_and_metric_direction(monkeypatch, ds):
    data = formal_summary(ds, one_hybrid=True)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'decided')
    monkeypatch.setenv('KIRBY_SEARCH_BUDGETS', '10')
    formal_results.validate(data, ds, 5)
    data['per_fold'][-1]['shortfall'].clear()
    with pytest.raises(ValueError, match='shortfall'):
        formal_results.validate(data, ds, 5)


@pytest.mark.parametrize('field,value', [
    ('train_score', None), ('val_score', float('nan')), ('gap', 0.0), ('bias_proxy', False),
    ('fit_error', 'fit failed'), ('training_rows_score', None), ('mi_xy', None),
    ('mi_xx_full', float('inf')), ('effective_rank', None), ('error', 'build failed'),
    ('information_errors', ['MI failed']), ('effective_rank_error', 'rank failed'),
    ('n_features', 2), ('features_by_rep', {'left': 0}), ('budget', 11),
])
def test_each_selected_hybrid_needs_every_measurement(field, value):
    data = formal_summary()
    row = data['per_fold'][2]['by_budget'][0]['models']['svm']['hybrids'][1]
    row[field] = value
    with pytest.raises(ValueError, match='fold 2'):
        formal_results.validate(data, TASK, 5)


@pytest.mark.parametrize('damage', [
    lambda d: d['budgets'].pop(),
    lambda d: d['per_fold'][0]['by_budget'].pop(),
    lambda d: d['per_fold'][0]['by_budget'][1].update(budget=10),
    lambda d: d['per_fold'][1]['by_budget'][2]['models'].pop('svm'),
    lambda d: d['per_fold'][1]['base']['svm'][1].pop('val_score'),
    lambda d: d['per_fold'][1]['base']['dnn'].pop(),
    lambda d: d['per_fold'][1].update(fold=0),
    lambda d: d['per_fold'][1].update(n_val=0),
    lambda d: d['per_fold'][2]['by_budget'][2].update(random_error='failed'),
    lambda d: d['per_fold'][2]['by_budget'][2].update(pca_rank_centred=None),
    lambda d: d['per_fold'][2]['by_budget'][2].update(pca_random_width=1),
    lambda d: d['upstream']['c02'].update(found=False),
    lambda d: d['upstream']['c06'].update(found=False),
    lambda d: d['anova'].update(error='no_data'),
    lambda d: d['information']['by_model']['svm']['mi_xy'].pop(),
    lambda d: d['effective_rank']['random_rank'].pop(),
    lambda d: d['bias_variance'].update(val_score_is_held_out=False),
    lambda d: d['bias_variance']['models']['svm']['10'].update(val_score=0.25),
])
def test_incomplete_folds_and_inconsistent_summaries(damage):
    data = formal_summary()
    damage(data)
    with pytest.raises(ValueError, match='c09'):
        formal_results.validate(data, TASK, 5)


def test_missing_fit_cannot_be_replaced_by_c06_training_means():
    data = formal_summary()
    cell = dict(train_score_by_fold=[dict(fold=0, score=0.25)],
                held_out_score_by_fold=[dict(fold=0, score=0.5)])
    families = {'SVM': dict(heatmap={'variant': {'10': cell}})}
    assert not c09._bias_variance_from_c06(dict(families=families), True)[0]
    row = data['per_fold'][0]['base']['svm'][0]
    for field in ('train_score', 'val_score', 'gap', 'bias_proxy'):
        del row[field]
    with pytest.raises(ValueError, match='base1'):
        formal_results.validate(data, TASK, 5)


def test_runner_repeats_only_incomplete_fold_and_rejects_new_failure(monkeypatch, tmp_path):
    from test_paper2_vector import c02

    ds = 'logd'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', ds)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.delenv('KIRBY_FORCE_RERUN', raising=False)
    rows = np.arange(60)
    folds = [(np.setdiff1d(rows, val), val) for val in np.array_split(rows, 5)]
    data = dict(dataset_name=ds, labels=rows, groups=rows, task_type='regression',
                reps={name: rows[:, None] for name in VIEWS})
    config = dict(n_splits=5, budgets=list(_shared.FULL_BUDGETS))
    calls = []
    failed = False

    def run_fold(k, tr, va, **kwargs):
        calls.append(k)
        record = _fold(ds, k, len(tr), len(rows))
        if failed:
            record['by_budget'][0]['pca_error'] = 'failed'
        return record

    def run():
        return c09.run(data, config, str(tmp_path), ds, c02_results_dir='c02', c06_results_dir='c06')

    monkeypatch.setattr(c09, '_run_fold', run_fold)
    monkeypatch.setattr(c09, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(c09, 'get_model_factories', lambda names, **kw: dict.fromkeys(names, object))
    source = c02(ds, [12] * 5, dict(left=1, right=1))
    source['input_fingerprint'] = _shared.input_fingerprint(data, config)
    monkeypatch.setattr(c09, 'load_experiment_results', lambda directory, *a:
                        source if directory == 'c02' else dict(families={}))
    configs = source.pop('configs')
    with pytest.raises(ValueError, match='c02'):
        run()
    assert calls == []
    source['configs'] = configs
    run()
    assert calls == list(range(5))
    path = Path(_checkpoint.experiment_sidecar(str(tmp_path), c09.EXPERIMENT_DIR, ds))
    saved = _checkpoint.Checkpoint(path, json.loads(path.read_text().splitlines()[0])['identity'])
    damaged = saved.get(fold=3)
    model = decided_models(ds)[0]
    damaged['by_budget'][1]['models'][model]['hybrids'][0].pop('val_score')
    assert saved.put(damaged, fold=3)
    before = path.read_bytes()
    calls.clear()
    failed = True
    with pytest.raises(ValueError, match='fold 3'):
        run()
    assert calls == [3] and path.read_bytes() == before
    failed = False
    calls.clear()
    result = run()
    assert calls == [3]
    calls.clear()
    assert run()['per_fold'] == result['per_fold']
    assert calls == []


@pytest.mark.parametrize("augmented,full", [(True, False), (False, True), (True, True)])
def test_c09_rechecks_the_same_c02_search_outside_the_worker(tmp_path, monkeypatch, augmented, full):
    from experiments.complexity import c02_complexity_grid as grid
    from experiments.papers import full_winners, main_augmentation, paper2, selected_features
    from test_paper2_vector import c02

    # No inherited worker request is available to the ledger or a later audit.
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    monkeypatch.setattr(full_winners, 'identity', lambda settings, ds: 'a' * 64)
    monkeypatch.setattr(main_augmentation, 'donors', lambda task: ('added',))
    search = {main_augmentation.FIELD: ['capped', 'uncapped']} if augmented else {}
    settings = dict(n_outer_folds=5, experiments_search='pruned',
                    searches={'pruned': search}, use_full_winners=full)
    source = c02(TASK, [2402, 2402, 2402, 2401, 2401], dict(left=1, right=1))
    if augmented:
        for fold in source['per_fold']:
            fold['configs'] = [dict(c, aug_condition=method, score_mean=score)
                               for method, score in [('none', .8), ('capped', .9), ('uncapped', .9)]
                               for c in fold['configs']]
            for model in source['models']:
                for entry in fold['heatmap'][model].values():
                    entry.update(aug_condition='none', tied_conditions=['none'])
                fold['best_by_model'][model]['aug_condition'] = 'none'
                fold['standard_selection'][model]['hybrids'][0].update(
                    n_features_built=2, features_by_rep=dict(left=1, right=1))
        source['configs'] = grid._configuration_means(source['per_fold'])
    result = formal_summary()
    result['anova'] = c09._run_anova_decomposition(source, metric_name='rmse')
    for data, key in [(source, 'c02'), (result, 'c09')]:
        data['input_fingerprint'] = dict(n_samples=12008, labels_hash=32, groups_hash=44,
                                          **selected_features.expected(settings, TASK, 'paper2', key))
    paper2.validate(source, TASK, 'c02', settings)
    folder = tmp_path / 'c02_complexity_matching_grid'
    folder.mkdir()
    path = folder / (TASK + '.json')
    path.write_text(json.dumps(source))
    paper2.validate(result, TASK, 'c09', settings, complexity_dir=tmp_path)
    source['input_fingerprint'].pop(full_winners.FIELD if full else selected_features.FIELD)
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match='c02 used different'):
        paper2.validate(result, TASK, 'c09', settings, complexity_dir=tmp_path)


def test_saved_comparison_requires_matching_c02_scores_and_input(tmp_path):
    from experiments.papers import paper2
    from test_paper2_vector import c02

    source = c02(TASK, [2402, 2402, 2402, 2401, 2401], dict(left=1, right=1))
    result = formal_summary()
    result['anova'] = c09._run_anova_decomposition(source, metric_name='rmse')
    for data in (source, result):
        data['input_fingerprint'] = dict(n_samples=12008, labels_hash=32, groups_hash=44)
    folder = tmp_path / 'c02_complexity_matching_grid'
    folder.mkdir()
    path = folder / (TASK + '.json')

    def verify():
        paper2.validate(result, TASK, 'c09', {}, complexity_dir=tmp_path)

    with pytest.raises(ValueError, match='c02 source'):
        verify()
    path.write_text(json.dumps(source))
    verify()
    source['input_fingerprint']['groups_hash'] = 55
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match='c02 inputs'):
        verify()
    source['input_fingerprint']['groups_hash'] = 44
    for fold in source['per_fold']:
        for row in fold['configs']:
            row['score_mean'] = .6
        for model, entries in fold['heatmap'].items():
            for entry in entries.values():
                entry['score'] = .6
            fold['standard_selection'][model]['hybrids'][0]['train_score'] = .6
            fold['best_by_model'][model]['score_mean'] = .6
    for row in source['configs']:
        row.update(fold_scores=[.6] * 5, score_mean=.6, score_std=0.)
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match='changed c02 variance shares'):
        verify()
