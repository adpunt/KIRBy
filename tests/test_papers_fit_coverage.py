"""hERG IC50 Paper 2 checkpoints with synthetic folds and no model fitting."""
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint
from experiments.papers import fit_coverage, paper2


TASK = 'herg_ic50'
MODELS = ['svm', 'dnn']


@pytest.fixture(autouse=True)
def _views(monkeypatch):
    from experiments.complexity.complexity_helpers import DATASET_REPS

    monkeypatch.setitem(DATASET_REPS, 'herg_ki', dict(general=['left', 'right'], augmentation=[]))


RUNNERS = {
    'c02': 'c02_complexity_grid',
    'c09': 'c09_formal_analysis',
    'c18': 'c18_diversity_vs_depth',
    'c22': 'c22_explainability',
}
CHECKS = ('c01', 'c02', 'c08', 'c09', 'c17', 'c18', 'c19', 'c22')


def _record(key, n_train=9606, budget=250):
    # A single distinct hybrid is valid. The first model must still have a score.
    fold = dict(fold=0, n_train=n_train)
    if key == 'c02':
        fold['search_failed_models'] = []
        fold['standard_selection'] = {
            m: dict(base=[dict(heldout_score=0.7)],
                    hybrids=[dict(budget=budget, heldout_score=0.6)]) for m in MODELS}
        fold['pca'] = {budget: {m: dict(heldout_score=0.8) for m in MODELS}}
    elif key == 'c09':
        # c06 supplied the validation gaps. c09 records only the chosen features.
        fold['base'] = {m: [dict(training_rows_score=0.5, n_features=16)] for m in MODELS}
        fold['by_budget'] = [dict(budget=budget, models={
            m: dict(hybrids=[dict(training_rows_score=0.4, n_features=budget)]) for m in MODELS})]
    elif key == 'c18':
        fold['models'] = {
            m: dict(base=[dict(heldout_score=0.7)], per_budget={
                budget: dict(arms=dict(natural=dict(heldout_score=0.6),
                                       uniform_every_rep=dict(heldout_score=0.8)))})
            for m in MODELS}
    else:
        fold['models'] = {
            m: dict(base=[dict(heldout_score=0.7)],
                    hybrids=[dict(heldout_score=0.6, perm_drop_by_rep={'x': -0.01},
                                  perm_share_by_rep={'x': None})])
            for m in MODELS}
    return fold


def _remove_svm(key, fold):
    if key == 'c02':
        fold['standard_selection']['svm']['base'][0].update(
            heldout_score=None, error='no model factory for svm')
        for fits in fold['pca'].values():
            del fits['svm']
    elif key == 'c09':
        del fold['base']['svm']
        for budget in fold['by_budget']:
            del budget['models']['svm']
    elif key == 'c18':
        model = fold['models']['svm']
        model['base'][0].update(heldout_score=None, error='no model factory for svm')
        for budget in model['per_budget'].values():
            budget.update(arms={}, error='no model factory for svm at this size')
    else:
        del fold['models']['svm']
    return fold


def _without_checkpoint(key, model):
    if key == 'c17':
        return dict(base=[dict(rep='left', training_rows_score=0.72)],
                    budgets={'250': dict(hybrids=[
                        dict(arm='hybrid', heldout_score=0.65),
                        dict(arm='hybrid__general2', error=f'the per-fold search gave {model} '
                             '1 hybrid(s) with distinct features at budget 250')])})
    raise AssertionError(key)


def _summary(key):
    data = dict(dataset=TASK, prediction_task=TASK, result_status='ok',
                metric_name='rmse', lower_is_better=True)
    sizes = [9606, 9606, 9606, 9607, 9607]
    if key == 'c01':
        from test_papers_view_results import single_views
        return single_views(TASK, [12008 - size for size in sizes])
    if key == 'c02':
        from test_paper2_vector import c02
        return c02(TASK, [12008 - size for size in sizes])
    if key == 'c09':
        from test_papers_formal_results import formal_summary
        return formal_summary()
    if key == 'c18':
        from test_papers_diversity_results import diversity_summary
        return diversity_summary()
    if key == 'c22':
        from test_papers_permutation_results import permutation_summary
        return permutation_summary()
    if key in ('c08', 'c19'):
        from test_papers_conformal_results import _result as conformal
        from test_papers_training_weights_results import _result as training
        with pytest.MonkeyPatch.context() as synthetic:
            return (conformal if key == 'c08' else training)(synthetic, TASK)
    data.update(models=list(MODELS), per_fold=[])
    if key in RUNNERS:
        data.update(fitted_models=list(MODELS), model_training_size=max(sizes))
    if key == 'c17':
        data['budgets'] = [250]
    for k, n in enumerate(sizes):
        if key in RUNNERS:
            rec = _record(key, n)
        else:
            rec = dict(n_train=n, models={m: _without_checkpoint(key, m) for m in MODELS})
        data['per_fold'].append(dict(rec, fold=k))
    return json.loads(json.dumps(data))


def _validate(data, key):
    paper2.validate(data, TASK, key, {'n_outer_folds': 5})


@pytest.mark.parametrize('key,task,reason', [
    ('c08', 'chembl_qsar_fxa', 'mismatched models'),
    ('c08', 'chembl_qsar_mpro', 'mismatched models'),
    ('c19', 'tz_her2_multiclass', 'sample weights'),
])
def test_undecided_comparisons_cannot_be_claimed_executed_or_reused(tmp_path, key, task, reason):
    row = {'dataset': task}
    assert reason in paper2.hold({}, row, {}, key)
    assert not paper2.hold({}, row, {}, 'c01')
    assert not paper2.hold({}, {'dataset': 'chembl_qsar_d2'}, {}, key)
    assert not paper2.hold({}, {'dataset': 'tz_her2_binary'}, {}, key)
    with pytest.raises(ValueError, match=reason):
        paper2.command('python', tmp_path, task, key, {}, {})
    with pytest.raises(ValueError, match=reason):
        paper2.validate(dict(dataset=task, skipped=True), task, key, {})


def test_c19_only_empty_strict_selection_can_lack_a_score():
    result = _summary('c19')
    fit = result['per_fold'][0]['models']['svm']['slots']['hybrid']['conditions']['importance_pruned']
    assert fit['n_above_median'] == 0 and fit['heldout'] is None
    _validate(result, 'c19')
    fit['n_above_median'] = 1
    with pytest.raises(ValueError):
        _validate(result, 'c19')


def test_c01_ledger_reads_ic50_without_worker_alias(monkeypatch):
    from experiments.complexity.complexity_helpers import DATASET_REPS

    monkeypatch.delenv('KIRBY_PAPER2_TASK', raising=False)
    monkeypatch.delitem(DATASET_REPS, TASK, raising=False)
    data = _summary('c01')
    _validate(data, 'c01')
    assert TASK not in DATASET_REPS
    data.update(dataset='herg_ki', prediction_task='herg_ki')
    with pytest.raises(ValueError, match='Expected prediction task herg_ic50'):
        _validate(data, 'c01')


@pytest.mark.parametrize('key', ['c01', 'c02', 'c09', 'c18'])
def test_missing_for_both_models(key):
    data = _summary(key)
    _validate(data, key)
    if key == 'c01':
        data['_meta']['representations'].remove('right')
        del data['right']
    else:
        data['budgets'].pop()
    with pytest.raises(ValueError):
        _validate(data, key)


@pytest.mark.parametrize('key', CHECKS)
def test_paper2_checks_every_herg_ic50_model_under_each_fold(key):
    data = _summary(key)
    _validate(data, key)
    if key == 'c01':
        del data['right']['baselines']['svm']
    elif key in RUNNERS:
        _remove_svm(key, data['per_fold'][-1])
    else:
        data['per_fold'][-1]['models']['svm'] = None
    with pytest.raises(ValueError):
        _validate(data, key)

    data = _summary(key)
    if key == 'c01':
        data['_meta'].update(models_fitted=['dnn'], models_skipped=['svm'])
    else:
        data.update(models=['dnn'])
    with pytest.raises(ValueError):
        _validate(data, key)


@pytest.mark.parametrize('key', CHECKS)
def test_paper2_rejects_unusable_counts_or_false_skip(key):
    data = _summary(key)
    if key == 'c01':
        data['left']['baselines']['svm']['per_fold'][0]['n_train'] = 12008
    else:
        data['per_fold'][0]['n_train'] = 12008
        if key in RUNNERS:
            data['model_training_size'] = 12008
    with pytest.raises(ValueError):
        _validate(data, key)
    data = _summary(key)
    data.update(result_status='skipped', skipped=True)
    with pytest.raises(ValueError):
        _validate(data, key)


@pytest.mark.parametrize('key', RUNNERS)
def test_paper2_verifies_training_maximum_and_fitted_model_marker(key):
    for bad in (dict(model_training_size=9606), dict(fitted_models=['dnn'])):
        data = _summary(key)
        data.update(bad)
        with pytest.raises(ValueError):
            _validate(data, key)


def test_paper2_distinguishes_absent_second_c17_hybrid_from_failure():
    data = _summary('c17')
    pair = data['per_fold'][-1]['models']['svm']['budgets']['250']['hybrids']
    _validate(data, 'c17')
    pair[1] = dict(arm='hybrid__general2', heldout_score=0.53)
    _validate(data, 'c17')
    pair[1] = dict(arm='hybrid__general2', error='fit failed')
    with pytest.raises(ValueError):
        _validate(data, 'c17')
    pair.pop()
    with pytest.raises(ValueError):
        _validate(data, 'c17')


def test_paper2_checks_actual_heldout_scores_and_mismatched_model():
    data = _summary('c01')
    data['right']['baselines']['svm']['per_fold'][2]['held_out_score'] = float('nan')
    with pytest.raises(ValueError):
        _validate(data, 'c01')
    data = _summary('c08')
    conditions = data['per_fold'][2]['models']['svm']['hybrids'][0]['conditions']
    conditions['mismatched']['fitted_model'] = 'svm'
    with pytest.raises(ValueError):
        _validate(data, 'c08')
    conditions['mismatched']['fitted_model'] = 'dnn'
    conditions['underfit']['skipped_reason'] = 'fit failed'
    with pytest.raises(ValueError):
        _validate(data, 'c08')
    data = _summary('c19')
    conditions = data['per_fold'][2]['models']['svm']['slots']['base2']['conditions']
    conditions['sample_weighted'] = dict(sample_weight_rejected=True, heldout=None)
    with pytest.raises(ValueError):
        _validate(data, 'c19')


def test_only_papers_ic50_changes_checkpoint_identity(monkeypatch):
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    assert fit_coverage.checkpoint_fields(TASK, MODELS, {'dnn': object}, 12008) == {}
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    assert fit_coverage.checkpoint_fields('herg_ki', MODELS, {'dnn': object}, 12008) == {}
    with pytest.raises(ValueError, match='svm'):
        fit_coverage.checkpoint_fields(TASK, MODELS, {'dnn': object}, 10001)


@pytest.mark.parametrize('key', RUNNERS)
def test_final_fold_checks(key):
    parsed = json.loads(json.dumps(_record(key)))
    fit_coverage.validate_fold(key, parsed, MODELS)
    with pytest.raises(ValueError):
        fit_coverage.validate_fold(key, _remove_svm(key, parsed), MODELS)
    bad = _record(key)
    if key == 'c02':
        bad['pca'][250]['svm']['heldout_score'] = float('nan')
    elif key == 'c09':
        del bad['by_budget'][0]['models']['svm']
    elif key == 'c18':
        bad['models']['svm']['per_budget'][250]['arms'] = {}
    else:
        bad['models']['svm']['hybrids'][0]['perm_drop_by_rep'] = {}
    with pytest.raises(ValueError):
        fit_coverage.validate_fold(key, bad, MODELS)


def test_c18_no_natural_hybrid_can_still_have_scores():
    fold = _record('c18')
    budget = fold['models']['svm']['per_budget'][250]
    del budget['arms']['natural']
    budget['arms']['uniform_all'] = dict(heldout_score=None, not_run='no matching hybrid')
    budget.update(hybrid_shortfall='0 distinct hybrids', importance_method_source='fallback')
    fit_coverage.validate_fold('c18', fold, MODELS)
    budget['arms']['uniform_every_rep']['heldout_score'] = None
    with pytest.raises(ValueError):
        fit_coverage.validate_fold('c18', fold, MODELS)


@pytest.mark.parametrize('key', RUNNERS)
def test_runner_replaces_incomplete_fold_and_reuses_completed_fit(monkeypatch, tmp_path, key):
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.decided_grid import decided_search

    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', TASK)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.delenv('KIRBY_FORCE_RERUN', raising=False)
    monkeypatch.setitem(DATASET_REPS, TASK, dict(general=['view'], augmentation=[]))
    runner = import_module('experiments.complexity.' + RUNNERS[key])
    rows = np.arange(12008)
    folds = [(np.setdiff1d(rows, val), val) for val in np.array_split(rows, 5)]
    data = dict(reps={'view': rows[:, None]}, groups=rows, labels=rows.astype(float),
                task_type='regression', dataset_name=TASK)
    if key in ('c02', 'c09', 'c22'):
        data['reps'] = {'left': rows[:, None], 'right': rows[:, None]}
        monkeypatch.setitem(DATASET_REPS, TASK, dict(general=['left', 'right'], augmentation=[]))
    config = dict(n_splits=5, budgets=decided_search(TASK)['budgets'], models=MODELS)
    upstream = {}
    if key == 'c09':
        from experiments import _shared
        from test_paper2_vector import c02

        source = c02(TASK, [len(val) for _, val in folds], {'left': 1, 'right': 1})
        source['input_fingerprint'] = _shared.input_fingerprint(data, config)
        monkeypatch.setattr(runner, 'load_experiment_results',
                            lambda path, *_: source if path == 'c02' else dict(families={}))
        upstream.update(c02_results_dir='c02', c06_results_dir='c06')
    monkeypatch.setattr(runner, 'nested_cv_outer_folds', lambda *a: folds)
    calls = []
    damaged = False

    class NextFold(Exception):
        pass

    def fake_fold(k, tr, va, **kwargs):
        calls.append(k)
        if k:
            raise NextFold
        assert set(kwargs['factories']) == set(MODELS)
        budgets = kwargs.get('budgets', [250])
        if key == 'c02':
            from test_papers_view_results import grid_record
            record = grid_record(TASK, [len(val) for _, val in folds], {'left': 1, 'right': 1}, k)
            return _remove_svm(key, record) if damaged else record
        if key == 'c22':
            from test_papers_permutation_results import permutation_record
            record = permutation_record(len(tr), widths={'left': 1, 'right': 1})
            return _remove_svm(key, record) if damaged else record
        if key == 'c09':
            from test_papers_formal_results import formal_record as make_record
        elif key == 'c18':
            from test_papers_diversity_results import diversity_record as make_record
        else:
            return _remove_svm(key, _record(key, len(tr))) if damaged else _record(key, len(tr))
        record = make_record(len(tr), budgets[0])
        for budget in budgets[1:]:
            more = make_record(len(tr), budget)
            if key == 'c09':
                record['by_budget'].extend(more['by_budget'])
            elif key == 'c18':
                for model in MODELS:
                    record['models'][model]['per_budget'].update(more['models'][model]['per_budget'])
        return _remove_svm(key, record) if damaged else record

    monkeypatch.setattr(runner, '_run_fold', fake_fold)

    def attempt(expected, stop=NextFold):
        calls.clear()
        with pytest.raises(stop):
            runner.run(data, config, str(tmp_path), TASK, **upstream)
        assert calls == expected

    attempt([0, 1])
    path = Path(_checkpoint.experiment_sidecar(str(tmp_path), runner.EXPERIMENT_DIR, TASK))
    first, entry = (json.loads(line) for line in path.read_text().splitlines())
    assert first['identity']['model_training_size'] == 9607
    assert first['identity']['fitted_models'] == MODELS
    assert entry['payload']['n_train'] == 9606
    attempt([1])

    # An old fold can have the correct task, fold index and requested model list.
    prior = _checkpoint.Checkpoint(path, first['identity'])
    assert prior.put(_remove_svm(key, prior.get(fold=0)), fold=0)
    prior_bytes = path.read_bytes()
    damaged = True
    attempt([0], ValueError)
    assert path.read_bytes() == prior_bytes
    damaged = False
    attempt([0, 1])
    attempt([1])

    prior = _checkpoint.Checkpoint(path, first['identity'])
    assert prior.put(dict(prior.get(fold=0), n_train=9607), fold=0)
    attempt([0, 1])
    attempt([1])
