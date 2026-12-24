"""Verify the scaffold writer and its recovery with synthetic selections only."""
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _shared, dataset_policy, decided_grid
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search, paper2, plan, scaffold_results
engine = import_module('kirby.find_best_hybrid')


TASK = 'flab_expression_koenig'
BINARY = 'flab_binding_adams'


def _writer(monkeypatch, tmp_path, task=TASK, *, single=False, entropy=False):
    """Use real fold records, final JSON and the same checkpoint key as the worker."""
    positions = 228
    if task in scaffold_results.ADAMS:
        env = {}
        paper2.command('python', tmp_path, task, paper2.SCAFFOLD,
                       {'paper2': {'adams_positions': 229}}, env)
        monkeypatch.setenv(scaffold_results.VARIABLE, env[scaffold_results.VARIABLE])
        positions = 229
    # The standalone script sets import paths and the tokenizer environment.
    with monkeypatch.context() as patch:
        patch.setattr(sys, 'path', sys.path.copy())
        patch.setenv('TOKENIZERS_PARALLELISM', 'false')
        writer = import_module('experiments.opig_scaffold_hybrid')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    monkeypatch.setattr(additional_search, 'metadata', lambda ds: {'reduced_search_id': 'synthetic'})
    models = ['rf', 'dnn']
    monkeypatch.setattr(decided_grid, 'decided_models', lambda *a: models)
    monkeypatch.setattr(plan, '_registered_models', lambda ds: tuple(models))
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, task, {'general': ['left', 'right']})
    index = np.arange(20)
    folds = [(index[index % 5 != k], index[index % 5 == k]) for k in range(5)]
    views = {'left': index[:, None], 'right': (index + 1)[:, None]}
    if entropy:
        from _papers_training_fixture import defer
        name = 'esm2_entropy_top20'
        views[name] = np.column_stack((index // 2, index))
        defer(views)
        complexity_helpers.DATASET_REPS[task]['general'].append(name)
    info = dataset_policy.DATASET_REGISTRY_DATA[task]
    data = dict(task_type=info.task_type, labels=index % 2 if task == BINARY else index,
                heavy_seqs=['A' * 114] * len(index), light_seqs=['C' * (positions - 114)] * len(index),
                edit_distances=np.zeros(len(index), dtype=int),
                groups=index, reps=views)
    monkeypatch.setattr(_shared, 'load_data', lambda *a, **kw: data)
    monkeypatch.setattr(writer, 'build_scaffold_reps', lambda *a: (
        {rep: np.tile(index[:, None], (1, width))
         for rep, width in zip(writer.SCAFFOLD_REPS, (5, 5 * positions))}, len(index)))
    monkeypatch.setattr(engine, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(engine, 'get_model', lambda *a, **kw: object())
    monkeypatch.setattr(_shared, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    called = []

    def select(reps, *a, **kwargs):
        called.append(kwargs['fold_i'])
        if entropy:
            np.testing.assert_array_equal(reps['esm2_entropy_top20'].train, kwargs['train_idx'])
        search = SimpleNamespace(baselines={rep: dict.fromkeys(models, .5) for rep in reps})
        base = dict(selected=[dict(rep=name, score=.5) for name in ('left', 'right')])
        hybrids = [dict(blueprint=SimpleNamespace(reps=[name]), budget=10, aug_condition='none',
                        score_mean=.6, label=name) for name in ('left', 'dphyschem')]
        return {m: dict(base_detail=base, search=search, hybrids=hybrids[:1] if single else hybrids,
                        hybrids_skipped_identical_features=[dict(label='same')] if single else [])
                for m in models}

    def build(train, test, y, bp, **kwargs):
        name = bp.reps[0]
        return train[name][:, :1], test[name][:, :1], {name: {'selected_indices': [0]}}

    def score(x, y, val, labels, model, kind, metric, **kw):
        if task == BINARY:
            assert metric is engine.BUILTIN_METRICS['auc'][0]
        value = metric(labels, labels.astype(float))
        return value, {'predictive': value}

    monkeypatch.setattr(_shared, 'fold_standard_selection', select)
    monkeypatch.setattr(_shared, 'build_fold_hybrid', build)
    monkeypatch.setattr(engine, '_outer_fit_score', score)
    saved = {}
    ck = SimpleNamespace(done=lambda **key: key['fold'] in saved,
                         get=lambda **key: deepcopy(saved[key['fold']]),
                         put=lambda value, **key: saved.update({key['fold']: deepcopy(value)}))
    args = SimpleNamespace(output_dir=str(tmp_path), smoke=False, max_folds=None)

    def run():
        writer._run_one_dataset(task, args, None, dict(n_splits=5), 0, ck)
        return json.loads((tmp_path / f'opig_scaffold_hybrid_{task}.json').read_text())

    return run, called, saved


def test_scaffold_uses_training_positions_and_rechecks_each_fold(monkeypatch, tmp_path):
    ds = 'flab_binding_koenig'
    run, called, saved = _writer(monkeypatch, tmp_path, ds, entropy=True)
    result = run()
    name = 'esm2_entropy_top20'
    assert [r['training_view_widths'][name] for r in result['per_fold']] == [1, 2, 2, 2, 2]
    saved[2]['training_views'][name]['features_sha256'] = '0' * 64
    assert run() == result
    assert called == [0, 1, 2, 3, 4, 2]
    result['per_fold'][2]['training_views'][name]['values_sha256'] = 'a' * 64
    with pytest.raises(ValueError, match='training features'):
        scaffold_results.validate(result, ds, 5)


@pytest.mark.parametrize('task', ['flab_expression_adams', 'flab_binding_adams'])
def test_adams_position_difference_holds_only_the_scaffold_comparison(task, tmp_path):
    stage = {'units': {'c02': {'status': 'ok'}}}
    assert '229 positions' in paper2.hold({}, {'dataset': task}, stage, paper2.SCAFFOLD)
    assert paper2.hold({}, {'dataset': task}, stage, 'c02') is None
    assert paper2.hold({}, {'dataset': TASK}, stage, paper2.SCAFFOLD) is None
    with pytest.raises(ValueError, match='229 positions'):
        paper2.command('python', tmp_path, task, paper2.SCAFFOLD, {}, {})
    cmd, env, _ = paper2.command('python', tmp_path, task, paper2.SCAFFOLD, {}, {}, verify_only=True)
    assert cmd[cmd.index('--datasets') + 1] == env['KIRBY_PAPER2_TASK'] == task
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match='229 positions'):
        paper2.validate({}, task, paper2.SCAFFOLD, {})


def test_checks_reference_in_saved_results_and_before_selecting(monkeypatch, tmp_path):
    run, called, _ = _writer(monkeypatch, tmp_path)
    result = run()
    assert result['reference']['consensus']['widths'] == {'dphyschem': 5, 'dphyschem_pos': 1140}
    for damage in (
        lambda data: data.pop('reference'),
        lambda data: data.pop('reduced_search_id'),
        lambda data: data['reference']['consensus'].update(tied_positions=[5]),
        lambda data: data['reference']['consensus'].update(uses_light=False),
        lambda data: data['reference']['consensus'].update(reference_id='a' * 64),
        lambda data: data['reference']['whole_chain'].update(distance_mismatches=1),
        lambda data: data['reference']['heavy'].update(modes=2),
        lambda data: data['reference']['light'].update(missing=1),
        lambda data: data['reference']['consensus']['widths'].update(dphyschem_pos=1135),
    ):
        broken = deepcopy(result)
        damage(broken)
        with pytest.raises(ValueError):
            scaffold_results.validate(broken, TASK, 5)
    data = _shared.load_data(TASK)
    data['light_seqs'][0] = ''
    with pytest.raises(ValueError, match='scaffold reference'):
        run()
    data['reps'].pop('left')
    with pytest.raises(ValueError, match='missing scaffold comparison views'):
        run()
    assert called == list(range(5))


def test_reject_wrong_matrix_width_before_scaffold_selection(monkeypatch, tmp_path):
    run, called, _ = _writer(monkeypatch, tmp_path)
    writer = import_module('experiments.opig_scaffold_hybrid')
    monkeypatch.setattr(writer, 'build_scaffold_reps', lambda *a: (
        {'dphyschem': np.zeros((20, 5)), 'dphyschem_pos': np.zeros((20, 1))}, 20))
    with pytest.raises(ValueError, match='invalid scaffold features'):
        run()
    assert not called


@pytest.mark.parametrize('task', [TASK, BINARY])
def test_rebuilds_only_incomplete_saved_fold(monkeypatch, tmp_path, task):
    run, called, saved = _writer(monkeypatch, tmp_path, task)
    result = run()
    scaffold_results.validate(result, task, 5, settings=scaffold_results.job_settings(task))
    row = result['per_fold'][0]['models']['rf']
    assert row['delta_held_out'] == 0
    assert [h['scaffold_features'] for h in row['hybrids']] == [0, 1]
    assert [s['rank_on_train_rows'] for s in row['scaffold_alone']] == [1, 1]
    saved[2]['models']['rf']['scaffold_alone'].pop()
    assert run() == run() == result
    assert called == [0, 1, 2, 3, 4, 2]


def test_valid_single_distinct_hybrid_needs_selection_shortfall(monkeypatch, tmp_path):
    run, _, _ = _writer(monkeypatch, tmp_path, single=True)
    result = run()
    scaffold_results.validate(result, TASK, 5)
    result['per_fold'][1]['shortfall'].pop()
    with pytest.raises(ValueError, match='shortfall'):
        scaffold_results.validate(result, TASK, 5)


def test_result_rejects_incomplete_scores_and_feature_counts(monkeypatch, tmp_path):
    run, _, _ = _writer(monkeypatch, tmp_path)
    result = run()
    for damage in (
        lambda f, m: f.update(fold=3),
        lambda f, m: f['models'].pop('dnn'),
        lambda f, m: m.update(not_scored=['base1 failed']),
        lambda f, m: m['base'][1].update(held_out_score=None),
        lambda f, m: m['base'].pop(),
        lambda f, m: m['hybrids'].pop(),
        lambda f, m: m['hybrids'][0].update(held_out_score=float('inf')),
        lambda f, m: m['hybrids'][1].update(scaffold_features=0),
        lambda f, m: m['hybrids'][0].update(features_by_rep={}),
        lambda f, m: m['scaffold_alone'][0].update(held_out_score=float('nan')),
        lambda f, m: m['scaffold_alone'][1].update(train_rows_score=None),
        lambda f, m: m['scaffold_alone'][1].update(rank_on_train_rows=0),
        lambda f, m: m.update(delta_held_out=1),
    ):
        broken = deepcopy(result)
        fold = broken['per_fold'][2]
        damage(fold, fold['models']['rf'])
        with pytest.raises(ValueError, match='scaffold'):
            scaffold_results.validate(broken, TASK, 5)


@pytest.mark.parametrize('failure', ['fit', 'missing', 'invalid', 'build'])
def test_bad_fit_never_becomes_a_saved_fold(monkeypatch, tmp_path, failure):
    run, _, saved = _writer(monkeypatch, tmp_path)

    def fail(*args, **kwargs):
        if failure in ('build', 'fit'):
            raise RuntimeError('failed fit')
        if failure == 'missing':
            return float('nan'), {}
        return float('inf'), {'predictive': float('inf')}

    if failure == 'build':
        monkeypatch.setattr(_shared, 'build_fold_hybrid', fail)
    else:
        monkeypatch.setattr(engine, '_outer_fit_score', fail)
    with pytest.raises(ValueError, match='scaffold'):
        run()
    assert not saved and not (tmp_path / f'opig_scaffold_hybrid_{TASK}.json').exists()


def test_constant_predictions_record_undefined_spearman(monkeypatch, tmp_path):
    run, _, _ = _writer(monkeypatch, tmp_path)

    def constant(x, y, val, labels, model, kind, measure, **kw):
        value = measure(labels, np.zeros_like(labels))
        return value, {'predictive': value}

    monkeypatch.setattr(engine, '_outer_fit_score', constant)
    result = run()
    first = result['per_fold'][0]['models']['rf']
    assert first['top_hybrid_held_out'] is first['delta_held_out'] is None
    assert first['base'][0].pop('held_out_undefined') == scaffold_results.CONSTANT_RANKS
    with pytest.raises(ValueError, match='scaffold'):
        scaffold_results.validate(result, TASK, 5)


def test_one_class_needs_evidence_of_a_completed_fit(monkeypatch, tmp_path):
    run, _, _ = _writer(monkeypatch, tmp_path, BINARY)
    rows = np.arange(20)
    # The first two held-out folds contain variants from only one class.
    pairs = rows[np.argsort(rows % 2, kind='stable')].reshape(5, 4)
    monkeypatch.setattr(engine, 'nested_cv_outer_folds',
                        lambda *a: [(np.setdiff1d(rows, te), te) for te in pairs])
    normal = engine._outer_fit_score

    def score(x, y, val, labels, model, kind, metric, **kw):
        if np.unique(labels).size == 1:
            return float('nan'), {'predictive': float('nan')}
        return normal(x, y, val, labels, model, kind, metric, **kw)

    monkeypatch.setattr(engine, '_outer_fit_score', score)
    result = run()
    first = result['per_fold'][0]['models']['rf']['hybrids'][0]
    assert first.pop('held_out_undefined') == scaffold_results.ONE_CLASS
    with pytest.raises(ValueError, match='scaffold'):
        scaffold_results.validate(result, BINARY, 5, settings=scaffold_results.job_settings(BINARY))


def test_legacy_scaffold_fit_keeps_earlier_behaviour(monkeypatch, tmp_path):
    run, _, _ = _writer(monkeypatch, tmp_path)
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    monkeypatch.delenv('KIRBY_PAPER2_TASK')
    monkeypatch.setattr(engine, '_outer_fit_score', lambda *a, **kw: (float('nan'), {}))
    result = run()
    assert result['per_fold'][0]['models']['rf']['base'][0]['held_out_score'] is None


@pytest.mark.parametrize('task', sorted(scaffold_results.ADAMS))
def test_explicit_position_count_is_checked_against_the_inputs(monkeypatch, tmp_path, task):
    settings = {'paper2': {'adams_positions': 229}}
    assert paper2.hold(settings, {'dataset': task}, {}, paper2.SCAFFOLD) is None
    run, _, _ = _writer(monkeypatch, tmp_path, task)
    data = run()
    reference = data['reference']
    assert reference['consensus']['widths']['dphyschem_pos'] == 1145
    scaffold_results.validate(data, task, 5, settings=settings)
    for count in (228, True, '229', None):
        other = {'paper2': {'adams_positions': count}}
        assert '229 positions' in paper2.hold(other, {'dataset': task}, {}, paper2.SCAFFOLD)
        with pytest.raises(ValueError, match='229 positions'):
            scaffold_results.validate(data, task, 5, settings=other)
    reference['consensus']['widths']['dphyschem_pos'] = 1140
    with pytest.raises(ValueError, match='scaffold reference'):
        scaffold_results.validate(data, task, 5, settings=settings)
