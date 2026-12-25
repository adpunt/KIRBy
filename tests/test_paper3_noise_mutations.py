"""Synthetic HER2 predictions through the N43 and N44 score writers."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared
from experiments.noise import d_vs_dprime as dvd, noise_cache, noise_identity
from experiments.noise import n43_noise_aware_training as n43, n44_detect_and_clean as n44
from experiments.papers import her2_results, paper2


TRAIN = np.array([8, 2, 0, 5, 10, 3, 12, 14])
HELD = np.array([7, 1, 9, 4, 6, 11, 13])
CHANGES = np.array([3, 0, 2, 2, 0, 3, 0])


@pytest.fixture(params=paper2.TZ)
def trial(request, monkeypatch, tmp_path):
    ds = request.param
    if ds == 'tz_her2_binary':
        name = 'auc'
        truth = [1, 0, 1, 0, 1, 1, 1]
        # The untreated probabilities rank both groups correctly below 0.5.
        predictions = dict(untreated=[.2, .1, .3, .1, .4, .2, .3],
                           treated=[.2, .4, .3, .4, .1, .2, .2],
                           clean=[.8, .1, .1, .6, .7, .7, .8])
    else:
        name = 'f1_weighted'
        truth = [2, 0, 1, 0, 1, 2, 1]
        predictions = dict(untreated=truth, treated=[1, 1, 0, 1, 0, 0, 0],
                           clean=[1, 0, 0, 1, 1, 2, 1])
    predictions = {k: np.array(v) for k, v in predictions.items()}
    labels = np.empty(len(TRAIN) + len(HELD), dtype=int)
    labels[HELD] = truth
    labels[TRAIN] = np.arange(len(TRAIN)) % len(set(truth))
    damaged = np.roll(labels[TRAIN], 1)
    counts = np.full(len(labels), 9)
    counts[HELD] = CHANGES
    x = np.arange(len(labels))[:, None]
    data = dict(dataset_name=ds, task_type='classification', labels=labels,
                edit_distances=counts, groups=np.arange(len(labels)), reps={'x': x})
    metric = _shared.get_domain_metric(data)
    assert metric[0] == name
    calls = []

    def predict(role, held):
        np.testing.assert_array_equal(held, x[HELD])
        calls.append(role)
        return predictions[role]

    def baseline(x, y, held, target, **kw):
        np.testing.assert_array_equal(target, truth)
        return predict('untreated' if np.array_equal(y, damaged) else 'clean', held)

    def network(x, y, held, target):
        np.testing.assert_array_equal(target, truth)
        return {'y_pred': predict('treated', held)}

    def cached(dataset, model, factory, x, y, held, **kw):
        assert dataset == ds
        assert kw['predict_mode'] == ('proba' if name == 'auc' else 'predict')
        if len(y) < len(TRAIN):
            return predict('treated', held)
        return baseline(x, y, held, truth)

    def inject(data, dataset, condition, level, rep, *, train_idx, **kw):
        np.testing.assert_array_equal(train_idx, TRAIN)
        return damaged.copy(), None, {}

    class Model:
        def fit(self, *args):
            pytest.fail('unexpected model training')

    def factories(names, *args, **kwargs):
        return dict.fromkeys(names, Model)

    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setattr(noise_identity, 'dispatched_ids', lambda: {ds: 'a' * 64})
    monkeypatch.setattr(noise_identity, 'worker_inputs', dict)
    monkeypatch.setattr(noise_cache, 'cached_fit_predict', cached)
    monkeypatch.setattr(_shared, 'get_model_factories', factories)
    monkeypatch.setattr(n43.n07, 'sweep_settings', lambda *a: [])
    monkeypatch.setattr(n43.n07, 'measurement_counts_for_rows', lambda data: None)
    monkeypatch.setattr(n43.n07, 'fold_similarity_spaces', lambda *a, **kw: ({}, {}, {}))
    entry = dict(base=['x'], recipes={}, unavailable={})
    for worker in (n43, n44):
        monkeypatch.setattr(worker, 'decided_models', lambda *a: ['probe'])
        monkeypatch.setattr(worker, 'get_model_factories', factories)
        monkeypatch.setattr(worker, 'input_fingerprint', lambda *a: {})
        monkeypatch.setattr(worker, 'noise_groups_for', lambda data: (data['groups'],))
        monkeypatch.setattr(worker, 'noise_outer_folds', lambda *a: ([(2, TRAIN, HELD)], 5))
        monkeypatch.setattr(worker, 'decided_levels', lambda *a: (.1,))
        monkeypatch.setattr(worker, 'draws_for', lambda *a: (0,))
        monkeypatch.setattr(worker, 'inject_condition', inject)
        monkeypatch.setattr(worker, 'dataset_knn_group', lambda *a: 'synthetic')
        monkeypatch.setattr(worker, 'pass_configurations',
                            lambda *a, **kw: ({'probe': entry}, data['reps']))
        monkeypatch.setattr(worker, 'fold_model_inputs',
                            lambda *a, **kw: ({'base_1': (x[TRAIN], x[HELD])}, {}, {}))
    monkeypatch.setattr(n43.n09, '_dnn_fold_entry', lambda *a, **kw: entry)
    monkeypatch.setattr(n43.n09, '_run_baseline', baseline)
    monkeypatch.setattr(n43, 'get_lnl_method', lambda *a, **kw: SimpleNamespace(train_and_predict=network))
    monkeypatch.setattr(n44, 'MODEL_INPUTS', ('base_1',))
    monkeypatch.setattr(n44.n23, 'correction_targets_cached', lambda *a, **kw: {})
    monkeypatch.setattr(n44.n42, '_Similarity', lambda *a: SimpleNamespace(screen_record=dict))

    def cleanup(u, X, *args):
        keep = np.arange(len(X)) != 2
        cleaned = n44.n42._keep_dict(X, u.y0, keep)
        u.emit('n44', 'random/remove', 'synthetic', n44.n07.NO_NEIGHBOURS, cleaned)
        u.emit('n44', 'random/rewrite', 'synthetic', n44.n07.NO_NEIGHBOURS, None)

    monkeypatch.setattr(n44, 'run_unit', cleanup)

    def write(worker):
        return worker._run_one_condition(data, {}, tmp_path, ds, noise_condition='uniform',
                                         lnl_methods=['early_learning'], _sweep_request=(None, None, None))

    return SimpleNamespace(ds=ds, metric=metric, data=data, calls=calls, write=write,
                           truth=np.asarray(truth), predictions=predictions, damaged=damaged)


def check_scores(record, trial, *, declined=False):
    assert record['n_val'] == len(HELD)
    assert record['metric'] == trial.metric[0]
    detail = record['by_mutation_count']
    assert set(detail) == {'untreated', 'treated', 'clean'}
    for role, field in [('untreated', 'score_D'), ('treated', 'score_Dprime'), ('clean', 'score_clean')]:
        if declined and role == 'treated':
            assert detail[role] is None and np.isnan(record[field])
            continue
        expected = trial.metric[1](trial.truth, trial.predictions[role])
        assert record[field] == pytest.approx(expected)
        groups = detail[role]
        assert {key: g['n_samples'] for key, g in groups.items()} == {'0': 3, '2': 2, '3': 2}
        assert groups['0']['heldout_score'] == (0. if role == 'treated' else 1.)
        assert groups['2']['heldout_score'] == (1. if role == 'untreated' else 0.)
        if trial.metric[0] == 'auc':
            assert groups['3']['heldout_score'] is None and groups['3']['reason']
        else:
            expected = {'untreated': 1., 'treated': 0., 'clean': 2 / 3}
            assert groups['3']['heldout_score'] == pytest.approx(expected[role])


@pytest.mark.parametrize('worker', [n43, n44], ids=['n43', 'n44'])
def test_held_out_order_three_fits_and_restart(trial, worker):
    first = trial.write(worker)
    assert not first['errors']
    path = Path(first['rows' if worker is n43 else 'similarity']['rows_file'])
    saved = path.read_bytes()
    records = list(dvd.jsonl_records(path))
    assert len(records) == (1 if worker is n43 else 2)
    assert records[0]['fold'] == 2
    assert first['folds']['2']['n_val'] == len(HELD)
    assert first['folds']['2']['n_train'] == len(TRAIN)
    expected = her2_results.held_out(trial.data['edit_distances'], HELD)
    assert first[her2_results.FIELD] == {'2': expected}
    assert all(r['sample_mutations_sha256'] == expected['sample_mutations_sha256'] for r in records)
    check_scores(records[0], trial)
    if worker is n44:
        check_scores(records[1], trial, declined=True)
        assert trial.calls == ['untreated', 'treated', 'clean', 'untreated', 'clean']
    else:
        assert trial.calls == ['untreated', 'clean', 'treated']
    trial.calls.clear()
    assert trial.write(worker)['units_resumed'] == 1
    assert not trial.calls
    assert path.read_bytes() == saved


def test_n44_controls_keep_earlier_record_and_score_their_own_predictions(trial, tmp_path, monkeypatch):
    n07 = n44.n07
    x = trial.data['reps']['x']
    train, held = x[TRAIN], x[HELD]
    args = (tmp_path, n44.EXP_ID, trial.ds, 'synthetic')
    by_fold = her2_results.fold_groups(trial.data['edit_distances'], [(2, TRAIN, HELD)])
    keep = np.arange(len(TRAIN)) != 0
    cleaned = n44.n42._keep_dict(train, trial.damaged, keep)

    def emit(controls):
        sink = n07.RowSink(*args, her2_held_out=by_fold)
        u = n44.n42._Unit(
            sink=sink, ds=trial.ds, exp_id=n44.EXP_ID, metric=trial.metric,
            task_type='classification', is_clf=True, twins=controls, no_random_twin=True,
            condition='uniform', level=.1, draw=0, fold=2, mi='probe:base_1', model='probe',
            row_models=('probe',), X_tr=train, X_va=held, y0=trial.damaged,
            y_clean=trial.data['labels'][TRAIN], y_val=trial.truth,
            mutations_val=trial.data['edit_distances'][HELD], cliff_sets=[],
            errors=n44._PapersErrors())
        u.emit('n44', 'random/remove', 'synthetic', n07.NO_NEIGHBOURS, cleaned,
               rerun_shuffled=lambda seed: n44.n42._keep_dict(train, trial.damaged, keep[::-1]))
        return Path(sink.path)

    path = emit(False)
    original = path.read_bytes()
    trial.calls.clear()
    predictions = iter([trial.predictions['treated'], trial.predictions['clean']])
    cached = noise_cache.cached_fit_predict

    def control(*args, **kwargs):
        pred = cached(*args, **kwargs)
        return next(predictions) if len(args[4]) < len(TRAIN) else pred

    monkeypatch.setattr(noise_cache, 'cached_fit_predict', control)
    assert emit(True) == path
    assert path.read_bytes().startswith(original)
    old, shuffled, rerun = dvd.jsonl_records(path)
    for record in (old, shuffled, rerun):
        her2_results.check_noise_record(record, by_fold)
    assert shuffled['method'] == 'n44/random/remove__shuffled_twin'
    assert rerun['method'] == 'n44/random/remove__shuffled_scores_twin'
    assert trial.calls == ['untreated', 'treated', 'clean'] * 2
    check_scores(shuffled, trial)
    assert rerun['by_mutation_count']['treated'] == shuffled['by_mutation_count']['clean']
    for role in ('untreated', 'clean'):
        assert rerun['by_mutation_count'][role] == shuffled['by_mutation_count'][role]


@pytest.mark.parametrize('worker', [n43, n44], ids=['n43', 'n44'])
def test_missing_counts_stop_before_selection(trial, worker, monkeypatch):
    del trial.data['edit_distances']

    def forbidden(*a, **kw):
        pytest.fail('selection started with no mutation counts')

    monkeypatch.setattr(worker, 'noise_outer_folds', forbidden)
    with pytest.raises(ValueError, match='mutation count'):
        trial.write(worker)
    assert not trial.calls


@pytest.mark.parametrize('worker', [n43, n44], ids=['n43', 'n44'])
def test_wrong_group_sizes_with_right_total_stop_before_append(trial, worker, monkeypatch, tmp_path):
    original = paper2.task_metrics

    def shifted(*args):
        result = original(*args)
        detail = result['by_mutation_count']
        detail['0']['n_samples'] -= 1
        detail['2']['n_samples'] += 1
        return result

    monkeypatch.setattr(paper2, 'task_metrics', shifted)
    with pytest.raises(ValueError, match='HER2'):
        trial.write(worker)
    assert not list(tmp_path.rglob('*.rows.jsonl'))


@pytest.mark.parametrize('counts', [CHANGES[:-1], CHANGES[:, None], [-1] * len(HELD),
                                    [1.5] * len(HELD), [np.nan] * len(HELD),
                                    [True] * len(HELD), np.ma.masked_equal(CHANGES, 2)])
def test_malformed_counts_are_never_relabelled(counts):
    with pytest.raises(ValueError, match='mutation count'):
        dvd.mutation_counts('tz_her2_binary', HELD, counts)


def test_other_tasks_ignore_edit_distances_and_keep_earlier_fields(trial):
    assert dvd.mutation_counts('synthetic', trial.truth, CHANGES) is None
    assert dvd.mutation_fields('synthetic', trial.truth, trial.metric[1], CHANGES,
                               untreated=trial.predictions['untreated']) == {}
    assert dvd.mutation_fields(trial.ds, trial.truth, trial.metric[1], None,
                               untreated=trial.predictions['untreated']) == {}


def test_predictions_must_match_the_held_out_counts(trial):
    with pytest.raises(ValueError, match='treated predictions'):
        dvd.mutation_fields(trial.ds, trial.truth, trial.metric[1], CHANGES,
                            untreated=trial.predictions['untreated'],
                            treated=trial.predictions['treated'][:-1])
