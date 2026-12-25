"""Artificial folds for the four N47 combinations. No search or model training."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared
from experiments.noise import c10_noise_robustness as c10, d_vs_dprime, measurement_scores
from experiments.noise import n16_importance_under_noise as n16
from experiments.noise import n47_noise_measurements as n47, noise_identity


TRAIN = np.array([5, 0, 3, 2, 7, 4])
HELD = np.array([8, 1, 6])
LABELS = np.array([2., 20., 1., 3., 5., 4., 30., 0., 10.])
MODELS = ['first', 'second']
SPACES = ('base_1', 'hybrid', 'hybrid__general2', 'hybrid_bits')
REASON = 'the per-fold general search gave this model fewer than 2 hybrids with distinct features'


def rmse(y, predicted):
    return float(np.sqrt(np.mean((y - predicted) ** 2)))


@pytest.fixture
def artificial(monkeypatch, tmp_path):
    features = np.arange(len(LABELS), dtype=float)[:, None]
    data = dict(labels=LABELS.copy(), reps={'x': features}, task_type='regression')
    ids = {'artificial': 'a' * 64}
    state = SimpleNamespace(selections=[], builds=[], fits=[], missing=None,
                            fail=False, condition='shift_only_p10', fold=0)
    factories = dict.fromkeys(MODELS, object)

    def entries(original):
        return {m: dict(base=['x'], original=original) for m in MODELS}

    def inject(data, ds, condition, level, rep, *, train_idx, **kwargs):
        np.testing.assert_array_equal(train_idx, TRAIN)
        target = LABELS[train_idx].copy()
        if level:
            target[0] += 1. + rep
        return target, target != LABELS[train_idx], {}

    def selection(data, ds, fold, tr, count, y):
        np.testing.assert_array_equal(tr, TRAIN)
        assert len(y) == len(tr)
        state.selections.append(y.copy())
        return entries(np.array_equal(y, LABELS[tr])), data['reps']

    def inputs(data, ds, model, entry, *, train_idx, val_idx, y_train, spaces, **kw):
        np.testing.assert_array_equal(train_idx, TRAIN)
        np.testing.assert_array_equal(val_idx, HELD)
        original = np.array_equal(y_train, LABELS[train_idx])
        assert original == entry['original']
        state.builds.append((model, original))
        built, unavailable = {}, {}
        for i, space in enumerate(spaces):
            if state.missing == (model, space, original):
                unavailable[space] = REASON
                continue
            # Identical names and widths hide a different first hybrid after injection.
            x = features + i + (2. if space == 'hybrid' and not original else 0.)
            built[space] = x[train_idx], x[val_idx]
        return built, unavailable, dict.fromkeys(built, 'unchanged name')

    def predict(ds, model, factory, x, y, held, **kw):
        return held[:, 0] + np.mean(y) + MODELS.index(model)

    def metrics(y, prediction, *args):
        return dict(rmse=rmse(y, prediction), mae=float(np.mean(np.abs(y - prediction))),
                    r2=0., spearman=float('nan'), pearson=0.)

    score = n47.score_d_dprime

    def trace(ds, cleaned, x, y, held, y_test, **kwargs):
        assert cleaned is None
        np.testing.assert_array_equal(y_test, LABELS[HELD])
        if kwargs.get('y_tr_clean') is None:
            if state.fail:
                state.fail = False
                raise RuntimeError('interrupted fourth fit')
            state.fits.append((kwargs['models'][0], x.copy(), y.copy(), held.copy()))
        else:
            np.testing.assert_array_equal(kwargs['y_tr_clean'], LABELS[TRAIN])
        return score(ds, cleaned, x, y, held, y_test, **kwargs)

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'artificial')
    monkeypatch.setattr(noise_identity, 'expected_ids', lambda *a: ids)
    monkeypatch.setattr(noise_identity, 'worker_inputs', lambda: {})
    monkeypatch.setattr(noise_identity, 'model_inputs', lambda *a: (MODELS, SPACES))
    monkeypatch.setattr(n47, 'CONFIGURATION_SPACES', SPACES)
    monkeypatch.setattr(n47, 'input_fingerprint', lambda *a: {})
    monkeypatch.setattr(n47, 'get_domain_metric', lambda data: ('rmse', rmse, True))
    monkeypatch.setattr(n47, '_decided', lambda *a: (MODELS, factories, MODELS))
    monkeypatch.setattr(n47, 'get_model_factories', lambda *a, **kw: factories)
    monkeypatch.setattr(_shared, 'get_model_factories', lambda *a, **kw: factories)
    monkeypatch.setattr(n47, 'noise_outer_folds', lambda *a: ([(state.fold, TRAIN, HELD)], 5))
    monkeypatch.setattr(n47.noise_views, 'fitted_folds', lambda *a: [(state.fold, TRAIN, HELD, data)])
    monkeypatch.setattr(n47, 'noise_groups_for', lambda data: (None, 0, 0.))
    monkeypatch.setattr(n47, 'dataset_knn_group', lambda *a: 'artificial')
    monkeypatch.setattr(n47, 'conditions_for_task', lambda data: ['gaussian', state.condition])
    monkeypatch.setattr(n47, 'decided_levels', lambda *a: (0., .25))
    monkeypatch.setattr(n47, 'inject_condition', inject)
    monkeypatch.setattr(n47, 'fold_configurations', lambda *a, **kw: pytest.fail('extra search'))
    monkeypatch.setattr(n47, 'pass_configurations', selection)
    monkeypatch.setattr(n47, 'fold_model_inputs', inputs)
    monkeypatch.setattr(n47.nc, 'cached_fit_predict', predict)
    monkeypatch.setattr(d_vs_dprime, '_all_scores', metrics)
    monkeypatch.setattr(n47, 'score_d_dprime', trace)
    monkeypatch.setattr(c10, 'recipe_movement_fold', lambda *a, **kw: ([], {}))
    monkeypatch.setattr(n16, '_run_one_condition', lambda *a, **kw: {})

    def run():
        result = n47._run_one_condition(data, {}, tmp_path, 'artificial', noise_condition=state.condition)
        assert not result['errors']
        result['input_fingerprint'] = dict(reduced_search_ids=ids, noise_hybrid_roles={})
        return json.loads(json.dumps(result))

    state.run = run
    return state


def checked(result):
    return list(measurement_scores.check_measurement_scores(
        d_vs_dprime.jsonl_records(result['rows']['rows_file']), result,
        'artificial', result['noise_condition'], result['folds_run']))


@pytest.mark.parametrize('condition,fold,repetitions', [('shift_only_p10', 0, 3), ('censoring', 3, 1)])
def test_four_combinations_share_labels_features_and_held_out_molecules(
        artificial, condition, fold, repetitions):
    artificial.condition, artificial.fold = condition, fold
    result = artificial.run()
    regular = result['c10']['records']
    extra = result['c10']['original_selection_fits']
    scores = checked(result)
    assert len(scores) == len(regular) == len(MODELS) * len(SPACES) * (1 + repetitions)
    assert all(r['method'] == 'c10_score_drop' and r['method_setting'] == 'no_treatment' for r in scores)
    assert len(extra) == len(MODELS) * len(SPACES) * repetitions
    assert len(artificial.selections) == 1 + repetitions
    assert len(artificial.builds) == (1 + repetitions) * len(MODELS)
    assert len(artificial.fits) == repetitions * len(MODELS)
    by_key = {(r['model'], r['space'], r['level'], r['draw']): r for r in regular}
    for r in extra:
        model, space, level, rep = r['model'], r['space'], r['level'], r['draw']
        ref = by_key[model, space, 0., 0]
        changed = by_key[model, space, level, rep]
        assert r['fold'] == fold and level > 0
        assert r['features_id'] == ref['features_id']
        assert r['selection_labels_id'] == ref['fit_labels_id'] != r['fit_labels_id']
        assert r['fit_labels_id'] == changed['selection_labels_id'] == changed['fit_labels_id']
        assert r['heldout_score_clean_labels_same_features'] == ref['heldout_score']
        if space != 'hybrid':
            assert r['heldout_score'] == changed['heldout_score']
            continue
        assert r['configuration'] == changed['configuration'] and r['n_features'] == changed['n_features']
        assert r['features_id'] != changed['features_id']
        owner, x, y, held = artificial.fits[rep * len(MODELS) + MODELS.index(model)]
        assert owner == model
        np.testing.assert_array_equal(x[:, 0], TRAIN + 1.)
        np.testing.assert_array_equal(held[:, 0], HELD + 1.)
        np.testing.assert_array_equal(y, artificial.selections[rep + 1])
        for fit, y_fit, offset in ((ref, LABELS[TRAIN], 0), (changed, y, 2), (r, y, 0)):
            assert fit['heldout_score'] == rmse(
                LABELS[HELD], held[:, 0] + offset + np.mean(y_fit) + MODELS.index(model))
        assert changed['heldout_score_clean_labels_same_features'] == rmse(
            LABELS[HELD], held[:, 0] + 2. + np.mean(LABELS[TRAIN]) + MODELS.index(model))


@pytest.mark.parametrize('missing_original', [True, False])
def test_each_selection_has_its_own_availability(artificial, missing_original):
    artificial.missing = ('first', 'hybrid__general2', missing_original)
    result = artificial.run()
    assert checked(result)
    affected = [r for r in result['c10']['original_selection_fits']
                if (r['model'], r['space']) == artificial.missing[:2]]
    assert len(affected) == (0 if missing_original else 3)
    assert len(result['unavailable_by_pass']) == (1 if missing_original else 3)
    result['unavailable_by_pass'][0]['reason'] = 'fit failed'
    with pytest.raises(ValueError, match='Invalid n47 exclusion'):
        checked(result)


def test_missing_extra_wrong_labels_and_changed_features_are_rejected(artificial):
    result = artificial.run()
    assert checked(result)

    def reject(bad):
        with pytest.raises(ValueError, match='n47'):
            checked(bad)

    old = deepcopy(result)
    del old['c10']['original_selection_fits']
    reject(old)
    for change in ('drop', 'duplicate', 'unexpected'):
        bad = deepcopy(result)
        fits = bad['c10']['original_selection_fits']
        if change == 'drop':
            fits.pop()
        elif change == 'duplicate':
            fits.append(fits[0])
        else:
            fits.append(dict(fits[0], level=0.))
        reject(bad)
    # A valid digest of a different comparison is still the wrong evidence.
    for key, value in dict(model='other', space='other', condition='gaussian', fold=1,
                           level=.5, draw=8, metric='mae', n_features=2, configuration='changed',
                           features_id='f' * 40, fold_id='e' * 64, reference_fit_id='c' * 64,
                           selection_labels_id='a' * 40,
                           fit_labels_id='b' * 40, heldout_score_clean_labels_same_features=1.,
                           heldout_score=2., heldout_mse=5., injected_variance=0.).items():
        bad = deepcopy(result)
        r = bad['c10']['original_selection_fits'][0]
        r[key] = value
        r['fit_id'] = measurement_scores.fit_identity(r)
        reject(bad)
    for key in ('heldout_samples_id', 'training_samples_id', 'original_labels_id', 'heldout_labels_id'):
        bad = deepcopy(result)
        info = bad['folds']['0']
        info[key] = 'c' * 40
        info['fold_id'] = measurement_scores.fold_identity('artificial', 0, info)
        reject(bad)
    bad = deepcopy(result)
    bad['folds']['0']['label_sets'][1]['labels_id'] = 'd' * 40
    reject(bad)
    bad = deepcopy(result)
    del bad['c10']['original_selection_fits'][0]['heldout_metrics']['mae']
    reject(bad)
    bad = deepcopy(result)
    reused = next(r for r in bad['c10']['original_selection_fits'] if r['space'] == 'base_1')
    reused['heldout_metrics']['mae'] += 1.
    reused['fit_id'] = measurement_scores.fit_identity(reused)
    reject(bad)


def test_gaussian_propagation_keeps_using_the_reselected_features(artificial):
    artificial.condition = 'gaussian'
    result = artificial.run()
    assert checked(result)
    propagated = result['n27_injected']['per_fold']['injected']['hybrid']['0.25']['first']
    for group in ('records', 'original_selection_fits'):
        fits = [r for r in result['c10'][group]
                if r['model'] == 'first' and r['space'] == 'hybrid' and r['level']]
        assert len(fits) == len(propagated) == 3
        for r in fits:
            saved = propagated[f"l0.25d{r['draw']}f0"]
            assert (saved['mse'] == r['heldout_mse']) == (group == 'records')


def test_interruption_and_repair_preserve_completed_scores(artificial):
    artificial.fail = True
    with pytest.raises(RuntimeError, match='interrupted fourth fit'):
        artificial.run()
    result = artificial.run()
    assert checked(result)
    path = Path(result['checkpoint'])
    raw = Path(result['rows']['rows_file'])
    before = raw.read_bytes()
    saved = path.read_bytes()
    artificial.fits.clear()
    artificial.builds.clear()
    artificial.selections.clear()
    assert checked(artificial.run())
    assert not artificial.fits and not artificial.builds
    assert len(artificial.selections) == 1
    np.testing.assert_array_equal(artificial.selections[0], LABELS[TRAIN])
    assert path.read_bytes() == saved and raw.read_bytes() == before

    entry = next(r for r in map(json.loads, saved.splitlines())
                 if r['ckpt_key'] == ['original_selection', 0, 'second', 'hybrid', .25, 1])
    entry['value']['features_id'] = 'b' * 40
    entry['value']['fit_id'] = measurement_scores.fit_identity(entry['value'])
    with path.open('a') as stream:
        stream.write(json.dumps(entry) + '\n')
    damaged = path.read_bytes()
    recovered = artificial.run()
    assert checked(recovered)
    assert raw.read_bytes() == before
    assert path.read_bytes().startswith(damaged)
    assert len(path.read_bytes().splitlines()) == len(damaged.splitlines()) + 1
    assert artificial.builds == [('second', True)]
    assert len(artificial.fits) == 1
    assert artificial.fits[0][0] == 'second'
    expected = LABELS[TRAIN].copy()
    expected[0] += 2.
    np.testing.assert_array_equal(artificial.fits[0][2], expected)
    assert json.dumps(recovered['c10'], sort_keys=True) == json.dumps(result['c10'], sort_keys=True)


def test_restart_checks_the_order_of_held_out_features_before_fitting(artificial, monkeypatch):
    artificial.fail = True
    with pytest.raises(RuntimeError, match='interrupted fourth fit'):
        artificial.run()
    inputs = n47.fold_model_inputs

    def changed(*args, **kwargs):
        built, unavailable, names = inputs(*args, **kwargs)
        np.testing.assert_array_equal(kwargs['y_train'], LABELS[TRAIN])
        training, held = built['hybrid']
        built['hybrid'] = training, held[::-1]
        return built, unavailable, names

    monkeypatch.setattr(n47, 'fold_model_inputs', changed)
    with pytest.raises(ValueError, match='level-zero features changed'):
        artificial.run()
    assert not artificial.fits


def test_earlier_checkpoints_are_preserved_and_missing_evidence_is_recovered(artificial):
    result = artificial.run()
    path = Path(result['checkpoint'])
    raw = Path(result['rows']['rows_file'])
    before = raw.read_bytes()
    earlier = []
    for item in map(json.loads, path.read_text().splitlines()):
        if item['ckpt_key'][0] == 'original_selection':
            continue
        for record in item['value']['records']:
            for field in ('features_id', 'metric', 'heldout_metrics', 'fit_id', 'fold_id',
                          'selection_labels_id', 'fit_labels_id', 'heldout_mse_clean_labels_same_features'):
                del record[field]
        earlier.append(json.dumps(item) + '\n')
    previous = ''.join(earlier)
    path.write_text(previous)
    restored = artificial.run()
    assert checked(restored)
    assert raw.read_bytes() == before and path.read_text().startswith(previous)
    assert json.dumps(restored['c10'], sort_keys=True) == json.dumps(result['c10'], sort_keys=True)

    # A complete checkpoint cannot excuse a changed number in the original score file.
    saved = list(map(json.loads, before.splitlines()))
    saved[0]['all_D']['mae'] += 1.
    raw.write_text(''.join(json.dumps(r) + '\n' for r in saved))
    with pytest.raises(ValueError, match='n47 mae'):
        artificial.run()
