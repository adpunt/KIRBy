"""Group order in the Paper 2 predictions and DNN early stopping."""
from collections import defaultdict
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
from experiments import _shared
from experiments.noise import noise_helpers
from experiments.papers import additional_search, paper2, selected_features
from experiments.papers import meta_learner_own_hybrids as meta
from experiments.papers import meta_learner_summary as summary
from experiments.papers.search_inputs import digest
from kirby.models import dnn


@pytest.mark.parametrize('task', ['logd', 'herg'])
def test_training_groups_reach_every_dnn_fit_in_sample_order(monkeypatch, tmp_path, task):
    """Exercise the writer, model factories, scaling, predictions, choice and saved result."""
    engine = import_module('kirby.find_best_hybrid')
    classification = task == 'herg'
    learners = ['net_8', 'net_16_8']
    cfg = paper2.meta_decisions()
    settings = dict(n_outer_folds=5, meta_learner=cfg, paper2=dict(meta_learners=learners))
    candidates = cfg['candidate_models'] + cfg['net_sizes']
    args = SimpleNamespace(dataset=task, fold=2, n_folds=5, candidates=candidates,
                           inner_folds=cfg['inner_folds'], min_rows=cfg['min_rows'],
                           output=tmp_path / 'meta_learner')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_META_LEARNERS', json.dumps(learners))
    for key in (additional_search.EXTRA, additional_search.REDUCED, additional_search.IMPORTANCE_ENV,
                additional_search.AUROC_ENV, selected_features.VARIABLE, selected_features.FULL_VARIABLE):
        monkeypatch.delenv(key, raising=False)
    env = {}
    additional_search.configure_identity(env, task, 'paper2', 'meta_f2')
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    ids = np.arange(500)
    labels = np.where(ids % 2, 7, 3) if classification else ids.astype(float)
    groups = np.array([f'group-{i // 10}' for i in ids], dtype=object)
    view = np.column_stack((ids % 2, ids)).astype(float)
    data = dict(labels=labels, groups=groups, reps={'a': view}, dataset_name=task,
                task_type='classification' if classification else 'regression')
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda ds: (data, ['a']))
    order = np.random.default_rng(7).permutation(ids)
    outer = [(order[order // 10 % 5 != j], order[order // 10 % 5 == j]) for j in range(5)]
    tr, te = outer[args.fold]
    positions = np.arange(len(tr))[::-1]
    split = tr[positions] // 50 % 5
    inner = [(positions[split != j], positions[split == j]) for j in range(5)]
    monkeypatch.setattr(engine, 'nested_cv_outer_folds', lambda *args: outer)

    def splits(g, n, x, y, **kwargs):
        np.testing.assert_array_equal(g, groups[tr])
        np.testing.assert_array_equal(y, labels[tr])
        return inner

    monkeypatch.setattr(_shared, 'cv_split', splits)
    chosen = ['rf', 'dnn', 'dnn_small', 'lightgbm', 'svm']

    def searches(inputs, y, train, *args, **kwargs):
        np.testing.assert_array_equal(train, tr)
        assert kwargs['source']['groups'] == digest(groups[tr])
        out = {}
        for i, name in enumerate(chosen + [m for m in candidates if m not in chosen]):
            score = 1 - .05 * i if classification else .05 * i
            bp = SimpleNamespace(augmentation_strategy='none', budget=25)
            out[name] = dict(entry=dict(label=name, blueprint=bp), score=score,
                             conditions={'none': dict(label=name, budget=25, score=score)},
                             aug_condition='none', lower_is_better=not classification,
                             base_rep='a', base_score=(1 if classification else 0)
                             if name == 'dnn_wide' else .5)
        return out

    def build(train, test, y, blueprint, **kwargs):
        np.testing.assert_array_equal(kwargs['groups'], groups[tr])
        np.testing.assert_array_equal(train['a'], view[tr])
        np.testing.assert_array_equal(test['a'], view[te])
        return train['a'], test['a'], {'a': dict(selected_indices=[0, 1])}

    monkeypatch.setattr(meta, 'search_candidates', searches)
    monkeypatch.setattr(_shared, 'build_fold_hybrid', build)
    calls = defaultdict(list)

    class Plain:
        name = 'plain'

        def fit(self, x, y):
            self.classes_ = np.unique(y)[::-1]
            return self

        def predict(self, x):
            assert not classification
            # Keep each sample distinct and make one model's predictions different.
            if self.name in learners:
                return x[:, 0]
            return -x[:, 1] if self.name == 'dnn_small' else x[:, 1]

        def predict_proba(self, x):
            assert classification
            positive = np.where(x[:, int(self.name in learners)] > 0, .8, .2)
            return np.column_stack((positive, 1 - positive))

    class Network(Plain):
        def __init__(self, hidden_sizes=None, **kwargs):
            self.name = {None: 'dnn', (64, 32): 'dnn_small', (512, 256, 128): 'dnn_wide',
                         (8,): 'net_8', (16, 8): 'net_16_8'}[hidden_sizes]
            assert kwargs == (dict(dropout=0.) if self.name in learners else {})

        def fit(self, x, y, groups=None):
            calls[self.name].append((x.copy(), y.copy(), np.asarray(groups).copy()))
            return super().fit(x, y)

    monkeypatch.setattr(dnn, 'DNNClassifier' if classification else 'DNNRegressor', Network)
    for name in ('rf', 'lightgbm', 'svm'):
        monkeypatch.setitem(engine.DEFAULT_MODELS[name], 'classifier' if classification else 'regressor', Plain)

    meta.run(args)
    path = args.output / f'{task}__meta_f2.json'
    result = json.loads(path.read_text())
    paper2.validate(result, task, 'meta_f2', settings)
    assert summary.table(tmp_path)[0]['base_model'] == 'dnn_wide'
    assert result['top_models'] == chosen
    assert result['comparison']['best_model_base_pair']['model'] == 'dnn_wide'
    assert set(calls) == {'dnn', 'dnn_small', 'dnn_wide', *learners}
    training = [tr[i] for i, _ in inner]
    predicted = np.full(len(ids), np.nan)
    for i, j in inner:
        # Each inner fit scales the sample index using its own training samples.
        predicted[tr[j]] = (tr[j] - tr[i].mean()) / tr[i].std()
    for name, fits in calls.items():
        expected = [tr] if name == 'dnn_wide' else training + [tr]
        if name in learners:
            expected = [tr] + training
        assert len(fits) == len(expected)
        for (x, y, g), idx in zip(fits, expected):
            np.testing.assert_array_equal(g, groups[idx])
            assert not set(g).intersection(groups[te])
            np.testing.assert_array_equal(y, idx % 2 if classification and name in learners else labels[idx])
            if name not in learners:
                np.testing.assert_array_equal(x[:, 0], idx % 2)
                np.testing.assert_allclose(x[:, 1], (idx - idx.mean()) / idx.std())
            elif classification:
                # Each group contains five samples of each class.
                sign = 2 * (idx % 2) - 1
                np.testing.assert_allclose(x, np.tile(np.column_stack((-sign, sign)), (1, 5)))
            else:
                p = predicted[idx]
                scaled = (p - p.mean()) / p.std()
                np.testing.assert_allclose(x, np.column_stack((scaled, scaled, -scaled, scaled, scaled)),
                                           atol=1e-12)
    if classification:
        assert all(v['heldout_score'] == 1 for v in result['meta_learners'].values())

    folder, = (args.output / f'{task}__meta_f2.predictions').iterdir()
    files = list(folder.glob('*.npz'))
    assert len(files) == 5 * 6 + 1
    for saved in files:
        with np.load(saved) as z:
            grouped = saved.name.startswith(('dnn__', 'dnn_small__', 'base_pair__dnn_wide__'))
            assert ('fit_id' in z) == grouped

    for key in ('early_stopping', 'groups_hash'):
        old = deepcopy(result)
        (old if key == 'early_stopping' else old['input_fingerprint']).pop(key)
        with pytest.raises(ValueError, match='early stopping'):
            paper2.validate(old, task, 'meta_f2', settings)
        path.write_text(json.dumps(old))
        with pytest.raises(ValueError, match='early stopping'):
            summary.table(tmp_path)
    calls.clear()
    monkeypatch.setenv('KIRBY_PAPER2_META_LEARNERS', '["net_8"]')
    meta.run(args)
    assert set(calls) == {'net_8'} and len(calls['net_8']) == 6


def test_prediction_files_bind_groups_in_fit_order_and_keep_earlier_predictions(tmp_path):
    path = tmp_path / 'dnn__inner0of5.npz'
    np.savez(path, pred=np.array([9., 8.]), seconds=1.)
    original = path.read_bytes()
    groups = np.array(['b', 'b', 'a', 'c'], dtype=object)

    def prediction(g, value):
        return meta.cached_predict(path, lambda: np.array([value, 1.]), expected_shape=(2,),
                                   fit_groups=g)[0][0]

    assert prediction(groups, 2.) == 2.
    assert prediction(groups.copy(), 3.) == 2.
    assert prediction(groups[::-1], 4.) == 4.
    assert prediction(None, 5.) == 9. and path.read_bytes() == original
    files = [p for p in tmp_path.glob('*.npz') if p != path]
    assert len(files) == 2
    left, right = (p.read_bytes() for p in files)
    files[0].write_bytes(right)
    files[1].write_bytes(left)
    with pytest.raises(ValueError, match='early stopping'):
        prediction(groups, 6.)
    for saved in files:
        saved.write_bytes(original)
    with pytest.raises(ValueError, match='early stopping'):
        prediction(groups, 6.)


def test_no_retry_without_groups_if_a_fit_raises():
    calls = []

    class Broken:
        def fit(self, x, y, groups=None):
            calls.append(groups)
            raise TypeError('inside fit')

    x, y, groups = np.arange(8.)[:, None], np.arange(8.), np.arange(8) // 2
    with pytest.raises(TypeError, match='inside fit'):
        meta.fit_predict_fixed(x, y, x[:1], Broken, None, groups=groups)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], groups)
    with pytest.raises(ValueError, match='one group'):
        meta.score_meta_learners(x, y, x[:1], y[:1], [], metric_fn=None, groups=groups[:-1])


def test_only_predictions_involving_a_dnn_need_grouped_early_stopping():
    data = dict(fold=0, input_fingerprint=dict(groups_hash=42), top_models=['rf'],
                meta_learners={'ridge_a1': {}}, comparison=dict(best_model_base_pair=dict(model='svm')))
    summary.verify_early_stopping(data)
    for change in [dict(top_models=['dnn_small']), dict(meta_learners={'net_16_8': {}}),
                   dict(comparison=dict(best_model_base_pair=dict(model='dnn_wide')))]:
        current = dict(data, **change)
        with pytest.raises(ValueError, match='early stopping'):
            summary.verify_early_stopping(current)
        current['early_stopping'] = summary.early_stopping_identity(current)
        summary.verify_early_stopping(current)
        for edit in (dict(fold=1), dict(input_fingerprint=dict(groups_hash=43)),
                     dict(early_stopping=dict(current['early_stopping'], method='old'))):
            with pytest.raises(ValueError, match='early stopping'):
                summary.verify_early_stopping(dict(current, **edit))
