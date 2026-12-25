"""HER2 scores from artificial predictions in S05, S08 and S10."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _checkpoint, _shared
from experiments.dataset_policy import similarity_objective_undefined
from experiments.papers import her2_results, paper2, selected_features, similarity_scores
from experiments.similarity import (s05_knn_prediction as s05, s08_optimal_dimension as s08,
                                    s10_importance_downstream as s10, similarity_helpers as helpers)


TRAIN = np.array([8, 2, 0, 5, 10, 3, 12, 14, 15])
HELD = np.array([7, 1, 9, 4, 6, 11, 13])
CHANGES = np.array([3, 0, 2, 2, 0, 3, 0])
MODELS = ('first', 'second')
AXES = dict(group='synthetic', metrics=['manhattan'], ks=[5], k_max=5, schemes=['rank'])


class Partial:
    """Use the checkpoint's keys and payloads in memory."""

    def __init__(self):
        self.saved = {}
        self.writes = []

    def done(self, **key):
        return _checkpoint._canon(key) in self.saved

    def get(self, **key):
        return _checkpoint.decode(self.saved[_checkpoint._canon(key)])

    def put(self, value, **key):
        self.writes.append(key)
        self.saved[_checkpoint._canon(key)] = _checkpoint.encode(value)


@pytest.fixture(params=paper2.TZ)
def trial(request, monkeypatch):
    from kirby import hybrid

    task = request.param
    binary = task == 'tz_her2_binary'
    if binary:
        truth = np.array([1, 0, 1, 0, 1, 1, 1])
        # All class predictions agree, even when the rankings are opposite.
        votes = np.array([.2, .1, .3, .1, .4, .2, .3])
        predictions = dict(first=votes, second=.5 - votes)
        shares = np.column_stack((1 - votes, votes))
    else:
        truth = np.array([2, 0, 1, 0, 1, 2, 1])
        votes = np.array([0, 0, 1, 1, 0, 2, 1])
        predictions = dict(first=truth, second=np.roll(truth, 1))
        shares = np.eye(3)[votes]
    labels = np.arange(len(TRAIN) + len(HELD)) % shares.shape[1]
    labels[HELD] = truth
    changes = np.full(len(labels), 9)
    changes[HELD] = CHANGES
    x = np.arange(len(labels), dtype=float)
    counts = np.column_stack((x + 1, x[::-1] + 1))
    data = dict(dataset_name=task, task_type='classification', labels=labels, groups=x.astype(int),
                edit_distances=changes, reps=dict(counts=counts, continuous=counts + .5))
    metric, fn, lower = _shared.get_domain_metric(data)
    assert metric == ('auc' if binary else 'f1_weighted')
    partial = Partial()
    calls = []

    class Model:
        def __init__(self, name):
            self.name = name

        def fit(self, features, y):
            np.testing.assert_array_equal(y, labels[TRAIN])
            calls.append(('fit', self.name))
            return self

        def predict_proba(self, features):
            assert binary and len(features) == len(HELD)
            calls.append(('probabilities', self.name))
            p = predictions[self.name]
            return np.column_stack((1 - p, p))

        def predict(self, features):
            assert not binary and len(features) == len(HELD)
            calls.append(('classes', self.name))
            return predictions[self.name]

    def factories(names, **kwargs):
        return {m: (lambda name=m: Model(name)) for m in names}

    original = helpers.knn_from_lists

    def knn(y, idx, dist, **kwargs):
        if len(idx) == len(TRAIN):
            return original(y, idx, dist, **kwargs)
        assert len(idx) == len(HELD)
        calls.append(('knn', None))
        return shares.argmax(1), shares, np.arange(shares.shape[1])

    def select(*args, **kwargs):
        why = similarity_objective_undefined(task)
        return dict(knn_base=list(data['reps']), distance_hybrid=dict(label='distance', budget=2),
                    unavailable={'similarity_hybrid': why},
                    models={m: dict(base=list(data['reps']), hybrids=[dict(label=m, budget=2)])
                            for m in MODELS})

    def build(data, entry, *, train_idx, val_idx, **kwargs):
        features = data['reps']['continuous']
        return features[train_idx], features[val_idx], dict(importance=np.ones(features.shape[1]))

    def importance(reps, *args, **kwargs):
        return {k: np.ones(v.shape[1]) for k, v in reps.items()}

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.delenv(selected_features.VARIABLE, raising=False)
    monkeypatch.setattr(_checkpoint, 'Checkpoint', lambda *a, **kw: partial)
    monkeypatch.setattr(_shared, 'FULL_BUDGETS', [2])
    monkeypatch.setattr(_shared, 'DISTANCE_BUDGETS', [2])
    monkeypatch.setattr(hybrid, 'compute_feature_importance', importance)
    monkeypatch.setattr(helpers, 'knn_from_lists', knn)
    monkeypatch.setattr(s08, 'knn_from_lists', knn)
    monkeypatch.setattr(s08, 'DATASET_REPS', {task: {'general': list(data['reps'])}})
    monkeypatch.setattr(s08, 'record_id', lambda task: None)
    monkeypatch.setattr(s08, '_at_budget', lambda *a, models, **kw:
                        {m: dict(hybrids=[dict(label=m, budget=2)]) for m in models})
    monkeypatch.setattr(s05, '_summarise', lambda *a: None)
    for module in (s05, s08, s10):
        monkeypatch.setattr(module, 'fold_similarity_selection', select)
        monkeypatch.setattr(module, 'build_fold_entry', build)
        monkeypatch.setattr(module, 'decided_search',
                            lambda *a: dict(budgets=[2], importance_methods=['treeshap']))
        monkeypatch.setattr(module, 'is_decided', lambda *a: True)
        monkeypatch.setattr(module, 'flatten_fold_weights', lambda info: np.ones(2))
    for module in (s05, s08):
        monkeypatch.setattr(module, 'sim_outer_folds', lambda *a: [(TRAIN, HELD)])
        monkeypatch.setattr(module, 'decided_models', lambda *a: MODELS)
        monkeypatch.setattr(module, 'get_model_factories', factories)
        monkeypatch.setattr(module, 'knn_axes', lambda *a: AXES)
    for module in (s05, s10):
        monkeypatch.setattr(module, 'compute_feature_importance', importance)

    def run(module):
        if module is s10:
            models = factories(MODELS)
            fold = s10._run_fold(
                data, task, 0, 1, TRAIN, HELD, models=MODELS, factories=models,
                qrasar_factories=models, axes=AXES, imp_method='treeshap', metric_name=metric,
                metric_fn=fn, lower_is_better=lower, is_clf=True, n_samples=len(labels), ck=partial)
            similarity_scores.s10_fold(task, fold, MODELS, AXES)
            return fold
        args = data, dict(n_splits=1), 'synthetic', task
        if module is s05:
            return s05.run(*args, selection='training')['per_fold'][0]
        return s08.run(*args)['folds'][0]

    def expected(pred):
        scores = {}
        for count in np.unique(CHANGES):
            use = CHANGES == count
            y = truth[use]
            if binary and len(np.unique(y)) == 1:
                scores[str(count)] = dict(n_samples=len(y), heldout_score=None, reason='metric undefined')
            else:
                scores[str(count)] = dict(n_samples=len(y), heldout_score=float(fn(y, pred[use])))
        return scores

    return SimpleNamespace(data=data, run=run, calls=calls, partial=partial,
                           knn=expected(votes), models={m: expected(p) for m, p in predictions.items()})


def test_s05_scores_both_weightings_and_extra_distances_only_on_held_out_molecules(trial):
    fold = trial.run(s05)
    for space in fold['arms'].values():
        for result in space['conditions'].values():
            assert all('by_mutation_count' not in item for item in result['training'])
            for item in result['rows']:
                assert item['by_mutation_count'] == {'score': trial.knn}
    assert trial.calls == [('knn', None)] * 16


def test_s08_models_and_neighbors_keep_separate_scores(trial):
    fold = trial.run(s08)
    spaces = [*fold['neighbour_base'], fold['distance_family']['2']]
    for name, expected in trial.models.items():
        selected = fold['prediction'][name]['2']['hybrids']
        spaces.extend(selected)
        for result in [*fold['prediction_base'][name], *selected]:
            assert result['by_mutation_count'] == {'held_out_score': expected}
    for space in spaces:
        block = space['neighbour']
        assert block['knn_rows'][0]['by_mutation_count'] == {'score': trial.knn}
        assert 'by_mutation_count' not in block['by_distance']['manhattan']
    assert trial.calls.count(('knn', None)) == 5
    check_model_calls(trial, 3)


def test_s10_existing_predictions_only_and_no_training_breakdown(trial):
    fold = trial.run(s10)
    for space in fold['arms'].values():
        for result in space['widths'].values():
            tasks = result['tasks']
            for entries in tasks['weighted_knn'].values():
                assert entries[0]['by_mutation_count'] == {'score': trial.knn}
            q = tasks['qrasar']
            assert q['by_mutation_count'] == trial.models
            assert {item['condition'] for item in q['rows']} == set(s10.CONDITIONS)
            for item in q['rows']:
                assert item['by_mutation_count'] == trial.models
            for screen in q['screen'].values():
                assert all('by_mutation_count' not in item for item in screen['table'])
    assert trial.calls.count(('knn', None)) == 10
    check_model_calls(trial, 15)


def check_model_calls(trial, expected):
    method = 'probabilities' if trial.data['dataset_name'] == 'tz_her2_binary' else 'classes'
    for name in MODELS:
        assert trial.calls.count(('fit', name)) == trial.calls.count((method, name)) == expected


@pytest.mark.parametrize('module', [s05, s08, s10])
def test_restart_checks_ordered_molecules_and_counts_even_when_sizes_match(trial, module):
    changes = trial.data['edit_distances']
    before = her2_results.held_out(changes, HELD)
    assert trial.run(module)['her2_held_out'] == before
    trial.calls.clear()
    trial.partial.writes.clear()
    assert trial.run(module)['her2_held_out'] == before
    assert not trial.calls and not trial.partial.writes

    changes[HELD[:2]] = changes[HELD[:2][::-1]]
    after = her2_results.held_out(changes, HELD)
    assert after != before and after['sizes'] == before['sizes']
    assert trial.run(module)['her2_held_out'] == after
    assert trial.calls
    assert len(trial.partial.writes) == (5 if module is s10 else 1)


@pytest.mark.parametrize('module', [s05, s08, s10])
@pytest.mark.parametrize('missing', ['identity', 'score'])
def test_restart_rejects_incomplete_partial_and_preserves_other_spaces(trial, module, missing):
    trial.run(module)
    partial = trial.partial
    key = partial.writes[0]
    saved = partial.saved.pop(_checkpoint._canon(key))
    if missing == 'identity':
        if module is s10:
            key = dict(key)
            del key['her2_held_out']
        else:
            del saved['her2_held_out']
    elif module is s05:
        del saved['arms']['single_knn1']['conditions']['unweighted']['rows'][0]['by_mutation_count']
    elif module is s08:
        del saved['prediction_base']['first'][0]['by_mutation_count']
    else:
        del saved['widths']['all']['tasks']['qrasar']['rows'][0]['by_mutation_count']['second']
    partial.saved[_checkpoint._canon(key)] = saved
    trial.calls.clear()
    partial.writes.clear()
    trial.run(module)
    assert trial.calls and len(partial.writes) == 1
    if module is s10:
        assert partial.writes[0]['arm'] == 'single_knn1'


@pytest.mark.parametrize('module', [s05, s08, s10])
def test_missing_or_misaligned_mutation_counts_stop_before_scoring(trial, module):
    counts = trial.data.pop('edit_distances')
    for bad in (None, counts[:-1], np.ma.masked_equal(counts, 0)):
        if bad is not None:
            trial.data['edit_distances'] = bad
        with pytest.raises(ValueError, match='HER2'):
            trial.run(module)
    assert not trial.calls and not trial.partial.writes


def test_reordered_molecules_with_identical_counts_cannot_reuse_scores(trial):
    data = trial.data
    task = data['dataset_name']
    record = {'her2_held_out': her2_results.held_out(data['edit_distances'], HELD)}
    helpers.check_held_out_mutations(data, task, HELD, record)
    reordered = HELD.copy()
    reordered[[0, 5]] = reordered[[5, 0]]
    np.testing.assert_array_equal(data['edit_distances'][reordered], CHANGES)
    with pytest.raises(ValueError, match='HER2'):
        helpers.check_held_out_mutations(data, task, reordered, record)


def test_other_tasks_and_independent_runs_keep_their_saved_format(trial, monkeypatch):
    record = {}
    assert helpers.held_out_mutations({}, 'logd', HELD, None, record) is None
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert helpers.held_out_mutations({}, trial.data['dataset_name'], HELD, None, record) is None
    assert not record
