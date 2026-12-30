"""Read the saved Paper 2 results both through the ledger and on restart."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _shared, dataset_policy  # noqa: F401
from experiments.complexity import c01_rep_characterization as c01
from experiments.complexity import c04_importance_as_metric as c04
from experiments.complexity import complexity_helpers as suite
from experiments.papers import ledger, plan, training_views
from test_papers_paper2_inputs import early_run


@pytest.mark.parametrize('key', ['c01', 'c04'])
def test_restart_checks_the_saved_scores(tmp_path, monkeypatch, key):
    task, view = 'herg_ki', 'ecfp4'
    early_run(tmp_path, task)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    x = np.random.default_rng(12).normal(size=(50, 3))

    class Features:
        def vocabulary(self, train):
            return [0, 1, 2] if 0 in train else [0, 1]

        def view(self, train):
            return x[:, self.vocabulary(train)]

    learned = 'graph_kernel'
    reps = {view: x, learned: training_views.TrainingView(learned, Features(), 'synthetic', x.shape)}
    monkeypatch.setitem(suite.DATASET_REPS, task, dict(general=list(reps), augmentation=[]))
    data = dict(reps=reps, dataset_name=task, labels=x[:, 0], groups=np.arange(len(x)),
                task_type='regression', domain='molecular')
    monkeypatch.setattr(_shared, 'load_experiment_views', lambda *a, **kw: (data, {}))

    class Predictor:
        def get_params(self, deep=True):
            return {}

        def fit(self, features, labels):
            self.mean = np.mean(labels)

        def predict(self, features):
            return np.full(len(features), self.mean)

    monkeypatch.setattr(c01, 'get_model_factories', lambda models, **kw: {m: Predictor for m in models})
    # Uniform weights deliberately give ties with the unweighted comparison.
    monkeypatch.setattr(c04, 'compute_feature_importance',
                        lambda views, labels, method: {v: np.ones(a.shape[1]) for v, a in views.items()})

    def run(*, force=False):
        result = suite.run_all(task, str(tmp_path / 'complexity'), experiments=[key],
                               config=dict(n_splits=5), force_rerun=force)[key]
        assert 'error' not in result, result.get('traceback')
        return result.get('resumed', False)

    assert not run()
    path = plan.result_file(tmp_path, 'paper2', task, key)

    def read():
        return ledger.PapersLedger(tmp_path).read_result(path, task, 'paper2', key)

    original = read()
    assert run()
    from experiments._checkpoint import Checkpoint
    with monkeypatch.context() as patch:
        patch.setattr(Checkpoint, 'get', lambda *a, **k: pytest.fail('used a fit on a forced rerun'))
        assert not run(force=True)
        assert not run(force=True)
    assert run()
    # Changing one fixed feature leaves the widths, labels and groups intact.
    reps[view] = x.copy()
    reps[view][0, 1] += 1
    assert not run()
    assert run()
    # The learned view alone changes. Its vocabulary still has the same width.
    prior = x[1, 1]
    x[1, 1] += 1
    assert not run()
    assert run()
    x[1, 1] = prior
    reps[view] = x
    assert not run()
    assert run()
    # An old report with no record of the actual features cannot skip this check.
    legacy = deepcopy(original)
    (legacy['_meta'] if key == 'c01' else legacy).pop('direct_inputs')
    path.write_text(json.dumps(legacy))
    assert not run()
    assert run()
    changes = [
        (('prediction_task',), 'logd'),
        (('input_fingerprint', 'dataset'), 'logd'),
        (('input_fingerprint', 'n_splits'), 2),
        (('input_fingerprint', 'reps'), []),
        (('has_computed_results',), False),
        (('error',), 'experiment failed'),
    ]
    evidence = ('_meta', 'direct_inputs') if key == 'c01' else ('direct_inputs',)
    changes.extend([
        (evidence, None),
        (evidence + ('views_sha256', view), 'invalid'),
        (evidence + ('splits', 1, 'heldout_sha256'), None),
        (evidence + ('splits',), []),
    ])
    if key == 'c01':
        model = original['_meta']['models_fitted'][0]
        unavailable = deepcopy(original)
        unavailable[view]['mutual_info'] = unavailable[view]['intrinsic_dim']['mle'] = None
        path.write_text(json.dumps(unavailable))
        assert read()[view]['mutual_info'] is None
        assert run()
        changes.extend([
            ((view, 'baselines', model, 'fold_scores'), []),
            ((view, 'baselines', model, 'per_fold', 1, 'held_out_score'), None),
            ((view, 'intrinsic_dim'), {}),
            ((view, 'effective_rank'), None),
            ((view, 'effective_rank'), False),
            ((view, 'mutual_info_n_rows'), 1),
            ((learned, 'profiles_by_fold', 1, 'profile', 'mutual_info_n_rows'), len(x)),
        ])
    else:
        method = original['importance_methods'][0]
        sim = ('methods', method, 'similarity')
        changes.extend([
            (('methods', method), None),
            (sim, True),
            (sim + ('shuffled_dataset_metric_per_shuffle_per_fold',), 3),
            (sim + ('weighted_dataset_metric_per_fold',), True),
            (sim + ('weighted_dataset_metric_per_fold',), []),
            (sim + ('shuffled_dataset_metric_per_shuffle_per_fold', 1), []),
            (sim + ('weighted_dataset_metric',), 999.),
            (sim + ('shuffled_dataset_metric_per_shuffle',), []),
            (sim + ('weighted_r2_per_fold',), []),
            (sim + ('error',), 'fit failed'),
            (('per_fold', 1, 'n_train_rows'), 1),
            (('per_fold', 1, 'held_out_dataset_metric'), {}),
        ])

    accepted = []
    for fields, value in changes:
        bad = deepcopy(original)
        obj = bad
        for field in fields[:-1]:
            obj = obj[field]
        obj[fields[-1]] = value
        path.write_text(json.dumps(bad))
        try:
            read()
        except ValueError:
            continue
        accepted.append(fields)
    assert not accepted
    assert not run()
    assert read()['result_status'] == 'ok'
    assert run()

def test_c04_resumes_only_the_verified_training_calculations(tmp_path, monkeypatch):
    """An interruption while computing importance must leave earlier folds reusable."""
    from experiments._checkpoint import experiment_sidecar
    from kirby.find_best_hybrid import DEFAULT_IMPORTANCE_METHODS

    task = 'herg_ki'
    early_run(tmp_path, task)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    ids = np.arange(50)
    folds = [(np.setdiff1d(ids, val), val) for val in np.array_split(ids, 5)]
    monkeypatch.setattr(c04, 'nested_cv_outer_folds', lambda *args: folds)
    x = np.random.default_rng(231).normal(size=(len(ids), 3)).astype(np.float32)

    class Features:
        offset = 0.

        def vocabulary(self, train):
            return [0, 1, 2] if 0 in train else [0, 1]

        def view(self, train):
            values = x[:, self.vocabulary(train)]
            if 0 not in train:
                values[11, 0] += self.offset
            return values

    table = Features()
    reps = {'ecfp4': x.copy(), 'graph_kernel': training_views.TrainingView(
        'graph_kernel', table, 'synthetic', x.shape)}
    monkeypatch.setitem(suite.DATASET_REPS, task, dict(general=list(reps), augmentation=[]))
    data = dict(reps=reps, dataset_name=task, labels=np.sin(ids), groups=ids.copy(),
                task_type='regression', domain='molecular')
    methods = list(DEFAULT_IMPORTANCE_METHODS)
    config = dict(n_splits=5, importance_methods=methods)
    output = tmp_path / 'complexity'
    saved = Path(experiment_sidecar(output, 'c04_importance_as_metric', task))
    calls = []
    interrupt = True

    def importance(views, y, method):
        if interrupt and len(calls) == len(methods) + 1:
            raise KeyboardInterrupt
        calls.append(method)
        return {name: np.abs(values.mean(axis=0)) + methods.index(method)
                for name, values in views.items()}

    monkeypatch.setattr(c04, 'compute_feature_importance', importance)

    def run():
        result = c04.run(data, config, str(output), task)
        return json.dumps(_shared.convert_numpy(result), sort_keys=True)

    with pytest.raises(KeyboardInterrupt):
        run()
    first = saved.read_bytes()
    assert len(first.splitlines()) == len(methods) + 2
    interrupt = False
    resumed = run()
    assert calls == methods * len(folds)
    assert saved.read_bytes().startswith(first)
    calls.clear()
    assert run() == resumed and not calls

    # Swapping two valid arrays of the same width must invalidate both.
    lines = [json.loads(line) for line in saved.read_text().splitlines()]
    lines[1]['payload'], lines[2]['payload'] = lines[2]['payload'], lines[1]['payload']
    lines[-1]['payload'] = {'scores': [0.]}
    saved.write_text(''.join(json.dumps(line) + '\n' for line in lines))
    assert run() == resumed
    assert calls == [methods[0], methods[1], methods[-1]]
    calls.clear()
    assert run() == resumed and not calls

    # Same vocabulary and width, different fitted values on one fold.
    table.offset = 1.
    assert run() != resumed and calls == methods
    for values in [reps['ecfp4'], data['labels'], data['groups']]:
        calls.clear()
        values.flat[0] += 1
        run()
        assert calls == methods * len(folds)
    calls.clear()
    folds[2], folds[3] = folds[3], folds[2]
    run()
    assert calls == methods * len(folds)

    # No earlier scores in this directory. Compare every saved number with the restart.
    output = tmp_path / 'fresh'
    table.offset = 0.
    reps['ecfp4'] = x.copy()
    data.update(labels=np.sin(ids), groups=ids.copy())
    folds[2], folds[3] = folds[3], folds[2]
    calls.clear()
    assert run() == resumed
    assert calls == methods * len(folds)

def test_forced_rerun_never_reuses_old_values_if_the_file_cannot_move(tmp_path, monkeypatch):
    from experiments import _checkpoint

    def open_scores(*, force=False):
        return _checkpoint.experiment_checkpoint(
            tmp_path, 'c04_importance_as_metric', 'herg_ki', {'inputs': 1}, force_rerun=force)

    first = open_scores()
    assert first.put({'score': 0.5}, fold=0)
    assert open_scores().done(fold=0)
    previous = Path(first.path).read_bytes()
    with monkeypatch.context() as patch:
        def blocked(*args):
            raise PermissionError

        patch.setattr(_checkpoint.os, 'replace', blocked)
        with pytest.raises(OSError, match='fresh calculation'):
            open_scores(force=True)
    assert Path(first.path).read_bytes() == previous
    assert not open_scores(force=True).done(fold=0)


@pytest.mark.parametrize('change', ['labels', 'groups', 'features', 'split', 'task'])
def test_c04_same_width_importance_from_another_run_is_never_reused(tmp_path, monkeypatch, change):
    """A valid result for a different input can have the same fold, method and widths."""
    ids = np.arange(30)
    folds = [(np.setdiff1d(ids, val), val) for val in np.array_split(ids, 5)]
    reps = {'ecfp4': np.random.default_rng(12).normal(size=(len(ids), 3))}
    data = dict(reps=reps, labels=np.sin(ids), groups=ids.copy(), task_type='regression')
    task = 'herg_ki'
    method = 'lightgbm_gain'
    calls = []

    def importance(views, y, method):
        calls.append(method)
        return {'ecfp4': np.abs(views['ecfp4'].T @ y)}

    monkeypatch.setattr(c04, 'compute_feature_importance', importance)

    def run(directory):
        inputs = training_views.direct_inputs(reps, folds, data)
        ck = c04._importance_checkpoint(directory, task, data, {}, inputs, force_rerun=False)
        scores = c04._compute_fold_importance(
            reps, data['labels'], folds, [method], checkpoint=ck)
        return ck, scores

    original, _ = run(tmp_path / 'original')
    if change in ('labels', 'groups'):
        data[change][0] += 1
    elif change == 'features':
        reps['ecfp4'][0, 1] += 1
    elif change == 'split':
        folds[1], folds[2] = folds[2], folds[1]
    else:
        task = 'logd'
    other, expected = run(tmp_path / 'other')
    key = original.keys()[1]
    assert key == other.keys()[1]
    assert other.put(original.get(**key), **key)
    calls.clear()
    for _ in range(2):
        _, actual = run(tmp_path / 'other')
        assert calls == [method]
        for item, values in expected.items():
            np.testing.assert_array_equal(actual[item], values)
