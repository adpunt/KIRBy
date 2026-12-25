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

    def run():
        result = suite.run_all(task, str(tmp_path / 'complexity'), experiments=[key],
                               config=dict(n_splits=5))[key]
        assert 'error' not in result, result.get('traceback')
        return result.get('resumed', False)

    assert not run()
    path = plan.result_file(tmp_path, 'paper2', task, key)

    def read():
        return ledger.PapersLedger(tmp_path).read_result(path, task, 'paper2', key)

    original = read()
    assert run()
    changes = [
        (('prediction_task',), 'logd'),
        (('input_fingerprint', 'dataset'), 'logd'),
        (('input_fingerprint', 'n_splits'), 2),
        (('input_fingerprint', 'reps'), []),
        (('has_computed_results',), False),
        (('error',), 'experiment failed'),
    ]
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
