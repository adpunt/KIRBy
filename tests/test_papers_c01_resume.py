"""Recover individual held-out fits without accepting changed views or folds."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.complexity import c01_rep_characterization as c01
from experiments.papers.search_inputs import digest


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv('KIRBY_FORCE_RERUN', raising=False)
    x = np.random.default_rng(24).normal(size=(30, 6))
    y = x[:, 0].copy()
    data = dict(reps={'a': x}, labels=y, groups=np.arange(len(y)), task_type='regression')
    indices = np.arange(len(y))
    folds = [(np.setdiff1d(indices, test), test) for test in np.array_split(indices, 5)]
    state = SimpleNamespace(data=data, folds=folds, calls=0, fail_at=None, version=1, bad=False)

    class Estimator:
        def get_params(self, deep=True):
            return {'version': state.version}

        def fit(self, features, labels):
            state.calls += 1
            if state.fail_at == state.calls:
                raise RuntimeError('fit interrupted')
            self.mean = np.mean(labels)
            return self

        def predict(self, features):
            return np.full(len(features), np.nan if state.bad else self.mean)

    def checkpoint():
        return c01._fit_checkpoint(data, dict(n_splits=5), str(tmp_path), 'logd', 'rmse', True)

    def compute(**changes):
        opts = dict(checkpoint=checkpoint(), view='a', model_name='dummy', view_hash=digest(x))
        opts.update(changes)
        return c01._single_rep_cv_folds(x, y, folds, Estimator,
                                       lambda a, b: np.sqrt(np.mean((a - b) ** 2)), **opts)

    state.checkpoint, state.compute = checkpoint, compute
    return state


def test_first_completed_fits_survive_interruption(example):
    example.fail_at = 3
    with pytest.raises(RuntimeError, match='interrupted'):
        example.compute()
    assert len(example.checkpoint()) == 2
    completed = example.compute()
    assert len(completed) == 5 and example.calls == 6
    assert example.compute() == completed and example.calls == 6
    assert example.compute(checkpoint=None) == completed and example.calls == 11


@pytest.mark.parametrize('change', ['matrix', 'labels', 'groups', 'fold', 'model', 'settings', 'name'])
def test_changed_inputs_never_reuse_an_affected_fit(example, change):
    example.compute()
    options = {}
    if change == 'matrix':
        example.data['reps']['a'][0, 0] += 1
    elif change in ('labels', 'groups'):
        example.data[change][:2] = example.data[change][:2][::-1]
    elif change == 'fold':
        train, held = example.folds[2]
        example.folds[2] = (train[::-1], held)
    elif change == 'model':
        options['model_name'] = 'other'
    elif change == 'settings':
        example.version = 2
    else:
        options['view'] = 'renamed'
    example.compute(**options)
    assert example.calls == (6 if change == 'fold' else 10)


@pytest.mark.parametrize('bad', [dict(held_out_score=np.nan), dict(held_out_score=False),
                                dict(held_out_score=123.25),
                                dict(n_train=999), dict(n_features_fitted=4), dict(fold=3),
                                dict(n_held_out=1), dict(failure='broken')])
def test_invalid_saved_fit_alone_is_repeated(example, bad):
    original = example.compute()
    ck = example.checkpoint()
    key = ck.keys()[0]
    assert ck.put(dict(ck.get(**key), **bad), **key)
    assert example.compute() == original and example.calls == 6
    assert example.compute() == original and example.calls == 6


def test_invalid_fit_and_write_failure_do_not_advance(example, monkeypatch):
    example.bad = True
    with pytest.raises(ValueError, match='Invalid c01 fit'):
        example.compute()
    assert not len(example.checkpoint())
    example.bad = False
    ck = example.checkpoint()
    monkeypatch.setattr(ck, 'put', lambda *args, **kwargs: False)
    with pytest.raises(OSError, match='Could not save'):
        example.compute(checkpoint=ck)
    assert not len(example.checkpoint())


@pytest.mark.parametrize('altered', [np.nan, 0.375])
def test_resume_preserves_the_first_estimate_for_each_view(example, monkeypatch, altered):
    x, y = example.data['reps']['a'], example.data['labels']
    calls = []

    def estimate(*args, **kwargs):
        calls.append(1)
        return 0.5 * len(calls)

    monkeypatch.setattr(c01, 'estimate_mutual_information_knn', estimate)

    def profile():
        return c01._profile_for_view(x, y, 'a', example.checkpoint(), digest(x))

    first = profile()
    assert first['mutual_info'] == 0.5
    first['baselines'] = {'ignored': True}
    saved = profile()
    assert 'baselines' not in saved and saved['mutual_info'] == 0.5 and len(calls) == 1
    ck = example.checkpoint()
    key = ck.keys()[0]
    assert ck.put(dict(ck.get(**key), mutual_info=altered), **key)
    assert profile()['mutual_info'] == 1.0
    x[0, 0] += 1
    assert profile()['mutual_info'] == 1.5


def test_complete_c01_record_from_different_labels_cannot_replace_a_fit(example):
    expected = example.compute()
    ck = example.checkpoint()
    key = ck.keys()[1]
    first = ck.get(**key)
    example.data['labels'][0] += 3
    changed = example.compute()
    assert changed[1] != expected[1]
    assert example.checkpoint().put(first, **key)
    assert example.compute() == changed and example.calls == 11
    assert example.compute() == changed and example.calls == 11
