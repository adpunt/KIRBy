"""Check the order and contents of the general and augmentation views independently."""
import numpy as np
import pytest

from experiments.noise import noise_helpers as noise
from experiments.papers import plan


@pytest.fixture
def loads(monkeypatch):
    requests = []

    def load(name, rep_preset, rep_names):
        assert rep_preset == 'all'
        requests.append(list(rep_names))
        # Some loaders return ordinary views before mutation-specific views.
        # Return a different order from the request for both kinds of view.
        reps = {key: np.array([[sum(key.encode())], [np.nan], [-1.]])
                for key in reversed(rep_names)}
        return dict(dataset_name=name, reps=reps, labels=np.arange(3),
                    groups=np.array([2, 0, 2]), input_kind='vector')

    monkeypatch.setattr(noise, 'load_data', load)
    monkeypatch.delenv('KIRBY_SEARCH_REPS_EXCLUDE', raising=False)
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    return requests


@pytest.mark.parametrize('task,excluded', [
    *((name, ()) for name in plan.PAPER2_DATASETS),
    *((name, plan.REPS_EXCLUDED_REPS) for name in plan.PRETRAINING_DATASETS),
])
def test_registered_views_match_separate_loads(task, excluded, loads, monkeypatch, tmp_path):
    from kirby.registry import require

    assert require(task).input_kind == 'vector'
    monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', ','.join(excluded))
    separate, names = noise.load_noise_data(task)
    requests = loads.copy()
    loads.clear()
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    together, general = noise.load_noise_data(task)
    assert loads == [[key for request in requests for key in request]]
    assert not set(loads[0]).intersection(excluded)
    assert general == names
    assert together.keys() == separate.keys()
    for role in ('reps', 'augmentations'):
        old, new = separate.pop(role), together.pop(role)
        if old is None:
            assert new is None
            continue
        assert list(new) == list(old)
        for key, values in old.items():
            np.testing.assert_array_equal(new[key], values)
            assert new[key][1, 0] == 0.
    for key in separate:
        np.testing.assert_array_equal(together[key], separate[key])


def test_explicit_views_keep_separate_requests(loads, monkeypatch, tmp_path):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    names = ['mhg_gnn', 'ecfp4']
    data, returned = noise.load_noise_data('logd', rep_names=names)
    aug = noise.DATASET_REPS['logd']['augmentation']
    assert loads == [names, aug]
    assert returned == names
    assert list(data['reps']) == names[::-1]
    assert list(data['augmentations']) == aug[::-1]


def test_unregistered_task_keeps_separate_requests(loads, monkeypatch, tmp_path):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setitem(noise.DATASET_REPS, 'standalone', dict(general=['a'], augmentation=['b']))
    noise.load_noise_data('standalone')
    assert loads == [['a'], ['b']]
