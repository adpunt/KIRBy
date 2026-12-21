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


@pytest.mark.parametrize('suite', ['complexity', 'similarity'])
@pytest.mark.parametrize('task', plan.PAPER2_DATASETS)
def test_downstream_lists_and_screening_are_unchanged(suite, task, loads, monkeypatch, tmp_path):
    from experiments import _shared
    from experiments.complexity import complexity_helpers as complexity
    from experiments.similarity import similarity_helpers as similarity

    helper = {'complexity': complexity, 'similarity': similarity}[suite]
    if task == 'herg_ic50':
        # The Paper 2 worker registers these names when the helper is imported.
        monkeypatch.setitem(complexity.DATASET_REPS, task, complexity.DATASET_REPS['herg_ki'])
    if task in plan.PAPER3_DATASETS and suite == 'similarity':
        monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setattr(helper, 'load_data', noise.load_data)
    monkeypatch.setattr(helper, 'save_experiment_results', lambda *a, **k: None)
    monkeypatch.delenv('KIRBY_LOCAL_CACHED_AUGS_ONLY', raising=False)
    observed = []

    class Loaded(Exception):
        pass

    def inspect(data, *args, **kwargs):
        observed.append(data)
        raise Loaded

    monkeypatch.setattr(_shared, 'no_startup_searches', inspect)
    for papers in (False, True):
        if papers:
            monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
        loads.clear()
        with pytest.raises(Loaded):
            helper.run_all(task, str(tmp_path), experiments=['c01' if suite == 'complexity' else 's03'])
        if not papers:
            requests = loads.copy()
    assert loads == [[v for request in requests for v in request]]
    separate, together = observed
    assert list(separate) == list(together)
    for role in ('reps', 'augmentations'):
        old, new = separate.pop(role), together.pop(role)
        if old is None:
            assert new is None
        else:
            assert list(old) == list(new)
            for key, values in old.items():
                np.testing.assert_array_equal(values, new[key])
    for key in separate:
        np.testing.assert_array_equal(together[key], separate[key])


@pytest.mark.parametrize('registered,aug', [(False, ['c']), (True, ['a', 'c'])])
def test_explicit_or_overlapping_views_use_original_requests(registered, aug, loads, monkeypatch):
    from experiments import _shared
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    data, augmentation = _shared.load_experiment_views(
        noise.load_data, 'logd', ['a', 'b'], aug, registered=registered)
    assert loads == [['a', 'b']]
    assert augmentation is None
    assert list(data['reps']) == ['b', 'a']
