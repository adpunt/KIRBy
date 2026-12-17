"""Paper 3 resumes, using only synthetic rows and checkpoints."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.noise import noise_identity as identity
from experiments.noise import n07_remediation as n07, noise_helpers
from experiments.papers import additional_search


def dispatch(monkeypatch, value='first', dataset='toy'):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.delenv(additional_search.EXTRA, raising=False)
    monkeypatch.setenv(additional_search.REDUCED,
                       json.dumps(dict(datasets=[dataset], records={dataset: value})))


@pytest.mark.parametrize('different', ['only_folds', 'noise_hybrid_roles'])
def test_interrupted_or_complete_scores_must_match_folds_and_hybrids(tmp_path, monkeypatch, different):
    from experiments import _shared
    dispatch(monkeypatch, dataset='logd')
    ids = {'logd': 'first'}
    roles = identity.hybrid_roles('logd', {})
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', json.dumps(roles))
    data = {'labels': [0, 1]}
    # The n46 index starts with the outer config, before a condition receives only_folds.
    original = _shared.input_fingerprint(data, {'n_splits': 5})
    assert original['only_folds'] == [0] and original['noise_hybrid_roles'] == roles
    assert original == _shared.input_fingerprint(data, dict(n_splits=5, only_folds=[0]))
    with pytest.raises(ValueError, match='noise folds'):
        _shared.input_fingerprint(data, dict(n_splits=5, only_folds=[2]))
    summary = tmp_path / 'logd__gaussian.json'
    summary.write_text(json.dumps(dict(input_fingerprint=original)))
    partial = tmp_path / 'logd.jsonl'
    identity.bind_scores(partial, ids)
    partial.write_text('saved scores')
    identity.guard_summary(summary, ids)
    identity.bind_scores(partial, ids)
    marker = identity._marker(partial).read_bytes()
    if different == 'only_folds':
        monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '1,2,3,4')
    else:
        monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', json.dumps(dict(roles, hybrid_bits='both')))
    current = _shared.input_fingerprint(data, dict(n_splits=5))
    legacy = dict(original)
    del legacy[different]
    for prior in (original, legacy):
        assert different in _shared.fingerprint_mismatch(prior, current)
        assert different in _shared.fingerprint_mismatch(current, prior)
        summary.write_text(json.dumps(dict(input_fingerprint=prior)))
        with pytest.raises(ValueError, match=different):
            identity.guard_summary(summary, ids)
    with pytest.raises(ValueError, match='folds or hybrid roles'):
        identity.bind_scores(partial, ids)
    assert partial.read_text() == 'saved scores'
    assert identity._marker(partial).read_bytes() == marker


@pytest.mark.parametrize('dataset', ['logd', 'chembl_qsar_fxa', 'chembl_qsar_mpro'])
def test_every_recorded_model_needs_a_hybrid_role(dataset):
    from experiments.decided_grid import decided_models
    roles = identity.hybrid_roles(dataset, {})
    assert set(roles) == {'hybrid_bits', *['hybrid_counts__' + m for m in decided_models(dataset)]}
    assert set(roles.values()) == {'neighbors'}
    assert identity.hybrid_roles(dataset, {'hybrid_roles': {dataset: roles}}) == roles
    for bad in (dict(hybrid_bits='both'), dict(roles, hybrid_bits='other'),
                dict(roles, hybrid_counts__unknown='neighbors')):
        with pytest.raises(ValueError, match='hybrid roles'):
            identity.hybrid_roles(dataset, {'hybrid_roles': bad})


@pytest.mark.parametrize('exp', ['n43', 'n44', 'n45', 'n46', 'n47'])
def test_only_matching_rows_can_resume(tmp_path, monkeypatch, exp):
    dispatch(monkeypatch)
    args = tmp_path, exp + '_example', 'toy', 'gaussian'
    original = n07.RowSink(*args)
    original.write([dict(dataset='toy', model='rf', fold=0)])
    path = Path(original.path)
    before = path.read_bytes()
    identity.check_ids(path, {'toy': 'first'})
    assert n07.RowSink(*args).n_on_disk_at_start == 1
    dispatch(monkeypatch, 'second')
    with pytest.raises(ValueError, match='Stale reduced search'):
        n07.RowSink(*args)
    assert path.read_bytes() == before


def test_unidentified_scores_cannot_be_adopted(tmp_path):
    for name in ('toy.rows.jsonl', 'toy__real_noise_per_row.npz'):
        path = tmp_path / name
        path.write_bytes(b'existing scores')
        with pytest.raises(ValueError, match='Missing'):
            identity.bind_scores(path, {'toy': 'first'})
        assert path.read_bytes() == b'existing scores'
        assert not identity._marker(path).exists()
        marker = identity._marker(path)
        marker.write_text('incomplete')
        with pytest.raises(ValueError, match='unreadable'):
            identity.check_ids(path, {'toy': 'first'})
        assert marker.read_text() == 'incomplete'


def test_nonpapers_rows_unchanged_and_linked_scores_refused(tmp_path, monkeypatch):
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    args = tmp_path, 'n45_example', 'toy', 'gaussian'
    plain = n07.RowSink(*args)
    plain.write([dict(dataset='toy', model='rf', fold=0)])
    assert not identity._marker(plain.path).exists()
    assert n07.RowSink(*args).n_on_disk_at_start == 1
    dispatch(monkeypatch)
    link = tmp_path / 'linked'
    link.symlink_to(plain.path)
    with pytest.raises(ValueError, match='Linked'):
        identity.bind_scores(link, {'toy': 'first'})
    with pytest.raises(ValueError, match='Missing'):
        n07.RowSink(*args)


def test_bad_request_cannot_reach_a_resume(tmp_path, monkeypatch):
    dispatch(monkeypatch, dataset='other')
    with pytest.raises(ValueError, match='toy'):
        n07.RowSink(tmp_path, 'n46_example', 'toy')
    monkeypatch.delenv(additional_search.REDUCED)
    with pytest.raises(ValueError, match='toy'):
        n07.RowSink(tmp_path, 'n45_example', 'toy')
    dispatch(monkeypatch, '')
    with pytest.raises(ValueError, match='verified reduced searches'):
        n07.RowSink(tmp_path, 'n43_example', 'toy')
    assert not list(tmp_path.iterdir())


def test_stale_condition_refused_even_on_forced_rerun(tmp_path, monkeypatch):
    dispatch(monkeypatch)
    exp = 'n44_example'
    path = tmp_path / exp / 'toy__gaussian.json'
    path.parent.mkdir()
    old = json.dumps(dict(input_fingerprint=dict(reduced_search_ids={'toy': 'old'})))
    path.write_text(old)
    with pytest.raises(ValueError, match='stale reduced search'):
        noise_helpers.sweep_conditions(lambda *a, **kw: pytest.fail('started a condition'),
                                       exp, {'labels': [0, 1]}, {}, tmp_path, 'toy',
                                       ['gaussian'], {'force_rerun': True})
    assert path.read_text() == old


def test_n45_interruption_after_injected_grading(tmp_path, monkeypatch):
    from experiments import _shared

    dispatch(monkeypatch)
    data = dict(labels=[0., 1.], task_type='regression')
    config = dict(n_splits=5, models=['rf'])
    monkeypatch.setattr(_shared, 'decided_config', lambda settings, name: settings)
    monkeypatch.setattr(_shared, 'no_startup_searches', lambda *a: {})
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda *a: (data, []))
    def check_write(results, folder, experiment, *args, **kwargs):
        assert experiment == '_precompute_errors'

    monkeypatch.setattr(noise_helpers, 'save_experiment_results', check_write)
    directory = tmp_path / noise_helpers._experiment_full_name('n45')
    directory.mkdir()
    injected = directory / 'toy__gaussian.json'
    record = dict(result_status='ok', result_layout='test__paper3_20261216_v2',
                  input_fingerprint=_shared.input_fingerprint(data, config))
    injected.write_text(json.dumps(record))

    class Resume(Exception):
        pass

    def before_experiment(*args):
        raise Resume

    monkeypatch.setattr(noise_helpers, 'should_skip_experiment', before_experiment)
    options = dict(experiments=['n45'], config=config, rep_names=[], noise_condition='gaussian')
    with pytest.raises(Resume):
        noise_helpers.run_all('toy', str(tmp_path), **options)
    real = directory / 'toy__real_noise.json'
    real.write_text(json.dumps(dict(input_fingerprint=dict(reduced_search_ids={'toy': 'old'}))))
    with pytest.raises(ValueError, match='stale reduced search'):
        noise_helpers.run_all('toy', str(tmp_path), **options)
    assert json.loads(injected.read_text()) == record


def test_n45_real_checkpoints_do_not_cross_searches(tmp_path, monkeypatch):
    from experiments.noise import n45_detector_grading as n45
    import numpy as np

    monkeypatch.setattr(n45, 'get_domain_metric', lambda data: ('rmse', None, True))
    monkeypatch.setattr(n45, 'collect_ground_truths', lambda *a: ([], {}))
    monkeypatch.setattr(n45.n22, '_flag_for_rows',
                        lambda *a: (np.array([1, 0]), None, None))
    monkeypatch.setattr(n45, '_merge_groups', lambda n, arrays: np.arange(n))
    monkeypatch.setattr(n45, '_models_for', lambda *a: ([], [], {}))
    monkeypatch.setattr(n45, 'noise_outer_folds', lambda *a: ([], 5))
    monkeypatch.setattr(n45.n07, 'sweep_settings', lambda *a: [])
    monkeypatch.setattr(n45.n07, 'sweep_ks', lambda: [])
    monkeypatch.setattr(n45.n07, 'sweep_schemes', lambda: [])
    data = dict(labels=np.arange(2), task_type='regression', replicate_groups=[0, 1])
    captured = []

    class StopAtCheckpoint(Exception):
        pass

    def capture(*args, **kwargs):
        captured.append(kwargs['fingerprint'])
        raise StopAtCheckpoint

    monkeypatch.setattr(n45.n07, 'FoldCheckpoint', capture)
    for value in ('first', 'second'):
        dispatch(monkeypatch, value)
        with pytest.raises(StopAtCheckpoint):
            n45.run_real_noise(data, {}, tmp_path, 'toy')
        assert captured[-1]['reduced_search_ids'] == {'toy': value}
    assert captured[0] != captured[1]
