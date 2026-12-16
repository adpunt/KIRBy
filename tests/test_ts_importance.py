"""The importance methods for per-series and per-time-step views.

What brief section 7 asks of this code, and what each test here reads:

- her two lists, 25 per-series method names and 21 per-time-step names, plus
  the three that make each time step a sample, each one name the search can be
  given, and the default list for a kind being every one of them in both tiers;
- one score per feature, of length `view.shape[-1]`, every score zero or above,
  as the mean absolute attribution over samples and time steps;
- Saliency (signed) giving exactly Saliency (absolute value)'s scores under that
  rule, with both names kept;
- the two networks per kind, trained once per (view, fold, network) and read by
  every method on them;
- a `WindowedView` read a batch at a time, never materialised;
- the 20-minute limit, after which a method keeps no score;
- a method that fails on one network recorded for that network, with its
  scores from the other network kept;
- TIMING (50 segments) with its longest segment capped at the window length;
- the two LRP rules set again before every batch, because captum 0.8.0 deletes
  them when a call ends.

Every test here runs on small random numbers on the CPU. They check that the
code computes what those scripts compute; a score of any of these methods on
real data is not a result and is not checked here.
"""
import os

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('captum')

from kirby.importance import ts_methods as names                   # noqa: E402
from kirby.importance.ts_attribution import (                      # noqa: E402
    ELEM_BUDGET, ScoreAccumulator, batch_getter, feature_scores_on_network,
    store_token, training_mean_baseline, ts_feature_importance,
    ts_feature_importance_scores)
from kirby.importance.ts_deadline import (                         # noqa: E402
    IMPORTANCE_TIMEOUT_SECONDS, Deadline, FailedMethodMemory,
    ImportanceTimeout)
from kirby.importance.ts_networks import (                          # noqa: E402
    AsFeaturesLast, CausalFCNLastStep, MTEXCNN, NetworkStore, TrainedNetwork,
    build_dec02_network, train_ts_network)
from kirby.importance.ts_timing import max_seg_len_for              # noqa: E402
from kirby.models.ts_common import ClassCoding                      # noqa: E402

PER_SERIES = names.INPUT_KIND_PER_SERIES
PER_TIME_STEP = names.INPUT_KIND_PER_TIME_STEP


# ── small data ────────────────────────────────────────────────────────────

def make_view(n_samples=24, n_time_steps=12, n_features=5, n_classes=3,
              seed=0):
    """A (samples, time steps, features) array with classes 1..K, as stored.

    FI-2010's classes are 1, 2 and 3 and LOBench's -1, 0 and 1, so the labels
    here are not 0..K-1 either: a target of -1 would silently explain the last
    class, so the code has to renumber them.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_time_steps, n_features)
                            ).astype(np.float32)
    y = rng.integers(1, n_classes + 1, n_samples)
    groups = np.arange(n_samples) // 4
    return X, y, groups


def fitted(network, X, y, task_type='classification', epochs=2, **extra):
    kind = (PER_SERIES if network in names.NETWORKS_PER_SERIES
            else PER_TIME_STEP)
    return train_ts_network(network, X, y, input_kind=kind,
                            task_type=task_type, epochs=epochs,
                            groups=extra.pop('groups', None),
                            label_horizon=extra.pop('label_horizon', 1),
                            device=torch.device('cpu'), **extra)


# ── her lists ─────────────────────────────────────────────────────────────

def test_her_two_lists_have_25_and_21_names():
    assert len(names.PER_SERIES_NETWORK_METHODS) == 25
    assert len(names.PER_TIME_STEP_NETWORK_METHODS) == 21
    assert len(set(names.PER_SERIES_NETWORK_METHODS)) == 25


def test_per_time_step_list_is_the_per_series_list_without_four():
    missing = (set(names.PER_SERIES_NETWORK_METHODS)
               - set(names.PER_TIME_STEP_NETWORK_METHODS))
    assert missing == {'ts_lrp_epsilon', 'ts_lrp_gamma', 'ts_gradcam_xcm',
                       'ts_gradcam_mtex_cnn'}


def test_the_two_names_she_removed_are_absent():
    """Grad-CAM (last block) and HiResCAM (last block), her "no remove them"."""
    words = ' | '.join(names.HER_NAMES.values())
    assert 'HiResCAM' not in words
    assert 'Grad-CAM (last block)' not in words
    # and so are her other cuts, which were never in these two lists
    assert 'TFSR' not in words and 'TSR' not in words
    assert '300' not in words
    assert 'GradientExplainer' not in words


def test_three_more_names_make_each_time_step_a_sample():
    assert names.FLATTENED_METHODS == ['ts_flat_lightgbm_gain',
                                       'ts_flat_treeshap', 'ts_flat_deeplift']
    assert names.FLATTENED_VECTOR_METHOD['ts_flat_treeshap'] == 'treeshap'
    assert all(names.is_flattened_method(m) for m in names.FLATTENED_METHODS)


def test_the_default_list_is_every_method_for_that_kind_in_both_tiers():
    for kind, total in ((PER_SERIES, 28), (PER_TIME_STEP, 24)):
        full = names.default_importance_methods_for(kind, 'full')
        fast = names.default_importance_methods_for(kind, 'fast')
        assert len(full) == total
        assert fast == full


def test_the_vector_names_are_not_in_these_lists():
    """"These S and T lists are separate from the vector lists.\""""
    from kirby.find_best_hybrid import (DEFAULT_IMPORTANCE_METHODS,
                                        FAST_IMPORTANCE_METHODS)
    vector = set(DEFAULT_IMPORTANCE_METHODS) | set(FAST_IMPORTANCE_METHODS)
    assert not vector & set(names.TS_IMPORTANCE_METHODS)


def test_a_method_needs_a_network_and_there_is_no_default():
    with pytest.raises(ValueError, match='needs a network'):
        names.network_of_method('ts_saliency_abs', PER_SERIES, None)
    assert names.network_of_method('ts_saliency_abs', PER_SERIES,
                                   'fcn_dec02') == 'fcn_dec02'
    with pytest.raises(ValueError, match='runs on'):
        names.network_of_method('ts_saliency_abs', PER_SERIES,
                                'lstm_placeholder')


def test_grad_cam_brings_its_own_network_and_a_flattened_method_takes_none():
    assert names.network_of_method('ts_gradcam_xcm', PER_SERIES, None) == 'xcm'
    assert names.network_of_method('ts_flat_treeshap', PER_SERIES,
                                   None) is None
    with pytest.raises(ValueError, match='takes no network'):
        names.network_of_method('ts_flat_treeshap', PER_SERIES, 'fcn_dec02')


def test_an_lrp_rule_is_refused_on_per_time_step_input():
    with pytest.raises(ValueError, match='not in her per_time_step list'):
        names.parse_method('ts_lrp_epsilon', PER_TIME_STEP)


# ── the store key ─────────────────────────────────────────────────────────

def test_the_store_key_token_separates_the_two_networks():
    first = store_token('ts_saliency_abs', None, input_kind=PER_SERIES)
    X, y, _ = make_view()
    one = fitted('fcn_dec02', X, y)
    other = store_token('ts_saliency_abs', one, input_kind=PER_SERIES)
    assert first != other
    assert other.startswith('ts_saliency_abs@fcn_dec02#')


def test_the_store_key_token_changes_with_every_setting_that_moves_a_score():
    base = dict(input_kind=PER_TIME_STEP, network='lstm_placeholder',
                n_time_steps=20, batch_budget=ELEM_BUDGET, seed=0,
                task_type='regression')
    first = names.importance_key_token('ts_timing_50', **base)
    for changed in (dict(base, n_time_steps=12),
                    dict(base, batch_budget=2 * ELEM_BUDGET),
                    dict(base, seed=1),
                    dict(base, task_type='classification'),
                    dict(base, network_settings={'epochs': 3}),
                    dict(base, captum_version='0.7.0'),
                    dict(base, preprocessing_id='fold3'),
                    dict(base, max_seg_len=12)):
        assert names.importance_key_token('ts_timing_50', **changed) != first


# ── one score per feature ─────────────────────────────────────────────────

def test_the_score_accumulator_is_the_mean_absolute_value_over_time():
    a = torch.tensor([[[1.0, -2.0], [3.0, 4.0]],
                      [[-1.0, 0.0], [1.0, 2.0]]])     # 2 samples, 2 steps, 2
    acc = ScoreAccumulator(2)
    acc.add(a)
    assert np.allclose(acc.scores('test'), [1.5, 2.0])
    assert acc.cells == 4


def test_every_per_time_step_method_gives_one_finite_score_per_feature():
    X, y, groups = make_view()
    store = NetworkStore()
    for method in names.PER_TIME_STEP_NETWORK_METHODS:
        scores = ts_feature_importance(
            X, y, method=method, input_kind=PER_TIME_STEP,
            network='causal_fcn_dec02', task_type='classification',
            network_store=store, epochs=2, groups=groups, label_horizon=1,
            device=torch.device('cpu'), timeout_seconds=None)
        assert scores.shape == (X.shape[-1],), method
        assert np.isfinite(scores).all(), method
        assert (scores >= 0).all(), method


def test_every_per_series_method_gives_one_finite_score_per_feature():
    X, y, groups = make_view(n_samples=20, n_time_steps=16, n_features=4,
                             n_classes=4)
    store = NetworkStore()
    for method in names.PER_SERIES_NETWORK_METHODS:
        # The Grad-CAM pair bring their own network, so the caller names none.
        network = (None if method in names.OWN_NETWORK
                   else 'fcn_placeholder')
        scores = ts_feature_importance(
            X, y, method=method, input_kind=PER_SERIES, network=network,
            task_type='classification', network_store=store, epochs=2,
            groups=groups, device=torch.device('cpu'), timeout_seconds=None)
        assert scores.shape == (X.shape[-1],), method
        assert np.isfinite(scores).all() and (scores >= 0).all(), method


def test_saliency_signed_gives_the_same_scores_as_saliency_absolute():
    """Under the mean absolute rule the two are one number for one number.

    Both names are kept, because she listed both.
    """
    X, y, groups = make_view()
    store = NetworkStore()
    shared = dict(input_kind=PER_TIME_STEP, network='lstm_placeholder',
                  task_type='classification', network_store=store, epochs=2,
                  groups=groups, label_horizon=1,
                  device=torch.device('cpu'), timeout_seconds=None)
    first = ts_feature_importance(X, y, method='ts_saliency_abs', **shared)
    second = ts_feature_importance(X, y, method='ts_saliency_signed', **shared)
    assert np.array_equal(first, second)


def test_a_regression_network_is_explained_at_its_one_output():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((16, 10, 4)).astype(np.float32)
    y = rng.standard_normal(16)
    groups = np.arange(16) // 4
    scores = ts_feature_importance(
        X, y, method='ts_deeplift_zeros', input_kind=PER_TIME_STEP,
        network='causal_fcn_dec02', task_type='regression', epochs=2,
        groups=groups, label_horizon=1, device=torch.device('cpu'),
        timeout_seconds=None)
    assert scores.shape == (4,) and np.isfinite(scores).all()


# ── the networks ──────────────────────────────────────────────────────────

def test_a_network_is_fitted_once_for_every_method_that_reads_it():
    X, y, groups = make_view()
    store = NetworkStore()
    for method in ('ts_saliency_abs', 'ts_input_x_gradient',
                   'ts_deeplift_zeros', 'ts_guided_backprop'):
        ts_feature_importance(
            X, y, method=method, input_kind=PER_TIME_STEP,
            network='causal_fcn_dec02', task_type='classification',
            network_store=store, epochs=2, groups=groups, label_horizon=1,
            device=torch.device('cpu'), timeout_seconds=None)
    assert len(store) == 1
    assert store.names() == ['causal_fcn_dec02']


def test_the_2_december_networks_refuse_to_guess_an_epoch_count():
    X, y, _ = make_view()
    with pytest.raises(ValueError, match='needs epochs'):
        train_ts_network('causal_fcn_dec02', X, y,
                         input_kind=PER_TIME_STEP, task_type='classification',
                         epochs=None, device=torch.device('cpu'))


def test_the_placeholder_network_takes_her_tables_epoch_count():
    """Her FCN table's own value, so the placeholder needs no epoch count."""
    from kirby.models.ts_fcn import FCN_EPOCHS
    assert FCN_EPOCHS == 2000
    X, y, _ = make_view(n_samples=8, n_time_steps=8, n_features=2)
    trained = train_ts_network('fcn_placeholder', X, y,
                               input_kind=PER_SERIES,
                               task_type='classification', epochs=1,
                               device=torch.device('cpu'))
    assert trained.settings['epochs'] == 1
    assert trained.settings['from'] == 'kirby.models.ts_fcn'


def test_the_causal_network_reads_the_windows_last_time_step():
    net = CausalFCNLastStep(3, 2)
    out = net(torch.zeros(4, 3, 20))
    assert tuple(out.shape) == (4, 2)


def test_the_wrapper_turns_a_one_number_output_into_two_axes():
    class OneNumber(torch.nn.Module):
        def forward(self, x):
            return x.mean((1, 2))

    wrapped = AsFeaturesLast(OneNumber(), 'NTF')
    assert tuple(wrapped(torch.zeros(5, 7, 2)).shape) == (5, 1)


def test_the_mtex_cnn_class_builds_down_to_a_window_of_eight_steps():
    net = MTEXCNN(4, 8, 3)
    assert tuple(net(torch.zeros(2, 4, 8)).shape) == (2, 3)


def test_each_network_is_built_with_the_layout_its_scripts_read():
    inner, layout, layer = build_dec02_network('causal_fcn_dec02', 5, 12, 1)
    assert layout == 'NFT' and layer is None
    inner, layout, layer = build_dec02_network('mtex_cnn', 5, 12, 2)
    assert layout == 'NFT' and layer == 'r2'


# ── reading a view a batch at a time ──────────────────────────────────────

def windowed_view(n_entities=4, n_time_steps=30, n_features=3, n_steps=6,
                  seed=1):
    """A `WindowedView` over a small per-time-step panel."""
    from kirby.timeseries import WindowedView
    rng = np.random.default_rng(seed)
    panel = rng.standard_normal((n_entities, n_time_steps, n_features)
                                ).astype(np.float32)
    entity, time_step = [], []
    for e in range(n_entities):
        for t in range(n_steps - 1, n_time_steps):
            entity.append(e)
            time_step.append(t)
    view = WindowedView(panel, np.array(entity), np.array(time_step), n_steps,
                        'present', panel_id='test-panel')
    y = rng.integers(1, 4, view.n_samples)
    groups = np.asarray(time_step)
    return view, y, groups


def test_a_windowed_view_is_read_in_batches_and_never_materialised(monkeypatch):
    view, y, groups = windowed_view()
    calls = {'materialise': 0, 'biggest': 0}
    original = type(view).materialise

    def counted(self, *args, **kwargs):
        calls['materialise'] += 1
        out = original(self, *args, **kwargs)
        calls['biggest'] = max(calls['biggest'], out.shape[0])
        return out

    monkeypatch.setattr(type(view), 'materialise', counted)
    scores = ts_feature_importance(
        view, y, method='ts_integrated_gradients_zeros',
        input_kind=PER_TIME_STEP, network='lstm_placeholder',
        task_type='classification', epochs=2, groups=groups, label_horizon=1,
        device=torch.device('cpu'), batch_budget=6 * 3 * 50 * 2,
        timeout_seconds=None)
    assert scores.shape == (view.shape[-1],)
    assert calls['materialise'] > 1
    assert calls['biggest'] < view.n_samples


def test_the_batch_getter_gives_the_views_own_windows():
    view, _, _ = windowed_view()
    get = batch_getter(view, device=torch.device('cpu'))
    rows = np.array([0, 3, 7])
    got = get(rows).numpy()
    assert got.shape == (3, view.shape[1], view.shape[2])
    assert np.allclose(got, view.take_samples(rows).materialise())


def test_the_training_mean_baseline_is_one_mean_per_window_position():
    X, _, _ = make_view(n_samples=10, n_time_steps=6, n_features=3)
    get = batch_getter(X, device=torch.device('cpu'))
    mean = training_mean_baseline(get, 10, 6, 3, rows=4)
    assert tuple(mean.shape) == (1, 6, 3)
    assert np.allclose(mean.numpy(), X.mean(0, keepdims=True), atol=1e-6)


# ── TIMING ────────────────────────────────────────────────────────────────

def test_timing_50_caps_its_longest_segment_at_the_window():
    """48 is longer than the window of seven of her datasets."""
    assert max_seg_len_for(50, 8) == 8
    assert max_seg_len_for(50, 12) == 12
    assert max_seg_len_for(50, 100) == 48
    assert max_seg_len_for(3, 8) == 8          # 3 segments draw up to T


def test_timing_50_runs_on_a_window_of_eight_time_steps():
    X, y, groups = make_view(n_samples=12, n_time_steps=8, n_features=4)
    scores = ts_feature_importance(
        X, y, method='ts_timing_50', input_kind=PER_TIME_STEP,
        network='causal_fcn_dec02', task_type='classification', epochs=2,
        groups=groups, label_horizon=1, device=torch.device('cpu'),
        timeout_seconds=None)
    assert scores.shape == (4,) and np.isfinite(scores).all()


# ── LRP ───────────────────────────────────────────────────────────────────

def test_both_lrp_rules_run_over_more_than_one_batch():
    """captum 0.8.0 deletes a rule when a call ends, so they are set again.

    On the 2,000-sample check of 2 December the second batch raised
    "Module of type Conv1d has no rule defined" after 102 samples.
    """
    X, y, groups = make_view(n_samples=12, n_time_steps=8, n_features=3,
                             n_classes=2)
    store = NetworkStore()
    for method in ('ts_lrp_epsilon', 'ts_lrp_gamma'):
        scores = ts_feature_importance(
            X, y, method=method, input_kind=PER_SERIES,
            network='fcn_placeholder', task_type='classification',
            network_store=store, epochs=1, groups=groups,
            device=torch.device('cpu'), batch_budget=8 * 3 * 4,
            timeout_seconds=None)
        assert scores.shape == (3,) and np.isfinite(scores).all()


def test_lrp_reads_her_fcn_through_the_module_pooling_wrapper():
    """Her FCN averages over time with a function call, which has no LRP rule.

    The wrapper's own output is her network's output, so only the relevance
    changes.
    """
    from kirby.importance.ts_networks import module_pooled_copy
    X, y, _ = make_view(n_samples=8, n_time_steps=8, n_features=2,
                        n_classes=2)
    trained = fitted('fcn_placeholder', X, y, epochs=1)
    pooled = module_pooled_copy(trained)
    with torch.no_grad():
        batch = torch.from_numpy(X)
        assert torch.allclose(trained.net(batch), pooled.net(batch),
                              atol=1e-5)
    assert pooled.settings['pooling'] == 'module'


# ── the 20-minute limit, and what failed ──────────────────────────────────

def test_her_limit_is_twenty_minutes():
    assert IMPORTANCE_TIMEOUT_SECONDS == 20 * 60


def test_a_deadline_that_has_passed_raises_and_keeps_no_score():
    passed = Deadline(0.0, 'a method')
    with pytest.raises(ImportanceTimeout, match='passed its limit'):
        passed.check()
    assert Deadline(None, 'a method').remaining() == float('inf')


def test_a_method_past_its_limit_gives_no_score():
    X, y, groups = make_view(n_samples=40, n_time_steps=16, n_features=6)
    trained = fitted('causal_fcn_dec02', X, y, groups=groups)
    with pytest.raises(ImportanceTimeout):
        feature_scores_on_network(
            'ts_integrated_gradients_zeros', trained, X, y,
            input_kind=PER_TIME_STEP, device=torch.device('cpu'),
            batch_budget=16 * 6 * 50, timeout_seconds=0.0)


def test_a_failed_method_is_remembered_and_not_run_again():
    memory = FailedMethodMemory()
    assert not memory.has_failed('raw', 'ts_timing_50', 'lstm_placeholder')
    memory.record('raw', 'ts_timing_50', 'lstm_placeholder',
                  ImportanceTimeout('out of time'), 1201.0)
    assert memory.has_failed('raw', 'ts_timing_50', 'lstm_placeholder')
    assert memory.why('raw', 'ts_timing_50',
                      'lstm_placeholder')['timed_out'] is True
    # the other network of the same method is untouched
    assert not memory.has_failed('raw', 'ts_timing_50', 'causal_fcn_dec02')
    assert len(memory.timed_out()) == 1


def test_scores_from_the_other_network_are_kept_when_one_network_fails():
    """"record it as failed for that network ... keep its scores from the
    other network.\""""
    X, y, groups = make_view(n_samples=12, n_time_steps=8, n_features=3)
    memory = FailedMethodMemory()
    shared = dict(method='ts_saliency_abs', input_kind=PER_TIME_STEP,
                  task_type='classification', epochs=2, groups=groups,
                  label_horizon=1, device=torch.device('cpu'),
                  failed=memory)
    out = ts_feature_importance_scores({'raw': X}, y,
                                       network='causal_fcn_dec02',
                                       timeout_seconds=None, **shared)
    assert set(out) == {'raw'}
    with pytest.raises(ImportanceTimeout):
        ts_feature_importance_scores({'raw': X}, y,
                                     network='lstm_placeholder',
                                     timeout_seconds=0.0, **shared)
    assert memory.has_failed('raw', 'ts_saliency_abs', 'lstm_placeholder')
    assert not memory.has_failed('raw', 'ts_saliency_abs', 'causal_fcn_dec02')


def test_a_view_already_failed_is_skipped_and_the_others_still_score():
    X, y, groups = make_view(n_samples=8, n_time_steps=8, n_features=3)
    memory = FailedMethodMemory()
    memory.record('raw', 'ts_saliency_abs', 'causal_fcn_dec02',
                  ImportanceTimeout('out of time'), 1201.0)
    out = ts_feature_importance_scores(
        {'raw': X, 'second': X}, y, method='ts_saliency_abs',
        input_kind=PER_TIME_STEP, network='causal_fcn_dec02',
        task_type='classification', epochs=2, groups=groups, label_horizon=1,
        device=torch.device('cpu'), failed=memory, timeout_seconds=None)
    assert set(out) == {'second'}


# ── each time step as a sample ────────────────────────────────────────────

def test_the_flattened_matrix_repeats_each_label_over_the_window():
    from kirby.importance.ts_flattened import flattened_matrix
    X, y, _ = make_view(n_samples=5, n_time_steps=4, n_features=3)
    matrix, repeated = flattened_matrix(X, y, batch_rows=2)
    assert matrix.shape == (20, 3)
    assert repeated.shape == (20,)
    assert np.allclose(matrix[4:8], X[1])
    assert (repeated[4:8] == y[1]).all()


def test_the_flattened_matrix_reads_a_windowed_view_in_batches():
    from kirby.importance.ts_flattened import flattened_matrix
    view, y, _ = windowed_view(n_entities=3, n_time_steps=20, n_features=2,
                               n_steps=5)
    matrix, repeated = flattened_matrix(view, y, batch_rows=4)
    assert matrix.shape == (view.n_samples * 5, 2)
    assert np.allclose(matrix[:5], view[0])


@pytest.mark.parametrize('method', ['ts_flat_lightgbm_gain',
                                    'ts_flat_treeshap', 'ts_flat_deeplift'])
def test_each_time_step_as_a_sample_scores_the_original_features(method):
    X, y, groups = make_view(n_samples=24, n_time_steps=6, n_features=4)
    scores = ts_feature_importance(
        X, y, method=method, input_kind=PER_TIME_STEP, network=None,
        task_type='classification', groups=groups, run_in_process=False,
        timeout_seconds=None)
    assert scores.shape == (4,)
    assert np.isfinite(scores).all() and (scores >= 0).all()


@pytest.mark.skipif(os.environ.get('KIRBY_SKIP_SUBPROCESS_TESTS') == '1',
                    reason='starting a child process is switched off here')
def test_a_flattened_method_scores_in_a_child_process():
    """Her limit can only be kept by killing the process, so it runs in one."""
    X, y, groups = make_view(n_samples=12, n_time_steps=4, n_features=3)
    scores = ts_feature_importance(
        X, y, method='ts_flat_lightgbm_gain', input_kind=PER_TIME_STEP,
        network=None, task_type='classification', groups=groups,
        run_in_process=True, timeout_seconds=600)
    assert scores.shape == (3,) and np.isfinite(scores).all()


def test_a_flattened_method_renumbers_classes_before_scoring():
    """FI-2010 is coded 1, 2, 3 and LOBench -1, 0, 1."""
    X, _, groups = make_view(n_samples=24, n_time_steps=5, n_features=3)
    y = np.array([-1, 0, 1] * 8)
    coding = ClassCoding(y)
    assert coding.encode(y).min() == 0 and coding.encode(y).max() == 2
    scores = ts_feature_importance(
        X, y, method='ts_flat_deeplift', input_kind=PER_TIME_STEP,
        network=None, task_type='classification', groups=groups,
        run_in_process=False, timeout_seconds=None)
    assert scores.shape == (3,) and np.isfinite(scores).all()


# ── what a caller gets wrong ──────────────────────────────────────────────

def test_a_vector_view_is_refused():
    X, y, _ = make_view()
    with pytest.raises(ValueError, match='neither'):
        ts_feature_importance(X, y, method='ts_saliency_abs',
                              input_kind='vector', network='fcn_dec02')


def test_an_unknown_name_names_the_names():
    with pytest.raises(ValueError, match='is not a per-series'):
        names.check_method('deeplift')


def test_a_network_handed_in_must_be_the_one_asked_for():
    X, y, _ = make_view(n_samples=8, n_time_steps=8, n_features=2)
    trained = fitted('causal_fcn_dec02', X, y)
    with pytest.raises(ValueError, match='handed a'):
        ts_feature_importance(X, y, method='ts_saliency_abs',
                              input_kind=PER_TIME_STEP,
                              network='lstm_placeholder', trained=trained)


def test_scores_wider_than_the_view_are_refused():
    acc = ScoreAccumulator(3)
    with pytest.raises(ValueError, match='features wide'):
        acc.add(torch.zeros(2, 4, 5))
    with pytest.raises(ValueError, match='no sample was explained'):
        ScoreAccumulator(3).scores('test')


def test_a_two_axis_view_is_refused():
    with pytest.raises(ValueError, match='features on the last axis'):
        ts_feature_importance(np.zeros((5, 4), dtype=np.float32),
                              np.arange(5), method='ts_saliency_abs',
                              input_kind=PER_SERIES, network='fcn_dec02',
                              epochs=1)
