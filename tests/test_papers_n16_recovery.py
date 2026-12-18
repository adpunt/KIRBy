"""n47's n16 calculation with synthetic labels and mock searches and fits."""
import hashlib
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.noise import n16_importance_under_noise as n16
from experiments.noise import importance_results, noise_helpers, noise_identity
from experiments.papers import additional_search


class Interrupted(BaseException):
    """Stop immediately after the named durable checkpoint."""


@pytest.fixture
def importance(monkeypatch, tmp_path):
    ds = 'herg_ic50'
    roles = noise_identity.hybrid_roles(ds, {})
    models, _ = noise_identity.model_inputs(ds, roles)
    assert set(models) == {'dnn', 'svm'}
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.setenv('KIRBY_NOISE_CHECKPOINT', '1')
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n47')
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', json.dumps(roles))
    monkeypatch.setenv(additional_search.REDUCED,
                       json.dumps(dict(datasets=[ds], records={ds: 'a' * 64})))
    for key in (additional_search.EXTRA, 'KIRBY_NOISE_CONTROLS', 'KIRBY_NOISE_N_FOLDS',
                'KIRBY_SIMILARITY_SETTINGS', 'KIRBY_PAPER3_SMOKE'):
        monkeypatch.delenv(key, raising=False)

    # Keep the actual measurement count. No model fits on these arrays.
    index = np.arange(12008)
    groups = index % 2401
    x = np.sin(index[:, None] * .01 + np.arange(12)).astype(np.float32)
    data = dict(dataset_name=ds, domain='molecular', task_type='regression',
                labels=x[:, 0] + .2 * x[:, 1], groups=groups,
                reps={'first': x, 'second': x[:, ::-1]})
    out = tmp_path / 'n47_noise_measurements' / 'parts'
    state = SimpleNamespace(models=models, dataset=ds, out=out, failure=None, stop=None,
                            saved=[], calls=[], train_counts=[], originals={}, omit=False,
                            rotate=False)
    real_folds = noise_helpers.noise_outer_folds
    real_save = n16.sx.FoldCheckpoint.save

    def folds(data, config):
        selected, n = real_folds(data, config)
        if state.rotate:
            selected = [(f, np.roll(tr, 1), va) for f, tr, va in selected]
        state.train_counts = [len(tr) for _, tr, _ in selected]
        return selected, n

    def search(*args, **kw):
        assert kw['n_base'] == 1 and kw['require_complete_search'] is True
        choices = {}
        fold = int(kw['fold_i'])
        clean = {}
        for m in models:
            n = 1 if state.omit and m == 'svm' and fold == 2 else 2
            names = ['second', 'first'] if m == 'dnn' and fold == 4 else ['first', 'second']
            choices[m] = {'base': names,
                          'base_detail': {'selected': [{'rep': names[0], 'score': .5},
                                                       {'rep': names[1], 'score': .6}]},
                          'hybrids': [dict(label=f'{m}_{j}', blueprint=j, score_mean=.4)
                                      for j in range(n)]}
            # The clean n47 comparison retains both base names and other spaces.
            spaces = ['hybrid', 'hybrid__general2'][:n] + ['hybrid_bits']
            clean[m] = noise_helpers.configuration_record(
                dict(choices[m], recipes=dict.fromkeys(spaces)))
        state.originals[str(fold)] = dict(n_train=len(kw['train_idx']),
                                          n_held_out=len(index) - len(kw['train_idx']),
                                          configurations=clean)
        if state.failure == 'search':
            choices['svm'] = None
        return choices

    def inject(data, dataset, condition, level, draw, *, train_idx, **kwargs):
        state.draw = draw
        y = data['labels'][train_idx].astype(float)
        if condition == 'censoring':
            changed = np.minimum(y, np.quantile(y, 1. - level))
        else:
            changed = y + level * np.random.default_rng(draw).normal(size=len(y))
        return changed, changed != y, {}

    def build(dataset, train, val, y, bp, groups, model, factory, *args):
        state.calls.append((state.draw, model, bp))
        if state.failure == 'build':
            return None, None, 'synthetic rebuild failure'
        if state.failure == 'empty':
            return train['first'][:, :0], val['first'][:, :0], {}
        cols = np.arange(bp, bp + 10)
        return train['first'][:, cols], val['first'][:, cols], {'first': {'selected_indices': cols}}

    def method(reps, labels, *, method, random_state):
        width = reps['x'].shape[1]
        if state.failure == 'probe' and method == n16._decided_methods(ds)[0][0]:
            raise RuntimeError('synthetic unavailable scorer')
        if len(labels) > 60 and state.failure == ('base' if width == 12 else 'hybrid'):
            raise RuntimeError('synthetic scorer failure')
        return {'x': np.arange(1, width + 1, dtype=float)}

    def save(ckpt, unit, snapshot):
        real_save(ckpt, unit, snapshot)
        state.checkpoint = Path(ckpt.path)
        state.saved.append(unit)
        if state.stop == unit:
            state.stop = None
            raise Interrupted()

    monkeypatch.setattr(n16, 'noise_outer_folds', folds)
    monkeypatch.setattr(n16, 'fold_standard_selection', search)
    monkeypatch.setattr(n16, 'noise_groups_for', lambda d: (groups, 2401, 6 / len(index)))
    monkeypatch.setattr(n16, 'inject_condition', inject)
    monkeypatch.setattr(n16, '_build_hybrid', build)
    monkeypatch.setattr(n16, 'compute_feature_importance', method)
    monkeypatch.setattr(n16.nc, 'cached', lambda dataset, kind, key, fn: fn())
    monkeypatch.setattr(n16.sx.FoldCheckpoint, 'save', save)

    def run(condition='gaussian'):
        state.saved.clear()
        state.calls.clear()
        return n16._run_one_condition(data, dict(n_splits=5), out, ds,
                                      noise_condition=condition,
                                      replicates=1 if condition == 'censoring' else 3)

    state.run = run
    return state


def _validate_as_n47(state, result, condition, folds, draws):
    summary = dict(models=state.models, n_folds=5, folds=state.originals, levels=result['levels'],
                   n16=result)
    path = state.out.parent / f'{state.dataset}__{condition}.json'
    path.write_text(json.dumps(summary, sort_keys=True))
    paths = importance_results.archives(path, state.dataset, condition, draws)
    importance_results.validate_importance(json.loads(path.read_text()), state.dataset,
                                           condition, folds, paths)


def test_first_view_only_and_both_svm_hybrids_at_training_size(importance):
    state = importance
    result = state.run()
    assert result['result_schema'] == n16.PAPERS_RESULT_SCHEMA
    assert result['n_samples'] == 12008
    assert result['n_fit_rows'] == max(state.train_counts) < 10000
    assert result['admission_models'] == state.models == result['models']
    assert result['folds_run'] == [0] and not result['complete']
    assert result['fold_base_reps']['0'] == {'first': state.models}
    assert result['n_replicates'] == 3 and set(result['per_replicate']) == {'0', '1', '2'}
    assert not result['errors'] and not result['importance_methods_unavailable']
    for selection in result['fold_configurations']['0'].values():
        assert selection['base'] == ['first']
        assert selection['base_training_row_scores'] == {'first': .5}
        assert selection['neighbour_spaces'] == ['hybrid', 'hybrid__general2']
    for draw, saved in enumerate(result['vector_files']):
        path = Path(saved)
        assert path.parent == state.out / n16.EXP_FULL_NAME
        assert result['vector_sha256'][str(draw)] == hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as vectors:
            assert sorted(vectors.files) == result['vector_keys'][str(draw)]
            assert not any(key.startswith('base__second__') for key in vectors.files)
            for method in result['importance_methods']:
                assert f'base__first__{method}__gaussian__e0000__f0__r{draw}' in vectors.files
                for slot in ('hybrid1', 'hybrid2'):
                    assert f'hybrid_imp__svm.{slot}__{method}__gaussian__e1000__f0__r{draw}' in vectors.files
    assert not state.checkpoint.exists()
    _validate_as_n47(state, result, 'gaussian', [0], 3)


def test_censoring_and_a_genuinely_absent_second_hybrid(importance, monkeypatch):
    state = importance
    state.omit = True
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '1,2,3,4')
    result = state.run('censoring')
    assert result['folds_run'] == [1, 2, 3, 4]
    assert result['n_fit_rows'] == max(state.train_counts)
    assert result['n_replicates'] == 1 and len(result['vector_files']) == 1
    selection = result['fold_configurations']['2']
    reason = selection['svm']['unavailable']['hybrid__general2']
    assert noise_identity.unavailable_input('hybrid__general2', reason)
    assert result['fold_base_reps']['4'] == {'first': ['svm'], 'second': ['dnn']}
    for by_config in result['per_replicate']['0']['hybrid_importance'].values():
        assert set(by_config) == {'svm.hybrid1', 'svm.hybrid2', 'dnn.hybrid1', 'dnn.hybrid2'}
        for cell in by_config['svm.hybrid2'].values():
            assert [row['fold'] for row in cell['per_fold']] == [1, 3, 4]
    _validate_as_n47(state, result, 'censoring', [1, 2, 3, 4], 1)


@pytest.mark.parametrize('failure, message', [
    ('probe', 'importance methods unavailable'), ('search', 'svm search failed'),
    ('base', 'synthetic scorer failure'), ('hybrid', 'synthetic scorer failure'),
    ('build', 'synthetic rebuild failure'), ('empty', 'invalid hybrid shape')])
def test_errors_never_finish_a_fold(importance, failure, message):
    state = importance
    state.failure = failure
    with pytest.raises((RuntimeError, ValueError), match=message):
        state.run()
    assert not state.saved


def test_required_factory_is_checked_before_an_earlier_fold_is_reused(importance, monkeypatch):
    state = importance
    state.stop = 'r0f0'
    with pytest.raises(Interrupted):
        state.run()
    with monkeypatch.context() as scoped:
        scoped.setattr(n16, 'get_model_factories', lambda *a, **k: {'dnn': lambda: None})
        with pytest.raises(ValueError, match='missing admission models.*svm'):
            state.run()
    result = state.run()
    assert state.saved[0] == 'r0' and {r for r, _, _ in state.calls} == {1, 2}
    assert len(result['vector_files']) == 3


def test_failed_next_draw_keeps_only_the_completed_draw(importance):
    state = importance
    state.stop = 'r0'
    with pytest.raises(Interrupted):
        state.run()
    checkpoint = state.checkpoint.read_bytes()
    state.failure = 'hybrid'
    with pytest.raises(RuntimeError, match='synthetic scorer failure'):
        state.run()
    assert not state.saved and state.checkpoint.read_bytes() == checkpoint
    assert {draw for draw, _, _ in state.calls} == {1}
    state.failure = None
    result = state.run()
    assert state.saved[0] == 'r1f0' and {draw for draw, _, _ in state.calls} == {1, 2}
    _validate_as_n47(state, result, 'gaussian', [0], 3)


def test_linked_archive_is_neither_reused_nor_overwritten(importance):
    state = importance
    state.stop = 'r0'
    with pytest.raises(Interrupted):
        state.run()
    path, = (state.out / n16.EXP_FULL_NAME).glob('*.npz')
    original = path.rename(path.with_suffix('.original'))
    before = original.read_bytes()
    path.symlink_to(original)
    with pytest.raises(ValueError, match='linked vector archive'):
        state.run()
    assert not state.saved and not state.calls
    assert path.is_symlink() and original.read_bytes() == before


@pytest.mark.parametrize('change', ['missing', 'bytes', 'incomplete', 'folds', 'indices'])
def test_bad_or_mismatched_partials_are_rebuilt(importance, monkeypatch, change):
    state = importance
    state.stop = 'r0'
    with pytest.raises(Interrupted):
        state.run()
    path, = (state.out / n16.EXP_FULL_NAME).glob('*.npz')
    if change == 'missing':
        path.rename(path.with_suffix('.missing'))
    elif change == 'bytes':
        old = path.read_bytes()
        path.write_bytes(bytes([old[0] ^ 1]) + old[1:])
    elif change == 'incomplete':
        snapshot = pickle.loads(state.checkpoint.read_bytes())
        snapshot['state']['results']['fold_configurations'].clear()
        state.checkpoint.write_bytes(pickle.dumps(snapshot))
    elif change == 'folds':
        monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '3')
    else:
        state.rotate = True
    result = state.run()
    fold = 3 if change == 'folds' else 0
    assert state.saved[0] == f'r0f{fold}'
    assert result['folds_run'] == [fold] and set(result['fold_configurations']) == {str(fold)}
    assert len(result['vector_files']) == 3
    assert result['vector_sha256']['0'] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_snapshot_hash_survives_pickle_and_tracks_shared_values():
    scores = np.arange(10, dtype=np.float32)[::2]
    shared = {'score': np.float64(.5), 'missing': np.nan, 'scores': scores}
    state = {'results': {'a': shared, 'b': shared}, 'replicate': np.int64(0),
             'rep_block': {
                 ('base', 'gain', 'first', np.float32(0), np.int64(0)): scores,
                 ('hybrid_src', 'dnn.hybrid1', '__all__', 0., 0):
                     [('first', np.int64(1)), ('second', 2)]}}

    def digest(snapshot):
        return n16._snapshot_hash('signature', ['r0f0'], snapshot)

    expected = digest(state)
    restored = pickle.loads(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL))
    assert digest(restored) == expected
    restored['results']['b'] = dict(restored['results']['b'])
    assert digest(restored) == expected
    restored['results']['b']['score'] = .6
    assert digest(restored) != expected


def test_papers_rank_coefficients_keep_ties_and_undefined_values(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    # One concordance, two discordances, one tie in x and two ties in y.
    stats = n16._rank_stats([1, 1, 2, 3], [1, 2, 2, 1], 2)
    for suffix in ('all', 'either_scored', 'both_scored'):
        assert stats['spearman_' + suffix] == pytest.approx(-1 / np.sqrt(18))
        assert stats['kendall_' + suffix] == pytest.approx(-1 / np.sqrt(20))
    assert stats['topk_overlap'] == .5
    for x in ([1, 1, 1], [1, float('nan'), 2]):
        stats = n16._rank_stats(x, [1, 2, 3], 2)
        for method in ('spearman', 'kendall'):
            assert stats[method + '_all'] == stats[method + '_either_scored'] == 0
            assert np.isnan(stats[method + '_both_scored'])
    short = n16._rank_stats([1, 0, 0], [0, 1, 0], 2)
    assert short['n_either_scored'] == 2 and short['n_both_scored'] == 0
    assert np.isnan(short['kendall_either_scored'])
