"""Round trip through the n47 writers, checkpoints and Papers verification."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.noise import c10_noise_robustness as c10
from experiments.noise import d_vs_dprime, noise_helpers, noise_identity
from experiments.noise import n16_importance_under_noise as n16
from experiments.noise import n27_removal_cost_and_propagation as n27
from experiments.noise import n37_noise_budget as n37
from experiments.noise import n47_noise_measurements as n47
from experiments.noise.measurement_scores import check_measurement_scores
from experiments.papers import additional_search, check_noise


class InterruptedWrite(BaseException):
    """Stop between the durable score append and the unit checkpoint."""


@pytest.fixture
def measurements(tmp_path, monkeypatch):
    ds = 'logd'
    ids = {ds: 'a' * 64}
    roles = noise_identity.hybrid_roles(ds, {})
    models, spaces = noise_identity.model_inputs(ds, roles)
    assert set(models) == {'svm', 'dnn'}
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n47')
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', json.dumps(roles))
    monkeypatch.setenv(additional_search.REDUCED, json.dumps(dict(datasets=[ds], records=ids)))
    for key in (additional_search.EXTRA, 'KIRBY_NOISE_CONTROLS', 'KIRBY_NOISE_N_FOLDS',
                'KIRBY_SIMILARITY_SETTINGS', 'KIRBY_PAPER3_SMOKE'):
        monkeypatch.delenv(key, raising=False)
    # The module can have been imported before this worker received its environment.
    monkeypatch.setattr(n47, 'RESULT_LAYOUT', 'n47_2026-11-02' + noise_helpers.paper3_layout(n47.EXP_ID))
    assert set(n47.CONFIGURATION_SPACES) == set(spaces)

    # Synthetic vectors at the LogD sample and group counts exercise its fast_knn levels.
    index = np.arange(5028)
    groups = index % 2413
    matrix = np.column_stack((np.sin(index * .02), np.cos(index * .07)))
    labels = matrix[:, 0] + .2 * matrix[:, 1]
    data = dict(dataset_name=ds, domain='molecular', task_type='regression',
                labels=labels, groups=groups, reps={'mhg_gnn': matrix, 'ecfp4': matrix[:, ::-1]})
    config = dict(n_splits=5)
    state = SimpleNamespace(calls=[], interrupt=None, models=models, spaces=spaces,
                            omit=None, ids=ids, directory=tmp_path / n47.EXP_ID)
    entries = {m: dict(base=['mhg_gnn'], base_detail=dict(selected=[dict(rep='mhg_gnn', score=.5)]),
                       hybrids=[dict(label=f'{m}_{slot}', blueprint=slot, score_mean=.45)
                                for slot in c10.HYBRID_SLOTS],
                       recipes={slot: (slot, 'none') for slot in c10.HYBRID_SLOTS})
               for m in models}

    def inputs(data, dataset, model, entry, *, train_idx, val_idx, spaces, **kwargs):
        built, absent = {}, {}
        for i, space in enumerate(spaces):
            if state.omit == (model, space):
                absent[space] = 'the per-fold general search gave this model fewer than 2 hybrids with distinct features'
                continue
            x = matrix[:, :1] + i * .05
            built[space] = x[train_idx], x[val_idx]
        return built, absent, dict(zip(built, built))

    def predictions(dataset, model, factory, X_tr, y_tr, X_va, **kwargs):
        assert dataset == ds and model in models
        return .7 * X_va[:, 0] + np.mean(y_tr) + .01 * models.index(model)

    def synthetic_noise(y, spec, *, train_idx, **kwargs):
        original = y[train_idx]
        if spec.strategy == 'censoring':
            censored = np.minimum(original, np.quantile(original, .75))
            return censored, censored != original, {}
        assert spec.strategy == 'gaussian'
        draws = np.random.default_rng(spec.noise_seed).normal(size=len(y))
        changed = original + draws[train_idx] * spec.target_effective_noise * np.std(original)
        return changed, changed != original, {}

    # Keep the complete n27, n37 and c10 score loops and real d_vs_dprime rows.
    # All model predictions come from the deterministic arrays above.
    monkeypatch.setattr(n47, 'fold_configurations', lambda *a, **kw: entries)
    monkeypatch.setattr(n47, 'pass_configurations', lambda *a: (entries, data['reps']))
    monkeypatch.setattr(n47, 'fold_model_inputs', inputs)
    monkeypatch.setattr(n47, 'selected_features', lambda *a: [['mhg_gnn', [0]]])
    monkeypatch.setattr(n47, 'noise_groups_for', lambda d: (groups, 2413, 3 / len(index)))
    monkeypatch.setattr(noise_helpers, 'inject_train_labels', synthetic_noise)
    monkeypatch.setattr(n47.nc, 'cached_fit_predict', predictions)
    monkeypatch.setattr(n47.nc, 'cached_oof_predict', lambda ds, x, y, g, **kw: .75 * x[:, 0])
    monkeypatch.setattr(n47.nc, 'cached_scaled', lambda ds, x, tr, va: (x[tr], x[va]))
    monkeypatch.setattr(n47, 'n14_labels_and_repeats', lambda *a: dict(n_samples=len(labels)))
    def hybrid(dataset, train, val, y, slot, *args):
        name = 'mhg_gnn' if slot == 'hybrid' else 'ecfp4'
        return train[name], val[name], {name: dict(selected_indices=np.arange(2))}

    def importance(reps, labels, **kw):
        return {'x': np.arange(1, reps['x'].shape[1] + 1, dtype=float)}

    def inject(data, dataset, condition, level, draw, *, train_idx, **kw):
        original = labels[train_idx]
        if condition == 'censoring':
            changed = np.minimum(original, np.quantile(original, 1. - level))
        else:
            changed = original + level * np.random.default_rng(draw).normal(size=len(train_idx))
        return changed, changed != original, {}

    monkeypatch.setattr(n16, 'fold_standard_selection', lambda *a, **kw: entries)
    monkeypatch.setattr(n16, '_build_hybrid', hybrid)
    monkeypatch.setattr(n16, 'compute_feature_importance', importance)
    monkeypatch.setattr(n16, 'inject_condition', inject)
    monkeypatch.setattr(n16, 'noise_groups_for', n47.noise_groups_for)
    monkeypatch.setattr(n16.nc, 'cached', lambda dataset, kind, key, fn: fn())
    monkeypatch.setattr(c10, 'recipe_movement_fold', lambda *a, **kw: ([], {}))
    monkeypatch.setattr(n37, 'neighbour_table', lambda *a: (None, None))
    monkeypatch.setattr(n37, 'gamma_from_neighbours', lambda *a: dict(intercept=.012345678, negative=False))
    monkeypatch.setattr(n37, 'fold_similarity', lambda *a, **kw: SimpleNamespace(
        _spaces={}, unavailable={}, distance_blocks=lambda *a: (True, len(labels), None)))
    monkeypatch.setattr(n37, 'tail_diagnostics', lambda residuals, **kw: dict(n=len(residuals)))

    def instrument(name):
        original = getattr(n47, name)

        def tracked(*args, **kwargs):
            state.calls.append((name, kwargs.get('model'), kwargs.get('level'), kwargs.get('draw')))
            return original(*args, **kwargs)

        monkeypatch.setattr(n47, name, tracked)

    for name in ('noise_budget_fold', '_n27_fold', 'score_drop_unit'):
        instrument(name)

    append = d_vs_dprime.append_rows

    def write(path, rows):
        count = append(path, rows)
        if state.interrupt and any(state.interrupt(r) for r in rows):
            state.interrupt = None
            raise InterruptedWrite()
        return count

    monkeypatch.setattr(d_vs_dprime, 'append_rows', write)

    def run(condition):
        if condition == n47.CLEAN_SUFFIX:
            result = n47.run_labels_as_delivered(data, config, tmp_path, ds)
        else:
            result = n47._run_one_condition(data, config, tmp_path, ds, noise_condition=condition)
        n47.save_experiment_results(result, tmp_path, n47.EXP_ID, ds,
                                    fingerprint=n47.input_fingerprint(data, config), filename_suffix=condition)
        path = state.directory / f'{ds}__{condition}.json'
        saved = json.loads(path.read_text())
        return path, saved, check_noise.score_file(path, saved)

    def check(path, saved):
        files = {}
        check_noise._record(files, path)
        condition = saved.get('part') or saved['noise_condition']
        check_noise.validate_result(path, ds, 'n47__' + condition, [0], saved,
                                    reduced_search_ids=ids, first_files=files)
        return files

    state.run, state.check = run, check
    return state


def _scores(path):
    rows = list(d_vs_dprime.jsonl_records(path))
    result = {d_vs_dprime.row_key(row): row for row in rows}
    assert len(result) == len(rows)
    return result


def _remove_one(path, method):
    lines = path.read_bytes().splitlines(keepends=True)
    i = next(i for i, line in enumerate(lines) if json.loads(line)['method'] == method)
    path.write_bytes(b''.join(lines[:i] + lines[i + 1:]))


def test_saved_fits_recover_after_interruption_and_loss_of_a_completed_score(measurements):
    state = measurements
    state.interrupt = lambda r: r['method'] == 'n27_removal_cost' and r['draw'] == 2
    with pytest.raises(InterruptedWrite):
        state.run(n47.CLEAN_SUFFIX)
    assert not (state.directory / 'logd__labels_as_delivered.json').exists()
    state.calls.clear()
    clean_path, clean, clean_scores = state.run(n47.CLEAN_SUFFIX)
    assert state.calls == [('_n27_fold', None, None, None)]
    assert clean['rows']['rows_on_disk_at_start'] > 0
    assert clean['folds_run'] == [0] and clean['n_folds'] == 5
    state.check(clean_path, clean)
    fitted = len(state.models) * len(state.spaces)
    clean_rows = _scores(clean_scores)
    assert Counter(r['method'] for r in clean_rows.values()) == {
        'n27_removal_cost': fitted * n27.REPEATS * sum(v < 1 for v in n27.SHARES),
        'n27_move_toward_oof': fitted * len(n27.ALPHAS),
        'n37_model_error': fitted,
        'n37_simex': fitted * len(n37.SIMEX_LAMBDAS) * len(n37.SIMEX_DRAWS),
    }

    state.interrupt = lambda r: r['draw'] == 1 and r['model_input'] == 'hybrid'
    with pytest.raises(InterruptedWrite):
        state.run('gaussian')
    assert not (state.directory / 'logd__gaussian.json').exists()
    state.calls.clear()
    path, summary, scores = state.run('gaussian')
    assert state.calls == [('score_drop_unit', m, 1., d) for d in (1, 2) for m in state.models]
    assert summary['knn_group'] == 'fast_knn' and summary['levels'] == [0., 1.]
    assert summary['draws_per_nonzero_level'] == 3
    assert summary['models'] == state.models and not summary['errors']
    rows = _scores(scores)
    assert len(rows) == fitted * 4
    files = state.check(path, summary)
    assert {path.name, clean_path.name, scores.name, clean_scores.name} <= files.keys()

    _remove_one(clean_scores, 'n37_simex')
    assert not check_noise.files_current(path, files)
    with pytest.raises(ValueError):
        state.check(path, summary)
    assert noise_identity.reuse_problem(clean_path, 'n47', 'logd', n47.CLEAN_SUFFIX, clean, state.ids)
    state.calls.clear()
    _, recovered, _ = state.run(n47.CLEAN_SUFFIX)
    assert state.calls == [('noise_budget_fold', None, None, None)]
    assert recovered['rows']['rows_written_this_run'] == 1
    assert _snapshot(_scores(clean_scores)) == _snapshot(clean_rows)
    state.check(path, summary)

    _remove_one(scores, 'c10_score_drop')
    assert noise_identity.reuse_problem(path, 'n47', 'logd', 'gaussian', summary, state.ids)
    state.calls.clear()
    _, recovered, _ = state.run('gaussian')
    assert state.calls == [('score_drop_unit', state.models[0], 0., 0)]
    assert recovered['rows']['rows_written_this_run'] == 1
    assert _snapshot(_scores(scores)) == _snapshot(rows)
    state.check(path, recovered)
    state.calls.clear()
    for condition in (n47.CLEAN_SUFFIX, 'gaussian'):
        file, saved, _ = state.run(condition)
        assert not saved['rows']['rows_written_this_run']
        state.check(file, saved)
    assert not state.calls


def _snapshot(rows):
    # Measurement rows contain NaN for a treatment which does not apply.
    return {key: json.dumps(row, sort_keys=True) for key, row in rows.items()}


def test_timeout_before_summary_reuses_verified_importance(measurements, monkeypatch):
    state = measurements
    with monkeypatch.context() as scoped:
        def stop(*args, **kwargs):
            raise InterruptedWrite()
        scoped.setattr(n47, 'save_experiment_results', stop)
        with pytest.raises(InterruptedWrite):
            state.run('censoring')

    def no_build(*args, **kwargs):
        raise AssertionError('already saved n16 vectors')

    monkeypatch.setattr(n16, '_build_hybrid', no_build)
    path, summary, _ = state.run('censoring')
    assert state.check(path, summary)


def test_missing_or_changed_vectors_block_verification_and_reuse(measurements, monkeypatch):
    from experiments.noise import importance_results
    state = measurements
    path, summary, _ = state.run('censoring')
    assert summary['draws_per_nonzero_level'] == summary['n16']['n_replicates'] == 1
    reads = []
    digest = importance_results.archive_sha256
    monkeypatch.setattr(importance_results, 'archive_sha256',
                        lambda path: reads.append(path) or digest(path))
    files = state.check(path, summary)
    vector, = map(Path, summary['n16']['vector_files'])
    assert state.check(path, summary) == files
    assert reads == [vector]
    altered = json.loads(path.read_text())
    altered['n16']['vector_keys']['0'].pop()
    with pytest.raises(ValueError, match='n16 missing or unexpected vectors'):
        state.check(path, altered)
    relative = str(vector.relative_to(path.parent))
    assert relative in files and check_noise.files_current(path, files)
    assert not check_noise.files_current(path, {key: v for key, v in files.items() if key != relative})
    vector.write_bytes(vector.read_bytes()[:-25])
    assert not check_noise.files_current(path, files)
    with pytest.raises(ValueError, match='n16 changed vector'):
        state.check(path, summary)
    assert noise_identity.reuse_problem(path, 'n47', 'logd', 'censoring', summary, state.ids)
    _, recovered, _ = state.run('censoring')
    state.check(path, recovered)
    vector.unlink()
    assert noise_identity.reuse_problem(path, 'n47', 'logd', 'censoring', recovered, state.ids)


def test_missing_second_hybrid_needs_a_reason_for_each_affected_pass(measurements):
    state = measurements
    state.omit = state.models[-1], 'hybrid__general2'
    _, summary, scores = state.run('gaussian')
    excluded = summary['unavailable_by_pass']
    assert {tuple(item['key']) for item in excluded} == {
        (0, *state.omit, level, draw) for level, draw in check_noise.expected_passes(summary)}

    def checked():
        return list(check_measurement_scores(d_vs_dprime.jsonl_records(scores), summary,
                                             'logd', 'gaussian', [0]))

    assert len(checked()) == 4 * (len(state.models) * len(state.spaces) - 1)
    first = excluded.pop(0)
    with pytest.raises(ValueError, match='Missing n47 scores'):
        checked()
    excluded.append(dict(first, reason='build failed'))
    with pytest.raises(ValueError, match='Invalid n47 exclusion'):
        checked()
