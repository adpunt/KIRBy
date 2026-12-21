"""Synthetic n44 fits through the real row writer and fold checkpoints."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.noise import d_vs_dprime, noise_helpers, noise_identity
from experiments.noise import n44_detect_and_clean as n44
from experiments.papers import additional_search, check_noise


class InterruptedWrite(BaseException):
    """Stop after a durable score append, before the unit checkpoint."""


@pytest.fixture
def cleanups(tmp_path, monkeypatch):
    ds = 'logd'
    roles = noise_identity.hybrid_roles(ds, {})
    models, spaces = noise_identity.model_inputs(ds, roles)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n44')
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', json.dumps(roles))
    monkeypatch.setenv(additional_search.REDUCED,
                       json.dumps(dict(datasets=[ds], records={ds: 'a' * 64})))
    for key in (additional_search.EXTRA, 'KIRBY_N44_SECOND_RUN', 'KIRBY_N44_CUTOFF_SWEEP',
                'KIRBY_N44_REQUEST_ID', 'KIRBY_CLIFF_SETTINGS',
                'KIRBY_NOISE_CONTROLS', 'KIRBY_NOISE_N_FOLDS',
                'KIRBY_SIMILARITY_SETTINGS', 'KIRBY_PAPER3_SMOKE'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(n44, 'RESULT_LAYOUT', 'three_chains_2026-10-30' +
                        noise_helpers.paper3_layout(n44.EXP_ID))
    assert set(models) == {'dnn', 'svm'} and set(n44.MODEL_INPUTS) == set(spaces)
    index = np.arange(5028)
    groups = index % 2413
    x = np.column_stack([np.sin(index * .02), np.cos(index * .07)])
    labels = x[:, 0] + .2 * x[:, 1]
    data = dict(dataset_name=ds, domain='molecular', task_type='regression',
                labels=labels, groups=groups, reps={'mhg_gnn': x})
    state = SimpleNamespace(calls=[], models=models, spaces=spaces, data=data,
                            interrupt=None, fail_fit=False, fail_search=False,
                            omitted=None, cutoff=None, unavailable={})

    def search(data, dataset, fold, train, n_folds, y):
        entries = {m: dict(base=['mhg_gnn'], recipes={}, unavailable=state.unavailable)
                   for m in models}
        if state.fail_search:
            entries[models[-1]] = None
        return entries, data['reps']

    def inputs(data, dataset, model, entry, *, train_idx, val_idx, spaces, **kw):
        built, unavailable = {}, {}
        for i, space in enumerate(spaces):
            if state.omitted and state.omitted[:2] == (model, space):
                unavailable[space] = state.omitted[2]
            else:
                built[space] = x[train_idx] + .01 * i, x[val_idx] + .01 * i
        return built, unavailable, {}

    def inject(data, dataset, condition, level, draw, *, train_idx, **kw):
        y = labels[train_idx] + level * np.random.default_rng(draw).normal(size=len(train_idx))
        return y, y != labels[train_idx], {}

    def score(dataset, cleaned, X, y, X_va, y_va, *, models, **kwargs):
        if state.fail_fit:
            raise RuntimeError('synthetic fit failure')
        value = float(np.mean(np.abs(y_va - X_va[:, 0])))
        return {models[0]: dict(score_D=value, score_clean=value,
                                score_Dprime=value if cleaned is not None else float('nan'))}

    def unit(u, X, X_va, spaces, sim, targets):
        state.calls.append((u.fold, u.level, u.draw, u.mi))
        keep = np.arange(len(u.y0)) >= int(len(u.y0) * n44.FLAG_SHARES[0])
        cleaned = n44.n42._keep_dict(X, u.y0, keep)
        setting = f'dspace=own|flag_share={n44.FLAG_SHARES[0]:g}'
        u.emit('n44', 'random/remove', setting, n44.n07.NO_NEIGHBOURS,
               cleaned, exempt=bool(u.cliff_sets), rerun_shuffled=lambda seed: cleaned)
        if not u.second_run and not u.cutoff:
            # A declined cleanup still has a row and a score for D.
            u.emit('n44', 'random/rewrite', setting, n44.n07.NO_NEIGHBOURS, None)

    append = d_vs_dprime.append_rows

    def write(path, rows):
        result = append(path, rows)
        if state.interrupt and state.interrupt(rows[0]):
            state.interrupt = None
            raise InterruptedWrite()
        return result

    monkeypatch.setattr(n44, 'pass_configurations', search)
    monkeypatch.setattr(n44, 'fold_model_inputs', inputs)
    monkeypatch.setattr(n44, 'inject_condition', inject)
    monkeypatch.setattr(n44, 'noise_groups_for', lambda data: (groups, 2413, 3 / len(index)))
    monkeypatch.setattr(n44.n07, 'measurement_counts_for_rows', lambda data: None)
    monkeypatch.setattr(n44.n07, 'fold_similarity_spaces', lambda *a, **kw: ({}, {}, {}))
    monkeypatch.setattr(n44.n23, 'correction_targets_cached', lambda *a, **kw: {})
    monkeypatch.setattr(n44.n42, '_Similarity', lambda *a: SimpleNamespace(screen_record=lambda: {}))
    monkeypatch.setattr(n44, 'run_unit', unit)
    monkeypatch.setattr(d_vs_dprime, 'score_d_dprime', score)
    monkeypatch.setattr(d_vs_dprime, 'append_rows', write)

    def run():
        state.calls.clear()
        root = n44.sweep_output(tmp_path)
        return n44._run_one_condition(data, {'n_splits': 5}, root, ds,
                                      noise_condition='gaussian', cutoff=state.cutoff)

    state.run = run
    return state


def _scores(summary):
    path = Path(summary['similarity']['rows_file'])
    rows = list(d_vs_dprime.jsonl_records(path))
    keyed = {d_vs_dprime.row_key(r): r for r in rows}
    assert len(rows) == len(keyed)
    latest = {tuple(r['ckpt_key']): r['value']
              for r in d_vs_dprime.jsonl_records(summary['checkpoint']['units'])}
    assert len(latest) == summary['units_computed_this_run'] + summary['units_resumed']
    for (fold, level, draw, m, space), record in latest.items():
        matches = [k for k, r in keyed.items()
                   if (r['fold'], r['level'], r['draw'], r['model_input']) ==
                   (fold, level, draw, f'{m}:{space}')]
        assert sorted(noise_identity.key_digest(k) for k in matches) == record['saved_score_keys']
        assert record['base_scores'] == {k: keyed[matches[0]][k] for k in ('score_D', 'score_clean')}
    return path, keyed


def test_last_write_and_deleted_row_recover_without_duplicate_scores(cleanups):
    s = cleanups
    s.interrupt = lambda r: r['method'] == 'n44/random/rewrite' and r['model_input'].endswith(':hybrid')
    with pytest.raises(InterruptedWrite):
        s.run()
    interrupted = s.calls[-1]
    summary = s.run()
    assert s.calls[0] == interrupted and summary['units_resumed'] == 1
    assert summary['levels'] == [0., 1.] and len(summary['passes']) == 4
    path, rows = _scores(summary)
    assert len(rows) == 2 * 4 * len(s.models) * len(s.spaces)
    assert any(np.isnan(r['score_Dprime']) for r in rows.values())
    restored = s.run()
    assert not s.calls and restored['summary_by_level'] == summary['summary_by_level']
    raw = path.read_bytes().splitlines(keepends=True)
    missing = json.loads(raw.pop(0))
    path.write_bytes(b''.join(raw))
    recovered = s.run()
    assert s.calls == [(missing['fold'], missing['level'], missing['draw'], missing['model_input'])]
    assert recovered['similarity']['rows_written_this_run'] == 1
    assert _scores(recovered)[1].keys() == rows.keys()
    assert recovered['summary_by_level'] == summary['summary_by_level']


def test_standard_cleanup_writer_and_review_agree(cleanups, tmp_path):
    path = tmp_path / n44.EXP_ID / 'logd__gaussian.json'
    n44.run(cleanups.data, {'n_splits': 5, 'only_folds': [0]}, tmp_path, 'logd',
            noise_condition='gaussian', force_rerun=True)
    summary = json.loads(path.read_text())
    files = {}
    check_noise._record(files, path)
    check_noise.validate_result(path, 'logd', 'n44__gaussian', [0], summary, options={},
                                reduced_search_ids={'logd': 'a' * 64}, first_files=files)
    assert any(str(p).endswith('.units.jsonl') for p in files)
    assert check_noise.files_current(path, files)


def test_failed_search_and_fit_cannot_be_checkpointed(cleanups, tmp_path):
    s = cleanups
    s.fail_search = True
    with pytest.raises(ValueError, match='search failed'):
        s.run()
    assert not s.calls
    s.fail_search = False
    s.fail_fit = True
    with pytest.raises(ValueError, match='synthetic fit failure'):
        s.run()
    failed = s.calls[0]
    assert not list((tmp_path / n44.EXP_ID).glob('*.units.jsonl'))
    s.fail_fit = False
    result = s.run()
    assert s.calls[0] == failed
    assert result['units_resumed'] == 0 and not result['errors']
    _scores(result)


def test_only_genuinely_unavailable_inputs_can_be_skipped(cleanups):
    s = cleanups
    s.omitted = (s.models[0], 'hybrid__general2', 'failed to build')
    with pytest.raises(ValueError, match='failed to build'):
        s.run()
    reason = 'the per-fold general search gave this model fewer than 2 hybrids with distinct features'
    s.omitted = (s.models[0], 'hybrid__general2', reason)
    result = s.run()
    assert result['unavailable_model_inputs'] == [
        dict(key=[0, level, draw, *s.omitted[:2]], reason=reason)
        for level, draw in result['passes']]
    again = s.run()
    assert not s.calls and again['unavailable_model_inputs'] == result['unavailable_model_inputs']
    _scores(again)


def test_search_exceptions_and_undefined_similarity_have_distinct_outcomes(cleanups):
    s = cleanups
    s.unavailable = {'hybrid__distance1': 'the per-fold distance search failed'}
    with pytest.raises(ValueError, match='distance search failed'):
        s.run()
    s.unavailable = {'hybrid_similarity': 'the per-fold similarity search raised ValueError'}
    with pytest.raises(ValueError, match='similarity search raised'):
        s.run()
    s.unavailable = {'hybrid_similarity': 'not run on this dataset: undefined'}
    result = s.run()
    _scores(result)
    assert s.run()['units_resumed'] == result['units_computed_this_run']


def test_selected_cutoff_fold_uses_only_first_hybrid(cleanups, monkeypatch):
    s = cleanups
    s.cutoff = dict(fold=3, conditions=['gaussian'], levels=[.25], cleanups=['remove'])
    monkeypatch.setenv('KIRBY_N44_CUTOFF_SWEEP', json.dumps(s.cutoff))
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '3')
    result = s.run()
    assert result['model_inputs'] == ['hybrid'] and result['folds_run'] == [3]
    path, rows = _scores(result)
    assert 'cutoff_sweep' in path.parts and len(rows) == 3 * len(s.models)
    assert s.run()['units_resumed'] == len(rows) and not s.calls


def test_variant_put_backs_recover_one_missing_control(cleanups, tmp_path, monkeypatch):
    s = cleanups
    spec = tmp_path / 'selection.json'
    spec.write_text(json.dumps(dict(cliff_definitions='all', results=[dict(method='random/remove')])))
    from experiments.cliffs import required, settings
    monkeypatch.setenv('KIRBY_N44_SECOND_RUN', str(spec))
    monkeypatch.setenv('KIRBY_N44_REQUEST_ID',
                       required.n44_request_id(None, json.loads(spec.read_text()), settings.read()))
    monkeypatch.setattr(n44, 'fold_cliff_context', lambda *a, **kw: ('fold', {}, {'fold': 0}))

    def masks(context, stored, wanted, labels, fold, draw):
        index = np.arange(len(labels))
        return [('rule', index == 0, index == 1, 1)], {'unused': 'no pairs'}, [], {}

    monkeypatch.setattr(n44, 'pass_cliff_sets', masks)
    result = s.run()
    path, rows = _scores(result)
    assert 'variant_cleanups' in path.parts and len(rows) == 9 * result['units_computed_this_run']
    raw = path.read_bytes().splitlines(keepends=True)
    at = next(i for i, line in enumerate(raw) if b'random_exempt' in line and b'__shuffled_twin' in line)
    raw.pop(at)
    path.write_bytes(b''.join(raw))
    recovered = s.run()
    assert len(s.calls) == 1 and recovered['similarity']['rows_written_this_run'] == 1
    assert recovered['cliff_definitions_by_fold'] == result['cliff_definitions_by_fold']
    assert _scores(recovered)[1].keys() == rows.keys()
