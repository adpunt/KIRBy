"""Synthetic passes through the n45 writer, interrupted checkpoints and saved summaries."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.noise import detector_grades, noise_identity
from experiments.noise import n45_detector_grading as n45
from experiments.papers import additional_search, check_noise


@pytest.fixture
def grading(monkeypatch, tmp_path):
    dataset = 'qm9'
    ids = {dataset: 'a' * 64}
    condition = 'grouped_shifted'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n45')
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', json.dumps(noise_identity.hybrid_roles(dataset, {})))
    monkeypatch.setenv(additional_search.REDUCED, json.dumps(dict(datasets=[dataset], records=ids)))
    monkeypatch.delenv('KIRBY_NOISE_CONTROLS', raising=False)
    monkeypatch.delenv(additional_search.EXTRA, raising=False)
    monkeypatch.setattr(n45, 'RESULT_LAYOUT', 'detector_grading_2026-11-02' + check_noise.LAYOUT_SUFFIX)
    path = tmp_path / n45.EXP_ID / f'{dataset}__{condition}.json'
    labels = np.arange(50, dtype=float)
    data = dict(labels=labels, reps={'view': labels[:, None]}, groups=np.arange(50),
                task_type='regression', dataset_name=dataset)
    config = dict(n_splits=5)
    state = SimpleNamespace(calls=[], fail=False, omit=False, missing=False)

    def inputs(*a, **kw):
        available = {m: (labels[kw['train_idx'], None], labels[kw['val_idx'], None])
                     for m in kw['spaces']}
        reasons = {}
        if state.omit:
            available.pop('hybrid__general2')
            reasons['hybrid__general2'] = ('the per-fold general search gave this model fewer '
                                           'than 2 hybrids with distinct features')
        return available, reasons, {}

    original = n45.grade_unit

    def grade(u, *args, **kwargs):
        state.calls.append((u.fold, u.level, u.draw, u.mi))
        if state.fail and (state.fail == 'all' or len(state.calls) == 1):
            raise RuntimeError('interrupted grade')
        return original(u, *args, **kwargs)

    monkeypatch.setattr(n45, 'grade_unit', grade)
    monkeypatch.setattr(n45.nc, 'fit_takes_sample_weight', lambda *a: True)
    monkeypatch.setattr(n45, 'get_model_factories', lambda models, **kw: dict.fromkeys(models, object))
    monkeypatch.setattr(n45, 'fold_model_inputs', inputs)
    monkeypatch.setattr(n45, 'inject_condition', lambda *a, **kw: (labels[kw['train_idx']], None, {}))
    monkeypatch.setattr(n45, 'pass_configurations', lambda *a: (
        {} if state.missing else dict.fromkeys(n45.decided_models(dataset), {'base': ['view']}), data['reps']))
    monkeypatch.setattr(n45.n07, 'fold_similarity_spaces', lambda *a, **kw: ({}, {}, {}))
    monkeypatch.setattr(n45, '_AllSettings', lambda *a: SimpleNamespace(nb={}))
    monkeypatch.setattr(n45, 'ceiling_record', lambda *a: {'label_sd': 0.5})

    def run():
        result = n45._run_one_condition(data, config, tmp_path, dataset, noise_condition=condition)
        result.update(input_fingerprint=n45.input_fingerprint(data, config), result_status='ok')
        path.write_text(json.dumps(result))
        return json.loads(path.read_text())

    def check(summary):
        files = {}
        check_noise._record(files, path)
        check_noise.validate_result(path, dataset, 'n45__' + condition, [0], summary,
                                    reduced_search_ids=ids, first_files=files)
        return files

    state.path, state.ids, state.run, state.check = path, ids, run, check
    return state


def test_no_oracle_grades_survive_a_retry_but_missing_grades_block_review(grading):
    grading.fail = True
    with pytest.raises(ValueError, match='missing or failed detector grade'):
        grading.run()
    first = list(grading.calls)
    assert not grading.path.exists()
    grading.fail = False
    summary = grading.run()
    assert grading.calls == [*first, first[0]]
    assert summary['units_resumed'] == len(first) - 1
    assert summary['units_computed_this_run'] == 1
    assert check_noise.score_count(summary) == 0
    saved = detector_grades.grade_path(grading.path, summary)
    files = grading.check(summary)
    assert set(files) == {grading.path.name, saved.name}
    assert check_noise.files_current(grading.path, files)
    lines = saved.read_bytes().splitlines(keepends=True)
    saved.write_bytes(b''.join(lines[:-1]))
    assert not check_noise.files_current(grading.path, files)
    with pytest.raises(ValueError, match='missing or failed detector grade'):
        grading.check(summary)
    assert noise_identity.reuse_problem(grading.path, 'n45', 'qm9', 'grouped_shifted', summary, grading.ids)
    assert saved.read_bytes() == b''.join(lines[:-1])
    recovered = grading.run()
    assert grading.calls == [*first, first[0], first[0]]
    assert not noise_identity.reuse_problem(grading.path, 'n45', 'qm9', 'grouped_shifted',
                                            recovered, grading.ids)


@pytest.mark.parametrize('kind', ['all', 'search'])
def test_failures_cannot_supply_ceiling_entries(grading, kind):
    grading.fail, grading.missing = kind, kind == 'search'
    with pytest.raises(ValueError, match='missing or failed detector grade'):
        grading.run()
    assert not grading.path.exists()


def test_unavailable_second_hybrid_is_specific_to_one_pass(grading):
    grading.omit = True
    summary = grading.run()
    grading.check(summary)
    assert summary['unavailable_model_inputs']
    assert not grading.run()['units_computed_this_run']
    summary['unavailable_model_inputs'].pop()
    grading.path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='missing or failed detector grade'):
        grading.check(summary)


@pytest.mark.parametrize('change', ['stale', 'missing', 'error', 'empty', 'oracle'])
def test_changed_checkpoint_blocks_a_saved_success(grading, change):
    summary = grading.run()
    saved = detector_grades.grade_path(grading.path, summary)
    lines = saved.read_text().splitlines()
    last = json.loads(lines.pop())
    if change == 'stale':
        last['fingerprint']['input']['groups_hash'] += 1
    elif change == 'empty':
        last['value'] = {}
    elif change == 'error':
        last['value']['error'] = 'model failed'
    elif change == 'oracle':
        last['value']['saved_score_keys'] = ['f' * 64]
    if change != 'missing':
        lines.append(json.dumps(last))
    saved.write_text('\n'.join(lines))
    with pytest.raises(ValueError, match='grade|oracle scores'):
        grading.check(summary)
