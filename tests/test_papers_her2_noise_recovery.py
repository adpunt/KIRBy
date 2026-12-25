"""Verify HER2 scores from actual noise writers on small artificial folds."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_paper3_noise_mutations import HELD, trial, n43, n44  # noqa: F401
from experiments.papers import check_noise, her2_results as her2, review_fold0


def _read(summary, source, dataset, exp):
    path = source.parent / f'{dataset}__uniform.json'
    assert check_noise.score_file(path, summary) == source
    saved = dict(summary, input_fingerprint=dict(labels_hash=1, groups_hash=2, n_splits=5))
    return list(review_fold0._records(path, dataset, exp, 'uniform', saved, True, [2]))


def _file(summary, worker):
    return Path(summary['rows' if worker is n43 else 'similarity']['rows_file'])


def _edit(data, kind):
    changed = deepcopy(data)
    if kind == 'missing':
        changed.pop('by_mutation_count')
    elif kind == 'changed_total':
        changed['n_val'] += 1
    elif kind == 'wrong_test_samples':
        changed['sample_mutations_sha256'] = 'a' * 64
    elif kind == 'same_total':
        scores = changed['by_mutation_count']['untreated']
        scores['2']['n_samples'] += 1
        scores['3']['n_samples'] -= 1
    elif kind == 'dropped':
        changed['by_mutation_count']['clean'] = None
    elif kind == 'treated':
        changed['by_mutation_count']['treated'] = None
    elif kind == 'missing_all':
        changed['score_D'] = None
    elif kind == 'nonfinite':
        changed['by_mutation_count']['clean']['0']['heldout_score'] = float('inf')
    return changed


@pytest.mark.parametrize('worker', [n43, n44])
def test_her2_report_checks_every_score_and_independent_fold_size(trial, worker):
    summary = trial.write(worker)
    exp = 'n43' if worker is n43 else 'n44'
    source = _file(summary, worker)
    records = _read(summary, source, trial.ds, exp)
    assert records[0]['n_val'] == len(HELD)
    assert summary[her2.FIELD]['2'] == her2.held_out(trial.data['edit_distances'], HELD)
    original = source.read_bytes()
    for kind in ('missing', 'changed_total', 'wrong_test_samples', 'same_total', 'dropped',
                 'treated', 'missing_all', 'nonfinite'):
        lines = original.splitlines(keepends=True)
        lines[0] = (json.dumps(_edit(json.loads(lines[0]), kind)) + '\n').encode()
        source.write_bytes(b''.join(lines))
        with pytest.raises(ValueError, match='HER2'):
            _read(summary, source, trial.ds, exp)
    source.write_bytes(original)
    for key in ('folds', her2.FIELD):
        bad = deepcopy(summary)
        bad[key]['2']['n_val'] += 1
        with pytest.raises(ValueError, match='HER2'):
            _read(bad, source, trial.ds, exp)


@pytest.mark.parametrize('worker', [n43, n44])
def test_changed_held_out_assignments_prevent_reuse_without_overwriting(trial, worker):
    summary = trial.write(worker)
    source = _file(summary, worker)
    before, calls = source.read_bytes(), list(trial.calls)
    d = trial.data['edit_distances']
    d[HELD[:2]] = d[HELD[:2][::-1]]
    with pytest.raises(ValueError, match='HER2'):
        trial.write(worker)
    assert source.read_bytes() == before and trial.calls == calls


@pytest.mark.parametrize('worker', [n43, n44])
def test_duplicate_scores_stop_a_restart_before_fitting(trial, worker):
    source = _file(trial.write(worker), worker)
    lines = source.read_bytes().splitlines(keepends=True)
    original = b''.join([*lines, lines[0]])
    source.write_bytes(original)
    calls = list(trial.calls)
    with pytest.raises(ValueError, match='Repeated HER2'):
        trial.write(worker)
    assert source.read_bytes() == original and trial.calls == calls


@pytest.mark.parametrize('worker', [n43, n44])
def test_old_scores_without_groups_are_preserved_and_never_accepted(trial, worker):
    source = _file(trial.write(worker), worker)
    lines = source.read_bytes().splitlines(keepends=True)
    lines[0] = (json.dumps(_edit(json.loads(lines[0]), 'missing')) + '\n').encode()
    original = b''.join(lines)
    source.write_bytes(original)
    calls = list(trial.calls)
    with pytest.raises(ValueError, match='HER2'):
        trial.write(worker)
    assert source.read_bytes() == original and trial.calls == calls


@pytest.mark.parametrize('held', [[], [1, 1], [-1], [3], [1.5], [[0, 2]], [True, False]])
def test_invalid_indices_cannot_bind_a_mutation_result(held):
    with pytest.raises(ValueError, match='HER2'):
        her2.held_out(np.array([2, 1, 0]), held)


def test_only_affected_noise_predictions_need_mutation_evidence():
    assert her2.noise_groups('caco2', 'n43', {}, [0]) is None
    assert her2.noise_groups('tz_her2_multiclass', 'n45', {}, [0]) is None
