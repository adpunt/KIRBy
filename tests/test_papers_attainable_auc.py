"""Exhaustive score orderings for small synthetic shared-vector censuses."""
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint, _shared, opig_shared_vectors_census as census


def _best_auc(counts):
    """Try every ordering, including ties between vectors, by counting pairs."""
    total = sum(p for p, _ in counts) * sum(n for _, n in counts)
    best = 0
    for ranks in product(range(len(counts)), repeat=len(counts)):
        wins = sum(p * n * ((ranks[i] > ranks[j]) + .5 * (ranks[i] == ranks[j]))
                   for i, (p, _) in enumerate(counts) for j, (_, n) in enumerate(counts))
        best = max(best, wins)
    return best / total


@pytest.mark.parametrize('counts', [
    [(1, 1), (1, 1)],
    [(1, 1), (3, 3)],
    [(0, 4), (2, 0), (1, 0)],
    [(2, 1), (0, 3), (1, 0)],
    [(3, 1), (1, 3), (2, 0), (0, 1)],
    [(2, 5), (1, 1), (2, 2)],
    [(4, 2)],
])
def test_attainable_auc_matches_exhaustive_rankings_and_preserves_pair_counts(counts):
    inv = np.repeat(np.arange(len(counts)), [p + n for p, n in counts])
    labels = np.concatenate([[9] * p + [3] * n for p, n in counts])
    # Interleave the two classes and vary the order of the vectors.
    order = np.random.default_rng(0).permutation(len(labels))
    result = census.metric_ceiling(inv[order], labels[order], 'classification', 'auc')
    assert result['auc_ceiling'] == pytest.approx(_best_auc(counts))
    assert result['auc_method'] == census.AUC_CEILING_METHOD
    assert result['n_pairs_forced_to_tie'] == sum(p * n for p, n in counts)
    assert result['n_active_inactive_pairs'] == sum(p for p, _ in counts) * sum(n for _, n in counts)
    assert result['accuracy_ceiling'] == sum(max(p, n) for p, n in counts) / len(labels)


def test_no_attainable_auc_for_a_single_class_or_other_metrics():
    inv = np.array([0, 0, 1, 1])
    single = census.metric_ceiling(inv, [1, 1, 1, 1], 'classification', 'auc')
    assert 'auc_ceiling' not in single and 'auc_method' not in single
    multi = census.metric_ceiling(inv, [0, 0, 1, 2], 'classification', 'accuracy')
    assert multi['accuracy_ceiling'] == .75 and 'auc_method' not in multi
    reg = census.metric_ceiling(inv, [0, 2, 4, 6], 'regression', 'rmse')
    assert reg['rmse_floor_label_units'] == 1. and 'auc_method' not in reg
    assert census._current_ceilings([reg], None, {'metric': 'rmse'})


@pytest.mark.parametrize('stale', ['view', 'pool'])
def test_old_ceiling_rebuilt_for_json_csv_and_resume(monkeypatch, tmp_path, stale):
    matrix = np.array([[1.], [1.], [2.], [2.]])
    data = dict(labels=np.array([0, 1, 0, 1]), domain='antibody', task_type='classification',
                reps={'left': matrix, 'right': matrix.copy()})
    loads = []

    def load(task, **kwargs):
        assert task == 'synthetic'
        loads.append(task)
        return data

    monkeypatch.delenv('KIRBY_PAPER2_TASK', raising=False)
    monkeypatch.setattr(_shared, 'load_data', load)
    monkeypatch.setattr(_shared, '_resolve_dataset_metric', lambda **k: ('auc', 'classification', False))
    monkeypatch.setattr(census, 'apply_distance_metric_arg', lambda args: None)
    monkeypatch.setattr(sys, 'argv', ['census', '--datasets', 'synthetic', '--reps', 'left,right',
                                    '--build-missing', '--with-hybrids', '0', '--n-outer-folds', '5',
                                    '--output-dir', str(tmp_path)])

    def checkpoint(*args, **kwargs):
        return _checkpoint.Checkpoint(tmp_path / 'test.partial.jsonl', {'test': 'census'},
                                      force_rerun=False)

    monkeypatch.setattr(_checkpoint, 'script_checkpoint', checkpoint)
    census.main()
    saved = checkpoint()
    key, = saved.keys()
    rows, pairs, pool, meta = saved.get(**key)
    target = rows[0] if stale == 'view' else pool
    target.pop('ceiling_auc_method')
    target['ceiling_auc_ceiling'] = .75
    assert saved.put((rows, pairs, pool, meta), **key)
    census.main()
    census.main()
    assert loads == ['synthetic', 'synthetic']
    result = json.loads((tmp_path / 'opig_shared_vectors_census.json').read_text())
    assert result['auc_ceiling_method'] == census.AUC_CEILING_METHOD
    for row in result['per_representation'] + result['whole_pool_concatenated']:
        assert row['ceiling_auc_ceiling'] == .5
        assert row['ceiling_auc_method'] == census.AUC_CEILING_METHOD
        assert row['ceiling_n_pairs_forced_to_tie'] == 2
    with (tmp_path / 'opig_shared_vectors_census.csv').open(newline='') as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 2
    assert all(float(row['ceiling_auc_ceiling']) == .5 and
               row['ceiling_auc_method'] == census.AUC_CEILING_METHOD for row in csv_rows)
