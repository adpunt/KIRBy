"""Read-only coverage checks for Paper 2 dataset-to-dataset transfer."""
from collections import Counter
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import blueprint_pairs as bp


def test_all_active_pairs_use_registered_models_and_views():
    pairs = bp.check()
    assert [(p.source, p.target) for p in pairs] == bp.read_pairs(bp.PAIR_FILE)
    assert len(pairs) == 105
    assert Counter(len(p.models) for p in pairs) == {1: 79, 2: 26}
    assert all(len(p.shared_views) >= 2 for p in pairs)
    assert sum('graph_kernel' in p.shared_views for p in pairs) == 6
    assert Counter(p.family for p in pairs if p.family) == {'Ginkgo': 4, 'Koenig': 1, 'QM9': 11}
    assert len(bp.TRANSFER_ONLY) == 9
    assert sum(p.source in bp.TRANSFER_ONLY for p in pairs) == 45
    assert sum(p.target in bp.TRANSFER_ONLY for p in pairs) == 9
    assert all(p.direction == 'unknown' for p in pairs)
    logd = next(p for p in pairs if (p.source, p.target) == ('logd', 'herg_ki'))
    assert logd.models == ('svm', 'dnn')
    assert len(logd.shared_views) == 7
    assert all(p.models == ('dnn',) for p in pairs if p.source in bp.QM9 and p.target not in bp.QM9)


@pytest.mark.parametrize('text, message', [
    ('logd herg_ki\nlogd herg_ki # repeated', 'Duplicate transfer pair'),
    ('logd logd', 'two different prediction tasks'),
    ('logd', 'two different prediction tasks'),
    ('logd herg_ki caco2', 'two different prediction tasks'),
    ('logd unknown', 'Unregistered transfer task'),
    ('# logd herg_ki\n', '105 active transfer pairs'),
    ('qm9 logd', '105 active transfer pairs'),
])
def test_invalid_list_stops_before_checking_any_run(tmp_path, monkeypatch, capsys, text, message):
    path = tmp_path / 'pairs.txt'
    path.write_text(text)
    monkeypatch.setattr(bp, 'PAIR_FILE', path)
    assert bp.main(['--run', str(tmp_path)]) == 1
    assert message in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]


def test_unregistered_task_cannot_use_a_default(monkeypatch):
    monkeypatch.delitem(bp.registry.DATASET_REGISTRY, 'qm9_homo')
    with pytest.raises(ValueError, match='Unregistered prediction task qm9_homo'):
        bp.check()


def test_same_pair_count_cannot_hide_a_domain_change(tmp_path, monkeypatch):
    path = tmp_path / 'pairs.txt'
    path.write_text(bp.PAIR_FILE.read_text().replace('\nlogd herg_ki\n', '\nlogd ginkgo_hic\n'))
    monkeypatch.setattr(bp, 'PAIR_FILE', path)
    with pytest.raises(ValueError, match='differ in domain'):
        bp.check()


@pytest.mark.parametrize('values, message', [
    ([], 'missing, invalid or duplicate views'),
    (['grover', 'grover'], 'missing, invalid or duplicate views'),
    (['grover'], 'at least 2 shared views'),
])
def test_shared_view_coverage(monkeypatch, values, message):
    monkeypatch.setitem(bp.DATASET_REPS, 'logd', {'general': values})
    with pytest.raises(ValueError, match=message):
        bp.check()


@pytest.mark.parametrize('values, message', [
    ((), 'missing, invalid or duplicate models'),
    (('dnn', 'dnn'), 'missing, invalid or duplicate models'),
    (('unknown',), 'cannot use the registered model'),
    (('rf',), '1 shared model'),
])
def test_shared_model_coverage(monkeypatch, values, message):
    registered = bp.plan._registered_models
    monkeypatch.setattr(bp.plan, '_registered_models',
                        lambda name: values if name == 'logd' else registered(name))
    with pytest.raises(ValueError, match=message):
        bp.check()


@pytest.fixture(autouse=True)
def synthetic_qm9(monkeypatch):
    from experiments.papers import qm9_structures
    monkeypatch.setattr(qm9_structures, 'ORDER', (31, 'a' * 40))


def _run(root):
    cache = root / 'cache'
    entries = {}
    for task, samples in [('qm9', 31), ('logd', 37), ('herg_ki', 20)]:
        folder = cache / 'rep_cache' / task
        folder.mkdir(parents=True)
        (folder / '_identity.json').write_text(json.dumps(
            dict(n_rows=samples, sha1='a' * 40, stamped_by='the run that built the arrays')))
        # The check must use only the original build record.
        (folder / 'avalon.npy').write_bytes(b'not an array')
        entries[task] = dict(dataset=task, kind='dataset', n_samples=999)
    (root / 'ledger.json').write_text(json.dumps(
        dict(root=str(root), kind='papers', rows=entries)))
    (root / 'RUN_SETTINGS.json').write_text(json.dumps(dict(cache_dir=str(cache))))


def test_only_named_build_records_supply_sample_counts(tmp_path, monkeypatch, capsys):
    _run(tmp_path)

    def snapshot():
        return {p.relative_to(tmp_path): p.stat().st_mtime_ns for p in tmp_path.rglob('*')}

    before = snapshot()
    monkeypatch.setattr(bp.views, 'check_arrays', lambda *a: pytest.fail('opened view files'))
    pairs = bp.check(tmp_path)
    assert Counter(p.direction for p in pairs) == {
        'equal': 11, 'smaller': 12, 'larger': 13, 'unknown': 69}
    assert bp.main(['--run', str(tmp_path), '--details']) == 0
    out = capsys.readouterr().out
    assert '105 transfer pairs | 131 model comparisons' in out
    assert 'QM9 to LogD | 12 pairs | 31 source samples and 37 target samples' in out
    assert out.count(' -> ') == 105
    assert 'qm9_homo -> logd | models dnn' in out
    assert '999 samples' not in out
    assert snapshot() == before


def test_old_qm9_build_cannot_determine_the_transfer_direction(tmp_path):
    _run(tmp_path)
    path = tmp_path / 'cache/rep_cache/qm9/_identity.json'
    path.write_text(json.dumps(dict(json.loads(path.read_text()), n_rows=9978)))
    with pytest.raises(ValueError, match='Earlier QM9 views'):
        bp.check(tmp_path)


def test_other_run_and_unrelated_files_cannot_supply_counts(tmp_path):
    _run(tmp_path)
    # A stray folder is insufficient evidence without the matching prediction task.
    other = tmp_path / 'cache/rep_cache/caco2'
    other.mkdir()
    (other / '_identity.json').write_text('invalid')
    assert all(p.target_count is None for p in bp.check(tmp_path) if p.target == 'caco2')
    (tmp_path / 'RUN_SETTINGS.json').write_text(json.dumps(dict(cache_dir=str(tmp_path))))
    with pytest.raises(ValueError, match='own cache'):
        bp.check(tmp_path)


def test_invalid_sample_evidence_fails_closed(tmp_path, capsys):
    _run(tmp_path)
    marker = tmp_path / 'cache/rep_cache/logd/_identity.json'
    marker.write_text(json.dumps(dict(n_rows=37, sha1='a' * 40)))
    assert bp.main(['--run', str(tmp_path)]) == 1
    assert 'missing sample order from the original build' in capsys.readouterr().err


def test_default_report_never_uses_a_run(monkeypatch, capsys):
    monkeypatch.setattr(bp, '_sample_counts', lambda *a: pytest.fail('read run metadata'))
    assert bp.main([]) == 0
    out = capsys.readouterr().out
    assert 'unknown 105 pairs' in out
    assert '54 pairs' in out and '9 properties' in out
    assert ' -> ' not in out


def test_view_headers_retain_mismatches_and_missing_views(tmp_path, capsys):
    import numpy as np

    _run(tmp_path)
    folder = tmp_path / 'cache/rep_cache'
    for name, samples, width in (('qm9', 31, 4), ('logd', 37, 6), ('herg_ki', 20, 5)):
        np.save(folder / name / 'avalon.npy', np.ones((samples, width)))
    pairs = bp.check(tmp_path)
    missing, different = bp.view_widths(tmp_path, pairs)
    assert missing
    assert any(p.source == 'qm9' and p.target == 'logd' and name == 'avalon'
               and (a, b) == (4, 6) for p, name, a, b in different)
    assert bp.main(['--run', str(tmp_path), '--views']) == 0
    assert '4 source features | 6 target features' in capsys.readouterr().out
    assert bp.main(['--views']) == 1
    np.save(folder / 'logd/avalon.npy', np.ones((38, 4)))
    assert bp.main(['--run', str(tmp_path), '--views']) == 1
