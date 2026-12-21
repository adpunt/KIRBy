"""Use only synthetic inputs and views in disposable run folders."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import ledger, plan, pretraining_smoke_inputs as inputs
from experiments.papers import pretraining_task_smiles, representation_cache as views


ROWS = ['CC', 'CN', 'CO']
OPENADMET = 'openadmet_train.csv'
IC50 = 'chembl/chembl_raw_CHEMBL240_IC50.csv'
QM9_DATA = 'QM9/processed/data_v3.pt'
INDICES = 'valid_qm9_indices.pth'
FILES = {
    'logd': (OPENADMET,), 'caco2': (OPENADMET,), 'herg_ki': ('chembl_herg_ki.csv',),
    'herg_ic50': (IC50,),
    **{f'adme_{key}': ('polaris_adme_fang.csv',) for key in ('hlm', 'rlm', 'mdr1')},
    **{f'chembl_qsar_{key}': (f'chembl_qsar/{name}/molecule_data_clean.csv',
                              f'chembl_qsar/{name}/MMP_data_clean.csv')
       for key, name in [('d2', 'chembl_dopamine_d2'), ('fxa', 'chembl_factor_xa'),
                         ('mpro', 'postera_sars_cov_2_mpro')]},
    'qm9': (QM9_DATA, INDICES),
}


def _run(root, task, shared=None, rows=ROWS):
    cache = root / 'cache'
    folder = cache / 'rep_cache' / task
    folder.mkdir(parents=True)
    _shared._write_rep_identity_now(folder, rows)
    np.save(folder / 'synthetic.npy', np.ones((len(rows), 2)))
    settings = ledger.default_settings(cache, shared)
    ledger._search_reps(settings, plan.REPS_EXCLUDED_SEARCH, create=True)
    return settings, Path(ledger.search_cache(settings, plan.REPS_EXCLUDED_SEARCH))


def _write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return len(contents), hashlib.sha256(contents).hexdigest()


def _qm9(tmp_path, monkeypatch):
    from kirby.datasets import qm9

    class SyntheticQM9:
        def __init__(self, *args, **kwargs):
            pytest.fail('The file inventory cannot initialize a PyG dataset')

        @property
        def processed_file_names(self):
            return 'data_v3.pt'

    module = ModuleType('torch_geometric.datasets')
    module.QM9 = SyntheticQM9
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(qm9, '_disable_broken_pyg_extensions', lambda: None)
    monkeypatch.setattr(qm9, '__file__', str(tmp_path / 'repo/src/kirby/datasets/qm9.py'))
    return tmp_path / 'repo/data' / INDICES


@pytest.mark.parametrize('task', plan.PRETRAINING_DATASETS)
@pytest.mark.parametrize('linked', [False, True])
def test_exact_inputs_are_copied_without_writing_through_links(tmp_path, monkeypatch, task, linked):
    root = tmp_path.resolve()
    shared = root / 'shared' if linked else None
    if task == 'qm9':
        _qm9(root, monkeypatch)
    original, src = _run(root / 'production', task, shared)
    isolated, dest = _run(root / 'check', task, shared)
    isolated['worker_smoke'] = True
    owner = shared or src
    expected = {name: _write(owner / name, name.encode()) for name in FILES[task]}
    if task == 'qm9':
        _write(owner / 'QM9/processed/data_v2.pt', b'old')
        _write(owner / 'QM9/processed/pre_transform.pt', b'irrelevant')
    _write(owner / 'other.csv', b'unrelated')
    if linked:
        ledger.prepare_cache(src, shared)
    before = {name: views._stamp(owner / name) for name in expected}
    calls = []

    def load(key, path):
        calls.append((key, path))
        return ROWS

    monkeypatch.setattr(pretraining_task_smiles, 'load', load)
    evidence, size = inputs.snapshot(original, task)
    assert evidence == expected
    assert size == sum(s for s, _ in expected.values())
    assert inputs.copy_inputs(original, isolated, task, evidence) is None
    assert inputs.verify_files(original, task, evidence) is None
    assert inputs.verify_files(isolated, task, json.loads(json.dumps(evidence))) is None
    assert calls == [(task, src)]
    assert before == {name: views._stamp(owner / name) for name in expected}
    assert {str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file()} == set(expected)
    for name in expected:
        path = dest / name
        assert path.resolve() == path and not path.samefile(src / name)
        assert path.read_bytes() == (owner / name).read_bytes()
        path.write_bytes(b'changed in the isolated worker')
        assert (owner / name).read_bytes() == name.encode()
    with pytest.raises(ValueError, match='Changed task inputs'):
        inputs.verify_files(isolated, task, evidence)


def test_qm9_reference_indices_are_copied_when_absent_in_the_cache(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    reference = _qm9(root, monkeypatch)
    original, src = _run(root / 'production', 'qm9')
    isolated, dest = _run(root / 'check', 'qm9')
    isolated['worker_smoke'] = True
    _write(src / QM9_DATA, b'processed')
    _write(reference, b'indices')
    monkeypatch.setattr(pretraining_task_smiles, 'load', lambda *a: ROWS)
    evidence, _ = inputs.snapshot(original, 'qm9')
    inputs.copy_inputs(original, isolated, 'qm9', evidence)
    assert (dest / INDICES).read_bytes() == b'indices'
    assert not (dest / INDICES).samefile(reference)
    assert not (src / INDICES).exists()
    (dest / INDICES).rename(dest / 'old_indices.pth')
    with pytest.raises(ValueError, match='valid_qm9_indices'):
        inputs.verify_files(isolated, 'qm9', evidence)


def test_shared_input_cannot_replace_the_private_copy(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    shared = root / 'shared'
    _write(shared / OPENADMET, b'production')
    original, src = _run(root / 'production', 'logd', shared)
    isolated, dest = _run(root / 'check', 'logd', shared)
    isolated['worker_smoke'] = True
    ledger.prepare_cache(src, shared)
    monkeypatch.setattr(pretraining_task_smiles, 'load', lambda *a: ROWS)
    evidence, _ = inputs.snapshot(original, 'logd')
    inputs.copy_inputs(original, isolated, 'logd', evidence)
    (dest / OPENADMET).rename(dest / 'old.csv')
    (dest / OPENADMET).symlink_to(shared / OPENADMET)
    with pytest.raises(ValueError, match='input link'):
        inputs.verify_files(isolated, 'logd', evidence)


def test_measurements_match_the_actual_reader_before_averaging(tmp_path):
    original, src = _run(tmp_path.resolve() / 'production', 'herg_ic50', rows=['CC', 'CN', 'CC'])
    header = b'smiles_raw,standard_value\n'
    expected = _write(src / IC50, header + b'CC,10\nCO,0\nCN,2\nCC,20\n')
    assert inputs.snapshot(original, 'herg_ic50') == ({IC50: expected}, expected[0])
    _write(src / IC50, header + b'CC,10\nCO,0\nCC,20\nCN,2\n')
    with pytest.raises(ValueError, match='sample order'):
        inputs.snapshot(original, 'herg_ic50')


@pytest.mark.parametrize('damage', ['missing pairs', 'foreign link', 'nested link', 'hard link',
                                    'shared alias', 'empty input'])
def test_input_paths_checked_before_the_reader(tmp_path, monkeypatch, damage):
    task = 'chembl_qsar_d2'
    root = tmp_path.resolve()
    shared = root / 'shared'
    shared.mkdir()
    original, src = _run(root / 'production', task, shared)
    molecules, pairs = FILES[task]
    _write(shared / molecules, b'compounds')
    _write(root / 'foreign.csv', b'pairs')
    if damage == 'foreign link':
        (src / 'chembl_qsar').symlink_to(root / 'unrelated')
    else:
        ledger.prepare_cache(src, shared)
        if damage == 'nested link':
            (shared / pairs).symlink_to(root / 'foreign.csv')
        elif damage == 'hard link':
            from test_papers_pretraining_smoke_views import hard_link
            _write(shared / pairs, b'pairs')
            hard_link(shared / pairs, root / 'alias.csv', monkeypatch)
        elif damage == 'shared alias':
            (shared / 'chembl_qsar').rename(root / 'elsewhere')
            (shared / 'chembl_qsar').symlink_to(root / 'elsewhere')
        elif damage == 'empty input':
            _write(shared / pairs, b'')
    monkeypatch.setattr(pretraining_task_smiles, 'load', lambda *a: pytest.fail('Unexpected load'))
    with pytest.raises(ValueError):
        inputs.snapshot(original, task)


def test_changed_label_with_same_length_and_order_is_rejected(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    original, src = _run(root / 'production', 'logd')
    isolated, _ = _run(root / 'check', 'logd')
    path = src / OPENADMET
    _write(path, b'SMILES,LogD\nCC,1\nCN,2\nCO,3\n')
    monkeypatch.setattr(pretraining_task_smiles, 'load', lambda *a: ROWS)
    evidence, _ = inputs.snapshot(original, 'logd')
    stat = path.stat()
    path.write_bytes(path.read_bytes().replace(b'CC,1', b'CC,9'))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match='Changed task inputs'):
        inputs.verify_files(original, 'logd', evidence)
    with pytest.raises(ValueError, match='changed'):
        inputs.copy_inputs(original, isolated, 'logd', evidence)


def test_unchanged_source_required_throughout_the_order_check(tmp_path, monkeypatch):
    original, src = _run(tmp_path.resolve() / 'production', 'logd')
    _write(src / OPENADMET, b'first')

    def changed(key, path):
        (path / OPENADMET).write_bytes(b'after the check')
        return ROWS

    monkeypatch.setattr(pretraining_task_smiles, 'load', changed)
    with pytest.raises(ValueError, match='changed'):
        inputs.snapshot(original, 'logd')


def test_no_overwrites_or_extra_paths(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    original, src = _run(root / 'production', 'logd')
    isolated, dest = _run(root / 'check', 'logd')
    _write(src / OPENADMET, b'production')
    monkeypatch.setattr(pretraining_task_smiles, 'load', lambda *a: ROWS)
    evidence, _ = inputs.snapshot(original, 'logd')
    with pytest.raises(ValueError, match='registered'):
        inputs.snapshot(original, 'qm9_mu')
    with pytest.raises(ValueError, match='separate'):
        inputs.copy_inputs(original, original, 'logd', evidence)
    with pytest.raises(ValueError, match='Different'):
        inputs.copy_inputs(original, isolated, 'logd', {**evidence, '../extra': (1, 'x')})
    (dest / OPENADMET).symlink_to(src / OPENADMET)
    with pytest.raises(ValueError, match='empty'):
        inputs.copy_inputs(original, isolated, 'logd', evidence)
    assert (src / OPENADMET).read_bytes() == b'production'
