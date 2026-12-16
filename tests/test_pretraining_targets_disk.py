"""Parity, isolation and restart checks using tiny synthetic inputs."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE)]
from kirby import pretraining_targets as original
from experiments.papers import pretraining_targets_disk as disk


SMILES = ['C', 'CC', None, 'OC', 'C=C', 'COC', 'CCCN', 'N', 'CCO']
TRAINING = np.array([True, False, True, False, True, True, True, False, False])
DESC = 'rdkit_descriptors'
GROUPS = 'rdkit_functional_groups'
NAMES = ['MolWt', 'HeavyAtomCount', 'NumRadicalElectrons']


def build(directory, objective=DESC, *, smiles=SMILES, training=TRAINING, names=NAMES):
    return disk.build(smiles, objective, training, directory, descriptor_list=names,
                      standardize='training_part_only')


@pytest.mark.parametrize('objective,names', [(DESC, NAMES), (DESC, ['MolWt']),
                                             (DESC, 'rdkit_desclist_minus_ipc'), (GROUPS, NAMES)])
def test_rdkit_parity_and_reuse(tmp_path, monkeypatch, objective, names):
    monkeypatch.setattr(disk, '_ROWS', 2)
    if objective == DESC:
        expected = original.descriptor_targets(SMILES, descriptor_list=names,
                                               standardize='training_part_only', training_part=TRAINING)
    else:
        expected = original.functional_group_targets(SMILES)
    values, record = build(tmp_path, objective, names=names)
    assert isinstance(values, np.memmap) and values.dtype == np.float32 and not values.flags.writeable
    assert values.tobytes() == expected['values'].tobytes()
    required = dict(names=expected['names'], width=len(expected['names']),
                    molecules_rdkit_could_not_parse=int(expected['unparsed'].sum()),
                    entries_not_computed=int(expected['not_computed'].sum()))
    if objective == DESC:
        required.update(descriptor_list=names, standardize='training_part_only')
    assert record == required
    monkeypatch.setattr(original, '_compute_block', lambda *a: pytest.fail('rebuilt targets'))
    cached, cached_record = build(tmp_path, objective, names=names)
    assert cached.filename == values.filename and cached_record == record


def test_resume_completed_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(disk, '_ROWS', 3)
    seen = []
    compute = original._compute_block
    def interrupted(rows, names):
        seen.append(rows)
        if len(seen) == 2:
            raise TimeoutError()
        return compute(rows, names)
    monkeypatch.setattr(original, '_compute_block', interrupted)
    with pytest.raises(TimeoutError):
        build(tmp_path)
    assert not list(tmp_path.glob('*/manifest.json'))
    build(tmp_path)
    assert seen == [SMILES[:3], SMILES[3:6], SMILES[3:6], SMILES[6:]]
    assert not list(tmp_path.glob('*.pending'))


def test_same_target_concurrent_readers(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    compute = original._compute_block
    seen = []
    def once(rows, names):
        seen.append(rows)
        return compute(rows, names)
    monkeypatch.setattr(original, '_compute_block', once)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(build, [tmp_path, tmp_path]))
    assert seen == [SMILES]
    assert a[0].filename == b[0].filename and a[1] == b[1]


def test_cache_identity(tmp_path, monkeypatch):
    from rdkit import rdBase
    paths = [build(tmp_path)[0].filename, build(tmp_path, training=~TRAINING)[0].filename,
             build(tmp_path, smiles=SMILES[::-1])[0].filename,
             build(tmp_path, names=NAMES[::-1])[0].filename, build(tmp_path, GROUPS)[0].filename]
    monkeypatch.setattr(rdBase, 'rdkitVersion', 'test')
    paths.append(build(tmp_path)[0].filename)
    assert len(set(paths)) == len(paths) and all(Path(p).exists() for p in paths)


@pytest.mark.parametrize('corrupt', ['target', 'record'])
def test_bad_cache_not_replaced(tmp_path, corrupt):
    path = Path(build(tmp_path)[0].filename)
    if corrupt == 'target':
        damage = bytearray(path.read_bytes())
        damage[0] ^= 1
        path.write_bytes(damage)
    else:
        path = path.with_name('manifest.json')
        data = json.loads(path.read_text())
        data['record']['width'] += 1
        path.write_text(json.dumps(data))
    before = path.read_bytes()
    with pytest.raises(ValueError, match='Invalid pretraining target cache'):
        build(tmp_path)
    assert path.read_bytes() == before


def test_space_and_settings_checked_before_work(tmp_path, monkeypatch):
    monkeypatch.setattr(original, '_compute_block', lambda *a: pytest.fail('started RDKit work'))
    monkeypatch.setattr(disk.shutil, 'disk_usage', lambda p: SimpleNamespace(free=0))
    with pytest.raises(OSError, match='free bytes'):
        build(tmp_path)
    with pytest.raises(ValueError):
        build(tmp_path, training=TRAINING[:-1])
    with pytest.raises(ValueError):
        build(tmp_path, names=None)
    with pytest.raises(ValueError):
        disk.build(SMILES, DESC, TRAINING, tmp_path, descriptor_list=NAMES, standardize=None)


def test_training_only_and_missing_descriptors(tmp_path, monkeypatch):
    monkeypatch.setattr(disk, '_ROWS', 71)
    smiles = [str(i) for i in range(17031)]
    rng = np.random.default_rng(432)
    raw = (rng.normal(size=(len(smiles), 3)) * 10.**rng.integers(-8, 8, (len(smiles), 3))).astype('f4')
    training = rng.random(len(smiles)) < .9
    raw[~training] = 1e20
    bad = rng.random(raw.shape) < .1
    bad[:, 1] = True
    raw[bad] = 0.
    def compute(rows, names):
        assert len(rows) <= disk._ROWS
        ix = np.asarray(rows, dtype=int)
        return raw[ix], np.zeros(len(ix), bool), bad[ix]
    monkeypatch.setattr(original, '_compute_block', compute)
    actual, record = build(tmp_path, smiles=smiles, training=training)
    expected, _, _ = original._standardize(raw, bad, standardize='training_part_only',
                                          training_part=training)
    assert actual.tobytes() == expected.tobytes()
    assert record['entries_not_computed'] == int(bad.sum())
