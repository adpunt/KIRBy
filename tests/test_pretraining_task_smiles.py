"""Synthetic cached inputs for the eleven pretraining tasks."""
import os
import random

import pytest

from experiments.papers import plan
from experiments.papers.pretraining_task_smiles import load


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    import requests

    def blocked(*args, **kwargs):
        pytest.fail('Unexpected download')

    monkeypatch.setattr(requests.Session, 'request', blocked)
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path / 'other'))
    monkeypatch.setenv('KIRBY_DATA_DIR', str(tmp_path / 'other'))


@pytest.mark.parametrize('task', plan.PRETRAINING_DATASETS)
def test_missing_inputs_never_create_cache(tmp_path, task):
    cache = tmp_path / 'missing'
    with pytest.raises(FileNotFoundError):
        load(task, cache)
    assert not cache.exists()
    assert os.environ['KIRBY_CACHE_DIR'] == str(tmp_path / 'other')
    assert not (tmp_path / 'other').exists()


def test_no_custom_tasks(tmp_path):
    with pytest.raises(ValueError, match='Unknown pretraining task'):
        load('adme_solubility', tmp_path)


def test_openadmet_filters_and_canonical_order(tmp_path):
    (tmp_path / 'openadmet_train.csv').write_text(
        'SMILES,LogD,Caco2 Efflux\nCCC,3,4\nCC,1,\nC,,5\n')
    assert load('logd', tmp_path) == ['CC', 'CCC']
    assert load('caco2', tmp_path) == ['C', 'CCC']


def test_measurement_order_before_averaging(tmp_path, monkeypatch):
    import find_best_hybrid_molecular as loader

    previous = object()
    monkeypatch.setattr(loader, '_LAST_REPLICATE_GROUPS', previous)
    (tmp_path / 'chembl').mkdir()
    (tmp_path / 'chembl/chembl_raw_CHEMBL240_IC50.csv').write_text(
        'smiles_raw,standard_value\nCCC,3\nCC,1\nC,0\nCCC,7\n')
    (tmp_path / 'chembl_herg_ki.csv').write_text('SMILES,pKi\nCCC,2\nCC,3\nCCC,4\n')
    assert load('herg_ic50', tmp_path) == ['CCC', 'CC', 'CCC']
    assert load('herg_ki', tmp_path) == ['CCC', 'CC']
    assert loader._LAST_REPLICATE_GROUPS is previous


@pytest.mark.parametrize('task,expected', [
    ('adme_hlm', ['CCC', 'CC']), ('adme_rlm', ['CC', 'C']), ('adme_mdr1', ['CCC', 'C'])])
def test_polaris_endpoints(tmp_path, task, expected):
    source = tmp_path / 'source.csv'
    source.write_text('SMILES,LOG_HLM_CLint,LOG_RLM_CLint,LOG_MDR1-MDCK_ER\n'
                      'CCC,1,,2\nCC,3,4,\nC,,1,2\nCC,3,4,\n')
    (tmp_path / 'polaris_adme_fang.csv').symlink_to(source)
    before = source.stat().st_mtime_ns
    assert load(task, tmp_path) == expected
    assert source.stat().st_mtime_ns == before


@pytest.mark.parametrize('target', ['d2', 'fxa', 'mpro'])
def test_chembl_requires_both_tables(tmp_path, target):
    from kirby.datasets.chembl_qsar import TARGETS

    info = TARGETS[target]
    folder = tmp_path / 'chembl_qsar' / info['dir']
    folder.mkdir(parents=True)
    (folder / info['compound_csv']).write_text(
        f"SMILES,{info['activity_col']}\nCCC,1\nC,0\nCC,4\nCCC,2\n")
    with pytest.raises(FileNotFoundError, match='MMP_data_clean'):
        load('chembl_qsar_' + target, tmp_path)
    (folder / info['mmp_csv']).write_text('smiles_1,smiles_2\nCCC,CC\n')
    assert load('chembl_qsar_' + target, tmp_path) == ['CCC', 'CC']


def test_qm9_keeps_worker_sample_and_disables_repair(tmp_path, monkeypatch):
    from kirby.datasets import qm9
    from kirby.registry import QM9_SAMPLE_SIZE

    monkeypatch.setattr(qm9, '__file__', str(tmp_path / 'src/kirby/datasets/qm9.py'))
    folder = tmp_path / 'QM9/processed'
    folder.mkdir(parents=True)
    (folder / 'pre_filter.pt').touch()
    with pytest.raises(FileNotFoundError, match='processed'):
        load('qm9', tmp_path)
    (folder / 'data_v3.pt').touch()
    with pytest.raises(FileNotFoundError, match='valid_qm9_indices'):
        load('qm9', tmp_path)
    (tmp_path / 'valid_qm9_indices.pth').touch()

    class FakeQM9:
        def __init__(self, root):
            assert not self.has_download and not self.has_process
            assert root == str(tmp_path / 'QM9')

    def sample(n_samples, property_idx, random_seed):
        assert n_samples == QM9_SAMPLE_SIZE
        assert property_idx == qm9.qm9_property_index('gap')
        assert random_seed == 42
        qm9._open_qm9(FakeQM9, qm9._default_qm9_dir())
        random.seed(random_seed)
        return {'smiles': ['CCC', 'CC', 'CCC'], 'labels': [1, 2, 3], 'property_name': 'gap'}

    monkeypatch.setattr(qm9, 'load_qm9', sample)
    before = random.getstate()
    assert load('qm9', tmp_path) == ['CCC', 'CC']
    assert random.getstate() == before
