"""Exercise both QM9 readers against small disposable PyG stand-ins."""
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from kirby.datasets import qm9


@pytest.fixture(params=['load_qm9', 'load_qm9_with_3d'])
def inputs(tmp_path, request, monkeypatch):
    shared = tmp_path / 'shared'
    run = tmp_path / 'new'
    cache = run / 'cache'
    cache.mkdir(parents=True)
    folder = shared / 'QM9/processed'
    folder.mkdir(parents=True)
    (cache / 'QM9').symlink_to(folder.parent, target_is_directory=True)
    for name in ('data_v3.pt', 'pre_filter.pt', 'pre_transform.pt'):
        (folder / name).write_bytes(name.encode())
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(cache))
    monkeypatch.setattr(qm9, '_disable_broken_pyg_extensions', lambda: None)
    monkeypatch.setattr(qm9, '_patch_torch_load_for_pyg', lambda: None)
    monkeypatch.setattr(qm9, '__file__', str(tmp_path / 'repo/src/kirby/datasets/qm9.py'))
    indices = tmp_path / 'repo/data/valid_qm9_indices.pth'
    indices.parent.mkdir(parents=True)
    torch.save(torch.tensor([0, 2]), indices)
    calls = []

    class Dataset:
        has_download = has_process = True
        error = False
        smiles = ('CC', 'N', 'CO')

        def __init__(self, root):
            calls.append('open')
            if self.error:
                raise RuntimeError('incompatible file')
            if self.has_download:
                self._download()
            if self.has_process:
                self._process()
            if not (Path(root) / 'processed/data_v3.pt').is_file():
                raise FileNotFoundError('data_v3.pt')
            self.ids = list(range(3))

        def _download(self):
            calls.append('download')

        def _process(self):
            calls.append('process')

        def index_select(self, ids):
            self.ids = ids.tolist()
            return self

        def __getitem__(self, i):
            n = self.ids[i]
            return SimpleNamespace(smiles=self.smiles[n], y=torch.arange(12)[None, :] + 100 * n,
                                   pos=torch.ones((2, 3)))

        def __len__(self):
            return len(self.ids)

    package = ModuleType('torch_geometric.datasets')
    package.QM9 = Dataset
    monkeypatch.setitem(sys.modules, 'torch_geometric.datasets', package)
    return SimpleNamespace(read=getattr(qm9, request.param), cache=cache, src=folder,
                           cls=Dataset, calls=calls, indices=indices)


def test_failed_read_cannot_remove_processed_inputs(inputs, monkeypatch):
    before = {p: p.read_bytes() for p in inputs.src.iterdir()}
    inputs.cls.error = True
    monkeypatch.setattr(qm9.os, 'remove', lambda p: pytest.fail(f'Attempt to delete {p}'))
    with pytest.raises(RuntimeError, match='incompatible file'):
        inputs.read()
    assert inputs.calls == ['open']
    assert before == {p: p.read_bytes() for p in inputs.src.iterdir()}


def test_existing_inputs_do_not_trigger_download_or_processing(inputs):
    data = inputs.read()
    assert inputs.calls == ['open']
    assert data['smiles'] == ['CC', 'CO']
    assert data['labels'].tolist() == [4, 204]


def test_missing_processed_file_does_not_start_rebuild_in_original_folder(inputs):
    (inputs.src / 'data_v3.pt').rename(inputs.src / 'other.pt')
    with pytest.raises((FileNotFoundError, RuntimeError), match='data_v3.pt'):
        inputs.read()
    assert inputs.calls == ['open']
    assert (inputs.src / 'other.pt').read_bytes() == b'data_v3.pt'


def test_filter_must_be_present_and_current(inputs):
    local = inputs.cache / 'valid_qm9_indices.pth'
    inputs.indices.rename(inputs.indices.with_suffix('.saved'))
    with pytest.raises(FileNotFoundError, match='valid_qm9_indices'):
        inputs.read()
    inputs.indices.with_suffix('.saved').rename(inputs.indices)
    torch.save(torch.tensor([2, 0]), local)
    with pytest.raises(ValueError, match='valid_qm9_indices'):
        inputs.read()
    torch.save(torch.tensor([0, 2]), local)
    assert inputs.read()['smiles'] == ['CC', 'CO']


def test_never_pair_raw_sdf_positions_with_filtered_labels(inputs, monkeypatch):
    inputs.cls.smiles = (None, None, None)
    monkeypatch.setattr(qm9, '_load_smiles_from_sdf', lambda *a: pytest.fail('Raw SDF order'))
    with pytest.raises(RuntimeError, match='SMILES'):
        inputs.read()


def test_private_empty_destination_can_still_start_a_new_build(inputs):
    # Simulate PyG creating only files in the freshly requested directory.
    dest = inputs.cache / 'fresh'
    def build(self):
        inputs.calls.append('process')
        (dest / 'processed').mkdir(parents=True)
        (dest / 'processed/data_v3.pt').write_bytes(b'fresh')
    inputs.cls._process = build
    assert inputs.read(data_dir=str(dest))['smiles'] == ['CC', 'CO']
    assert inputs.calls == ['open', 'download', 'process']


@pytest.mark.parametrize('samples', [4995, 9978])
def test_new_qm9_cache_preserves_and_skips_oversized_input(tmp_path, samples):
    import numpy as np
    from experiments.papers import representation_cache as views

    shared = tmp_path / 'previous'
    folder = shared / 'rep_cache/qm9'
    folder.mkdir(parents=True)
    order = dict(n_rows=samples, sha1='a' * 40, stamped_by='the run that built the arrays')
    (folder / '_identity.json').write_text(json.dumps(order))
    np.save(folder / 'ecfp4.npy', np.ones((samples, 2)))
    before = {p: p.read_bytes() for p in folder.iterdir()}
    reps = views.link_verified(tmp_path / 'cache', shared, ['qm9', 'qm9_mu', 'qm9_alpha'])
    assert views._stored_order(folder)[0] == samples
    if samples == 9978:
        assert not (reps / 'qm9').exists()
        with pytest.raises(ValueError, match='9978 molecules'):
            views.check_arrays(folder, ['ecfp4'])
    else:
        assert (reps / 'qm9/ecfp4.npy').is_symlink()
        assert views.build_order(reps / 'qm9', order)[0] == samples
        with pytest.raises(ValueError, match='original sample order'):
            views.build_order(reps / 'qm9', dict(order, sha1='b' * 40))
    assert before == {p: p.read_bytes() for p in folder.iterdir()}
