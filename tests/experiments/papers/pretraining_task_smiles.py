"""Read the worker's ordered SMILES before any averaging of measurements."""
from contextlib import ExitStack, redirect_stdout
import io
import os
from pathlib import Path
import random
from unittest.mock import patch

from experiments.papers import molecular_cache, plan


def _required(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing cached molecular input at {path}')
    return path


class _PolarisPath(type(Path())):
    """The worker calls mkdir unconditionally and downloads on a cache miss."""

    def mkdir(self, *args, **kwargs):
        if not self.is_dir():
            raise FileNotFoundError(self)

    def exists(self):
        _required(self)
        return True


def _qm9_saved_only(QM9, data_dir):
    # As in kirby.datasets.qm9._open_qm9, even if a file vanishes after inspection.
    class ExistingQM9(QM9):
        has_download = False
        has_process = False

    return ExistingQM9(root=data_dir)


def _load(task, cache):
    if task in molecular_cache.SOURCES:
        _required(cache / molecular_cache.SOURCES[task])
        from experiments.papers.check_molecular_views import _smiles
        return _smiles(task, cache)

    import find_best_hybrid_molecular as loader

    with ExitStack() as stack:
        if task in loader.POLARIS_ADME_TARGETS:
            _required(cache / 'polaris_adme_fang.csv')
            stack.enter_context(patch.object(loader, 'Path', _PolarisPath))
        elif task == 'herg_ic50':
            from kirby.datasets import herg
            _required(herg._herg_ic50_raw_path())
        elif task.startswith('chembl_qsar_'):
            from kirby.datasets import chembl_qsar
            info = chembl_qsar.TARGETS[task.removeprefix('chembl_qsar_')]
            folder = cache / 'chembl_qsar' / info['dir']
            # Read both tables first. The worker catches errors on the pair table.
            tables = {(info['dir'], info[key]): loader.pd.read_csv(_required(folder / info[key]))
                      for key in ('compound_csv', 'mmp_csv')}
            stack.enter_context(patch.object(chembl_qsar, '_download_csv',
                                             lambda directory, name: tables[directory, name]))
        elif task == 'qm9':
            from kirby.datasets import qm9
            folder = cache / 'QM9' / 'processed'
            if not any(p.is_file() and p.name not in ('pre_filter.pt', 'pre_transform.pt')
                       for p in folder.glob('*.pt')):
                raise FileNotFoundError(f'Missing processed QM9 inputs in {folder}')
            indices = cache / 'valid_qm9_indices.pth'
            if not indices.exists():
                indices = Path(qm9.__file__).resolve().parents[3] / 'data' / indices.name
            _required(indices)
            stack.enter_context(patch.object(qm9, '_open_qm9', _qm9_saved_only))
            stack.callback(random.setstate, random.getstate())
        else:
            raise ValueError(f'No cached SMILES reader for {task}')

        # Earlier hERG measurements must never disable deduplication for another task.
        with patch.multiple(loader, _LAST_REPLICATE_GROUPS=None, _LAST_RECORD_DOCUMENTS=None,
                            _LAST_RECORD_ASSAYS=None, _LAST_MMP_PAIRS=None,
                            _LAST_MMP_PAIRS_DROPPED=0):
            return loader.load_dataset(task)[0]


def load(task, cache):
    """Use only existing Papers inputs and the worker's filters and sample order."""
    if task not in plan.PRETRAINING_DATASETS:
        raise ValueError(f'Unknown pretraining task {task}')
    cache = Path(cache)
    env = {'KIRBY_CACHE_DIR': str(cache), 'KIRBY_DATA_DIR': str(cache),
           'KIRBY_PAPERS_RUN': str(cache.parent)}
    with patch.dict(os.environ, env), redirect_stdout(io.StringIO()):
        smiles = _load(task, cache)
    molecular_cache.survey_key(smiles)  # Reject empty or incomplete samples.
    return smiles
