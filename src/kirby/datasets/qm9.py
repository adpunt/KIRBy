"""
QM9 Dataset Loader

QM9 contains 134k molecules with computed quantum mechanical properties.
This module loads HOMO-LUMO gap prediction task with scaffold splitting support.

References:
- Ramakrishnan et al. (2014). Quantum chemistry structures and properties of 134 kilo molecules. Scientific Data.
- PyTorch Geometric QM9 dataset
"""

import os
import sys
import numpy as np
import torch
import os.path as osp
from pathlib import Path


def _default_qm9_dir() -> str:
    """Where QM9 lives: the external drive if mounted, else the cache root.

    The 235MB raw structures and the 340MB processed file are staged at
    $KIRBY_QM9_DIRS. Every other molecular loader already prefers the
    drive when it is mounted (see abbind.py, chembl_qsar.py, ginkgo_dev.py);
    QM9 was the one that did not, so it tried to re-download instead.
    """
    root = Path(os.environ.get(
        'KIRBY_CACHE_DIR', str(Path.home() / '.cache' / 'kirby')))
    return str(root / 'QM9')


def _disable_broken_pyg_extensions():
    """Hide torch_cluster/torch_scatter/torch_sparse when their .so won't load.

    Those four packages ship compiled extensions pinned to one torch build.
    On this laptop they raise OSError (symbol not found) against the installed
    torch, and torch_geometric re-raises it, so QM9 could not be opened at all.
    torch_geometric 2.4.0 runs fine without them for everything QM9 needs.

    Only fires when the import actually fails, so a machine where they work
    (the server, where SchNet needs torch_cluster.radius_graph) is untouched.
    """
    import importlib
    import importlib.abc

    broken = set()
    for name in ('torch_cluster', 'torch_scatter', 'torch_sparse',
                 'torch_spline_conv'):
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
        except OSError:
            broken.add(name)
        except ImportError:
            pass  # not installed at all; torch_geometric handles that already
    if not broken:
        return

    class _BlockBroken(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] in broken:
                raise ImportError(
                    f"{fullname} has a compiled extension incompatible with "
                    f"the installed torch; hidden so torch_geometric falls "
                    f"back to its pure-Python path")
            return None

    sys.meta_path.insert(0, _BlockBroken())
    print(f"  QM9: hid {len(broken)} torch_geometric extension package(s) "
          f"with incompatible compiled libraries: {sorted(broken)}")


def _patch_torch_load_for_pyg():
    """Patch torch.load for PyTorch 2.6+ compatibility with torch_geometric."""
    torch_version = tuple(int(x) for x in torch.__version__.split('.')[:2])
    if torch_version >= (2, 6):
        try:
            from torch_geometric.data.data import Data
            from torch_geometric.data.storage import GlobalStorage
            torch.serialization.add_safe_globals([Data, GlobalStorage])
        except (ImportError, AttributeError):
            pass


def _load_smiles_from_sdf(data_dir):
    """Extract SMILES from QM9 SDF file using RDKit."""
    from rdkit import Chem
    sdf_path = osp.join(data_dir, 'raw', 'gdb9.sdf')
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
    smiles = []
    for mol in suppl:
        if mol is not None:
            smiles.append(Chem.MolToSmiles(mol))
        else:
            smiles.append(None)
    return smiles


# PyG's column order of the 12 QM9 targets. Index 4 is the HOMO-LUMO gap.
QM9_PROPERTY_NAMES = ['mu', 'alpha', 'homo', 'lumo', 'gap', 'r2',
                      'zpve', 'U0', 'U', 'H', 'G', 'Cv']


def qm9_property_index(name):
    """Column index of a QM9 property named case-insensitively ('u0', 'Cv')."""
    lower = [p.lower() for p in QM9_PROPERTY_NAMES]
    if name.lower() not in lower:
        raise KeyError(f"QM9 has no property {name!r}; one of {QM9_PROPERTY_NAMES}")
    return lower.index(name.lower())


def _open_qm9(QM9, data_dir):
    """Read existing Papers inputs without letting PyG repair a shared tree."""
    run = os.environ.get('KIRBY_PAPERS_RUN')
    if run:
        root = Path(data_dir)
        # An earlier run may own the whole folder, individual files or just
        # the processed directory. Only a fresh private build may write here.
        shared = (not root.resolve().is_relative_to(Path(run).resolve())
                  or any(p.is_symlink() for p in (root, root / 'raw', root / 'processed'))
                  or any((root / 'processed').glob('*.pt')))
        if shared:
            class ExistingQM9(QM9):
                # Dataset.__init__ tests both before downloading raw files
                # or processing anything. It can load the saved data directly.
                has_download = False
                has_process = False

            try:
                return ExistingQM9(root=data_dir)
            except (OSError, ValueError, RuntimeError) as exc:
                raise RuntimeError(f'Cannot read existing QM9 inputs in {root}. '
                                   f'Original files preserved. {exc}') from exc
        return QM9(root=data_dir)

    # Keep the earlier recovery behaviour for callers outside Papers.
    try:
        qm9 = QM9(root=data_dir)
    except (ValueError, RuntimeError):
        # Stale processed file from an older PyG version — delete and retry
        import glob
        processed_dir = osp.join(data_dir, 'processed')
        stale = glob.glob(osp.join(processed_dir, '*.pt'))
        if stale:
            print(f"  Removing stale PyG cache ({len(stale)} files) and reprocessing...")
            for f in stale:
                os.remove(f)
            qm9 = QM9(root=data_dir)
        else:
            raise

    return qm9


def _valid_molecules(qm9, data_dir):
    """The sample depends on the complete, ordered list of RDKit-valid indices."""
    local = Path(data_dir).parent / 'valid_qm9_indices.pth'
    reference = Path(__file__).resolve().parents[3] / 'data' / local.name
    filename = local if local.exists() else reference
    if not filename.is_file():
        if os.environ.get('KIRBY_PAPERS_RUN'):
            raise FileNotFoundError(f'Missing QM9 index list at {local} and {reference}')
        print("  WARNING: valid_qm9_indices.pth not found, using all molecules")
        return qm9
    indices = torch.load(str(filename), weights_only=True)
    if (os.environ.get('KIRBY_PAPERS_RUN') and filename == local
            and reference.is_file() and not reference.samefile(local)):
        expected = torch.load(str(reference), weights_only=True)
        if not torch.equal(torch.as_tensor(indices), torch.as_tensor(expected)):
            raise ValueError(f'Conflicting QM9 molecule order in {local} and {reference}')
    filtered = qm9.index_select(indices)
    print(f"  Filtered to {len(filtered)} RDKit-valid molecules")
    return filtered


def load_qm9(n_samples=5000, property_idx=4, data_dir=None, random_seed=42):
    """
    Load QM9 dataset and extract SMILES + labels.

    Matches qsar_qm_models pipeline:
      1. Load full QM9 via PyG
      2. Filter to RDKit-valid molecules (valid_qm9_indices.pth)
      3. Use data.smiles from PyG (not SDF extraction)
      4. Subsample if n_samples < total

    Args:
        n_samples: Number of molecules to sample (None = all valid)
        property_idx: Which property to predict (0-11)
        data_dir: Directory to store/load QM9 data
        random_seed: Random seed for reproducibility

    Returns:
        dict: {'smiles': [...], 'labels': [...], 'property_name': str}
    """
    _disable_broken_pyg_extensions()
    try:
        from torch_geometric.datasets import QM9
    except ImportError as e:
        raise ImportError(f"QM9 loader requires torch-geometric: {e}")

    property_names = QM9_PROPERTY_NAMES

    # Fix PyTorch 2.6+ weights_only compatibility
    _patch_torch_load_for_pyg()

    if data_dir is None:
        data_dir = _default_qm9_dir()
    print(f"Loading QM9 (property: {property_names[property_idx]})...")

    qm9 = _valid_molecules(_open_qm9(QM9, data_dir), data_dir)

    # Raw SDF positions no longer identify the filtered molecules.
    if getattr(qm9[0], 'smiles', None) is None:
        raise RuntimeError(
            "QM9 has no processed SMILES. Raw SDF positions cannot verify the "
            "order of the filtered labels. Use a processed copy with data.smiles.")
    print("  Using PyG SMILES attribute")

    total = len(qm9)
    if n_samples is not None and n_samples < total:
        import random
        random.seed(random_seed)
        indices = sorted(random.sample(range(total), n_samples))
    else:
        indices = list(range(total))
        n_samples = total

    smiles_list = []
    targets = []

    print(f"  Extracting {len(indices)} molecules...")
    for index in indices:
        data = qm9[index]
        smi = data.smiles
        if smi is None:
            continue

        smiles_list.append(smi)
        targets.append(data.y[0, property_idx].item())

    targets = np.array(targets)

    # Return raw targets — normalization happens per-fold in the evaluation pipeline
    print(f"  Loaded {len(smiles_list)} molecules")
    print(f"  Range: [{targets.min():.3f}, {targets.max():.3f}]")

    return {
        'smiles': smiles_list,
        'labels': targets,
        'property_name': property_names[property_idx],
        'property_idx': property_idx
    }


def load_qm9_with_3d(n_samples=None, property_idx=4, data_dir=None,
                      random_seed=42):
    """Load QM9 with 3D coordinates for end-to-end 3D models (SchNet, DimeNet++).

    Unlike load_qm9(), this returns PyG Data objects with atomic positions,
    atomic numbers, and edge information for 3D GNN training.

    Args:
        n_samples: Number of molecules (None = full dataset, ~130K)
        property_idx: Which property to predict (0-11)
        data_dir: Directory to store/load QM9 data
        random_seed: Random seed for subsampling

    Returns:
        dict with keys:
            'data_list': list of PyG Data objects with .pos, .z, .y
            'smiles': list of SMILES strings
            'labels': np.ndarray of target values
            'property_name': str
    """
    _disable_broken_pyg_extensions()
    try:
        from torch_geometric.datasets import QM9
    except ImportError as e:
        raise ImportError(f"QM9 loader requires torch-geometric: {e}")

    property_names = QM9_PROPERTY_NAMES

    _patch_torch_load_for_pyg()

    if data_dir is None:
        data_dir = _default_qm9_dir()
    print(f"Loading QM9 with 3D coords (property: {property_names[property_idx]})...")
    qm9 = _valid_molecules(_open_qm9(QM9, data_dir), data_dir)

    # Use PyG's data.smiles if available
    has_smiles_attr = hasattr(qm9[0], 'smiles') and qm9[0].smiles is not None
    sdf_smiles = None
    if not has_smiles_attr:
        if os.environ.get('KIRBY_PAPERS_RUN'):
            raise RuntimeError('QM9 has no processed SMILES. Raw SDF positions cannot '
                               'verify the order of the filtered labels and coordinates.')
        print("  Extracting SMILES from SDF...")
        sdf_smiles = _load_smiles_from_sdf(data_dir)

    # Subsample if requested
    total = len(qm9)
    if n_samples is not None and n_samples < total:
        import random
        random.seed(random_seed)
        indices = sorted(random.sample(range(total), n_samples))
    else:
        indices = list(range(total))
        n_samples = total

    print(f"  Extracting {len(indices)} molecules with 3D coordinates...")
    data_list = []
    smiles_list = []
    targets = []

    for i, index in enumerate(indices):
        data = qm9[index]

        if has_smiles_attr:
            smi = data.smiles
        else:
            smi = sdf_smiles[index] if sdf_smiles and index < len(sdf_smiles) else None

        if smi is None:
            continue

        # Verify 3D coordinates exist
        if not hasattr(data, 'pos') or data.pos is None:
            continue

        smiles_list.append(smi)
        targets.append(data.y[0, property_idx].item())
        data_list.append(data)

    targets = np.array(targets)
    print(f"  Loaded {len(data_list)} molecules with 3D coords")
    print(f"  Range: [{targets.min():.3f}, {targets.max():.3f}]")
    print(f"  Avg atoms/molecule: {np.mean([d.pos.shape[0] for d in data_list]):.1f}")

    return {
        'data_list': data_list,
        'smiles': smiles_list,
        'labels': targets,
        'property_name': property_names[property_idx],
        'property_idx': property_idx,
    }

def get_qm9_splits(data, splitter='scaffold', train_ratio=0.8, val_ratio=0.1, random_seed=42):
    """
    Split QM9 data into train/val/test sets.
    
    Args:
        data: Dictionary from load_qm9()
        splitter: How to split the data (default: 'scaffold')
            'scaffold': Scaffold split (more realistic, harder, tests generalization)
            'random': Random split
            'stratified': Stratified split
        train_ratio: Fraction for training (default: 0.8) - used for random/stratified
        val_ratio: Fraction for validation (default: 0.1) - used for random/stratified
        random_seed: Random seed
    
    Returns:
        dict: {
            'train': {'smiles': [...], 'labels': [...]},
            'val': {'smiles': [...], 'labels': [...]},
            'test': {'smiles': [...], 'labels': [...]}
        }
    """
    smiles = data['smiles']
    labels = data['labels']
    n_samples = len(labels)
    
    if splitter == 'scaffold':
        # Use DeepChem's scaffold splitter
        try:
            import deepchem as dc
        except ImportError:
            raise ImportError("Scaffold splitting requires DeepChem: pip install deepchem")
        
        print(f"Splitting {n_samples} molecules using scaffold split...")
        
        # Create DeepChem dataset
        dataset = dc.data.NumpyDataset(
            X=np.zeros((n_samples, 1)),  # Dummy features
            y=labels.reshape(-1, 1),
            ids=smiles
        )
        
        # Scaffold split
        splitter_obj = dc.splits.ScaffoldSplitter()
        train_dataset, val_dataset, test_dataset = splitter_obj.train_valid_test_split(
            dataset,
            frac_train=train_ratio,
            frac_valid=val_ratio,
            frac_test=1.0 - train_ratio - val_ratio,
            seed=random_seed
        )
        
        # Extract SMILES and labels
        train_idx = [smiles.index(s) for s in train_dataset.ids]
        val_idx = [smiles.index(s) for s in val_dataset.ids]
        test_idx = [smiles.index(s) for s in test_dataset.ids]
        
    elif splitter == 'random':
        print(f"Splitting {n_samples} molecules using random split...")
        np.random.seed(random_seed)
        indices = np.random.permutation(n_samples)
        
        n_train = int(n_samples * train_ratio)
        n_val = int(n_samples * val_ratio)
        
        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]
        
    elif splitter == 'stratified':
        print(f"Splitting {n_samples} molecules using stratified split...")
        from sklearn.model_selection import train_test_split
        
        # First split: train vs (val + test)
        train_idx, temp_idx = train_test_split(
            np.arange(n_samples),
            train_size=train_ratio,
            random_state=random_seed,
            stratify=np.digitize(labels, bins=np.percentile(labels, [25, 50, 75]))
        )
        
        # Second split: val vs test
        val_size = val_ratio / (1.0 - train_ratio)
        val_idx, test_idx = train_test_split(
            temp_idx,
            train_size=val_size,
            random_state=random_seed,
            stratify=np.digitize(labels[temp_idx], bins=np.percentile(labels[temp_idx], [25, 50, 75]))
        )
    else:
        raise ValueError(f"Unknown splitter: {splitter}. Use 'scaffold', 'random', or 'stratified'")
    
    print(f"  Train: {len(train_idx)} molecules")
    print(f"  Val:   {len(val_idx)} molecules")
    print(f"  Test:  {len(test_idx)} molecules")
    
    return {
        'train': {
            'smiles': [smiles[i] for i in train_idx],
            'labels': labels[train_idx]
        },
        'val': {
            'smiles': [smiles[i] for i in val_idx],
            'labels': labels[val_idx]
        },
        'test': {
            'smiles': [smiles[i] for i in test_idx],
            'labels': labels[test_idx]
        }
    }


def load_qm9_homo_lumo(n_samples=1000, data_dir=None, random_seed=42):
    """
    Load QM9 for HOMO-LUMO gap prediction (most common task).
    
    This is a convenience wrapper around load_qm9() with property_idx=4.
    """
    return load_qm9(
        n_samples=n_samples,
        property_idx=4,  # HOMO-LUMO gap
        data_dir=data_dir,
        random_seed=random_seed
    )