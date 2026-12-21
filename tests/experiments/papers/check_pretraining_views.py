"""Compare one task view with the offline pretraining encoder on the original SMILES.

Run inside a compute allocation. A comparison uses the full ordered task and
the normal pretraining batches. No fitting, acceptance threshold or cache updates.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic
from unittest.mock import patch

if __name__ == '__main__':
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    tests = Path(__file__).resolve().parents[2]
    for folder in (tests / 'experiments', tests, tests.parent / 'src'):
        sys.path.insert(0, str(folder))

import numpy as np

from experiments.papers import plan, pretraining_encoders, pretraining_features as features
from experiments.papers import representation_cache as views


def differences(stored, blocks):
    """Compare every feature, including the positions of missing values."""
    from experiments._shared import as_rep_dtype

    width = stored.shape[1]
    changed = np.zeros(width, dtype=bool)
    offset = samples = entries = nonfinite = 0
    largest = 0.
    for part, fresh in blocks:
        if (part.start != offset or part.stop <= offset or part.stop > len(stored)
                or part.step not in (None, 1) or fresh.shape != (part.stop - offset, width)):
            raise ValueError('Inconsistent sample order or feature dimensions')
        left, right = as_rep_dtype(stored[part]), as_rep_dtype(fresh)
        offset = part.stop
        if np.array_equal(left, right, equal_nan=True):
            continue
        unequal = (left != right) & ~(np.isnan(left) & np.isnan(right))
        changed |= unequal.any(axis=0)
        samples += int(unequal.any(axis=1).sum())
        entries += int(unequal.sum())
        finite = unequal & np.isfinite(left) & np.isfinite(right)
        nonfinite += int(unequal.sum()) - int(finite.sum())
        if finite.any():
            delta = left[finite].astype(np.float64) - right[finite].astype(np.float64)
            largest = max(largest, float(np.max(np.abs(delta))))
    if offset != len(stored) or not offset or not width:
        raise ValueError('Incomplete pretraining view comparison')
    return dict(samples=samples, features=int(changed.sum()), entries=entries,
                nonfinite=nonfinite, largest=largest)


def _encode(smiles, name, width, folder, source):
    encoder = None
    if name == 'smited':
        from experiments.papers import pretraining_smited
        encoder = pretraining_smited.Builder(smiles, width, folder / 'validity')
    key = features._molecule_hash(smiles)
    for part in features._sections(len(smiles)):
        yield part, features._part(folder, key, name, width, smiles, part, encoder, source)


def _paths(root, task, name):
    from experiments.papers import audit, ledger

    if (not str(root).strip() or Path(root).is_symlink() or task not in plan.PRETRAINING_DATASETS
            or name not in pretraining_encoders.LEARNED or name not in views.required_views(task)):
        raise ValueError('Choose a registered pretraining task and one of its learned views')
    root = Path(root).resolve()
    current = audit.Snapshot(root)
    current.load()
    settings = current.settings()
    cache = root / 'cache'
    step = plan.REPS_EXCLUDED_SEARCH
    excluded = Path(ledger.search_cache(settings, step))
    folder = cache / 'rep_cache' / views.folder_name(task)
    row = current.state['rows'].get(task, {})
    if (root.name == 'run_2026_11_03' or current.state.get('kind') != 'papers'
            or current.state.get('root') != str(root) or row.get('dataset') != task
            or settings.get('paper3_smoke') or Path(settings['cache_dir']) != cache
            or any(p.is_symlink() or not p.is_dir() for p in (cache, folder.parent, folder, excluded))
            or (excluded / 'rep_cache').resolve() != folder.parent):
        raise ValueError('Expected the private Papers run and task view directory')
    return root, excluded, folder / (name + '.npy')


@contextmanager
def _scratch(root, cache):
    """Keep temporary code, normalization records and arrays outside all runs."""
    parent = Path('/Volumes/seagate') if sys.platform == 'darwin' else root.parent
    with tempfile.TemporaryDirectory(prefix='papers_compare_', dir=parent) as scratch:
        env = dict(KIRBY_PAPERS_RUN=str(root), KIRBY_CACHE_DIR=str(cache),
                   KIRBY_DATA_DIR=str(cache), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   HF_MODULES_CACHE=str(Path(scratch) / 'modules'),
                   TMPDIR=scratch, TEMP=scratch, TMP=scratch)
        with patch.dict(os.environ, env), patch.object(tempfile, 'tempdir', scratch):
            yield Path(scratch)


def compare(root, task, name):
    from experiments.papers import pretraining_task_smiles

    started = monotonic()
    root, cache, path = _paths(root, task, name)
    with _scratch(root, cache) as folder:
        from experiments._shared import _rep_identity

        smiles = list(pretraining_task_smiles.load(task, cache))
        before = views._stamp(path)
        values = views.load_view(path, _rep_identity(smiles))
        source = pretraining_encoders.Encoder(name)
        print(f'{task} | {name} | {len(smiles)} samples | {values.shape[1]} features | '
              f'encoder SHA256 {source.digest}', flush=True)
        result = differences(values, _encode(smiles, name, values.shape[1], folder, source))
        source.check_files()
        if before != views._stamp(path) or _paths(root, task, name) != (root, cache, path):
            raise ValueError(f'Task view changed during comparison at {path}')
    print(f"{task} | {name} | {result['samples']} samples and {result['features']} features differ | "
          f"{result['entries']} unequal entries including {result['nonfinite']} nonfinite differences | "
          f"largest absolute difference on finite values {result['largest']:.9g} | "
          f"{monotonic() - started:.2f} seconds", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--dataset', choices=plan.PRETRAINING_DATASETS, required=True)
    parser.add_argument('--view', choices=sorted(pretraining_encoders.LEARNED), required=True)
    args = parser.parse_args(argv)
    try:
        report = compare(args.run, args.dataset, args.view)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError, AttributeError) as exc:
        print(f'{args.dataset} | {args.view} | comparison incomplete | {exc}', file=sys.stderr)
        return 2
    print('No result or view changed. Exact agreement checks values only.')
    return int(bool(report['entries']))


if __name__ == '__main__':
    raise SystemExit(main())
