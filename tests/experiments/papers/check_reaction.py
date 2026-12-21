"""Check the requested reaction fingerprints before a Papers build."""
from pathlib import Path
import os
import subprocess
import sys
import time


CONTROLS = ('CCO>>CC=O', 'CC=O>>CCO', 'CCCl.O>>CCO')
VIEWS = ('cgr_morgan', 'rxnfp')
# ARC was still importing Transformers at 90 seconds. Use the same limit
# for an interactive check and the check before a queued build.
TIMEOUT_SECONDS = 600


def check_fingerprints(values, count):
    """Every nonempty graph contributes an atom hash before the first iteration."""
    import numpy as np

    if not isinstance(values, np.ndarray) or values.shape != (count, 2048):
        raise ValueError(f'Expected 2,048 CGR Morgan features for each of {count} reactions')
    if not ((values == 0) | (values == 1)).all():
        raise ValueError('Expected binary CGR Morgan fingerprints')
    empty = np.flatnonzero(~values.any(axis=1))
    if empty.size:
        raise ValueError(f'Empty CGR Morgan fingerprint for reaction {int(empty[0]) + 1}')


def check_rxnfp(values, count):
    """Check the worker's RXNBERT output, including every requested reaction."""
    import numpy as np

    if (not isinstance(values, np.ndarray) or values.shape != (count, 256)
            or not np.isfinite(values).all()):
        raise ValueError(f'Expected 256 finite RXNFP features for each of {count} reactions')


def require_for(names, root):
    """Run outside the ledger lock and release the model before the build."""
    requested = [name for name in VIEWS if name in names]
    if not requested:
        return
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--run', str(root),
                        '--views', *requested], timeout=TIMEOUT_SECONDS, check=True)
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError(f'Reaction controls failed for {", ".join(requested)}. {exc}') from exc


if __name__ == '__main__':
    import argparse
    import faulthandler

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--views', nargs='+', choices=VIEWS, default=VIEWS)
    args = parser.parse_args()
    # A native import can crash before the timed traceback fires.
    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=True)
    os.environ['KIRBY_PAPERS_RUN'] = str(args.run.resolve())
    if os.environ.get('KIRBY_PAPERS_GPU') != '1':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
    from kirby.representations.reaction import create_cgr_morgan, create_rxnfp

    if 'cgr_morgan' in args.views:
        from kirby.representations.reaction import _import_papers_chython
        started = time.monotonic()
        _import_papers_chython()
        print(f'Chython | graph import complete | {time.monotonic() - started:.1f} seconds', flush=True)
        fingerprints = create_cgr_morgan(list(CONTROLS))
        check_fingerprints(fingerprints, len(CONTROLS))
        print(f'CGR Morgan | {len(CONTROLS)} control reactions | 2,048 binary features', flush=True)
    if 'rxnfp' in args.views:
        check_rxnfp(create_rxnfp(list(CONTROLS)), len(CONTROLS))
        print(f'RXNFP | {len(CONTROLS)} control reactions | 256 finite features')
    faulthandler.cancel_dump_traceback_later()
