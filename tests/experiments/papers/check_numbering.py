"""Check the worker's antibody numbering installation independently of the dataset."""
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import sys


# Paired controls from tests/test_phase4b_models.py. Importing the model test
# would also change the worker's Python search paths and warning filters.
CONTROLS = {
    'heavy': ('EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGR'
              'FTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS'),
    'light': ('DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGS'
              'RSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK'),
}


def check_controls(get_regions):
    """The fallback for real unnumberable samples is never valid for these controls."""
    for chain, sequence in CONTROLS.items():
        regions = get_regions(sequence)
        positions = [regions.get(name, []) for name in ('CDR1', 'CDR2', 'CDR3')]
        if not all(positions) or sum(map(len, positions)) >= len(sequence):
            raise ValueError(f'ANARCI failed on the {chain} control. Check ANARCI and hmmscan.')


@lru_cache(maxsize=1)
def _check_worker():
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True, timeout=60)
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError(f'ANARCI control check failed. Check ANARCI and hmmscan. {exc}') from exc


def require_for(names):
    if any(name.endswith(('_cdr', '_cdr3')) or name in ('esm2_entropy_top20', 'structural')
           for name in names):
        _check_worker()


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
    from kirby.representations.antibody import get_region_indices
    print(f'hmmscan | {shutil.which("hmmscan")}', flush=True)
    check_controls(get_region_indices)
    print('ANARCI | IMGT | 3 CDRs on the heavy control and 3 CDRs on the light control')
