"""The first view build must use the checkout even with an older installed library."""
import os
from pathlib import Path
import subprocess
import sys


def test_first_view_build_imports_the_checkout_before_scaling(tmp_path):
    tests = Path(__file__).resolve().parent
    old = tmp_path / 'kirby'
    old.mkdir()
    (old / '__init__.py').write_text('raise RuntimeError("Wrong checkout imported")\n')
    result = subprocess.run([sys.executable, '-B', str(tests / 'precompute_reps.py'), '--help'],
                            cwd=tmp_path, capture_output=True, text=True, timeout=45,
                            env=dict(os.environ, PYTHONPATH=str(tmp_path), KIRBY_SKIP_INSTALLS='1'))
    assert result.returncode == 0, result.stderr
    assert '--reps' in result.stdout
