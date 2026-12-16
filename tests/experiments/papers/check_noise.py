"""Run the local Paper 3 noise checks one at a time on Seagate."""
from pathlib import Path
import os
import signal
import subprocess
import sys
import tempfile
import time


def main():
    drive = Path('/Volumes/seagate')
    if not drive.is_mount():
        raise SystemExit('Mount /Volumes/seagate before running the checks')
    out = Path(tempfile.mkdtemp(dir=drive, prefix='paper3_noise_checks_'))
    print(out, flush=True)
    directory = Path(__file__).resolve().parents[1] / 'noise'
    repo = directory.parents[2]
    env = dict(os.environ, TMPDIR=str(out), MPLCONFIGDIR=str(out / 'mpl'),
               PYTHONDONTWRITEBYTECODE='1', KMP_DUPLICATE_LIB_OK='TRUE',
               PYTHONPATH=os.pathsep.join(map(str, (repo / 'src/noise_inject',
                                                    repo / 'tests', repo / 'src'))))
    failed = []
    for number in (43, 45, 46, 47):
        path = out / f'n{number}.log'
        start = time.monotonic()
        with path.open('w') as log:
            proc = subprocess.Popen([sys.executable, '-B', '-u', f'_smoke_n{number}.py'],
                                    cwd=directory, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                status = proc.wait(150)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                status = 'timeout'
        lines = path.read_text(errors='replace').splitlines()
        print(f'n{number} {status} {time.monotonic() - start:.1f} seconds', flush=True)
        print(*[line for line in lines if 'FAIL' in line], *lines[-10:], sep='\n', flush=True)
        if status:
            failed.append(number)
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
